import os
import sys
import json
import time
import numpy as np
import cv2
import torch
import torch.utils.data
from torch.utils.data import DataLoader
from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision import transforms as T
from typing import Dict, Optional, Callable, List
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.model_interface import ModelInterface
from core.metrics import calculate_box_metrics, calculate_mask_metrics
from utils.yolo_to_coco_converter import yolo_seg_to_coco
class EggDataset(torch.utils.data.Dataset):
    def __init__(self, dataset_path, subset, transforms=None):
        self.dataset_path = dataset_path
        self.subset = subset
        self.transforms = transforms
        ann_path = os.path.join(dataset_path, 'annotations', f'instances_{subset}.json')
        with open(ann_path, 'r') as f:
            self.coco = json.load(f)
        self.imgs = self.coco['images']
        self.anns = {}
        for ann in self.coco['annotations']:
            img_id = ann['image_id']
            if img_id not in self.anns:
                self.anns[img_id] = []
            self.anns[img_id].append(ann)
    def __len__(self):
        return len(self.imgs)
    def __getitem__(self, idx):
        img_info = self.imgs[idx]
        img_path = os.path.join(self.dataset_path, 'images', self.subset, img_info['file_name'])
        img = Image.open(img_path).convert('RGB')
        img_id = img_info['id']
        anns = self.anns.get(img_id, [])
        boxes = []
        labels = []
        masks = []
        for ann in anns:
            x, y, w, h = ann['bbox']
            if w <= 0 or h <= 0:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(ann['category_id'])
            mask = np.zeros((img_info['height'], img_info['width']), dtype=np.uint8)
            for seg in ann['segmentation']:
                poly = np.array(seg).reshape(-1, 2).astype(np.int32)
                cv2.fillPoly(mask, [poly], 1)
            masks.append(mask)
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            masks = torch.zeros((0, img_info['height'], img_info['width']), dtype=torch.uint8)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            masks = torch.as_tensor(np.array(masks), dtype=torch.uint8)
        target = {
            'boxes': boxes,
            'labels': labels,
            'masks': masks,
            'image_id': torch.tensor([img_id])
        }
        if self.transforms:
            img = self.transforms(img)
        return img, target
def get_transform():
    return T.Compose([T.ToTensor()])
def get_model(num_classes):
    model = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)
    return model
def collate_fn(batch):
    return tuple(zip(*batch))
class TorchvisionMaskRCNNAdapter(ModelInterface):
    def __init__(self, config: Dict):
        super().__init__(config)
        self.num_classes = config.get('num_classes', 3)
        self.class_names = config.get('class_names', ['egg', 'barrier'])
    def train(self, dataset_path: str, epochs: int, batch_size: int, learning_rate: float, output_dir: str, progress_callback: Optional[Callable] = None, log_callback: Optional[Callable] = None) -> Dict:
        try:
            start_time = time.time()
            self._log("开始训练torchvision Mask R-CNN模型", "info", log_callback)
            os.makedirs(output_dir, exist_ok=True)
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self._log(f"使用设备: {device}", "info", log_callback)
            self._log("转换YOLO数据集为COCO格式", "info", log_callback)
            yolo_seg_to_coco(dataset_path, 'train')
            yolo_seg_to_coco(dataset_path, 'val')
            dataset_train = EggDataset(dataset_path, 'train', get_transform())
            dataset_val = EggDataset(dataset_path, 'val', get_transform())
            self._log(f"训练集: {len(dataset_train)} 张图像", "info", log_callback)
            self._log(f"验证集: {len(dataset_val)} 张图像", "info", log_callback)
            data_loader_train = DataLoader(dataset_train, batch_size=batch_size, shuffle=True, num_workers=4, collate_fn=collate_fn)
            model = get_model(self.num_classes)
            model.to(device)
            params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.SGD(params, lr=learning_rate, momentum=0.9, weight_decay=0.0005)
            lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
            self._log(f"开始训练 {epochs} 轮", "info", log_callback)
            best_loss = float('inf')
            for epoch in range(epochs):
                model.train()
                epoch_loss = 0
                for i, (images, targets) in enumerate(data_loader_train):
                    images = [img.to(device) for img in images]
                    targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                    loss_dict = model(images, targets)
                    losses = sum(loss for loss in loss_dict.values())
                    optimizer.zero_grad()
                    losses.backward()
                    optimizer.step()
                    epoch_loss += losses.item()
                    if (i + 1) % 50 == 0:
                        self._log(f"Epoch [{epoch+1}/{epochs}] Batch [{i+1}/{len(data_loader_train)}] Loss: {losses.item():.4f}", "info", log_callback)
                lr_scheduler.step()
                avg_loss = epoch_loss / len(data_loader_train)
                self._log(f"Epoch [{epoch+1}/{epochs}] 平均Loss: {avg_loss:.4f}", "info", log_callback)
                if progress_callback:
                    progress_callback(epoch + 1, epochs)
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    model_path = os.path.join(output_dir, 'maskrcnn_best.pth')
                    torch.save(model.state_dict(), model_path)
                    self._log(f"保存最佳模型: {model_path}", "info", log_callback)
            final_model_path = os.path.join(output_dir, 'maskrcnn_final.pth')
            torch.save(model.state_dict(), final_model_path)
            training_time = time.time() - start_time
            self._log(f"训练完成,耗时 {training_time:.2f} 秒", "info", log_callback)
            self._log(f"最终模型保存在: {final_model_path}", "info", log_callback)
            return {'status': 'success', 'model_path': final_model_path, 'final_loss': best_loss, 'training_time': training_time}
        except Exception as e:
            self._log(f"训练失败: {str(e)}", "error", log_callback)
            import traceback
            return {'status': 'failed', 'error': str(e), 'traceback': traceback.format_exc()}
    def evaluate(self, model_path: str, dataset_path: str, subset: str = 'test', progress_callback: Optional[Callable] = None, log_callback: Optional[Callable] = None) -> Dict:
        try:
            start_time = time.time()
            self._log(f"开始评估Mask R-CNN模型在 {subset} 集上", "info", log_callback)
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            yolo_seg_to_coco(dataset_path, subset)
            dataset_test = EggDataset(dataset_path, subset, get_transform())
            model = get_model(self.num_classes)
            checkpoint = torch.load(model_path, map_location=device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self._log("检测到U-Net格式的checkpoint，这不是Mask R-CNN模型文件", "error", log_callback)
                return {'status': 'failed', 'error': '模型文件格式不匹配。请选择maskrcnn_best.pth或maskrcnn_final.pth'}
            model.load_state_dict(checkpoint)
            model.to(device)
            model.eval()
            self._log(f"模型加载完成,开始评估 {len(dataset_test)} 张图像", "info", log_callback)
            all_predictions_box = []
            all_predictions_mask = []
            all_ground_truths_box = []
            all_ground_truths_mask = []
            with torch.no_grad():
                for i in range(len(dataset_test)):
                    if progress_callback:
                        progress_callback(i + 1, len(dataset_test))
                    img, target = dataset_test[i]
                    img_tensor = img.to(device)
                    prediction = model([img_tensor])[0]
                    pred_boxes_img = []
                    pred_masks_img = []
                    for j in range(len(prediction['labels'])):
                        bbox = prediction['boxes'][j].cpu().numpy()
                        score = prediction['scores'][j].cpu().item()
                        if score < 0.5:
                            continue
                        label = prediction['labels'][j].cpu().item()
                        mask = prediction['masks'][j, 0].cpu().numpy() > 0.5
                        class_name = self.class_names[label - 1] if label <= len(self.class_names) else 'unknown'
                        pred_boxes_img.append({'class': class_name, 'confidence': score, 'bbox': [bbox[0], bbox[1], bbox[2], bbox[3]]})
                        pred_masks_img.append({'class': class_name, 'confidence': score, 'mask': mask})
                    all_predictions_box.append(pred_boxes_img)
                    all_predictions_mask.append(pred_masks_img)
                    gt_boxes_img = []
                    gt_masks_img = []
                    for j in range(len(target['labels'])):
                        bbox = target['boxes'][j].numpy()
                        label = target['labels'][j].item()
                        mask = target['masks'][j].numpy()
                        class_name = self.class_names[label - 1] if label <= len(self.class_names) else 'unknown'
                        gt_boxes_img.append({'class': class_name, 'bbox': [bbox[0], bbox[1], bbox[2], bbox[3]]})
                        gt_masks_img.append({'class': class_name, 'mask': mask})
                    all_ground_truths_box.append(gt_boxes_img)
                    all_ground_truths_mask.append(gt_masks_img)
                    if (i + 1) % 50 == 0:
                        self._log(f"已评估 {i+1}/{len(dataset_test)} 张图像", "info", log_callback)
            self._log("计算评估指标", "info", log_callback)
            box_metrics = calculate_box_metrics(all_predictions_box, all_ground_truths_box, self.class_names)
            mask_metrics = calculate_mask_metrics(all_predictions_mask, all_ground_truths_mask, self.class_names)
            evaluation_time = time.time() - start_time
            self._log(f"评估完成,耗时 {evaluation_time:.2f} 秒", "info", log_callback)
            self._log(f"Box - Precision: {box_metrics['precision']:.3f}, Recall: {box_metrics['recall']:.3f}, mAP50: {box_metrics['mAP50']:.3f}", "info", log_callback)
            self._log(f"Mask - Precision: {mask_metrics['precision']:.3f}, Recall: {mask_metrics['recall']:.3f}, mAP50: {mask_metrics['mAP50']:.3f}", "info", log_callback)
            return {'status': 'success', 'box_metrics': box_metrics, 'mask_metrics': mask_metrics, 'supported_metrics': ['box', 'mask'], 'evaluation_time': evaluation_time}
        except Exception as e:
            self._log(f"评估失败: {str(e)}", "error", log_callback)
            import traceback
            return {'status': 'failed', 'error': str(e), 'traceback': traceback.format_exc()}
    def predict(self, model_path: str, image_path: str, output_path: str, log_callback: Optional[Callable] = None) -> Dict:
        try:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = get_model(self.num_classes)
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.to(device)
            model.eval()
            img = Image.open(image_path).convert('RGB')
            img_tensor = get_transform()(img).to(device)
            start_time = time.time()
            with torch.no_grad():
                prediction = model([img_tensor])[0]
            inference_time = time.time() - start_time
            detections = []
            for i in range(len(prediction['labels'])):
                bbox = prediction['boxes'][i].cpu().numpy()
                score = prediction['scores'][i].cpu().item()
                label = prediction['labels'][i].cpu().item()
                mask = prediction['masks'][i, 0].cpu().numpy() > 0.5
                detections.append({'class': label, 'confidence': score, 'bbox': [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])], 'mask': mask})
            return {'status': 'success', 'detections': detections, 'inference_time': inference_time}
        except Exception as e:
            import traceback
            return {'status': 'failed', 'error': str(e), 'traceback': traceback.format_exc()}
    def get_model_info(self) -> Dict:
        return {'name': 'Mask R-CNN (torchvision)', 'version': '0.21.0', 'supported_tasks': ['detection', 'segmentation'], 'supported_metrics': ['box', 'mask'], 'framework': 'pytorch', 'description': 'PyTorch torchvision Mask R-CNN实例分割模型'}
