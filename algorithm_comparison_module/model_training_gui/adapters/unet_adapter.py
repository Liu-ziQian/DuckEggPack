import os
import sys
import time
import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from pathlib import Path
from typing import Dict, Optional, Callable, List
sys.path.insert(0, '/home/lzq/Duck_Project/Pytorch-UNet-master')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from unet import UNet
from core.model_interface import ModelInterface
from utils.yolo_to_mask_converter import yolo_seg_to_masks
class EggSegDataset(Dataset):
    def __init__(self, images_dir, masks_dir, img_size=512):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.img_size = img_size
        self.ids = [f.stem for f in self.images_dir.glob('*') if f.suffix.lower() in ['.jpg', '.png', '.jpeg']]
        self.mask_values = [0, 1, 2]
    def __len__(self):
        return len(self.ids)
    def __getitem__(self, idx):
        name = self.ids[idx]
        img_files = list(self.images_dir.glob(f'{name}.*'))
        mask_file = self.masks_dir / f'{name}.png'
        img = Image.open(img_files[0]).convert('RGB')
        mask = Image.open(mask_file) if mask_file.exists() else Image.new('L', img.size, 0)
        img = img.resize((self.img_size, self.img_size), Image.BICUBIC)
        mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)
        img_np = np.array(img).transpose((2, 0, 1)) / 255.0
        mask_np = np.array(mask).astype(np.int64)
        return {
            'image': torch.as_tensor(img_np.copy()).float(),
            'mask': torch.as_tensor(mask_np.copy()).long()
        }
def dice_coeff(pred, target, smooth=1e-5):
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    return (2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)
def multiclass_dice(pred, target, n_classes):
    dice = 0
    for c in range(1, n_classes):
        pred_c = (pred == c).float()
        target_c = (target == c).float()
        dice += dice_coeff(pred_c, target_c)
    return dice / (n_classes - 1) if n_classes > 1 else dice
class UNetAdapter(ModelInterface):
    def __init__(self, config: Dict):
        super().__init__(config)
        self.n_classes = config.get('n_classes', 3)
        self.n_channels = config.get('n_channels', 3)
        self.img_size = config.get('img_size', 512)
        self.class_names = config.get('class_names', ['background', 'egg', 'barrier'])
    def train(self, dataset_path: str, epochs: int, batch_size: int, learning_rate: float, output_dir: str, progress_callback: Optional[Callable] = None, log_callback: Optional[Callable] = None) -> Dict:
        try:
            start_time = time.time()
            self._log("开始训练U-Net模型", "info", log_callback)
            os.makedirs(output_dir, exist_ok=True)
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self._log(f"使用设备: {device}", "info", log_callback)
            self._log("转换YOLO标注为mask图像", "info", log_callback)
            yolo_seg_to_masks(dataset_path, 'train')
            yolo_seg_to_masks(dataset_path, 'val')
            train_dataset = EggSegDataset(
                Path(dataset_path) / 'images' / 'train',
                Path(dataset_path) / 'masks' / 'train',
                self.img_size
            )
            val_dataset = EggSegDataset(
                Path(dataset_path) / 'images' / 'val',
                Path(dataset_path) / 'masks' / 'val',
                self.img_size
            )
            self._log(f"训练集: {len(train_dataset)} 张图像", "info", log_callback)
            self._log(f"验证集: {len(val_dataset)} 张图像", "info", log_callback)
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
            model = UNet(n_channels=self.n_channels, n_classes=self.n_classes, bilinear=True)
            model = model.to(device)
            model = model.to(memory_format=torch.channels_last)
            optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=5)
            criterion = nn.CrossEntropyLoss()
            amp_scaler = torch.cuda.amp.GradScaler()
            self._log(f"开始训练 {epochs} 轮", "info", log_callback)
            best_dice = 0
            for epoch in range(epochs):
                model.train()
                epoch_loss = 0
                for i, batch in enumerate(train_loader):
                    images = batch['image'].to(device, dtype=torch.float32, memory_format=torch.channels_last)
                    masks = batch['mask'].to(device)
                    with torch.cuda.amp.autocast():
                        pred = model(images)
                        loss = criterion(pred, masks)
                        pred_softmax = F.softmax(pred, dim=1)
                        target_onehot = F.one_hot(masks, self.n_classes).permute(0, 3, 1, 2).float()
                        dice_loss_val = 1 - multiclass_dice(pred.argmax(dim=1), masks, self.n_classes)
                        loss = loss + dice_loss_val
                    optimizer.zero_grad()
                    amp_scaler.scale(loss).backward()
                    amp_scaler.step(optimizer)
                    amp_scaler.update()
                    epoch_loss += loss.item()
                    if (i + 1) % 50 == 0:
                        self._log(f"Epoch [{epoch+1}/{epochs}] Batch [{i+1}/{len(train_loader)}] Loss: {loss.item():.4f}", "info", log_callback)
                avg_loss = epoch_loss / len(train_loader)
                model.eval()
                val_dice = 0
                with torch.no_grad():
                    for batch in val_loader:
                        images = batch['image'].to(device, dtype=torch.float32, memory_format=torch.channels_last)
                        masks = batch['mask'].to(device)
                        pred = model(images)
                        val_dice += multiclass_dice(pred.argmax(dim=1), masks, self.n_classes).item()
                val_dice /= len(val_loader)
                scheduler.step(val_dice)
                self._log(f"Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.4f}, Val Dice: {val_dice:.4f}", "info", log_callback)
                if progress_callback:
                    progress_callback(epoch + 1, epochs)
                if val_dice > best_dice:
                    best_dice = val_dice
                    model_path = os.path.join(output_dir, 'unet_best.pth')
                    torch.save({'model_state_dict': model.state_dict(), 'mask_values': train_dataset.mask_values}, model_path)
                    self._log(f"保存最佳模型 (Dice: {best_dice:.4f})", "info", log_callback)
            final_path = os.path.join(output_dir, 'unet_final.pth')
            torch.save({'model_state_dict': model.state_dict(), 'mask_values': train_dataset.mask_values}, final_path)
            training_time = time.time() - start_time
            self._log(f"训练完成,耗时 {training_time:.2f} 秒", "info", log_callback)
            return {'status': 'success', 'model_path': final_path, 'final_loss': avg_loss, 'training_time': training_time, 'best_dice': best_dice}
        except Exception as e:
            self._log(f"训练失败: {str(e)}", "error", log_callback)
            import traceback
            return {'status': 'failed', 'error': str(e), 'traceback': traceback.format_exc()}
    def evaluate(self, model_path: str, dataset_path: str, subset: str = 'test', progress_callback: Optional[Callable] = None, log_callback: Optional[Callable] = None) -> Dict:
        try:
            start_time = time.time()
            self._log(f"开始评估U-Net模型在 {subset} 集上", "info", log_callback)
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            yolo_seg_to_masks(dataset_path, subset)
            dataset = EggSegDataset(
                Path(dataset_path) / 'images' / subset,
                Path(dataset_path) / 'masks' / subset,
                self.img_size
            )
            loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4)
            model = UNet(n_channels=self.n_channels, n_classes=self.n_classes, bilinear=True)
            checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(device)
            model.to(memory_format=torch.channels_last)
            model.eval()
            self._log(f"模型加载完成,开始评估 {len(dataset)} 张图像", "info", log_callback)
            total_dice = 0
            class_dice = {name: 0 for name in self.class_names[1:]}
            class_iou = {name: 0 for name in self.class_names[1:]}
            class_precision = {name: [] for name in self.class_names[1:]}
            class_recall = {name: [] for name in self.class_names[1:]}
            with torch.no_grad():
                for i, batch in enumerate(loader):
                    if progress_callback:
                        progress_callback(i + 1, len(loader))
                    images = batch['image'].to(device, dtype=torch.float32, memory_format=torch.channels_last)
                    masks = batch['mask'].to(device)
                    pred = model(images)
                    pred_mask = pred.argmax(dim=1)
                    for c_idx, c_name in enumerate(self.class_names[1:], 1):
                        pred_c = (pred_mask == c_idx).float()
                        gt_c = (masks == c_idx).float()
                        intersection = (pred_c * gt_c).sum().item()
                        pred_sum = pred_c.sum().item()
                        gt_sum = gt_c.sum().item()
                        union = pred_sum + gt_sum - intersection
                        if gt_sum > 0 or pred_sum > 0:
                            dice = 2 * intersection / (pred_sum + gt_sum + 1e-5)
                            iou = intersection / (union + 1e-5)
                            class_dice[c_name] += dice
                            class_iou[c_name] += iou
                            if pred_sum > 0:
                                class_precision[c_name].append(intersection / pred_sum)
                            if gt_sum > 0:
                                class_recall[c_name].append(intersection / gt_sum)
                    total_dice += multiclass_dice(pred_mask, masks, self.n_classes).item()
            n_samples = len(loader)
            avg_dice = total_dice / n_samples
            mask_metrics = {
                'precision': np.mean([np.mean(v) if v else 0 for v in class_precision.values()]),
                'recall': np.mean([np.mean(v) if v else 0 for v in class_recall.values()]),
                'mAP50': avg_dice,
                'per_class': {}
            }
            for c_name in self.class_names[1:]:
                mask_metrics['per_class'][c_name] = {
                    'precision': np.mean(class_precision[c_name]) if class_precision[c_name] else 0,
                    'recall': np.mean(class_recall[c_name]) if class_recall[c_name] else 0,
                    'AP': class_dice[c_name] / n_samples,
                    'IoU': class_iou[c_name] / n_samples
                }
            evaluation_time = time.time() - start_time
            self._log(f"评估完成,耗时 {evaluation_time:.2f} 秒", "info", log_callback)
            self._log(f"Mask - Precision: {mask_metrics['precision']:.3f}, Recall: {mask_metrics['recall']:.3f}, Dice: {avg_dice:.3f}", "info", log_callback)
            return {
                'status': 'success',
                'mask_metrics': mask_metrics,
                'supported_metrics': ['mask'],
                'evaluation_time': evaluation_time
            }
        except Exception as e:
            self._log(f"评估失败: {str(e)}", "error", log_callback)
            import traceback
            return {'status': 'failed', 'error': str(e), 'traceback': traceback.format_exc()}
    def predict(self, model_path: str, image_path: str, output_path: str, log_callback: Optional[Callable] = None) -> Dict:
        try:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            model = UNet(n_channels=self.n_channels, n_classes=self.n_classes, bilinear=True)
            checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(device)
            model.eval()
            img = Image.open(image_path).convert('RGB')
            orig_size = img.size
            img_resized = img.resize((self.img_size, self.img_size), Image.BICUBIC)
            img_np = np.array(img_resized).transpose((2, 0, 1)) / 255.0
            img_tensor = torch.as_tensor(img_np).float().unsqueeze(0).to(device)
            start_time = time.time()
            with torch.no_grad():
                pred = model(img_tensor)
                pred_mask = pred.argmax(dim=1).squeeze(0).cpu().numpy()
            inference_time = time.time() - start_time
            pred_mask_resized = cv2.resize(pred_mask.astype(np.uint8), orig_size, interpolation=cv2.INTER_NEAREST)
            if output_path:
                cv2.imwrite(output_path, pred_mask_resized)
            return {'status': 'success', 'mask': pred_mask_resized, 'inference_time': inference_time}
        except Exception as e:
            import traceback
            return {'status': 'failed', 'error': str(e), 'traceback': traceback.format_exc()}
    def get_model_info(self) -> Dict:
        return {
            'name': 'U-Net',
            'version': '1.0',
            'supported_tasks': ['segmentation'],
            'supported_metrics': ['mask'],
            'framework': 'pytorch',
            'description': 'U-Net语义分割模型 (仅支持Mask指标)'
        }
