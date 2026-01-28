import os
import sys
import time
import numpy as np
import cv2
import torch
import gc
from typing import Dict, Optional, Callable, List
# sys.path.insert(0, '/home/lzq/Duck_Project/sam2-main')
# sys.path.insert(0, '/home/lzq/Duck_Project/SC3Net/yolov13-main')
current_dir = os.path.dirname(os.path.abspath(__file__))
algorithm_comparison_module_dir = os.path.dirname(os.path.dirname(current_dir))
sam2_path = os.path.join(algorithm_comparison_module_dir, 'sam2-main')
sc3net_path = os.path.join(algorithm_comparison_module_dir, 'SC3Net', 'yolov13-main')

if sam2_path not in sys.path:
    sys.path.insert(0, sam2_path)
if sc3net_path not in sys.path:
    sys.path.insert(0, sc3net_path)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.model_interface import ModelInterface
from utils.yolo_to_coco_converter import yolo_seg_to_coco
import json
class SAM2Adapter(ModelInterface):
    def __init__(self, config: Dict):
        super().__init__(config)
        self.class_names = config.get('class_names', ['egg', 'barrier'])
        # self.yolo_weights = '/home/lzq/Duck_Project/SC3Net/runs/segment/yolov13_egg_seg_1280/weights/best.pt'
        self.yolo_weights = os.path.join(algorithm_comparison_module_dir, 'SC3Net', 'runs', 'segment', 'yolov13_egg_seg_1280', 'weights', 'best.pt')
    def train(self, dataset_path: str, epochs: int, batch_size: int, learning_rate: float, output_dir: str, progress_callback: Optional[Callable] = None, log_callback: Optional[Callable] = None) -> Dict:
        self._log("SAM2不支持训练", "warning", log_callback)
        return {'status': 'not_supported'}
    def evaluate(self, model_path: str, dataset_path: str, subset: str = 'test', progress_callback: Optional[Callable] = None, log_callback: Optional[Callable] = None) -> Dict:
        try:
            start_time = time.time()
            self._log(f"评估 YOLO检测 + SAM2分割 ({subset}集)", "info", log_callback)
            yolo_seg_to_coco(dataset_path, subset)
            ann_path = os.path.join(dataset_path, 'annotations', f'instances_{subset}.json')
            with open(ann_path, 'r') as f:
                coco_data = json.load(f)
            images = coco_data['images']
            annotations = coco_data['annotations']
            categories = {c['id']: c['name'] for c in coco_data['categories']}
            img_anns = {}
            for ann in annotations:
                img_id = ann['image_id']
                if img_id not in img_anns:
                    img_anns[img_id] = []
                img_anns[img_id].append(ann)
            self._log("阶段1: YOLO检测", "info", log_callback)
            from ultralytics import YOLO
            yolo_model = YOLO(self.yolo_weights)
            all_detections = {}
            for i, img_info in enumerate(images):
                img_path = os.path.join(dataset_path, 'images', subset, img_info['file_name'])
                results = yolo_model(img_path, verbose=False)[0]
                dets = []
                if results.boxes is not None:
                    for j in range(len(results.boxes)):
                        box = results.boxes.xyxy[j].cpu().numpy().tolist()
                        cls_id = int(results.boxes.cls[j].cpu().item())
                        conf = float(results.boxes.conf[j].cpu().item())
                        cls_name = yolo_model.names[cls_id]
                        if cls_name in self.class_names:
                            dets.append({'box': box, 'class': cls_name, 'conf': conf})
                all_detections[img_info['id']] = dets
                if (i + 1) % 50 == 0:
                    self._log(f"  检测 {i+1}/{len(images)}", "info", log_callback)
            del yolo_model
            torch.cuda.empty_cache()
            gc.collect()
            self._log("阶段2: SAM2分割", "info", log_callback)
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            ckpt_dir = '/home/lzq/Duck_Project/sam2-main/checkpoints'
            ckpt_path = os.path.join(ckpt_dir, 'sam2.1_hiera_tiny.pt')
            cfg = 'configs/sam2.1/sam2.1_hiera_t.yaml'
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            sam2_model = build_sam2(cfg, ckpt_path, device=device)
            predictor = SAM2ImagePredictor(sam2_model)
            total_tp = {c: 0 for c in self.class_names}
            total_fp = {c: 0 for c in self.class_names}
            total_fn = {c: 0 for c in self.class_names}
            for i, img_info in enumerate(images):
                if progress_callback:
                    progress_callback(i + 1, len(images))
                img_path = os.path.join(dataset_path, 'images', subset, img_info['file_name'])
                image = cv2.imread(img_path)
                if image is None:
                    continue
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                h, w = image.shape[:2]
                predictor.set_image(image_rgb)
                dets = all_detections.get(img_info['id'], [])
                img_id = img_info['id']
                gt_list = img_anns.get(img_id, [])
                gt_matched = [False] * len(gt_list)
                for det in dets:
                    box = np.array(det['box'])
                    cls_name = det['class']
                    masks, scores, _ = predictor.predict(box=box, multimask_output=True)
                    pred_mask = masks[np.argmax(scores)]
                    best_iou = 0
                    best_gt_idx = -1
                    for gt_idx, ann in enumerate(gt_list):
                        if gt_matched[gt_idx]:
                            continue
                        gt_cat = categories.get(ann['category_id'], '')
                        if gt_cat != cls_name:
                            continue
                        gt_mask = np.zeros((h, w), dtype=np.uint8)
                        for seg in ann['segmentation']:
                            poly = np.array(seg).reshape(-1, 2).astype(np.int32)
                            cv2.fillPoly(gt_mask, [poly], 1)
                        intersection = np.logical_and(pred_mask, gt_mask).sum()
                        union = np.logical_or(pred_mask, gt_mask).sum()
                        iou = intersection / (union + 1e-7)
                        if iou > best_iou:
                            best_iou = iou
                            best_gt_idx = gt_idx
                    if best_iou >= 0.5 and best_gt_idx >= 0:
                        total_tp[cls_name] += 1
                        gt_matched[best_gt_idx] = True
                    else:
                        total_fp[cls_name] += 1
                    del masks
                for gt_idx, ann in enumerate(gt_list):
                    if not gt_matched[gt_idx]:
                        gt_cat = categories.get(ann['category_id'], '')
                        if gt_cat in self.class_names:
                            total_fn[gt_cat] += 1
                predictor.reset_predictor()
                del image, image_rgb
                torch.cuda.empty_cache()
                if (i + 1) % 20 == 0:
                    self._log(f"  分割 {i+1}/{len(images)}", "info", log_callback)
            all_tp = sum(total_tp.values())
            all_fp = sum(total_fp.values())
            all_fn = sum(total_fn.values())
            precision = all_tp / (all_tp + all_fp) if (all_tp + all_fp) > 0 else 0.0
            recall = all_tp / (all_tp + all_fn) if (all_tp + all_fn) > 0 else 0.0
            per_class = {}
            for c in self.class_names:
                tp, fp, fn = total_tp[c], total_fp[c], total_fn[c]
                p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                per_class[c] = {'precision': p, 'recall': r, 'AP': p * r, 'tp': tp, 'fp': fp, 'fn': fn}
            mask_metrics = {'precision': precision, 'recall': recall, 'mAP50': precision * recall, 'per_class': per_class}
            evaluation_time = time.time() - start_time
            self._log(f"完成! P={precision:.3f} R={recall:.3f} mAP50={precision*recall:.3f}", "info", log_callback)
            return {'status': 'success', 'mask_metrics': mask_metrics, 'supported_metrics': ['mask'], 'evaluation_time': evaluation_time}
        except Exception as e:
            self._log(f"评估失败: {str(e)}", "error", log_callback)
            import traceback
            return {'status': 'failed', 'error': str(e), 'traceback': traceback.format_exc()}
    def _log(self, message: str, level: str = 'info', log_callback: Optional[Callable] = None):
        if log_callback:
            log_callback(message, level)
    
    def predict(self, model_path: str, image_path: str, output_path: str, log_callback: Optional[Callable] = None) -> Dict:
        try:
            start_time = time.time()
            
            # 1. YOLO Detection
            self._log(f"加载YOLO模型: {self.yolo_weights}", "info", log_callback)
            from ultralytics import YOLO
            yolo_model = YOLO(self.yolo_weights)
            
            self._log(f"加载图片: {image_path}", "info", log_callback)
            image = cv2.imread(image_path)
            if image is None:
                return {'status': 'failed', 'error': f'无法加载图片: {image_path}'}
            
            # Run YOLO inference
            results = yolo_model(image_path, verbose=False)[0]
            detections = []
            if results.boxes is not None:
                for j in range(len(results.boxes)):
                    box = results.boxes.xyxy[j].cpu().numpy().tolist()
                    cls_id = int(results.boxes.cls[j].cpu().item())
                    conf = float(results.boxes.conf[j].cpu().item())
                    cls_name = yolo_model.names[cls_id]
                    
                    # Map class name to ID (assuming 1-based indexing for GUI consistency)
                    # egg -> 1, barrier -> 2
                    gui_cls_id = 1 if cls_name == 'egg' else 2
                    
                    if cls_name in self.class_names:
                        detections.append({
                            'box': box,
                            'class': gui_cls_id,
                            'class_name': cls_name,
                            'confidence': conf
                        })
            
            self._log(f"YOLO检测完成，找到 {len(detections)} 个目标", "info", log_callback)
            del yolo_model
            torch.cuda.empty_cache()
            
            # 2. SAM2 Segmentation
            if detections:
                self._log(f"加载SAM2模型: {model_path}", "info", log_callback)
                from sam2.build_sam import build_sam2
                from sam2.sam2_image_predictor import SAM2ImagePredictor
                
                ckpt_dir = '/home/lzq/Duck_Project/sam2-main/checkpoints'
                cfg = 'configs/sam2.1/sam2.1_hiera_t.yaml'
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                
                sam2_model = build_sam2(cfg, model_path, device=device)
                predictor = SAM2ImagePredictor(sam2_model)
                
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                predictor.set_image(image_rgb)
                
                self._log("生成SAM2分割掩码...", "info", log_callback)
                
                for det in detections:
                    box = np.array(det['box'])
                    masks, scores, _ = predictor.predict(box=box, multimask_output=True)
                    # Select the mask with the highest score
                    best_mask_idx = np.argmax(scores)
                    det['mask'] = masks[best_mask_idx]
                    det['mask_score'] = float(scores[best_mask_idx])
                
                del sam2_model, predictor
                torch.cuda.empty_cache()
                gc.collect()
            
            inference_time = time.time() - start_time
            self._log(f"推理完成，耗时 {inference_time:.3f}s", "info", log_callback)
            
            return {
                'status': 'success',
                'detections': detections,
                'inference_time': inference_time
            }
            
        except Exception as e:
            self._log(f"推理失败: {str(e)}", "error", log_callback)
            import traceback
            return {
                'status': 'failed',
                'error': str(e),
                'traceback': traceback.format_exc()
            }
    def get_model_info(self) -> Dict:
        return {'name': 'YOLO+SAM2', 'version': '2.1', 'supported_tasks': ['segmentation'], 'supported_metrics': ['mask'], 'framework': 'pytorch', 'description': 'YOLOv13检测 + SAM2分割'}



