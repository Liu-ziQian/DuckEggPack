import os
import sys
import time
import numpy as np
import cv2
import torch
from typing import Dict, Optional, Callable

sys.path.insert(0, '/home/lzq/Duck_Project/SC3Net/yolov13-main')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.model_interface import ModelInterface


class YOLOSegAdapter(ModelInterface):
    
    def __init__(self, config: Dict):
        super().__init__(config)
        self.class_names = config.get('class_names', ['egg', 'barrier'])
        self.imgsz = config.get('imgsz', 1280)
        self.conf = config.get('conf', 0.25)
    
    def train(self, dataset_path: str, epochs: int, batch_size: int, 
              learning_rate: float, output_dir: str,
              progress_callback: Optional[Callable] = None,
              log_callback: Optional[Callable] = None) -> Dict:
        return {
            'status': 'failed',
            'error': 'YOLO训练请使用ultralytics命令行工具'
        }
    
    def evaluate(self, model_path: str, dataset_path: str, subset: str = 'test',
                 progress_callback: Optional[Callable] = None,
                 log_callback: Optional[Callable] = None) -> Dict:
        try:
            from ultralytics import YOLO
            
            if log_callback:
                log_callback(f'加载YOLO模型: {model_path}')
            
            model = YOLO(model_path)
            
            data_yaml = os.path.join(dataset_path, 'egg-data.yaml')
            if not os.path.exists(data_yaml):
                data_yaml = os.path.join(dataset_path, 'data.yaml')
            
            if log_callback:
                log_callback(f'开始评估，数据集: {data_yaml}')
            
            results = model.val(data=data_yaml, split=subset, verbose=False)
            
            mask_metrics = {
                'precision': float(results.seg.mp) if hasattr(results, 'seg') else 0.0,
                'recall': float(results.seg.mr) if hasattr(results, 'seg') else 0.0,
                'mAP50': float(results.seg.map50) if hasattr(results, 'seg') else 0.0,
                'per_class': {}
            }
            
            if hasattr(results, 'seg') and hasattr(results.seg, 'ap_class_index'):
                for i, class_idx in enumerate(results.seg.ap_class_index):
                    class_name = self.class_names[int(class_idx)] if int(class_idx) < len(self.class_names) else f'class_{class_idx}'
                    mask_metrics['per_class'][class_name] = {
                        'precision': float(results.seg.p[i]) if i < len(results.seg.p) else 0.0,
                        'recall': float(results.seg.r[i]) if i < len(results.seg.r) else 0.0,
                        'AP': float(results.seg.ap50[i]) if i < len(results.seg.ap50) else 0.0
                    }
            
            box_metrics = {
                'precision': float(results.box.mp) if hasattr(results, 'box') else 0.0,
                'recall': float(results.box.mr) if hasattr(results, 'box') else 0.0,
                'mAP50': float(results.box.map50) if hasattr(results, 'box') else 0.0,
                'per_class': {}
            }
            
            return {
                'status': 'success',
                'mask_metrics': mask_metrics,
                'box_metrics': box_metrics,
                'supported_metrics': ['box', 'mask']
            }
            
        except Exception as e:
            import traceback
            return {
                'status': 'failed',
                'error': str(e),
                'traceback': traceback.format_exc()
            }
    
    def predict(self, model_path: str, image_path: str, output_path: str,
                log_callback: Optional[Callable] = None) -> Dict:
        try:
            from ultralytics import YOLO
            
            if log_callback:
                log_callback(f'加载YOLO模型: {model_path}')
            
            model = YOLO(model_path)
            
            if log_callback:
                log_callback(f'推理图片: {image_path}')
            
            start_time = time.time()
            results = model.predict(
                source=image_path,
                imgsz=self.imgsz,
                conf=self.conf,
                save=False,
                verbose=False
            )
            inference_time = time.time() - start_time
            
            detections = []
            result = results[0]
            
            if result.masks is not None:
                masks = result.masks.data.cpu().numpy()
                boxes = result.boxes
                
                for i in range(len(masks)):
                    mask = masks[i]
                    class_id = int(boxes.cls[i].item()) + 1
                    confidence = float(boxes.conf[i].item())
                    
                    orig_h, orig_w = result.orig_shape
                    mask_resized = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                    
                    detections.append({
                        'class': class_id,
                        'confidence': confidence,
                        'mask': mask_resized > 0.5
                    })
            
            if log_callback:
                log_callback(f'推理完成，检测到 {len(detections)} 个目标，耗时 {inference_time:.3f}s')
            
            return {
                'status': 'success',
                'detections': detections,
                'inference_time': inference_time
            }
            
        except Exception as e:
            import traceback
            if log_callback:
                log_callback(f'推理失败: {str(e)}', 'error')
            return {
                'status': 'failed',
                'error': str(e),
                'traceback': traceback.format_exc()
            }
    
    def get_model_info(self) -> Dict:
        return {
            'name': 'YOLOv13-seg',
            'version': '13.0',
            'supported_tasks': ['detection', 'segmentation'],
            'supported_metrics': ['box', 'mask'],
            'framework': 'pytorch'
        }
