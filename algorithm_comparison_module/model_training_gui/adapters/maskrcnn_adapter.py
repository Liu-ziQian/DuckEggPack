import os
import sys
import json
import time
import numpy as np
import cv2
from typing import Dict, Optional, Callable, List
sys.path.append('/home/lzq/Duck_Project/Mask_RCNN-master')
from mrcnn.config import Config
from mrcnn import model as modellib, utils
from core.model_interface import ModelInterface
from core.metrics import calculate_box_metrics, calculate_mask_metrics
from utils.data_converter import YOLOToCOCOConverter
class EggConfig(Config):
    NAME = "egg"
    IMAGES_PER_GPU = 2
    NUM_CLASSES = 1 + 2
    STEPS_PER_EPOCH = 100
    DETECTION_MIN_CONFIDENCE = 0.5
    BACKBONE = "resnet101"
    IMAGE_MIN_DIM = 512
    IMAGE_MAX_DIM = 512
class EggDataset(utils.Dataset):
    def __init__(self, dataset_path, class_names):
        super().__init__()
        self.dataset_path = dataset_path
        self.class_names = class_names
    def load_egg(self, subset):
        for idx, name in enumerate(self.class_names):
            self.add_class("egg", idx + 1, name)
        json_path = os.path.join(self.dataset_path, 'annotations', f'instances_{subset}.json')
        with open(json_path, 'r') as f:
            coco_data = json.load(f)
        for img_info in coco_data['images']:
            self.add_image("egg", image_id=img_info['id'], path=os.path.join(self.dataset_path, 'images', subset, img_info['file_name']), width=img_info['width'], height=img_info['height'], annotations=[a for a in coco_data['annotations'] if a['image_id'] == img_info['id']])
    def load_mask(self, image_id):
        image_info = self.image_info[image_id]
        if image_info["source"] != "egg":
            return super(self.__class__, self).load_mask(image_id)
        annotations = image_info['annotations']
        instance_masks = []
        class_ids = []
        for annotation in annotations:
            mask = np.zeros([image_info["height"], image_info["width"]], dtype=np.uint8)
            for segmentation in annotation['segmentation']:
                poly = np.array(segmentation).reshape(-1, 2)
                cv2.fillPoly(mask, [poly.astype(np.int32)], 1)
            instance_masks.append(mask)
            class_ids.append(annotation['category_id'])
        if len(instance_masks) > 0:
            mask = np.stack(instance_masks, axis=2).astype(np.bool_)
        else:
            mask = np.zeros([image_info["height"], image_info["width"], 0], dtype=np.bool_)
        class_ids = np.array(class_ids, dtype=np.int32)
        return mask, class_ids
    def image_reference(self, image_id):
        info = self.image_info[image_id]
        if info["source"] == "egg":
            return info["path"]
        else:
            super(self.__class__, self).image_reference(image_id)
class MaskRCNNAdapter(ModelInterface):
    def __init__(self, config: Dict):
        super().__init__(config)
        self.mrcnn_config = EggConfig()
        self.mrcnn_config.STEPS_PER_EPOCH = config.get('steps_per_epoch', 100)
        self.mrcnn_config.DETECTION_MIN_CONFIDENCE = config.get('detection_min_confidence', 0.5)
    def train(self, dataset_path: str, epochs: int, batch_size: int, learning_rate: float, output_dir: str, progress_callback: Optional[Callable] = None, log_callback: Optional[Callable] = None) -> Dict:
        try:
            start_time = time.time()
            self._log("开始训练Mask R-CNN模型", "info", log_callback)
            os.makedirs(output_dir, exist_ok=True)
            self._log("转换YOLO数据集为COCO格式", "info", log_callback)
            converter = YOLOToCOCOConverter(dataset_path)
            converter.convert_subset('train')
            converter.convert_subset('val')
            self._log("加载训练数据", "info", log_callback)
            with open(os.path.join(dataset_path, 'egg-data.yaml'), 'r') as f:
                import yaml
                yaml_config = yaml.safe_load(f)
            class_names = yaml_config['names']
            dataset_train = EggDataset(dataset_path, class_names)
            dataset_train.load_egg('train')
            dataset_train.prepare()
            dataset_val = EggDataset(dataset_path, class_names)
            dataset_val.load_egg('val')
            dataset_val.prepare()
            self._log(f"训练集: {len(dataset_train.image_ids)} 张图像", "info", log_callback)
            self._log(f"验证集: {len(dataset_val.image_ids)} 张图像", "info", log_callback)
            self.mrcnn_config.LEARNING_RATE = learning_rate
            model = modellib.MaskRCNN(mode="training", config=self.mrcnn_config, model_dir=output_dir)
            self._log("从头开始训练(无预训练权重)", "info", log_callback)
            self._log(f"开始训练 {epochs} 轮", "info", log_callback)
            model.train(dataset_train, dataset_val, learning_rate=self.mrcnn_config.LEARNING_RATE, epochs=epochs, layers='heads')
            training_time = time.time() - start_time
            subdirs = [os.path.join(output_dir, d) for d in os.listdir(output_dir) if os.path.isdir(os.path.join(output_dir, d))]
            if subdirs:
                latest_dir = max(subdirs, key=os.path.getmtime)
                model_files = [f for f in os.listdir(latest_dir) if f.endswith('.weights.h5') or f.endswith('.h5')]
                model_path = os.path.join(latest_dir, model_files[-1]) if model_files else ""
            else:
                model_files = [f for f in os.listdir(output_dir) if f.endswith('.weights.h5') or f.endswith('.h5')]
                model_path = os.path.join(output_dir, model_files[-1]) if model_files else ""
            self._log(f"训练完成,耗时 {training_time:.2f} 秒", "info", log_callback)
            self._log(f"模型保存在: {model_path}", "info", log_callback)
            return {'status': 'success', 'model_path': model_path, 'final_loss': 0.0, 'training_time': training_time}
        except Exception as e:
            self._log(f"训练失败: {str(e)}", "error", log_callback)
            import traceback
            return {'status': 'failed', 'error': str(e), 'traceback': traceback.format_exc()}
    def evaluate(self, model_path: str, dataset_path: str, subset: str = 'test', progress_callback: Optional[Callable] = None, log_callback: Optional[Callable] = None) -> Dict:
        try:
            start_time = time.time()
            self._log(f"开始评估Mask R-CNN模型在 {subset} 集上", "info", log_callback)
            converter = YOLOToCOCOConverter(dataset_path)
            converter.convert_subset(subset)
            with open(os.path.join(dataset_path, 'egg-data.yaml'), 'r') as f:
                import yaml
                yaml_config = yaml.safe_load(f)
            class_names = yaml_config['names']
            dataset_test = EggDataset(dataset_path, class_names)
            dataset_test.load_egg(subset)
            dataset_test.prepare()
            inference_config = EggConfig()
            inference_config.GPU_COUNT = 1
            inference_config.IMAGES_PER_GPU = 1
            model = modellib.MaskRCNN(mode="inference", config=inference_config, model_dir=os.path.dirname(model_path))
            model.load_weights(model_path, by_name=True)
            self._log(f"模型加载完成,开始评估 {len(dataset_test.image_ids)} 张图像", "info", log_callback)
            all_predictions_box = []
            all_predictions_mask = []
            all_ground_truths_box = []
            all_ground_truths_mask = []
            for i, image_id in enumerate(dataset_test.image_ids):
                if progress_callback:
                    progress_callback(i + 1, len(dataset_test.image_ids))
                image = dataset_test.load_image(image_id)
                gt_mask, gt_class_ids = dataset_test.load_mask(image_id)
                results = model.detect([image], verbose=0)[0]
                pred_boxes_img = []
                pred_masks_img = []
                for j in range(len(results['class_ids'])):
                    bbox = results['rois'][j]
                    pred_boxes_img.append({'class': class_names[results['class_ids'][j] - 1], 'confidence': results['scores'][j], 'bbox': [bbox[1], bbox[0], bbox[3], bbox[2]]})
                    pred_masks_img.append({'class': class_names[results['class_ids'][j] - 1], 'confidence': results['scores'][j], 'mask': results['masks'][:, :, j]})
                all_predictions_box.append(pred_boxes_img)
                all_predictions_mask.append(pred_masks_img)
                gt_boxes_img = []
                gt_masks_img = []
                for j in range(gt_mask.shape[2]):
                    y_indices, x_indices = np.where(gt_mask[:, :, j])
                    if len(y_indices) > 0:
                        y1, y2 = np.min(y_indices), np.max(y_indices)
                        x1, x2 = np.min(x_indices), np.max(x_indices)
                        gt_boxes_img.append({'class': class_names[gt_class_ids[j] - 1], 'bbox': [x1, y1, x2, y2]})
                        gt_masks_img.append({'class': class_names[gt_class_ids[j] - 1], 'mask': gt_mask[:, :, j]})
                all_ground_truths_box.append(gt_boxes_img)
                all_ground_truths_mask.append(gt_masks_img)
            self._log("计算评估指标", "info", log_callback)
            box_metrics = calculate_box_metrics(all_predictions_box, all_ground_truths_box, class_names)
            mask_metrics = calculate_mask_metrics(all_predictions_mask, all_ground_truths_mask, class_names)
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
            inference_config = EggConfig()
            inference_config.GPU_COUNT = 1
            inference_config.IMAGES_PER_GPU = 1
            model = modellib.MaskRCNN(mode="inference", config=inference_config, model_dir=os.path.dirname(model_path))
            model.load_weights(model_path, by_name=True)
            image = cv2.imread(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            start_time = time.time()
            results = model.detect([image], verbose=0)[0]
            inference_time = time.time() - start_time
            detections = []
            for i in range(len(results['class_ids'])):
                bbox = results['rois'][i]
                detections.append({'class': results['class_ids'][i], 'confidence': float(results['scores'][i]), 'bbox': [int(bbox[1]), int(bbox[0]), int(bbox[3]), int(bbox[2])], 'mask': results['masks'][:, :, i]})
            return {'status': 'success', 'detections': detections, 'inference_time': inference_time}
        except Exception as e:
            import traceback
            return {'status': 'failed', 'error': str(e), 'traceback': traceback.format_exc()}
    def get_model_info(self) -> Dict:
        return {'name': 'Mask R-CNN', 'version': '2.0', 'supported_tasks': ['detection', 'segmentation'], 'supported_metrics': ['box', 'mask'], 'framework': 'tensorflow', 'description': 'Mask R-CNN实例分割模型'}
