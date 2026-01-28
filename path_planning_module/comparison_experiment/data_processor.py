import os
import sys
import cv2
import numpy as np
import pickle
import hashlib
from typing import List, Tuple, Dict, Optional, Callable
sys.path.insert(0, '/home/lzq/Duck_Project/SC3Net/yolov13-main')
class DataProcessor:
    def __init__(self, model_path: str, imgsz: int = 1280, conf: float = 0.25, cache_dir: str = None):
        self.model_path = model_path
        self.imgsz = imgsz
        self.conf = conf
        self.model = None
        self.class_names = ['egg', 'barrier']
        self.cache_dir = cache_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'inference_cache')
        self.cache_data = {}
    def load_model(self):
        from ultralytics import YOLO
        self.model = YOLO(self.model_path)
        return True
    def _get_cache_path(self) -> str:
        model_hash = hashlib.md5(self.model_path.encode()).hexdigest()[:8]
        return os.path.join(self.cache_dir, f'cache_{model_hash}_conf{self.conf}.pkl')
    def load_cache(self) -> bool:
        cache_path = self._get_cache_path()
        if os.path.exists(cache_path):
            with open(cache_path, 'rb') as f:
                self.cache_data = pickle.load(f)
            return True
        return False
    def save_cache(self):
        if not os.path.exists(self.cache_dir):
            os.makedirs(self.cache_dir)
        cache_path = self._get_cache_path()
        with open(cache_path, 'wb') as f:
            pickle.dump(self.cache_data, f)
    def preprocess_all_images(self, image_paths: List[str], progress_callback: Callable = None) -> int:
        if self.model is None:
            self.load_model()
        processed = 0
        total = len(image_paths)
        for idx, image_path in enumerate(image_paths):
            filename = os.path.basename(image_path)
            if filename not in self.cache_data:
                data = self._run_inference(image_path)
                self.cache_data[filename] = {
                    'egg_centers': data['egg_centers'],
                    'obstacle_mask': data['obstacle_mask'],
                    'image_shape': data['image_shape'],
                    'egg_count': data['egg_count'],
                    'barrier_count': data['barrier_count']
                }
                processed += 1
            if progress_callback:
                progress_callback(idx + 1, total, filename)
        self.save_cache()
        return processed
    def _run_inference(self, image_path: str) -> Dict:
        results = self.model.predict(
            source=image_path,
            imgsz=self.imgsz,
            conf=self.conf,
            save=False,
            verbose=False,
            device=0
        )
        result = results[0]
        orig_h, orig_w = result.orig_shape
        egg_centers = []
        obstacle_mask = np.zeros((orig_h, orig_w), dtype=bool)
        egg_count = 0
        barrier_count = 0
        if result.masks is not None:
            masks = result.masks.data.cpu().numpy()
            boxes = result.boxes
            for i in range(len(masks)):
                mask = masks[i]
                class_id = int(boxes.cls[i].item())
                mask_resized = cv2.resize(mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
                binary_mask = mask_resized > 0.5
                if class_id == 0:
                    ys, xs = np.where(binary_mask)
                    if len(xs) > 0 and len(ys) > 0:
                        center_x = int(np.mean(xs))
                        center_y = int(np.mean(ys))
                        egg_centers.append((center_y, center_x))
                        egg_count += 1
                elif class_id == 1:
                    obstacle_mask = np.logical_or(obstacle_mask, binary_mask)
                    barrier_count += 1
        return {
            'egg_centers': egg_centers,
            'obstacle_mask': obstacle_mask,
            'image_shape': (orig_h, orig_w),
            'egg_count': egg_count,
            'barrier_count': barrier_count,
            'image_path': image_path
        }
    def process_image(self, image_path: str) -> Dict:
        filename = os.path.basename(image_path)
        if filename in self.cache_data:
            cached = self.cache_data[filename]
            return {
                'egg_centers': cached['egg_centers'],
                'obstacle_mask': cached['obstacle_mask'],
                'image_shape': cached['image_shape'],
                'egg_count': cached['egg_count'],
                'barrier_count': cached['barrier_count'],
                'image_path': image_path
            }
        if self.model is None:
            self.load_model()
        data = self._run_inference(image_path)
        self.cache_data[filename] = {
            'egg_centers': data['egg_centers'],
            'obstacle_mask': data['obstacle_mask'],
            'image_shape': data['image_shape'],
            'egg_count': data['egg_count'],
            'barrier_count': data['barrier_count']
        }
        return data
    def get_cache_stats(self) -> Dict:
        return {
            'cached_images': len(self.cache_data),
            'cache_path': self._get_cache_path(),
            'cache_exists': os.path.exists(self._get_cache_path())
        }
    def clear_cache(self):
        self.cache_data = {}
        cache_path = self._get_cache_path()
        if os.path.exists(cache_path):
            os.remove(cache_path)
    def get_density_category(self, egg_count: int) -> str:
        if egg_count <= 9:
            return 'low'
        elif egg_count <= 15:
            return 'medium'
        else:
            return 'high'
    def get_validation_images(self, val_dir: str) -> List[str]:
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG']
        images = []
        for filename in os.listdir(val_dir):
            ext = os.path.splitext(filename)[1]
            if ext in image_extensions:
                images.append(os.path.join(val_dir, filename))
        return sorted(images)
    def visualize_results(self, image_path: str, egg_centers: List[Tuple[int, int]],
                         obstacle_mask: np.ndarray, path: List[Tuple[int, int]] = None,
                         sequence: List[int] = None) -> np.ndarray:
        image = cv2.imread(image_path)
        if image is None:
            return None
        overlay = image.copy()
        overlay[obstacle_mask] = [0, 0, 200]
        image = cv2.addWeighted(overlay, 0.4, image, 0.6, 0)
        for i, center in enumerate(egg_centers):
            row, col = center
            cv2.circle(image, (col, row), 10, (0, 255, 0), -1)
            if sequence is not None:
                try:
                    order = sequence.index(i) + 1
                    cv2.putText(image, str(order), (col - 5, row + 5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                except ValueError:
                    pass
        if path is not None and len(path) > 1:
            for i in range(len(path) - 1):
                pt1 = (path[i][1], path[i][0])
                pt2 = (path[i+1][1], path[i+1][0])
                cv2.line(image, pt1, pt2, (255, 0, 0), 2)
        return image
