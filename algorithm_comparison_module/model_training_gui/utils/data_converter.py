import os
import json
import cv2
import numpy as np
import yaml
from typing import Dict, List, Tuple
from datetime import datetime


class YOLOToCOCOConverter:

    def __init__(self, dataset_path: str):

        self.dataset_path = dataset_path
        self.yaml_path = os.path.join(dataset_path, 'egg-data.yaml')


        with open(self.yaml_path, 'r', encoding='utf-8') as f:
            self.yaml_config = yaml.safe_load(f)

        self.class_names = self.yaml_config['names']
        self.num_classes = self.yaml_config['nc']

    def convert_subset(self, subset: str = 'train', output_path: str = None) -> str:

      
        image_dir = os.path.join(self.dataset_path, 'images', subset)
        label_dir = os.path.join(self.dataset_path, 'labels', subset)

        if output_path is None:
            anno_dir = os.path.join(self.dataset_path, 'annotations')
            os.makedirs(anno_dir, exist_ok=True)
            output_path = os.path.join(anno_dir, f'instances_{subset}.json')
        if os.path.exists(output_path):
            return output_path

        coco_data = {
            'info': {
                'description': f'Egg Segmentation Dataset - {subset}',
                'version': '1.0',
                'year': datetime.now().year,
                'date_created': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            },
            'licenses': [],
            'categories': [],
            'images': [],
            'annotations': []
        }

        for idx, name in enumerate(self.class_names):
            coco_data['categories'].append({
                'id': idx + 1,
                'name': name,
                'supercategory': 'object'
            })

        image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        image_id = 1
        annotation_id = 1

        for image_file in image_files:
            image_path = os.path.join(image_dir, image_file)
            label_path = os.path.join(label_dir, os.path.splitext(image_file)[0] + '.txt')

            img = cv2.imread(image_path)
            if img is None:
                continue

            height, width = img.shape[:2]

            coco_data['images'].append({
                'id': image_id,
                'file_name': image_file,
                'width': width,
                'height': height
            })

            if os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) < 5:
                            continue

                        class_id = int(parts[0])
                        coords = list(map(float, parts[1:]))

                        polygon = []
                        for i in range(0, len(coords), 2):
                            x = coords[i] * width
                            y = coords[i + 1] * height
                            polygon.extend([x, y])

                        x_coords = [polygon[i] for i in range(0, len(polygon), 2)]
                        y_coords = [polygon[i] for i in range(1, len(polygon), 2)]
                        x_min, x_max = min(x_coords), max(x_coords)
                        y_min, y_max = min(y_coords), max(y_coords)
                        bbox_width = x_max - x_min
                        bbox_height = y_max - y_min

                        area = self._calculate_polygon_area(polygon)

                        coco_data['annotations'].append({
                            'id': annotation_id,
                            'image_id': image_id,
                            'category_id': class_id + 1,
                            'segmentation': [polygon],
                            'area': area,
                            'bbox': [x_min, y_min, bbox_width, bbox_height],
                            'iscrowd': 0
                        })
                        annotation_id += 1

            image_id += 1

        with open(output_path, 'w') as f:
            json.dump(coco_data, f, indent=2)

        return output_path

    def _calculate_polygon_area(self, polygon: List[float]) -> float:

        n = len(polygon) // 2
        area = 0.0
        for i in range(n):
            j = (i + 1) % n
            area += polygon[i * 2] * polygon[j * 2 + 1]
            area -= polygon[j * 2] * polygon[i * 2 + 1]
        return abs(area) / 2.0

    def polygon_to_mask(self, polygon: List[float], height: int, width: int) -> np.ndarray:

        mask = np.zeros((height, width), dtype=np.uint8)
        pts = np.array(polygon).reshape(-1, 2).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
        return mask


class YOLOToMaskConverter:

    def __init__(self, dataset_path: str):
        self.dataset_path = dataset_path
        self.yaml_path = os.path.join(dataset_path, 'egg-data.yaml')

        with open(self.yaml_path, 'r', encoding='utf-8') as f:
            self.yaml_config = yaml.safe_load(f)

        self.class_names = self.yaml_config['names']
        self.num_classes = self.yaml_config['nc']

    def convert_subset(self, subset: str = 'train', output_dir: str = None) -> str:

        image_dir = os.path.join(self.dataset_path, 'images', subset)
        label_dir = os.path.join(self.dataset_path, 'labels', subset)

        if output_dir is None:
            output_dir = os.path.join(self.dataset_path, 'masks', subset)
        os.makedirs(output_dir, exist_ok=True)

      
        image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

        for image_file in image_files:
            image_path = os.path.join(image_dir, image_file)
            label_path = os.path.join(label_dir, os.path.splitext(image_file)[0] + '.txt')

   
            img = cv2.imread(image_path)
            if img is None:
                continue

            height, width = img.shape[:2]

            mask = np.zeros((height, width), dtype=np.uint8)

            if os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) < 5:
                            continue

                        class_id = int(parts[0]) + 1  
                        coords = list(map(float, parts[1:]))

                        polygon = []
                        for i in range(0, len(coords), 2):
                            x = int(coords[i] * width)
                            y = int(coords[i + 1] * height)
                            polygon.append([x, y])

                        pts = np.array(polygon, dtype=np.int32)
                        cv2.fillPoly(mask, [pts], class_id)

            mask_path = os.path.join(output_dir, os.path.splitext(image_file)[0] + '.png')
            cv2.imwrite(mask_path, mask)

        return output_dir
