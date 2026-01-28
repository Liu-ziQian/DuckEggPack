import os
import json
import cv2
import numpy as np
from pathlib import Path
def yolo_seg_to_coco(dataset_dir, subset='train'):
    dataset_dir = Path(dataset_dir)
    images_dir = dataset_dir / 'images' / subset
    labels_dir = dataset_dir / 'labels' / subset
    output_dir = dataset_dir / 'annotations'
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / f'instances_{subset}.json'
    if output_path.exists():
        print(f"COCO annotation already exists: {output_path}")
        return str(output_path)
    coco = {
        'images': [],
        'annotations': [],
        'categories': [
            {'id': 1, 'name': 'egg'},
            {'id': 2, 'name': 'barrier'}
        ]
    }
    ann_id = 1
    image_files = sorted([f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
    for img_id, img_name in enumerate(image_files, 1):
        img_path = images_dir / img_name
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        coco['images'].append({
            'id': img_id,
            'file_name': img_name,
            'width': w,
            'height': h
        })
        label_path = labels_dir / (Path(img_name).stem + '.txt')
        if not label_path.exists():
            continue
        with open(label_path, 'r') as f:
            lines = f.readlines()
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            class_id = int(parts[0]) + 1
            coords = list(map(float, parts[1:]))
            points = []
            for i in range(0, len(coords), 2):
                x = coords[i] * w
                y = coords[i+1] * h
                points.append([x, y])
            if len(points) < 3:
                continue
            points_np = np.array(points, dtype=np.float32)
            x_min, y_min = points_np.min(axis=0)
            x_max, y_max = points_np.max(axis=0)
            bbox_w = x_max - x_min
            bbox_h = y_max - y_min
            if bbox_w <= 0 or bbox_h <= 0:
                continue
            seg = [coord for point in points for coord in point]
            coco['annotations'].append({
                'id': ann_id,
                'image_id': img_id,
                'category_id': class_id,
                'segmentation': [seg],
                'area': float(bbox_w * bbox_h),
                'bbox': [float(x_min), float(y_min), float(bbox_w), float(bbox_h)],
                'iscrowd': 0
            })
            ann_id += 1
    with open(output_path, 'w') as f:
        json.dump(coco, f, indent=2)
    print(f"Created COCO annotation: {output_path}")
    print(f"  Images: {len(coco['images'])}, Annotations: {len(coco['annotations'])}")
    return str(output_path)
if __name__ == '__main__':
    dataset_dir = '/home/lzq/Duck_Project/SC3Net/egg_seg_split'
    for subset in ['train', 'val', 'test']:
        yolo_seg_to_coco(dataset_dir, subset)
