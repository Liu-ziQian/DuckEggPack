import os
import cv2
import numpy as np
from pathlib import Path
def yolo_seg_to_masks(dataset_path, subset='train'):
    dataset_path = Path(dataset_path)
    images_dir = dataset_path / 'images' / subset
    labels_dir = dataset_path / 'labels' / subset
    masks_dir = dataset_path / 'masks' / subset
    masks_dir.mkdir(parents=True, exist_ok=True)
    image_files = sorted([f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
    converted = 0
    for img_name in image_files:
        img_path = images_dir / img_name
        label_path = labels_dir / (Path(img_name).stem + '.txt')
        mask_path = masks_dir / (Path(img_name).stem + '.png')
        if mask_path.exists():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        if label_path.exists():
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
                if len(points) >= 3:
                    poly = np.array(points, dtype=np.int32)
                    cv2.fillPoly(mask, [poly], class_id)
        cv2.imwrite(str(mask_path), mask)
        converted += 1
    print(f"Converted {converted} masks for {subset} subset")
    return str(masks_dir)
if __name__ == '__main__':
    dataset_path = '/home/lzq/Duck_Project/SC3Net/egg_seg_split'
    for subset in ['train', 'val', 'test']:
        yolo_seg_to_masks(dataset_path, subset)
