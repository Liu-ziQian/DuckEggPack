#!/usr/bin/env python3
import sys
import os
sys.path = [p for p in sys.path if '.local' not in p]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
unet_path = os.path.join(parent_dir, 'Pytorch-UNet-master')
if os.path.exists(unet_path) and unet_path not in sys.path:
    sys.path.insert(0, unet_path)
    print(f"Added UNet path: {unet_path}")
sam2_path = os.path.join(parent_dir, 'sam2-main')
if os.path.exists(sam2_path) and sam2_path not in sys.path:
    sys.path.insert(0, sam2_path)
    print(f"Added SAM2 path: {sam2_path}")


sc3net_path = os.path.join(parent_dir, 'SC3Net', 'yolov13-main')
if os.path.exists(sc3net_path) and sc3net_path not in sys.path:
    sys.path.insert(0, sc3net_path)
    print(f"Added SC3Net path: {sc3net_path}")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'  

from main import main

if __name__ == '__main__':
    main()
