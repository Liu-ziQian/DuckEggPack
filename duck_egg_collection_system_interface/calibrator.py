import cv2
import numpy as np
import json
from typing import List, Tuple, Optional
class Calibrator:
    def __init__(self):
        self.scale_factor = None
        self.line1_length = 0.0
        self.line2_length = 0.0
        self.pixel_points = []
        self.origin_x = 0.0
        self.origin_y = 0.0
    def calibrate(self, pixel_points: List[Tuple[float, float]], line1_cm: float, line2_cm: float) -> bool:
        if len(pixel_points) != 4:
            return False
        if line1_cm <= 0 or line2_cm <= 0:
            return False
        self.pixel_points = pixel_points
        self.line1_length = line1_cm
        self.line2_length = line2_cm
        p1 = np.array(pixel_points[0])
        p2 = np.array(pixel_points[1])
        dist1_pix = np.linalg.norm(p2 - p1)
        p3 = np.array(pixel_points[2])
        p4 = np.array(pixel_points[3])
        dist2_pix = np.linalg.norm(p4 - p3)
        scale1 = dist1_pix / line1_cm
        scale2 = dist2_pix / line2_cm
        self.scale_factor = (scale1 + scale2) / 2.0
        return True
    def pixel_to_real(self, x: float, y: float) -> Optional[Tuple[float, float]]:
        if self.scale_factor is None or self.scale_factor == 0:
            return None
        real_x = (x - self.origin_x) / self.scale_factor
        real_y = (y - self.origin_y) / self.scale_factor
        return (real_x, real_y)
    def real_to_pixel(self, x: float, y: float) -> Optional[Tuple[float, float]]:
        if self.scale_factor is None:
            return None
        pix_x = x * self.scale_factor + self.origin_x
        pix_y = y * self.scale_factor + self.origin_y
        return (pix_x, pix_y)
    def set_origin(self, x: float, y: float):
        self.origin_x = x
        self.origin_y = y
    def reset_origin(self):
        self.origin_x = 0.0
        self.origin_y = 0.0
    def get_origin(self) -> Tuple[float, float]:
        return (self.origin_x, self.origin_y)
    def save_calibration(self, filename: str) -> bool:
        if self.scale_factor is None:
            return False
        data = {
            'scale_factor': self.scale_factor,
            'line1_length': self.line1_length,
            'line2_length': self.line2_length,
            'pixel_points': self.pixel_points,
            'origin_x': self.origin_x,
            'origin_y': self.origin_y
        }
        try:
            with open(filename, 'w') as f:
                json.dump(data, f, indent=2)
            return True
        except:
            return False
    def load_calibration(self, filename: str) -> bool:
        try:
            with open(filename, 'r') as f:
                data = json.load(f)
            self.scale_factor = data['scale_factor']
            self.line1_length = data.get('line1_length', 0.0)
            self.line2_length = data.get('line2_length', 0.0)
            self.pixel_points = data.get('pixel_points', [])
            self.origin_x = data.get('origin_x', 0.0)
            self.origin_y = data.get('origin_y', 0.0)
            return True
        except:
            return False
    def is_calibrated(self) -> bool:
        return self.scale_factor is not None
