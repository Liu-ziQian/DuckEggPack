import numpy as np
from typing import List, Tuple, Dict
import math
class PathMetrics:
    def __init__(self, pixel_to_meter: float = 0.01):
        self.pixel_to_meter = pixel_to_meter
    def calculate_total_path_length(self, path: List[Tuple[int, int]]) -> float:
        if len(path) < 2:
            return 0.0
        total_pixels = 0.0
        for i in range(len(path) - 1):
            dx = path[i+1][0] - path[i][0]
            dy = path[i+1][1] - path[i][1]
            total_pixels += math.sqrt(dx*dx + dy*dy)
        return total_pixels * self.pixel_to_meter
    def calculate_path_smoothness(self, waypoints: List[Tuple[int, int]], angle_threshold: float = 45.0) -> int:
        if len(waypoints) < 3:
            return 0
        sharp_turns = 0
        threshold_rad = math.radians(angle_threshold)
        for i in range(1, len(waypoints) - 1):
            v1 = (waypoints[i][0] - waypoints[i-1][0], waypoints[i][1] - waypoints[i-1][1])
            v2 = (waypoints[i+1][0] - waypoints[i][0], waypoints[i+1][1] - waypoints[i][1])
            len_v1 = math.sqrt(v1[0]**2 + v1[1]**2)
            len_v2 = math.sqrt(v2[0]**2 + v2[1]**2)
            if len_v1 < 1e-6 or len_v2 < 1e-6:
                continue
            cos_angle = (v1[0]*v2[0] + v1[1]*v2[1]) / (len_v1 * len_v2)
            cos_angle = max(-1.0, min(1.0, cos_angle))
            angle = math.acos(cos_angle)
            turn_angle = math.pi - angle
            if turn_angle > threshold_rad:
                sharp_turns += 1
        return sharp_turns
    def calculate_avoidance_success(self, path: List[Tuple[int, int]], obstacle_mask: np.ndarray) -> bool:
        if len(path) == 0:
            return True
        h, w = obstacle_mask.shape
        for point in path:
            row, col = int(point[0]), int(point[1])
            if 0 <= row < h and 0 <= col < w:
                if obstacle_mask[row, col]:
                    return False
        for i in range(len(path) - 1):
            if not self._check_line_collision(path[i], path[i+1], obstacle_mask):
                return False
        return True
    def _check_line_collision(self, p1: Tuple[int, int], p2: Tuple[int, int], obstacle_mask: np.ndarray) -> bool:
        h, w = obstacle_mask.shape
        x0, y0 = int(p1[0]), int(p1[1])
        x1, y1 = int(p2[0]), int(p2[1])
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        while True:
            if 0 <= x0 < h and 0 <= y0 < w:
                if obstacle_mask[x0, y0]:
                    return False
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy
        return True
    def calculate_obj_gap(self, actual_length: float, optimal_length: float) -> float:
        if optimal_length <= 0:
            return 0.0
        return ((actual_length - optimal_length) / optimal_length) * 100.0
    def calculate_all_metrics(self, path: List[Tuple[int, int]], obstacle_mask: np.ndarray,
                              planning_time: float, optimal_length: float = None,
                              waypoints: List[Tuple[int, int]] = None) -> Dict:
        total_length = self.calculate_total_path_length(path)
        if waypoints is not None and len(waypoints) >= 3:
            smoothness = self.calculate_path_smoothness(waypoints)
        else:
            smoothness = 0
        avoidance_success = self.calculate_avoidance_success(path, obstacle_mask)
        metrics = {
            'total_length': total_length,
            'planning_time': planning_time,
            'smoothness': smoothness,
            'avoidance_success': avoidance_success
        }
        if optimal_length is not None and optimal_length > 0:
            metrics['obj_gap'] = self.calculate_obj_gap(total_length, optimal_length)
        return metrics

