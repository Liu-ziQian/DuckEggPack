import os
import sys
import cv2
import numpy as np
import torch
from PyQt6.QtCore import QThread, pyqtSignal
from config import YOLO_MODEL_PATH
YOLOV13_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'yolov13')
if os.path.exists(YOLOV13_PATH) and YOLOV13_PATH not in sys.path:
    sys.path.insert(0, YOLOV13_PATH)
    print(f"I've added YOLOv13 path: {YOLOV13_PATH}")
os.environ["OPENCV_OPENCL_DEVICE"] = ""
os.environ["OPENCV_OPENCL_RUNTIME"] = ""
cv2.ocl.setUseOpenCL(False)
class StitchWorker(QThread):
    finished = pyqtSignal(object, str)
    progress = pyqtSignal(str)
    def __init__(self, images, method):
        super().__init__()
        self.images = images
        self.method = method
    def run(self):
        try:
            if self.method == "手动仿射拼接（推荐-无人机俯拍）":
                result, msg = self.manual_affine_stitch(self.images)
            elif self.method == "OpenCV PANORAMA（全景拼接）":
                result, msg = self.opencv_panorama(self.images)
            elif self.method == "OpenCV SCANS（扫描模式）":
                result, msg = self.opencv_scans(self.images)
            else:
                result, msg = None, "未知方法"
            self.finished.emit(result, msg)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.finished.emit(None, f"拼接失败: {str(e)}")
    def manual_affine_stitch(self, images):
        imgs = [cv2.imread(img) for img in images]
        if not imgs or any(img is None for img in imgs):
            return None, "无法读取图片"
        sift = cv2.SIFT_create(nfeatures=5000)
        base = imgs[0].copy()
        for i, img in enumerate(imgs[1:], 1):
            self.progress.emit(f"正在拼接第 {i+1}/{len(imgs)} 张图...")
            kp1, des1 = sift.detectAndCompute(base, None)
            kp2, des2 = sift.detectAndCompute(img, None)
            if des1 is None or des2 is None:
                continue
            bf = cv2.BFMatcher()
            matches = bf.knnMatch(des1, des2, k=2)
            good_matches = []
            for m, n in matches:
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)
            if len(good_matches) < 10:
                continue
            pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches])
            pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches])
            M, _ = cv2.estimateAffine2D(pts2, pts1, method=cv2.RANSAC, 
                                        ransacReprojThreshold=5.0)
            if M is None:
                continue
            h1, w1 = base.shape[:2]
            h2, w2 = img.shape[:2]
            corners = np.array([[0, 0], [w2, 0], [w2, h2], [0, h2]], dtype=np.float32)
            corners_transformed = cv2.transform(corners.reshape(-1, 1, 2), M).reshape(-1, 2)
            all_corners = np.vstack([
                [[0, 0], [w1, 0], [w1, h1], [0, h1]],
                corners_transformed
            ])
            x_min, y_min = np.floor(all_corners.min(axis=0)).astype(int)
            x_max, y_max = np.ceil(all_corners.max(axis=0)).astype(int)
            translation = np.array([[1, 0, -x_min], [0, 1, -y_min]], dtype=np.float32)
            new_w, new_h = x_max - x_min, y_max - y_min
            base_warped = cv2.warpAffine(base, translation, (new_w, new_h))
            M_adjusted = M.copy()
            M_adjusted[0, 2] += -x_min
            M_adjusted[1, 2] += -y_min
            img_warped = cv2.warpAffine(img, M_adjusted, (new_w, new_h))
            mask1 = (base_warped.sum(axis=2) > 0).astype(np.uint8)
            mask2 = (img_warped.sum(axis=2) > 0).astype(np.uint8)
            dist1 = cv2.distanceTransform(mask1, cv2.DIST_L2, 5)
            dist2 = cv2.distanceTransform(mask2, cv2.DIST_L2, 5)
            weight1 = dist1 / (dist1 + dist2 + 1e-6)
            weight2 = dist2 / (dist1 + dist2 + 1e-6)
            weight1 = np.dstack([weight1] * 3)
            weight2 = np.dstack([weight2] * 3)
            result = (base_warped.astype(np.float32) * weight1 + 
                     img_warped.astype(np.float32) * weight2)
            only1 = (mask1 > 0) & (mask2 == 0)
            only2 = (mask2 > 0) & (mask1 == 0)
            result[only1] = base_warped[only1]
            result[only2] = img_warped[only2]
            base = result.astype(np.uint8)
        return base, "仿射拼接完成"
    def opencv_panorama(self, images):
        imgs = [cv2.imread(img) for img in images]
        stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
        status, result = stitcher.stitch(imgs)
        if status == cv2.Stitcher_OK:
            return result, "全景拼接成功"
        return None, f"全景拼接失败 (错误码: {status})"
    def opencv_scans(self, images):
        imgs = [cv2.imread(img) for img in images]
        stitcher = cv2.Stitcher_create(cv2.Stitcher_SCANS)
        status, result = stitcher.stitch(imgs)
        if status == cv2.Stitcher_OK:
            return result, "扫描模式拼接成功"
        return None, f"扫描模式拼接失败 (错误码: {status})"
class SegmentWorker(QThread):
    finished = pyqtSignal(object, object, str)
    progress = pyqtSignal(str)
    def __init__(self, image, model_path=None):
        super().__init__()
        self.image = image
        self.model_path = model_path or YOLO_MODEL_PATH
    def run(self):
        try:
            self.progress.emit(f"正在加载YOLO模型: {self.model_path}")
            
            # Add custom YOLOv13 path to sys.path to support custom modules like DSC3k2
            # Path: ../algorithm_comparison_module/SC3Net/yolov13-main
            current_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(current_dir)
            yolov13_path = os.path.join(project_root, 'algorithm_comparison_module', 'SC3Net', 'yolov13-main')
            
            if os.path.exists(yolov13_path) and yolov13_path not in sys.path:
                sys.path.insert(0, yolov13_path)
                print(f"Added custom YOLOv13 path: {yolov13_path}")
            
            from ultralytics import YOLO
            if not os.path.exists(self.model_path):
                 self.finished.emit(None, None, f"模型文件不存在: {self.model_path}")
                 return
            try:
                model = YOLO(self.model_path)
            except AttributeError as e:
                if "Can't get attribute" in str(e):
                    error_msg = (
                        f"模型加载失败：此模型使用了自定义模块。\n\n"
                        f"错误详情: {str(e)}\n\n"
                        f"解决方案：\n"
                        f"1. 使用标准YOLO模型（如yolo11n.pt）进行测试\n"
                        f"2. 或者需要将自定义模块添加到ultralytics库中\n\n"
                        f"提示：您可以从 https://github.com/ultralytics/ultralytics 下载标准模型"
                    )
                    self.finished.emit(None, None, error_msg)
                    return
                else:
                    raise
            self.progress.emit("正在进行分割推理...")
            results = model(self.image, imgsz=1280, conf=0.25)
            self.progress.emit("正在过滤低置信度结果...")
            class_conf_thresholds = {0: 0.25, 1: 0.6}
            if results[0].boxes is not None and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                keep_indices = []
                for i, box in enumerate(boxes):
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    threshold = class_conf_thresholds.get(cls_id, 0.25)
                    if conf >= threshold:
                        keep_indices.append(i)
                if keep_indices:
                    keep_tensor = torch.tensor(keep_indices, device=boxes.data.device)
                    results[0].boxes.data = boxes.data[keep_tensor]
                    if results[0].masks is not None:
                        results[0].masks.data = results[0].masks.data[keep_tensor]
                else:
                    results[0].boxes.data = results[0].boxes.data[:0]
                    if results[0].masks is not None:
                        results[0].masks.data = results[0].masks.data[:0]
            self.progress.emit("正在绘制分割结果...")
            result_img = results[0].plot()
            num_eggs = 0
            num_barriers = 0
            if results[0].boxes is not None:
                for box in results[0].boxes:
                    cls_id = int(box.cls[0])
                    if cls_id == 0:
                        num_eggs += 1
                    elif cls_id == 1:
                        num_barriers += 1
            msg = f"分割完成! 检测到 {num_eggs} 个鸭蛋/蛋群, {num_barriers} 个障碍物"
            self.finished.emit(result_img, results[0], msg)
        except Exception as e:
            import traceback
            traceback.print_exc()
            error_msg = f"分割失败: {str(e)}\n\n请检查模型文件是否正确"
            self.finished.emit(None, None, error_msg)
class PathPlannerWorker(QThread):
    finished = pyqtSignal(object, list, str)
    progress = pyqtSignal(str)
    def __init__(self, original_image, egg_positions, barrier_positions, egg_masks, barrier_masks, algorithm, image_shape, calibrator=None):
        super().__init__()
        self.image = original_image.copy()
        self.egg_positions = egg_positions
        self.barrier_positions = barrier_positions
        self.egg_masks = egg_masks
        self.barrier_masks = barrier_masks
        self.algorithm = algorithm
        self.image_shape = image_shape
        self.calibrator = calibrator
    def run(self):
        try:
            if len(self.egg_positions) == 0:
                self.finished.emit(None, [], "没有检测到鸭蛋/蛋群")
                return
            self.progress.emit(f"正在使用 {self.algorithm} 进行路径规划...")
            h, w = self.image_shape[:2]
            start_point = (w // 2, h // 2)
            if self.algorithm == "最近邻算法 (Nearest Neighbor)":
                path = self.nearest_neighbor(start_point)
            elif self.algorithm == "A*避障算法 (A* Pathfinding)":
                path = self.astar_planning(start_point)
            elif self.algorithm == "TSP优化 (2-opt)":
                path = self.tsp_2opt(start_point)
            else:
                path = self.nearest_neighbor(start_point)
            self.progress.emit("正在绘制路径...")
            result_img = self.draw_path(path)
            total_pixel_dist = 0
            total_real_dist = 0
            for i in range(len(path) - 1):
                p1 = path[i]
                p2 = path[i+1]
                dist = self.distance(p1, p2)
                total_pixel_dist += dist
                if self.calibrator and self.calibrator.is_calibrated():
                    real_p1 = self.calibrator.pixel_to_real(p1[0], p1[1])
                    real_p2 = self.calibrator.pixel_to_real(p2[0], p2[1])
                    if real_p1 and real_p2:
                        rdist = np.sqrt((real_p1[0]-real_p2[0])**2 + (real_p1[1]-real_p2[1])**2)
                        total_real_dist += rdist
            msg = f"规划完成! 访问 {len(self.egg_positions)} 个点。"
            if self.calibrator and self.calibrator.is_calibrated():
                msg += f" 总行程: {total_real_dist:.2f} cm"
            self.finished.emit(result_img, path, msg)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.finished.emit(None, [], f"路径规划失败: {str(e)}")
    def nearest_neighbor(self, start):
        path = [start]
        remaining = list(self.egg_positions)
        current = start
        while remaining:
            nearest = min(remaining, key=lambda p: self.distance(current, p))
            path.append(nearest)
            remaining.remove(nearest)
            current = nearest
        return path
    def tsp_2opt(self, start):
        path = self.nearest_neighbor(start)
        improved = True
        while improved:
            improved = False
            for i in range(1, len(path) - 2):
                for j in range(i + 2, len(path)):
                    if self.two_opt_gain(path, i, j) > 0:
                        path[i:j] = reversed(path[i:j])
                        improved = True
        return path
    def two_opt_gain(self, path, i, j):
        a, b = path[i-1], path[i]
        c, d = path[j-1], path[j] if j < len(path) else path[0]
        return (self.distance(a, b) + self.distance(c, d)) - (self.distance(a, c) + self.distance(b, d))
    def astar_planning(self, start):
        visit_order = self.nearest_neighbor(start)
        h, w = self.image_shape[:2]
        scale = 20
        grid_h, grid_w = h // scale, w // scale
        obstacle_grid = np.zeros((grid_h, grid_w), dtype=np.uint8)
        if self.barrier_masks is not None:
            for mask in self.barrier_masks:
                mask_resized = cv2.resize(mask.astype(np.uint8), (grid_w, grid_h))
                obstacle_grid = np.maximum(obstacle_grid, mask_resized)
        kernel = np.ones((3, 3), np.uint8)
        obstacle_grid = cv2.dilate(obstacle_grid, kernel, iterations=2)
        full_path = []
        for i in range(len(visit_order) - 1):
            start_pt = visit_order[i]
            end_pt = visit_order[i + 1]
            segment = self.astar_segment(start_pt, end_pt, obstacle_grid, scale)
            if segment:
                full_path.extend(segment[:-1])
        if visit_order:
            full_path.append(visit_order[-1])
        return full_path if full_path else visit_order
    def astar_segment(self, start, end, obstacle_grid, scale):
        import heapq
        grid_h, grid_w = obstacle_grid.shape
        def to_grid(pt):
            return (int(min(max(0, pt[0] // scale), grid_w - 1)),
                    int(min(max(0, pt[1] // scale), grid_h - 1)))
        def from_grid(gpt):
            return (gpt[0] * scale + scale // 2, gpt[1] * scale + scale // 2)
        start_g = to_grid(start)
        end_g = to_grid(end)
        if obstacle_grid[start_g[1], start_g[0]] or obstacle_grid[end_g[1], end_g[0]]:
            return [start, end]
        open_set = [(0, start_g)]
        came_from = {}
        g_score = {start_g: 0}
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        while open_set:
            _, current = heapq.heappop(open_set)
            if current == end_g:
                path = [end]
                while current in came_from:
                    current = came_from[current]
                    path.append(from_grid(current))
                path.append(start)
                return path[::-1]
            for dx, dy in directions:
                neighbor = (current[0] + dx, current[1] + dy)
                if (0 <= neighbor[0] < grid_w and 0 <= neighbor[1] < grid_h and
                    not obstacle_grid[neighbor[1], neighbor[0]]):
                    move_cost = 1.414 if dx != 0 and dy != 0 else 1
                    tentative_g = g_score[current] + move_cost
                    if neighbor not in g_score or tentative_g < g_score[neighbor]:
                        came_from[neighbor] = current
                        g_score[neighbor] = tentative_g
                        h = np.sqrt((neighbor[0]-end_g[0])**2 + (neighbor[1]-end_g[1])**2)
                        heapq.heappush(open_set, (tentative_g + h, neighbor))
        return [start, end]
    def distance(self, p1, p2):
        return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
    def draw_path(self, path):
        result = self.image.copy()
        h, w = result.shape[:2]
        scale_factor = max(w, h) / 1500.0
        thickness_line = max(2, int(3 * scale_factor))
        thickness_text = max(2, int(2 * scale_factor))
        font_scale = max(0.6, 1.2 * scale_factor)
        arrow_len = int(20 * scale_factor)
        circle_radius = int(12 * scale_factor)
        start_radius = int(15 * scale_factor)
        if self.egg_masks is not None:
            for mask in self.egg_masks:
                if mask is not None:
                    if mask.shape[:2] != (h, w):
                        mask_resized = cv2.resize(mask.astype(np.float32), (w, h))
                    else:
                        mask_resized = mask
                    overlay = result.copy()
                    mask_bool = mask_resized > 0.5
                    overlay[mask_bool] = [0, 200, 100]
                    result = cv2.addWeighted(overlay, 0.4, result, 0.6, 0)
        if self.barrier_masks is not None:
            for mask in self.barrier_masks:
                if mask is not None:
                    if mask.shape[:2] != (h, w):
                        mask_resized = cv2.resize(mask.astype(np.float32), (w, h))
                    else:
                        mask_resized = mask
                    overlay = result.copy()
                    mask_bool = mask_resized > 0.5
                    overlay[mask_bool] = [0, 0, 200]
                    result = cv2.addWeighted(overlay, 0.4, result, 0.6, 0)
        if len(path) < 2:
            return result
        for i in range(len(path) - 1):
            pt1 = (int(path[i][0]), int(path[i][1]))
            pt2 = (int(path[i+1][0]), int(path[i+1][1]))
            cv2.line(result, pt1, pt2, (0, 255, 0), thickness_line)
            self.draw_arrow(result, pt1, pt2, arrow_len, thickness_line)
            if self.calibrator and self.calibrator.is_calibrated():
                rp1 = self.calibrator.pixel_to_real(pt1[0], pt1[1])
                rp2 = self.calibrator.pixel_to_real(pt2[0], pt2[1])
                if rp1 and rp2:
                    dist_cm = np.sqrt((rp1[0]-rp2[0])**2 + (rp1[1]-rp2[1])**2)
                    mid_x = (pt1[0] + pt2[0]) // 2
                    mid_y = (pt1[1] + pt2[1]) // 2
                    cv2.putText(result, f"{dist_cm:.1f}cm", (mid_x, mid_y), 
                                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness_text)
        start = (int(path[0][0]), int(path[0][1]))
        cv2.circle(result, start, start_radius, (0, 0, 255), -1)
        cv2.putText(result, "START", (start[0] - int(30 * scale_factor), start[1] - int(20 * scale_factor)), 
                   cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), thickness_text)
        for i, pt in enumerate(path[1:], 1):
            center = (int(pt[0]), int(pt[1]))
            cv2.circle(result, center, circle_radius, (0, 255, 255), -1)
            cv2.putText(result, str(i), (center[0] - int(8 * scale_factor), center[1] + int(5 * scale_factor)),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, (0, 0, 0), thickness_text)
        return result
    def draw_arrow(self, img, pt1, pt2, arrow_len, thickness):
        angle = np.arctan2(pt2[1] - pt1[1], pt2[0] - pt1[0])
        arrow_angle = np.pi / 6
        mid_x = (pt1[0] + pt2[0]) // 2
        mid_y = (pt1[1] + pt2[1]) // 2
        x1 = int(mid_x - arrow_len * np.cos(angle - arrow_angle))
        y1 = int(mid_y - arrow_len * np.sin(angle - arrow_angle))
        x2 = int(mid_x - arrow_len * np.cos(angle + arrow_angle))
        y2 = int(mid_y - arrow_len * np.sin(angle + arrow_angle))
        cv2.line(img, (mid_x, mid_y), (x1, y1), (0, 255, 0), thickness)
        cv2.line(img, (mid_x, mid_y), (x2, y2), (0, 255, 0), thickness)
