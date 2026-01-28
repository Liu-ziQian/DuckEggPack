from PyQt6.QtWidgets import QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QGraphicsEllipseItem, QGraphicsTextItem, QGraphicsLineItem
from PyQt6.QtCore import Qt, pyqtSignal, QPointF
from PyQt6.QtGui import QPixmap, QImage, QPen, QColor, QBrush, QFont, QWheelEvent, QMouseEvent, QPainter
from typing import List, Tuple, Optional
from enum import Enum
import numpy as np
import cv2
class InteractionMode(Enum):
    VIEW_ONLY = 0
    CALIBRATION = 1
    SET_ORIGIN = 2
    MEASURE = 3
class ImageViewer(QGraphicsView):
    point_added = pyqtSignal(float, float)
    point_clicked = pyqtSignal(float, float)
    origin_set = pyqtSignal(float, float)
    measure_point_added = pyqtSignal(float, float)
    def __init__(self):
        super().__init__()
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing) if hasattr(Qt, 'RenderHint') else None
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setBackgroundBrush(QBrush(QColor(30, 30, 30)))
        self.pixmap_item: Optional[QGraphicsPixmapItem] = None
        self.scale_factor = 1.0
        self.points: List[QGraphicsEllipseItem] = []
        self.point_coords: List[Tuple[float, float]] = []
        self.calib_lines: List[QGraphicsLineItem] = []
        self.grid_lines: List[QGraphicsLineItem] = []
        self.measure_points: List[QGraphicsEllipseItem] = []
        self.measure_lines: List[QGraphicsLineItem] = []
        self.interaction_mode = InteractionMode.CALIBRATION
        self.marking_enabled = True
        self.crosshair_h: Optional[QGraphicsLineItem] = None
        self.crosshair_v: Optional[QGraphicsLineItem] = None
        self.origin_marker: Optional[QGraphicsEllipseItem] = None
        self.current_origin: Optional[Tuple[float, float]] = None
    def load_image(self, image_path: str):
        self.scene.clear()
        self.points.clear()
        self.point_coords.clear()
        self.calib_lines.clear()
        self.grid_lines.clear()
        self.measure_points.clear()
        self.measure_lines.clear()
        self.crosshair_h = None
        self.crosshair_v = None
        self.origin_marker = None
        self.current_origin = None
        if isinstance(image_path, str):
            pixmap = QPixmap(image_path)
        elif isinstance(image_path, np.ndarray):
            height, width, channel = image_path.shape
            bytes_per_line = 3 * width
            q_image = QImage(image_path.data, width, height, bytes_per_line, QImage.Format.Format_RGB888).rgbSwapped()
            pixmap = QPixmap.fromImage(q_image)
        else:
            return
        self.pixmap_item = self.scene.addPixmap(pixmap)
        self.setSceneRect(0, 0, pixmap.width(), pixmap.height())
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
    def wheelEvent(self, event: QWheelEvent):
        zoom_in = event.angleDelta().y() > 0
        factor = 1.1 if zoom_in else 0.9
        current_scale = self.transform().m11()
        if (zoom_in and current_scale > 20.0) or (not zoom_in and current_scale < 0.1):
            return
        self.scale(factor, factor)
    def mousePressEvent(self, event: QMouseEvent):
        if event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.pos())
            if self.pixmap_item and self.pixmap_item.contains(scene_pos):
                x, y = scene_pos.x(), scene_pos.y()
                if self.interaction_mode == InteractionMode.VIEW_ONLY:
                    pass
                elif self.interaction_mode == InteractionMode.CALIBRATION:
                    if self.marking_enabled and len(self.points) < 4:
                        self.add_point(x, y)
                    else:
                        self.point_clicked.emit(x, y)
                elif self.interaction_mode == InteractionMode.SET_ORIGIN:
                    self.set_origin(x, y)
                    self.origin_set.emit(x, y)
                elif self.interaction_mode == InteractionMode.MEASURE:
                    self.add_measure_point(x, y)
                    self.measure_point_added.emit(x, y)
        super().mousePressEvent(event)
    def mouseMoveEvent(self, event: QMouseEvent):
        scene_pos = self.mapToScene(event.pos())
        if self.interaction_mode == InteractionMode.SET_ORIGIN:
            self.draw_crosshair(scene_pos.x(), scene_pos.y())
        super().mouseMoveEvent(event)
    def leaveEvent(self, event):
        self.hide_crosshair()
        super().leaveEvent(event)
    def add_point(self, x: float, y: float):
        radius = 5 / self.transform().m11()
        pen = QPen(Qt.GlobalColor.red)
        pen.setWidthF(2 / self.transform().m11())
        brush = QBrush(Qt.GlobalColor.red)
        point = self.scene.addEllipse(x - radius, y - radius, radius * 2, radius * 2, pen, brush)
        text = self.scene.addText(str(len(self.points) + 1))
        text.setDefaultTextColor(Qt.GlobalColor.yellow)
        font = QFont()
        font.setPointSizeF(12 / self.transform().m11())
        text.setFont(font)
        text.setPos(x + radius, y - radius * 2)
        self.points.append(point)
        self.point_coords.append((x, y))
        self.point_added.emit(x, y)
        if len(self.points) == 2:
            p1_x, p1_y = self.point_coords[0]
            p2_x, p2_y = self.point_coords[1]
            line = self.scene.addLine(p1_x, p1_y, p2_x, p2_y, pen)
            self.calib_lines.append(line)
        elif len(self.points) == 4:
            p3_x, p3_y = self.point_coords[2]
            p4_x, p4_y = self.point_coords[3]
            line = self.scene.addLine(p3_x, p3_y, p4_x, p4_y, pen)
            self.calib_lines.append(line)
    def clear_points(self):
        for item in self.points:
            self.scene.removeItem(item)
        for line in self.calib_lines:
            self.scene.removeItem(line)
        self.points.clear()
        self.point_coords.clear()
        self.calib_lines.clear()
    def get_points(self) -> List[Tuple[float, float]]:
        return self.point_coords.copy()
    def set_marking_mode(self, enabled: bool):
        self.marking_enabled = enabled
        if self.pixmap_item:
            self.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)
    def draw_coordinate_overlay(self, calibrator):
        pass
    def draw_grid(self, calibrator):
        if not calibrator.is_calibrated():
            return
        self.clear_grid()
        rect = self.sceneRect()
        width = rect.width()
        height = rect.height()
        pixels_per_cm = calibrator.scale_factor
        pixels_per_meter = pixels_per_cm * 100
        pen = QPen(QColor(0, 255, 0, 50))
        pen.setWidthF(1 / self.transform().m11())
        origin = calibrator.get_origin()
        origin_x, origin_y = origin
        x = origin_x
        while x < width:
            line = self.scene.addLine(x, 0, x, height, pen)
            self.grid_lines.append(line)
            x += pixels_per_meter
        x = origin_x - pixels_per_meter
        while x > 0:
            line = self.scene.addLine(x, 0, x, height, pen)
            self.grid_lines.append(line)
            x -= pixels_per_meter
        y = origin_y
        while y < height:
            line = self.scene.addLine(0, y, width, y, pen)
            self.grid_lines.append(line)
            y += pixels_per_meter
        y = origin_y - pixels_per_meter
        while y > 0:
            line = self.scene.addLine(0, y, width, y, pen)
            self.grid_lines.append(line)
            y -= pixels_per_meter
    def toggle_grid(self, calibrator):
        if self.grid_lines:
            self.clear_grid()
        else:
            self.draw_grid(calibrator)
    def clear_grid(self):
        for line in self.grid_lines:
            self.scene.removeItem(line)
        self.grid_lines.clear()
    def export_image(self, filename: str):
        self.scene.clearSelection()
        image = QImage(self.scene.sceneRect().size().toSize(), QImage.Format.Format_RGB32)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        self.scene.render(painter)
        painter.end()
        image.save(filename)
    def set_mode(self, mode: InteractionMode):
        self.interaction_mode = mode
        if mode == InteractionMode.CALIBRATION:
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif mode == InteractionMode.SET_ORIGIN:
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif mode == InteractionMode.MEASURE:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)
    def draw_crosshair(self, x: float, y: float):
        self.hide_crosshair()
        pen = QPen(QColor(255, 100, 0))
        pen.setStyle(Qt.PenStyle.DashLine)
        pen.setWidthF(1 / self.transform().m11())
        rect = self.sceneRect()
        self.crosshair_h = self.scene.addLine(0, y, rect.width(), y, pen)
        self.crosshair_v = self.scene.addLine(x, 0, x, rect.height(), pen)
    def hide_crosshair(self):
        if self.crosshair_h:
            self.scene.removeItem(self.crosshair_h)
            self.crosshair_h = None
        if self.crosshair_v:
            self.scene.removeItem(self.crosshair_v)
            self.crosshair_v = None
    def toggle_crosshair(self, enabled: bool):
        if not enabled:
            self.hide_crosshair()
    def set_origin(self, x: float, y: float):
        self.clear_origin()
        radius = 8 / self.transform().m11()
        pen = QPen(Qt.GlobalColor.blue)
        pen.setWidthF(2 / self.transform().m11())
        brush = QBrush(Qt.GlobalColor.transparent)
        self.origin_marker = self.scene.addEllipse(x - radius, y - radius, radius * 2, radius * 2, pen, brush)
        l1 = self.scene.addLine(x - radius, y, x + radius, y, pen)
        l2 = self.scene.addLine(x, y - radius, x, y + radius, pen)
        self.current_origin = (x, y)
    def clear_origin(self):
        if self.origin_marker:
            self.scene.removeItem(self.origin_marker)
            self.origin_marker = None
        self.current_origin = None
    def get_origin(self) -> Optional[Tuple[float, float]]:
        return self.current_origin
    def add_measure_point(self, x: float, y: float):
        radius = 4 / self.transform().m11()
        pen = QPen(Qt.GlobalColor.magenta)
        pen.setWidthF(2 / self.transform().m11())
        brush = QBrush(Qt.GlobalColor.magenta)
        point = self.scene.addEllipse(x - radius, y - radius, radius * 2, radius * 2, pen, brush)
        self.measure_points.append(point)
        if len(self.measure_points) >= 2:
            self.draw_measure_line_segment()
    def draw_measure_line_segment(self, calibrator=None):
        if len(self.measure_points) < 2:
            return
        p1_item = self.measure_points[-2]
        p2_item = self.measure_points[-1]
        p1 = p1_item.rect().center()
        p2 = p2_item.rect().center()
        pen = QPen(Qt.GlobalColor.magenta)
        pen.setWidthF(2 / self.transform().m11())
        line = self.scene.addLine(p1.x(), p1.y(), p2.x(), p2.y(), pen)
        self.measure_lines.append(line)
