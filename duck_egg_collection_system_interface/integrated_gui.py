import sys
import os
import numpy as np
from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QListWidget, QComboBox, QFileDialog, QListWidgetItem, QGroupBox, QSplitter, QMessageBox, QProgressBar, QTabWidget, QScrollArea, QLineEdit, QFormLayout, QFrame)
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QPixmap, QImage, QFont, QIcon
import cv2
# Fix for Qt plugin conflict: cv2 (even headless) might set this to a non-existent path
if 'QT_QPA_PLATFORM_PLUGIN_PATH' in os.environ:
    os.environ.pop('QT_QPA_PLATFORM_PLUGIN_PATH')

from image_viewer import ImageViewer, InteractionMode
from calibrator import Calibrator
from workers import StitchWorker, SegmentWorker, PathPlannerWorker
from config import OUTPUT_DIR, YOLO_MODEL_PATH, TEST_IMAGE_DIR
DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #1E1E1E;
    color: #E0E0E0;
    font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif;
    font-size: 13px;
}
QGroupBox {
    background-color: #252526;
    border: 1px solid #3E3E42;
    border-radius: 6px;
    margin-top: 24px;
    font-weight: bold;
    padding-top: 10px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 5px;
    left: 10px;
    color: #007ACC;
}
QTabWidget::pane {
    border: 1px solid #3E3E42;
    background-color: #1E1E1E;
}
QTabBar::tab {
    background-color: #2D2D30;
    color: #AAAAAA;
    padding: 8px 20px;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background-color: #1E1E1E;
    color: #007ACC;
    border-top: 2px solid #007ACC;
    font-weight: bold;
}
QTabBar::tab:hover {
    background-color: #3E3E42;
    color: #FFFFFF;
}
QPushButton {
    background-color: #3E3E42;
    border: none;
    color: #E0E0E0;
    padding: 8px 16px;
    border-radius: 4px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #505050;
}
QPushButton:pressed {
    background-color: #007ACC;
    color: white;
}
QPushButton:disabled {
    background-color: #2D2D30;
    color: #555555;
}
QPushButton#btnPrimary {
    background-color: #007ACC;
    color: white;
    font-weight: bold;
}
QPushButton#btnPrimary:hover {
    background-color: #1C97EA;
}
QPushButton#btnSuccess {
    background-color: #2E7D32;
    color: white;
    font-weight: bold;
}
QPushButton#btnSuccess:hover {
    background-color: #388E3C;
}
QPushButton#btnAction {
    background-color: #6A1B9A;
    color: white;
    font-weight: bold;
    font-size: 14px;
    padding: 12px;
}
QPushButton#btnAction:hover {
    background-color: #7B1FA2;
}
QLineEdit, QComboBox {
    background-color: #333337;
    border: 1px solid #434346;
    color: #E0E0E0;
    padding: 5px;
    border-radius: 3px;
    selection-background-color: #007ACC;
}
QLineEdit:focus, QComboBox:focus {
    border: 1px solid #007ACC;
}
QComboBox::drop-down {
    border: none;
}
QComboBox QAbstractItemView {
    background-color: #252526;
    color: #E0E0E0;
    selection-background-color: #3E3E42;
}
QListWidget {
    background-color: #252526;
    border: 1px solid #3E3E42;
    color: #E0E0E0;
    border-radius: 4px;
}
QLabel#lblStatusResult {
    background-color: #2D2D2D;
    color: #E0E0E0;
    padding: 15px;
    border: 1px solid #3E3E42;
    border-radius: 6px;
    font-size: 13px;
    line-height: 1.4;
}
QLabel#lblStatusGood {
    background-color: #1B5E20;
    color: #FFFFFF;
    padding: 6px;
    border-radius: 4px;
    font-weight: bold;
}
QLabel#lblStatusBad {
    background-color: #B71C1C;
    color: #FFFFFF;
    padding: 6px;
    border-radius: 4px;
    font-weight: bold;
}
QLabel#lblStatusWarn {
    background-color: #F57F17;
    color: #FFFFFF;
    padding: 6px;
    border-radius: 4px;
    font-weight: bold;
}
QScrollBar:vertical {
    border: none;
    background: #1E1E1E;
    width: 10px;
    margin: 0px;
}
QScrollBar::handle:vertical {
    background: #424242;
    min-height: 20px;
    border-radius: 5px;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
"""
class IntegratedGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("DuckEgg System v3.0 (Dark Industrial)")
        self.setMinimumSize(1300, 950)
        self.current_image = None
        self.current_image_path = None
        self.calibrator = Calibrator()
        self.segment_results = None
        self.egg_positions = []
        self.barrier_positions = []
        self.egg_masks = []
        self.barrier_masks = []
        self.yolo_model_path = YOLO_MODEL_PATH
        self.setStyleSheet(DARK_STYLESHEET)
        self.setup_ui()
        self.update_status("系统就绪")
    def setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(20, 20, 20, 20)
        main_layout.setSpacing(15)
        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs)
        self.create_source_tab()
        self.create_calibration_tab()
        self.create_analysis_tab()
        self.status_bar = self.statusBar()
        self.status_bar.setStyleSheet("QStatusBar { background-color: #007ACC; color: white; }")
    def create_source_tab(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(20)
        left_panel = QWidget()
        left_panel.setMaximumWidth(400)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)
        group_single = QGroupBox("方式 A: 单图导入")
        l_single = QVBoxLayout(group_single)
        l_single.setSpacing(10)
        btn_load = QPushButton("打开图片文件...")
        btn_load.setObjectName("btnPrimary")
        btn_load.clicked.connect(self.load_single_image)
        l_single.addWidget(btn_load)
        self.lbl_single_info = QLabel("未选择文件")
        self.lbl_single_info.setWordWrap(True)
        self.lbl_single_info.setStyleSheet("color: #858585;")
        l_single.addWidget(self.lbl_single_info)
        left_layout.addWidget(group_single)
        group_stitch = QGroupBox("方式 B: 多图拼接")
        l_stitch = QVBoxLayout(group_stitch)
        l_stitch.setSpacing(10)
        self.stitch_list = QListWidget()
        self.stitch_list.setMaximumHeight(150)
        l_stitch.addWidget(self.stitch_list)
        h_stitch_btns = QHBoxLayout()
        btn_add = QPushButton("添加图片")
        btn_add.clicked.connect(self.add_stitch_images)
        btn_clear = QPushButton("清空")
        btn_clear.clicked.connect(self.stitch_list.clear)
        h_stitch_btns.addWidget(btn_add)
        h_stitch_btns.addWidget(btn_clear)
        l_stitch.addLayout(h_stitch_btns)
        l_stitch.addWidget(QLabel("拼接模式:"))
        self.combo_method = QComboBox()
        self.combo_method.addItems(["OpenCV SCANS（扫描模式）", "手动仿射拼接（推荐-无人机俯拍）", "OpenCV PANORAMA（全景拼接）"])
        l_stitch.addWidget(self.combo_method)
        self.btn_start_stitch = QPushButton("开始拼接")
        self.btn_start_stitch.setObjectName("btnSuccess")
        self.btn_start_stitch.clicked.connect(self.run_stitching)
        l_stitch.addWidget(self.btn_start_stitch)
        left_layout.addWidget(group_stitch)
        left_layout.addStretch()
        right_panel = QGroupBox("图像预览")
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(10, 20, 10, 10)
        self.source_viewer = ImageViewer()
        right_layout.addWidget(self.source_viewer)
        layout.addWidget(left_panel)
        layout.addWidget(right_panel)
        self.tabs.addTab(tab, "1. 图像源")
    def create_calibration_tab(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(20)
        left_panel = QWidget()
        left_panel.setMaximumWidth(350)
        l_layout = QVBoxLayout(left_panel)
        l_layout.setContentsMargins(0, 0, 0, 0)
        group_calib = QGroupBox("标定设置")
        l_calib = QVBoxLayout(group_calib)
        l_calib.setSpacing(15)
        lbl_inst = QLabel("操作说明:\n在右图点击 4 个点。\n前两个点定义线段1\n后两个点定义线段2")
        lbl_inst.setStyleSheet("color: #AAAAAA; line-height: 1.4;")
        l_calib.addWidget(lbl_inst)
        form = QFormLayout()
        self.input_len1 = QLineEdit("100")
        self.input_len2 = QLineEdit("100")
        form.addRow("线段1 长度 (cm):", self.input_len1)
        form.addRow("线段2 长度 (cm):", self.input_len2)
        l_calib.addLayout(form)
        btn_calib = QPushButton("执行标定")
        btn_calib.setObjectName("btnPrimary")
        btn_calib.clicked.connect(self.run_calibration)
        l_calib.addWidget(btn_calib)
        self.lbl_calib_status = QLabel("❌ 未标定")
        self.lbl_calib_status.setObjectName("lblStatusBad")
        self.lbl_calib_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        l_calib.addWidget(self.lbl_calib_status)
        h_calib_file = QHBoxLayout()
        btn_save_calib = QPushButton("保存参数")
        btn_save_calib.clicked.connect(self.save_calibration_file)
        btn_load_calib = QPushButton("加载参数")
        btn_load_calib.clicked.connect(self.load_calibration_file)
        h_calib_file.addWidget(btn_save_calib)
        h_calib_file.addWidget(btn_load_calib)
        l_calib.addLayout(h_calib_file)
        btn_reset = QPushButton("重置所有")
        btn_reset.clicked.connect(self.reset_calibration_points)
        l_calib.addWidget(btn_reset)
        l_layout.addWidget(group_calib)
        l_layout.addStretch()
        self.calib_viewer = ImageViewer()
        self.calib_viewer.point_added.connect(self.check_calib_points)
        layout.addWidget(left_panel)
        layout.addWidget(self.calib_viewer)
        self.tabs.addTab(tab, "2. 坐标标定")
    def create_analysis_tab(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)
        layout.setContentsMargins(15, 15, 15, 15)
        layout.setSpacing(20)
        left_panel = QWidget()
        left_panel.setMaximumWidth(400)
        l_layout = QVBoxLayout(left_panel)
        l_layout.setContentsMargins(0, 0, 0, 0)
        group_yolo = QGroupBox("STEP 1: 目标检测")
        l_yolo = QVBoxLayout(group_yolo)
        l_yolo.setSpacing(10)
        self.lbl_model_name = QLabel(f"模型: {os.path.basename(self.yolo_model_path)}")
        self.lbl_model_name.setStyleSheet("color: #007ACC; font-weight: bold;")
        l_yolo.addWidget(self.lbl_model_name)
        btn_model = QPushButton("更变模型文件...")
        btn_model.clicked.connect(self.select_model)
        l_yolo.addWidget(btn_model)
        l_layout.addWidget(group_yolo)
        group_plan = QGroupBox("STEP 2: 路径规划")
        l_plan = QVBoxLayout(group_plan)
        l_plan.setSpacing(10)
        l_plan.addWidget(QLabel("选择算法:"))
        self.combo_algo = QComboBox()
        self.combo_algo.addItems(["TSP优化 (2-opt)", "A*避障算法 (A* Pathfinding)", "最近邻算法 (Nearest Neighbor)"])
        l_plan.addWidget(self.combo_algo)
        l_layout.addWidget(group_plan)
        group_action = QGroupBox("执行分析")
        l_action = QVBoxLayout(group_action)
        l_action.setSpacing(15)
        self.btn_run_analysis = QPushButton("开始智能分析")
        self.btn_run_analysis.setObjectName("btnAction")
        self.btn_run_analysis.clicked.connect(self.run_full_analysis)
        l_action.addWidget(self.btn_run_analysis)
        self.btn_export = QPushButton("导出结果图片")
        self.btn_export.setObjectName("btnPrimary")
        self.btn_export.clicked.connect(self.export_result_image)
        self.btn_export.setEnabled(False)
        l_action.addWidget(self.btn_export)
        self.txt_result_info = QLabel("系统准备就绪，等待执行...")
        self.txt_result_info.setObjectName("lblStatusResult")
        self.txt_result_info.setWordWrap(True)
        l_action.addWidget(self.txt_result_info)
        l_layout.addWidget(group_action)
        l_layout.addStretch()
        self.analysis_viewer = ImageViewer()
        self.analysis_viewer.set_mode(InteractionMode.VIEW_ONLY)
        layout.addWidget(left_panel)
        layout.addWidget(self.analysis_viewer)
        self.tabs.addTab(tab, "3. 智能分析")
    def update_status(self, msg):
        self.status_bar.showMessage(msg)
    def set_current_image(self, image, source_msg):
        if image is None:
            return
        self.current_image = image
        self.source_viewer.load_image(image)
        self.calib_viewer.load_image(image)
        self.analysis_viewer.load_image(image)
        self.lbl_calib_status.setText("⚠️ 请重新标定")
        self.lbl_calib_status.setObjectName("lblStatusWarn")
        self.lbl_calib_status.setStyle(self.lbl_calib_status.style())
        self.calib_viewer.clear_points()
        self.update_status(f"图像加载成功: {source_msg}")
        QMessageBox.information(self, "图像就绪", f"已加载图像 ({image.shape[1]}x{image.shape[0]})\n请前往 Tab 2 进行标定，或直接 Tab 3 分析。")
        self.tabs.setCurrentIndex(1)
    def load_single_image(self):
        start_dir = TEST_IMAGE_DIR if os.path.exists(TEST_IMAGE_DIR) else ""
        fname, _ = QFileDialog.getOpenFileName(self, "选择图像", start_dir, "Images (*.jpg *.png *.jpeg *.bmp *.JPG *.PNG *.JPEG *.BMP)")
        if fname:
            img = cv2.imread(fname)
            if img is not None:
                self.current_image_path = fname
                self.lbl_single_info.setText(os.path.basename(fname))
                self.set_current_image(img, "单图模式")
            else:
                QMessageBox.critical(self, "错误", "无法读取图像文件")
    def add_stitch_images(self):
        start_dir = TEST_IMAGE_DIR if os.path.exists(TEST_IMAGE_DIR) else ""
        files, _ = QFileDialog.getOpenFileNames(self, "选择图像", start_dir, "Images (*.jpg *.png *.jpeg *.bmp *.JPG *.PNG *.JPEG *.BMP)")
        if files:
            for f in files:
                self.stitch_list.addItem(f)
    def run_stitching(self):
        count = self.stitch_list.count()
        if count < 2:
            QMessageBox.warning(self, "提示", "请至少添加2张图片用于拼接")
            return
        images = [self.stitch_list.item(i).text() for i in range(count)]
        method = self.combo_method.currentText()
        self.btn_start_stitch.setEnabled(False)
        self.update_status("正在拼接...")
        self.stitch_worker = StitchWorker(images, method)
        self.stitch_worker.finished.connect(self.on_stitch_finished)
        self.stitch_worker.start()
    def on_stitch_finished(self, result, msg):
        self.btn_start_stitch.setEnabled(True)
        if result is not None:
            self.set_current_image(result, "拼接成功")
        else:
            QMessageBox.critical(self, "拼接失败", msg)
            self.update_status("拼接失败")
    def reset_calibration_points(self):
        self.calib_viewer.clear_points()
    def check_calib_points(self, x, y):
        n = len(self.calib_viewer.get_points())
        self.update_status(f"已标记点数: {n}/4")
    def run_calibration(self):
        points = self.calib_viewer.get_points()
        if len(points) != 4:
            QMessageBox.warning(self, "提示", f"需要标记4个点，当前{len(points)}个。\n按顺序：线1起点, 线1终点, 线2起点, 线2终点")
            return
        try:
            l1 = float(self.input_len1.text())
            l2 = float(self.input_len2.text())
        except ValueError:
            QMessageBox.warning(self, "错误", "长度必须是数字")
            return
        if self.calibrator.calibrate(points, l1, l2):
            scale = 1.0 / self.calibrator.scale_factor
            self.lbl_calib_status.setText(f"✅ 已标定 (1px ≈ {scale:.3f} cm)")
            self.lbl_calib_status.setObjectName("lblStatusGood")
            self.lbl_calib_status.setStyle(self.lbl_calib_status.style())
            self.update_status("标定成功！")
            reply = QMessageBox.question(self, "标定完成", "标定成功！\n是否立即前往 '智能分析' 页面？", QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
            if reply == QMessageBox.StandardButton.Yes:
                self.tabs.setCurrentIndex(2)
        else:
            QMessageBox.warning(self, "失败", "标定计算失败，请检查点的位置是否合理")
    def save_calibration_file(self):
        if not self.calibrator.is_calibrated():
            QMessageBox.warning(self, "提示", "尚未完成标定，无法保存")
            return
        fname, _ = QFileDialog.getSaveFileName(self, "保存标定参数", "", "JSON Files (*.json)")
        if fname:
            if self.calibrator.save_calibration(fname):
                QMessageBox.information(self, "成功", "标定参数已保存")
            else:
                QMessageBox.critical(self, "错误", "保存失败")
    def load_calibration_file(self):
        fname, _ = QFileDialog.getOpenFileName(self, "加载标定参数", "", "JSON Files (*.json)")
        if fname:
            if self.calibrator.load_calibration(fname):
                scale = 1.0 / self.calibrator.scale_factor
                self.lbl_calib_status.setText(f"✅ 已标定 (1px ≈ {scale:.3f} cm)")
                self.lbl_calib_status.setObjectName("lblStatusGood")
                self.lbl_calib_status.setStyle(self.lbl_calib_status.style())
                self.input_len1.setText(str(self.calibrator.line1_length))
                self.input_len2.setText(str(self.calibrator.line2_length))
                self.update_status("标定参数加载成功")
                QMessageBox.information(self, "成功", "标定参数已加载")
            else:
                QMessageBox.critical(self, "错误", "加载失败")
    def select_model(self):
        f, _ = QFileDialog.getOpenFileName(self, "选择模型", os.path.dirname(self.yolo_model_path), "YOLO (*.pt *.pth)")
        if f:
            self.yolo_model_path = f
            self.lbl_model_name.setText(f"模型: {os.path.basename(f)}")
    def run_full_analysis(self):
        if self.current_image is None:
            QMessageBox.warning(self, "提示", "没有图像！请先在 Tab 1 加载图像。")
            self.tabs.setCurrentIndex(0)
            return
        self.btn_run_analysis.setEnabled(False)
        self.txt_result_info.setText("正在运行检测 (Step 1/2)...")
        self.update_status("正在进行目标检测...")
        self.detect_worker = SegmentWorker(self.current_image, self.yolo_model_path)
        self.detect_worker.finished.connect(self.on_detection_finished)
        self.detect_worker.start()
    def on_detection_finished(self, result_img, results, msg):
        if result_img is None:
            self.btn_run_analysis.setEnabled(True)
            self.txt_result_info.setText(f"检测失败: {msg}")
            QMessageBox.warning(self, "错误", msg)
            return
        self.egg_positions = []
        self.barrier_positions = []
        self.egg_masks = []
        self.barrier_masks = []
        if results and results.boxes is not None:
            boxes = results.boxes
            masks = results.masks
            for i, box in enumerate(boxes):
                cls_id = int(box.cls[0])
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                mask = None
                if masks is not None:
                     mask = masks.data[i].cpu().numpy()
                if cls_id == 0:
                    self.egg_positions.append((cx, cy))
                    self.egg_masks.append(mask)
                elif cls_id == 1:
                    self.barrier_positions.append((cx, cy))
                    self.barrier_masks.append(mask)
        self.txt_result_info.setText(f"检测完成 ({len(self.egg_positions)} 鸭蛋)。\n正在规划路径 (Step 2/2)...")
        self.update_status("正在规划路径...")
        h, w = self.current_image.shape[:2]
        algo = self.combo_algo.currentText()
        self.plan_worker = PathPlannerWorker(self.current_image, self.egg_positions, self.barrier_positions, self.egg_masks, self.barrier_masks, algo, (h, w), self.calibrator)
        self.plan_worker.finished.connect(self.on_planning_finished)
        self.plan_worker.start()
    def on_planning_finished(self, result_img, path, msg):
        self.btn_run_analysis.setEnabled(True)
        if result_img is not None:
            self.result_image_cache = result_img
            self.analysis_viewer.load_image(result_img)
            self.btn_export.setEnabled(True)
            final_msg = f"分析完成！\n\n🎯 鸭蛋: {len(self.egg_positions)}\n🚧 障碍: {len(self.barrier_positions)}\n📏 路径: {msg}"
            self.txt_result_info.setText(final_msg)
            self.update_status("分析完成")
        else:
            self.txt_result_info.setText(f"规划失败: {msg}")
            self.btn_export.setEnabled(False)
    def export_result_image(self):
        if not hasattr(self, 'result_image_cache') or self.result_image_cache is None:
            return
        fname, _ = QFileDialog.getSaveFileName(self, "导出图片", "analysis_result.jpg", "Images (*.jpg *.png)")
        if fname:
            cv2.imwrite(fname, self.result_image_cache)
            QMessageBox.information(self, "成功", f"结果已保存至:\n{fname}")
if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = IntegratedGUI()
    window.show()
    sys.exit(app.exec())
