import sys
import os
import json
import cv2
import numpy as np
import glob
from datetime import datetime
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QLineEdit, QTextEdit, QProgressBar, QComboBox, QFileDialog, QGroupBox, QTableWidget, QTableWidgetItem, QSpinBox, QDoubleSpinBox, QTabWidget, QScrollArea)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QPixmap, QImage
# Get the directory where main.py is located
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
# Get the parent directory (algorithm_comparison_module)
PARENT_DIR = os.path.dirname(CURRENT_DIR)

sys.path.append(CURRENT_DIR)
from adapters.torchvision_maskrcnn_adapter import TorchvisionMaskRCNNAdapter
from adapters.unet_adapter import UNetAdapter
from adapters.sam2_adapter import SAM2Adapter
from adapters.yolo_seg_adapter import YOLOSegAdapter

CLASS_COLORS = {
    0: (0, 0, 0),
    1: (0, 255, 0),
    2: (255, 0, 0),
    3: (0, 0, 255),
    4: (255, 255, 0),
}



DEFAULT_WEIGHTS = {
    'Mask R-CNN': os.path.join(CURRENT_DIR, 'output', 'maskrcnn_best.pth'),
    'U-Net': os.path.join(CURRENT_DIR, 'output', 'unet_best.pth'),
    'SAM2': os.path.join(PARENT_DIR, 'sam2-main', 'checkpoints', 'sam2.1_hiera_tiny.pt'),
    'YOLOv13': os.path.join(PARENT_DIR, 'SC3Net', 'runs', 'segment', 'yolov13_egg_seg_1280', 'weights', 'best.pt'),
}
class TrainingThread(QThread):
    progress_signal = pyqtSignal(int, int, dict)
    log_signal = pyqtSignal(str, str)
    finished_signal = pyqtSignal(dict)
    def __init__(self, adapter, dataset_path, epochs, batch_size, learning_rate, output_dir):
        super().__init__()
        self.adapter = adapter
        self.dataset_path = dataset_path
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.output_dir = output_dir
    def run(self):
        def progress_cb(current, total, **kwargs):
            self.progress_signal.emit(current, total, kwargs)
        def log_cb(message, level='info'):
            self.log_signal.emit(message, level)
        result = self.adapter.train(self.dataset_path, self.epochs, self.batch_size, self.learning_rate, self.output_dir, progress_callback=progress_cb, log_callback=log_cb)
        self.finished_signal.emit(result)
class EvaluationThread(QThread):
    progress_signal = pyqtSignal(int, int)
    log_signal = pyqtSignal(str, str)
    finished_signal = pyqtSignal(dict)
    def __init__(self, adapter, model_path, dataset_path, subset):
        super().__init__()
        self.adapter = adapter
        self.model_path = model_path
        self.dataset_path = dataset_path
        self.subset = subset
    def run(self):
        def progress_cb(current, total):
            self.progress_signal.emit(current, total)
        def log_cb(message, level='info'):
            self.log_signal.emit(message, level)
        result = self.adapter.evaluate(self.model_path, self.dataset_path, self.subset, progress_callback=progress_cb, log_callback=log_cb)
        self.finished_signal.emit(result)

class BatchInferenceThread(QThread):
    progress_signal = pyqtSignal(int, int)
    log_signal = pyqtSignal(str, str)
    finished_signal = pyqtSignal(list)

    def __init__(self, adapter, model_path, image_paths):
        super().__init__()
        self.adapter = adapter
        self.model_path = model_path
        self.image_paths = image_paths

    def run(self):
        results = []
        total = len(self.image_paths)
        for i, image_path in enumerate(self.image_paths):
            def log_cb(message, level='info'):
                # Prefix log message with filename to identify which image is being processed
                self.log_signal.emit(f"[{os.path.basename(image_path)}] {message}", level)
            
            try:
                result = self.adapter.predict(self.model_path, image_path, '', log_callback=log_cb)
                results.append((image_path, result))
            except Exception as e:
                self.log_signal.emit(f"Error processing {os.path.basename(image_path)}: {str(e)}", 'error')
                results.append((image_path, {'status': 'error', 'error': str(e)}))
            
            self.progress_signal.emit(i + 1, total)
        
        self.finished_signal.emit(results)

class InferenceThread(QThread):
    log_signal = pyqtSignal(str, str)
    finished_signal = pyqtSignal(dict)
    def __init__(self, adapter, model_path, image_path):
        super().__init__()
        self.adapter = adapter
        self.model_path = model_path
        self.image_path = image_path
    def run(self):
        def log_cb(message, level='info'):
            self.log_signal.emit(message, level)
        result = self.adapter.predict(self.model_path, self.image_path, '', log_callback=log_cb)
        self.finished_signal.emit(result)

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.init_ui()
        self.adapter = None
        self.training_thread = None
        self.evaluation_thread = None
        self.inference_thread = None
        self.current_image_path = None
        self.current_result = None
    def init_ui(self):
        self.setWindowTitle('模型训练与评估系统')
        self.setGeometry(100, 100, 1200, 800)
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        tabs = QTabWidget()
        main_layout.addWidget(tabs)
        train_tab = self.create_train_tab()
        eval_tab = self.create_eval_tab()
        inference_tab = self.create_inference_tab()
        tabs.addTab(train_tab, '训练')
        tabs.addTab(eval_tab, '评估')
        tabs.addTab(inference_tab, '推理预览')
    def create_train_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        model_group = QGroupBox('模型选择')
        model_layout = QHBoxLayout()
        model_layout.addWidget(QLabel('模型:'))
        self.model_combo = QComboBox()
        self.model_combo.addItems(['Mask R-CNN', 'YOLOv8', 'U-Net', 'SAM2'])
        self.model_combo.currentTextChanged.connect(self.on_model_changed)
        model_layout.addWidget(self.model_combo)
        model_group.setLayout(model_layout)
        layout.addWidget(model_group)
        dataset_group = QGroupBox('数据集设置')
        dataset_layout = QVBoxLayout()
        dataset_path_layout = QHBoxLayout()
        dataset_path_layout.addWidget(QLabel('数据集路径:'))
        self.dataset_path_edit = QLineEdit(os.path.join(PARENT_DIR, 'SC3Net', 'egg_seg_split'))
        dataset_path_layout.addWidget(self.dataset_path_edit)
        dataset_browse_btn = QPushButton('浏览')
        dataset_browse_btn.clicked.connect(self.browse_dataset)
        dataset_path_layout.addWidget(dataset_browse_btn)
        dataset_layout.addLayout(dataset_path_layout)
        dataset_group.setLayout(dataset_layout)
        layout.addWidget(dataset_group)
        params_group = QGroupBox('训练参数')
        params_layout = QVBoxLayout()
        epochs_layout = QHBoxLayout()
        epochs_layout.addWidget(QLabel('训练轮数:'))
        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 1000)
        self.epochs_spin.setValue(100)
        epochs_layout.addWidget(self.epochs_spin)
        params_layout.addLayout(epochs_layout)
        batch_layout = QHBoxLayout()
        batch_layout.addWidget(QLabel('批次大小:'))
        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 64)
        self.batch_spin.setValue(2)
        batch_layout.addWidget(self.batch_spin)
        params_layout.addLayout(batch_layout)
        lr_layout = QHBoxLayout()
        lr_layout.addWidget(QLabel('学习率:'))
        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setDecimals(6)
        self.lr_spin.setRange(0.000001, 1.0)
        self.lr_spin.setValue(0.001)
        lr_layout.addWidget(self.lr_spin)
        params_layout.addLayout(lr_layout)
        output_layout = QHBoxLayout()
        output_layout.addWidget(QLabel('输出目录:'))
        self.output_dir_edit = QLineEdit('./output')
        output_layout.addWidget(self.output_dir_edit)
        output_browse_btn = QPushButton('浏览')
        output_browse_btn.clicked.connect(self.browse_output_dir)
        output_layout.addWidget(output_browse_btn)
        params_layout.addLayout(output_layout)
        params_group.setLayout(params_layout)
        layout.addWidget(params_group)
        control_layout = QHBoxLayout()
        self.train_btn = QPushButton('开始训练')
        self.train_btn.clicked.connect(self.start_training)
        control_layout.addWidget(self.train_btn)
        self.stop_train_btn = QPushButton('停止训练')
        self.stop_train_btn.setEnabled(False)
        control_layout.addWidget(self.stop_train_btn)
        layout.addLayout(control_layout)
        progress_group = QGroupBox('训练进度')
        progress_layout = QVBoxLayout()
        self.train_progress_bar = QProgressBar()
        progress_layout.addWidget(self.train_progress_bar)
        self.train_log_text = QTextEdit()
        self.train_log_text.setReadOnly(True)
        self.train_log_text.setMaximumHeight(200)
        progress_layout.addWidget(self.train_log_text)
        progress_group.setLayout(progress_layout)
        layout.addWidget(progress_group)
        layout.addStretch()
        return widget
    def create_eval_tab(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        model_group = QGroupBox('模型设置')
        model_layout = QVBoxLayout()
        model_path_layout = QHBoxLayout()
        model_path_layout.addWidget(QLabel('模型路径:'))
        self.model_path_edit = QLineEdit()
        model_path_layout.addWidget(self.model_path_edit)
        model_browse_btn = QPushButton('浏览')
        model_browse_btn.clicked.connect(self.browse_model)
        model_path_layout.addWidget(model_browse_btn)
        model_layout.addLayout(model_path_layout)
        dataset_path_layout = QHBoxLayout()
        dataset_path_layout.addWidget(QLabel('数据集路径:'))
        self.eval_dataset_path_edit = QLineEdit(os.path.join(PARENT_DIR, 'SC3Net', 'egg_seg_split'))
        dataset_path_layout.addWidget(self.eval_dataset_path_edit)
        eval_dataset_browse_btn = QPushButton('浏览')
        eval_dataset_browse_btn.clicked.connect(self.browse_eval_dataset)
        dataset_path_layout.addWidget(eval_dataset_browse_btn)
        model_layout.addLayout(dataset_path_layout)
        subset_layout = QHBoxLayout()
        subset_layout.addWidget(QLabel('数据子集:'))
        self.subset_combo = QComboBox()
        self.subset_combo.addItems(['train', 'val', 'test'])
        self.subset_combo.setCurrentText('test')
        subset_layout.addWidget(self.subset_combo)
        model_layout.addLayout(subset_layout)
        model_group.setLayout(model_layout)
        layout.addWidget(model_group)
        eval_btn = QPushButton('开始评估')
        eval_btn.clicked.connect(self.start_evaluation)
        layout.addWidget(eval_btn)
        progress_group = QGroupBox('评估进度')
        progress_layout = QVBoxLayout()
        self.eval_progress_bar = QProgressBar()
        progress_layout.addWidget(self.eval_progress_bar)
        self.eval_log_text = QTextEdit()
        self.eval_log_text.setReadOnly(True)
        self.eval_log_text.setMaximumHeight(150)
        progress_layout.addWidget(self.eval_log_text)
        progress_group.setLayout(progress_layout)
        layout.addWidget(progress_group)
        results_group = QGroupBox('评估结果')
        results_layout = QVBoxLayout()
        box_label = QLabel('Box 指标:')
        box_label.setFont(QFont('Arial', 10, QFont.Bold))
        results_layout.addWidget(box_label)
        self.box_table = QTableWidget()
        self.box_table.setColumnCount(4)
        self.box_table.setHorizontalHeaderLabels(['类别', 'Precision', 'Recall', 'mAP50'])
        self.box_table.setMaximumHeight(150)
        results_layout.addWidget(self.box_table)
        mask_label = QLabel('Mask 指标:')
        mask_label.setFont(QFont('Arial', 10, QFont.Bold))
        results_layout.addWidget(mask_label)
        self.mask_table = QTableWidget()
        self.mask_table.setColumnCount(4)
        self.mask_table.setHorizontalHeaderLabels(['类别', 'Precision', 'Recall', 'mAP50'])
        self.mask_table.setMaximumHeight(150)
        results_layout.addWidget(self.mask_table)
        export_btn = QPushButton('导出结果')
        export_btn.clicked.connect(self.export_results)
        results_layout.addWidget(export_btn)
        results_group.setLayout(results_layout)
        layout.addWidget(results_group)
        layout.addStretch()
        return widget
    def on_model_changed(self, model_name):
        if model_name == 'Mask R-CNN':
            self.adapter = TorchvisionMaskRCNNAdapter({'name': 'Mask R-CNN', 'num_classes': 3, 'class_names': ['egg', 'barrier']})
        elif model_name == 'U-Net':
            self.adapter = UNetAdapter({'name': 'U-Net', 'n_classes': 3, 'n_channels': 3, 'class_names': ['background', 'egg', 'barrier']})
        elif model_name == 'SAM2':
            self.adapter = SAM2Adapter({'name': 'SAM2', 'class_names': ['egg', 'barrier']})
        else:
            self.train_log_text.append(f'模型 {model_name} 尚未实现')
    def browse_dataset(self):
        path = QFileDialog.getExistingDirectory(self, '选择数据集目录')
        if path:
            self.dataset_path_edit.setText(path)
    def browse_output_dir(self):
        path = QFileDialog.getExistingDirectory(self, '选择输出目录')
        if path:
            self.output_dir_edit.setText(path)
    def browse_model(self):
        path, _ = QFileDialog.getOpenFileName(self, '选择模型文件', '', 'Model Files (*.h5 *.pth *.pt)')
        if path:
            self.model_path_edit.setText(path)
    def browse_eval_dataset(self):
        path = QFileDialog.getExistingDirectory(self, '选择数据集目录')
        if path:
            self.eval_dataset_path_edit.setText(path)
    def start_training(self):
        model_name = self.model_combo.currentText()
        if model_name == 'Mask R-CNN':
            self.adapter = TorchvisionMaskRCNNAdapter({'name': 'Mask R-CNN', 'num_classes': 3, 'class_names': ['egg', 'barrier']})
        elif model_name == 'U-Net':
            self.adapter = UNetAdapter({'name': 'U-Net', 'n_classes': 3, 'n_channels': 3, 'class_names': ['background', 'egg', 'barrier']})
        elif model_name == 'SAM2':
            self.train_log_text.append('SAM2不支持训练，请使用评估功能')
            return
        else:
            self.train_log_text.append(f'模型 {model_name} 尚未实现')
            return
        self.train_btn.setEnabled(False)
        self.stop_train_btn.setEnabled(True)
        self.train_log_text.clear()
        self.train_progress_bar.setValue(0)
        dataset_path = self.dataset_path_edit.text()
        epochs = self.epochs_spin.value()
        batch_size = self.batch_spin.value()
        learning_rate = self.lr_spin.value()
        output_dir = self.output_dir_edit.text()
        self.training_thread = TrainingThread(self.adapter, dataset_path, epochs, batch_size, learning_rate, output_dir)
        self.training_thread.progress_signal.connect(self.on_train_progress)
        self.training_thread.log_signal.connect(self.on_train_log)
        self.training_thread.finished_signal.connect(self.on_train_finished)
        self.training_thread.start()
    def on_train_progress(self, current, total, kwargs):
        progress = int((current / total) * 100)
        self.train_progress_bar.setValue(progress)
    def on_train_log(self, message, level):
        self.train_log_text.append(f'[{level.upper()}] {message}')
        self.train_log_text.verticalScrollBar().setValue(self.train_log_text.verticalScrollBar().maximum())
    def on_train_finished(self, result):
        self.train_btn.setEnabled(True)
        self.stop_train_btn.setEnabled(False)
        if result['status'] == 'success':
            self.train_log_text.append(f'\n训练成功完成')
            self.train_log_text.append(f'模型路径: {result["model_path"]}')
            self.train_log_text.append(f'训练耗时: {result["training_time"]:.2f} 秒')
            self.model_path_edit.setText(result['model_path'])
        else:
            self.train_log_text.append(f'\n训练失败: {result.get("error", "未知错误")}')
    def start_evaluation(self):
        if not self.model_path_edit.text():
            self.eval_log_text.append('错误: 请先选择模型文件')
            return
        model_name = self.model_combo.currentText()
        if model_name == 'Mask R-CNN':
            self.adapter = TorchvisionMaskRCNNAdapter({'name': 'Mask R-CNN', 'num_classes': 3, 'class_names': ['egg', 'barrier']})
        elif model_name == 'U-Net':
            self.adapter = UNetAdapter({'name': 'U-Net', 'n_classes': 3, 'n_channels': 3, 'class_names': ['background', 'egg', 'barrier']})
        elif model_name == 'SAM2':
            self.adapter = SAM2Adapter({'name': 'SAM2', 'class_names': ['egg', 'barrier']})
        else:
            self.eval_log_text.append('错误: 当前模型尚未实现')
            return
        self.eval_log_text.clear()
        self.eval_progress_bar.setValue(0)
        model_path = self.model_path_edit.text()
        dataset_path = self.eval_dataset_path_edit.text()
        subset = self.subset_combo.currentText()
        self.evaluation_thread = EvaluationThread(self.adapter, model_path, dataset_path, subset)
        self.evaluation_thread.progress_signal.connect(self.on_eval_progress)
        self.evaluation_thread.log_signal.connect(self.on_eval_log)
        self.evaluation_thread.finished_signal.connect(self.on_eval_finished)
        self.evaluation_thread.start()
    def on_eval_progress(self, current, total):
        progress = int((current / total) * 100)
        self.eval_progress_bar.setValue(progress)
    def on_eval_log(self, message, level):
        self.eval_log_text.append(f'[{level.upper()}] {message}')
        self.eval_log_text.verticalScrollBar().setValue(self.eval_log_text.verticalScrollBar().maximum())
    def on_eval_finished(self, result):
        if result['status'] == 'success':
            self.eval_log_text.append('\n评估成功完成')
            self.display_metrics(result)
            self.current_result = result
        else:
            self.eval_log_text.append(f'\n评估失败: {result.get("error", "未知错误")}')
    def display_metrics(self, result):
        if 'box_metrics' in result:
            box_metrics = result['box_metrics']
            self.box_table.setRowCount(len(box_metrics['per_class']) + 1)
            self.box_table.setItem(0, 0, QTableWidgetItem('All'))
            self.box_table.setItem(0, 1, QTableWidgetItem(f"{box_metrics['precision']:.3f}"))
            self.box_table.setItem(0, 2, QTableWidgetItem(f"{box_metrics['recall']:.3f}"))
            self.box_table.setItem(0, 3, QTableWidgetItem(f"{box_metrics['mAP50']:.3f}"))
            row = 1
            for class_name, metrics in box_metrics['per_class'].items():
                self.box_table.setItem(row, 0, QTableWidgetItem(class_name))
                self.box_table.setItem(row, 1, QTableWidgetItem(f"{metrics['precision']:.3f}"))
                self.box_table.setItem(row, 2, QTableWidgetItem(f"{metrics['recall']:.3f}"))
                self.box_table.setItem(row, 3, QTableWidgetItem(f"{metrics['AP']:.3f}"))
                row += 1
        if 'mask_metrics' in result:
            mask_metrics = result['mask_metrics']
            self.mask_table.setRowCount(len(mask_metrics['per_class']) + 1)
            self.mask_table.setItem(0, 0, QTableWidgetItem('All'))
            self.mask_table.setItem(0, 1, QTableWidgetItem(f"{mask_metrics['precision']:.3f}"))
            self.mask_table.setItem(0, 2, QTableWidgetItem(f"{mask_metrics['recall']:.3f}"))
            self.mask_table.setItem(0, 3, QTableWidgetItem(f"{mask_metrics['mAP50']:.3f}"))
            row = 1
            for class_name, metrics in mask_metrics['per_class'].items():
                self.mask_table.setItem(row, 0, QTableWidgetItem(class_name))
                self.mask_table.setItem(row, 1, QTableWidgetItem(f"{metrics['precision']:.3f}"))
                self.mask_table.setItem(row, 2, QTableWidgetItem(f"{metrics['recall']:.3f}"))
                self.mask_table.setItem(row, 3, QTableWidgetItem(f"{metrics['AP']:.3f}"))
                row += 1
    def export_results(self):
        if not hasattr(self, 'current_result'):
            self.eval_log_text.append('错误: 没有可导出的结果')
            return
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'evaluation_results_{timestamp}.json'
        path, _ = QFileDialog.getSaveFileName(self, '保存结果', filename, 'JSON Files (*.json)')
        if path:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(self.current_result, f, indent=2, ensure_ascii=False)
            self.eval_log_text.append(f'结果已导出到: {path}')
    def create_inference_tab(self):
        widget = QWidget()
        layout = QHBoxLayout(widget)
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_panel.setMaximumWidth(400)
        model_group = QGroupBox('模型设置')
        model_layout = QVBoxLayout()
        model_type_layout = QHBoxLayout()
        model_type_layout.addWidget(QLabel('模型类型:'))
        self.inf_model_combo = QComboBox()
        self.inf_model_combo.addItems(['Mask R-CNN', 'U-Net', 'SAM2', 'YOLOv13'])
        self.inf_model_combo.currentTextChanged.connect(self.on_inf_model_changed)
        model_type_layout.addWidget(self.inf_model_combo)
        model_layout.addLayout(model_type_layout)
        weight_layout = QHBoxLayout()
        weight_layout.addWidget(QLabel('权重文件:'))
        self.inf_weight_edit = QLineEdit()
        self.inf_weight_edit.setText(DEFAULT_WEIGHTS.get('Mask R-CNN', ''))
        weight_layout.addWidget(self.inf_weight_edit)
        weight_browse_btn = QPushButton('浏览')
        weight_browse_btn.clicked.connect(self.browse_inf_weight)
        weight_layout.addWidget(weight_browse_btn)
        model_layout.addLayout(weight_layout)
        model_group.setLayout(model_layout)
        left_layout.addWidget(model_group)

        image_group = QGroupBox('图片/文件夹设置')
        image_layout = QVBoxLayout()
        
        # Single Image
        image_path_layout = QHBoxLayout()
        image_path_layout.addWidget(QLabel('单张图片:'))
        self.inf_image_edit = QLineEdit()
        image_path_layout.addWidget(self.inf_image_edit)
        image_browse_btn = QPushButton('浏览')
        image_browse_btn.clicked.connect(self.browse_inf_image)
        image_path_layout.addWidget(image_browse_btn)
        image_layout.addLayout(image_path_layout)

        # Batch Folder
        folder_path_layout = QHBoxLayout()
        folder_path_layout.addWidget(QLabel('批量文件夹:'))
        self.inf_folder_edit = QLineEdit()
        folder_path_layout.addWidget(self.inf_folder_edit)
        folder_browse_btn = QPushButton('浏览')
        folder_browse_btn.clicked.connect(self.browse_inf_folder)
        folder_path_layout.addWidget(folder_browse_btn)
        image_layout.addLayout(folder_path_layout)

        image_group.setLayout(image_layout)
        left_layout.addWidget(image_group)

        btn_layout = QHBoxLayout()
        self.inf_run_btn = QPushButton('单张推理')
        self.inf_run_btn.clicked.connect(self.start_inference)
        btn_layout.addWidget(self.inf_run_btn)
        self.inf_save_btn = QPushButton('保存单张结果')
        self.inf_save_btn.clicked.connect(self.save_inference_result)
        self.inf_save_btn.setEnabled(False)
        btn_layout.addWidget(self.inf_save_btn)
        left_layout.addLayout(btn_layout)

        # Batch Buttons
        batch_btn_layout = QHBoxLayout()
        self.inf_batch_run_btn = QPushButton('批量推理')
        self.inf_batch_run_btn.clicked.connect(self.start_batch_inference)
        batch_btn_layout.addWidget(self.inf_batch_run_btn)
        self.inf_batch_save_btn = QPushButton('一键保存所有结果')
        self.inf_batch_save_btn.clicked.connect(self.save_batch_inference_results)
        self.inf_batch_save_btn.setEnabled(False)
        batch_btn_layout.addWidget(self.inf_batch_save_btn)
        left_layout.addLayout(batch_btn_layout)

        log_group = QGroupBox('推理日志')
        log_layout = QVBoxLayout()
        self.inf_log_text = QTextEdit()
        self.inf_log_text.setReadOnly(True)
        self.inf_log_text.setMaximumHeight(200)
        log_layout.addWidget(self.inf_log_text)
        log_group.setLayout(log_layout)
        left_layout.addWidget(log_group)
        left_layout.addStretch()
        layout.addWidget(left_panel)
        preview_group = QGroupBox('预览')
        preview_layout = QVBoxLayout()
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        self.inf_image_label = QLabel('选择图片后进行推理')
        self.inf_image_label.setAlignment(Qt.AlignCenter)
        self.inf_image_label.setMinimumSize(600, 500)
        scroll_area.setWidget(self.inf_image_label)
        preview_layout.addWidget(scroll_area)
        preview_group.setLayout(preview_layout)
        layout.addWidget(preview_group, 1)
        return widget
    def on_inf_model_changed(self, model_name):
        if model_name in DEFAULT_WEIGHTS:
            self.inf_weight_edit.setText(DEFAULT_WEIGHTS[model_name])
    def browse_inf_weight(self):
        path, _ = QFileDialog.getOpenFileName(self, '选择权重文件', '', 'Model Files (*.pth *.pt)')
        if path:
            self.inf_weight_edit.setText(path)
    def browse_inf_image(self):
        path, _ = QFileDialog.getOpenFileName(self, '选择图片', '', 'Image Files (*.jpg *.jpeg *.png *.bmp)')
        if path:
            self.inf_image_edit.setText(path)
            self.current_image_path = path
            self.display_original_image(path)
    def display_original_image(self, image_path):
        pixmap = QPixmap(image_path)
        if pixmap.width() > 800:
            pixmap = pixmap.scaledToWidth(800, Qt.SmoothTransformation)
        self.inf_image_label.setPixmap(pixmap)
    def start_inference(self):
        image_path = self.inf_image_edit.text()
        weight_path = self.inf_weight_edit.text()
        if not image_path or not os.path.exists(image_path):
            self.inf_log_text.append('错误: 请选择有效的图片路径')
            return
        if not weight_path or not os.path.exists(weight_path):
            self.inf_log_text.append('错误: 请选择有效的权重文件')
            return
        model_name = self.inf_model_combo.currentText()
        if model_name == 'Mask R-CNN':
            self.adapter = TorchvisionMaskRCNNAdapter({'name': 'Mask R-CNN', 'num_classes': 3, 'class_names': ['egg', 'barrier']})
        elif model_name == 'U-Net':
            self.adapter = UNetAdapter({'name': 'U-Net', 'n_classes': 3, 'n_channels': 3, 'class_names': ['background', 'egg', 'barrier']})
        elif model_name == 'SAM2':
            self.adapter = SAM2Adapter({'name': 'SAM2', 'class_names': ['egg', 'barrier']})
        elif model_name == 'YOLOv13':
            self.adapter = YOLOSegAdapter({'name': 'YOLOv13', 'class_names': ['egg', 'barrier']})
        else:
            self.inf_log_text.append(f'错误: 模型 {model_name} 不支持')
            return
        self.inf_run_btn.setEnabled(False)
        self.inf_save_btn.setEnabled(False)
        self.inf_log_text.clear()
        self.current_image_path = image_path
        self.inference_thread = InferenceThread(self.adapter, weight_path, image_path)
        self.inference_thread.log_signal.connect(self.on_inf_log)
        self.inference_thread.finished_signal.connect(self.on_inf_finished)
        self.inference_thread.start()
    def on_inf_log(self, message, level):
        self.inf_log_text.append(f'[{level.upper()}] {message}')
        self.inf_log_text.verticalScrollBar().setValue(self.inf_log_text.verticalScrollBar().maximum())
    def on_inf_finished(self, result):
        self.inf_run_btn.setEnabled(True)
        if result['status'] == 'success':
            self.inf_log_text.append(f'\n推理成功完成')
            self.inf_log_text.append(f'检测到 {len(result.get("detections", []))} 个目标')
            self.inf_log_text.append(f'耗时: {result.get("inference_time", 0):.3f}s')
            self.current_result = result
            self.visualize_result(result)
            self.inf_save_btn.setEnabled(True)
        else:
            self.inf_log_text.append(f'\n推理失败: {result.get("error", "未知错误")}')
    def visualize_result(self, result):
        blended = self.get_visualized_image(self.current_image_path, result)
        if blended is None:
            self.inf_log_text.append('错误: 无法加载原图')
            return
        self.result_image = blended.copy()
        h, w, c = blended.shape
        bytes_per_line = 3 * w
        q_img = QImage(blended.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(q_img)
        if pixmap.width() > 800:
            pixmap = pixmap.scaledToWidth(800, Qt.SmoothTransformation)
        self.inf_image_label.setPixmap(pixmap)

    def get_visualized_image(self, image_path, result):
        if not os.path.exists(image_path):
            return None
        original = cv2.imread(image_path)
        if original is None:
            return None
        original = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        overlay = original.copy()
        model_name = self.inf_model_combo.currentText()
        if model_name == 'U-Net':
            if 'mask' in result:
                mask = result['mask']
                for class_id in range(1, 3):
                    color = CLASS_COLORS.get(class_id, (128, 128, 128))
                    overlay[mask == class_id] = color
        else:
            detections = result.get('detections', [])
            for det in detections:
                # Draw Mask
                mask = det.get('mask', None)
                if mask is not None:
                    class_id = det.get('class', 1)
                    color = CLASS_COLORS.get(class_id, (128, 128, 128))
                    if mask.shape[:2] != original.shape[:2]:
                        mask = cv2.resize(mask.astype(np.uint8), (original.shape[1], original.shape[0]), interpolation=cv2.INTER_NEAREST)
                    overlay[mask > 0] = color
                
                # Draw Box
                box = det.get('box', None)
                if box is not None:
                    class_id = det.get('class', 1)
                    # Convert color to BGR for cv2.rectangle (CLASS_COLORS is likely RGB or BGR, need to check)
                    # Assuming CLASS_COLORS is RGB based on previous usage, but cv2 uses BGR.
                    # QImage uses RGB. overlay is RGB. So we should use RGB color.
                    color = CLASS_COLORS.get(class_id, (128, 128, 128))
                    
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                    
                    # Draw Label
                    label = f"{det.get('class_name', 'obj')} {det.get('confidence', 0):.2f}"
                    cv2.putText(overlay, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        alpha = 0.5
        blended = cv2.addWeighted(original, 1 - alpha, overlay, alpha, 0)
        return blended

    def save_inference_result(self):
        if not hasattr(self, 'result_image'):
            self.inf_log_text.append('错误: 没有可保存的结果')
            return
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        default_name = f'inference_result_{timestamp}.png'
        path, selected_filter = QFileDialog.getSaveFileName(self, '保存结果图片', default_name, 'PNG Files (*.png);;JPEG Files (*.jpg)')
        if path:
            if not path.lower().endswith(('.png', '.jpg', '.jpeg')):
                if 'PNG' in selected_filter:
                    path += '.png'
                else:
                    path += '.jpg'
            result_bgr = cv2.cvtColor(self.result_image, cv2.COLOR_RGB2BGR)
            success = cv2.imwrite(path, result_bgr)
            if success:
                self.inf_log_text.append(f'结果已保存到: {path}')
            else:
                self.inf_log_text.append(f'错误: 保存失败，请检查路径')

    def browse_inf_folder(self):
        path = QFileDialog.getExistingDirectory(self, '选择包含图片的文件夹')
        if path:
            self.inf_folder_edit.setText(path)

    def start_batch_inference(self):
        folder_path = self.inf_folder_edit.text()
        weight_path = self.inf_weight_edit.text()
        
        if not folder_path or not os.path.exists(folder_path):
            self.inf_log_text.append('错误: 请选择有效的文件夹路径')
            return
        if not weight_path or not os.path.exists(weight_path):
            self.inf_log_text.append('错误: 请选择有效的权重文件')
            return

        model_name = self.inf_model_combo.currentText()
        if model_name == 'Mask R-CNN':
            self.adapter = TorchvisionMaskRCNNAdapter({'name': 'Mask R-CNN', 'num_classes': 3, 'class_names': ['egg', 'barrier']})
        elif model_name == 'U-Net':
            self.adapter = UNetAdapter({'name': 'U-Net', 'n_classes': 3, 'n_channels': 3, 'class_names': ['background', 'egg', 'barrier']})
        elif model_name == 'SAM2':
            self.adapter = SAM2Adapter({'name': 'SAM2', 'class_names': ['egg', 'barrier']})
        elif model_name == 'YOLOv13':
            self.adapter = YOLOSegAdapter({'name': 'YOLOv13', 'class_names': ['egg', 'barrier']})
        else:
            self.inf_log_text.append(f'错误: 模型 {model_name} 不支持')
            return
        
        extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.JPG', '*.JPEG', '*.PNG', '*.BMP']
        image_paths = []
        for ext in extensions:
            image_paths.extend(glob.glob(os.path.join(folder_path, ext)))
        
        if not image_paths:
            self.inf_log_text.append('错误: 文件夹中未找到图片')
            return
            
        # Deduplicate paths
        image_paths = sorted(list(set(image_paths)))

        self.inf_log_text.append(f'找到 {len(image_paths)} 张图片，开始批量推理...')
        
        self.inf_batch_run_btn.setEnabled(False)
        self.inf_batch_save_btn.setEnabled(False)
        
        self.batch_inference_thread = BatchInferenceThread(self.adapter, weight_path, image_paths)
        self.batch_inference_thread.log_signal.connect(self.on_inf_log)
        self.batch_inference_thread.progress_signal.connect(self.on_batch_progress)
        self.batch_inference_thread.finished_signal.connect(self.on_batch_finished)
        self.batch_inference_thread.start()

    def on_batch_progress(self, current, total):
        if current % 1 == 0 or current == total:
             self.inf_log_text.append(f'进度: {current}/{total}')
             self.inf_log_text.verticalScrollBar().setValue(self.inf_log_text.verticalScrollBar().maximum())
    
    def on_batch_finished(self, results):
        self.inf_batch_run_btn.setEnabled(True)
        self.inf_batch_save_btn.setEnabled(True)
        self.batch_results = results
        self.inf_log_text.append(f'批量推理完成。共 {len(results)} 张图片。')
        self.inf_log_text.append('点击"一键保存所有结果"将结果保存到原文件夹。')

    def save_batch_inference_results(self):
        if not hasattr(self, 'batch_results'):
            return
            
        count = 0
        total = len(self.batch_results)
        self.inf_log_text.append('开始保存结果...')
        
        for image_path, result in self.batch_results:
            if result.get('status') != 'success':
                continue
                
            vis_img = self.get_visualized_image(image_path, result)
            if vis_img is not None:
                dirname = os.path.dirname(image_path)
                basename = os.path.basename(image_path)
                name, ext = os.path.splitext(basename)
                save_path = os.path.join(dirname, f"{name}_result{ext}")
                cv2.imwrite(save_path, cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR))
                count += 1
        
        self.inf_log_text.append(f'已保存 {count}/{total} 张结果图片。')
def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
if __name__ == '__main__':
    main()
