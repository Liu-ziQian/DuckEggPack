import sys
import os
import time
import json
import csv
import numpy as np
import cv2
from datetime import datetime
from typing import Dict, List, Optional
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QSpinBox, QDoubleSpinBox,
    QProgressBar, QTextEdit, QTableWidget, QTableWidgetItem,
    QFileDialog, QGroupBox, QTabWidget, QCheckBox, QComboBox,
    QSplitter, QScrollArea, QMessageBox, QHeaderView
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QPixmap, QImage, QFont
from algorithms import (
    AStarPlanner, NearestNeighborTSP, TabuSearchTSP, 
    GeneticAlgorithmTSP, TheoreticalTSP
)
from metrics import PathMetrics
from data_processor import DataProcessor
class PreprocessThread(QThread):
    progress_signal = pyqtSignal(int, int, str)
    log_signal = pyqtSignal(str, str)
    finished_signal = pyqtSignal(int)
    def __init__(self, processor: DataProcessor, image_paths: List[str]):
        super().__init__()
        self.processor = processor
        self.image_paths = image_paths
    def run(self):
        def progress_cb(current, total, filename):
            self.progress_signal.emit(current, total, filename)
            self.log_signal.emit(f"GPU推理 [{current}/{total}]: {filename}", "info")
        processed = self.processor.preprocess_all_images(self.image_paths, progress_cb)
        self.finished_signal.emit(processed)
class ExperimentThread(QThread):
    progress_signal = pyqtSignal(int, int, str)
    log_signal = pyqtSignal(str, str)
    image_result_signal = pyqtSignal(dict)
    finished_signal = pyqtSignal(dict)
    def __init__(self, processor: DataProcessor, image_paths: List[str],
                 algorithms: List[str], dilation_radius: int,
                 pixel_to_meter: float, ts_params: Dict, ga_params: Dict):
        super().__init__()
        self.processor = processor
        self.image_paths = image_paths
        self.algorithms = algorithms
        self.dilation_radius = dilation_radius
        self.pixel_to_meter = pixel_to_meter
        self.ts_params = ts_params
        self.ga_params = ga_params
        self.is_running = True
    def stop(self):
        self.is_running = False
    def run(self):
        total = len(self.image_paths)
        all_results = {alg: [] for alg in self.algorithms}
        density_results = {
            'low': {alg: [] for alg in self.algorithms},
            'medium': {alg: [] for alg in self.algorithms},
            'high': {alg: [] for alg in self.algorithms}
        }
        metrics_calculator = PathMetrics(self.pixel_to_meter)
        for idx, image_path in enumerate(self.image_paths):
            if not self.is_running:
                break
            filename = os.path.basename(image_path)
            self.progress_signal.emit(idx + 1, total, filename)
            self.log_signal.emit(f"路径规划 [{idx+1}/{total}]: {filename}", "info")
            try:
                data = self.processor.process_image(image_path)
                egg_centers = data['egg_centers']
                obstacle_mask = data['obstacle_mask']
                density = self.processor.get_density_category(data['egg_count'])
                if len(egg_centers) < 2:
                    self.log_signal.emit(f"  跳过: 鸭蛋数量不足 ({len(egg_centers)})", "warning")
                    continue
                points = [(int(c[0]), int(c[1])) for c in egg_centers]
                astar = AStarPlanner(obstacle_mask, self.dilation_radius)
                optimal_length = None
                if len(points) <= 12:
                    tsp_solver = TheoreticalTSP(points)
                    _, opt_dist = tsp_solver.solve_exact(0)
                    optimal_length = opt_dist * self.pixel_to_meter
                image_results = {
                    'image': filename,
                    'egg_count': len(egg_centers),
                    'density': density,
                    'algorithms': {}
                }
                for alg_name in self.algorithms:
                    start_time = time.time()
                    if alg_name == 'NN':
                        solver = NearestNeighborTSP(points)
                        sequence, _ = solver.solve(0)
                    elif alg_name == 'TS':
                        solver = TabuSearchTSP(
                            points,
                            tabu_tenure=self.ts_params.get('tabu_tenure', 10),
                            max_iterations=self.ts_params.get('max_iterations', 100)
                        )
                        sequence, _ = solver.solve(0)
                    elif alg_name == 'GA':
                        solver = GeneticAlgorithmTSP(
                            points,
                            population_size=self.ga_params.get('population_size', 50),
                            generations=self.ga_params.get('generations', 100),
                            mutation_rate=self.ga_params.get('mutation_rate', 0.1)
                        )
                        sequence, _ = solver.solve(0)
                    else:
                        continue
                    algorithm_time = time.time() - start_time
                    path = astar.plan_sequence(points, sequence)
                    waypoints = [points[i] for i in sequence]
                    waypoints.append(points[sequence[0]])
                    metrics = metrics_calculator.calculate_all_metrics(
                        path, obstacle_mask, algorithm_time, optimal_length, waypoints
                    )
                    result = {
                        'total_length': metrics['total_length'],
                        'planning_time': algorithm_time,
                        'smoothness': metrics['smoothness'],
                        'avoidance_success': metrics['avoidance_success'],
                        'obj_gap': metrics.get('obj_gap', None)
                    }
                    image_results['algorithms'][alg_name] = result
                    all_results[alg_name].append(result)
                    density_results[density][alg_name].append(result)

                self.image_result_signal.emit(image_results)
            except Exception as e:
                self.log_signal.emit(f"  错误: {str(e)}", "error")
        summary = self._calculate_summary(all_results, density_results)
        self.finished_signal.emit(summary)
    def _calculate_summary(self, all_results: Dict, density_results: Dict) -> Dict:
        summary = {'overall': {}, 'by_density': {}}
        for alg_name, results in all_results.items():
            if not results:
                continue
            summary['overall'][alg_name] = {
                'avg_length': np.mean([r['total_length'] for r in results]),
                'avg_time': np.mean([r['planning_time'] for r in results]),
                'avg_smoothness': np.mean([r['smoothness'] for r in results]),
                'avoidance_rate': np.mean([1 if r['avoidance_success'] else 0 for r in results]) * 100,
                'avg_obj_gap': np.mean([r['obj_gap'] for r in results if r['obj_gap'] is not None]) if any(r['obj_gap'] is not None for r in results) else None,
                'count': len(results)
            }
        for density, alg_results in density_results.items():
            summary['by_density'][density] = {}
            for alg_name, results in alg_results.items():
                if not results:
                    continue
                summary['by_density'][density][alg_name] = {
                    'avg_length': np.mean([r['total_length'] for r in results]),
                    'count': len(results)
                }
        return summary
class ComparisonExperimentGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("路径规划算法对比实验")
        self.setMinimumSize(1400, 900)
        self.processor = None
        self.experiment_thread = None
        self.preprocess_thread = None
        self.results_data = []
        self.init_ui()
    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_panel.setMaximumWidth(450)
        self._create_path_group(left_layout)
        self._create_algorithm_group(left_layout)
        self._create_params_group(left_layout)
        self._create_cache_group(left_layout)
        self._create_control_group(left_layout)
        left_layout.addStretch()
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        self._create_progress_group(right_layout)
        self._create_results_tabs(right_layout)
        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel, 1)
    def _create_path_group(self, parent_layout):
        group = QGroupBox("路径配置")
        layout = QVBoxLayout()
        model_layout = QHBoxLayout()
        model_layout.addWidget(QLabel("模型路径:"))
        self.model_path_edit = QLineEdit()
        self.model_path_edit.setText("/home/lzq/Duck_Project/SC3Net/runs/segment/yolov13_egg_seg_1280/weights/best.pt")
        model_layout.addWidget(self.model_path_edit)
        btn = QPushButton("...")
        btn.setMaximumWidth(30)
        btn.clicked.connect(self._browse_model)
        model_layout.addWidget(btn)
        layout.addLayout(model_layout)
        val_layout = QHBoxLayout()
        val_layout.addWidget(QLabel("验证集路径:"))
        self.val_path_edit = QLineEdit()
        self.val_path_edit.setText("/home/lzq/Duck_Project/SC3Net/egg_seg_split/images/val")
        val_layout.addWidget(self.val_path_edit)
        btn = QPushButton("...")
        btn.setMaximumWidth(30)
        btn.clicked.connect(self._browse_val_dir)
        val_layout.addWidget(btn)
        layout.addLayout(val_layout)
        group.setLayout(layout)
        parent_layout.addWidget(group)
    def _create_algorithm_group(self, parent_layout):
        group = QGroupBox("算法选择")
        layout = QVBoxLayout()
        self.alg_nn_check = QCheckBox("最近邻算法 (NN)")
        self.alg_nn_check.setChecked(True)
        layout.addWidget(self.alg_nn_check)
        self.alg_ts_check = QCheckBox("禁忌搜索算法 (TS)")
        self.alg_ts_check.setChecked(True)
        layout.addWidget(self.alg_ts_check)
        self.alg_ga_check = QCheckBox("遗传算法 (GA)")
        self.alg_ga_check.setChecked(True)
        layout.addWidget(self.alg_ga_check)
        group.setLayout(layout)
        parent_layout.addWidget(group)
    def _create_params_group(self, parent_layout):
        group = QGroupBox("参数配置")
        layout = QVBoxLayout()
        dilation_layout = QHBoxLayout()
        dilation_layout.addWidget(QLabel("障碍物膨胀半径 (像素):"))
        self.dilation_spin = QSpinBox()
        self.dilation_spin.setRange(0, 50)
        self.dilation_spin.setValue(5)
        dilation_layout.addWidget(self.dilation_spin)
        layout.addLayout(dilation_layout)
        pixel_layout = QHBoxLayout()
        pixel_layout.addWidget(QLabel("像素转米比例 (m/px):"))
        self.pixel_to_meter_spin = QDoubleSpinBox()
        self.pixel_to_meter_spin.setRange(0.001, 1.0)
        self.pixel_to_meter_spin.setValue(0.01)
        self.pixel_to_meter_spin.setDecimals(4)
        pixel_layout.addWidget(self.pixel_to_meter_spin)
        layout.addLayout(pixel_layout)
        img_limit_layout = QHBoxLayout()
        img_limit_layout.addWidget(QLabel("最大图片数量 (0=全部):"))
        self.img_limit_spin = QSpinBox()
        self.img_limit_spin.setRange(0, 1000)
        self.img_limit_spin.setValue(50)
        img_limit_layout.addWidget(self.img_limit_spin)
        layout.addLayout(img_limit_layout)
        layout.addWidget(QLabel("--- 禁忌搜索参数 ---"))
        ts_tenure_layout = QHBoxLayout()
        ts_tenure_layout.addWidget(QLabel("禁忌表长度:"))
        self.ts_tenure_spin = QSpinBox()
        self.ts_tenure_spin.setRange(5, 50)
        self.ts_tenure_spin.setValue(10)
        ts_tenure_layout.addWidget(self.ts_tenure_spin)
        layout.addLayout(ts_tenure_layout)
        ts_iter_layout = QHBoxLayout()
        ts_iter_layout.addWidget(QLabel("最大迭代次数:"))
        self.ts_iter_spin = QSpinBox()
        self.ts_iter_spin.setRange(10, 500)
        self.ts_iter_spin.setValue(100)
        ts_iter_layout.addWidget(self.ts_iter_spin)
        layout.addLayout(ts_iter_layout)
        layout.addWidget(QLabel("--- 遗传算法参数 ---"))
        ga_pop_layout = QHBoxLayout()
        ga_pop_layout.addWidget(QLabel("种群大小:"))
        self.ga_pop_spin = QSpinBox()
        self.ga_pop_spin.setRange(10, 200)
        self.ga_pop_spin.setValue(50)
        ga_pop_layout.addWidget(self.ga_pop_spin)
        layout.addLayout(ga_pop_layout)
        ga_gen_layout = QHBoxLayout()
        ga_gen_layout.addWidget(QLabel("代数:"))
        self.ga_gen_spin = QSpinBox()
        self.ga_gen_spin.setRange(10, 500)
        self.ga_gen_spin.setValue(100)
        ga_gen_layout.addWidget(self.ga_gen_spin)
        layout.addLayout(ga_gen_layout)
        ga_mut_layout = QHBoxLayout()
        ga_mut_layout.addWidget(QLabel("变异率:"))
        self.ga_mut_spin = QDoubleSpinBox()
        self.ga_mut_spin.setRange(0.01, 0.5)
        self.ga_mut_spin.setValue(0.1)
        self.ga_mut_spin.setDecimals(2)
        ga_mut_layout.addWidget(self.ga_mut_spin)
        layout.addLayout(ga_mut_layout)
        group.setLayout(layout)
        parent_layout.addWidget(group)
    def _create_cache_group(self, parent_layout):
        group = QGroupBox("GPU预推理缓存")
        layout = QVBoxLayout()
        self.cache_status_label = QLabel("缓存状态: 未加载")
        layout.addWidget(self.cache_status_label)
        btn_layout = QHBoxLayout()
        self.preprocess_btn = QPushButton("GPU预推理")
        self.preprocess_btn.clicked.connect(self._start_preprocess)
        self.preprocess_btn.setStyleSheet("background-color: #2196F3; color: white; font-weight: bold;")
        btn_layout.addWidget(self.preprocess_btn)
        self.load_cache_btn = QPushButton("加载缓存")
        self.load_cache_btn.clicked.connect(self._load_cache)
        btn_layout.addWidget(self.load_cache_btn)
        self.clear_cache_btn = QPushButton("清除缓存")
        self.clear_cache_btn.clicked.connect(self._clear_cache)
        btn_layout.addWidget(self.clear_cache_btn)
        layout.addLayout(btn_layout)
        group.setLayout(layout)
        parent_layout.addWidget(group)
    def _create_control_group(self, parent_layout):
        group = QGroupBox("实验控制")
        layout = QVBoxLayout()
        btn_layout = QHBoxLayout()
        self.start_btn = QPushButton("开始实验")
        self.start_btn.clicked.connect(self._start_experiment)
        self.start_btn.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold;")
        btn_layout.addWidget(self.start_btn)
        self.stop_btn = QPushButton("停止")
        self.stop_btn.clicked.connect(self._stop_experiment)
        self.stop_btn.setEnabled(False)
        self.stop_btn.setStyleSheet("background-color: #f44336; color: white;")
        btn_layout.addWidget(self.stop_btn)
        layout.addLayout(btn_layout)
        export_layout = QHBoxLayout()
        self.export_csv_btn = QPushButton("导出CSV")
        self.export_csv_btn.clicked.connect(self._export_csv)
        self.export_csv_btn.setEnabled(False)
        export_layout.addWidget(self.export_csv_btn)
        layout.addLayout(export_layout)
        group.setLayout(layout)
        parent_layout.addWidget(group)
    def _create_progress_group(self, parent_layout):
        group = QGroupBox("进度")
        layout = QVBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(True)
        layout.addWidget(self.progress_bar)
        self.progress_label = QLabel("就绪")
        layout.addWidget(self.progress_label)
        group.setLayout(layout)
        parent_layout.addWidget(group)
    def _create_results_tabs(self, parent_layout):
        tab_widget = QTabWidget()
        log_tab = QWidget()
        log_layout = QVBoxLayout(log_tab)
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setFont(QFont("Consolas", 9))
        log_layout.addWidget(self.log_text)
        tab_widget.addTab(log_tab, "日志")
        summary_tab = QWidget()
        summary_layout = QVBoxLayout(summary_tab)
        self.summary_table = QTableWidget()
        self.summary_table.setColumnCount(6)
        self.summary_table.setHorizontalHeaderLabels([
            "算法", "平均路径长度(m)", "平均规划时间(s)", 
            "平均急转弯次数", "避障成功率(%)", "平均Obj.Gap(%)"
        ])
        self.summary_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        summary_layout.addWidget(self.summary_table)
        tab_widget.addTab(summary_tab, "汇总结果")
        density_tab = QWidget()
        density_layout = QVBoxLayout(density_tab)
        self.density_table = QTableWidget()
        self.density_table.setColumnCount(4)
        self.density_table.setHorizontalHeaderLabels([
            "密度等级", "算法", "平均路径长度(m)", "样本数"
        ])
        self.density_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        density_layout.addWidget(self.density_table)
        tab_widget.addTab(density_tab, "按密度分组")
        detail_tab = QWidget()
        detail_layout = QVBoxLayout(detail_tab)
        self.detail_table = QTableWidget()
        self.detail_table.setColumnCount(7)
        self.detail_table.setHorizontalHeaderLabels([
            "图像", "鸭蛋数", "密度", "算法", "路径长度(m)", "规划时间(s)", "避障成功"
        ])
        self.detail_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        detail_layout.addWidget(self.detail_table)
        tab_widget.addTab(detail_tab, "详细结果")
        parent_layout.addWidget(tab_widget)
    def _browse_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择模型文件", "", "PyTorch模型 (*.pt);;所有文件 (*)"
        )
        if path:
            self.model_path_edit.setText(path)
    def _browse_val_dir(self):
        path = QFileDialog.getExistingDirectory(self, "选择验证集目录")
        if path:
            self.val_path_edit.setText(path)
    def _get_selected_algorithms(self) -> List[str]:
        algorithms = []
        if self.alg_nn_check.isChecked():
            algorithms.append('NN')
        if self.alg_ts_check.isChecked():
            algorithms.append('TS')
        if self.alg_ga_check.isChecked():
            algorithms.append('GA')
        return algorithms
    def _init_processor(self):
        model_path = self.model_path_edit.text()
        if not os.path.exists(model_path):
            QMessageBox.warning(self, "错误", "模型文件不存在")
            return None
        if self.processor is None or self.processor.model_path != model_path:
            self.processor = DataProcessor(model_path)
        return self.processor
    def _update_cache_status(self):
        if self.processor:
            stats = self.processor.get_cache_stats()
            if stats['cached_images'] > 0:
                self.cache_status_label.setText(f"缓存状态: 已缓存 {stats['cached_images']} 张图像")
            else:
                self.cache_status_label.setText("缓存状态: 无缓存")
        else:
            self.cache_status_label.setText("缓存状态: 未加载")
    def _load_cache(self):
        processor = self._init_processor()
        if processor is None:
            return
        if processor.load_cache():
            self._update_cache_status()
            self._log("缓存加载成功", "success")
        else:
            self._log("未找到缓存文件", "warning")
            self._update_cache_status()
    def _clear_cache(self):
        if self.processor:
            self.processor.clear_cache()
            self._update_cache_status()
            self._log("缓存已清除", "info")
    def _start_preprocess(self):
        processor = self._init_processor()
        if processor is None:
            return
        val_path = self.val_path_edit.text()
        if not os.path.exists(val_path):
            QMessageBox.warning(self, "错误", "验证集目录不存在")
            return
        self._log("加载模型...", "info")
        processor.load_model()
        image_paths = processor.get_validation_images(val_path)
        self._log(f"找到 {len(image_paths)} 张图像，开始GPU预推理...", "info")
        self.preprocess_thread = PreprocessThread(processor, image_paths)
        self.preprocess_thread.progress_signal.connect(self._on_preprocess_progress)
        self.preprocess_thread.log_signal.connect(self._log)
        self.preprocess_thread.finished_signal.connect(self._on_preprocess_finished)
        self.preprocess_btn.setEnabled(False)
        self.start_btn.setEnabled(False)
        self.progress_bar.setMaximum(len(image_paths))
        self.progress_bar.setValue(0)
        self.preprocess_thread.start()
    def _on_preprocess_progress(self, current: int, total: int, filename: str):
        self.progress_bar.setValue(current)
        self.progress_label.setText(f"GPU推理中: {filename} ({current}/{total})")
    def _on_preprocess_finished(self, processed: int):
        self.preprocess_btn.setEnabled(True)
        self.start_btn.setEnabled(True)
        self.progress_label.setText("预推理完成")
        self._update_cache_status()
        self._log(f"GPU预推理完成! 新处理 {processed} 张图像", "success")
    def _start_experiment(self):
        processor = self._init_processor()
        if processor is None:
            return
        val_path = self.val_path_edit.text()
        if not os.path.exists(val_path):
            QMessageBox.warning(self, "错误", "验证集目录不存在")
            return
        algorithms = self._get_selected_algorithms()
        if not algorithms:
            QMessageBox.warning(self, "错误", "请至少选择一种算法")
            return
        self.log_text.clear()
        self.results_data = []
        self.detail_table.setRowCount(0)
        self.summary_table.setRowCount(0)
        self.density_table.setRowCount(0)
        if not processor.cache_data:
            self._log("尝试加载缓存...", "info")
            if processor.load_cache():
                self._log(f"已加载缓存: {len(processor.cache_data)} 张图像", "success")
            else:
                self._log("未找到缓存，将实时推理（可能较慢）", "warning")
                processor.load_model()
        self._update_cache_status()
        image_paths = processor.get_validation_images(val_path)
        img_limit = self.img_limit_spin.value()
        if img_limit > 0 and len(image_paths) > img_limit:
            image_paths = image_paths[:img_limit]
            self._log(f"找到验证集图像，限制处理前 {img_limit} 张", "info")
        else:
            self._log(f"找到 {len(image_paths)} 张验证集图像", "info")
        if not image_paths:
            QMessageBox.warning(self, "错误", "验证集目录中没有找到图像")
            return
        ts_params = {
            'tabu_tenure': self.ts_tenure_spin.value(),
            'max_iterations': self.ts_iter_spin.value()
        }
        ga_params = {
            'population_size': self.ga_pop_spin.value(),
            'generations': self.ga_gen_spin.value(),
            'mutation_rate': self.ga_mut_spin.value()
        }
        self.experiment_thread = ExperimentThread(
            processor=processor,
            image_paths=image_paths,
            algorithms=algorithms,
            dilation_radius=self.dilation_spin.value(),
            pixel_to_meter=self.pixel_to_meter_spin.value(),
            ts_params=ts_params,
            ga_params=ga_params
        )
        self.experiment_thread.progress_signal.connect(self._on_progress)
        self.experiment_thread.log_signal.connect(self._log)
        self.experiment_thread.image_result_signal.connect(self._on_image_result)
        self.experiment_thread.finished_signal.connect(self._on_finished)
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.export_csv_btn.setEnabled(False)
        self.preprocess_btn.setEnabled(False)
        self.progress_bar.setMaximum(len(image_paths))
        self.progress_bar.setValue(0)
        self._log("开始路径规划实验...", "info")
        self.experiment_thread.start()
    def _stop_experiment(self):
        if self.experiment_thread and self.experiment_thread.isRunning():
            self.experiment_thread.stop()
            self._log("正在停止实验...", "warning")
    def _on_progress(self, current: int, total: int, filename: str):
        self.progress_bar.setValue(current)
        self.progress_label.setText(f"路径规划中: {filename} ({current}/{total})")
    def _log(self, message: str, level: str = "info"):
        timestamp = datetime.now().strftime("%H:%M:%S")
        color = "#000000"
        if level == "warning":
            color = "#FF8C00"
        elif level == "error":
            color = "#FF0000"
        elif level == "success":
            color = "#008000"
        self.log_text.append(f'<span style="color:{color}">[{timestamp}] {message}</span>')
    def _on_image_result(self, result: Dict):
        self.results_data.append(result)
        for alg_name, metrics in result['algorithms'].items():
            row = self.detail_table.rowCount()
            self.detail_table.insertRow(row)
            self.detail_table.setItem(row, 0, QTableWidgetItem(result['image']))
            self.detail_table.setItem(row, 1, QTableWidgetItem(str(result['egg_count'])))
            self.detail_table.setItem(row, 2, QTableWidgetItem(result['density']))
            self.detail_table.setItem(row, 3, QTableWidgetItem(alg_name))
            self.detail_table.setItem(row, 4, QTableWidgetItem(f"{metrics['total_length']:.4f}"))
            self.detail_table.setItem(row, 5, QTableWidgetItem(f"{metrics['planning_time']:.4f}"))
            self.detail_table.setItem(row, 6, QTableWidgetItem("是" if metrics['avoidance_success'] else "否"))
    def _on_finished(self, summary: Dict):
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.export_csv_btn.setEnabled(True)
        self.preprocess_btn.setEnabled(True)
        self.progress_label.setText("实验完成")
        self._log("实验完成!", "success")
        self.summary_table.setRowCount(0)
        for alg_name, stats in summary['overall'].items():
            row = self.summary_table.rowCount()
            self.summary_table.insertRow(row)
            self.summary_table.setItem(row, 0, QTableWidgetItem(alg_name))
            self.summary_table.setItem(row, 1, QTableWidgetItem(f"{stats['avg_length']:.4f}"))
            self.summary_table.setItem(row, 2, QTableWidgetItem(f"{stats['avg_time']:.4f}"))
            self.summary_table.setItem(row, 3, QTableWidgetItem(f"{stats['avg_smoothness']:.2f}"))
            self.summary_table.setItem(row, 4, QTableWidgetItem(f"{stats['avoidance_rate']:.2f}"))
            obj_gap_str = f"{stats['avg_obj_gap']:.2f}" if stats['avg_obj_gap'] is not None else "N/A"
            self.summary_table.setItem(row, 5, QTableWidgetItem(obj_gap_str))
        self.density_table.setRowCount(0)
        for density in ['low', 'medium', 'high']:
            if density in summary['by_density']:
                for alg_name, stats in summary['by_density'][density].items():
                    row = self.density_table.rowCount()
                    self.density_table.insertRow(row)
                    density_labels = {'low': '低密度 (<=9)', 'medium': '中密度 (10-15)', 'high': '高密度 (>15)'}
                    self.density_table.setItem(row, 0, QTableWidgetItem(density_labels[density]))
                    self.density_table.setItem(row, 1, QTableWidgetItem(alg_name))
                    self.density_table.setItem(row, 2, QTableWidgetItem(f"{stats['avg_length']:.4f}"))
                    self.density_table.setItem(row, 3, QTableWidgetItem(str(stats['count'])))
        self._log("=" * 50, "info")
        self._log("汇总统计:", "info")
        for alg_name, stats in summary['overall'].items():
            self._log(f"  {alg_name}: L={stats['avg_length']:.4f}m, T={stats['avg_time']:.4f}s, "
                     f"Omega={stats['avg_smoothness']:.2f}, S={stats['avoidance_rate']:.2f}%", "info")
    def _export_csv(self):
        if not self.results_data:
            QMessageBox.warning(self, "警告", "没有可导出的数据")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "保存CSV文件", 
            f"comparison_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            "CSV文件 (*.csv)"
        )
        if not path:
            return
        with open(path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow([
                '图像', '鸭蛋数', '密度', '算法', 
                '路径长度(m)', '规划时间(s)', '急转弯次数', '避障成功', 'Obj.Gap(%)'
            ])
            for result in self.results_data:
                for alg_name, metrics in result['algorithms'].items():
                    writer.writerow([
                        result['image'],
                        result['egg_count'],
                        result['density'],
                        alg_name,
                        f"{metrics['total_length']:.4f}",
                        f"{metrics['planning_time']:.4f}",
                        metrics['smoothness'],
                        '是' if metrics['avoidance_success'] else '否',
                        f"{metrics['obj_gap']:.2f}" if metrics['obj_gap'] is not None else 'N/A'
                    ])
        self._log(f"结果已导出到: {path}", "success")
        QMessageBox.information(self, "成功", f"结果已导出到:\n{path}")
def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    window = ComparisonExperimentGUI()
    window.show()
    sys.exit(app.exec_())
if __name__ == '__main__':
    main()
