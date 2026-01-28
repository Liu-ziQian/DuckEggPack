# 鸭蛋捡拾系统界面

本模块包含鸭蛋捡拾系统的集成GUI应用程序。

## 组件说明

- **integrated_gui.py**: 主GUI应用程序，包含以下功能标签页：
  - 图像源（单图导入或多图拼接）
  - 坐标标定
  - 智能分析（目标检测 + 路径规划）

- **workers.py**: 后台工作线程，处理：
  - 图像拼接（手动仿射、OpenCV全景、OpenCV扫描）
  - YOLO分割/检测
  - 路径规划算法（TSP 2-opt、A*寻路、最近邻算法）

- **image_viewer.py**: 自定义PyQt6图像查看器组件，支持：
  - 平移和缩放
  - 标定点标记
  - 多种交互模式

- **calibrator.py**: 相机/图像标定器，用于像素坐标与真实世界坐标之间的转换

- **config.py**: 路径配置文件

## 环境要求

请查看 `requirements.txt` 获取依赖列表。

**注意**: 本项目使用 `opencv-python-headless` 以避免与 `PyQt6` 发生 Qt 插件冲突。

## 启动方法

由于 Linux 系统下 Qt 平台插件的兼容性问题，请务必使用提供的脚本启动程序。

### 1. 激活环境

```bash
conda activate 3.12
```

### 2. 运行程序

推荐使用 `run_gui.sh` 脚本启动，它会自动配置必要的环境变量（如 `LD_LIBRARY_PATH`）以解决插件加载错误。

```bash
cd DuckEggPack-main/duck_egg_collection_system_interface
bash run_gui.sh
```

### 常见问题解决

如果遇到 `qt.qpa.plugin: Could not load the Qt platform plugin "xcb"` 错误：

1. 确保已安装系统依赖 `libxcb-cursor`：
   ```bash
   conda install -n 3.12 -c conda-forge libxcb xcb-util-cursor
   ```

2. 确保没有安装 `opencv-python`（应使用 `headless` 版本）：
   ```bash
   pip uninstall opencv-python
   pip install opencv-python-headless
   ```

3. 如果之前运行过错误版本，可能需要清理冲突的插件目录：
   ```bash
   rm -rf ~/miniconda/envs/3.12/lib/python3.12/site-packages/cv2/qt
   ```

## 测试数据

`test` 文件夹包含用于测试系统的无人机航拍样本图片（DJI_*.JPG）。
