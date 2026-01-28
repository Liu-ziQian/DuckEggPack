# 算法对比模块

本模块用于对比不同算法在鸭蛋捡拾任务中的性能，包含模型训练GUI和相关实验代码。

## 目录结构

- **model_training_gui/**: 模型训练和评估的图形界面工具
- **SC3Net/**: YOLOv13 相关代码和数据集
- **Pytorch-UNet-master/**: U-Net 模型实现
- **Mask_RCNN-master/**: Mask R-CNN 模型实现
- **sam2-main/**: SAM2 模型实现

## 环境要求

**注意：本模块与主界面系统的环境要求不同！**

由于使用了 TensorFlow 和 Keras，本模块需要特定的 Python 版本和依赖配置。

**推荐使用专用环境 `3.10`（Python 3.10）**：

```bash
# 创建环境（仅首次）
conda create -n 3.10 python=3.10 -y

# 激活环境
conda activate 3.10

# 安装依赖
pip install -r requirements.txt

# 安装 PyTorch（使用 conda 以获得 CUDA 加速）
conda install pytorch torchvision pytorch-cuda=12.4 -c pytorch -c nvidia -y
```

### 依赖安装

请在 Python 3.9/3.10 环境下安装以下依赖：

```bash
pip install -r requirements.txt
```

`requirements.txt` 内容如下：
```text
tensorflow
keras
numpy<2.0
PyQt5
h5py
Pillow
matplotlib
scikit-learn
```

## 启动方法

### 模型训练 GUI

```bash
# 假设您已激活 Python 3.10 环境 (例如 vlm-fish)
python model_training_gui/run.py
```

## 常见问题

### 1. AttributeError: _ARRAY_API not found
**原因**: 安装了 NumPy 2.0 或更高版本，与旧版 TensorFlow 不兼容。
**解决**: 降级 NumPy 版本：
```bash
pip install "numpy<2.0"
```

### 2. ModuleNotFoundError: No module named 'tensorflow'
**原因**: 当前环境（如 Python 3.12）未安装 TensorFlow，或者 TensorFlow 版本不兼容。
**解决**: 切换到 Python 3.10 环境并重新安装依赖。
