import sys
sys.path.insert(0, '/home/lzq/Duck_Project/SC3Net/yolov13-main')
import torch
import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import cm
import warnings
warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
def extract_layer_features(model, img_path, target_layer_names):
    features = {}
    hooks = []
    def get_hook(name):
        def hook(module, input, output):
            if isinstance(output, torch.Tensor):
                features[name] = output.detach().clone()
        return hook
    for name, module in model.model.named_modules():
        if name in target_layer_names:
            hooks.append(module.register_forward_hook(get_hook(name)))
    results = model.predict(img_path, conf=0.25, device='cuda:0', verbose=False)
    for hook in hooks:
        hook.remove()
    return features, results[0]
def create_heatmap(feature_tensor, original_img):
    if len(feature_tensor.shape) == 4:
        feature_tensor = feature_tensor[0]
    if len(feature_tensor.shape) == 3:
        heatmap = torch.mean(feature_tensor, dim=0)
    else:
        heatmap = feature_tensor
    heatmap = heatmap.cpu().numpy()
    heatmap = np.maximum(heatmap, 0)
    if heatmap.max() > heatmap.min():
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min())
    else:
        heatmap = np.zeros_like(heatmap)
    heatmap_resized = cv2.resize(heatmap, (original_img.shape[1], original_img.shape[0]))
    heatmap_colored = cm.jet(heatmap_resized)[:, :, :3]
    heatmap_colored = (heatmap_colored * 255).astype(np.uint8)
    overlay = cv2.addWeighted(original_img, 0.6, heatmap_colored, 0.4, 0)
    return overlay, heatmap_resized
def visualize_yolov13_heatmap(model_path, image_path, output_path):
    print(f"加载YOLOv13模型: {model_path}")
    model = YOLO(model_path)
    print(f"处理图像: {image_path}")
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    target_layers = []
    for name, module in model.model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            if any(key in name for key in ['model.18', 'model.15', 'model.12']):
                target_layers.append(name)
    if len(target_layers) < 3:
        conv_layers = []
        for name, module in model.model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                conv_layers.append(name)
        target_layers = conv_layers[-6:-3] if len(conv_layers) > 6 else conv_layers[:3]
    target_layers = target_layers[:3]
    print(f"选择的特征层: {target_layers}")
    features, result = extract_layer_features(model, image_path, target_layers)
    annotated = result.plot()
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    num_layers = len(features)
    if num_layers == 0:
        print("警告：未成功提取特征层")
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(img_rgb)
        axes[0].set_title('原始图像', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        axes[1].imshow(annotated_rgb)
        axes[1].set_title('YOLOv13检测结果', fontsize=14, fontweight='bold')
        axes[1].axis('off')
    else:
        fig, axes = plt.subplots(2, max(2, num_layers + 1), figsize=(6 * max(2, num_layers + 1), 12))
        axes[0, 0].imshow(img_rgb)
        axes[0, 0].set_title('原始图像', fontsize=16, fontweight='bold')
        axes[0, 0].axis('off')
        axes[1, 0].imshow(annotated_rgb)
        axes[1, 0].set_title('YOLOv13检测结果', fontsize=16, fontweight='bold')
        axes[1, 0].axis('off')
        for idx, (layer_name, feature) in enumerate(features.items()):
            if idx >= num_layers:
                break
            overlay, heatmap = create_heatmap(feature, img_rgb)
            short_name = layer_name.split('.')[-1] if '.' in layer_name else layer_name
            layer_num = layer_name.split('.')[1] if '.' in layer_name and layer_name.split('.')[1].isdigit() else ''
            axes[0, idx + 1].imshow(overlay)
            axes[0, idx + 1].set_title(f'特征热力图 Layer{layer_num}', fontsize=14, fontweight='bold')
            axes[0, idx + 1].axis('off')
            axes[1, idx + 1].imshow(heatmap, cmap='jet')
            axes[1, idx + 1].set_title(f'特征响应 Layer{layer_num}', fontsize=14, fontweight='bold')
            axes[1, idx + 1].axis('off')
            print(f"已生成Layer {layer_name} 的热力图")
        for i in range(num_layers + 1, max(2, num_layers + 1)):
            axes[0, i].axis('off')
            axes[1, i].axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n✓ 可视化结果已保存至: {output_path}")
    plt.close()
if __name__ == "__main__":
    model_path = "/home/lzq/Duck_Project/SC3Net/runs/segment/yolov13_egg_seg_1280/weights/best.pt"
    image_path = "/home/lzq/Duck_Project/热力图/图片1.jpg"
    output_path = "/home/lzq/Duck_Project/热力图/yolov13_feature_heatmap.jpg"
    visualize_yolov13_heatmap(model_path, image_path, output_path)
