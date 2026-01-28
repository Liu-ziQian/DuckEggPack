import torch
import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt
from matplotlib import cm
import sys
import os
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
def extract_feature_maps(model, img_path):
    feature_maps = {}
    hooks = []
    def get_activation(name):
        def hook(module, input, output):
            if isinstance(output, torch.Tensor):
                feature_maps[name] = output.detach()
        return hook
    backbone_layers = []
    for name, module in model.model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            if any(key in name for key in ['model.9', 'model.12', 'model.15', 'model.18', 'model.21']):
                backbone_layers.append((name, module))
                handle = module.register_forward_hook(get_activation(name))
                hooks.append(handle)
    if not backbone_layers:
        for i, (name, module) in enumerate(model.model.named_modules()):
            if isinstance(module, torch.nn.Conv2d):
                if i % 5 == 0:
                    backbone_layers.append((name, module))
                    handle = module.register_forward_hook(get_activation(name))
                    hooks.append(handle)
    img = cv2.imread(img_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = model.predict(img_path, conf=0.25, device='cuda:0', verbose=False)
    for handle in hooks:
        handle.remove()
    return feature_maps, img_rgb, results[0]
def create_heatmap_overlay(feature_map, original_img):
    if len(feature_map.shape) == 4:
        feature_map = feature_map[0]
    if len(feature_map.shape) == 3:
        cam = torch.mean(feature_map, dim=0)
    else:
        cam = feature_map
    cam = cam.cpu().numpy()
    cam = np.maximum(cam, 0)
    if cam.max() > cam.min():
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    else:
        cam = np.zeros_like(cam)
    cam_resized = cv2.resize(cam, (original_img.shape[1], original_img.shape[0]))
    heatmap = cm.jet(cam_resized)[:, :, :3]
    heatmap = (heatmap * 255).astype(np.uint8)
    overlay = cv2.addWeighted(original_img, 0.5, heatmap, 0.5, 0)
    return overlay, cam_resized
def yolo_gradcam_visualization(model_path, image_path, output_path):
    print(f"加载模型: {model_path}")
    model = YOLO(model_path)
    print(f"处理图像: {image_path}")
    feature_maps, img_rgb, result = extract_feature_maps(model, image_path)
    annotated = result.plot()
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    if not feature_maps:
        print("警告：未提取到特征图")
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        axes[0].imshow(img_rgb)
        axes[0].set_title('原始图像', fontsize=14, fontweight='bold')
        axes[0].axis('off')
        axes[1].imshow(annotated_rgb)
        axes[1].set_title('YOLOv13检测结果', fontsize=14, fontweight='bold')
        axes[1].axis('off')
    else:
        sorted_layers = sorted(feature_maps.keys())
        selected_layers = sorted_layers[-3:] if len(sorted_layers) >= 3 else sorted_layers
        num_layers = len(selected_layers)
        fig, axes = plt.subplots(2, num_layers + 1, figsize=(6 * (num_layers + 1), 12))
        if num_layers == 1:
            axes = axes.reshape(2, -1)
        axes[0, 0].imshow(img_rgb)
        axes[0, 0].set_title('原始图像', fontsize=14, fontweight='bold')
        axes[0, 0].axis('off')
        axes[1, 0].imshow(annotated_rgb)
        axes[1, 0].set_title('YOLOv13检测结果', fontsize=14, fontweight='bold')
        axes[1, 0].axis('off')
        for idx, layer_name in enumerate(selected_layers):
            feature_map = feature_maps[layer_name]
            overlay, cam = create_heatmap_overlay(feature_map, img_rgb)
            axes[0, idx + 1].imshow(overlay)
            short_name = layer_name.split('.')[-2] if '.' in layer_name else layer_name
            axes[0, idx + 1].set_title(f'特征热力图 - {short_name}', fontsize=12, fontweight='bold')
            axes[0, idx + 1].axis('off')
            axes[1, idx + 1].imshow(cam, cmap='jet')
            axes[1, idx + 1].set_title(f'特征响应 - {short_name}', fontsize=12, fontweight='bold')
            axes[1, idx + 1].axis('off')
            print(f"已生成层 {layer_name} 的热力图")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"可视化结果已保存至: {output_path}")
    plt.close()
if __name__ == "__main__":
    model_path = "/home/lzq/Duck_Project/SC3Net/runs/segment/yolov13_egg_seg_1280/weights/best.pt"
    image_path = "/home/lzq/Duck_Project/热力图/图片1.jpg"
    output_path = "/home/lzq/Duck_Project/热力图/gradcam_result.jpg"
    yolo_gradcam_visualization(model_path, image_path, output_path)
