import sys
sys.path.insert(0, '/home/lzq/Duck_Project/SC3Net/yolov13-main')
import torch
import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt
from matplotlib import cm
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
class SimpleGradCAM:
    def __init__(self, model, target_layers):
        self.model = model
        self.target_layers = target_layers
        self.gradients = {}
        self.activations = {}
        self.hooks = []
        self._register_hooks()
    def _register_hooks(self):
        for idx, layer in enumerate(self.target_layers):
            def get_forward_hook(name):
                def forward_hook(module, input, output):
                    self.activations[name] = output.detach()
                return forward_hook
            def get_backward_hook(name):
                def backward_hook(module, grad_input, grad_output):
                    self.gradients[name] = grad_output[0].detach()
                return backward_hook
            name = f'layer_{idx}'
            self.hooks.append(layer.register_forward_hook(get_forward_hook(name)))
            self.hooks.append(layer.register_full_backward_hook(get_backward_hook(name)))
    def generate_cam(self, input_tensor):
        self.model.eval()
        self.model.zero_grad()
        output = self.model(input_tensor)
        if hasattr(output, 'loss'):
            loss = output.loss
        elif isinstance(output, list) and len(output) > 0:
            loss = output[0].sum()
        else:
            loss = output.sum()
        loss.backward(retain_graph=True)
        cam_results = []
        for idx in range(len(self.target_layers)):
            name = f'layer_{idx}'
            if name in self.gradients and name in self.activations:
                gradients = self.gradients[name]
                activations = self.activations[name]
                weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
                cam = torch.sum(weights * activations, dim=1, keepdim=True)
                cam = torch.relu(cam)
                cam = cam.squeeze().cpu().numpy()
                if cam.ndim == 0:
                    cam = cam.reshape(1, 1)
                cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
                cam_results.append(cam)
        return cam_results
    def __del__(self):
        for hook in self.hooks:
            hook.remove()
def visualize_gradcam(model_path, image_path, output_path):
    print(f"加载模型: {model_path}")
    model = YOLO(model_path)
    print(f"处理图像: {image_path}")
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = model.predict(image_path, conf=0.25, device='cuda:0', verbose=False)
    result = results[0]
    annotated = result.plot()
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
    target_layers = []
    layer_names = []
    for name, module in model.model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            if any(key in name for key in ['model.21', 'model.18', 'model.15']):
                target_layers.append(module)
                layer_names.append(name)
    if not target_layers:
        conv_layers = []
        for name, module in model.model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                conv_layers.append((name, module))
        if len(conv_layers) > 0:
            target_layers = [conv_layers[-1][1], conv_layers[-5][1] if len(conv_layers) > 5 else conv_layers[0][1]]
            layer_names = [conv_layers[-1][0], conv_layers[-5][0] if len(conv_layers) > 5 else conv_layers[0][0]]
    print(f"选择的层: {layer_names}")
    gradcam = SimpleGradCAM(model.model, target_layers)
    img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float().unsqueeze(0).to('cuda:0') / 255.0
    print("生成Grad-CAM...")
    try:
        cams = gradcam.generate_cam(img_tensor)
        num_cams = len(cams)
        fig, axes = plt.subplots(2, max(2, num_cams + 1), figsize=(6 * max(2, num_cams + 1), 12))
        axes[0, 0].imshow(img_rgb)
        axes[0, 0].set_title('原始图像', fontsize=14, fontweight='bold')
        axes[0, 0].axis('off')
        axes[1, 0].imshow(annotated_rgb)
        axes[1, 0].set_title('YOLOv13检测结果', fontsize=14, fontweight='bold')
        axes[1, 0].axis('off')
        for idx, (cam, layer_name) in enumerate(zip(cams, layer_names[:num_cams])):
            cam_resized = cv2.resize(cam, (img.shape[1], img.shape[0]))
            heatmap = cm.jet(cam_resized)[:, :, :3]
            heatmap = (heatmap * 255).astype(np.uint8)
            overlay = cv2.addWeighted(img_rgb, 0.5, heatmap, 0.5, 0)
            short_name = layer_name.split('.')[-2] if '.' in layer_name else layer_name
            axes[0, idx + 1].imshow(overlay)
            axes[0, idx + 1].set_title(f'Grad-CAM热力图 - {short_name}', fontsize=12, fontweight='bold')
            axes[0, idx + 1].axis('off')
            axes[1, idx + 1].imshow(cam_resized, cmap='jet')
            axes[1, idx + 1].set_title(f'特征响应 - {short_name}', fontsize=12, fontweight='bold')
            axes[1, idx + 1].axis('off')
        for i in range(num_cams + 1, max(2, num_cams + 1)):
            axes[0, i].axis('off')
            axes[1, i].axis('off')
        plt.tight_layout()
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"可视化结果已保存至: {output_path}")
        plt.close()
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        del gradcam
if __name__ == "__main__":
    model_path = "/home/lzq/Duck_Project/SC3Net/runs/segment/yolov13_egg_seg_1280/weights/best.pt"
    image_path = "/home/lzq/Duck_Project/热力图/图片1.jpg"
    output_path = "/home/lzq/Duck_Project/热力图/gradcam_visualization.jpg"
    visualize_gradcam(model_path, image_path, output_path)
