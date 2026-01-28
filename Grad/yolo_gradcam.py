import sys
sys.path.insert(0, '/home/lzq/Duck_Project/SC3Net/yolov13-main')
sys.path.insert(0, '/home/lzq/Duck_Project/热力图/pytorch-grad-cam-master')
import warnings
warnings.filterwarnings('ignore')
import torch
import cv2
import numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM, EigenCAM, GradCAMPlusPlus, XGradCAM, LayerCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
class YOLOv13GradCAM:
    def __init__(self, model_path, device='cuda:0'):
        self.device = device
        self.model = YOLO(model_path)
        self.model.model.eval()
    def get_target_layers(self):
        target_layers = []
        for name, module in self.model.model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                if 'model.22' in name:
                    target_layers.append(module)
        if not target_layers:
            for name, module in reversed(list(self.model.model.named_modules())):
                if isinstance(module, torch.nn.Conv2d):
                    target_layers.append(module)
                    break
        return target_layers
    def run_gradcam(self, img_path, cam_method='GradCAM'):
        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_float = np.float32(img_rgb) / 255.0
        results = self.model.predict(img_path, conf=0.25, device=self.device, verbose=False)
        result = results[0]
        annotated = result.plot()
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        target_layers = self.get_target_layers()
        if not target_layers:
            print("警告：未找到目标层")
            return img_rgb, annotated_rgb, None
        cam_methods = {
            'GradCAM': GradCAM,
            'EigenCAM': EigenCAM,
            'GradCAMPlusPlus': GradCAMPlusPlus,
            'XGradCAM': XGradCAM,
            'LayerCAM': LayerCAM
        }
        CAMClass = cam_methods.get(cam_method, GradCAM)
        img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float().unsqueeze(0).to(self.device) / 255.0
        try:
            with CAMClass(model=self.model.model, target_layers=target_layers) as cam:
                grayscale_cam = cam(input_tensor=img_tensor, targets=None, aug_smooth=True, eigen_smooth=True)
                grayscale_cam = grayscale_cam[0, :]
                cam_image = show_cam_on_image(img_float, grayscale_cam, use_rgb=True)
            return img_rgb, annotated_rgb, cam_image
        except Exception as e:
            print(f"Grad-CAM生成异常: {e}")
            return img_rgb, annotated_rgb, None
def visualize_multiple_methods(model_path, image_path, output_path):
    yolo_cam = YOLOv13GradCAM(model_path)
    methods = ['GradCAM', 'EigenCAM', 'GradCAMPlusPlus', 'XGradCAM', 'LayerCAM']
    print(f"处理图像: {image_path}")
    results = {}
    for method in methods:
        print(f"生成 {method} 热力图...")
        img_rgb, annotated_rgb, cam_image = yolo_cam.run_gradcam(image_path, method)
        results[method] = (img_rgb, annotated_rgb, cam_image)
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(results['GradCAM'][0])
    ax1.set_title('原始图像', fontsize=16, fontweight='bold')
    ax1.axis('off')
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(results['GradCAM'][1])
    ax2.set_title('YOLOv13检测结果', fontsize=16, fontweight='bold')
    ax2.axis('off')
    ax3 = fig.add_subplot(gs[0, 2])
    if results['GradCAM'][2] is not None:
        ax3.imshow(results['GradCAM'][2])
    ax3.set_title('GradCAM', fontsize=14, fontweight='bold')
    ax3.axis('off')
    ax4 = fig.add_subplot(gs[1, 0])
    if results['EigenCAM'][2] is not None:
        ax4.imshow(results['EigenCAM'][2])
    ax4.set_title('EigenCAM', fontsize=14, fontweight='bold')
    ax4.axis('off')
    ax5 = fig.add_subplot(gs[1, 1])
    if results['GradCAMPlusPlus'][2] is not None:
        ax5.imshow(results['GradCAMPlusPlus'][2])
    ax5.set_title('GradCAM++', fontsize=14, fontweight='bold')
    ax5.axis('off')
    ax6 = fig.add_subplot(gs[1, 2])
    if results['XGradCAM'][2] is not None:
        ax6.imshow(results['XGradCAM'][2])
    ax6.set_title('XGradCAM', fontsize=14, fontweight='bold')
    ax6.axis('off')
    ax7 = fig.add_subplot(gs[2, 0])
    if results['LayerCAM'][2] is not None:
        ax7.imshow(results['LayerCAM'][2])
    ax7.set_title('LayerCAM', fontsize=14, fontweight='bold')
    ax7.axis('off')
    ax8 = fig.add_subplot(gs[2, 1:])
    combined = np.hstack([results['GradCAM'][2], results['EigenCAM'][2], results['LayerCAM'][2]]) if all(r[2] is not None for r in [results['GradCAM'], results['EigenCAM'], results['LayerCAM']]) else results['GradCAM'][0]
    ax8.imshow(combined)
    ax8.set_title('多方法对比 (GradCAM, EigenCAM, LayerCAM)', fontsize=14, fontweight='bold')
    ax8.axis('off')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"可视化结果已保存至: {output_path}")
    plt.close()
if __name__ == "__main__":
    model_path = "/home/lzq/Duck_Project/SC3Net/runs/segment/yolov13_egg_seg_1280/weights/best.pt"
    image_path = "/home/lzq/Duck_Project/热力图/图片1.jpg"
    output_path = "/home/lzq/Duck_Project/热力图/yolov13_gradcam_result.jpg"
    visualize_multiple_methods(model_path, image_path, output_path)
