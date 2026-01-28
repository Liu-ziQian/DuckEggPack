import sys
sys.path.insert(0, '/home/lzq/Duck_Project/SC3Net/yolov13-main')

from ultralytics import YOLO

def main():
    model = YOLO('/home/lzq/Duck_Project/SC3Net/yolov13-main/ultralytics/cfg/models/v13/yolov13-seg.yaml')
    results = model.train(
        data='/home/lzq/Duck_Project/SC3Net/egg_seg_split/egg-data.yaml',
        epochs=100,
        batch=8, 
        imgsz=1280,
        device=0,  
        workers=4,
        project='/home/lzq/Duck_Project/SC3Net/runs/segment',
        name='yolov13_egg_seg_1280',
        exist_ok=True,
        patience=50,  
        verbose=True,
    )
    
    print("Training completed!")
    print(f"Results saved to: {results.save_dir}")

if __name__ == '__main__':
    main()
