#!/usr/bin/env python3
import os
import sys
sys.path.insert(0, '/home/lzq/Duck_Project/model_training_gui')
from adapters.torchvision_maskrcnn_adapter import TorchvisionMaskRCNNAdapter
def main():
    adapter = TorchvisionMaskRCNNAdapter({
        'name': 'Mask R-CNN',
        'num_classes': 3,
        'class_names': ['egg', 'barrier']
    })
    dataset_path = '/home/lzq/Duck_Project/SC3Net/egg_seg_split'
    output_dir = '/home/lzq/Duck_Project/model_training_gui/output/maskrcnn_pytorch'
    epochs = 36
    batch_size = 2
    learning_rate = 0.005
    def log_callback(message, level='info'):
        print(f'[{level.upper()}] {message}')
    def progress_callback(current, total):
        print(f'Progress: {current}/{total} ({100*current/total:.1f}%)')
    print('='*60)
    print('Mask R-CNN Training (torchvision + PyTorch)')
    print('='*60)
    print(f'Dataset: {dataset_path}')
    print(f'Output: {output_dir}')
    print(f'Epochs: {epochs}, Batch Size: {batch_size}, LR: {learning_rate}')
    print('='*60)
    result = adapter.train(
        dataset_path=dataset_path,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        output_dir=output_dir,
        progress_callback=progress_callback,
        log_callback=log_callback
    )
    print('='*60)
    if result['status'] == 'success':
        print(f'Training completed successfully!')
        print(f'Model saved to: {result["model_path"]}')
        print(f'Training time: {result["training_time"]:.2f} seconds')
        print(f'Best loss: {result["final_loss"]:.4f}')
    else:
        print(f'Training failed: {result.get("error", "Unknown error")}')
        if 'traceback' in result:
            print(result['traceback'])
if __name__ == '__main__':
    main()
