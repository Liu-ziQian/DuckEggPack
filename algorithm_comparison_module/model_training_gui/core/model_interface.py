from abc import ABC, abstractmethod
from typing import Dict, Optional, Callable, List
import numpy as np
class ModelInterface(ABC):
    def __init__(self, config: Dict):
        self.config = config
        self.model_name = config.get('name', 'Unknown')
    @abstractmethod
    def train(self, dataset_path: str, epochs: int, batch_size: int, learning_rate: float, output_dir: str, progress_callback: Optional[Callable] = None, log_callback: Optional[Callable] = None) -> Dict:
        pass
    @abstractmethod
    def evaluate(self, model_path: str, dataset_path: str, subset: str = 'test', progress_callback: Optional[Callable] = None, log_callback: Optional[Callable] = None) -> Dict:
        pass
    @abstractmethod
    def predict(self, model_path: str, image_path: str, output_path: str, log_callback: Optional[Callable] = None) -> Dict:
        pass
    @abstractmethod
    def get_model_info(self) -> Dict:
        pass
    def _log(self, message: str, level: str = 'info', callback: Optional[Callable] = None):
        if callback:
            callback(message, level)
        else:
            print(f"[{level.upper()}] {message}")
    def _update_progress(self, current: int, total: int, callback: Optional[Callable] = None, **kwargs):
        if callback:
            callback(current, total, **kwargs)
