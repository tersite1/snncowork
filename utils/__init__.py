# utils/__init__.py (완전 수정 버전)

import os
import sys

def check_dependencies():
    """Check if all required dependencies are available"""
    missing = []
    
    try:
        import torch
        import torchvision
    except ImportError as e:
        missing.append(f"PyTorch: {e}")
    
    try:
        import numpy as np
        import matplotlib.pyplot as plt
    except ImportError as e:
        missing.append(f"Scientific computing: {e}")
    
    try:
        import cv2
    except ImportError:
        missing.append("OpenCV (for visualization)")
    
    try:
        import yaml
    except ImportError:
        missing.append("PyYAML (for config loading)")
    
    if missing:
        print("[WARNING] Missing dependencies:")
        for dep in missing:
            print(f"  - {dep}")
    else:
        print("[INFO] All core dependencies available")
    
    return len(missing) == 0

# ================== Augmentation ==================
from .augment import get_transform

# ================== Simplified Visualization ==================
# ✅ 실제로 존재하는 함수들만 임포트
from .visualization import (
    visualize_firing_map,
    visualize_event_data_as_image,
    extract_sc_attention_weights,
    visualize_sc_attention_map,
    visualize_timing_map,
    visualize_spike_history,
    visualize_multi_scale_features,
    comprehensive_snn_visualization
)

# ================== Metrics ==================
try:
    from .metrics import accuracy, MetricLogger, SmoothedValue
    METRICS_AVAILABLE = True
except ImportError:
    METRICS_AVAILABLE = False
    print("[WARNING] metrics module not found, using basic implementations")
    
    class MetricLogger:
        """Basic MetricLogger fallback"""
        def __init__(self):
            self.meters = {}
        
        def update(self, **kwargs):
            for k, v in kwargs.items():
                if k not in self.meters:
                    self.meters[k] = []
                self.meters[k].append(v)
        
        def synchronize_between_processes(self):
            pass
        
        @property
        def loss(self):
            return type('', (), {'global_avg': sum(self.meters.get('loss', [0])) / max(len(self.meters.get('loss', [1])), 1)})()
        
        @property
        def acc1(self):
            return type('', (), {'global_avg': sum(self.meters.get('acc1', [0])) / max(len(self.meters.get('acc1', [1])), 1)})()
    
    def accuracy(output, target, topk=(1,)):
        """Basic accuracy calculation"""
        maxk = max(topk)
        batch_size = target.size(0)
        
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res

# ================== Distributed Utilities ==================
try:
    from .distributed import (
        init_distributed_mode,
        is_main_process,
        save_on_master,
        mkdir,
        get_world_size,
        get_rank
    )
    DISTRIBUTED_AVAILABLE = True
except ImportError:
    DISTRIBUTED_AVAILABLE = False
    print("[WARNING] distributed module not found, using torch.distributed directly")
    
    import torch.distributed as dist
    
    def init_distributed_mode():
        """Basic distributed initialization"""
        if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
            dist.init_process_group(backend='nccl')
            return True
        return False
    
    def is_main_process():
        return not dist.is_initialized() or dist.get_rank() == 0
    
    def get_world_size():
        return dist.get_world_size() if dist.is_initialized() else 1
    
    def get_rank():
        return dist.get_rank() if dist.is_initialized() else 0
    
    def save_on_master(*args, **kwargs):
        if is_main_process():
            import torch
            torch.save(*args, **kwargs)
    
    def mkdir(path):
        if is_main_process():
            os.makedirs(path, exist_ok=True)

# ================== Dataset Utilities ==================
# utils 폴더 내에서 datasets 찾기 시도
try:
    from .datasets import create_dataset
    DATASETS_AVAILABLE = True
    print("[INFO] Datasets module found in utils")
except ImportError:
    print("[WARNING] datasets module not found in utils, using root level datasets")
    try:
        # 상위 폴더에서 datasets 찾기
        sys.path.append(os.path.dirname(os.path.dirname(__file__)))
        from datasets import create_dataset
        DATASETS_AVAILABLE = True
        print("[INFO] Datasets module found in root level")
    except ImportError:
        DATASETS_AVAILABLE = False
        print("[ERROR] Datasets module not found anywhere")
        
        # 더미 함수 생성
        def create_dataset(*args, **kwargs):
            raise NotImplementedError("Dataset module not available")

# ================== Exports ==================
__all__ = [
    # Data augmentation
    'get_transform',
    
    # Metrics
    'accuracy',
    'MetricLogger',
    
    # Distributed training
    'init_distributed_mode',
    'is_main_process',
    'save_on_master',
    'mkdir',
    'get_world_size',
    'get_rank',
    
    # ✅ 단순화된 시각화 함수들 (실제 존재하는 것들만)
    'visualize_firing_map',
    'visualize_event_data_as_image',
    'extract_sc_attention_weights',
    'visualize_sc_attention_map',
    'visualize_timing_map',
    'visualize_spike_history',
    'visualize_multi_scale_features',
    'comprehensive_snn_visualization',
    
    # Dataset utilities
    'create_dataset',
    
    # Utility functions
    'check_dependencies'
]

# Add metrics if available
if METRICS_AVAILABLE:
    __all__.append('SmoothedValue')

# Version info
__version__ = "2.0.0-simplified"
__author__ = "STRAW Team"
__description__ = "Simplified utility functions for STRAW 4-stage pipeline"

# Auto-check on import
if __name__ != "__main__":
    check_dependencies()
