import os
import sys

def check_dependencies():
    """Check if all required dependencies are available."""
    missing = []
    try:
        import torch
        import torchvision
    except ImportError as e:
        missing.append(f"PyTorch: {e}")
    try:
        import numpy
        import matplotlib
    except ImportError as e:
        missing.append(f"Scientific computing: {e}")
    try:
        import cv2
    except ImportError:
        missing.append("OpenCV")
    try:
        import yaml
    except ImportError:
        missing.append("PyYAML")
    if missing:
        print("[WARNING] Missing dependencies:")
        for dep in missing:
            print(f"  - {dep}")
    return len(missing) == 0

# ✅ 수정: utils에서 직접 import (model.visualization이 없으므로)
try:
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from utils.augment import get_transform
    print("[INFO] Augmentation module found in utils")
except ImportError:
    print("[WARNING] augment module not found")
    def get_transform(*args, **kwargs):
        from torchvision import transforms
        return transforms.Compose([transforms.ToTensor()])

# ❌ 제거: visualization은 utils에서 직접 import해야 함
# model/visualization.py가 존재하지 않으므로 이 import는 불가능
# test.py에서 utils.visualization을 직접 import하므로 여기서는 제거

# Model components (실제 존재하는 것들만)
try:
    from model.model import (
        create_straw_model,
        straw_tiny,
        straw_small, 
        straw_base,
        straw_large,
        print_model_summary,
    )
    MODEL_AVAILABLE = True
    print("[INFO] Core model components loaded")
except ImportError as e:
    MODEL_AVAILABLE = False
    print(f"[WARNING] model module not found: {e}")

try:
    from .layers import *
    LAYERS_AVAILABLE = True
    print("[INFO] Layer components loaded")
except ImportError as e:
    LAYERS_AVAILABLE = False
    print(f"[WARNING] layers module not found: {e}")

# SimpleSPARTA and Temporal Attention
try:
    from .temporal_attention import (
        SpikeTemporalAttention,
        extract_spike_features,
        extract_timing_map,
        extract_interval_map,
        extract_firing_rate,
        TemporalSpikeFeatures,
    )
    from .simple_sparta import (
        SimpleSPARTA,
        SimpleSpikeEncoder,
        create_simple_sparta,
        simple_sparta_small,
        simple_sparta_base,
        simple_sparta_large,
    )
    SIMPLE_SPARTA_AVAILABLE = True
    print("[INFO] SimpleSPARTA and Temporal Attention loaded")
except ImportError as e:
    SIMPLE_SPARTA_AVAILABLE = False
    print(f"[WARNING] SimpleSPARTA module not found: {e}")

# SPARTAFormer (Spikformer + Temporal Bias)
try:
    from .sparta_former import (
        SPARTAFormer,
        TemporalSSA,
        SPS,
        Block,
        create_sparta_former,
        sparta_former_small,
        sparta_former_base,
        sparta_former_large,
    )
    SPARTA_FORMER_AVAILABLE = True
    print("[INFO] SPARTAFormer loaded")
except ImportError as e:
    SPARTA_FORMER_AVAILABLE = False
    print(f"[WARNING] SPARTAFormer module not found: {e}")

# Metrics
try:
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from utils.metrics import accuracy, MetricLogger
    METRICS_AVAILABLE = True
    print("[INFO] Metrics module found in utils")
except ImportError:
    METRICS_AVAILABLE = False
    print("[WARNING] metrics module not found")
    # fallback 간단 구현
    def accuracy(output, target, topk=(1,)):
        maxk = max(topk)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0)
            res.append(correct_k.mul_(100.0 / target.size(0)))
        return res

    class MetricLogger:
        def __init__(self): self.meters = {}
        def update(self, **kwargs):
            for k, v in kwargs.items():
                self.meters.setdefault(k, []).append(v)
        def synchronize_between_processes(self): pass
        @property
        def loss(self):
            return type('', (), {'global_avg': sum(self.meters.get('loss', [0])) / max(len(self.meters.get('loss', [1])), 1)})()
        @property
        def acc1(self):
            return type('', (), {'global_avg': sum(self.meters.get('acc1', [0])) / max(len(self.meters.get('acc1', [1])), 1)})()

# Distributed
try:
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from utils.distributed import (
        init_distributed_mode, is_main_process, save_on_master,
        mkdir, get_world_size, get_rank
    )
    DISTRIBUTED_AVAILABLE = True
    print("[INFO] Distributed module found in utils")
except ImportError:
    DISTRIBUTED_AVAILABLE = False
    print("[WARNING] distributed module not found")
    import torch.distributed as dist
    def init_distributed_mode():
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
    def mkdir(path): os.makedirs(path, exist_ok=True)

# Dataset
try:
    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    from utils.datasets import DVSGestureFrameDataset
    DATASETS_AVAILABLE = True
    print("[INFO] Datasets module found in utils")
except ImportError:
    DATASETS_AVAILABLE = False
    try:
        from .datasets import create_dataset
    except ImportError:
        def create_dataset(*a, **kw):
            raise NotImplementedError("No dataset module found")

# ✅ 수정된 __all__ (visualization 함수들 제거)
__all__ = [
    'get_transform',
    'accuracy', 'MetricLogger',
    'init_distributed_mode', 'is_main_process', 'save_on_master', 'mkdir', 'get_world_size', 'get_rank',
    'check_dependencies'
]

# ✅ Model components 추가 (존재하는 경우에만)
if MODEL_AVAILABLE:
    __all__.extend([
        'create_straw_model', 'straw_tiny', 'straw_small',
        'straw_base', 'straw_large', 'print_model_summary'
    ])

# ✅ SimpleSPARTA 추가
if SIMPLE_SPARTA_AVAILABLE:
    __all__.extend([
        'SpikeTemporalAttention', 'extract_spike_features',
        'extract_timing_map', 'extract_interval_map', 'extract_firing_rate',
        'TemporalSpikeFeatures',
        'SimpleSPARTA', 'SimpleSpikeEncoder', 'create_simple_sparta',
        'simple_sparta_small', 'simple_sparta_base', 'simple_sparta_large',
    ])

# ✅ SPARTAFormer 추가
if SPARTA_FORMER_AVAILABLE:
    __all__.extend([
        'SPARTAFormer', 'TemporalSSA', 'SPS', 'Block',
        'create_sparta_former',
        'sparta_former_small', 'sparta_former_base', 'sparta_former_large',
    ])

# ✅ Dataset 추가 (존재하는 경우에만)
if DATASETS_AVAILABLE:
    __all__.append('DVSGestureFrameDataset')

# Optional extras
if METRICS_AVAILABLE:
    try:
        from utils.metrics import SmoothedValue
        __all__.append('SmoothedValue')
    except ImportError:
        pass

# 버전/저자 정보
__version__ = "2.0.0-fixed"
__author__ = "STRAW Team"

# Auto-check dependencies (import 시 자동)
if __name__ != "__main__":
    deps_ok = check_dependencies()
    if deps_ok:
        print("[INFO] All core dependencies available")

# ✅ 상태 요약 출력
print(f"[INFO] Model init status:")
print(f"  - Model components: {'✅' if MODEL_AVAILABLE else '❌'}")
print(f"  - SimpleSPARTA: {'✅' if SIMPLE_SPARTA_AVAILABLE else '❌'}")
print(f"  - SPARTAFormer: {'✅' if SPARTA_FORMER_AVAILABLE else '❌'}")
print(f"  - Layers: {'✅' if LAYERS_AVAILABLE else '❌'}")
print(f"  - Metrics: {'✅' if METRICS_AVAILABLE else '❌'}")
print(f"  - Distributed: {'✅' if DISTRIBUTED_AVAILABLE else '❌'}")
print(f"  - Datasets: {'✅' if DATASETS_AVAILABLE else '❌'}")
