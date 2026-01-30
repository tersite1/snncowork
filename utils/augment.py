import torch
import random
import numpy as np
import torch.nn.functional as F
from torchvision import transforms
import math
import warnings
from typing import Dict, List, Tuple, Optional, Any
import time

warnings.filterwarnings('ignore')

# ================== Namespace/Dict 호환성 유틸리티 ==================

def safe_config_get(config, key, default=None):
    """✅ Namespace와 dict 모두 지원하는 안전한 config 접근"""
    if hasattr(config, 'get'):
        # Dictionary-like object
        return config.get(key, default)
    else:
        # Namespace object
        return getattr(config, key, default)

def safe_nested_config_get(config, keys, default=None):
    """✅ 중첩된 config 접근 (예: config.data_aug.enabled)"""
    current = config
    for key in keys:
        if hasattr(current, 'get'):
            # Dictionary-like object
            current = current.get(key, {})
        else:
            # Namespace object
            current = getattr(current, key, {})
        
        if current == {} or current is None:
            return default
    
    return current if current != {} else default

# ================== NDA 기반 Core Augmentation 클래스들 ==================

class NDAHorizontalFlip(object):
    """✅ NDA - Horizontal Flip (timing 정보 완전 보존)"""
    
    def __init__(self, prob=0.5):
        self.prob = prob
    
    def __call__(self, x):
        if not torch.is_tensor(x):
            raise TypeError("Input must be a torch.Tensor")
        
        if random.random() > self.prob:
            return x
        
        # 모든 차원에 대응 [T, C, H, W] or [B, T, C, H, W]
        return torch.flip(x, dims=[-1])

class NDARoll(object):
    """✅ NDA - Spatial Rolling (circular/non-circular shift)"""
    
    def __init__(self, shift_range=(-5, 5), prob=1.0):
        self.shift_range = shift_range
        self.prob = prob
    
    def __call__(self, x):
        if not torch.is_tensor(x) or random.random() > self.prob:
            return x
        
        min_shift, max_shift = self.shift_range
        off1 = random.randint(min_shift, max_shift)
        off2 = random.randint(min_shift, max_shift)
        
        # 마지막 두 차원(H, W)에 roll 적용
        return torch.roll(x, shifts=(off1, off2), dims=(-2, -1))

class NDARotation(object):
    """✅ NDA - Rotation (geometric transformation)"""
    
    def __init__(self, degrees=30, prob=1.0):
        self.degrees = degrees
        self.prob = prob
        # 기본 rotation transform 생성
        self.rotate = transforms.RandomRotation(degrees=degrees)
    
    def __call__(self, x):
        if not torch.is_tensor(x) or random.random() > self.prob:
            return x
        
        # 입력 차원에 따라 처리
        original_shape = x.shape
        
        if x.dim() == 4:  # [T, C, H, W]
            T, C, H, W = x.shape
            # T*C를 배치로 처리
            x_reshaped = x.view(T * C, 1, H, W)
            x_rotated = self.rotate(x_reshaped)
            return x_rotated.view(T, C, H, W)
        elif x.dim() == 5:  # [B, T, C, H, W]
            B, T, C, H, W = x.shape
            x_reshaped = x.view(B * T * C, 1, H, W)
            x_rotated = self.rotate(x_reshaped)
            return x_rotated.view(B, T, C, H, W)
        elif x.dim() == 3:  # [C, H, W]
            return self.rotate(x)
        else:
            return x

class NDAShear(object):
    """✅ NDA - Shear Transformation (X direction only)"""
    
    def __init__(self, shear_range=(-30, 30), prob=1.0):
        self.shear_range = shear_range
        self.prob = prob
        # RandomAffine으로 shear 구현
        self.shear = transforms.RandomAffine(degrees=0, shear=shear_range)
    
    def __call__(self, x):
        if not torch.is_tensor(x) or random.random() > self.prob:
            return x
        
        # 입력 차원에 따라 처리
        original_shape = x.shape
        
        if x.dim() == 4:  # [T, C, H, W]
            T, C, H, W = x.shape
            x_reshaped = x.view(T * C, 1, H, W)
            x_sheared = self.shear(x_reshaped)
            return x_sheared.view(T, C, H, W)
        elif x.dim() == 5:  # [B, T, C, H, W]
            B, T, C, H, W = x.shape
            x_reshaped = x.view(B * T * C, 1, H, W)
            x_sheared = self.shear(x_reshaped)
            return x_sheared.view(B, T, C, H, W)
        elif x.dim() == 3:  # [C, H, W]
            return self.shear(x)
        else:
            return x

class NDACutout(object):
    """✅ NDA - Cutout (random masking)"""
    
    def __init__(self, length, prob=1.0):
        self.length = length
        self.prob = prob
    
    def __call__(self, x):
        if not torch.is_tensor(x) or random.random() > self.prob:
            return x
        
        # 마지막 두 차원을 H, W로 처리
        *batch_dims, H, W = x.shape
        
        mask = np.ones((H, W), np.float32)
        y = np.random.randint(H)
        x_coord = np.random.randint(W)
        
        y1 = np.clip(y - self.length // 2, 0, H)
        y2 = np.clip(y + self.length // 2, 0, H)
        x1 = np.clip(x_coord - self.length // 2, 0, W)
        x2 = np.clip(x_coord + self.length // 2, 0, W)
        
        mask[y1:y2, x1:x2] = 0.0
        
        mask_tensor = torch.from_numpy(mask).to(x.device)
        # 배치 차원에 맞게 확장
        for _ in batch_dims:
            mask_tensor = mask_tensor.unsqueeze(0)
        
        mask_tensor = mask_tensor.expand_as(x)
        return x * mask_tensor

class NDAConservativeZoom(object):
    """✅ NDA - Conservative Scaling (timing 정보 보존)"""
    
    def __init__(self, scale_range=(0.95, 1.05), prob=0.2):
        self.scale_min, self.scale_max = scale_range
        self.prob = prob
    
    def __call__(self, x):
        if not torch.is_tensor(x) or random.random() > self.prob:
            return x
        
        scale = random.uniform(self.scale_min, self.scale_max)
        
        # 입력 차원에 따라 처리
        if x.dim() == 4:  # [T, C, H, W]
            T, C, H, W = x.shape
            new_h, new_w = int(H * scale), int(W * scale)
            
            if new_h > 0 and new_w > 0 and abs(scale - 1.0) > 0.01:
                x_reshaped = x.view(T * C, 1, H, W)
                x_scaled = F.interpolate(x_reshaped, size=(new_h, new_w), 
                                       mode='bilinear', align_corners=False)
                x_scaled = x_scaled.view(T, C, new_h, new_w)
                
                # 원래 크기로 crop 또는 pad
                if new_h >= H and new_w >= W:
                    start_h = (new_h - H) // 2
                    start_w = (new_w - W) // 2
                    return x_scaled[:, :, start_h:start_h+H, start_w:start_w+W]
                else:
                    pad_h = (H - new_h) // 2
                    pad_w = (W - new_w) // 2
                    return F.pad(x_scaled, (pad_w, W-new_w-pad_w, pad_h, H-new_h-pad_h))
        
        return x

class NDAMixup(object):
    """✅ NDA - Mixup (사용시 주의: 배치 단위에서만)"""
    
    def __init__(self, alpha=0.2, prob=0.3):
        self.alpha = alpha
        self.prob = prob
    
    def __call__(self, x):
        # 주의: Mixup은 배치 단위에서 적용되어야 함
        # 여기서는 단일 샘플에 대한 placeholder 구현
        if not torch.is_tensor(x) or random.random() > self.prob:
            return x
        
        # 단일 샘플에서는 self-mixing으로 약간의 노이즈 추가
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
            noise = torch.randn_like(x) * 0.01
            return lam * x + (1 - lam) * (x + noise)
        
        return x

# ================== NDA Mixup/CutMix 구현 ==================

def nda_cutmix_data(input_batch, target_batch, alpha=1.0):
    """✅ NDA - CutMix implementation"""
    if input_batch.size(0) < 2:
        return input_batch, target_batch, target_batch, 1.0
    
    lam = np.random.beta(alpha, alpha)
    rand_index = torch.randperm(input_batch.size(0)).to(input_batch.device)
    
    target_a = target_batch
    target_b = target_batch[rand_index]
    
    # bbox 계산 (마지막 두 차원을 H, W로 처리)
    *batch_dims, H, W = input_batch.shape
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)
    
    # uniform sampling
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    
    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)
    
    # mixup 적용
    input_batch[..., bby1:bby2, bbx1:bbx2] = input_batch[rand_index, ..., bby1:bby2, bbx1:bbx2]
    
    # lambda 조정
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (H * W))
    
    return input_batch, target_a, target_b, lam

def nda_mixup_criterion(criterion, pred, y_a, y_b, lam):
    """✅ NDA - Mixup loss function"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)

# ================== NDA Monitoring & Analytics ==================

class NDAMonitor(object):
    """✅ NDA 모니터링 및 분석 클래스"""
    
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.augmentation_stats = {}
        self.timing_stats = {}
        self.diversity_stats = {}
        self.start_time = None
    
    def start_timing(self):
        if self.enabled:
            self.start_time = time.time()
    
    def end_timing(self, operation_name):
        if self.enabled and self.start_time is not None:
            elapsed = time.time() - self.start_time
            if operation_name not in self.timing_stats:
                self.timing_stats[operation_name] = []
            self.timing_stats[operation_name].append(elapsed)
    
    def log_augmentation(self, aug_name, applied=True):
        if self.enabled:
            if aug_name not in self.augmentation_stats:
                self.augmentation_stats[aug_name] = {'applied': 0, 'total': 0}
            
            self.augmentation_stats[aug_name]['total'] += 1
            if applied:
                self.augmentation_stats[aug_name]['applied'] += 1
    
    def analyze_timing_preservation(self, original_tensor, augmented_tensor):
        """타이밍 정보 보존 분석"""
        if not self.enabled:
            return
        
        with torch.no_grad():
            # 시간 축 활동 패턴 비교
            if original_tensor.dim() >= 4:  # [T, C, H, W] or [B, T, C, H, W]
                temporal_axis = 0 if original_tensor.dim() == 4 else 1
                
                orig_temporal = original_tensor.sum(dim=tuple(range(temporal_axis+1, original_tensor.dim())))
                aug_temporal = augmented_tensor.sum(dim=tuple(range(temporal_axis+1, augmented_tensor.dim())))
                
                correlation = F.cosine_similarity(
                    orig_temporal.flatten().float(), 
                    aug_temporal.flatten().float(), 
                    dim=0
                ).item()
                
                if 'timing_preservation' not in self.diversity_stats:
                    self.diversity_stats['timing_preservation'] = []
                self.diversity_stats['timing_preservation'].append(correlation)
    
    def get_stats_summary(self) -> Dict[str, Any]:
        """통계 요약 반환"""
        if not self.enabled:
            return {}
        
        summary = {}
        
        # 증강 적용률
        if self.augmentation_stats:
            aug_summary = {}
            for aug_name, stats in self.augmentation_stats.items():
                rate = stats['applied'] / max(stats['total'], 1)
                aug_summary[aug_name] = {
                    'application_rate': rate,
                    'total_calls': stats['total']
                }
            summary['augmentation_rates'] = aug_summary
        
        # 타이밍 통계
        if self.timing_stats:
            timing_summary = {}
            for op_name, times in self.timing_stats.items():
                timing_summary[op_name] = {
                    'mean_time': np.mean(times),
                    'std_time': np.std(times),
                    'total_calls': len(times)
                }
            summary['timing_stats'] = timing_summary
        
        # 다양성 통계
        if self.diversity_stats:
            diversity_summary = {}
            for metric_name, values in self.diversity_stats.items():
                diversity_summary[metric_name] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values)
                }
            summary['diversity_stats'] = diversity_summary
        
        return summary
    
    def print_stats(self):
        """통계 출력"""
        if not self.enabled:
            return
        
        stats = self.get_stats_summary()
        
        print("\n[NDA MONITOR] Statistics Summary:")
        
        if 'augmentation_rates' in stats:
            print("  Augmentation Application Rates:")
            for aug_name, data in stats['augmentation_rates'].items():
                print(f"    {aug_name}: {data['application_rate']:.3f} ({data['total_calls']} calls)")
        
        if 'timing_stats' in stats:
            print("  Timing Performance:")
            for op_name, data in stats['timing_stats'].items():
                print(f"    {op_name}: {data['mean_time']:.4f}±{data['std_time']:.4f}s ({data['total_calls']} calls)")
        
        if 'diversity_stats' in stats:
            print("  Quality Metrics:")
            for metric_name, data in stats['diversity_stats'].items():
                print(f"    {metric_name}: {data['mean']:.4f}±{data['std']:.4f}")

# ================== NDA Transform Composer ==================

class NDATransform(object):
    """✅ NDA - Main Transform Composer (config 기반, Namespace 호환)"""
    
    def __init__(self, config, dataset_name="cifar10_dvs"):
        self.config = config
        self.dataset_name = dataset_name.lower()
        self.transforms = []
        self.monitor = None
        
        # ✅ Namespace 호환 enabled 체크
        enabled = safe_config_get(config, 'enabled', False)
        if not enabled:
            print("[INFO] 🔒 NDA Augmentation disabled")
            return
        
        # 모니터링 설정
        self._setup_monitoring()
        
        # 데이터셋별 파라미터 설정
        self._setup_dataset_params()
        
        # Dataset overrides 적용
        self._apply_dataset_overrides()
        
        # Config 기반 transform 구성
        self._build_transforms()
        
        print(f"[INFO] 🔥 NDA Augmentation enabled for {dataset_name}")
        print(f"[INFO] ✅ Active transforms: {len(self.transforms)} items")
        print(f"[INFO] 🎯 Dataset-specific params: roll={self.roll_range}, rotation={self.rotation_degrees}°, shear={self.shear_range}")
    
    def _setup_monitoring(self):
        """모니터링 설정 (Namespace 호환)"""
        monitoring_config = safe_config_get(self.config, 'nda_monitoring', {})
        
        if isinstance(monitoring_config, dict):
            enabled = monitoring_config.get('enabled', False)
        else:
            enabled = getattr(monitoring_config, 'enabled', False)
        
        if enabled:
            self.monitor = NDAMonitor(enabled=True)
            print("[INFO] ✅ NDA Monitoring enabled")
        else:
            self.monitor = NDAMonitor(enabled=False)
    
    def _setup_dataset_params(self):
        """데이터셋별 최적화된 파라미터 설정"""
        if 'cifar10' in self.dataset_name:
            self.roll_range = (-5, 5)
            self.rotation_degrees = 30
            self.shear_range = (-30, 30)
            self.cutout_length = 16
        elif 'caltech' in self.dataset_name or 'ncaltech' in self.dataset_name:
            self.roll_range = (-3, 3)
            self.rotation_degrees = 15
            self.shear_range = (-15, 15)
            self.cutout_length = 12
        elif 'gesture' in self.dataset_name or 'dvs' in self.dataset_name:
            self.roll_range = (-4, 4)
            self.rotation_degrees = 20
            self.shear_range = (-20, 20)
            self.cutout_length = 14
        elif 'imagenet' in self.dataset_name:
            self.roll_range = (-6, 6)
            self.rotation_degrees = 25
            self.shear_range = (-25, 25)
            self.cutout_length = 20
        else:
            # 기본값
            self.roll_range = (-4, 4)
            self.rotation_degrees = 20
            self.shear_range = (-20, 20)
            self.cutout_length = 14
    
    def _apply_dataset_overrides(self):
        """✅ Dataset overrides 적용 (Namespace 호환)"""
        dataset_overrides = safe_config_get(self.config, 'dataset_overrides', {})
        
        if isinstance(dataset_overrides, dict) and self.dataset_name in dataset_overrides:
            overrides = dataset_overrides[self.dataset_name]
            
            if isinstance(overrides, dict):
                if 'roll_range' in overrides:
                    self.roll_range = tuple(overrides['roll_range'])
                if 'rotation_degrees' in overrides:
                    self.rotation_degrees = overrides['rotation_degrees']
                if 'shear_range' in overrides:
                    self.shear_range = tuple(overrides['shear_range'])
                if 'cutout_length' in overrides:
                    self.cutout_length = overrides['cutout_length']
            else:
                # Namespace object
                if hasattr(overrides, 'roll_range'):
                    self.roll_range = tuple(overrides.roll_range)
                if hasattr(overrides, 'rotation_degrees'):
                    self.rotation_degrees = overrides.rotation_degrees
                if hasattr(overrides, 'shear_range'):
                    self.shear_range = tuple(overrides.shear_range)
                if hasattr(overrides, 'cutout_length'):
                    self.cutout_length = overrides.cutout_length
            
            print(f"[INFO] ✅ Applied dataset overrides for {self.dataset_name}")
        
        # NDA geometric 섹션에서 직접 파라미터 오버라이드
        nda_geometric = safe_config_get(self.config, 'nda_geometric', {})
        
        if isinstance(nda_geometric, dict):
            enabled = nda_geometric.get('enabled', False)
            dataset_adaptive = nda_geometric.get('dataset_adaptive', True)
        else:
            enabled = getattr(nda_geometric, 'enabled', False)
            dataset_adaptive = getattr(nda_geometric, 'dataset_adaptive', True)
        
        if enabled and not dataset_adaptive:
            # dataset_adaptive=False인 경우 수동 설정 사용
            if isinstance(nda_geometric, dict):
                if 'roll_range' in nda_geometric:
                    self.roll_range = tuple(nda_geometric['roll_range'])
                if 'rotation_degrees' in nda_geometric:
                    self.rotation_degrees = nda_geometric['rotation_degrees']
                if 'shear_range' in nda_geometric:
                    self.shear_range = tuple(nda_geometric['shear_range'])
            else:
                if hasattr(nda_geometric, 'roll_range'):
                    self.roll_range = tuple(nda_geometric.roll_range)
                if hasattr(nda_geometric, 'rotation_degrees'):
                    self.rotation_degrees = nda_geometric.rotation_degrees
                if hasattr(nda_geometric, 'shear_range'):
                    self.shear_range = tuple(nda_geometric.shear_range)
            
            print(f"[INFO] ✅ Applied manual NDA geometric params")
    
    def _build_transforms(self):
        """✅ Config 기반으로 transforms 구성 (Namespace 호환)"""
        
        # 1. Safe Spatial (Horizontal Flip)
        safe_spatial = safe_config_get(self.config, 'safe_spatial', {})
        
        if isinstance(safe_spatial, dict):
            horizontal_flip = safe_spatial.get('horizontal_flip', 0)
        else:
            horizontal_flip = getattr(safe_spatial, 'horizontal_flip', 0)
        
        if horizontal_flip > 0:
            flip_prob = min(horizontal_flip, 0.5)  # 최대 50%
            self.transforms.append(NDAHorizontalFlip(prob=flip_prob))
            print(f"[INFO] ✅ NDAHorizontalFlip: prob={flip_prob}")
        
        # 2. Conservative Zoom
        conservative_zoom = safe_config_get(self.config, 'conservative_zoom', {})
        
        if isinstance(conservative_zoom, dict):
            zoom_enabled = conservative_zoom.get('enabled', False)
            scale_range = conservative_zoom.get('scale_range', [0.95, 1.05])
            zoom_prob = conservative_zoom.get('prob', 0.2)
        else:
            zoom_enabled = getattr(conservative_zoom, 'enabled', False)
            scale_range = getattr(conservative_zoom, 'scale_range', [0.95, 1.05])
            zoom_prob = getattr(conservative_zoom, 'prob', 0.2)
        
        if zoom_enabled:
            scale_range = tuple(scale_range)
            self.transforms.append(NDAConservativeZoom(scale_range=scale_range, prob=zoom_prob))
            print(f"[INFO] ✅ NDAConservativeZoom: scale={scale_range}, prob={zoom_prob}")
        
        # 3. Core NDA Geometric Augmentations (랜덤 선택 방식)
        nda_geometric = safe_config_get(self.config, 'nda_geometric', {})
        
        if isinstance(nda_geometric, dict):
            geometric_enabled = nda_geometric.get('enabled', False)
        else:
            geometric_enabled = getattr(nda_geometric, 'enabled', False)
        
        if isinstance(safe_spatial, dict):
            core_prob = safe_spatial.get('prob_threshold', 0.15)
        else:
            core_prob = getattr(safe_spatial, 'prob_threshold', 0.15)
        
        if geometric_enabled or core_prob > 0:
            self.transforms.append(NDACoreAugmentation(
                roll_range=self.roll_range,
                rotation_degrees=self.rotation_degrees,
                shear_range=self.shear_range,
                prob=core_prob
            ))
            print(f"[INFO] 🔥 NDACoreAugmentation: prob={core_prob} (roll/rotate/shear)")
        
        # 4. ✅ NDA Advanced Techniques
        nda_advanced = safe_config_get(self.config, 'nda_advanced', {})
        
        if isinstance(nda_advanced, dict):
            advanced_enabled = nda_advanced.get('enabled', False)
        else:
            advanced_enabled = getattr(nda_advanced, 'enabled', False)
        
        if advanced_enabled:
            # Cutout 추가
            cutout_config = safe_config_get(nda_advanced, 'cutout', {}) if isinstance(nda_advanced, dict) else getattr(nda_advanced, 'cutout', {})
            
            if isinstance(cutout_config, dict):
                cutout_enabled = cutout_config.get('enabled', False)
                cutout_length = cutout_config.get('length', self.cutout_length)
                cutout_prob = cutout_config.get('prob', 0.3)
            else:
                cutout_enabled = getattr(cutout_config, 'enabled', False)
                cutout_length = getattr(cutout_config, 'length', self.cutout_length)
                cutout_prob = getattr(cutout_config, 'prob', 0.3)
            
            if cutout_enabled:
                self.transforms.append(NDACutout(cutout_length, prob=cutout_prob))
                print(f"[INFO] ✅ NDACutout: length={cutout_length}, prob={cutout_prob}")
            
            # Mixup 추가 (단일 샘플용)
            mixup_config = safe_config_get(nda_advanced, 'mixup', {}) if isinstance(nda_advanced, dict) else getattr(nda_advanced, 'mixup', {})
            
            if isinstance(mixup_config, dict):
                mixup_enabled = mixup_config.get('enabled', False)
                mixup_alpha = mixup_config.get('alpha', 0.2)
                mixup_prob = mixup_config.get('prob', 0.3)
            else:
                mixup_enabled = getattr(mixup_config, 'enabled', False)
                mixup_alpha = getattr(mixup_config, 'alpha', 0.2)
                mixup_prob = getattr(mixup_config, 'prob', 0.3)
            
            if mixup_enabled:
                self.transforms.append(NDAMixup(alpha=mixup_alpha, prob=mixup_prob))
                print(f"[INFO] ✅ NDAMixup: alpha={mixup_alpha}, prob={mixup_prob}")
            
            # CutMix는 배치 레벨에서 처리되므로 여기서는 스킵
            cutmix_config = safe_config_get(nda_advanced, 'cutmix', {}) if isinstance(nda_advanced, dict) else getattr(nda_advanced, 'cutmix', {})
            
            if isinstance(cutmix_config, dict):
                cutmix_enabled = cutmix_config.get('enabled', False)
            else:
                cutmix_enabled = getattr(cutmix_config, 'enabled', False)
            
            if cutmix_enabled:
                print(f"[INFO] ⚠️  NDA CutMix: enabled but applied at batch level (see nda_cutmix_data)")
    
    def __call__(self, x):
        """Transform 적용 (모니터링 포함)"""
        if self.monitor:
            self.monitor.start_timing()
        
        original_x = x.clone() if self.monitor and self.monitor.enabled else None
        
        for i, transform in enumerate(self.transforms):
            transform_name = transform.__class__.__name__
            
            # 증강 적용 전 상태 저장
            x_before = x.clone() if self.monitor and self.monitor.enabled else None
            
            # 증강 적용
            x = transform(x)
            
            # 모니터링: 증강 적용 여부 확인
            if self.monitor and self.monitor.enabled and x_before is not None:
                applied = not torch.equal(x_before, x)
                self.monitor.log_augmentation(transform_name, applied)
        
        # 타이밍 정보 보존 분석
        if self.monitor and self.monitor.enabled and original_x is not None:
            self.monitor.analyze_timing_preservation(original_x, x)
        
        if self.monitor:
            self.monitor.end_timing('total_augmentation')
        
        return x
    
    def get_monitor_stats(self):
        """모니터링 통계 반환"""
        if self.monitor and self.monitor.enabled:
            return self.monitor.get_stats_summary()
        return {}
    
    def print_monitor_stats(self):
        """모니터링 통계 출력"""
        if self.monitor and self.monitor.enabled:
            self.monitor.print_stats()

class NDACoreAugmentation(object):
    """✅ NDA 핵심 - choices=['roll', 'rotate', 'shear'] 랜덤 선택"""
    
    def __init__(self, roll_range=(-4, 4), rotation_degrees=20, shear_range=(-20, 20), prob=0.15):
        self.prob = prob
        self.roll = NDARoll(shift_range=roll_range, prob=1.0)
        self.rotate = NDARotation(degrees=rotation_degrees, prob=1.0)
        self.shear = NDAShear(shear_range=shear_range, prob=1.0)
        
        self.choices = ['roll', 'rotate', 'shear']
    
    def __call__(self, x):
        if not torch.is_tensor(x) or random.random() > self.prob:
            return x
        
        # NDA 논문의 핵심: 랜덤하게 하나 선택
        choice = np.random.choice(self.choices)
        
        if choice == 'roll':
            return self.roll(x)
        elif choice == 'rotate':
            return self.rotate(x)
        elif choice == 'shear':
            return self.shear(x)
        else:
            return x

# ================== Size/Normalization 유틸리티 ==================

class FramewiseResize(object):
    """✅ 필수 - 크기 조정 (timing 정보 보존)"""
    
    def __init__(self, size):
        if isinstance(size, int):
            size = (size, size)
        self.size = size
    
    def __call__(self, x):
        if not torch.is_tensor(x):
            raise TypeError("Input must be a torch.Tensor")
        
        x = x.float()
        
        if x.dim() == 5:  # [B, T, C, H, W]
            B, T, C, H, W = x.shape
            x_ = x.view(B * T, C, H, W)
            x_ = F.interpolate(x_, size=self.size, mode='bilinear', align_corners=False)
            return x_.view(B, T, C, *self.size)
        elif x.dim() == 4:  # [T, C, H, W]
            T, C, H, W = x.shape
            x_ = x.view(T * C, 1, H, W)
            x_ = F.interpolate(x_, size=self.size, mode='bilinear', align_corners=False)
            return x_.view(T, C, *self.size)
        elif x.dim() == 3:  # [C, H, W]
            x_ = F.interpolate(x.unsqueeze(0), size=self.size, mode='bilinear', align_corners=False)
            return x_.squeeze(0)
        else:
            raise ValueError(f"Unsupported input shape for resize: {x.shape}")

class DVSMinMaxNormalize(object):
    """✅ 필수 - MinMax 정규화"""
    
    def __call__(self, x):
        x = x.float()
        min_val = x.min()
        max_val = x.max()
        
        if (max_val - min_val) < 1e-8:
            return torch.zeros_like(x)
        
        return (x - min_val) / (max_val - min_val + 1e-6)

class DVSClampNormalize(object):
    """✅ 추가 안전장치 - 극값 제한"""
    
    def __init__(self, min_val=-3.0, max_val=3.0):
        self.min_val = min_val
        self.max_val = max_val
    
    def __call__(self, x):
        x = x.float()
        return torch.clamp(x, self.min_val, self.max_val)

# ================== NDA Transform Factory ==================

def get_nda_transform(config, split='train', input_size=128, dataset_name="cifar10_dvs"):
    """✅ NDA Transform Factory - Config 기반 구성 (Namespace 호환)"""
    
    # 필수 변환 (항상 적용)
    transform_list = [
        FramewiseResize((input_size, input_size)),
    ]
    
    # 훈련시에만 NDA augmentation 적용
    if split == 'train':
        data_aug_config = safe_config_get(config, 'data_aug', {})
        
        if isinstance(data_aug_config, dict):
            enabled = data_aug_config.get('enabled', False)
        else:
            enabled = getattr(data_aug_config, 'enabled', False)
        
        if enabled:
            nda_transform = NDATransform(data_aug_config, dataset_name)
            transform_list.append(nda_transform)
        else:
            print(f"[INFO] 🔒 NDA augmentation disabled for {split}")
    else:
        print(f"[INFO] 🔒 No augmentation for {split} split")
    
    # 필수 정규화 (항상 적용)
    transform_list.extend([
        DVSClampNormalize(min_val=-2.0, max_val=2.0),
        DVSMinMaxNormalize()
    ])
    
    return transforms.Compose(transform_list)

def get_nda_transform_no_resize(config, split='train', dataset_name="cifar10_dvs"):
    """✅ NDA Transform (resize 제외) - datasets.py에서 개별 적용용 (Namespace 호환)"""
    
    if split != 'train':
        return transforms.Compose([])
    
    data_aug_config = safe_config_get(config, 'data_aug', {})
    
    if isinstance(data_aug_config, dict):
        enabled = data_aug_config.get('enabled', False)
    else:
        enabled = getattr(data_aug_config, 'enabled', False)
    
    if not enabled:
        return transforms.Compose([])
    
    return NDATransform(data_aug_config, dataset_name)

def get_nda_cutmix_config(config):
    """✅ CutMix 설정 추출 (Namespace 호환)"""
    data_aug = safe_config_get(config, 'data_aug', {})
    
    if isinstance(data_aug, dict):
        nda_advanced = data_aug.get('nda_advanced', {})
    else:
        nda_advanced = getattr(data_aug, 'nda_advanced', {})
    
    if isinstance(nda_advanced, dict):
        cutmix_config = nda_advanced.get('cutmix', {})
    else:
        cutmix_config = getattr(nda_advanced, 'cutmix', {})
    
    if isinstance(cutmix_config, dict):
        return {
            'enabled': cutmix_config.get('enabled', False),
            'alpha': cutmix_config.get('alpha', 1.0),
            'prob': cutmix_config.get('prob', 0.4)
        }
    else:
        return {
            'enabled': getattr(cutmix_config, 'enabled', False),
            'alpha': getattr(cutmix_config, 'alpha', 1.0),
            'prob': getattr(cutmix_config, 'prob', 0.4)
        }

# ================== 기존 호환성 유지 ==================

def get_transform(split='train', input_size=128, cfg=None, dataset_name="cifar10_dvs"):
    """✅ 기존 인터페이스 유지 - NDA 기반으로 내부 전환 (Namespace 호환)"""
    if cfg is None:
        # 기본 config (augmentation disabled)
        cfg = {'data_aug': {'enabled': False}}
    
    return get_nda_transform(cfg, split, input_size, dataset_name)

# ================== NDA 유틸리티 함수들 ==================

def apply_nda_batch_augmentation(batch, labels, config, criterion=None):
    """✅ 배치 레벨 NDA 증강 (CutMix 포함, Namespace 호환)"""
    cutmix_config = get_nda_cutmix_config(config)
    
    if cutmix_config['enabled'] and random.random() < cutmix_config['prob']:
        # CutMix 적용
        mixed_batch, target_a, target_b, lam = nda_cutmix_data(
            batch, labels, alpha=cutmix_config['alpha']
        )
        
        if criterion is not None:
            # Loss 계산 함수 반환
            def mixed_criterion(pred):
                return nda_mixup_criterion(criterion, pred, target_a, target_b, lam)
            return mixed_batch, mixed_criterion
        else:
            return mixed_batch, (target_a, target_b, lam)
    
    return batch, labels

def print_nda_config_summary(config):
    """✅ NDA 설정 요약 출력 (Namespace 호환)"""
    data_aug = safe_config_get(config, 'data_aug', {})
    
    if isinstance(data_aug, dict):
        enabled = data_aug.get('enabled', False)
    else:
        enabled = getattr(data_aug, 'enabled', False)
    
    if not enabled:
        print("[INFO] 🔒 NDA Augmentation: DISABLED")
        return
    
    print("\n[INFO] 🔥 NDA Configuration Summary:")
    print("=" * 50)
    
    # Safe Spatial
    safe_spatial = safe_config_get(data_aug, 'safe_spatial', {}) if isinstance(data_aug, dict) else getattr(data_aug, 'safe_spatial', {})
    
    if isinstance(safe_spatial, dict):
        horizontal_flip = safe_spatial.get('horizontal_flip', 0)
        prob_threshold = safe_spatial.get('prob_threshold', 0.15)
    else:
        horizontal_flip = getattr(safe_spatial, 'horizontal_flip', 0)
        prob_threshold = getattr(safe_spatial, 'prob_threshold', 0.15)
    
    print(f"Safe Spatial:")
    print(f"  - Horizontal Flip: {horizontal_flip}")
    print(f"  - Core Prob Threshold: {prob_threshold}")
    
    # Conservative Zoom
    conservative_zoom = safe_config_get(data_aug, 'conservative_zoom', {}) if isinstance(data_aug, dict) else getattr(data_aug, 'conservative_zoom', {})
    
    if isinstance(conservative_zoom, dict):
        zoom_enabled = conservative_zoom.get('enabled', False)
        scale_range = conservative_zoom.get('scale_range', [0.95, 1.05])
        zoom_prob = conservative_zoom.get('prob', 0.2)
    else:
        zoom_enabled = getattr(conservative_zoom, 'enabled', False)
        scale_range = getattr(conservative_zoom, 'scale_range', [0.95, 1.05])
        zoom_prob = getattr(conservative_zoom, 'prob', 0.2)
    
    if zoom_enabled:
        print(f"Conservative Zoom:")
        print(f"  - Scale Range: {scale_range}")
        print(f"  - Probability: {zoom_prob}")
    
    # NDA Geometric
    nda_geometric = safe_config_get(data_aug, 'nda_geometric', {}) if isinstance(data_aug, dict) else getattr(data_aug, 'nda_geometric', {})
    
    if isinstance(nda_geometric, dict):
        geometric_enabled = nda_geometric.get('enabled', False)
        dataset_adaptive = nda_geometric.get('dataset_adaptive', True)
    else:
        geometric_enabled = getattr(nda_geometric, 'enabled', False)
        dataset_adaptive = getattr(nda_geometric, 'dataset_adaptive', True)
    
    if geometric_enabled:
        print(f"NDA Geometric:")
        print(f"  - Dataset Adaptive: {dataset_adaptive}")
        if not dataset_adaptive:
            if isinstance(nda_geometric, dict):
                roll_range = nda_geometric.get('roll_range', 'auto')
                rotation_degrees = nda_geometric.get('rotation_degrees', 'auto')
                shear_range = nda_geometric.get('shear_range', 'auto')
            else:
                roll_range = getattr(nda_geometric, 'roll_range', 'auto')
                rotation_degrees = getattr(nda_geometric, 'rotation_degrees', 'auto')
                shear_range = getattr(nda_geometric, 'shear_range', 'auto')
            
            print(f"  - Roll Range: {roll_range}")
            print(f"  - Rotation Degrees: {rotation_degrees}")
            print(f"  - Shear Range: {shear_range}")
    
    # NDA Advanced
    nda_advanced = safe_config_get(data_aug, 'nda_advanced', {}) if isinstance(data_aug, dict) else getattr(data_aug, 'nda_advanced', {})
    
    if isinstance(nda_advanced, dict):
        advanced_enabled = nda_advanced.get('enabled', False)
    else:
        advanced_enabled = getattr(nda_advanced, 'enabled', False)
    
    if advanced_enabled:
        print(f"NDA Advanced:")
        
        cutout = safe_config_get(nda_advanced, 'cutout', {}) if isinstance(nda_advanced, dict) else getattr(nda_advanced, 'cutout', {})
        
        if isinstance(cutout, dict):
            cutout_enabled = cutout.get('enabled', False)
            cutout_length = cutout.get('length', 'auto')
            cutout_prob = cutout.get('prob', 0.3)
        else:
            cutout_enabled = getattr(cutout, 'enabled', False)
            cutout_length = getattr(cutout, 'length', 'auto')
            cutout_prob = getattr(cutout, 'prob', 0.3)
        
        if cutout_enabled:
            print(f"  - Cutout: length={cutout_length}, prob={cutout_prob}")
        
        cutmix = safe_config_get(nda_advanced, 'cutmix', {}) if isinstance(nda_advanced, dict) else getattr(nda_advanced, 'cutmix', {})
        
        if isinstance(cutmix, dict):
            cutmix_enabled = cutmix.get('enabled', False)
            cutmix_alpha = cutmix.get('alpha', 1.0)
            cutmix_prob = cutmix.get('prob', 0.4)
        else:
            cutmix_enabled = getattr(cutmix, 'enabled', False)
            cutmix_alpha = getattr(cutmix, 'alpha', 1.0)
            cutmix_prob = getattr(cutmix, 'prob', 0.4)
        
        if cutmix_enabled:
            print(f"  - CutMix: alpha={cutmix_alpha}, prob={cutmix_prob}")
        
        mixup = safe_config_get(nda_advanced, 'mixup', {}) if isinstance(nda_advanced, dict) else getattr(nda_advanced, 'mixup', {})
        
        if isinstance(mixup, dict):
            mixup_enabled = mixup.get('enabled', False)
            mixup_alpha = mixup.get('alpha', 0.2)
        else:
            mixup_enabled = getattr(mixup, 'enabled', False)
            mixup_alpha = getattr(mixup, 'alpha', 0.2)
        
        if mixup_enabled:
            print(f"  - Mixup: alpha={mixup_alpha}")
    
    # Dataset Overrides
    dataset_overrides = safe_config_get(data_aug, 'dataset_overrides', {}) if isinstance(data_aug, dict) else getattr(data_aug, 'dataset_overrides', {})
    
    if isinstance(dataset_overrides, dict) and dataset_overrides:
        print(f"Dataset Overrides:")
        for dataset, overrides in dataset_overrides.items():
            print(f"  - {dataset}: {overrides}")
    
    print("=" * 50)

# ================== 모듈 정보 ==================

print(f"[INFO] 🔥 NDA Augmentation Module Loaded (v3.1 - Namespace Compatible)")
print(f"[INFO] ✅ Core NDA: roll, rotate, shear (random selection)")
print(f"[INFO] ✅ Advanced: cutout, cutmix, mixup, conservative_zoom")
print(f"[INFO] ✅ Monitoring: timing analysis, augmentation tracking")
print(f"[INFO] ✅ Config-driven: full data_aug section support")
print(f"[INFO] ✅ Dataset-adaptive: cifar10_dvs, ncaltech, dvsgesture, imagenet optimized")
print(f"[INFO] ✅ Dataset overrides: custom parameters per dataset")
print(f"[INFO] ✅ Namespace/Dict compatible: works with argparse.Namespace and dict objects")
print(f"[INFO] 🎯 Focus: Geometric augmentation only (timing preservation)")
print(f"[INFO] 🚀 Ready for DVS Gesture, CIFAR10-DVS, and other neuromorphic datasets")

if __name__ == "__main__":
    print("\n🧪 Testing Complete NDA Transform...")
    
    # DVS Gesture 전용 테스트 config
    test_config = {
        'data_aug': {
            'enabled': True,
            'safe_spatial': {
                'horizontal_flip': 0.3,
                'prob_threshold': 0.15
            },
            'conservative_zoom': {
                'enabled': True,
                'scale_range': [0.95, 1.05],
                'prob': 0.2
            },
            'nda_geometric': {
                'enabled': True,
                'dataset_adaptive': True
            },
            'nda_advanced': {
                'enabled': True,
                'cutout': {
                    'enabled': True,
                    'length': 14,
                    'prob': 0.3
                },
                'cutmix': {
                    'enabled': True,
                    'alpha': 1.0,
                    'prob': 0.4
                }
            },
            'nda_monitoring': {
                'enabled': True,
                'log_augmentation': True,
                'timing_analysis': True
            },
            'dataset_overrides': {
                'dvsgesture': {
                    'roll_range': [-4, 4],
                    'rotation_degrees': 20,
                    'shear_range': [-20, 20],
                    'cutout_length': 14
                }
            }
        }
    }
    
    # Config 요약 출력
    print_nda_config_summary(test_config)
    
    # 테스트 데이터 (DVS Gesture 형태)
    test_data = torch.randn(32, 2, 128, 128)  # [T, C, H, W]
    
    # Transform 생성 및 적용
    nda_transform = get_nda_transform(test_config, split='train', dataset_name='dvsgesture')
    augmented_data = nda_transform(test_data)
    
    print(f"\n✅ Input shape: {test_data.shape}")
    print(f"✅ Output shape: {augmented_data.shape}")
    print(f"✅ Value range: [{augmented_data.min():.3f}, {augmented_data.max():.3f}]")
    
    # No-resize 버전 테스트
    nda_no_resize = get_nda_transform_no_resize(test_config, split='train', dataset_name='dvsgesture')
    if hasattr(nda_no_resize, 'transforms') and len(nda_no_resize.transforms) > 0:
        no_resize_data = nda_no_resize(test_data.clone())
        print(f"✅ No-resize output shape: {no_resize_data.shape}")
        
        # 모니터링 통계 출력
        if hasattr(nda_no_resize.transforms[0], 'print_monitor_stats'):
            nda_no_resize.transforms[0].print_monitor_stats()
    
    # 배치 레벨 CutMix 테스트
    batch_data = torch.randn(4, 32, 2, 128, 128)  # [B, T, C, H, W]
    batch_labels = torch.randint(0, 11, (4,))  # DVS Gesture 클래스
    
    mixed_batch, mixed_labels = apply_nda_batch_augmentation(batch_data, batch_labels, test_config)
    print(f"✅ Batch CutMix test: {batch_data.shape} -> {mixed_batch.shape}")
    
    print("🔥 Complete NDA Transform test completed successfully!")
    print("🎯 Ready for DVS Gesture training with full NDA support!")
    
    # Namespace 호환성 테스트
    import argparse
    namespace_config = argparse.Namespace()
    namespace_config.data_aug = argparse.Namespace()
    namespace_config.data_aug.enabled = True
    namespace_config.data_aug.safe_spatial = argparse.Namespace()
    namespace_config.data_aug.safe_spatial.horizontal_flip = 0.3
    namespace_config.data_aug.safe_spatial.prob_threshold = 0.15
    
    print("\n🧪 Testing Namespace compatibility...")
    
    try:
        namespace_transform = get_nda_transform_no_resize(namespace_config, split='train', dataset_name='dvsgesture')
        print("✅ Namespace compatibility test passed!")
    except Exception as e:
        print(f"❌ Namespace compatibility test failed: {e}")
