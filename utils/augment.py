import torch
import random
import numpy as np
import torch.nn.functional as F
from torchvision import transforms

# ================== 기존 모든 증강 클래스 유지 ==================

class RandomHorizontalFlipTensor(object):
    """✅ 기존 클래스 완전 유지"""
    def __init__(self, p=0.5):
        self.p = p
    
    def __call__(self, x):
        if not torch.is_tensor(x):
            raise TypeError("Input must be a torch.Tensor")
        
        if x.dim() == 5:
            for i in range(x.size(0)):
                if random.random() < self.p:
                    x[i] = torch.flip(x[i], dims=[-1])
            return x
        elif x.dim() == 4:
            if random.random() < self.p:
                return torch.flip(x, dims=[-1])
            return x
        elif x.dim() == 3:
            if random.random() < self.p:
                return torch.flip(x, dims=[-1])
            return x
        else:
            raise ValueError(f"Unsupported shape: {x.shape}")

class FramewiseResize(object):
    """✅ 기존 클래스 완전 유지"""
    def __init__(self, size):
        if isinstance(size, int):
            size = (size, size)
        self.size = size
    
    def __call__(self, x):
        if not torch.is_tensor(x):
            raise TypeError("Input must be a torch.Tensor")
        
        x = x.float()
        
        if x.dim() == 5:
            B, T, C, H, W = x.shape
            x_ = x.view(B * T, C, H, W)
            x_ = F.interpolate(x_, size=self.size, mode='bilinear', align_corners=False)
            return x_.view(B, T, C, *self.size)
        elif x.dim() == 4:
            T, C, H, W = x.shape
            x_ = x.view(T * C, 1, H, W)
            x_ = F.interpolate(x_, size=self.size, mode='bilinear', align_corners=False)
            return x_.view(T, C, *self.size)
        elif x.dim() == 3:
            x_ = F.interpolate(x.unsqueeze(0), size=self.size, mode='bilinear', align_corners=False)
            return x_.squeeze(0)
        else:
            raise ValueError(f"Unsupported input shape for resize: {x.shape}")

class EventDrop(object):
    """✅ 기존 EventDrop 클래스 완전 유지"""
    def __init__(self, drop_ratio=0.15, prob=0.5):
        self.drop_ratio = drop_ratio
        self.prob = prob
    
    def __call__(self, x):
        if not torch.is_tensor(x):
            raise TypeError("Input must be a torch.Tensor")
        
        if x.dim() != 4:
            return x
        
        if random.random() > self.prob:
            return x
        
        T, C, H, W = x.shape
        
        drop_type = random.choice(['temporal', 'spatial', 'channel', 'mixed'])
        
        if drop_type == 'temporal':
            drop_len = int(T * self.drop_ratio)
            if drop_len > 0:
                start_t = torch.randint(0, max(1, T - drop_len + 1), (1,)).item()
                x[start_t:start_t+drop_len] = 0
                
        elif drop_type == 'spatial':
            drop_h = int(H * self.drop_ratio**0.5)
            drop_w = int(W * self.drop_ratio**0.5)
            if drop_h > 0 and drop_w > 0:
                start_h = torch.randint(0, max(1, H - drop_h + 1), (1,)).item()
                start_w = torch.randint(0, max(1, W - drop_w + 1), (1,)).item()
                x[:, :, start_h:start_h+drop_h, start_w:start_w+drop_w] = 0
                
        elif drop_type == 'channel':
            if C >= 2 and random.random() < 0.3:
                drop_channel = random.randint(0, C-1)
                x[:, drop_channel] = 0
                
        else:  # mixed
            if random.random() < 0.5:
                drop_len = int(T * self.drop_ratio * 0.5)
                if drop_len > 0:
                    start_t = torch.randint(0, max(1, T - drop_len + 1), (1,)).item()
                    x[start_t:start_t+drop_len] = 0
            
            drop_h = int(H * (self.drop_ratio * 0.5)**0.5)
            drop_w = int(W * (self.drop_ratio * 0.5)**0.5)
            if drop_h > 0 and drop_w > 0:
                start_h = torch.randint(0, max(1, H - drop_h + 1), (1,)).item()
                start_w = torch.randint(0, max(1, W - drop_w + 1), (1,)).item()
                x[:, :, start_h:start_h+drop_h, start_w:start_w+drop_w] = 0
        
        return x

class EventZoom(object):
    """✅ 기존 EventZoom 클래스 완전 유지"""
    def __init__(self, alpha=2.0, beta=2.0, prob=0.7):
        self.alpha = alpha
        self.beta = beta
        self.prob = prob
    
    def __call__(self, x):
        if not torch.is_tensor(x):
            raise TypeError("Input must be a torch.Tensor")
        
        if x.dim() != 4:
            return x
        
        if random.random() > self.prob:
            return x
        
        T, C, H, W = x.shape
        
        scale_start = np.random.beta(self.alpha, self.beta)
        scale_end = np.random.beta(self.alpha, self.beta)
        
        scale_start = 0.7 + scale_start * 0.6
        scale_end = 0.7 + scale_end * 0.6
        
        scales = torch.linspace(scale_start, scale_end, T)
        
        max_shift = min(W//6, H//6)
        shift_x_start = torch.randint(-max_shift, max_shift+1, (1,)).float()
        shift_x_end = torch.randint(-max_shift, max_shift+1, (1,)).float()
        shift_y_start = torch.randint(-max_shift, max_shift+1, (1,)).float()
        shift_y_end = torch.randint(-max_shift, max_shift+1, (1,)).float()
        
        shifts_x = torch.linspace(float(shift_x_start), float(shift_x_end), T)
        shifts_y = torch.linspace(float(shift_y_start), float(shift_y_end), T)
        
        rotation_start = (random.random() - 0.5) * 30
        rotation_end = (random.random() - 0.5) * 30
        rotations = torch.linspace(rotation_start, rotation_end, T)
        
        for t in range(T):
            x[t] = self._apply_transform(
                x[t], scales[t], shifts_x[t], shifts_y[t], 
                rotations[t], H, W
            )
        
        return x
    
    def _apply_transform(self, frame, scale, shift_x, shift_y, rotation, orig_h, orig_w):
        """✅ 기존 transform 로직 완전 유지"""
        C, H, W = frame.shape
        
        angle_rad = rotation * np.pi / 180
        cos_a, sin_a = np.cos(angle_rad), np.sin(angle_rad)
        
        new_h = int(H * scale)
        new_w = int(W * scale)
        
        if new_h > 0 and new_w > 0:
            scaled = F.interpolate(frame.unsqueeze(0), size=(new_h, new_w), 
                                 mode='bilinear', align_corners=False).squeeze(0)
        else:
            scaled = frame
        
        center_h, center_w = H // 2, W // 2
        
        M = torch.tensor([
            [cos_a * scale, -sin_a * scale, shift_x.item() + center_w * (1 - cos_a * scale) + center_h * sin_a * scale],
            [sin_a * scale, cos_a * scale, shift_y.item() + center_h * (1 - cos_a * scale) - center_w * sin_a * scale]
        ], dtype=torch.float32)
        
        grid = F.affine_grid(M.unsqueeze(0), (1, C, H, W), align_corners=False)
        result = F.grid_sample(frame.unsqueeze(0), grid, mode='bilinear', 
                              padding_mode='zeros', align_corners=False).squeeze(0)
        
        return result

class TemporalJitter(object):
    """✅ 기존 TemporalJitter 클래스 완전 유지"""
    def __init__(self, jitter_ratio=0.1, prob=0.4):
        self.jitter_ratio = jitter_ratio
        self.prob = prob
    
    def __call__(self, x):
        if not torch.is_tensor(x) or x.dim() != 4:
            return x
        
        if random.random() > self.prob:
            return x
        
        T, C, H, W = x.shape
        
        jitter_strength = random.uniform(0.5, 1.0) * self.jitter_ratio
        
        if T > 1:
            jittered = x.clone()
            for t in range(1, T-1):
                blend_ratio = random.uniform(0, jitter_strength)
                prev_frame = x[t-1] * blend_ratio
                curr_frame = x[t] * (1 - 2*blend_ratio)
                next_frame = x[t+1] * blend_ratio
                jittered[t] = prev_frame + curr_frame + next_frame
            
            return jittered
        
        return x

class EventMixup(object):
    """✅ 기존 EventMixup 클래스 완전 유지"""
    def __init__(self, alpha=0.4, prob=0.3):
        self.alpha = alpha
        self.prob = prob
        
    def __call__(self, x):
        if not torch.is_tensor(x) or random.random() > self.prob:
            return x
            
        if x.dim() == 4:
            T, C, H, W = x.shape
            
            noise_pattern = torch.randn_like(x) * 0.01
            lam = np.random.beta(self.alpha, self.alpha)
            
            if T > 4:
                shift = random.randint(1, T//2)
                shifted_x = torch.roll(x, shift, dims=0)
                x = lam * x + (1 - lam) * shifted_x + noise_pattern * 0.1
        
        return x

class DVSMinMaxNormalize(object):
    """✅ 기존 정규화 클래스 완전 유지"""
    def __call__(self, x):
        x = x.float()
        
        if x.dim() == 4:
            min_val = x.min()
            max_val = x.max()
        else:
            min_val = x.min()
            max_val = x.max()
        
        if (max_val - min_val) < 1e-8:
            return torch.zeros_like(x)
        
        return (x - min_val) / (max_val - min_val + 1e-6)

class AddGaussianNoise(object):
    """✅ 기존 Gaussian Noise 클래스 완전 유지"""
    def __init__(self, mean=0.0, std=0.005, p=0.3):
        self.mean = mean
        self.std = std
        self.p = p
    
    def __call__(self, x):
        if not torch.is_tensor(x):
            raise TypeError("Input must be a torch.Tensor")
        
        x = x.float()
        
        if random.random() < self.p:
            return x + torch.randn_like(x) * self.std + self.mean
        
        return x

# ================== 수정된 Transform Factory (Config 기반 제어) ==================

def get_transform(split: str = 'train', input_size: int = 128, cfg=None):
    """✅ 단일 data_aug 구조만 지원 (간단명료)"""
    
    # 필수 변환
    aug_list = [FramewiseResize((input_size, input_size))]
    
    if split == 'train' and cfg is not None:
        # ✅ 단일 구조만 지원
        data_aug = getattr(cfg, 'data_aug', {})
        
        if data_aug.get('enabled', False):
            print(f"[INFO] Data augmentation enabled")
            
            # EventZoom
            if data_aug.get('event_zoom', {}).get('enabled', False):
                event_zoom = data_aug['event_zoom']
                aug_list.append(EventZoom(
                    alpha=event_zoom.get('alpha', 2.0),
                    beta=event_zoom.get('beta', 2.0),
                    prob=event_zoom.get('prob', 0.7)
                ))
                print(f"[INFO] ✅ EventZoom: prob={event_zoom.get('prob', 0.7)}")
            
            # EventDrop  
            if data_aug.get('event_drop', {}).get('enabled', False):
                event_drop = data_aug['event_drop']
                aug_list.append(EventDrop(
                    drop_ratio=event_drop.get('drop_ratio', 0.15),
                    prob=event_drop.get('prob', 0.6)
                ))
                print(f"[INFO] ✅ EventDrop: prob={event_drop.get('prob', 0.6)}")
            
            # TemporalJitter
            if data_aug.get('temporal_jitter', {}).get('enabled', False):
                temporal_jitter = data_aug['temporal_jitter']
                aug_list.append(TemporalJitter(
                    jitter_ratio=temporal_jitter.get('jitter_ratio', 0.1),
                    prob=temporal_jitter.get('prob', 0.4)
                ))
                print(f"[INFO] ✅ TemporalJitter: prob={temporal_jitter.get('prob', 0.4)}")
            
            # HorizontalFlip
            horizontal_flip = data_aug.get('geometric', {}).get('horizontal_flip', 0)
            if horizontal_flip > 0:
                aug_list.append(RandomHorizontalFlipTensor(p=horizontal_flip))
                print(f"[INFO] ✅ HorizontalFlip: prob={horizontal_flip}")
            
            # GaussianNoise
            gaussian_noise = data_aug.get('geometric', {}).get('gaussian_noise', {})
            if gaussian_noise.get('enabled', False):
                aug_list.append(AddGaussianNoise(
                    std=gaussian_noise.get('std', 0.005),
                    p=gaussian_noise.get('prob', 0.2)
                ))
                print(f"[INFO] ✅ GaussianNoise: prob={gaussian_noise.get('prob', 0.2)}")
        else:
            print(f"[INFO] Data augmentation disabled")
    
    # 필수 정규화
    aug_list.append(DVSMinMaxNormalize())
    
    return transforms.Compose(aug_list)


# ✅ 기존 EventAug 전용 함수 유지
def get_eventaug_transform(input_size: int = 128):
    """✅ 기존 98%+ 성능 달성을 위한 최강 EventAug 파이프라인 유지"""
    return transforms.Compose([
        FramewiseResize((input_size, input_size)),
        EventZoom(alpha=3.0, beta=3.0, prob=0.8),
        EventDrop(drop_ratio=0.2, prob=0.7),
        TemporalJitter(jitter_ratio=0.15, prob=0.5),
        EventMixup(alpha=0.6, prob=0.3),
        RandomHorizontalFlipTensor(p=0.6),
        AddGaussianNoise(std=0.008, p=0.3),
        DVSMinMaxNormalize()
    ])
