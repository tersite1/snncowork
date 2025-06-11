import os
import struct
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Callable, Optional, List, Tuple
from sklearn.model_selection import train_test_split

class DVSGestureFrameDataset(Dataset):
    """개선된 DVS Gesture 데이터셋 - Config 기반 증강 제어 (기본 기능 유지)"""
    
    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        validation_split: float = 0.2,
        random_seed: int = 42,
        transform: Optional[Callable] = None,
        num_bins: int = 16,
        width: int = 128,
        height: int = 128,
        encoding_mode: str = "rate",
        preserve_sparsity: bool = True,
        temporal_jitter: bool = False,  # ✅ 기존 기능 유지, config에서 제어
        apply_augmentation: bool = True,  # ✅ 추가: 전체 증강 on/off
        **kwargs
    ):
        self.root_dir = root_dir
        self.split = split
        self.validation_split = validation_split
        self.random_seed = random_seed
        self.transform = transform
        self.num_bins = num_bins
        self.width = width
        self.height = height
        self.encoding_mode = encoding_mode
        self.preserve_sparsity = preserve_sparsity
        
        # ✅ 기존 로직 유지: temporal_jitter는 훈련시만 적용
        self.temporal_jitter = temporal_jitter and (split == 'train') and apply_augmentation
        self.apply_augmentation = apply_augmentation
        
        # ✅ 기존 데이터 품질 필터링 파라미터 유지
        self.min_spike_ratio = 0.08
        self.max_spike_ratio = 0.22
        self.quality_check_enabled = True
        
        # 파일 수집 및 분할
        self.file_paths, self.labels = self._collect_and_split_files()
        
        print(f"[INFO] {split} split: {len(self.file_paths)} samples")
        print(f"[INFO] Temporal jitter: {'Enabled' if self.temporal_jitter else 'Disabled'}")
        print(f"[INFO] Apply augmentation: {'Enabled' if self.apply_augmentation else 'Disabled'}")

    def _collect_and_split_files(self) -> Tuple[List[str], List[int]]:
        """✅ 기존 Stratified split 로직 유지"""
        
        if self.split == 'test':
            return self._collect_original_split('test')
        
        train_files, train_labels = self._collect_original_split('train')
        
        if self.split == 'train_full':
            return train_files, train_labels
        
        # ✅ 기존 클래스별 균등 분할 유지
        train_indices, val_indices = train_test_split(
            range(len(train_files)),
            test_size=self.validation_split,
            stratify=train_labels,
            random_state=self.random_seed,
            shuffle=True
        )
        
        if self.split == 'train':
            selected_indices = train_indices
        elif self.split == 'validation':
            selected_indices = val_indices
        else:
            raise ValueError(f"Unknown split: {self.split}")
        
        selected_files = [train_files[i] for i in selected_indices]
        selected_labels = [train_labels[i] for i in selected_indices]
        
        return selected_files, selected_labels

    def _collect_original_split(self, split_name: str) -> Tuple[List[str], List[int]]:
        """✅ 기존 파일 수집 로직 유지"""
        split_dir = os.path.join(self.root_dir, split_name)
        file_paths = []
        labels = []
        
        class_dirs = sorted(os.listdir(split_dir))
        
        for cls_idx, cls_name in enumerate(class_dirs):
            cls_dir = os.path.join(split_dir, cls_name)
            if not os.path.isdir(cls_dir):
                continue
            
            cls_files = []
            for fname in os.listdir(cls_dir):
                if fname.endswith(".npz"):
                    cls_files.append(os.path.join(cls_dir, fname))
            
            np.random.seed(self.random_seed)
            np.random.shuffle(cls_files)
            
            file_paths.extend(cls_files)
            labels.extend([cls_idx] * len(cls_files))
            print(f"[INFO] Class {cls_idx} ({cls_name}): {len(cls_files)} samples")
        
        return file_paths, labels

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path = self.file_paths[idx]
        label = self.labels[idx]
        
        # ✅ 기존 데이터 품질 체크 로직 유지
        max_retries = 3
        for attempt in range(max_retries):
            try:
                evt = np.load(path)
                t, x, y, p = evt["t"], evt["x"], evt["y"], evt["p"]
                
                # ✅ 기존 temporal jitter 로직 유지
                if self.temporal_jitter:
                    t = self._apply_safe_temporal_jitter(t)
                
                frames = self.events_to_frames_snn_optimized(t, x, y, p)
                
                # ✅ 기존 데이터 품질 검사 유지
                if self.quality_check_enabled:
                    spike_ratio = (frames > 0).mean()
                    if spike_ratio < self.min_spike_ratio or spike_ratio > self.max_spike_ratio:
                        new_idx = np.random.randint(0, len(self.file_paths))
                        if new_idx != idx:
                            return self.__getitem__(new_idx)
                
                frames = torch.from_numpy(frames).float()
                
                if self.transform:
                    frames = self.transform(frames)
                    
                return frames, label
                
            except Exception as e:
                print(f"[WARNING] Failed to load {path} (attempt {attempt+1}): {e}")
                if attempt == max_retries - 1:
                    empty_frames = torch.zeros(self.num_bins, 2, self.height, self.width)
                    return empty_frames, label
                continue

    def _apply_safe_temporal_jitter(self, t: np.ndarray) -> np.ndarray:
        """✅ 기존 safe temporal jitter 로직 유지"""
        if len(t) <= 1:
            return t
            
        time_span = t.max() - t.min()
        jitter_std = time_span * 0.01
        
        jitter = np.random.normal(0, jitter_std, len(t))
        t_jittered = t.astype(np.float64) + jitter
        
        return np.sort(t_jittered)

    def events_to_frames_snn_optimized(self, t, x, y, p) -> np.ndarray:
        """✅ 기존 SNN 최적화 인코딩 로직 완전 유지"""
        t = np.asarray(t, dtype=np.float64)
        x = np.asarray(x, dtype=np.int32)
        y = np.asarray(y, dtype=np.int32)
        p = np.asarray(p, dtype=np.int32)
        
        frames = np.zeros((self.num_bins, 2, self.height, self.width), dtype=np.float32)
        
        if len(t) == 0:
            return frames
            
        t_min, t_max = t.min(), t.max()
        if t_max == t_min:
            bins = np.zeros(len(t), dtype=np.int32)
        else:
            t_norm = (t - t_min) / (t_max - t_min)
            t_adaptive = np.sqrt(t_norm)
            bins = np.clip((t_adaptive * self.num_bins).astype(np.int32), 0, self.num_bins-1)
            
        valid = (x >= 0) & (x < self.width) & (y >= 0) & (y < self.height)
        x_valid, y_valid, p_valid, bins_valid = x[valid], y[valid], p[valid], bins[valid]
        
        for xi, yi, pi, bi in zip(x_valid, y_valid, p_valid, bins_valid):
            channel = int(pi > 0)
            temporal_weight = 1.0 + 0.3 * (bi / self.num_bins)
            frames[bi, channel, yi, xi] += temporal_weight
            
        if self.preserve_sparsity:
            for t_bin in range(self.num_bins):
                for ch in range(2):
                    channel_data = frames[t_bin, ch]
                    max_val = channel_data.max()
                    if max_val > 0:
                        frames[t_bin, ch] = np.tanh(channel_data / max_val)
        else:
            global_max = frames.max()
            if global_max > 0:
                frames = np.tanh(frames / global_max)
                
        return frames

# ✅ 기존 호환성 함수들 유지
def create_dataset(dataset_name: str, **kwargs):
    """데이터셋 팩토리 함수"""
    if dataset_name == 'dvs_gesture':
        return DVSGestureFrameDataset(**kwargs)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

def create_snn_dataloader(dataset, batch_size=16, shuffle=True, num_workers=0, **kwargs):
    """SNN 최적화된 DataLoader"""
    from torch.utils.data import DataLoader
    
    return DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=shuffle, 
        num_workers=num_workers,
        pin_memory=False,
        drop_last=True if shuffle else False,
        persistent_workers=True if num_workers > 0 else False,
        **kwargs
    )
