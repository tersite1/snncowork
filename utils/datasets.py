#!/usr/bin/env python3

import os
import struct
import numpy as np
import torch
from .augment import get_nda_transform, get_nda_transform_no_resize, get_transform
from typing import Callable, Optional, List, Tuple
from sklearn.model_selection import train_test_split
from PIL import Image
import torchvision.transforms as transforms
from torch.utils.data import Dataset
# ✅ 새로운 NDA 기반 augment 모듈 import

class DVSGestureFrameDataset(Dataset):
    """개선된 DVS Gesture 데이터셋 - NDA 기반 증강 적용"""
    
    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        validation_split: float = 0.2,
        random_seed: int = 42,
        transform: Optional[Callable] = None,
        config: Optional[dict] = None,  # ✅ 새로운 config 파라미터
        num_bins: int = 16,
        width: int = 128,
        height: int = 128,
        encoding_mode: str = "rate",
        preserve_sparsity: bool = False,
        apply_augmentation: bool = True,
        **kwargs
    ):
        self.root_dir = root_dir
        self.split = split
        self.validation_split = validation_split
        self.random_seed = random_seed
        self.num_bins = num_bins
        self.width = width
        self.height = height
        self.encoding_mode = encoding_mode
        self.preserve_sparsity = preserve_sparsity
        self.apply_augmentation = apply_augmentation
        
        # ✅ 기존 데이터 품질 필터링 파라미터 유지
        self.min_spike_ratio = 0.08
        self.max_spike_ratio = 0.22
        self.quality_check_enabled = False
        
        # ✅ NDA Transform 설정
        if transform is not None:
            # 외부에서 transform을 직접 전달한 경우
            self.transform = transform
        elif config is not None:
            # Config 기반 NDA transform 생성
            self.transform = get_nda_transform_no_resize(config, split, "dvsgesture")
        else:
            # 기본: 증강 없음
            self.transform = None
        
        # 파일 수집 및 분할
        self.file_paths, self.labels = self._collect_and_split_files()
        
        print(f"[INFO] DVS Gesture {split} split: {len(self.file_paths)} samples")
        print(f"[INFO] NDA Transform: {'Enabled' if self.transform is not None else 'Disabled'}")
    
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
        
        class_dirs = sorted(os.listdir(split_dir), key=lambda x: int(x))
        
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
            
            print(f"[INFO] DVS Gesture Class {cls_idx} ({cls_name}): {len(cls_files)} samples")
        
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
                
                # ✅ NDA가 모든 증강을 처리하므로 temporal_jitter 제거
                frames = self.events_to_frames_snn_optimized(t, x, y, p)
                
                # ✅ 기존 데이터 품질 검사 유지
                if self.quality_check_enabled:
                    spike_ratio = (frames > 0).mean()
                    if spike_ratio < self.min_spike_ratio or spike_ratio > self.max_spike_ratio:
                        new_idx = np.random.randint(0, len(self.file_paths))
                        if new_idx != idx:
                            return self.__getitem__(new_idx)
                
                frames = torch.from_numpy(frames).float()
                
                # ✅ NDA Transform 적용
                if self.transform:
                    frames = self.transform(frames)
                
                return frames, label
                
            except Exception as e:
                print(f"[WARNING] Failed to load {path} (attempt {attempt+1}): {e}")
                if attempt == max_retries - 1:
                    empty_frames = torch.zeros(self.num_bins, 2, self.height, self.width)
                    return empty_frames, label
                continue
    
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


class CIFAR10DVSDataset(Dataset):
    """CIFAR10-DVS 데이터셋 - NDA 기반 증강 적용"""
    
    # CIFAR10-DVS 클래스 이름 매핑
    CLASS_NAMES = [
        'airplane', 'automobile', 'bird', 'cat', 'deer',
        'dog', 'frog', 'horse', 'ship', 'truck'
    ]
    
    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        validation_split: float = 0.2,
        random_seed: int = 42,
        transform: Optional[Callable] = None,
        config: Optional[dict] = None,  # ✅ 새로운 config 파라미터
        num_bins: int = 16,
        width: int = 128,
        height: int = 128,
        encoding_mode: str = "rate",
        preserve_sparsity: bool = False,
        apply_augmentation: bool = True,
        **kwargs
    ):
        self.root_dir = root_dir
        self.split = split
        self.validation_split = validation_split
        self.random_seed = random_seed
        self.num_bins = num_bins
        self.width = width
        self.height = height
        self.encoding_mode = encoding_mode
        self.preserve_sparsity = preserve_sparsity
        self.apply_augmentation = apply_augmentation
        
        # 데이터 품질 필터링 파라미터
        self.min_spike_ratio = 0.05  # CIFAR10-DVS는 더 낮은 threshold
        self.max_spike_ratio = 0.25
        self.quality_check_enabled = False
        
        # ✅ NDA Transform 설정
        if transform is not None:
            # 외부에서 transform을 직접 전달한 경우
            self.transform = transform
        elif config is not None:
            # Config 기반 NDA transform 생성
            self.transform = get_nda_transform_no_resize(config, split, "cifar10_dvs")
        else:
            # 기본: 증강 없음
            self.transform = None
        
        # 파일 수집 및 분할
        self.file_paths, self.labels = self._collect_and_split_files()
        
        print(f"[INFO] CIFAR10-DVS {split} split: {len(self.file_paths)} samples")
        print(f"[INFO] Classes: {len(set(self.labels))} classes")
        print(f"[INFO] NDA Transform: {'Enabled' if self.transform is not None else 'Disabled'}")
    
    def _collect_and_split_files(self) -> Tuple[List[str], List[int]]:
        """파일 수집 및 train/validation 분할"""
        # CIFAR10-DVS는 별도의 test split이 없으므로 train에서 분할
        all_files, all_labels = self._collect_all_files()
        
        if self.split == 'train_full':
            return all_files, all_labels
        
        # Stratified split으로 클래스별 균등 분할
        train_indices, val_indices = train_test_split(
            range(len(all_files)),
            test_size=self.validation_split,
            stratify=all_labels,
            random_state=self.random_seed,
            shuffle=True
        )
        
        if self.split == 'train':
            selected_indices = train_indices
        elif self.split == 'validation' or self.split == 'test':  # test도 validation으로 처리
            selected_indices = val_indices
        else:
            raise ValueError(f"Unknown split: {self.split}")
        
        selected_files = [all_files[i] for i in selected_indices]
        selected_labels = [all_labels[i] for i in selected_indices]
        
        return selected_files, selected_labels
    
    def _collect_all_files(self) -> Tuple[List[str], List[int]]:
        """모든 CIFAR10-DVS 파일 수집"""
        file_paths = []
        labels = []
        
        # 클래스별로 파일 수집
        for cls_idx, cls_name in enumerate(self.CLASS_NAMES):
            cls_files = self._collect_class_files(cls_name, cls_idx)
            file_paths.extend(cls_files)
            labels.extend([cls_idx] * len(cls_files))
            
            print(f"[INFO] CIFAR10-DVS Class {cls_idx} ({cls_name}): {len(cls_files)} samples")
        
        return file_paths, labels
    
    def _collect_class_files(self, class_name: str, class_idx: int) -> List[str]:
        """특정 클래스의 파일들 수집"""
        cls_files = []
        
        # 방법 1: 클래스별 디렉토리가 있는 경우
        cls_dir = os.path.join(self.root_dir, class_name)
        if os.path.isdir(cls_dir):
            for fname in os.listdir(cls_dir):
                if fname.endswith(".npz"):
                    cls_files.append(os.path.join(cls_dir, fname))
        
        # 방법 2: 숫자 디렉토리가 있는 경우 (0, 1, 2, ...)
        elif os.path.isdir(os.path.join(self.root_dir, str(class_idx))):
            cls_dir = os.path.join(self.root_dir, str(class_idx))
            for fname in os.listdir(cls_dir):
                if fname.endswith(".npz"):
                    cls_files.append(os.path.join(cls_dir, fname))
        
        # 방법 3: 루트 디렉토리에서 클래스명으로 필터링
        else:
            for fname in os.listdir(self.root_dir):
                if fname.endswith(".npz") and class_name in fname.lower():
                    cls_files.append(os.path.join(self.root_dir, fname))
        
        # 파일 순서 랜덤화
        np.random.seed(self.random_seed + class_idx)
        np.random.shuffle(cls_files)
        
        return cls_files
    
    def __len__(self) -> int:
        return len(self.file_paths)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """🔧 NDA 기반으로 수정된 __getitem__ 메서드"""
        path = self.file_paths[idx]
        label = self.labels[idx]
        
        max_retries = 3
        for attempt in range(max_retries):
            try:
                # ✅ Legacy 방식: 단순하고 안전한 로딩
                evt = np.load(path)
                
                # ✅ 직접 키 접근 (복잡한 처리 제거)
                if "t" in evt and "x" in evt and "y" in evt and "p" in evt:
                    t, x, y, p = evt["t"], evt["x"], evt["y"], evt["p"]
                elif "timestamp" in evt and "x" in evt and "y" in evt and "polarity" in evt:
                    t, x, y, p = evt["timestamp"], evt["x"], evt["y"], evt["polarity"]
                else:
                    raise KeyError("Unknown data structure")
                
                # ✅ NDA가 모든 증강을 처리하므로 temporal_jitter 제거
                frames = self.events_to_frames_snn_optimized(t, x, y, p)
                frames = torch.from_numpy(frames).float()
                
                # ✅ NDA Transform 적용
                if self.transform:
                    frames = self.transform(frames)
                
                return frames, label
                
            except Exception as e:
                print(f"[WARNING] Failed to load {path} (attempt {attempt+1}): {e}")
                if attempt == max_retries - 1:
                    empty_frames = torch.zeros(self.num_bins, 2, self.height, self.width)
                    return empty_frames, label
                continue
    
    def events_to_frames_snn_optimized(self, t, x, y, p) -> np.ndarray:
        """✅ Legacy 방식: np.asarray() 사용으로 타입 오류 해결"""
        # 🔧 핵심: np.asarray()의 관대한 타입 처리 활용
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

class ImageNetDataset(Dataset):
    """ImageNet 데이터셋 - NDA 기반 증강 적용. ✅ 사전 분할 지원: validation_split=0.0 시 내부 split 비활성화"""

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        validation_split: float = 0.2,
        random_seed: int = 42,
        transform: Optional[Callable] = None,
        config: Optional[dict] = None,  # ✅ 새로운 config 파라미터
        num_bins: int = 16,  # T (시간 차원)
        width: int = 128,
        height: int = 128,
        max_samples_per_class: Optional[int] = None,
        apply_augmentation: bool = True,
        **kwargs
    ):
        self.root_dir = root_dir
        self.split = split
        self.validation_split = validation_split
        self.random_seed = random_seed
        self.T = num_bins  # 시간 차원
        self.width = width
        self.height = height
        self.max_samples_per_class = max_samples_per_class
        self.apply_augmentation = apply_augmentation and (split == 'train')

        # ✅ 올바른 ImageNet 전처리 파이프라인
        self.image_transform = transforms.Compose([
            transforms.Resize((width, height)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        # ✅ NDA Transform 설정
        if transform is not None:
            # 외부에서 transform을 직접 전달한 경우
            self.transform = transform
        elif config is not None:
            # Config 기반 NDA transform 생성
            self.transform = get_nda_transform_no_resize(config, split, "imagenet")
        else:
            # 기본: 증강 없음
            self.transform = None

        # 클래스 매핑 로드
        self.class_to_idx, self.idx_to_class = self._load_class_mapping()

        # 파일 수집 및 분할 (✅ validation_split=0.0 시 내부 split 건너뜀)
        self.file_paths, self.labels = self._collect_and_split_files()

        print(f"[INFO] ImageNet {split} split: {len(self.file_paths)} samples")
        print(f"[INFO] Classes: {len(set(self.labels))} classes")
        print(f"[INFO] Time repetition: T={self.T}")
        print(f"[INFO] RGB channels: 3 (direct usage)")
        print(f"[INFO] NDA Transform: {'Enabled' if self.transform is not None else 'Disabled'}")

    def _load_class_mapping(self) -> Tuple[dict, dict]:
        """ImageNet 클래스 디렉토리 스캔 및 매핑 생성"""
        class_dirs = sorted([d for d in os.listdir(self.root_dir) 
                           if os.path.isdir(os.path.join(self.root_dir, d)) and d.startswith('n')])
        
        if len(class_dirs) == 0:
            raise ValueError(f"No ImageNet class directories found in {self.root_dir}")
        
        class_to_idx = {cls_name: idx for idx, cls_name in enumerate(class_dirs)}
        idx_to_class = {idx: cls_name for cls_name, idx in class_to_idx.items()}
        
        print(f"[INFO] Found {len(class_dirs)} ImageNet classes")
        return class_to_idx, idx_to_class

    def _collect_and_split_files(self) -> Tuple[List[str], List[int]]:
        """파일 수집 및 train/validation 분할. ✅ validation_split=0.0 시 내부 split 비활성화"""
        all_files, all_labels = self._collect_all_files()
        
        if len(all_files) == 0:
            raise ValueError(f"No image files found in {self.root_dir}")
        
        if self.validation_split == 0.0:
            # ✅ 내부 split 비활성화: 모든 파일 사용
            print(f"[INFO] validation_split=0.0: Skipping internal split for {self.split}")
            return all_files, all_labels
        
        if self.split == 'train_full':
            return all_files, all_labels
        
        # Stratified split으로 클래스별 균등 분할
        train_indices, val_indices = train_test_split(
            range(len(all_files)),
            test_size=self.validation_split,
            stratify=all_labels,
            random_state=self.random_seed,
            shuffle=True
        )
        
        if self.split == 'train':
            selected_indices = train_indices
        elif self.split == 'validation' or self.split == 'test':
            selected_indices = val_indices
        else:
            raise ValueError(f"Unknown split: {self.split}")
        
        selected_files = [all_files[i] for i in selected_indices]
        selected_labels = [all_labels[i] for i in selected_indices]
        
        return selected_files, selected_labels

    def _collect_all_files(self) -> Tuple[List[str], List[int]]:
        """모든 ImageNet 파일 수집"""
        file_paths = []
        labels = []
        
        # 이미지 확장자
        valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.JPEG', '.JPG', '.PNG'}
        
        for class_name, class_idx in self.class_to_idx.items():
            class_dir = os.path.join(self.root_dir, class_name)
            
            if not os.path.isdir(class_dir):
                print(f"[WARNING] Class directory not found: {class_dir}")
                continue
            
            # 클래스별 파일 수집
            cls_files = []
            for fname in os.listdir(class_dir):
                if any(fname.endswith(ext) for ext in valid_extensions):
                    cls_files.append(os.path.join(class_dir, fname))
            
            if len(cls_files) == 0:
                print(f"[WARNING] No image files found in {class_dir}")
                continue
            
            # 파일 순서 랜덤화
            np.random.seed(self.random_seed + class_idx)
            np.random.shuffle(cls_files)
            
            # 클래스당 최대 샘플 수 제한
            if self.max_samples_per_class is not None:
                cls_files = cls_files[:self.max_samples_per_class]
            
            file_paths.extend(cls_files)
            labels.extend([class_idx] * len(cls_files))
            
            print(f"[INFO] ImageNet Class {class_idx:3d} ({class_name}): {len(cls_files)} samples")
        
        return file_paths, labels

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path = self.file_paths[idx]
        label = self.labels[idx]
        
        max_retries = 3
        for attempt in range(max_retries):
            try:
                # ✅ RGB 이미지 로드 및 올바른 ImageNet 정규화 적용
                image = self.load_rgb_image(path)  # [3, H, W]
                
                # ✅ 핵심: RGB 직접 사용 + 단순 시간 반복
                snn_input = image.unsqueeze(0).repeat(self.T, 1, 1, 1)  # [T, 3, H, W]
                
                # ✅ NDA Transform 적용
                if self.transform:
                    snn_input = self.transform(snn_input)
                
                return snn_input, label
                
            except Exception as e:
                print(f"[WARNING] Failed to load {path} (attempt {attempt+1}): {e}")
                if attempt == max_retries - 1:
                    # 실패 시 ImageNet 정규화된 빈 RGB 프레임 반환
                    empty_frames = torch.zeros(self.T, 3, self.height, self.width)
                    return empty_frames, label
                continue

    def load_rgb_image(self, path: str) -> torch.Tensor:
        """✅ RGB 이미지 로드 및 올바른 ImageNet 정규화 적용"""
        try:
            # PIL로 RGB 이미지 로드
            image = Image.open(path).convert('RGB')
            
            # ✅ 올바른 ImageNet 정규화 파이프라인 적용
            image_tensor = self.image_transform(image)  # [3, H, W], ImageNet 정규화됨
            
            return image_tensor
            
        except Exception as e:
            print(f"[ERROR] Failed to load image {path}: {e}")
            # 에러 시 ImageNet 정규화된 "검은색" RGB 이미지 반환
            normalized_black = torch.zeros(3, self.height, self.width)
            imagenet_mean = torch.tensor([0.485, 0.456, 0.406])
            imagenet_std = torch.tensor([0.229, 0.224, 0.225])
            
            for c in range(3):
                # ImageNet mean을 빼서 정규화된 "검은색" 생성
                normalized_black[c] = -imagenet_mean[c] / imagenet_std[c]
            
            return normalized_black



# ✅ 데이터셋 팩토리 함수 - config 파라미터 추가
def create_dataset(dataset_name: str, config: Optional[dict] = None, **kwargs):
    """데이터셋 팩토리 함수 - config 지원"""
    dataset_name = dataset_name.lower()
    
    if dataset_name in ['dvs_gesture', 'dvsgesture', 'gesture']:
        return DVSGestureFrameDataset(config=config, **kwargs)
    elif dataset_name in ['cifar10_dvs', 'cifar10dvs', 'cifar10-dvs']:
        return CIFAR10DVSDataset(config=config, **kwargs)
    elif dataset_name in ['imagenet', 'ilsvrc', 'ilsvrc2012']:
        return ImageNetDataset(config=config, **kwargs)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}. Supported: ['dvs_gesture', 'cifar10_dvs', 'imagenet']")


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


# ✅ Config 기반 데이터셋 생성 헬퍼 함수
def create_dataset_with_config(dataset_name: str, config: dict, split: str = "train", **kwargs):
    """Config 기반 데이터셋 생성 헬퍼"""
    
    # Config에서 데이터셋 관련 설정 추출
    dataset_config = config.get('dataset', {})
    
    # 기본 파라미터 설정
    dataset_kwargs = {
        'split': split,
        'config': config,  # ✅ NDA config 전달
        'apply_augmentation': True,
        **dataset_config,
        **kwargs
    }
    
    # 데이터셋 생성
    dataset = create_dataset(dataset_name, **dataset_kwargs)
    
    print(f"[INFO] Created {dataset_name} dataset with NDA config")
    return dataset


# ✅ 데이터셋 정보 유틸리티 함수
def get_dataset_info(dataset_name: str) -> dict:
    """데이터셋 정보 반환"""
    dataset_name = dataset_name.lower()
    
    if dataset_name in ['dvs_gesture', 'dvsgesture', 'gesture']:
        return {
            'name': 'DVS Gesture',
            'num_classes': 11,
            'input_size': 128,
            'channels': 2,
            'description': 'DVS Gesture Recognition Dataset'
        }
    elif dataset_name in ['cifar10_dvs', 'cifar10dvs', 'cifar10-dvs']:
        return {
            'name': 'CIFAR10-DVS',
            'num_classes': 10,
            'input_size': 128,
            'channels': 2,
            'class_names': CIFAR10DVSDataset.CLASS_NAMES,
            'description': 'CIFAR10-DVS Object Classification Dataset'
        }
    elif dataset_name in ['imagenet', 'ilsvrc', 'ilsvrc2012']:
        return {
            'name': 'ImageNet',
            'num_classes': 1000,
            'input_size': 128,
            'channels': 3,
            'normalization': 'ImageNet Standard (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])',
            'value_range': '[-2.1, +2.6]',
            'description': 'ImageNet Large Scale Visual Recognition Dataset with RGB direct usage'
        }
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def print_dataset_info(dataset_name: str):
    """데이터셋 정보 출력"""
    info = get_dataset_info(dataset_name)
    print(f"\n[DATASET INFO] {info['name']}")
    print(f" Classes: {info['num_classes']}")
    print(f" Input size: {info['input_size']}×{info['input_size']}")
    print(f" Channels: {info['channels']}")
    
    if 'class_names' in info:
        print(f" Class names: {info['class_names']}")
    if 'normalization' in info:
        print(f" Normalization: {info['normalization']}")
        print(f" Value range: {info['value_range']}")
    
    print(f" Description: {info['description']}\n")


if __name__ == "__main__":
    print("✅ NDA-Enhanced SNN Dataset Module Loaded Successfully!")
    print("✅ Supported datasets: DVS Gesture, CIFAR10-DVS, ImageNet")
    print("✅ NDA Integration: Config-based augmentation")
    print("✅ Removed: temporal_jitter (replaced by NDA)")
    print("✅ Added: config parameter for NDA control")
    print("✅ Backward compatibility: transform parameter still works")
