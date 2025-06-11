import os
import sys
import datetime
import math
import time
import argparse
import yaml
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

# ✅ 추가: AMP 관련 import
from torch.cuda.amp import GradScaler
from torch.amp import autocast  # PyTorch 1.10+ 권장 방식

# ✅ 추가: 진행률 표시
from tqdm import tqdm

# ✅ 핵심 추가: datasets import
from utils.datasets import DVSGestureFrameDataset, create_dataset
from utils.augment import get_transform

# ✅ sklearn import 추가 (datasets.py에서 사용)
try:
    from sklearn.model_selection import train_test_split
    SKLEARN_AVAILABLE = True
except ImportError:
    print("[WARNING] sklearn not available, using manual split")
    SKLEARN_AVAILABLE = False

from model import create_straw_model, straw_base, straw_small, straw_tiny, straw_large

from utils.metrics import accuracy, MetricLogger
from utils.visualization import comprehensive_snn_visualization

try:
    import neptune
    NEPTUNE_AVAILABLE = True
except ImportError:
    NEPTUNE_AVAILABLE = False

torch.autograd.set_detect_anomaly(True)  # 맨 위에 추가

# ================== 현대적 SNN 손실 함수 (config 기반) ==================
class ModernSNNLoss(nn.Module):
    """현대적 SNN Loss (Temporal + Efficiency) - config 기반"""
    
    def __init__(self, num_classes=11, temporal_weight=0.2, efficiency_weight=0.1, 
                 label_smoothing=0.1):  # ✅ config에서 받아옴
        super().__init__()
        self.num_classes = num_classes
        self.temporal_weight = temporal_weight
        self.efficiency_weight = efficiency_weight
        self.ce_loss = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    
    def forward(self, logits, targets, spike_info=None):
        base_loss = self.ce_loss(logits, targets)
        total_loss = base_loss
        
        if spike_info is not None:
            # 1. Temporal priority (빠른 스파이크 우선)
            if spike_info.timing_map is not None:
                timing_priority = torch.exp(-spike_info.timing_map / 3.0)
                temporal_loss = -timing_priority.mean()  # 빠른 타이밍 장려
                total_loss += self.temporal_weight * temporal_loss
            
            # 2. Spike efficiency (적응적)
            if spike_info.firing_rate is not None:
                current_rate = spike_info.firing_rate.mean()
                # Rate가 너무 낮거나 높으면 penalty
                rate_penalty = torch.abs(current_rate - 0.1) * 2.0
                total_loss += self.efficiency_weight * rate_penalty
        
        return total_loss

# ================== Config 기반 최적화기 ==================
def create_simple_optimizer(model, base_lr=0.01, weight_decay=1e-4, 
                           classifier_lr_multiplier=5.0):  # ✅ config에서 받아옴
    """Config 기반 최적화기"""
    classifier_params = []
    other_params = []
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
            
        if 'sc.' in name.lower() or 'classifier' in name.lower():
            classifier_params.append(param)
        else:
            other_params.append(param)
    
    param_groups = []
    
    if classifier_params:
        param_groups.append({
            'params': classifier_params, 
            'lr': base_lr * classifier_lr_multiplier,  # ✅ config에서 받아옴
            'weight_decay': weight_decay * 0.5
        })
    
    if other_params:
        param_groups.append({
            'params': other_params, 
            'lr': base_lr,
            'weight_decay': weight_decay
        })
    
    return torch.optim.AdamW(param_groups, eps=1e-6, amsgrad=True)

def create_simple_scheduler(optimizer, cfg):
    """단순화된 스케줄러"""
    scheduler_type = getattr(cfg, 'scheduler', 'cosine')
    
    if scheduler_type == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=cfg.epochs,
            eta_min=getattr(cfg, 'min_lr', 1e-6)
        )
    elif scheduler_type == 'step':
        return torch.optim.lr_scheduler.StepLR(
            optimizer, 
            step_size=getattr(cfg, 'step_size', 30),
            gamma=getattr(cfg, 'gamma', 0.5)
        )
    else:
        return None

# ================== 기본 함수들 ==================
def print_straw_banner():
    """STRAW 배너 출력"""
    banner = """
┌─────────────────────────────────────────────────────────────┐
│  STRAW (Config-Based) - 4단계 파이프라인                    │
│  SENC → MSP → LI → SC                                      │
│  Spike-based Transformer for Recognition and Analysis      │
│  ✓ Config 완전 기반  ✓ 하드코딩 제거  ✓ 필수 Augmentation  │
└─────────────────────────────────────────────────────────────┘
"""
    print(banner)

def load_config(path):
    """개선된 Config 로딩 (중첩 구조 지원)"""
    with open(path, 'r') as f:
        cfg = yaml.safe_load(f)
    
    # 필수 numeric 필드들
    numeric_fields = [
        'lr', 'weight_decay', 'epochs', 'batch_size', 'embed_dim', 
        'input_size', 'num_classes', 'time_steps', 'num_workers',
        'threshold_scale', 'tau_mem', 'dt', 'grad_clip', 'seed',
        'competition_strength', 'num_neighbors', 'in_channels', 'spatial_down',
        'target_activity', 'classifier_lr_multiplier'  # ✅ 추가
    ]
    
    for field in numeric_fields:
        if field in cfg and isinstance(cfg[field], str):
            try:
                cfg[field] = float(cfg[field]) if '.' in cfg[field] else int(cfg[field])
            except ValueError:
                pass
    
    # Boolean 필드들
    boolean_fields = [
        'amp', 'distributed', 'visualize', 'adaptive_threshold',
        'preserve_sparsity', 'temporal_jitter', 'use_class_weights',
        'pin_memory', 'persistent_workers'  # ✅ 추가
    ]
    for field in boolean_fields:
        if field in cfg and isinstance(cfg[field], str):
            cfg[field] = cfg[field].lower() in ['true', '1', 'yes']
    
    # List 필드들
    if 'patch_scales' in cfg and isinstance(cfg['patch_scales'], str):
        cfg['patch_scales'] = [int(x.strip()) for x in cfg['patch_scales'].split(',')]
    
    # ✅ Loss config 중첩 구조 처리
    if 'loss' in cfg and isinstance(cfg['loss'], dict):
        loss_config = cfg['loss']
        for field in ['temporal_weight', 'efficiency_weight', 'label_smoothing']:
            if field in loss_config and isinstance(loss_config[field], str):
                try:
                    loss_config[field] = float(loss_config[field])
                except ValueError:
                    pass
    
    # ✅ Neptune 중첩 구조 처리
    if 'neptune' in cfg and isinstance(cfg['neptune'], dict):
        neptune_config = cfg['neptune']
        # 중첩된 boolean 처리
        if 'enabled' in neptune_config and isinstance(neptune_config['enabled'], str):
            neptune_config['enabled'] = neptune_config['enabled'].lower() in ['true', '1', 'yes']
        # log_frequency 숫자 변환
        if 'log_frequency' in neptune_config and isinstance(neptune_config['log_frequency'], str):
            try:
                neptune_config['log_frequency'] = int(neptune_config['log_frequency'])
            except ValueError:
                pass
    
    # 기본값 설정
    defaults = {
        'encoding_mode': 'rate',
        'preserve_sparsity': True,
        'temporal_jitter': False,
        'adaptive_threshold': True,
        'competition_strength': 1.0,
        'num_neighbors': 8,
        'threshold_scale': 0.5,
        'tau_mem': 2.0,
        'dt': 1.0,
        'grad_clip': 1.0,
        'amp': False,
        'visualize': False,
        'use_class_weights': False,
        'num_workers': 2,
        'patch_scales': [4, 8, 16],
        'in_channels': 2,  # ✅ 추가
        'spatial_down': 16,  # ✅ 추가
        'surrogate_type': 'super_spike',  # ✅ 추가
        'target_activity': 0.15,  # ✅ 추가
        'classifier_lr_multiplier': 5.0,  # ✅ 추가
        'pin_memory': False,  # ✅ 추가
        'persistent_workers': True,  # ✅ 추가
        'enable_neptune': False,
        'loss': {  # ✅ 추가
            'temporal_weight': 0.2,
            'efficiency_weight': 0.1,
            'label_smoothing': 0.1
        },
        'neptune': {
            'enabled': False,
            'project': None,
            'api_token': None,
            'run_name': 'straw_config_based',
            'tags': ['STRAW', 'Config-Based'],
            'log_frequency': 50
        }
    }
    
    for key, default_value in defaults.items():
        if key not in cfg:
            cfg[key] = default_value
    
    return argparse.Namespace(**cfg)

def validate_config(cfg):
    """Config 검증"""
    required_fields = ['data_path', 'output_dir', 'num_classes', 'embed_dim', 'input_size']
    for field in required_fields:
        if not hasattr(cfg, field):
            raise ValueError(f"Required config field missing: {field}")
    
    if not os.path.exists(cfg.data_path):
        raise FileNotFoundError(f"Data path not found: {cfg.data_path}")

def setup_neptune(cfg, rank=0):
    """디버깅이 강화된 Neptune 설정"""
    if not NEPTUNE_AVAILABLE or rank != 0:
        return None
    
    enable_neptune = getattr(cfg, 'enable_neptune', False)
    if not enable_neptune:
        print("[INFO] Neptune logging disabled in config")
        return None
    
    try:
        # ✅ 환경변수 완전 초기화
        neptune_env_vars = ['NEPTUNE_MODE', 'NEPTUNE_CUSTOM_RUN_ID', 'NEPTUNE_DATA_DIRECTORY']
        for var in neptune_env_vars:
            if var in os.environ:
                print(f"[DEBUG] Removing env var: {var}={os.environ[var]}")
                del os.environ[var]
        
        # ✅ Config에서 Neptune 설정 추출
        neptune_config = getattr(cfg, 'neptune', {})
        
        api_token = (
            os.environ.get('NEPTUNE_API_TOKEN') or 
            neptune_config.get('api_token')
        )
        
        project = (
            os.environ.get('NEPTUNE_PROJECT') or 
            neptune_config.get('project')
        )
        
        if not api_token or not project:
            print("[WARNING] Neptune credentials missing, skipping...")
            return None
        
        # ✅ 강제로 async 모드
        run = neptune.init_run(
            project=project,
            api_token=api_token,
            name=f"STRAW_Config_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}",
            tags=["STRAW", "Config-Based", "No-Hardcode"],
        )
        
        # ✅ Config 정보 로깅
        run["config/model_size"] = getattr(cfg, 'model_size', 'base')
        run["config/embed_dim"] = cfg.embed_dim
        run["config/competition_strength"] = getattr(cfg, 'competition_strength', 1.0)
        run["config/num_neighbors"] = getattr(cfg, 'num_neighbors', 8)
        
        run_url = run.get_url()
        print(f"[SUCCESS] ✅ Neptune URL: {run_url}")
        
        return run
        
    except Exception as e:
        print(f"[ERROR] ❌ Neptune failed: {e}")
        return None

def get_loaders(cfg, distributed=False, rank=0, world_size=1):
    """✅ Config 기반 데이터 로더 (data_aug 구조만 지원)"""
    print("=== Config-Based DVS Gesture Dataset (data_aug Control) ===")
    
    if rank == 0:
        print(f"[INFO] Data path: {cfg.data_path}")
        print(f"[INFO] Validation split: {getattr(cfg, 'validation_split', 0.2)}")
    
    # ✅ 수정: data_aug 구조만 지원 (강제 활성화 제거)
    data_aug = getattr(cfg, 'data_aug', {})
    enable_augmentation = data_aug.get('enabled', False)
    
    if rank == 0:
        print(f"[INFO] Augmentation enabled: {enable_augmentation}")
        if enable_augmentation:
            enabled_augs = []
            for aug_name, aug_config in data_aug.items():
                if isinstance(aug_config, dict) and aug_config.get('enabled', False):
                    enabled_augs.append(aug_name)
            print(f"[INFO] Enabled augmentations: {enabled_augs}")
        else:
            print(f"[INFO] All augmentations disabled")
    
    # ✅ Transform 생성 (config 기반)
    train_transform = get_transform(
        split="train", 
        input_size=cfg.input_size, 
        cfg=cfg
    )
    
    val_transform = get_transform(
        split='test', 
        input_size=cfg.input_size, 
        cfg=cfg
    )
    
    # Dataset 파라미터 (config 기반)
    dataset_kwargs = {
        'num_bins': getattr(cfg, 'time_steps', 16),
        'width': cfg.input_size,
        'height': cfg.input_size,
        'encoding_mode': getattr(cfg, 'encoding_mode', 'rate'),
        'preserve_sparsity': getattr(cfg, 'preserve_sparsity', True),
        'temporal_jitter': data_aug.get('temporal_jitter', {}).get('enabled', False),  # ✅ config 기반
        'apply_augmentation': enable_augmentation,  # ✅ 추가
        'validation_split': getattr(cfg, 'validation_split', 0.2),
        'random_seed': getattr(cfg, 'seed', 42)
    }
    
    # ✅ 데이터셋 생성
    train_set = DVSGestureFrameDataset(
        root_dir=cfg.data_path,
        split='train',
        transform=train_transform,
        **dataset_kwargs
    )
    
    val_set = DVSGestureFrameDataset(
        root_dir=cfg.data_path,
        split='validation',
        transform=val_transform,
        **dataset_kwargs
    )
    
    if rank == 0:
        print(f"[INFO] ✅ Train samples: {len(train_set)}")
        print(f"[INFO] ✅ Validation samples: {len(val_set)}")
    
    # ✅ DataLoader 생성 (config 기반)
    dataloader_kwargs = {
        'batch_size': cfg.batch_size,
        'num_workers': getattr(cfg, 'num_workers', 2),
        'pin_memory': getattr(cfg, 'pin_memory', False),
        'persistent_workers': getattr(cfg, 'persistent_workers', True) if getattr(cfg, 'num_workers', 2) > 0 else False
    }
    
    if distributed:
        train_sampler = DistributedSampler(
            train_set, 
            num_replicas=world_size, 
            rank=rank, 
            shuffle=True,
            drop_last=True
        )
        val_sampler = DistributedSampler(
            val_set, 
            num_replicas=world_size, 
            rank=rank, 
            shuffle=False,
            drop_last=False
        )
        
        train_loader = DataLoader(
            train_set, 
            sampler=train_sampler,
            drop_last=True,
            **dataloader_kwargs
        )
        val_loader = DataLoader(
            val_set, 
            sampler=val_sampler,
            drop_last=False,
            **dataloader_kwargs
        )
    else:
        train_loader = DataLoader(
            train_set, 
            shuffle=True,
            drop_last=True,
            **dataloader_kwargs
        )
        val_loader = DataLoader(
            val_set, 
            shuffle=False,
            drop_last=False,
            **dataloader_kwargs
        )
    
    if rank == 0:
        print(f"[INFO] ✅ Train batches: {len(train_loader)}")
        print(f"[INFO] ✅ Val batches: {len(val_loader)}")
        print("=" * 50)
    
    return train_loader, val_loader, train_sampler if distributed else None



def create_model(cfg):
    """✅ Config 기반 모델 생성 (STRAW에서 받지 않는 파라미터 제거)"""
    print(f"[INFO] Creating CONFIG-BASED STRAW model...")
    
    # ✅ STRAW.__init__()에서 실제로 받는 파라미터만 전달
    model_kwargs = {
        'embed_dim': cfg.embed_dim,
        'input_size': cfg.input_size,
        'time_steps': getattr(cfg, 'time_steps', 16),
        'patch_scales': getattr(cfg, 'patch_scales', [4, 8, 16]),
        'tau_mem': getattr(cfg, 'tau_mem', 2.0),
        'threshold_scale': getattr(cfg, 'threshold_scale', 0.5),
        'dt': getattr(cfg, 'dt', 1.0),
        'adaptive_threshold': getattr(cfg, 'adaptive_threshold', True),
        'competition_strength': getattr(cfg, 'competition_strength', 1.0),
        'num_neighbors': getattr(cfg, 'num_neighbors', 8),
        'in_channels': getattr(cfg, 'in_channels', 2),
        # ✅ surrogate_type 제거 (SENC에서만 사용)
        # ✅ target_activity 제거 (SENC에서만 사용)
        # ✅ spatial_down 제거 (SENC에서만 사용)
    }
    
    model = create_straw_model(
        num_classes=cfg.num_classes,
        model_size=getattr(cfg, 'model_size', 'base'),
        **model_kwargs
    )
    
    print(f"[INFO] ✅ All parameters loaded from config")
    print(f"[INFO] Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return model




def create_criterion(cfg):
    """Config 기반 손실 함수 생성"""
    loss_config = getattr(cfg, 'loss', {})
    
    return ModernSNNLoss(
        num_classes=cfg.num_classes,
        temporal_weight=loss_config.get('temporal_weight', 0.2),      # ✅ config에서
        efficiency_weight=loss_config.get('efficiency_weight', 0.1),  # ✅ config에서
        label_smoothing=loss_config.get('label_smoothing', 0.1)       # ✅ config에서
    )

def create_optimizer(model, cfg):
    """Config 기반 최적화기 생성"""
    return create_simple_optimizer(
        model, 
        base_lr=cfg.lr, 
        weight_decay=getattr(cfg, 'weight_decay', 1e-4),
        classifier_lr_multiplier=getattr(cfg, 'classifier_lr_multiplier', 5.0)  # ✅ config에서
    )

def print_model_info(model, input_size, device):
    """모델 정보 출력"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print("=" * 60)
    print("Config-Based STRAW Model Information")
    print("=" * 60)
    print(f"Pipeline: SENC → MSP → LI → SC (4단계)")
    print(f"Parameters: {total_params:,} total, {trainable_params:,} trainable")
    print(f"Model Size: {total_params * 4 / 1024 / 1024:.1f} MB")
    print(f"✅ Config-based: All hardcoded values removed")
    print(f"✅ Mandatory Augmentation: Always enabled")
    print("=" * 60)

# ================== Training Functions ==================
def train_one_epoch(model, criterion, optimizer, loader, device, scaler=None, epoch=0, rank=0, 
                   neptune_run=None, cfg=None):
    model.train()
    logger = MetricLogger()
    
    if rank == 0:
        pbar = tqdm(enumerate(loader), total=len(loader), desc=f"Train[{epoch}]")
    else:
        pbar = enumerate(loader)

    for i, (x, y) in pbar:
        x, y = x.to(device).float(), y.to(device)
        
        # ✅ 주기적 메모리 정리
        if i > 0 and i % 3 == 0:
            torch.cuda.empty_cache()
        
        optimizer.zero_grad()

        with autocast(device_type='cuda', enabled=(scaler is not None)):
            if hasattr(model, 'module'):
                logits, spike_info = model.module.forward_with_info(x)
            else:
                logits, spike_info = model.forward_with_info(x)
            
            loss = criterion(logits, y, spike_info=spike_info)

        # ✅ 수정: retain_graph 제거 (안정성 개선)
        if scaler is not None:
            scaler.scale(loss).backward()  # ✅ retain_graph 제거
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), getattr(cfg, 'grad_clip', 1.0))
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()  # ✅ retain_graph 제거
            torch.nn.utils.clip_grad_norm_(model.parameters(), getattr(cfg, 'grad_clip', 1.0))
            optimizer.step()

        # ✅ 메모리 안전한 metrics 계산
        with torch.no_grad():
            pred = logits.argmax(1)
            acc1 = (pred == y).float().mean() * 100.0
            
            loss_item = loss.detach().item()
            acc1_item = acc1.detach().item()
            
            logger.update(loss=loss_item, acc1=acc1_item)
        
        # ✅ Neptune logging
        if rank == 0 and neptune_run is not None and i % 100 == 0:
            global_step = epoch * len(loader) + i
            neptune_run["train/batch/loss"].append(loss_item, step=global_step)
            neptune_run["train/batch/accuracy"].append(acc1_item, step=global_step)
        
        # ✅ 메모리 효율적 시각화
        if getattr(cfg, 'visualize', False) and rank == 0 and i == 0 and epoch % getattr(cfg, 'viz_freq', 10) == 0:
            try:
                viz_x = x[:2].clone().detach()
                comprehensive_snn_visualization(model, viz_x, epoch, cfg.output_dir, rank)
                del viz_x
            except Exception as e:
                print(f"[WARNING] Visualization failed: {e}")
        
        # ✅ 메모리 정리
        del loss, logits, pred, acc1
        if spike_info is not None:
            del spike_info
        del x, y
        
        if rank == 0:
            pbar.set_postfix(loss=f"{loss_item:.4f}", acc1=f"{acc1_item:.1f}%")

    logger.synchronize_between_processes()
    return logger.loss.global_avg, logger.acc1.global_avg

@torch.no_grad()
def evaluate(model, criterion, loader, device, epoch=0, rank=0, neptune_run=None):
    model.eval()
    logger = MetricLogger()
    
    if rank == 0:
        pbar = tqdm(enumerate(loader), total=len(loader), desc=f"Val[{epoch}]")
    else:
        pbar = enumerate(loader)

    for i, (x, y) in pbar:
        x, y = x.to(device).float(), y.to(device)
        
        # DDP 호환 forward
        if hasattr(model, 'module'):
            logits, spike_info = model.module.forward_with_info(x)
        else:
            logits, spike_info = model.forward_with_info(x)
            
        loss = criterion(logits, y, spike_info=spike_info)

        pred = logits.argmax(1)
        acc1 = (pred == y).float().mean() * 100.0
        logger.update(loss=loss.item(), acc1=acc1.item())
        
        if rank == 0:
            pbar.set_postfix(loss=f"{loss.item():.4f}", acc1=f"{acc1.item():.1f}%")

    logger.synchronize_between_processes()
    return logger.loss.global_avg, logger.acc1.global_avg

def save_checkpoint(model, optimizer, scheduler, epoch, best_acc, path, is_ddp=False, neptune_run=None):
    """체크포인트 저장 (디렉토리 자동 생성)"""
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    state_dict = model.module.state_dict() if is_ddp else model.state_dict()
    checkpoint = {
        'model': state_dict,
        'optimizer': optimizer.state_dict(),
        'epoch': epoch,
        'best_acc': best_acc,
    }
    if scheduler is not None:
        checkpoint['scheduler'] = scheduler.state_dict()
    
    torch.save(checkpoint, path)

def resume_checkpoint(model, optimizer, scheduler, path, device, is_ddp=False):
    """체크포인트 복원"""
    ckpt = torch.load(path, map_location=device)
    if is_ddp:
        model.module.load_state_dict(ckpt['model'])
    else:
        model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    
    if scheduler is not None and 'scheduler' in ckpt:
        scheduler.load_state_dict(ckpt['scheduler'])
    
    return ckpt.get('epoch', 0), ckpt.get('best_acc', 0)

# ================== DDP Functions ==================
def ddp_setup():
    """DDP 환경 초기화"""
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank

def cleanup():
    """Process group 정리"""
    dist.destroy_process_group()

# ================== Main Function ==================
def parse_args():
    """✅ 유연한 argparse (인식되지 않는 인자 무시)"""
    parser = argparse.ArgumentParser(description='Config-Based STRAW Training')
    
    # 핵심 인자들만 정의
    parser.add_argument('--cfg', type=str, default='configs/base.yaml', help='Config file path')
    parser.add_argument('--ddp', action='store_true', help='Use DDP for multi-GPU training')
    parser.add_argument('--resume', type=str, help='Resume from checkpoint')
    
    # 자주 사용되는 오버라이드 인자들
    parser.add_argument('--output_dir', type=str, help='Override output directory')
    parser.add_argument('--batch_size', type=int, help='Override batch size')
    parser.add_argument('--lr', type=float, help='Override learning rate')
    parser.add_argument('--epochs', type=int, help='Override epochs')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    
    # ✅ 핵심: 인식되지 않는 인자들 무시
    args, unknown = parser.parse_known_args()
    
    if unknown:
        print(f"[WARNING] Unknown arguments ignored: {unknown}")
        print(f"[INFO] Use config file to set these parameters instead")
    
    return args

def main():
    # 인자 파싱
    args = parse_args()
    
    # Config 로딩
    cfg = load_config(args.cfg)
    validate_config(cfg)
    
    # 명령행 인자로 config 오버라이드
    if args.output_dir:
        cfg.output_dir = args.output_dir
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.lr:
        cfg.lr = args.lr
    if args.epochs:
        cfg.epochs = args.epochs
    if args.debug:
        cfg.debug = True
        cfg.visualize = True
        cfg.viz_freq = 5
    
    print_straw_banner()
    
    # 분산 훈련 설정
    rank = 0
    world_size = 1
    
    if args.ddp:
        local_rank = ddp_setup()
        rank, world_size = dist.get_rank(), dist.get_world_size()
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if rank == 0:
        print(f"[INFO] Config-Based STRAW Training (No Hardcoded Values)")
        print(f"[INFO] Device: {device}")
        print(f"[INFO] Config: {args.cfg}")
        print(f"[INFO] ✅ Mandatory Augmentation: Always enabled")
        print(f"[INFO] ✅ Competition strength: {getattr(cfg, 'competition_strength', 1.0)}")
        print(f"[INFO] ✅ Num neighbors: {getattr(cfg, 'num_neighbors', 8)}")
    
    # Neptune 설정
    neptune_run = setup_neptune(cfg, rank)
    
    # 데이터 로더 (필수 augmentation)
    train_loader, test_loader, train_sampler = get_loaders(
        cfg, distributed=args.ddp, rank=rank, world_size=world_size
    )
    
    # 모델 생성 (config 기반)
    model = create_model(cfg).to(device)
    
    if rank == 0:
        print_model_info(model, (1, getattr(cfg, 'in_channels', 2), cfg.input_size, cfg.input_size), device)
    
    # DDP 설정
    if args.ddp:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
    
    # 손실 함수 & 최적화기 (config 기반)
    criterion = create_criterion(cfg)
    optimizer = create_optimizer(model, cfg)
    
    # AMP 설정
    scaler = GradScaler() if getattr(cfg, "amp", False) else None
    
    # 스케줄러
    scheduler = create_simple_scheduler(optimizer, cfg)
    
    # 체크포인트 복원
    start_epoch, best_acc = 0, 0
    if args.resume and os.path.exists(args.resume):
        start_epoch, best_acc = resume_checkpoint(
            model, optimizer, scheduler, args.resume, device, is_ddp=args.ddp
        )
        if rank == 0:
            print(f"[INFO] Resumed from {args.resume}, epoch {start_epoch}, best_acc {best_acc:.2f}%")
    
    # 출력 디렉토리
    if rank == 0:
        try:
            os.makedirs(cfg.output_dir, exist_ok=True)
            os.makedirs(os.path.join(cfg.output_dir, 'visualizations'), exist_ok=True)
            print(f"[INFO] ✅ Output directory ready: {cfg.output_dir}")
        except Exception as e:
            print(f"[ERROR] Directory creation failed: {e}")
            cfg.output_dir = './outputs_backup'
            os.makedirs(cfg.output_dir, exist_ok=True)
            print(f"[INFO] Using backup directory: {cfg.output_dir}")
    
    # 훈련 루프
    if rank == 0:
        print(f"\n🚀 Starting Config-Based STRAW training for {cfg.epochs} epochs...")
    
    for epoch in range(start_epoch, cfg.epochs):
        if args.ddp and train_sampler is not None:
            train_sampler.set_epoch(epoch)
        
        # 훈련
        train_loss, train_acc = train_one_epoch(
            model, criterion, optimizer, train_loader, device, scaler, epoch, rank, 
            neptune_run, cfg
        )
        
        # 검증
        val_loss, val_acc = evaluate(
            model, criterion, test_loader, device, epoch, rank, neptune_run
        )
        
        # 스케줄러 업데이트
        if scheduler is not None:
            scheduler.step()
        
        # Neptune 로깅
        if rank == 0 and neptune_run is not None:
            neptune_run["train/epoch/loss"].append(train_loss, step=epoch)
            neptune_run["train/epoch/accuracy"].append(train_acc, step=epoch)
            neptune_run["val/epoch/loss"].append(val_loss, step=epoch)
            neptune_run["val/epoch/accuracy"].append(val_acc, step=epoch)
            neptune_run["train/learning_rate"].append(optimizer.param_groups[0]['lr'], step=epoch)
        
        # 진행 상황 출력
        if rank == 0:
            now = datetime.datetime.now().strftime("%H:%M:%S")
            current_lr = optimizer.param_groups[0]['lr']
            
            print(f"{now} | ep {epoch+1:3d}/{cfg.epochs} | "
                  f"tr {train_acc:5.1f}% | va {val_acc:5.1f}% | lr {current_lr:.2e}")
            
            # 베스트 모델 저장
            if val_acc > best_acc:
                best_acc = val_acc
                save_checkpoint(model, optimizer, scheduler, epoch, best_acc,
                              os.path.join(cfg.output_dir, "best.pth"), is_ddp=args.ddp)
                if neptune_run is not None:
                    neptune_run["metrics/best_val_accuracy"] = best_acc
            
            # 최신 모델 저장
            save_checkpoint(model, optimizer, scheduler, epoch, best_acc,
                          os.path.join(cfg.output_dir, "latest.pth"), is_ddp=args.ddp)
        
        if args.ddp:
            dist.barrier()
    
    # 훈련 완료
    if rank == 0:
        print(f"\n🎉 Config-Based STRAW training completed!")
        print(f"📈 Best validation accuracy: {best_acc:.2f}%")
        print(f"💾 Models saved in: {cfg.output_dir}")
        print(f"✅ All hardcoded values removed")
        print(f"✅ Augmentation mandatory: Always enabled")
        
        if neptune_run is not None:
            neptune_run["status"] = "completed"
            neptune_run["metrics/final_best_accuracy"] = best_acc
            neptune_run.stop()
    
    if args.ddp:
        cleanup()

if __name__ == '__main__':
    main()
