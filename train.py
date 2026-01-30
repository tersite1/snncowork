import os
import sys
import datetime
import math
import time
import argparse
import yaml
from pathlib import Path


# ✅ Matplotlib 백엔드 설정 (가장 먼저!)
import matplotlib
matplotlib.use('Agg')  # GUI 없는 백엔드 강제 설정
import matplotlib.pyplot as plt
plt.ioff()  # 인터랙티브 모드 비활성화


# ✅ WandB 연동
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("[WARNING] wandb not available. Install with: pip install wandb")


import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
# SpikingJelly functional 추가
try:
    from spikingjelly.activation_based import functional
    SPIKINGJELLY_FUNCTIONAL_AVAILABLE = True
except ImportError:
    try:
        from spikingjelly.clock_driven import functional
        SPIKINGJELLY_FUNCTIONAL_AVAILABLE = True
    except ImportError:
        SPIKINGJELLY_FUNCTIONAL_AVAILABLE = False
        print("[WARNING] SpikingJelly functional not available")


# ✅ AMP 수정 (경고 해결)
from torch.cuda.amp import GradScaler, autocast
# Progress bar
from tqdm import tqdm


# Data & augmentation
from utils.datasets import DVSGestureFrameDataset, CIFAR10DVSDataset
from utils.augment import get_transform


# sklearn (optional)
try:
    from sklearn.model_selection import train_test_split
    SKLEARN_AVAILABLE = True
except ImportError:
    print("[WARNING] sklearn not available, falling back to manual split")
    SKLEARN_AVAILABLE = False


# Model
from model import (
    create_straw_model,
    straw_tiny,
    straw_small,
    straw_base,
    straw_large,
    print_model_summary,
)

# SimpleSPARTA (optional)
try:
    from model import create_simple_sparta, SimpleSPARTA
    SIMPLE_SPARTA_AVAILABLE = True
except ImportError:
    SIMPLE_SPARTA_AVAILABLE = False
    print("[WARNING] SimpleSPARTA not available")

# SPARTAFormer (optional)
try:
    from model import create_sparta_former, SPARTAFormer
    SPARTA_FORMER_AVAILABLE = True
except ImportError:
    SPARTA_FORMER_AVAILABLE = False
    print("[WARNING] SPARTAFormer not available")


# Utils
from utils.metrics import accuracy, MetricLogger
from utils.visualization import comprehensive_snn_visualization


# Error detection
torch.autograd.set_detect_anomaly(True)


# -----------------------------------------------------------------
#                    DISTRIBUTED SETUP
# -----------------------------------------------------------------


def setup_distributed():
    """분산 환경 초기화"""
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend='nccl', init_method='env://')
        
        return True, rank, world_size, local_rank
    else:
        return False, 0, 1, 0


def cleanup_distributed():
    """분산 환경 정리"""
    if dist.is_initialized():
        dist.destroy_process_group()


# -----------------------------------------------------------------
#                       WANDB SETUP
# -----------------------------------------------------------------


def init_wandb(cfg, rank=0):
    """WandB 초기화"""
    if not WANDB_AVAILABLE:
        print("[WARNING] wandb not available, skipping initialization")
        return None

    if rank != 0:
        return None  # Only rank 0 initializes wandb

    # Config에서 wandb 설정 읽기
    wandb_enabled = getattr(cfg, 'enable_wandb', False)
    if hasattr(cfg, 'wandb'):
        wandb_cfg = cfg.wandb
        wandb_enabled = getattr(wandb_cfg, 'enabled', wandb_enabled)
    else:
        wandb_cfg = None

    if not wandb_enabled:
        print("[INFO] wandb disabled in config")
        return None

    # WandB 프로젝트 설정
    project = getattr(wandb_cfg, 'project', 'sparta-former') if wandb_cfg else 'sparta-former'
    run_name = getattr(wandb_cfg, 'run_name', None) if wandb_cfg else None
    tags = getattr(wandb_cfg, 'tags', []) if wandb_cfg else []

    # 자동 run_name 생성
    if run_name is None:
        model_type = getattr(cfg, 'model_type', 'straw')
        dataset = getattr(cfg, 'dataset_name', 'dvs_gesture')
        attention_mode = 'unknown'
        if hasattr(cfg, 'temporal_attention'):
            attention_mode = getattr(cfg.temporal_attention, 'attention_mode', 'gating')
        run_name = f"{model_type}_{dataset}_{attention_mode}"

    # Config를 dict로 변환
    config_dict = {}
    for key in dir(cfg):
        if not key.startswith('_'):
            val = getattr(cfg, key)
            if isinstance(val, (int, float, str, bool, list, dict)):
                config_dict[key] = val
            elif hasattr(val, '__dict__'):
                # Nested config
                nested_dict = {}
                for k in dir(val):
                    if not k.startswith('_'):
                        v = getattr(val, k)
                        if isinstance(v, (int, float, str, bool, list, dict)):
                            nested_dict[k] = v
                config_dict[key] = nested_dict

    # WandB 초기화
    run = wandb.init(
        project=project,
        name=run_name,
        tags=tags,
        config=config_dict,
        reinit=True,
    )

    print(f"[INFO] WandB initialized: {project}/{run_name}")
    print(f"[INFO] WandB run URL: {run.url}")

    return run


def log_temporal_weights(model, step, prefix="train"):
    """모델의 temporal weights (α, β, γ) 로깅"""
    if not WANDB_AVAILABLE or wandb.run is None:
        return

    # SPARTAFormer의 temporal weights 추출
    if hasattr(model, 'module'):
        model = model.module

    if hasattr(model, 'get_temporal_weights'):
        weights = model.get_temporal_weights()
        for block_name, block_weights in weights.items():
            wandb.log({
                f"{prefix}/temporal_weights/{block_name}/alpha": block_weights['alpha'],
                f"{prefix}/temporal_weights/{block_name}/beta": block_weights['beta'],
                f"{prefix}/temporal_weights/{block_name}/gamma": block_weights['gamma'],
            }, step=step)


def log_interval_variance(interval_variances, step, prefix="val"):
    """Interval variance 로깅"""
    if not WANDB_AVAILABLE or wandb.run is None:
        return

    if not interval_variances:
        return

    # 평균 interval variance
    avg_var = sum(interval_variances) / len(interval_variances)
    wandb.log({
        f"{prefix}/interval_variance_mean": avg_var,
        f"{prefix}/interval_variance_max": max(interval_variances),
        f"{prefix}/interval_variance_min": min(interval_variances),
    }, step=step)

    # 타임스텝별 variance 로깅
    for t, var in enumerate(interval_variances):
        wandb.log({
            f"{prefix}/interval_variance/timestep_{t}": var,
        }, step=step)


# -----------------------------------------------------------------
#                       LOSS FUNCTION
# -----------------------------------------------------------------


import torch
import torch.nn as nn
import torch.nn.functional as F


class ModernSNNLoss(nn.Module):
    """
    CE  +  timing  +  efficiency
    -  ramp_epochs 동안 tw/ew 를 0 → target 으로 선형 증가
    """
    def __init__(
        self,
        *,
        num_classes      : int = 100,
        target_fr        : float = 0.10,
        temporal_weight  : float = 0.20,   # ★ 목표값
        efficiency_weight: float = 0.10,   # ★ 목표값
        ramp_epochs      : int   = 30,     # ★ 0~29 epoch 동안 선형 상승
        label_smoothing  : float = 0.1
    ):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing, ignore_index=-100)  # ✅ 무효 레이블 무시


        self.tw_target = float(temporal_weight)
        self.ew_target = float(efficiency_weight)
        self.ramp_epochs = int(ramp_epochs)
        self.target_fr = float(target_fr)


    # ----------------------------------------------------------
    def _scale(self, epoch: int | None) -> tuple[float, float]:
        """epoch 에 따라 (tw, ew) 스케일링 계수 반환"""
        if epoch is None or epoch >= self.ramp_epochs:
            return self.tw_target, self.ew_target
        ratio = epoch / max(1, self.ramp_epochs)           # 0 → 1
        return self.tw_target * ratio, self.ew_target * ratio
    # ----------------------------------------------------------
    def forward(self, logits, targets, *, spike_info=None, epoch: int | None = None):
        loss = self.ce(logits, targets)


        if spike_info is None:
            return loss


        tw, ew = self._scale(epoch)


        # ---------- timing penalty ---------------------------------
        if tw > 0 and getattr(spike_info, "timing_map", None) is not None:
            timing = spike_info.timing_map.float()
            timing_norm = (timing - timing.min()) / (timing.max() - timing.min() + 1e-6)
            loss += tw * timing_norm.mean()


        # ---------- efficiency penalty -----------------------------
        if ew > 0 and getattr(spike_info, "firing_rate", None) is not None:
            fr_mean = spike_info.firing_rate.float().mean()
            loss += ew * torch.abs(fr_mean - self.target_fr)


        return loss




# ✅ CrossEntropy Wrapper (spike_info 무시하도록)
class CrossEntropyLossWrapper(nn.Module):
    """CrossEntropyLoss wrapper that ignores spike_info for consistency"""
    
    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing, ignore_index=-100)  # ✅ 무효 레이블 무시
    
    def forward(self, logits, targets, *, spike_info=None):
        # spike_info는 무시하고 기본 CrossEntropy만 사용
        return self.ce(logits, targets)


# -----------------------------------------------------------------
#                       OPTIMISER / SCHEDULER
# -----------------------------------------------------------------


def create_simple_optimizer(
    model: nn.Module,
    *,
    base_lr: float = 1e-3,
    weight_decay: float = 1e-4,
    classifier_lr_mult: float = 5.0,
):
    """Classifier gets higher LR."""
    cls_params, other_params = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (cls_params if ("sc." in n.lower() or "classifier" in n.lower()) 
         else other_params).append(p)


    param_groups = [
        {"params": cls_params, "lr": base_lr * classifier_lr_mult, "weight_decay": weight_decay * 0.5},
        {"params": other_params, "lr": base_lr, "weight_decay": weight_decay},
    ]
    return torch.optim.AdamW(param_groups, eps=1e-6, amsgrad=True)


from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR


def create_simple_scheduler(optimizer, cfg):
    # ① warm-up 스케줄러
    warmup_epochs = getattr(cfg, "warmup_epochs", 0)
    if warmup_epochs > 0:
        warmup_lr = LinearLR(
            optimizer,
            start_factor=1.0 / getattr(cfg, "warmup_div_factor", 25),  # 1/25 → 4% of lr
            end_factor=1.0,  # lr 자체까지 선형 상승
            total_iters=warmup_epochs,
        )
    else:
        warmup_lr = None


    # ② cosine 스케줄러 (main)
    cosine_lr = CosineAnnealingLR(
        optimizer,
        T_max=cfg.epochs - warmup_epochs,
        eta_min=getattr(cfg, "min_lr", 1e-6),
    )
    
    # ③ 둘을 이어 붙이기
    if warmup_lr:
        return SequentialLR(
            optimizer,
            schedulers=[warmup_lr, cosine_lr],
            milestones=[warmup_epochs]   # epoch 기준 분기점
        )
    else:
        return cosine_lr



# -----------------------------------------------------------------
#                       CONFIG IO
# -----------------------------------------------------------------


def load_config(path: str):
    """안전한 config 로딩"""
    with open(path, "r") as f:
        raw = yaml.safe_load(f)


    def _to_num(v):
        if isinstance(v, str):
            try:
                return float(v) if "." in v else int(v)
            except ValueError:
                return v
        return v


    # Type casting
    num_keys = {
        "lr", "weight_decay", "epochs", "batch_size", "embed_dim", "input_size",
        "num_classes", "time_steps", "threshold_scale", "tau_mem", "dt",
        "competition_strength", "num_neighbors", "classifier_lr_multiplier",
        "grad_clip", "step_size", "gamma", "min_lr"
    }
    bool_keys = {
        "amp", "distributed", "visualize", "adaptive_threshold", "preserve_sparsity",
        "temporal_jitter", "pin_memory", "persistent_workers"
    }


    for k, v in raw.items():
        if k in num_keys:
            raw[k] = _to_num(v)
        if k in bool_keys and isinstance(v, str):
            raw[k] = v.lower() in {"true", "1", "yes"}
        if k == "patch_scales" and isinstance(v, str):
            raw[k] = [int(x) for x in v.split(",")]


    # 안전한 기본값 설정
    defaults = {
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "epochs": 120,
        "batch_size": 64,
        "amp": False,
        "adaptive_threshold": True,
        "competition_strength": 1.0,
        "num_neighbors": 8,
        "patch_scales": [4, 8, 16],
        "classifier_lr_multiplier": 5.0,
        "grad_clip": 1.0,
        "scheduler": "cosine",
        "min_lr": 1e-6,
        "surrogate_type": "super_spike",
        "target_activity": 0.15,
        "dropout": 0.2,
        "in_channels": 2,
        "model_size": "base",
        "model_type": "straw",  # "straw" or "simple_sparta"
        "num_workers": 2,
        "pin_memory": False,
        "persistent_workers": True,
        "validation_split": 0.2,
        "loss_type": "crossentropy",  # ✅ 기본값 추가: "crossentropy" 또는 "modernsnn"
    }
    
    for k, v in defaults.items():
        raw.setdefault(k, v)


    return argparse.Namespace(**raw)


# -----------------------------------------------------------------
#                       DATALOADER
# -----------------------------------------------------------------
def build_loaders(cfg, *, distributed=False, rank=0, world_size=1):
    """
    분산 학습까지 지원하는 DataLoader 빌더.
    ✅ CIFAR-10/100 지원 추가
    """
    # ────────────────────── 공통 설정 ──────────────────────
    data_aug = getattr(cfg, "data_aug", {})
    aug_on = data_aug.get("enabled", True)
    tr_tf = get_transform("train", cfg.input_size, cfg)
    te_tf = get_transform("test", cfg.input_size, cfg)


    # Data-set 생성 시 공통으로 들어갈 kwargs
    ds_kw_base = dict(
        num_bins=cfg.time_steps,
        width=cfg.input_size,
        height=cfg.input_size,
        encoding_mode="rate",
        preserve_sparsity=getattr(cfg, "preserve_sparsity", True),
        validation_split=cfg.validation_split,
    )


    # train / val 각각에 넘길 kwargs (augmentation ON / OFF)
    ds_kw_train = dict(ds_kw_base, augmentation=aug_on)
    ds_kw_val = dict(ds_kw_base, augmentation=False)


    # ────────────────────── 데이터셋 선택 ──────────────────────
    dataset_name = getattr(cfg, "dataset", "dvsgesture").lower()
    
    if dataset_name == "cifar10_dvs":
        # CIFAR10-DVS (이미 디렉토리별 split)
        from utils.datasets import CIFAR10DVSDataset
        tr_set = CIFAR10DVSDataset(
            root_dir=os.path.join(cfg.data_path, "train"),
            split="train_full",
            transform=tr_tf,
            **ds_kw_train,
        )
        te_set = CIFAR10DVSDataset(
            root_dir=os.path.join(cfg.data_path, "val"),
            split="train_full",
            transform=te_tf,
            **ds_kw_val,
        )
    elif dataset_name in ["imagenet", "ilsvrc", "ilsvrc2012"]:
        # ImageNet
        from utils.datasets import ImageNetDataset
        tr_set = ImageNetDataset(
            root_dir=cfg.data_path,
            split="train",
            transform=tr_tf,
            **ds_kw_train,
        )
        te_set = ImageNetDataset(
            root_dir=cfg.data_path,
            split="validation",
            transform=te_tf,
            **ds_kw_val,
        )
    elif dataset_name in ["cifar10", "cifar-10"]:  # ✅ 새로운 CIFAR-10
        from utils.datasets import CIFAR10Dataset
        tr_set = CIFAR10Dataset(
            root_dir=cfg.data_path,
            split="train",
            transform=tr_tf,
            config=cfg,  # ✅ config 전달
            **ds_kw_train,
        )
        te_set = CIFAR10Dataset(
            root_dir=cfg.data_path,
            split="validation",
            transform=te_tf,
            config=cfg,  # ✅ config 전달
            **ds_kw_val,
        )
    elif dataset_name in ["cifar100", "cifar-100"]:  # ✅ 새로운 CIFAR-100
        from utils.datasets import CIFAR100Dataset
        tr_set = CIFAR100Dataset(
            root_dir=cfg.data_path,
            split="train",
            transform=tr_tf,
            config=cfg,  # ✅ config 전달
            **ds_kw_train,
        )
        te_set = CIFAR100Dataset(
            root_dir=cfg.data_path,
            split="validation",
            transform=te_tf,
            config=cfg,  # ✅ config 전달
            **ds_kw_val,
        )
    else:  # ───────── 기본: DVS-Gesture ─────────
        from utils.datasets import DVSGestureFrameDataset
        tr_set = DVSGestureFrameDataset(
            cfg.data_path,
            split="train",
            transform=tr_tf,
            **ds_kw_train,
        )
        te_set = DVSGestureFrameDataset(
            cfg.data_path,
            split="validation",
            transform=te_tf,
            **ds_kw_val,
        )


    # ────────────────────── DataLoader ──────────────────────
    dl_kw = dict(
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        persistent_workers=cfg.persistent_workers,
    )


    if distributed:
        tr_samp = DistributedSampler(tr_set, num_replicas=world_size,
                                     rank=rank, shuffle=True, drop_last=True)
        te_samp = DistributedSampler(te_set, num_replicas=world_size,
                                     rank=rank, shuffle=False, drop_last=False)
        tr_loader = DataLoader(tr_set, sampler=tr_samp, drop_last=True, **dl_kw)
        te_loader = DataLoader(te_set, sampler=te_samp, drop_last=False, **dl_kw)
    else:
        tr_loader = DataLoader(tr_set, shuffle=True, drop_last=True, **dl_kw)
        te_loader = DataLoader(te_set, shuffle=False, drop_last=False, **dl_kw)
        tr_samp = None


    # ────────────────────── 로그 출력 (rank 0) ──────────────────────
    if rank == 0:
        print(f"[INFO] Using dataset : {dataset_name}")
        print(f"[INFO] train / val batches : {len(tr_loader)} / {len(te_loader)}"
              f" (train-aug={'ON' if aug_on else 'OFF'})")


    return tr_loader, te_loader, tr_samp






# -----------------------------------------------------------------
#                       MODEL BUILDING
# -----------------------------------------------------------------
def build_model_ddp(cfg, device, rank, world_size, debug=False):
    """DDP 지원 모델 생성 - model_type에 따라 STRAW 또는 SimpleSPARTA 선택"""

    print("=" * 80)
    print("[DEBUG] build_model_ddp 함수 시작")
    print(f"[DEBUG] debug 매개변수: {debug}")
    print(f"[DEBUG] cfg 타입: {type(cfg)}")
    if hasattr(cfg, '__dict__'):
        print(f"[DEBUG] cfg 속성들: {list(cfg.__dict__.keys())}")
        if hasattr(cfg, 'num_classes'):
            print(f"[DEBUG] cfg.num_classes: {cfg.num_classes}")
    print("=" * 80)

    # model_type 확인 (기본값: straw)
    model_type = getattr(cfg, 'model_type', 'straw').lower()
    print(f"[INFO] Model type: {model_type}")

    if model_type == 'simple_sparta':
        # SimpleSPARTA 모델 사용
        if not SIMPLE_SPARTA_AVAILABLE:
            raise ImportError("SimpleSPARTA is not available. Check model imports.")

        print("[INFO] Building SimpleSPARTA model...")
        model = create_simple_sparta(
            cfg=cfg,
            debug=debug,
        ).to(device)
    elif model_type == 'sparta_former':
        # SPARTAFormer 모델 사용 (Spikformer + Temporal Bias)
        if not SPARTA_FORMER_AVAILABLE:
            raise ImportError("SPARTAFormer is not available. Check model imports.")

        print("[INFO] Building SPARTAFormer model...")
        model = create_sparta_former(
            cfg=cfg,
        ).to(device)
    else:
        # 기존 STRAW 모델 사용 (기본값)
        print("[INFO] Building STRAW model...")
        model = create_straw_model(
            cfg=cfg,
            debug=debug,
        ).to(device)

    # DDP 래핑
    if world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[rank],
            output_device=rank,
            find_unused_parameters=True
        )

    return model




def build_criterion(cfg):
    """✅ Config에 따라 Loss Function 선택"""
    loss_cfg = getattr(cfg, 'loss', {})
    loss_type = getattr(cfg, 'loss_type', 'modernsnn').lower()
    
    if loss_type == 'crossentropy':
        # CrossEntropy Loss 사용
        label_smoothing = loss_cfg.get("label_smoothing", 0.1)
        print(f"[INFO] Using CrossEntropy Loss (label_smoothing={label_smoothing})")
        return CrossEntropyLossWrapper(label_smoothing=label_smoothing)
    
    elif loss_type == 'modernsnn':
        # ModernSNN Loss 사용 (기존)
        print(f"[INFO] Using ModernSNN Loss")
        return ModernSNNLoss(
            num_classes=cfg.num_classes,
            temporal_weight=loss_cfg.get("temporal_weight", 0.2),
            efficiency_weight=loss_cfg.get("efficiency_weight", 0.1),
            label_smoothing=loss_cfg.get("label_smoothing", 0.1),
        )
    
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}. Use 'crossentropy' or 'modernsnn'")


# -----------------------------------------------------------------
#                       TRAIN / EVAL LOOPS
# -----------------------------------------------------------------
def train_one_epoch(
    model, criterion, optim, loader, device, scaler, epoch, rank, cfg
):
    print("START TRAINING!!")
    model.train()
    logger = MetricLogger()
    pbar = tqdm(loader, desc=f"Train[{epoch}]", disable=rank != 0)
    for i, (x, y) in enumerate(pbar):
        # ✅ 추가: 레이블 범위 체크 (무효 레이블 감지)
        min_label = y.min().item()
        max_label = y.max().item()
        if min_label < 0 or max_label >= cfg.num_classes:
            print(f"[ERROR] Invalid labels detected in batch {i+1}: min={min_label}, max={max_label} (expected 0 to {cfg.num_classes-1})")
            print(f"[DEBUG] Invalid label values: {y[y < 0 or y >= cfg.num_classes]}")  # 무효 레이블 출력
            # 무효 레이블을 -100으로 변경 (무시)
            y[y < 0 or y >= cfg.num_classes] = -100
            print(f"[WARNING] Replaced invalid labels with -100 (ignore_index)")

        x, y = x.to(device, non_blocking=True).float(), y.to(device, non_blocking=True)
        # ✅ Label 분포 분석 (첫 5배치만)
        if i < 5 and rank == 0:
            with torch.no_grad():
                unique_labels, label_counts = torch.unique(y, return_counts=True)
                print(f"\n[TRAIN_LABEL_ANALYSIS] Epoch {epoch}, Batch {i+1}")
                print(f" Batch Size: {y.size(0)}")
                print(f" Label Distribution:")
                for label, count in zip(unique_labels.cpu().numpy(), label_counts.cpu().numpy()):
                    percentage = count / y.size(0) * 100
                    print(f" Class {label}: {count}/{y.size(0)} samples ({percentage:.1f}%)")
        optim.zero_grad()
        # ✅ AMP 수정
        with autocast(enabled=scaler is not None):
            if hasattr(model, "module"):
                logits, sp_info = model.module.forward_with_info(x)
            else:
                logits, sp_info = model.forward_with_info(x)
            # ✅ Loss Function 사용 (spike_info 포함)
            loss = criterion(logits, y, spike_info=sp_info)
        if scaler is not None:
            with torch.autograd.detect_anomaly():
                scaler.scale(loss).backward()
            scaler.unscale_(optim)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optim)
            scaler.update()
        else:
            with torch.autograd.detect_anomaly():
                loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optim.step()


        # ✅ 모델 상태 초기화 (SNN 내부 상태 리셋)
        if SPIKINGJELLY_FUNCTIONAL_AVAILABLE:
            functional.reset_net(model)
        acc1 = (logits.argmax(1) == y).float().mean() * 100
        logger.update(loss=loss.item(), acc1=acc1.item())
        pbar.set_postfix(loss=f"{logger.loss.global_avg:.3f}", acc=f"{logger.acc1.global_avg:.1f}%")
    if dist.is_initialized():
        logger.synchronize_between_processes()
    return logger.loss.global_avg, logger.acc1.global_avg



def evaluate(model, criterion, loader, device, epoch, rank):
    model.eval()
    logger = MetricLogger()
    pbar = tqdm(loader, desc=f"Val[{epoch}]", disable=rank != 0)
    all_predictions = []
    all_labels = []
    
    # ✅ Temporal variance 기록을 위한 설정
    logging_neurons = []
    for name, module in model.named_modules():
        if hasattr(module, 'log_spikes'):
            module.log_spikes = True
            module.reset_logging()
            logging_neurons.append((name, module))
    
    # ✅ 타임스텝별 variance 기록을 위한 리스트들
    all_timestep_timing_variances = []  
    all_timestep_interval_variances = []

    with torch.no_grad():
        for i, (x, y) in enumerate(pbar):
            x, y = x.to(device, non_blocking=True).float(), y.to(device, non_blocking=True)

            # ✅ Validation Label 분포 분석 (첫 3배치만)
            if i < 3 and rank == 0:
                unique_labels, label_counts = torch.unique(y, return_counts=True)
                print(f"\n[VAL_LABEL_ANALYSIS] Epoch {epoch}, Batch {i+1}")
                print(f" Batch Size: {y.size(0)}")
                print(f" Label Distribution:")
                for label, count in zip(unique_labels.cpu().numpy(), label_counts.cpu().numpy()):
                    percentage = count / y.size(0) * 100
                    print(f" Class {label}: {count}/{y.size(0)} samples ({percentage:.1f}%)")

            # ✅ 각 샘플마다 neuron 상태 리셋
            for name, module in logging_neurons:
                module.reset_logging()

            if hasattr(model, "module"):
                logits, sp_info = model.module.forward_with_info(x)
            else:
                logits, sp_info = model.forward_with_info(x)

            # ✅ Loss Function 사용 (spike_info 포함)
            loss = criterion(logits, y, spike_info=sp_info)

            # SpikingJelly 네트워크 리셋
            if SPIKINGJELLY_FUNCTIONAL_AVAILABLE:
                functional.reset_net(model)

            # ✅ 타임스텝별 variance 수집
            for name, module in logging_neurons:
                timestep_timing_vars, timestep_interval_vars = module.get_timestep_variances()
                if timestep_timing_vars:
                    all_timestep_timing_variances.append(timestep_timing_vars)
                if timestep_interval_vars:
                    all_timestep_interval_variances.append(timestep_interval_vars)

            # 예측과 라벨 수집
            predictions = logits.argmax(dim=1)
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

            acc1 = (logits.argmax(1) == y).float().mean() * 100
            logger.update(loss=loss.item(), acc1=acc1.item())

            pbar.set_postfix(loss=f"{logger.loss.global_avg:.3f}", acc=f"{logger.acc1.global_avg:.1f}%")

    # ✅ 타임스텝별 평균 variance 계산 및 저장 (그래프용)
    if all_timestep_timing_variances and rank == 0:
        # 각 타임스텝별로 모든 샘플의 평균 계산
        max_timesteps = max(len(var_list) for var_list in all_timestep_timing_variances)
        avg_timestep_timing_vars = []
        avg_timestep_interval_vars = []
        
        for t in range(max_timesteps):
            timing_values = [var_list[t] for var_list in all_timestep_timing_variances if t < len(var_list)]
            interval_values = [var_list[t] for var_list in all_timestep_interval_variances if t < len(var_list)]
            
            avg_timing = sum(timing_values) / len(timing_values) if timing_values else 0.0
            avg_interval = sum(interval_values) / len(interval_values) if interval_values else 0.0
            
            avg_timestep_timing_vars.append(avg_timing)
            avg_timestep_interval_vars.append(avg_interval)
        
        # ✅ 그래프 데이터 저장 (CSV 파일로)
        import csv
        dataset_name = "DVS128Gesture" if "dvsgesture" in str(loader.dataset).lower() else "CIFAR10DVS"
        with open(f'timestep_variances_SPARTA_{dataset_name}.csv', 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Timestep', 'Timing_Variance', 'Interval_Variance'])
            for t, (timing_var, interval_var) in enumerate(zip(avg_timestep_timing_vars, avg_timestep_interval_vars)):
                writer.writerow([t, timing_var, interval_var])
        
        print(f'Timestep variance data saved to timestep_variances_SPARTA_{dataset_name}.csv')
        print('Average Timing Variance per timestep: {}'.format(avg_timestep_timing_vars))
        print('Average Interval Variance per timestep: {}'.format(avg_timestep_interval_vars))

    # ✅ 전체 VALIDATION 세트 분석
    if rank == 0:
        import numpy as np
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        print(f"\n[VAL_FULL_ANALYSIS] Epoch {epoch}")
        print(f" Total Validation Samples: {len(all_labels)}")

        # 전체 라벨 분포
        unique_labels, label_counts = np.unique(all_labels, return_counts=True)
        print(f" Full Validation Label Distribution:")
        for label, count in zip(unique_labels, label_counts):
            percentage = count / len(all_labels) * 100
            print(f" Class {label}: {count}/{len(all_labels)} samples ({percentage:.1f}%)")

        # 전체 예측 분포
        unique_preds, pred_counts = np.unique(all_predictions, return_counts=True)
        print(f" Full Validation Prediction Distribution:")
        for pred, count in zip(unique_preds, pred_counts):
            percentage = count / len(all_predictions) * 100
            print(f" Class {pred}: {count}/{len(all_predictions)} samples ({percentage:.1f}%)")

    if dist.is_initialized():
        logger.synchronize_between_processes()

    # ✅ Interval variance 반환 (wandb 로깅용)
    return logger.loss.global_avg, logger.acc1.global_avg, avg_timestep_interval_vars if 'avg_timestep_interval_vars' in dir() else []



# -----------------------------------------------------------------
#                           MAIN
# -----------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser("STRAW-Train")
    p.add_argument("--cfg", type=str, default="configs/base.yaml")
    p.add_argument("--resume", type=str, help="Resume from checkpoint")
    p.add_argument("--output_dir", type=str, help="Override output directory")
    p.add_argument("--debug", action="store_true", help="Enable debug mode")
    p.add_argument("--local_rank", type=int, default=0, help="Local rank for DDP")
    args, _ = p.parse_known_args()
    return args


def main():
    """✅ 시각화 문제 해결된 메인 함수"""
    args = parse_args()
    cfg = load_config(args.cfg)


    # 출력 디렉토리 설정
    if args.output_dir:
        cfg.output_dir = args.output_dir

    os.makedirs(cfg.output_dir, exist_ok=True)


    # ✅ Matplotlib 백엔드 재확인
    print(f"[INFO] Matplotlib backend: {matplotlib.get_backend()}")


    # 분산 환경 설정
    is_distributed, rank, world_size, local_rank = setup_distributed()

    # ✅ WandB 초기화 (rank 0에서만)
    wandb_run = init_wandb(cfg, rank=rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    
    # 시드 설정 (재현성)
    torch.manual_seed(42 + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42 + rank)


    try:
        # 데이터 로더
        train_loader, val_loader, train_sampler = build_loaders(
            cfg, distributed=is_distributed, rank=rank, world_size=world_size
        )


        # 모델 생성
        model = build_model_ddp(cfg, device, rank, world_size, debug=args.debug)


        if rank == 0:
            print_model_summary(model.module if hasattr(model, 'module') else model)


        # ✅ 손실 함수 (config에서 선택)
        criterion = build_criterion(cfg)
        optim = create_simple_optimizer(
            model,
            base_lr=cfg.lr,
            weight_decay=cfg.weight_decay,
            classifier_lr_mult=cfg.classifier_lr_multiplier,
        )
        sched = create_simple_scheduler(optim, cfg)
        
        # ✅ AMP 스케일러 수정
        scaler = GradScaler(enabled=cfg.amp)
        # 체크포인트 재개
        start_epoch = 0
        best_acc = 0.0
        
        if args.resume and os.path.exists(args.resume):
            if rank == 0:
                print(f"[INFO] Resuming from {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device,weights_only=False)
            model.load_state_dict(checkpoint['model'],strict=False)
            optim.load_state_dict(checkpoint['optimizer'])
            if 'scheduler' in checkpoint and sched is not None:
                sched.load_state_dict(checkpoint['scheduler'])
            start_epoch = checkpoint.get('epoch', 0)
            best_acc = checkpoint.get('best_acc', 0.0)


        # 훈련 루프
        for ep in range(start_epoch, cfg.epochs):
            # DDP sampler epoch 설정
            if train_sampler is not None:
                train_sampler.set_epoch(ep)


            # 훈련
            tr_loss, tr_acc = train_one_epoch(
                model, criterion, optim, train_loader, device, scaler, ep, rank, cfg
            )
            if SPIKINGJELLY_FUNCTIONAL_AVAILABLE:
                functional.reset_net(model)
            # 검증
            v_loss, v_acc, interval_vars = evaluate(model, criterion, val_loader, device, ep, rank)

            # ✅ Interval variance wandb 로깅
            if rank == 0 and wandb_run is not None and interval_vars:
                log_interval_variance(interval_vars, ep, prefix="val")


            # 스케줄러 업데이트
            if sched is not None:
                sched.step()


            # ✅ 시각화 (5 에포크마다, rank 0에서만)
            if rank == 0 and ep % 5 == 0:
                try:
                    sample_data = next(iter(train_loader))[0][:1].to(device).float()  # 첫 샘플만
                    print(f"[INFO] 🎨 Starting visualization for epoch {ep}")
                    comprehensive_snn_visualization(model, sample_data, ep, cfg.output_dir, rank)
                    print(f"[INFO] ✅ Visualization completed for epoch {ep}")
                except Exception as e:
                    print(f"[WARNING] ⚠️  Visualization failed for epoch {ep}: {e}")


            # 모델 저장 (rank 0에서만)
            if rank == 0:
                model_state = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
                
                # 최고 성능 모델 저장
                if v_acc > best_acc:
                    best_acc = v_acc
                    best_path = os.path.join(cfg.output_dir, "best.pth")
                    torch.save({
                        'model': model_state,
                        'optimizer': optim.state_dict(),
                        'scheduler': sched.state_dict() if sched else None,
                        'epoch': ep + 1,
                        'best_acc': best_acc,
                        'config': cfg,
                    }, best_path)


                # 최신 모델 저장
                latest_path = os.path.join(cfg.output_dir, "latest.pth")
                torch.save({
                    'model': model_state,
                    'optimizer': optim.state_dict(),
                    'scheduler': sched.state_dict() if sched else None,
                    'epoch': ep + 1,
                    'best_acc': best_acc,
                    'config': cfg,
                }, latest_path)


                now = datetime.datetime.now().strftime("%H:%M:%S")
                print(f"{now} | ep {ep+1}/{cfg.epochs} : tr {tr_acc:.1f}% / val {v_acc:.1f}% (best {best_acc:.1f}%)")

                # ✅ WandB 로깅
                if wandb_run is not None:
                    wandb.log({
                        "epoch": ep + 1,
                        "train/loss": tr_loss,
                        "train/accuracy": tr_acc,
                        "val/loss": v_loss,
                        "val/accuracy": v_acc,
                        "val/best_accuracy": best_acc,
                        "lr": optim.param_groups[0]['lr'],
                    }, step=ep)

                    # Temporal weights 로깅 (SPARTAFormer)
                    log_temporal_weights(model, ep, prefix="train")


        if rank == 0:
            print(f"Training done. Best accuracy: {best_acc:.2f}%")

            # ✅ WandB 최종 요약
            if wandb_run is not None:
                wandb.log({"final/best_accuracy": best_acc})
                wandb.finish()
                print("[INFO] WandB run finished")


    except Exception as e:
        if rank == 0:
            print(f"[ERROR] Training failed: {e}")
            if wandb_run is not None:
                wandb.finish(exit_code=1)
        raise
    finally:
        # 정리
        if is_distributed:
            cleanup_distributed()


if __name__ == "__main__":
    main()
