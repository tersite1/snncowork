import os
import sys
import datetime
import argparse
import yaml
from pathlib import Path

# ✅ Matplotlib 백엔드 설정 (가장 먼저!)
import matplotlib
matplotlib.use('Agg')  # GUI 없는 백엔드 강제 설정
import matplotlib.pyplot as plt
plt.ioff()  # 인터랙티브 모드 비활성화

import torch
import torch.nn as nn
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

# Progress bar
from tqdm import tqdm

# Data & augmentation
from utils.datasets import DVSGestureFrameDataset, CIFAR10DVSDataset
from utils.augment import get_transform

# sklearn (optional)
try:
    from sklearn.metrics import classification_report, confusion_matrix
    import seaborn as sns
    SKLEARN_AVAILABLE = True
except ImportError:
    print("[WARNING] sklearn/seaborn not available, limited analysis")
    SKLEARN_AVAILABLE = False

# Model
from model import (
    create_straw_model,
    print_model_summary,
)

# Utils
from utils.metrics import accuracy, MetricLogger
from utils.visualization import comprehensive_snn_visualization

# 기존 train.py에서 필요한 함수들 임포트
from train import (
    setup_distributed, 
    cleanup_distributed,
    load_config,
    build_criterion,
    CrossEntropyLossWrapper,
    ModernSNNLoss
)

# Error detection
torch.autograd.set_detect_anomaly(True)

# -----------------------------------------------------------------
#                       TEST DATALOADER
# -----------------------------------------------------------------
def build_test_loader(cfg, *, distributed=False, rank=0, world_size=1):
    """테스트용 데이터로더 구성 (config와 완벽 호환)"""
    te_tf = get_transform("test", cfg.input_size, cfg)

    ds_kw = dict(
        num_bins=cfg.time_steps,
        width=cfg.input_size,
        height=cfg.input_size,
        encoding_mode="rate",
        preserve_sparsity=getattr(cfg, "preserve_sparsity", True),
        apply_augmentation=False,
    )

    dataset_name = getattr(cfg, 'dataset_type', getattr(cfg, 'dataset', 'dvs_gesture')).lower()
    
    if dataset_name in ['cifar10_dvs', 'cifar10dvs']:
        from utils.datasets import CIFAR10DVSDataset
        test_set = CIFAR10DVSDataset(
            root_dir=os.path.join(cfg.data_path, 'test'), 
            split="train_full",
            transform=te_tf, 
            **ds_kw
        )
    else:
        test_set = DVSGestureFrameDataset(
            cfg.data_path, 
            split="test", 
            transform=te_tf, 
            **ds_kw
        )

    batch_size = getattr(cfg, 'test_batch_size', cfg.batch_size)
    
    dl_kw = dict(
        batch_size=batch_size,
        num_workers=cfg.num_workers,
        pin_memory=getattr(cfg, 'pin_memory', False),
        persistent_workers=getattr(cfg, 'persistent_workers', True),
    )

    # 🔥 shuffle=True 넣는다. (테스트셋 순서 bias 제거)
    test_loader = DataLoader(test_set, shuffle=True, drop_last=False, **dl_kw)

    if rank == 0:
        print(f"[INFO] Using dataset: {dataset_name}")
        print(f"[INFO] Test batch size: {batch_size}")
        print(f"[INFO] Test batches: {len(test_loader)}")
    
    return test_loader


# -----------------------------------------------------------------
#                       MODEL LOADING
# -----------------------------------------------------------------

def load_model_from_checkpoint(cfg, checkpoint_path, device, rank, world_size, debug=False):
    """✅ FeedbackController 버퍼 호환성 해결된 체크포인트 로딩"""
    
    # ✅ Config 호환성: 모든 STRAW 파라미터 지원 (새로운 동적 LI 포함)
    model = create_straw_model(
        num_classes=cfg.num_classes,
        model_size=cfg.model_size,
        input_size=cfg.input_size,
        time_steps=cfg.time_steps,
        tau_mem=cfg.tau_mem,
        threshold_scale=cfg.threshold_scale,
        dt=cfg.dt,
        adaptive_threshold=getattr(cfg, 'adaptive_threshold', True),
        patch_scales=cfg.patch_scales,
        in_channels=getattr(cfg, 'in_channels', 2),
        dropout=getattr(cfg, 'dropout', 0.2),
        surrogate_type=getattr(cfg, 'surrogate_type', 'super_spike'),
        target_activity=getattr(cfg, 'target_activity', 0.15),
        # ✅ 새로운 동적 LI 파라미터들 추가
        competition_strength=getattr(cfg, 'competition_strength', 1.0),
        interval_beta=getattr(cfg, 'interval_beta', 0.7),
        sparsity_ratio_range=getattr(cfg, 'sparsity_ratio_range', (0.3, 0.9)),
        # ❌ 제거된 파라미터들 (backward compatibility)
        num_neighbors=getattr(cfg, 'num_neighbors', 8),
        lambda_interval=getattr(cfg, 'lambda_interval', 0.5),
        kappa_burst=getattr(cfg, 'kappa_burst', 0.3),
        debug=debug,
    ).to(device)
    
    # 체크포인트 로딩
    if rank == 0:
        print(f"[INFO] Loading checkpoint from {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # 모델 상태 로딩
    if 'model' in checkpoint:
        model_state = checkpoint['model']
    else:
        model_state = checkpoint
    
    # ✅ FeedbackController ema_activity 버퍼 크기 조정
    if 'fb.ema_activity' in model_state:
        expected_size = model_state['fb.ema_activity'].shape
        if hasattr(model, 'fb') and hasattr(model.fb, 'ema_activity'):
            if model.fb.ema_activity.shape != expected_size:
                if rank == 0:
                    print(f"[INFO] Resizing fb.ema_activity from {model.fb.ema_activity.shape} to {expected_size}")
                # 버퍼 크기 조정
                model.fb.ema_activity.resize_(expected_size)
    
    # ✅ 안전한 state_dict 로딩
    try:
        model.load_state_dict(model_state, strict=True)
        if rank == 0:
            print(f"[INFO] ✅ Model loaded successfully with strict=True")
    except RuntimeError as e:
        if "size mismatch" in str(e) and ("ema_activity" in str(e) or "ratio_history" in str(e)):
            if rank == 0:
                print(f"[WARNING] ⚠️  Size mismatch detected, loading with strict=False")
                print(f"[WARNING] Error: {e}")
            
            # ✅ 호환되지 않는 키 제거 후 로딩
            incompatible_keys = []
            current_state = model.state_dict()
            
            for key in list(model_state.keys()):
                if key in current_state:
                    if model_state[key].shape != current_state[key].shape:
                        if rank == 0:
                            print(f"[WARNING] Removing incompatible key: {key} "
                                  f"(checkpoint: {model_state[key].shape}, model: {current_state[key].shape})")
                        incompatible_keys.append(key)
                        del model_state[key]
                elif "ratio_history" in key:
                    # 새로운 동적 LI의 ratio_history는 제거
                    if rank == 0:
                        print(f"[WARNING] Removing new dynamic LI key: {key}")
                    del model_state[key]
            
            # strict=False로 로딩
            missing_keys, unexpected_keys = model.load_state_dict(model_state, strict=False)
            
            if rank == 0:
                if missing_keys:
                    print(f"[WARNING] Missing keys: {missing_keys}")
                if unexpected_keys:
                    print(f"[WARNING] Unexpected keys: {unexpected_keys}")
                print(f"[INFO] ✅ Model loaded successfully with strict=False")
        else:
            raise e
    
    # DDP 래핑 (분산 환경인 경우)
    if world_size > 1:
        model = DDP(model, device_ids=[rank], find_unused_parameters=False)
    
    # 체크포인트 정보 출력
    if rank == 0:
        if 'epoch' in checkpoint:
            print(f"[INFO] Checkpoint epoch: {checkpoint['epoch']}")
        if 'best_acc' in checkpoint:
            print(f"[INFO] Checkpoint best accuracy: {checkpoint['best_acc']:.2f}%")
        
        print_model_summary(model.module if hasattr(model, 'module') else model)
    
    return model, checkpoint

# -----------------------------------------------------------------
#                       TEST FUNCTION
# -----------------------------------------------------------------

def test_model(model, criterion, loader, device, cfg, rank=0, save_results=True):
    """모델 테스트 및 상세 분석 (config와 완벽 호환)"""
    model.eval()
    logger = MetricLogger()
    
    all_predictions = []
    all_labels = []
    all_logits = []
    
    pbar = tqdm(loader, desc="Testing", disable=rank != 0)
    
    with torch.no_grad():
        for i, (x, y) in enumerate(pbar):
            x, y = x.to(device, non_blocking=True).float(), y.to(device, non_blocking=True)
            
            # 모델 추론
            if hasattr(model, "module"): 
                logits, sp_info = model.module.forward_with_info(x)
            else:
                logits, sp_info = model.forward_with_info(x)

            # 손실 계산
            loss = criterion(logits, y, spike_info=sp_info)
            
            # SpikingJelly 네트워크 리셋
            if SPIKINGJELLY_FUNCTIONAL_AVAILABLE:
                functional.reset_net(model)
            
            # 예측과 라벨 수집
            predictions = logits.argmax(dim=1)
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_logits.extend(logits.cpu().numpy())
            
            # 정확도 계산
            acc1 = (predictions == y).float().mean() * 100
            logger.update(loss=loss.item(), acc1=acc1.item())
            
            pbar.set_postfix(
                loss=f"{logger.loss.global_avg:.3f}", 
                acc=f"{logger.acc1.global_avg:.1f}%"
            )

    # 분산 환경에서 메트릭 동기화
    if dist.is_initialized():
        logger.synchronize_between_processes()
    
    # 상세 분석 (rank 0에서만)
    if rank == 0:
        import numpy as np
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        all_logits = np.array(all_logits)
        
        # 기본 통계
        total_samples = len(all_labels)
        correct_predictions = (all_predictions == all_labels).sum()
        final_accuracy = correct_predictions / total_samples * 100
        
        print(f"\n{'='*60}")
        print(f"                    TEST RESULTS")
        print(f"{'='*60}")
        print(f"Total samples: {total_samples}")
        print(f"Correct predictions: {correct_predictions}")
        print(f"Final accuracy: {final_accuracy:.2f}%")
        print(f"Average loss: {logger.loss.global_avg:.4f}")
        
        # 클래스별 분석
        unique_labels = np.unique(all_labels)
        print(f"\nClass distribution:")
        for label in unique_labels:
            count = (all_labels == label).sum()
            acc = (all_predictions[all_labels == label] == label).mean() * 100
            print(f"  Class {label}: {count} samples, {acc:.1f}% accuracy")
        
        # ✅ Config 호환성: test 설정 지원
        test_config = getattr(cfg, 'test', {})
        save_predictions = test_config.get('save_predictions', save_results)
        
        # 혼동 행렬 및 분류 리포트 (sklearn 사용 가능한 경우)
        if SKLEARN_AVAILABLE and save_predictions:
            try:
                # 클래스 이름 설정
                class_names = getattr(cfg, 'class_names', [f"Class_{i}" for i in unique_labels])
                if len(class_names) < len(unique_labels):
                    class_names = [f"Class_{i}" for i in unique_labels]
                
                # 분류 리포트
                report = classification_report(
                    all_labels, 
                    all_predictions, 
                    target_names=class_names[:len(unique_labels)],
                    digits=3
                )
                print(f"\nClassification Report:")
                print(report)
                
                # 혼동 행렬 시각화
                cm = confusion_matrix(all_labels, all_predictions)
                plt.figure(figsize=(12, 10))
                sns.heatmap(
                    cm, 
                    annot=True, 
                    fmt='d', 
                    cmap='Blues',
                    xticklabels=class_names[:len(unique_labels)],
                    yticklabels=class_names[:len(unique_labels)]
                )
                plt.title('Confusion Matrix')
                plt.ylabel('True Label')
                plt.xlabel('Predicted Label')
                plt.xticks(rotation=45)
                plt.yticks(rotation=0)
                
                # ✅ Config 호환성: 출력 디렉토리 설정
                results_dir = cfg.output_dir
                os.makedirs(results_dir, exist_ok=True)
                
                plt.savefig(os.path.join(results_dir, 'confusion_matrix.png'), 
                           dpi=300, bbox_inches='tight')
                plt.close()
                
                # 결과를 텍스트 파일로 저장
                with open(os.path.join(results_dir, 'test_results.txt'), 'w') as f:
                    f.write(f"Test Results\n")
                    f.write(f"{'='*50}\n")
                    f.write(f"Dataset: {getattr(cfg, 'dataset', 'Unknown')}\n")
                    f.write(f"Model: {cfg.model_size} (embed_dim={cfg.embed_dim})\n")
                    f.write(f"Total samples: {total_samples}\n")
                    f.write(f"Final accuracy: {final_accuracy:.2f}%\n")
                    f.write(f"Average loss: {logger.loss.global_avg:.4f}\n\n")
                    f.write("Classification Report:\n")
                    f.write(report)
                    f.write(f"\n\nClass Distribution:\n")
                    for label in unique_labels:
                        count = (all_labels == label).sum()
                        acc = (all_predictions[all_labels == label] == label).mean() * 100
                        class_name = class_names[label] if label < len(class_names) else f"Class_{label}"
                        f.write(f"  {class_name}: {count} samples, {acc:.1f}% accuracy\n")
                
                # ✅ 추가 분석 결과 저장 (config 옵션에 따라)
                if test_config.get('save_logits', False):
                    np.save(os.path.join(results_dir, 'test_logits.npy'), all_logits)
                    print(f"[INFO] Test logits saved to {results_dir}/test_logits.npy")
                
                if test_config.get('save_embeddings', False):
                    print(f"[INFO] Embedding extraction not implemented yet")
                
                print(f"\n[INFO] Results saved to {results_dir}")
                
            except Exception as e:
                print(f"[WARNING] Failed to generate detailed analysis: {e}")
    
    return logger.loss.global_avg, logger.acc1.global_avg, all_predictions, all_labels

# -----------------------------------------------------------------
#                       TTA (Test Time Augmentation)
# -----------------------------------------------------------------

def test_with_tta(model, criterion, loader, device, cfg, rank=0):
    """✅ TTA를 적용한 테스트 (config 설정에 따라)"""
    test_config = getattr(cfg, 'test', {})
    tta_config = test_config.get('tta', {})
    
    if not tta_config.get('enabled', False):
        return test_model(model, criterion, loader, device, cfg, rank)
    
    if rank == 0:
        print(f"[INFO] 🔄 Running Test Time Augmentation (TTA)")
    
    model.eval()
    logger = MetricLogger()
    
    all_predictions = []
    all_labels = []
    all_logits = []
    
    # TTA 설정
    use_hflip = tta_config.get('horizontal_flip', False)
    rotations = tta_config.get('rotations', [0])
    scales = tta_config.get('scales', [1.0])
    
    pbar = tqdm(loader, desc="Testing with TTA", disable=rank != 0)
    
    with torch.no_grad():
        for i, (x, y) in enumerate(pbar):
            x, y = x.to(device, non_blocking=True).float(), y.to(device, non_blocking=True)
            
            batch_logits = []
            
            # TTA 변형들 적용
            for scale in scales:
                for rotation in rotations:
                    for hflip in ([False, True] if use_hflip else [False]):
                        x_aug = x.clone()
                        
                        # 수평 뒤집기
                        if hflip:
                            x_aug = torch.flip(x_aug, dims=[-1])
                        
                        # 회전 (90도 단위)
                        if rotation != 0:
                            k = rotation // 90
                            x_aug = torch.rot90(x_aug, k=k, dims=[-2, -1])
                        
                        # 스케일링 (간단한 resize)
                        if scale != 1.0:
                            B, T, C, H, W = x_aug.shape
                            new_H, new_W = int(H * scale), int(W * scale)
                            x_aug = x_aug.view(B*T*C, H, W).unsqueeze(1)
                            x_aug = F.interpolate(x_aug, size=(new_H, new_W), mode='bilinear', align_corners=False)
                            x_aug = x_aug.squeeze(1).view(B, T, C, new_H, new_W)
                            
                            # 원래 크기로 crop/pad
                            if new_H > H or new_W > W:
                                # Center crop
                                start_h = (new_H - H) // 2
                                start_w = (new_W - W) // 2
                                x_aug = x_aug[:, :, :, start_h:start_h+H, start_w:start_w+W]
                            elif new_H < H or new_W < W:
                                # Zero pad
                                pad_h = (H - new_H) // 2
                                pad_w = (W - new_W) // 2
                                x_aug = F.pad(x_aug, (pad_w, W-new_W-pad_w, pad_h, H-new_H-pad_h))
                        
                        # 모델 추론
                        if hasattr(model, "module"):
                            logits, _ = model.module.forward_with_info(x_aug)
                        else:
                            logits, _ = model.forward_with_info(x_aug)
                        
                        batch_logits.append(logits)
                        
                        # SpikingJelly 네트워크 리셋
                        if SPIKINGJELLY_FUNCTIONAL_AVAILABLE:
                            functional.reset_net(model)
            
            # TTA 결과 평균
            avg_logits = torch.stack(batch_logits).mean(dim=0)
            
            # 손실 계산
            loss = criterion(avg_logits, y, spike_info=None)
            
            # 예측과 라벨 수집
            predictions = avg_logits.argmax(dim=1)
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            all_logits.extend(avg_logits.cpu().numpy())
            
            # 정확도 계산
            acc1 = (predictions == y).float().mean() * 100
            logger.update(loss=loss.item(), acc1=acc1.item())
            
            pbar.set_postfix(
                loss=f"{logger.loss.global_avg:.3f}", 
                acc=f"{logger.acc1.global_avg:.1f}%"
            )

    if rank == 0:
        print(f"[INFO] ✅ TTA completed with {len(scales) * len(rotations) * (2 if use_hflip else 1)} augmentations per sample")
    
    # 분산 환경에서 메트릭 동기화
    if dist.is_initialized():
        logger.synchronize_between_processes()
    
    return logger.loss.global_avg, logger.acc1.global_avg, all_predictions, all_labels

# -----------------------------------------------------------------
#                           MAIN
# -----------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser("STRAW-Test")
    p.add_argument("--cfg", type=str, required=True, help="Path to config file")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    p.add_argument("--output_dir", type=str, help="Override output directory")
    p.add_argument("--debug", action="store_true", help="Enable debug mode")
    p.add_argument("--visualize", action="store_true", help="Generate visualizations")
    p.add_argument("--tta", action="store_true", help="Enable Test Time Augmentation")
    p.add_argument("--local_rank", type=int, default=0, help="Local rank for DDP")
    args, _ = p.parse_known_args()
    return args

def main():
    """✅ FeedbackController 호환성 해결된 메인 테스트 함수"""
    args = parse_args()
    
    # Config 로딩
    cfg = load_config(args.cfg)
    
    # ✅ Config 호환성: 출력 디렉토리 우선순위 설정
    if args.output_dir:
        cfg.output_dir = args.output_dir
    elif hasattr(cfg, 'test') and 'output_dir' in cfg.test:
        cfg.output_dir = cfg.test['output_dir']
    else:
        cfg.output_dir = getattr(cfg, 'output_dir', './test_results')
    
    os.makedirs(cfg.output_dir, exist_ok=True)
    
    # ✅ Config 호환성: 시각화 설정 우선순위
    should_visualize = (
        args.visualize or 
        (hasattr(cfg, 'test') and cfg.test.get('visualize', False)) or 
        getattr(cfg, 'visualize', False)
    )
    
    # ✅ TTA 설정
    use_tta = (
        args.tta or
        (hasattr(cfg, 'test') and cfg.test.get('tta', {}).get('enabled', False))
    )
    
    # 분산 환경 설정
    is_distributed, rank, world_size, local_rank = setup_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    
    # 시드 설정 (재현성)
    seed = getattr(cfg, 'seed', 42)
    torch.manual_seed(seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed + rank)
    
    try:
        # 체크포인트가 존재하는지 확인
        if not os.path.exists(args.checkpoint):
            raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
        
        # 모델 로딩
        model, checkpoint = load_model_from_checkpoint(
            cfg, args.checkpoint, device, rank, world_size, debug=args.debug
        )
        
        # 테스트 데이터로더
        test_loader = build_test_loader(
            cfg, distributed=is_distributed, rank=rank, world_size=world_size
        )
        
        # 손실 함수 (config에서 선택)
        criterion = build_criterion(cfg)
        
        # 테스트 실행
        if use_tta:
            test_loss, test_acc, predictions, labels = test_with_tta(
                model, criterion, test_loader, device, cfg, rank
            )
        else:
            test_loss, test_acc, predictions, labels = test_model(
                model, criterion, test_loader, device, cfg, rank, save_results=True
            )
        
        # 시각화 (요청된 경우)
        if should_visualize and rank == 0:
            try:
                sample_data = next(iter(test_loader))[0][:1].to(device).float()
                print(f"[INFO] 🎨 Generating test visualizations")
                comprehensive_snn_visualization(
                    model, sample_data, "test", cfg.output_dir, rank
                )
                print(f"[INFO] ✅ Visualization completed")
            except Exception as e:
                print(f"[WARNING] ⚠️  Visualization failed: {e}")
        
        if rank == 0:
            print(f"\n{'='*60}")
            print(f"TEST COMPLETED")
            print(f"Final Test Accuracy: {test_acc:.2f}%")
            print(f"Final Test Loss: {test_loss:.4f}")
            if use_tta:
                print(f"Test Time Augmentation: ✅ Enabled")
            print(f"Results saved to: {cfg.output_dir}")
            print(f"{'='*60}")
    
    except Exception as e:
        if rank == 0:
            print(f"[ERROR] Testing failed: {e}")
        raise
    finally:
        # 정리
        if is_distributed:
            cleanup_distributed()

if __name__ == "__main__":
    main()
