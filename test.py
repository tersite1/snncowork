import os
import argparse
import yaml
import torch
import torch.nn as nn
import torch.distributed as dist
import datetime
from tqdm import tqdm
import time
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import json

from torch.utils.data import DataLoader, DistributedSampler, SequentialSampler
from torch.nn.parallel import DistributedDataParallel as DDP
from utils.datasets import create_dataset
from utils.augment import get_transform
from utils.metrics import MetricLogger, accuracy

try:
    from torchinfo import summary
    TORCHINFO_AVAILABLE = True
except ImportError:
    TORCHINFO_AVAILABLE = False

# Neptune 관련 import
try:
    import neptune
    NEPTUNE_AVAILABLE = True
except ImportError:
    NEPTUNE_AVAILABLE = False

# 시각화 imports
from utils.visualization import (
    create_analysis_dashboard,
    visualize_snap_radius_evolution,
    visualize_snap_biological_features
)

def print_test_banner():
    """Print STRAW Test ASCII art banner"""
    banner = """
████████╗███████╗███████╗████████╗     ███████╗████████╗██████╗  █████╗ ██╗    ██╗
╚══██╔══╝██╔════╝██╔════╝╚══██╔══╝     ██╔════╝╚══██╔══╝██╔══██╗██╔══██╗██║    ██║
   ██║   █████╗  ███████╗   ██║        ███████╗   ██║   ██████╔╝███████║██║ █╗ ██║
   ██║   ██╔══╝  ╚════██║   ██║        ╚════██║   ██║   ██╔══██╗██╔══██║██║███╗██║
   ██║   ███████╗███████║   ██║        ███████║   ██║   ██║  ██║██║  ██║╚███╔███╔╝
   ╚═╝   ╚══════╝╚══════╝   ╚═╝        ╚══════╝   ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═╝ ╚══╝╚══╝ 

Spike-based Transformer for Recognition and Analysis of Waveforms - Testing
===========================================================================
"""
    print(banner)

def parse_args():
    parser = argparse.ArgumentParser(description='STRAW Model Testing')
    parser.add_argument('--cfg', type=str, default='configs/base.yaml', help='Path to config YAML')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to trained model checkpoint')
    parser.add_argument('--output_dir', type=str, default='test_results', help='Output directory for test results')
    parser.add_argument('--ddp', action='store_true', help='Use DDP for multi-GPU testing')
    parser.add_argument('--visualize', action='store_true', help='Enable detailed visualization')
    parser.add_argument('--save_predictions', action='store_true', help='Save individual predictions')
    parser.add_argument('--batch_size', type=int, default=None, help='Override batch size for testing')
    parser.add_argument('--num_samples', type=int, default=None, help='Limit number of test samples')
    return parser.parse_args()

def load_config(path):
    """Load and parse YAML configuration (same as train.py)"""
    with open(path, 'r') as f:
        cfg = yaml.safe_load(f)
    
    # ✅ 강화된 numeric fields 처리 (train.py와 동일)
    numeric_fields = [
        'lr', 'weight_decay', 'T', 'T_train', 'epochs', 'batch_size', 
        'embed_dim', 'input_size', 'num_classes', 'time_steps',
        'num_workers', 'tau_mem', 'threshold_scale', 'timing_temperature', 'dt',
        'max_neighbors', 'num_hierarchical_levels', 'min_lr', 'step_size', 'gamma',
        'patience', 'early_stopping_patience', 'viz_freq', 'snap_viz_freq',
        'seed', 'grad_clip', 'gradient_accumulation_steps', 'save_interval', 'print_freq',
        'ema_decay', 'max_sample_batches',
        # ✅ Test 관련 numeric fields 추가
        'test_batch_size', 'test_num_samples'
    ]
    
    for field in numeric_fields:
        if field in cfg:
            try:
                value = cfg[field]
                if isinstance(value, str):
                    if 'e' in value.lower() or '.' in value:
                        cfg[field] = float(value)
                    else:
                        cfg[field] = int(value)
                elif isinstance(value, (int, float)):
                    cfg[field] = value
            except (ValueError, TypeError) as e:
                print(f"[WARNING] Failed to convert {field}={cfg[field]} to number: {e}")
                if field == 'lr':
                    cfg[field] = 3e-4
                elif field == 'weight_decay':
                    cfg[field] = 1e-4
    
    # Boolean fields 처리
    boolean_fields = [
        'enable_neptune', 'amp', 'enable_mapping_trace', 'early_stopping',
        'distributed', 'sync_bn', 'fp16', 'use_ema', 'use_class_weights', 'visualize',
        # ✅ Test 관련 boolean fields 추가
        'test_visualize', 'test_save_predictions'
    ]
    for field in boolean_fields:
        if field in cfg and isinstance(cfg[field], str):
            cfg[field] = cfg[field].lower() in ['true', '1', 'yes', 'on']
    
    # List fields 처리
    if 'patch_scales' in cfg and isinstance(cfg['patch_scales'], str):
        cfg['patch_scales'] = [int(x.strip()) for x in cfg['patch_scales'].split(',')]
    
    # 기본값 설정들
    cfg_defaults = {
        'lr': 3e-4,
        'weight_decay': 1e-4,
        'viz_freq': 10,
        'snap_viz_freq': 5,
        'print_freq': 50,
        'save_interval': 10,
        'grad_clip': 1.0,
        'gradient_accumulation_steps': 1,
        'seed': 42,
        'num_workers': 4,
        'class_weight_method': 'balanced',
        'max_sample_batches': 10,
        'label_smoothing': 0.1,
        # ✅ Test 관련 기본값 추가
        'test_batch_size': 32,
        'test_output_dir': 'test_results',
        'test_visualize': True,
        'test_save_predictions': False,
        'test_num_samples': None
    }
    
    for key, default_value in cfg_defaults.items():
        if key not in cfg:
            cfg[key] = default_value
    
    return argparse.Namespace(**cfg)

def ddp_setup():
    """DDP 환경 초기화"""
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank

def cleanup():
    """Process group 정리"""
    if dist.is_initialized():
        dist.destroy_process_group()

def setup_neptune_test(cfg, rank=0, checkpoint_path=None):
    """Neptune 테스트 설정"""
    if not NEPTUNE_AVAILABLE or rank != 0:
        return None
    
    neptune_config = getattr(cfg, 'neptune', {})
    enable_neptune = (neptune_config.get('enabled', False) or 
                     getattr(cfg, 'enable_neptune', False))
    
    if not enable_neptune:
        return None
    
    project = (neptune_config.get('project') or 
               getattr(cfg, 'neptune_project', None) or 
               os.getenv('NEPTUNE_PROJECT'))
    
    api_token = (neptune_config.get('api_token') or 
                 getattr(cfg, 'neptune_api_token', None) or 
                 os.getenv('NEPTUNE_API_TOKEN'))
    
    if not project or not api_token:
        return None
    
    try:
        run_name = f"test_{neptune_config.get('run_name', 'straw_test')}"
        tags = neptune_config.get('tags', ['STRAW']) + ['TEST']
        
        run = neptune.init_run(
            project=project,
            api_token=api_token,
            name=run_name,
            tags=tags
        )
        
        # Test config 로깅
        run['test_config'] = {
            'checkpoint_path': checkpoint_path,
            'dataset_type': getattr(cfg, 'dataset_type', 'unknown'),
            'model/embed_dim': cfg.embed_dim,
            'model/num_classes': cfg.num_classes,
            'model/time_steps': getattr(cfg, 'time_steps', cfg.T),
        }
        
        return run
    except Exception as e:
        print(f"[ERROR] Failed to initialize Neptune: {e}")
        return None

def get_test_loader(cfg, distributed=False, rank=0, world_size=1, batch_size=None):
    """Create test data loader (same structure as train.py)"""
    dataset_type = getattr(cfg, 'dataset_type', 'dvsgesture')
    
    if rank == 0:
        print(f"[INFO] Loading test dataset: {dataset_type}")
    
    # Use test transform (no augmentation)
    test_transform = get_transform('test', cfg.input_size)
    
    # Dataset parameters (same as train.py)
    if dataset_type in ['dvs_gesture']:
        test_kwargs = {
            'num_bins': getattr(cfg, 'time_steps', cfg.T),
        }
    elif dataset_type in ['cifar10', 'cifar100']:
        test_kwargs = {
            'input_size': cfg.input_size,
            'time_steps': getattr(cfg, 'time_steps', cfg.T),
            'encoding': getattr(cfg, 'encoding', 'direct'),
            'dataset': dataset_type,
        }
    elif dataset_type in ['cifar10_dvs']:
        test_kwargs = {
            'num_bins': getattr(cfg, 'time_steps', cfg.T),
        }
    else:
        test_kwargs = {
            'time_steps': getattr(cfg, 'time_steps', cfg.T),
            'num_bins': getattr(cfg, 'time_steps', cfg.T),
            'encoding': getattr(cfg, 'encoding', 'direct'),
        }
    
    # Create test dataset
    test_set = create_dataset(
        dataset_name=dataset_type,
        root_dir=cfg.data_path,
        split='test',
        transform=test_transform,
        **test_kwargs
    )
    
    # ✅ Config에서 배치 크기 결정
    effective_batch_size = batch_size or getattr(cfg, 'test_batch_size', cfg.batch_size)
    
    if distributed:
        test_sampler = DistributedSampler(
            test_set, num_replicas=world_size, rank=rank, shuffle=False
        )
    else:
        test_sampler = SequentialSampler(test_set)
    
    test_loader = DataLoader(
        test_set, 
        batch_size=effective_batch_size, 
        sampler=test_sampler,
        num_workers=getattr(cfg, "num_workers", 4), 
        pin_memory=True,
        drop_last=False
    )
    
    return test_loader, test_sampler

def create_model(cfg):
    """Create STRAW model from config (same as train.py)"""
    from model import create_straw_model
    
    # Model size 결정
    if hasattr(cfg, 'model_size'):
        model_size = cfg.model_size
    elif cfg.embed_dim <= 192:
        model_size = 'tiny'
    elif cfg.embed_dim <= 256:
        model_size = 'small'
    elif cfg.embed_dim <= 384:
        model_size = 'base'
    else:
        model_size = 'large'
    
    model_kwargs = {
        'embed_dim': cfg.embed_dim,
        'input_size': cfg.input_size,
        'time_steps': getattr(cfg, 'time_steps', cfg.T),
        'patch_scales': getattr(cfg, 'patch_scales', [4, 8, 16]),
        'num_hierarchical_levels': getattr(cfg, 'num_hierarchical_levels', 3),
        'max_neighbors': getattr(cfg, 'max_neighbors', 16),
        'tau_mem': getattr(cfg, 'tau_mem', 0.5),
        'threshold_scale': getattr(cfg, 'threshold_scale', 1.5),
        'timing_temperature': getattr(cfg, 'timing_temperature', 2.0),
        'dt': getattr(cfg, 'dt', 1.0),
        'enable_mapping_trace': getattr(cfg, 'enable_mapping_trace', True)
    }
    
    return create_straw_model(
        num_classes=cfg.num_classes,
        model_size=model_size,
        **model_kwargs
    )

def load_checkpoint(model, checkpoint_path, device, is_ddp=False):
    """Load trained model checkpoint with key filtering"""
    print(f"[INFO] Loading checkpoint from: {checkpoint_path}")
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # ✅ 체크포인트에서 모델 state_dict 추출
    if 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint
    
    # ✅ 불필요한 키 제거 (total_ops, total_params 등)
    keys_to_remove = []
    for key in state_dict.keys():
        if any(suffix in key for suffix in ['total_ops', 'total_params', 'num_batches_tracked']):
            keys_to_remove.append(key)
    
    for key in keys_to_remove:
        del state_dict[key]
    
    print(f"[INFO] Removed {len(keys_to_remove)} profiling keys from checkpoint")
    
    # ✅ 현재 모델과 체크포인트의 키 비교
    current_model_dict = model.module.state_dict() if is_ddp else model.state_dict()
    
    # ✅ 크기가 맞지 않는 키들 처리
    filtered_state_dict = {}
    size_mismatches = []
    
    for key, value in state_dict.items():
        if key in current_model_dict:
            if value.shape == current_model_dict[key].shape:
                filtered_state_dict[key] = value
            else:
                size_mismatches.append(f"{key}: {value.shape} -> {current_model_dict[key].shape}")
                # 크기가 다르면 현재 모델의 기본값 사용
                filtered_state_dict[key] = current_model_dict[key]
        else:
            print(f"[WARNING] Key {key} not found in current model, skipping...")
    
    if size_mismatches:
        print(f"[WARNING] Found {len(size_mismatches)} size mismatches:")
        for mismatch in size_mismatches[:5]:  # 처음 5개만 출력
            print(f"  - {mismatch}")
        if len(size_mismatches) > 5:
            print(f"  ... and {len(size_mismatches) - 5} more")
    
    # ✅ 안전한 로딩
    try:
        if is_ddp:
            model.module.load_state_dict(filtered_state_dict, strict=False)
        else:
            model.load_state_dict(filtered_state_dict, strict=False)
        
        print(f"[INFO] Successfully loaded checkpoint with {len(filtered_state_dict)} parameters")
        
    except Exception as e:
        print(f"[ERROR] Failed to load checkpoint: {e}")
        raise
    
    # Extract checkpoint info
    epoch = checkpoint.get('epoch', 'unknown')
    best_acc = checkpoint.get('best_acc', 'unknown')
    
    print(f"[INFO] Loaded checkpoint from epoch {epoch} with best accuracy {best_acc}")
    
    return epoch, best_acc


def get_class_names(dataset_type, num_classes):
    """Get class names for different datasets"""
    if dataset_type == 'dvs_gesture':
        return [f'Gesture_{i}' for i in range(num_classes)]
    elif dataset_type == 'cifar10_dvs' or (dataset_type == 'cifar10' and num_classes == 10):
        return ['airplane', 'automobile', 'bird', 'cat', 'deer', 
                'dog', 'frog', 'horse', 'ship', 'truck']
    elif dataset_type == 'cifar100' and num_classes == 100:
        return [f'Class_{i}' for i in range(num_classes)]
    else:
        return [f'Class_{i}' for i in range(num_classes)]

@torch.no_grad()
def evaluate_model(model, test_loader, device, cfg, rank=0, neptune_run=None, 
                  save_predictions=False, visualize=False, output_dir=None, num_samples=None):
    """Comprehensive model evaluation"""
    model.eval()
    
    # ✅ GPU 메모리 정리 (distributed 환경에서 중요)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # Metrics tracking
    all_predictions = []
    all_targets = []
    all_probabilities = []
    batch_times = []
    total_samples = 0
    
    criterion = nn.CrossEntropyLoss()
    logger = MetricLogger()
    
    if rank == 0:
        pbar = tqdm(enumerate(test_loader), total=len(test_loader), desc="Testing")
    else:
        pbar = enumerate(test_loader)
    
    # Start timing
    start_time = time.time()
    
    try:
        for i, (x, y) in pbar:
            if num_samples is not None and total_samples >= num_samples:
                break
                
            batch_start_time = time.time()
            
            x, y = x.to(device, non_blocking=True).float(), y.to(device, non_blocking=True)
            batch_size = x.shape[0]
            
            # Model inference
            outputs = model(x)
            loss = criterion(outputs, y)
            
            # Get predictions and probabilities
            probabilities = torch.softmax(outputs, dim=1)
            predictions = outputs.argmax(1)
            
            # Store results
            all_predictions.extend(predictions.cpu().numpy())
            all_targets.extend(y.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
            
            # Calculate accuracy
            acc1 = (predictions == y).float().mean() * 100.0
            logger.update(loss=loss.item(), acc1=acc1.item())
            
            # Timing
            batch_time = time.time() - batch_start_time
            batch_times.append(batch_time)
            total_samples += batch_size
            
            if rank == 0:
                pbar.set_postfix(
                    loss=loss.item(), 
                    acc=acc1.item(), 
                    avg_time=f"{np.mean(batch_times):.3f}s"
                )
            
            # Visualization for first batch
            if visualize and rank == 0 and i == 0:
                try:
                    create_test_visualizations(model, x[:2], cfg, output_dir)
                except Exception as e:
                    print(f"[WARNING] Test visualization failed: {e}")
            
            # ✅ 주기적으로 GPU 메모리 정리
            if i % 50 == 0 and torch.cuda.is_available():
                torch.cuda.empty_cache()
    
    except Exception as e:
        print(f"[ERROR] Evaluation failed: {e}")
        raise
    
    # Synchronize results across processes
    if hasattr(logger, 'synchronize_between_processes'):
        logger.synchronize_between_processes()
    
    total_time = time.time() - start_time
    
    # Convert to numpy arrays
    all_predictions = np.array(all_predictions)
    all_targets = np.array(all_targets)
    all_probabilities = np.array(all_probabilities)
    
    # Calculate detailed metrics (only on rank 0)
    if rank == 0:
        results = calculate_detailed_metrics(
            all_predictions, all_targets, all_probabilities, cfg, 
            total_time, batch_times, total_samples
        )
        
        # Save results
        if output_dir:
            save_test_results(
                results, all_predictions, all_targets, all_probabilities,
                cfg, output_dir, save_predictions
            )
        
        # Neptune logging
        if neptune_run is not None:
            log_to_neptune(neptune_run, results)
        
        return results
    
    return None

def calculate_detailed_metrics(predictions, targets, probabilities, cfg, 
                              total_time, batch_times, total_samples):
    """Calculate comprehensive evaluation metrics"""
    
    # Basic metrics
    accuracy = accuracy_score(targets, predictions) * 100
    
    # Class names
    class_names = get_class_names(cfg.dataset_type, cfg.num_classes)
    
    # Classification report
    report = classification_report(
        targets, predictions, 
        target_names=class_names, 
        output_dict=True, 
        zero_division=0
    )
    
    # Confusion matrix
    cm = confusion_matrix(targets, predictions)
    
    # Per-class accuracy
    per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100
    per_class_acc = np.nan_to_num(per_class_acc, nan=0.0)
    
    # Timing metrics
    avg_batch_time = np.mean(batch_times)
    throughput = total_samples / total_time  # samples/second
    avg_inference_time = avg_batch_time / max(len(targets), 1) * 1000  # ms per sample
    
    # Top-k accuracy (if applicable)
    top5_acc = 0
    if cfg.num_classes >= 5:
        top5_predictions = np.argsort(probabilities, axis=1)[:, -5:]
        top5_acc = np.mean([target in pred for target, pred in zip(targets, top5_predictions)]) * 100
    
    results = {
        'accuracy': accuracy,
        'top5_accuracy': top5_acc,
        'classification_report': report,
        'confusion_matrix': cm,
        'per_class_accuracy': per_class_acc,
        'class_names': class_names,
        'timing': {
            'total_time': total_time,
            'avg_batch_time': avg_batch_time,
            'throughput_samples_per_sec': throughput,
            'avg_inference_time_ms': avg_inference_time,
            'total_samples': total_samples
        },
        'dataset_info': {
            'dataset_type': cfg.dataset_type,
            'num_classes': cfg.num_classes,
            'num_samples': len(targets)
        }
    }
    
    return results

def save_test_results(results, predictions, targets, probabilities, cfg, output_dir, save_predictions):
    """Save comprehensive test results"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save main results
    results_summary = {
        'accuracy': float(results['accuracy']),
        'top5_accuracy': float(results['top5_accuracy']),
        'timing': results['timing'],
        'dataset_info': results['dataset_info'],
        'per_class_accuracy': {
            name: float(acc) for name, acc in zip(results['class_names'], results['per_class_accuracy'])
        }
    }
    
    with open(os.path.join(output_dir, 'test_results.json'), 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    # Save classification report
    with open(os.path.join(output_dir, 'classification_report.json'), 'w') as f:
        json.dump(results['classification_report'], f, indent=2)
    
    # Save confusion matrix plot
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        results['confusion_matrix'], 
        annot=True, 
        fmt='d', 
        cmap='Blues',
        xticklabels=results['class_names'],
        yticklabels=results['class_names']
    )
    plt.title(f'Confusion Matrix - {cfg.dataset_type.upper()}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save per-class accuracy plot
    plt.figure(figsize=(12, 6))
    bars = plt.bar(range(len(results['class_names'])), results['per_class_accuracy'])
    plt.xlabel('Classes')
    plt.ylabel('Accuracy (%)')
    plt.title(f'Per-Class Accuracy - {cfg.dataset_type.upper()}')
    plt.xticks(range(len(results['class_names'])), results['class_names'], rotation=45)
    
    # Color bars based on performance
    for i, bar in enumerate(bars):
        acc = results['per_class_accuracy'][i]
        if acc >= 90:
            bar.set_color('green')
        elif acc >= 70:
            bar.set_color('orange')
        else:
            bar.set_color('red')
    
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'per_class_accuracy.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    # Save individual predictions if requested
    if save_predictions:
        predictions_data = {
            'predictions': predictions.tolist(),
            'targets': targets.tolist(),
            'probabilities': probabilities.tolist(),
            'class_names': results['class_names']
        }
        
        with open(os.path.join(output_dir, 'predictions.json'), 'w') as f:
            json.dump(predictions_data, f, indent=2)
    
    print(f"[INFO] Test results saved to: {output_dir}")

def create_test_visualizations(model, x, cfg, output_dir):
    """Create test-specific visualizations"""
    if output_dir is None:
        return
        
    viz_dir = os.path.join(output_dir, 'test_visualizations')
    os.makedirs(viz_dir, exist_ok=True)
    
    try:
        # DDP 모델에서 원본 모델 추출
        straw_model = model.module if hasattr(model, 'module') else model
        
        # 기본 분석 대시보드
        create_analysis_dashboard(
            straw_model, x, 
            save_dir=os.path.join(viz_dir, 'test_dashboard'),
            create_individual_plots=True
        )
        
        print(f"[INFO] Test visualizations saved to: {viz_dir}")
        
    except Exception as e:
        print(f"[WARNING] Test visualization failed: {e}")

def log_to_neptune(neptune_run, results):
    """Log test results to Neptune"""
    try:
        neptune_run["test/accuracy"] = results['accuracy']
        neptune_run["test/top5_accuracy"] = results['top5_accuracy']
        neptune_run["test/throughput"] = results['timing']['throughput_samples_per_sec']
        neptune_run["test/avg_inference_time_ms"] = results['timing']['avg_inference_time_ms']
        
        # Per-class accuracy
        for i, (name, acc) in enumerate(zip(results['class_names'], results['per_class_accuracy'])):
            neptune_run[f"test/per_class_accuracy/{name}"] = acc
        
        # Classification metrics
        for class_name, metrics in results['classification_report'].items():
            if isinstance(metrics, dict) and 'f1-score' in metrics:
                neptune_run[f"test/f1_score/{class_name}"] = metrics['f1-score']
        
    except Exception as e:
        print(f"[WARNING] Neptune logging failed: {e}")

def print_results_summary(results):
    """Print comprehensive results summary"""
    print("\n" + "="*80)
    print("🎯 STRAW MODEL TEST RESULTS SUMMARY")
    print("="*80)
    
    print(f"\n📊 Overall Performance:")
    print(f"   • Test Accuracy: {results['accuracy']:.2f}%")
    if results['top5_accuracy'] > 0:
        print(f"   • Top-5 Accuracy: {results['top5_accuracy']:.2f}%")
    
    print(f"\n⚡ Performance Metrics:")
    timing = results['timing']
    print(f"   • Total Test Time: {timing['total_time']:.2f} seconds")
    print(f"   • Throughput: {timing['throughput_samples_per_sec']:.1f} samples/sec")
    print(f"   • Avg Inference Time: {timing['avg_inference_time_ms']:.2f} ms/sample")
    print(f"   • Total Samples: {timing['total_samples']:,}")
    
    print(f"\n📈 Per-Class Performance (Top 5 Best):")
    class_acc_pairs = list(zip(results['class_names'], results['per_class_accuracy']))
    top_classes = sorted(class_acc_pairs, key=lambda x: x[1], reverse=True)[:5]
    
    for name, acc in top_classes:
        print(f"   • {name}: {acc:.2f}%")
    
    print(f"\n📉 Per-Class Performance (Bottom 5):")
    bottom_classes = sorted(class_acc_pairs, key=lambda x: x[1])[:5]
    
    for name, acc in bottom_classes:
        print(f"   • {name}: {acc:.2f}%")
    
    print(f"\n🎛️  Dataset Information:")
    dataset_info = results['dataset_info']
    print(f"   • Dataset Type: {dataset_info['dataset_type']}")
    print(f"   • Number of Classes: {dataset_info['num_classes']}")
    print(f"   • Test Samples: {dataset_info['num_samples']:,}")
    
    print("="*80)

def main():
    # Parse arguments
    args = parse_args()
    
    # Load configuration
    cfg = load_config(args.cfg)
    
    # ✅ Config 기반 설정 적용 (command line이 override)
    # Output directory
    output_dir = args.output_dir or getattr(cfg, 'test_output_dir', 'test_results')
    
    # Batch size
    batch_size = args.batch_size or getattr(cfg, 'test_batch_size', cfg.batch_size)
    
    # Visualization
    visualize = args.visualize or getattr(cfg, 'test_visualize', False)
    
    # Save predictions
    save_predictions = args.save_predictions or getattr(cfg, 'test_save_predictions', False)
    
    # Number of samples
    num_samples = args.num_samples or getattr(cfg, 'test_num_samples', None)
    
    # Print banner
    print_test_banner()
    
    # DDP setup
    rank = 0
    world_size = 1
    local_rank = None
    
    if args.ddp:
        local_rank = ddp_setup()
        rank, world_size = dist.get_rank(), dist.get_world_size()
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Time steps configuration (same as train.py)
    if hasattr(cfg, 'T_train'):
        cfg.T = cfg.T_train
    if not hasattr(cfg, 'time_steps'):
        cfg.time_steps = cfg.T
    
    if rank == 0:
        print(f"[INFO] Testing on device: {device}")
        print(f"[INFO] Dataset: {cfg.dataset_type}")
        print(f"[INFO] Checkpoint: {args.checkpoint}")
        print(f"[INFO] Output directory: {output_dir}")
        print(f"[INFO] Batch size: {batch_size}")
        print(f"[INFO] Visualize: {visualize}")
        print(f"[INFO] Save predictions: {save_predictions}")
        if num_samples:
            print(f"[INFO] Sample limit: {num_samples}")
    
    # Setup Neptune
    neptune_run = setup_neptune_test(cfg, rank, args.checkpoint)
    
    # Create test data loader
    test_loader, test_sampler = get_test_loader(
        cfg, distributed=args.ddp, rank=rank, world_size=world_size, 
        batch_size=batch_size
    )
    
    # Create model (same as train.py)
    model = create_model(cfg).to(device)
    
    # ✅ 수정: DDP 래핑 전에 체크포인트 로딩 (is_ddp=False)
    epoch, best_acc = load_checkpoint(model, args.checkpoint, device, is_ddp=False)
    
    # ✅ 수정: DDP 래핑은 체크포인트 로딩 후에
    if args.ddp:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(
            model, 
            device_ids=[local_rank], 
            find_unused_parameters=True,
            broadcast_buffers=False,
            bucket_cap_mb=25  # ✅ 메모리 최적화
        )
    
    # Model info
    if rank == 0:
        total_params = sum(p.numel() for p in model.parameters())
        print(f"[INFO] Model parameters: {total_params:,}")
        print(f"[INFO] Loaded from epoch: {epoch}")
        print(f"[INFO] Training best accuracy: {best_acc}")
    
    # Create output directory
    if rank == 0:
        os.makedirs(output_dir, exist_ok=True)
    
    # ✅ DDP 동기화
    if args.ddp:
        dist.barrier()
    
    # Run evaluation
    if rank == 0:
        print(f"\n🚀 Starting model evaluation...")
    
    try:
        results = evaluate_model(
            model=model,
            test_loader=test_loader,
            device=device,
            cfg=cfg,
            rank=rank,
            neptune_run=neptune_run,
            save_predictions=save_predictions,
            visualize=visualize,
            output_dir=output_dir,
            num_samples=num_samples
        )
        
        # Print results summary (rank 0 only)
        if rank == 0 and results is not None:
            print_results_summary(results)
        
    except Exception as e:
        print(f"[ERROR] Evaluation failed: {e}")
        raise
    finally:
        # ✅ 안전한 정리
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Neptune cleanup
        if neptune_run is not None and rank == 0:
            try:
                neptune_run["status"] = "completed"
                neptune_run.stop()
                print(f"🌊 Neptune test run completed")
            except Exception as e:
                print(f"[WARNING] Neptune cleanup failed: {e}")
        
        # DDP cleanup
        if args.ddp:
            try:
                cleanup()
            except Exception as e:
                print(f"[WARNING] DDP cleanup failed: {e}")
    
    if rank == 0:
        print(f"\n✅ Testing completed successfully!")
        print(f"📁 Results saved to: {output_dir}")

if __name__ == '__main__':
    main()
