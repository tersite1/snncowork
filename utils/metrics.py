from collections import defaultdict, deque
import torch
import torch.distributed as dist
import time
import datetime
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, classification_report
from typing import List, Dict, Optional, Tuple


class SmoothedValue(object):
    """Track a series of values and provide access to smoothed values over a window or the global average."""
    def __init__(self, window_size=20, fmt=None):
        if fmt is None:
            fmt = "{median:.4f} ({global_avg:.4f})"
        self.deque = deque(maxlen=window_size)
        self.total = 0.0
        self.count = 0
        self.fmt = fmt

    def update(self, value, n=1):
        self.deque.append(value)
        self.total += value * n
        self.count += n

    def synchronize_between_processes(self):
        if not is_dist_avail_and_initialized():
            return
        t = torch.tensor([self.count, self.total], dtype=torch.float64, device='cuda')
        dist.barrier()
        dist.all_reduce(t)
        self.count = int(t[0].item())
        self.total = t[1].item()

    @property
    def median(self):
        d = torch.tensor(list(self.deque))
        return d.median().item()

    @property
    def avg(self):
        d = torch.tensor(list(self.deque), dtype=torch.float32)
        return d.mean().item()

    @property
    def global_avg(self):
        return self.total / max(1, self.count)

    @property
    def max(self):
        return max(self.deque)

    @property
    def value(self):
        return self.deque[-1]

    def __str__(self):
        return self.fmt.format(
            median=self.median, avg=self.avg,
            global_avg=self.global_avg, max=self.max,
            value=self.value
        )


class MetricLogger(object):
    def __init__(self, delimiter="\t"):
        self.meters = defaultdict(SmoothedValue)
        self.delimiter = delimiter

    def update(self, **kwargs):
        for k, v in kwargs.items():
            v = v.item() if isinstance(v, torch.Tensor) else v
            assert isinstance(v, (float, int))
            self.meters[k].update(v)

    def __getattr__(self, name):
        if name in self.meters:
            return self.meters[name]
        raise AttributeError(f"'MetricLogger' object has no attribute '{name}'")

    def __str__(self):
        return self.delimiter.join(
            f"{name}: {str(meter)}" for name, meter in self.meters.items()
        )

    def synchronize_between_processes(self):
        for meter in self.meters.values():
            meter.synchronize_between_processes()

    def add_meter(self, name, meter):
        self.meters[name] = meter

    def log_every(self, iterable, print_freq, header=None):
        i = 0
        header = header or ''
        start_time = time.time()
        end = time.time()
        iter_time = SmoothedValue(fmt='{avg:.4f}')
        data_time = SmoothedValue(fmt='{avg:.4f}')
        space_fmt = ':' + str(len(str(len(iterable)))) + 'd'
        log_fmt = self.delimiter.join([
            header,
            f"[{{0{space_fmt}}}/{{1}}]",
            "eta: {eta}",
            "{meters}",
            "time: {time}",
            "data: {data}",
            "max mem: {memory:.0f}" if torch.cuda.is_available() else ""
        ])
        MB = 1024.0 * 1024.0

        for obj in iterable:
            data_time.update(time.time() - end)
            yield obj
            iter_time.update(time.time() - end)
            if i % print_freq == 0:
                eta = iter_time.global_avg * (len(iterable) - i)
                eta_str = str(datetime.timedelta(seconds=int(eta)))
                memory = torch.cuda.max_memory_allocated() / MB if torch.cuda.is_available() else 0
                print(log_fmt.format(
                    i, len(iterable), eta=eta_str,
                    meters=str(self), time=str(iter_time),
                    data=str(data_time), memory=memory
                ))
            i += 1
            end = time.time()

        total_time = time.time() - start_time
        print(f"{header} Total time: {str(datetime.timedelta(seconds=int(total_time)))}")


# ✅ 기존 accuracy 함수 (유지)
def accuracy(output, target, topk=(1,)):
    """Compute the top-k accuracy"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)  # [k, B]
        pred = pred.t()  # [k, B] → [B, k]
        correct = pred.eq(target.view(1, -1).expand_as(pred))  # [k, B]

        return [correct[:k].reshape(-1).float().sum(0) * 100.0 / batch_size for k in topk]


# ✅ 새로 추가: ImageNet 전용 메트릭 함수들
def top1_accuracy(output, target):
    """Compute top-1 accuracy (ImageNet standard)"""
    return accuracy(output, target, topk=(1,))[0]


def top5_accuracy(output, target):
    """Compute top-5 accuracy (ImageNet standard)"""
    return accuracy(output, target, topk=(5,))[0]


def top1_top5_accuracy(output, target):
    """Compute both top-1 and top-5 accuracy"""
    acc1, acc5 = accuracy(output, target, topk=(1, 5))
    return acc1, acc5


def precision_recall_f1(output, target, num_classes=None, average='macro'):
    """Compute precision, recall, and F1-score"""
    with torch.no_grad():
        # Get predictions
        _, pred = output.max(dim=1)
        
        # Convert to numpy for sklearn
        pred_np = pred.cpu().numpy()
        target_np = target.cpu().numpy()
        
        # Handle multiclass scenario
        if num_classes is None:
            num_classes = max(pred_np.max(), target_np.max()) + 1
        
        # Compute metrics
        precision = precision_score(target_np, pred_np, average=average, zero_division=0)
        recall = recall_score(target_np, pred_np, average=average, zero_division=0)
        f1 = f1_score(target_np, pred_np, average=average, zero_division=0)
        
        return precision * 100.0, recall * 100.0, f1 * 100.0


def per_class_accuracy(output, target, num_classes):
    """Compute per-class accuracy"""
    with torch.no_grad():
        _, pred = output.max(dim=1)
        pred_np = pred.cpu().numpy()
        target_np = target.cpu().numpy()
        
        per_class_acc = []
        for class_id in range(num_classes):
            class_mask = (target_np == class_id)
            if class_mask.sum() > 0:
                class_correct = (pred_np[class_mask] == target_np[class_mask]).sum()
                class_acc = class_correct / class_mask.sum() * 100.0
            else:
                class_acc = 0.0
            per_class_acc.append(class_acc)
        
        return per_class_acc


# ✅ 새로 추가: ImageNet 평가 전용 클래스
class ImageNetEvaluator(object):
    """ImageNet evaluation with comprehensive metrics"""
    
    def __init__(self, num_classes=1000):
        self.num_classes = num_classes
        self.reset()
    
    def reset(self):
        """Reset all accumulated metrics"""
        self.all_predictions = []
        self.all_targets = []
        self.total_samples = 0
        
    def update(self, output, target):
        """Update with batch predictions"""
        _, pred = output.max(dim=1)
        
        self.all_predictions.extend(pred.cpu().numpy().tolist())
        self.all_targets.extend(target.cpu().numpy().tolist())
        self.total_samples += target.size(0)
    
    def compute_metrics(self) -> Dict[str, float]:
        """Compute all ImageNet metrics"""
        if len(self.all_predictions) == 0:
            return {}
        
        pred_array = np.array(self.all_predictions)
        target_array = np.array(self.all_targets)
        
        # Basic accuracy
        correct = (pred_array == target_array).sum()
        top1_acc = correct / len(pred_array) * 100.0
        
        # Per-class accuracy
        per_class_acc = []
        for class_id in range(self.num_classes):
            class_mask = (target_array == class_id)
            if class_mask.sum() > 0:
                class_correct = (pred_array[class_mask] == target_array[class_mask]).sum()
                class_acc = class_correct / class_mask.sum() * 100.0
            else:
                class_acc = 0.0
            per_class_acc.append(class_acc)
        
        # Precision, Recall, F1
        precision = precision_score(target_array, pred_array, average='macro', zero_division=0) * 100.0
        recall = recall_score(target_array, pred_array, average='macro', zero_division=0) * 100.0
        f1 = f1_score(target_array, pred_array, average='macro', zero_division=0) * 100.0
        
        return {
            'top1_accuracy': top1_acc,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'mean_per_class_accuracy': np.mean(per_class_acc),
            'total_samples': self.total_samples
        }
    
    def get_classification_report(self) -> str:
        """Get detailed classification report"""
        if len(self.all_predictions) == 0:
            return "No predictions available"
        
        pred_array = np.array(self.all_predictions)
        target_array = np.array(self.all_targets)
        
        return classification_report(
            target_array, pred_array,
            labels=list(range(self.num_classes)),
            zero_division=0
        )


# ✅ 새로 추가: 배치별 메트릭 계산 헬퍼
def compute_batch_metrics(output, target, topk=(1, 5)):
    """Compute comprehensive metrics for a single batch"""
    batch_size = target.size(0)
    
    # Top-k accuracies
    acc_results = accuracy(output, target, topk=topk)
    
    # Precision, Recall, F1
    try:
        precision, recall, f1 = precision_recall_f1(output, target)
    except:
        precision = recall = f1 = 0.0
    
    metrics = {
        'batch_size': batch_size,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }
    
    # Add top-k accuracies
    for i, k in enumerate(topk):
        metrics[f'top{k}_accuracy'] = acc_results[i].item()
    
    return metrics


# ✅ 새로 추가: TTA (Test Time Augmentation) 메트릭
def tta_accuracy(outputs_list, target, topk=(1, 5)):
    """Compute accuracy with TTA (multiple predictions per sample)"""
    # Average predictions from multiple augmentations
    avg_output = torch.stack(outputs_list).mean(dim=0)
    return accuracy(avg_output, target, topk=topk)


# --- distributed helper ---
def is_dist_avail_and_initialized():
    return dist.is_available() and dist.is_initialized()


# ✅ 새로 추가: 메트릭 유틸리티 함수들
def format_metrics(metrics_dict: Dict[str, float], precision: int = 2) -> str:
    """Format metrics dictionary for pretty printing"""
    formatted = []
    for key, value in metrics_dict.items():
        if isinstance(value, float):
            formatted.append(f"{key}: {value:.{precision}f}")
        else:
            formatted.append(f"{key}: {value}")
    return " | ".join(formatted)


def save_metrics_to_file(metrics_dict: Dict[str, float], filepath: str):
    """Save metrics to file"""
    import json
    with open(filepath, 'w') as f:
        json.dump(metrics_dict, f, indent=2)


def load_metrics_from_file(filepath: str) -> Dict[str, float]:
    """Load metrics from file"""
    import json
    with open(filepath, 'r') as f:
        return json.load(f)
