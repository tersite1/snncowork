from collections import defaultdict, deque
import torch
import torch.distributed as dist
import time
import datetime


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


def accuracy(output, target, topk=(1,)):
    """Compute the top-k accuracy"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, dim=1, largest=True, sorted=True)  # [k, B]
        pred = pred.t()  # [k, B] → [B, k]
        correct = pred.eq(target.view(1, -1).expand_as(pred))  # [k, B]

        return [correct[:k].reshape(-1).float().sum(0) * 100.0 / batch_size for k in topk]


# --- distributed helper ---

def is_dist_avail_and_initialized():
    return dist.is_available() and dist.is_initialized()
