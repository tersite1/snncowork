import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from typing import List, Tuple, Dict, Optional, NamedTuple
import math
import numpy as np
from torch import Tensor # ★ 이 줄 추가
from typing import Callable
# SpikingJelly timing_based 모듈로 변경
from spikingjelly.activation_based import layer
from spikingjelly.activation_based import surrogate
from spikingjelly.activation_based import neuron
from spikingjelly.activation_based import functional  # reset_net 등 기능
from abc import abstractmethod

from spikingjelly.activation_based.base import MemoryModule
from spikingjelly.activation_based import base

class BaseNode(base.MemoryModule):
    def __init__(self, v_threshold: float = 1., v_reset: Optional[float] = 0.,
                 surrogate_function: Callable = surrogate.Sigmoid(), detach_reset: bool = False,
                 step_mode='s', backend='torch', store_v_seq: bool = False):

        assert isinstance(v_reset, float) or v_reset is None
        assert isinstance(v_threshold, float)
        assert isinstance(detach_reset, bool)
        super().__init__()

        if v_reset is None:
            self.register_memory('v', 0.)
        else:
            self.register_memory('v', v_reset)

        self.v_threshold = v_threshold
        self.v_reset = v_reset

        self.detach_reset = detach_reset
        self.surrogate_function = surrogate_function

        self.step_mode = step_mode
        self.backend = backend

        self.store_v_seq = store_v_seq

        # used in lava_exchange
        self.lava_s_cale = 1 << 6

        # used for cupy backend
        self.forward_kernel = None
        self.backward_kernel = None

    @property
    def store_v_seq(self):
        return self._store_v_seq

    @store_v_seq.setter
    def store_v_seq(self, value: bool):
        self._store_v_seq = value
        if value:
            if not hasattr(self, 'v_seq'):
                self.register_memory('v_seq', None)

    @staticmethod
    @torch.jit.script
    def jit_hard_reset(v: torch.Tensor, spike: torch.Tensor, v_reset: float):
        v = (1. - spike) * v + spike * v_reset
        return v

    @staticmethod
    @torch.jit.script
    def jit_soft_reset(v: torch.Tensor, spike: torch.Tensor, v_threshold: float):
        v = v - spike * v_threshold
        return v

    @abstractmethod
    def neuronal_charge(self, x: torch.Tensor):
        """
         * :ref:`API in English <BaseNode.neuronal_charge-en>`

        .. _BaseNode.neuronal_charge-cn:

        定义神经元的充电差分方程。子类必须实现这个函数。

        * :ref:`中文API <BaseNode.neuronal_charge-cn>`

        .. _BaseNode.neuronal_charge-en:


        Define the charge difference equation. The sub-class must implement this function.
        """
        raise NotImplementedError

    def neuronal_fire(self):
        """
        * :ref:`API in English <BaseNode.neuronal_fire-en>`

        .. _BaseNode.neuronal_fire-cn:

        根据当前神经元的电压、阈值，计算输出脉冲。

        * :ref:`中文API <BaseNode.neuronal_fire-cn>`

        .. _BaseNode.neuronal_fire-en:


        Calculate out spikes of neurons by their current membrane potential and threshold voltage.
        """

        return self.surrogate_function(self.v - self.v_threshold)

    def neuronal_reset(self, spike):
        """
        * :ref:`API in English <BaseNode.neuronal_reset-en>`

        .. _BaseNode.neuronal_reset-cn:

        根据当前神经元释放的脉冲，对膜电位进行重置。

        * :ref:`中文API <BaseNode.neuronal_reset-cn>`

        .. _BaseNode.neuronal_reset-en:


        Reset the membrane potential according to neurons' output spikes.
        """
        if self.detach_reset:
            spike_d = spike.detach()
        else:
            spike_d = spike

        if self.v_reset is None:
            # soft reset
            self.v = self.jit_soft_reset(self.v, spike_d, self.v_threshold)

        else:
            # hard reset
            self.v = self.jit_hard_reset(self.v, spike_d, self.v_reset)

    def extra_repr(self):
        return f'v_threshold={self.v_threshold}, v_reset={self.v_reset}, detach_reset={self.detach_reset}, step_mode={self.step_mode}, backend={self.backend}'

    def single_step_forward(self, x: torch.Tensor):
        """

        * :ref:`API in English <BaseNode.single_step_forward-en>`

        .. _BaseNode.single_step_forward-cn:

        :param x: 输入到神经元的电压增量
        :type x: torch.Tensor

        :return: 神经元的输出脉冲
        :rtype: torch.Tensor

        按照充电、放电、重置的顺序进行前向传播。

        * :ref:`中文API <BaseNode.single_step_forward-cn>`

        .. _BaseNode.single_step_forward-en:

        :param x: increment of voltage inputted to neurons
        :type x: torch.Tensor

        :return: out spikes of neurons
        :rtype: torch.Tensor

        Forward by the order of `neuronal_charge`, `neuronal_fire`, and `neuronal_reset`.

        """
        self.v_float_to_tensor(x)
        self.neuronal_charge(x)
        spike = self.neuronal_fire()
        self.neuronal_reset(spike)
        return spike

    def multi_step_forward(self, x_seq: torch.Tensor):
        T = x_seq.shape[0]
        y_seq = []
        if self.store_v_seq:
            v_seq = []
        for t in range(T):
            y = self.single_step_forward(x_seq[t])
            y_seq.append(y)
            if self.store_v_seq:
                v_seq.append(self.v)

        if self.store_v_seq:
            self.v_seq = torch.stack(v_seq)

        return torch.stack(y_seq)

    def v_float_to_tensor(self, x: torch.Tensor):
        if isinstance(self.v, float):
            v_init = self.v
            self.v = torch.full_like(x.data, v_init)

        else:
            # ─── NEW: 해상도 / 배치 크기 변했으면 텐서 새로 만들기 ───
            if self.v.shape != x.shape:
                self.v = torch.zeros_like(x.data)


class PLIFNode(BaseNode, base.MemoryModule):
    """
    Parametric Leaky Integrate-and-Fire (PLIF) 뉴런 모델입니다.
    채널별로 학습 가능한 시간 상수(tau)와 임계값(v_threshold)을 가집니다.
    평가 시 스파이크 발생을 로깅하는 기능을 포함합니다.
    """
    def __init__(
        self,
        out_channels: int,
        init_tau_mean: float = 2.0,
        init_tau_std: float = 0.5,
        v_threshold_mean: float = 0.05,
        v_threshold_std: float = 0.02,
        decay_input: bool = True,
        v_reset: Optional[float] = 0.,
        surrogate_function: Callable = surrogate.Sigmoid(alpha=2.0),
        detach_reset: bool = False,
        step_mode='s',
        backend='torch',
        store_v_seq: bool = False,
        # 평가 시 스파이크 로깅을 활성화하는 플래그
        log_spikes: bool = False,
    ):
        # BaseNode 초기화 시 v_threshold는 임시값(1.0)으로 설정 후,
        # 아래에서 채널별 학습 가능한 파라미터로 덮어씁니다.
        super().__init__(
            v_threshold=1.0,
            v_reset=v_reset,
            surrogate_function=surrogate_function,
            detach_reset=detach_reset,
            step_mode=step_mode,
            backend=backend,
            store_v_seq=store_v_seq
        )

        self.decay_input = decay_input
        self.out_channels = out_channels

        # 채널별 시간 상수(tau)를 정규분포에서 랜덤 초기화
        init_tau = torch.normal(mean=init_tau_mean, std=init_tau_std, size=(out_channels,))
        init_tau = torch.clamp(init_tau, min=1.01) # tau는 1보다 커야 합니다.
        init_w = -torch.log(init_tau - 1.0)
        self.w = nn.Parameter(init_w) # 학습 가능한 파라미터로 등록

        # 채널별 임계값(v_threshold)을 정규분포에서 랜덤 초기화
        v_thr = torch.normal(mean=v_threshold_mean, std=v_threshold_std, size=(out_channels,))
        self.v_threshold = nn.Parameter(v_thr) # 학습 가능한 파라미터로 등록

        # --- 로깅을 위한 변수 초기화 ---
        self.log_spikes = log_spikes
        self.spike_log = []
        self.timestep_timing_variances = []
        self.timestep_interval_variances = []
        # ---

    def reset_logging(self):
        """평가 시 수집된 로깅 데이터를 리셋합니다."""
        self.spike_log = []
        self.timestep_timing_variances = []
        self.timestep_interval_variances = []

    def neuronal_charge(self, x: torch.Tensor):
        """뉴런의 막 전위(membrane potential)를 업데이트합니다."""
        # 학습된 w 파라미터로부터 시간 상수(tau)의 역수를 계산합니다.
        tau_inv = self.w.sigmoid().view(1, -1, *([1] * (x.ndim - 2)))
        
        if self.decay_input:
            if self.v_reset is None or self.v_reset == 0.:
                # 입력(x)과 막 전위(v)의 차이를 기반으로 v를 업데이트합니다.
                self.v = self.v + (x - self.v) * tau_inv
            else:
                # 리셋 전위(v_reset)를 고려하여 v를 업데이트합니다.
                self.v = self.v + (x - (self.v - self.v_reset)) * tau_inv
        else:
            if self.v_reset is None or self.v_reset == 0.:
                # v를 감쇠시키고 입력을 더합니다.
                self.v = self.v * (1. - tau_inv) + x
            else:
                # 리셋 전위를 고려하여 v를 감쇠시키고 입력을 더합니다.
                self.v = self.v - (self.v - self.v_reset) * tau_inv + x
    
    def neuronal_fire(self):
        """막 전위가 채널별 임계값을 초과하면 스파이크를 발생시킵니다."""
        # 채널별 임계값을 입력 텐서의 차원에 맞게 변환합니다.
        v_thr = self.v_threshold.view(1, -1, *([1] * (self.v.ndim - 2)))
        # Surrogate gradient 함수를 사용하여 스파이크를 생성합니다.
        return self.surrogate_function(self.v - v_thr)

    def neuronal_reset(self, spike: torch.Tensor):
        """스파이크 발생 후 막 전위를 리셋합니다."""
        if self.detach_reset:
            spike_d = spike.detach()
        else:
            spike_d = spike

        if self.v_reset is None:
            # Soft reset: 스파이크가 발생한 뉴런의 막 전위에서 임계값만큼 빼줍니다.
            v_thr = self.v_threshold.view(1, -1, *([1] * (self.v.ndim - 2)))
            self.v = self.v - spike_d * v_thr
        else:
            # Hard reset: 스파이크가 발생한 뉴런의 막 전위를 v_reset 값으로 설정합니다.
            self.v = self.jit_hard_reset(self.v, spike_d, self.v_reset)

    def single_step_forward(self, x: torch.Tensor):
        """
        단일 타임스텝에 대한 forward pass를 수행하고, 필요 시 스파이크를 로깅합니다.
        이 함수는 BaseNode의 multi_step_forward에 의해 반복적으로 호출됩니다.
        """
        self.v_float_to_tensor(x)
        self.neuronal_charge(x)
        spike = self.neuronal_fire()
        self.neuronal_reset(spike)

        # --- 스파이크 데이터 로깅 ---
        if self.log_spikes:
            self.spike_log.append(spike.detach())
        # ---
        
        return spike

    def v_float_to_tensor(self, x: torch.Tensor):
        """
        막 전위(v)를 입력 텐서(x)와 동일한 모양의 텐서로 변환하고,
        해상도 변경에 대응합니다.
        """
        if isinstance(self.v, float):
            v_init = self.v
            self.v = torch.full_like(x.data, v_init)
        elif self.v.shape != x.shape:
            # 입력의 해상도가 변경된 경우
            if self.v.numel() > 0:
                # 기존 막 전위의 채널별 평균을 계산하여 새로운 해상도에 적용
                channel_means = self.v.mean(dim=(-2, -1), keepdim=True)
                self.v = channel_means.expand_as(x.data)
            else:
                # v가 비어있는 경우, 0으로 채워진 텐서를 생성
                self.v = torch.zeros_like(x.data)

    def extra_repr(self):
        """모델 출력 시 추가 정보를 제공합니다."""
        with torch.no_grad():
            tau = 1.0 / self.w.sigmoid() + 1.0
            return super().extra_repr() + f', tau ~ {tau.mean().item():.2f}'




        
# ================== SNN 표준 클램핑 설정 ==================
STANDARD_CLAMP_RANGES = {
    "spike_rate": (0.0, 2.0),  # 스파이크 비율 [0, 1]
    "membrane": (-5.0, 5.0),   # 멤브레인 전위 [-2, 2]
    "input": (0.0, 2.0),       # 입력값 [0, 1]
    "logits": (-50.0, 50.0),   # 로짓 [-20, 20]
    "weights": (-2.0, 2.0),    # 가중치 [-1, 1]
    "features": (-10.0, 10.0)    # 특징 [-5, 5]
}

def standard_snn_clamp(x, tensor_type="activation"):
    """SNN 표준에 맞는 관대한 클램핑 함수"""
    if tensor_type in STANDARD_CLAMP_RANGES:
        min_val, max_val = STANDARD_CLAMP_RANGES[tensor_type]
        return torch.clamp(x, min=min_val, max=max_val)
    else:
        return x

# ================== 전역 디버깅 시스템 ==================
DEBUG = True
BATCH_COUNT = 0

def dprint(msg):
    """분산 환경에서 rank 0 프로세스만 디버그 메시지를 출력합니다."""
    if DEBUG and (not dist.is_initialized() or dist.get_rank() == 0):
        print(msg)

def set_debug_mode(enabled: bool):
    global DEBUG
    DEBUG = enabled
    if enabled:
        torch.autograd.set_detect_anomaly(True)
    dprint(f"[INFO] Debug mode {'enabled' if enabled else 'disabled'}")

def print_tensor_stats(tensor: torch.Tensor, name: str, detailed: bool = False):
    """텐서 통계 출력 함수 (관대한 클램핑 적용)"""
    if not DEBUG:
        return
    
    if tensor is None:
        dprint(f"[STATS] {name}: None")
        return
    
    with torch.no_grad():
        # dtype 확인 및 변환
        original_dtype = tensor.dtype
        if tensor.dtype not in [torch.float32, torch.float64]:
            tensor_float = tensor.float()
        else:
            tensor_float = tensor
        
        # 기본 통계
        mean_val = tensor_float.mean().item()
        std_val = tensor_float.std().item()
        min_val = tensor_float.min().item()
        max_val = tensor_float.max().item()
        nonzero_ratio = (tensor_float != 0).float().mean().item()
        
        dprint(f"[STATS] {name}:")
        dprint(f"  Shape: {tensor.shape}, Dtype: {original_dtype}")
        dprint(f"  Mean: {mean_val:.6f}, Std: {std_val:.6f}")
        dprint(f"  Min: {min_val:.6f}, Max: {max_val:.6f}")
        dprint(f"  NonZero Ratio: {nonzero_ratio:.4f} ({nonzero_ratio*100:.2f}%)")
        
        if detailed:
            if tensor_float.numel() > 0:
                try:
                    q25 = torch.quantile(tensor_float.flatten(), 0.25).item()
                    q50 = torch.quantile(tensor_float.flatten(), 0.50).item()
                    q75 = torch.quantile(tensor_float.flatten(), 0.75).item()
                    dprint(f"  Quantiles - Q25: {q25:.6f}, Q50: {q50:.6f}, Q75: {q75:.6f}")
                except Exception as e:
                    dprint(f"  Quantiles - Error: {e}")
        
        # NaN/Inf 체크 (경고만, 강제 수정 안함)
        nan_count = torch.isnan(tensor_float).sum().item()
        inf_count = torch.isinf(tensor_float).sum().item()
        if nan_count > 0 or inf_count > 0:
            dprint(f"  WARNING: NaN count: {nan_count}, Inf count: {inf_count}")

def print_spike_analysis(spike_tensor: torch.Tensor, name: str):
    """스파이크 텐서 전용 분석 함수"""
    if not DEBUG or spike_tensor is None:
        return
    
    with torch.no_grad():
        if spike_tensor.dtype not in [torch.float32, torch.float64]:
            spike_float = spike_tensor.float()
        else:
            spike_float = spike_tensor
        
        total_spikes = spike_float.sum().item()
        spike_rate = spike_float.mean().item()
        
        if spike_float.dim() == 5:  # [T, B, C, H, W]
            T, B, C, H, W = spike_float.shape
            temporal_activity = spike_float.sum(dim=(1,2,3,4))
            spatial_activity = spike_float.sum(dim=(0,1,2))
            channel_activity = spike_float.sum(dim=(0,1,3,4))
            
            dprint(f"[SPIKE_ANALYSIS] {name}:")
            dprint(f"  Shape: {spike_tensor.shape}, Dtype: {spike_tensor.dtype}")
            dprint(f"  Total Spikes: {total_spikes}")
            dprint(f"  Spike Rate: {spike_rate:.6f}")
            dprint(f"  Temporal Activity (first 5 steps): {temporal_activity[:5].tolist()}")
            dprint(f"  Channel Activity Range: {channel_activity.min().item():.2f} - {channel_activity.max().item():.2f}")
            dprint(f"  Spatial Activity Center: {spatial_activity[H//2, W//2].item():.2f}")
        else:
            print_tensor_stats(spike_tensor, name)

def reset_batch_counter():
    """배치 카운터 리셋"""
    global BATCH_COUNT
    BATCH_COUNT = 0
    dprint("[INFO] Batch counter reset")

# ================== 핵심 데이터 구조 ==================
class SpikeInfo(NamedTuple):
    firing_rate: torch.Tensor
    timing_map: torch.Tensor
    spike_history: Optional[torch.Tensor]
    spatial_coords: Optional[torch.Tensor]
    semantic_type: str
    resolution_level: int
    grid_size: Optional[Tuple[int,int]] = None
    interval_map: Optional[torch.Tensor] = None
    burst_map: Optional[torch.Tensor] = None
    membrane_state: Optional[torch.Tensor] = None

# ================== 관대한 Surrogate Gradient ==================
class ImprovedSpikeFunction(torch.autograd.Function):
    """관대한 클램핑을 적용한 Surrogate Gradient"""
    
    @staticmethod
    def forward(ctx, input_tensor: torch.Tensor, threshold: torch.Tensor, surrogate_type: str = 'super_spike', temperature: float = 0.5):
        ctx.save_for_backward(input_tensor, threshold)
        ctx.surrogate_type = surrogate_type
        ctx.temperature = temperature
        spikes = (input_tensor >= threshold).float()
        return spikes
    
    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        input_tensor, threshold = ctx.saved_tensors
        surrogate_type = ctx.surrogate_type
        temperature = ctx.temperature
        
        diff = input_tensor - threshold
        
        if surrogate_type == 'gaussian':
            sigma = 0.5 / (temperature + 1e-8)
            normalized_diff = diff / (sigma + 1e-8)
            grad_input = grad_output * torch.exp(-0.5 * normalized_diff ** 2) / (sigma * math.sqrt(2 * math.pi) + 1e-8)
        elif surrogate_type == 'super_spike':
            beta = 0.5 * temperature
            abs_diff = torch.abs(diff)
            grad_input = grad_output * beta / ((1 + beta * abs_diff) ** 2 + 1e-8)
        else:  # triangular
            alpha = 1.0 / (temperature + 1e-8)
            abs_diff = torch.abs(diff)
            grad_input = grad_output * torch.clamp(alpha - abs_diff / (alpha + 1e-8), min=0)
        
        # 관대한 gradient 클램핑
        grad_input = standard_snn_clamp(grad_input, "features")
        grad_input = torch.clamp(grad_input, -0.5, 0.5)
        
        return grad_input, None, None, None


# ================== Norm2dSmart ==================

class Norm2dSmart(nn.Module):
    def __init__(self, num_channels, spike_input=True, norm_type="batch", num_groups=32):
        super().__init__()
        self.spike_input = spike_input
        self.norm_type = norm_type.lower()
        self.num_channels = num_channels
        
        if self.norm_type.startswith("batch"):
            # Use BatchNorm2d with standard parameters
            self.norm = nn.BatchNorm2d(num_channels, eps=1e-3, momentum=0.1, affine=True, track_running_stats=True)
        elif self.norm_type.startswith("group"):
            # GroupNorm setup with adaptive group calculation
            if num_channels >= 64:
                groups = min(16, num_channels // 4)
            elif num_channels >= 32:
                groups = min(8, num_channels // 4)
            else:
                groups = min(4, num_channels)
            
            eps = 1e-2 if spike_input else 1e-3
            self.norm = nn.GroupNorm(groups, num_channels, eps=eps, affine=True)
        else:
            # For any other norm_type or "identity", use Identity
            self.norm = nn.Identity()

    def forward(self, x):
        # NaN check
        if torch.isnan(x).any():
            print("Warning: NaN detected in input to normalization")
            x = torch.nan_to_num(x, nan=0.0)
        
        if isinstance(self.norm, nn.Identity):
            return x
        
        if self.norm_type.startswith("batch"):
            if x.dim() == 5:
                # Use spikingjelly functional for 5D tensor [T, N, C, H, W]
                return functional.seq_to_ann_forward(x, self.norm)
            elif x.dim() == 4:
                # Direct BatchNorm for 4D tensor [N, C, H, W]
                return self.norm(x)
            else:
                raise ValueError(f"Expected 4D or 5D tensor, got {x.dim()}D tensor")
        else:
            # GroupNorm or other normalization
            if x.dim() == 5:
                T, N, C, H, W = x.shape
                x = x.view(T * N, C, H, W)
                x = self.norm(x)
                x = x.view(T, N, C, H, W)
                return x
            elif x.dim() == 4:
                return self.norm(x)
            else:
                raise ValueError(f"Expected 4D or 5D tensor, got {x.dim()}D tensor")
        
        # Output NaN check
        if torch.isnan(x).any():
            print("Warning: NaN detected in normalization output")
            x = torch.nan_to_num(x, nan=0.0)
        
        return x


# ================== ✅ 토큰 수 최적화된 SENC 클래스 ==================
class SENC(nn.Module):
    """
    🔥 Multi‑Scale Pyramid SENC with Enhanced Timing‑Variance Preservation
    Pyramid : 128 → 96 → 64 → 32 → 16  (final 256 tokens, 16×16 grid)
    Fallback: 128 → 32 → 16 → 16      (final 256 tokens, 16×16 grid)
    """

    # ────────────────────────── utility ──────────────────────────
    def _rand(self, mu, sigma):
        return torch.randn(1).item() * sigma + mu

    def _lif_cfg(
        self, out_channels: int,
        tau_mu: float = 2.0, tau_std: float = 0.4,
        thr_mu: float = 1.0,  thr_std: float = 0.1
    ):
        """channel‑wise randomised PLIF hyper‑parameters"""
        return dict(
            out_channels        = out_channels,
            init_tau_mean       = tau_mu,
            init_tau_std        = tau_std,
            v_threshold_mean    = thr_mu,
            v_threshold_std     = thr_std,
            decay_input         = True,
            v_reset             = 0.0,
            detach_reset        = True,
            surrogate_function  = surrogate.Sigmoid(alpha=2.0)
        )


    # ────────────────────────── init ──────────────────────────
    def __init__(
        self,
        in_channels : int  = 2,
        embed_dim   : int  = 256,
        input_size  : int  = 128,
        time_steps  : int  = 16,
        final_tokens: int  = 256,
        use_pyramid : bool = True
    ):
        super().__init__()

        # basic attrs
        self.T               = time_steps
        self.embed_dim       = embed_dim
        self.input_size      = input_size
        self.use_pyramid     = use_pyramid
        self.final_tokens    = final_tokens
        self.final_grid_size = int(final_tokens ** .5)   # 16 for 256 tok

        # ────────────────── 1. Pyramid encoder ──────────────────
        if use_pyramid:
            # 1‑A. Patch embed 128→96 , C:in → embed/8   (threshold ↓ 낮춤)
            patch_channels = embed_dim // 8
            self.patch_conv = layer.SeqToANNContainer(
                nn.Conv2d(in_channels, patch_channels, 3, 1, 1, bias=False)
            )
            self.patch_pool = layer.SeqToANNContainer(nn.AdaptiveAvgPool2d(96))

            # ★ patch 단계만 thr_mu=0.15, thr_std=0.05
            self.patch_lif  = PLIFNode(
                **self._lif_cfg(patch_channels, thr_mu=.15, thr_std=.05),
                step_mode='m'
            )

            # 1‑B. stage‑1 96→64 , C:embed/8→embed/4
            self.conv1 = layer.SeqToANNContainer(
                nn.Conv2d(patch_channels, embed_dim // 4, 3, 1, 1, bias=False),
                Norm2dSmart(embed_dim // 4, spike_input=False).norm
            )
            self.lif1 = PLIFNode(
                **self._lif_cfg(embed_dim // 4),
                step_mode='m'
            )
            self.res_conv1 = layer.SeqToANNContainer(
                nn.Conv2d(patch_channels, embed_dim // 4, 1, bias=False),
                Norm2dSmart(embed_dim // 4, spike_input=False).norm
            )
            self.pool1 = layer.SeqToANNContainer(nn.AdaptiveAvgPool2d(64))

            # 1‑C. stage‑2 64→32 , C:embed/4→embed/2
            self.conv2 = layer.SeqToANNContainer(
                nn.Conv2d(embed_dim // 4, embed_dim // 2, 3, 1, 1, bias=False),
                Norm2dSmart(embed_dim // 2, spike_input=False).norm
            )
            self.lif2 = PLIFNode(
                **self._lif_cfg(embed_dim // 2),
                step_mode='m'
            )
            self.res_conv2 = layer.SeqToANNContainer(
                nn.Conv2d(embed_dim // 4, embed_dim // 2, 1, bias=False),
                Norm2dSmart(embed_dim // 2, spike_input=False).norm
            )
            self.pool2 = layer.SeqToANNContainer(nn.MaxPool2d(2, 2))  # 64→32

            # 1‑D. stage‑3 32→16 , C:embed/2→embed
            self.conv3 = layer.SeqToANNContainer(
                nn.Conv2d(embed_dim // 2, embed_dim, 3, 1, 1, bias=False),
                Norm2dSmart(embed_dim, spike_input=False).norm
            )
            self.lif3 = PLIFNode(
                **self._lif_cfg(embed_dim),
                step_mode='m'
            )
            self.res_conv3 = layer.SeqToANNContainer(
                nn.Conv2d(embed_dim // 2, embed_dim, 1, bias=False),
                Norm2dSmart(embed_dim, spike_input=False).norm
            )
            self.pool3 = layer.SeqToANNContainer(nn.MaxPool2d(2, 2))  # 32→16

            # 1‑E. stage‑4 16→16 , C:embed→embed
            self.conv4 = layer.SeqToANNContainer(
                nn.Conv2d(embed_dim, embed_dim, 3, 1, 1, bias=False),
                Norm2dSmart(embed_dim, spike_input=False).norm
            )
            self.lif4 = PLIFNode(
                **self._lif_cfg(embed_dim),
                step_mode='m'
            )
            self.res_conv4 = layer.SeqToANNContainer(
                nn.Conv2d(embed_dim, embed_dim, 1, bias=False),
                Norm2dSmart(embed_dim, spike_input=False).norm
            )

        # ────────────────── 2. Fallback encoder ──────────────────
        else:
            patch_channels = embed_dim // 8
            self.patch_conv = layer.SeqToANNContainer(
                nn.Conv2d(in_channels, patch_channels, 4, 4, bias=False)
            )
            self.patch_lif = PLIFNode(
                **self._lif_cfg(patch_channels, thr_mu=.15, thr_std=.05),
                step_mode='m'
            )

        # ──────────────── 3. Multi‑scale branches ────────────────
        ms_channels = embed_dim // 4
        self.multiscale_timing_branches = nn.ModuleList([
            layer.SeqToANNContainer(nn.Conv2d(embed_dim, ms_channels, 1, bias=False)),
            nn.Sequential(
                layer.SeqToANNContainer(nn.Conv2d(embed_dim, ms_channels, 3, 1, 1, bias=False)),
                PLIFNode(**self._lif_cfg(ms_channels), step_mode='m')
            ),
            nn.Sequential(
                layer.SeqToANNContainer(nn.AdaptiveAvgPool2d(4)),
                layer.SeqToANNContainer(nn.Conv2d(embed_dim, ms_channels, 1, bias=False)),
                layer.SeqToANNContainer(nn.Upsample(size=self.final_grid_size,
                                                    mode='bilinear', align_corners=False))
            )
        ])

        # ──────────────── 4. Final fusion ────────────────
        self.final_conv = layer.SeqToANNContainer(
            nn.Conv2d(embed_dim + ms_channels * 3, embed_dim, 3, 1, 1,
                      groups=ms_channels, bias=False),
            Norm2dSmart(embed_dim, spike_input=False).norm
        )
        self.final_lif = PLIFNode(
            **self._lif_cfg(embed_dim),
            step_mode='m'
        )

        # ──────────────── 5. Timing‑attention ────────────────
        self.timing_attention = layer.SeqToANNContainer(
            nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim // 8, 1, bias=False),
                nn.ReLU(inplace=True),
                nn.Conv2d(embed_dim // 8, embed_dim, 1, bias=False),
                nn.Sigmoid()
            )
        )

        # positional encoding
        self.pos_embed = nn.Parameter(
            torch.zeros(1, embed_dim, self.final_grid_size, self.final_grid_size)
        )
        nn.init.trunc_normal_(self.pos_embed, std=.02)

        # weights init + fixed positional encoding
        self._initialize_weights()
        self.register_buffer("pos_encoding", self._build_pos_encoding())



        dprint(f"[INFO] Enhanced SENC with pyramid structure: {use_pyramid}")
        if use_pyramid:
            dprint(f"[INFO] Architecture: 128→96→64→32→16 (final {final_tokens} tokens) - ImageNet Ablation")
            dprint(f"[INFO] ✅ Fixed timing_attention dimension: {embed_dim//8} → {embed_dim}")
            dprint(f"[INFO] 🔬 ABLATION: pool3 enabled for gradual pattern (32→16)")
        else:
            dprint(f"[INFO] Architecture: 128→32→16→16 (fallback {final_tokens} tokens)")

    def _initialize_weights(self):
        """Enhanced weight initialization for timing sensitivity"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                with torch.no_grad():
                    # Smaller initialization for better spike timing
                    nn.init.xavier_normal_(m.weight, gain=1.5)
                    m.weight.clamp_(-2., 2.) # Reduced for timing sensitivity
                    m.weight.data = standard_snn_clamp(m.weight.data, "weights")

    def _build_pos_encoding(self) -> torch.Tensor:
        # Flexible grid size based on pyramid structure
        H = W = self.final_grid_size # 16 for ImageNet (was 8 for original)
        C = self.embed_dim
        c_half = C // 2
        freqs = 1.0 / (10000 ** (2 * torch.arange(c_half, dtype=torch.float32) / c_half))
        h_idx = torch.arange(H, dtype=torch.float32).view(H, 1)
        w_idx = torch.arange(W, dtype=torch.float32).view(1, W)
        pe = torch.zeros(C, H, W)
        if H > 0 and W > 0:
            pe[:c_half] = torch.sin(freqs.view(-1,1,1) * h_idx) * 0.01 # Subtle encoding
            pe[c_half:] = torch.cos(freqs.view(-1,1,1) * w_idx) * 0.01
        return pe.unsqueeze(0)
                
    def _extract_enhanced_timing_info(self, spike_history):
        """✅ 막전위 기반 스파이크 감지 개선"""
        T, B, C, H, W = spike_history.shape
        device = spike_history.device

        # ✅ PLIFNode 임계값과 일치하도록 조정
        spike_threshold = 0.2  # PLIFNode v_threshold와 동일하게
        
        # 막전위 기반 스파이크 감지
        scales = [
            spike_history.mean(2),  # 채널별 평균 막전위
            F.adaptive_avg_pool3d(spike_history.permute(1,2,0,3,4), (T, H//2, W//2)).permute(2,0,1,3,4).mean(2),
            spike_history.sum(2) > spike_threshold  # ✅ 임계값 기반 스파이크 감지
        ]

        timing_maps = []
        interval_maps = []
        burst_maps = []

        for scale_idx, scale_data in enumerate(scales):
            scale_data_float = scale_data.float() if scale_data.dtype == torch.bool else scale_data

            if scale_data.dim() == 4:  # [T, B, H, W]
                T_s, B_s, H_s, W_s = scale_data.shape

                # ✅ 막전위 임계값 기반 스파이크 감지
                spike_times = torch.arange(T_s, device=device, dtype=torch.float32).view(T_s, 1, 1, 1).expand(-1, B_s, H_s, W_s)
                is_spike = scale_data_float > spike_threshold  # 막전위 > 임계값
                
                # 스파이크가 있는 위치만 처리
                has_any_spike = is_spike.any(dim=0)  # [B, H, W]
                
                if has_any_spike.sum() == 0:
                    # 스파이크가 전혀 없는 경우
                    dprint(f"[WARNING] No spikes detected at scale {scale_idx}")
                    timing_map = torch.full((B_s, H_s, W_s), float(T_s + 10), device=device)
                else:
                    # 첫 스파이크 시간 계산
                    masked_spike_times = torch.where(is_spike, spike_times, torch.full_like(spike_times, float('inf')))
                    timing_map, _ = torch.min(masked_spike_times, dim=0)  # [B, H, W]
                    
                    # 스파이크가 없는 위치는 최대값으로 설정
                    no_spike_value = float(T_s + 10)
                    timing_map = torch.where(has_any_spike, timing_map, torch.full_like(timing_map, no_spike_value))
                
                timing_maps.append(timing_map)

                # ✅ 막전위 기반 인터벌 계산
                interval_map = torch.full((B_s, H_s, W_s), float(T_s + 10), device=device)
                for b in range(B_s):
                    for h in range(H_s):
                        for w in range(W_s):
                            # 해당 위치에서 막전위가 임계값을 넘는 시점들
                            spike_times_list = torch.where(is_spike[:, b, h, w])[0].float()
                            if len(spike_times_list) > 1:
                                intervals = torch.diff(spike_times_list)
                                interval_map[b, h, w] = intervals.mean()
                            elif len(spike_times_list) == 1:
                                interval_map[b, h, w] = float(T_s)  # 단일 스파이크
                interval_maps.append(interval_map)

                # ✅ 막전위 기반 버스트 감지
                burst_map = torch.zeros((B_s, H_s, W_s), device=device)
                for t in range(T_s - 1):
                    current_spike = scale_data_float[t] > spike_threshold
                    next_spike = scale_data_float[t+1] > spike_threshold
                    burst_map += (current_spike & next_spike).float()
                burst_maps.append(burst_map)

        return timing_maps, interval_maps, burst_maps



    def forward(self, x: torch.Tensor):
        """🔥 Enhanced forward with multi-scale timing preservation (ImageNet Ablation)"""
        global BATCH_COUNT
        BATCH_COUNT += 1

        if x.dim() == 4:
            x = x.unsqueeze(1)

        B, T, _, H_in, W_in = x.shape
        dev = x.device

        # Input diagnostics
        if DEBUG:
            dprint(f"\n==================== Batch {BATCH_COUNT} ====================")
            dprint("\n--- [SENC] Original Input ---")
            print_tensor_stats(x, "SENC Raw Input (B, T, C, H, W)", detailed=True)


        # ✅ CRITICAL FIX: Reset all neuron states before forward pass
        functional.reset_net(self)

        # SpikingJelly 형태로 변환
        x = x.permute(1, 0, 2, 3, 4)

        # Enhanced input preprocessing for timing sensitivity
        x = x / (x.abs().max() + 1e-6)
        x = standard_snn_clamp(x, "input")
        x = x * 7.0  # Reduced amplification for better timing resolution

        if DEBUG:
            dprint("\n--- [SENC] Preprocessed Input ---")
            print_tensor_stats(x, "SENC Preprocessed Input (T, B, C, H, W)", detailed=False)

        if self.use_pyramid:
            # 🔥 PYRAMID FORWARD PASS (ImageNet Ablation Mode)
            # Patch embedding: 128→96
            patch_feat = self.patch_conv(x)
            patch_feat = self.patch_pool(patch_feat)
            spk_p = self.patch_lif(patch_feat)

            if DEBUG:
                dprint("\n--- [SENC] Stage 0: Patch Embedding (128x128 -> 96x96) ---")
                print_spike_analysis(spk_p, "spk_p")

            # Stage 1: 96→64
            main1 = self.conv1(spk_p)
            res1 = self.res_conv1(spk_p)
            agg1 = main1 + res1
            spk1 = self.lif1(agg1)
            spk1 = self.pool1(spk1) # 96→64

            if DEBUG:
                dprint("\n--- [SENC] Stage 1: Conv+Pool (96x96 -> 64x64) ---")
                print_spike_analysis(spk1, "spk1")

            # Stage 2: 64→32
            main2 = self.conv2(spk1)
            res2 = self.res_conv2(spk1)
            agg2 = main2 + res2
            spk2 = self.lif2(agg2)
            spk2 = self.pool2(spk2) # 64→32

            if DEBUG:
                dprint("\n--- [SENC] Stage 2: Conv+Pool (64x64 -> 32x32) ---")
                print_spike_analysis(spk2, "spk2")

            # Stage 3: 32→16 (pool3 enabled)
            main3 = self.conv3(spk2)
            res3 = self.res_conv3(spk2)
            agg3 = main3 + res3
            spk3 = self.lif3(agg3)
            spk3 = self.pool3(spk3) # 32→16 (ENABLED for gradual pattern)

            if DEBUG:
                dprint("\n--- [SENC] Stage 3: Conv+Pool (32x32 -> 16x16) ---")
                print_spike_analysis(spk3, "spk3")

            # Stage 4: 16→16 (timing preservation)
            main4 = self.conv4(spk3)
            res4 = self.res_conv4(spk3)
            agg4 = main4 + res4
            spk4 = self.lif4(agg4)

            if DEBUG:
                dprint("\n--- [SENC] Stage 4: Conv (16x16 -> 16x16) ---")
                print_spike_analysis(spk4, "spk4")

            core_features = spk4

        else:
            # Original pathway (fallback)
            # ... (keep original forward pass)
            # core_features = spkF # Use original final features
            # This part needs to be implemented if use_pyramid=False
            raise NotImplementedError("Fallback SENC path is not fully implemented in this version.")

        # 🔥 Multi-scale timing branch processing
        multiscale_features = []
        for branch in self.multiscale_timing_branches:
            ms_feat = branch(core_features)
            multiscale_features.append(ms_feat)

        # Fuse multi-scale features
        combined_features = torch.cat([core_features] + multiscale_features, dim=2) # Channel concatenation

        # Final processing with timing attention
        final_feat = self.final_conv(combined_features)

        # ✅ 차원 불일치 해결: timing_weights가 이제 [T, B, embed_dim, H, W] 형태
        timing_weights = self.timing_attention(final_feat) # [T, B, embed_dim, H, W]
        adjusted_weights = 0.7 + 0.3 * timing_weights

        # ✅ 정확한 차원으로 요소별 곱셈
        spkF = self.final_lif(final_feat * timing_weights) # [T, B, embed_dim, H, W] * [T, B, embed_dim, H, W]

        if DEBUG:
            dprint("\n--- [SENC] Final Output Spikes (spkF) ---")
            print_spike_analysis(spkF, "spkF")

        # Enhanced output processing
        firing_rate = spkF.mean(0) # [B, embed_dim, grid_size, grid_size]
        spike_history = spkF

        # Ensure correct output size
        _, _, Hf, Wf = firing_rate.shape
        target_size = self.final_grid_size

        if Hf != target_size or Wf != target_size:
            dprint(f"[WARNING] SENC: Expected {target_size}x{target_size}, got {Hf}x{Wf}. Pooling...")
            firing_rate = F.adaptive_avg_pool2d(firing_rate, (target_size, target_size))
            spike_history = F.adaptive_avg_pool3d(
                spike_history.view(T*B, -1, Hf, Wf),
                (-1, target_size, target_size)
            ).view(T, B, -1, target_size, target_size)

        # Enhanced timing analysis
        timing_maps, interval_maps, burst_maps = self._extract_enhanced_timing_info(spike_history)

        main_timing = timing_maps[0] if timing_maps else torch.zeros((B, target_size, target_size), device=dev)
        main_interval = interval_maps[0] if interval_maps else torch.zeros((B, target_size, target_size), device=dev)
        main_burst = burst_maps[0] if burst_maps else torch.zeros((B, target_size, target_size), device=dev)

        # ✅ 강화된 포지셔널 인코딩 적용
        pe = self.pos_embed # [1, embed_dim, target_size, target_size]
        fmap = firing_rate + 0.05 * pe # 더 강한 positional influence

        tokens = fmap.flatten(2).transpose(1, 2) # [B, target_size², embed_dim]
        tokens = torch.clamp(tokens, 0, 1)

        if DEBUG:
            dprint("\n--- [SENC] Final Output Tokens ---")
            print_tensor_stats(tokens, "SENC Output Tokens (to MSP)", detailed=True)

        result = SpikeInfo(
            firing_rate=tokens,
            timing_map=main_timing.flatten(1), # [B, target_size²]
            spike_history=spike_history,
            spatial_coords=None,
            semantic_type="multi_scale_pyramid_imagenet_ablation", # Updated semantic type
            resolution_level=0,
            grid_size=(target_size, target_size), # 16x16 for ImageNet (was 8x8)
            interval_map=main_interval.flatten(1), # [B, target_size²]
            burst_map=main_burst.flatten(1), # [B, target_size²]
            membrane_state=None
        )

        dprint(f"SENC: timing_map mean {main_timing.mean()}, min {main_timing.min()}, max {main_timing.max()}")
        dprint(f"SENC: interval_map mean {main_interval.mean()}, min {main_interval.min()}, max {main_interval.max()}")

        return result


# ================== MSP 클래스 (기존 유지) ==================
class MSP(nn.Module):
    """Multi-Scale Processing (정보 보존, bias 기반)"""
    def __init__(self, embed_dim:int, patch_scales:List[int]=[4,8,12], beta:float=1.5):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_scales = patch_scales
        self.beta = beta
        self.stride_map = {4:1, 6:1, 8:2, 9:2, 12:3, 16:4}

        self.scale_processors = nn.ModuleList()
        self.attentions = nn.ModuleList()
        for s in patch_scales:
            stride = self.stride_map[s]
            self.scale_processors.append(nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim, 3, stride=stride, padding=1, bias=False),
                Norm2dSmart(embed_dim), nn.ReLU(inplace=True),
                nn.Conv2d(embed_dim, embed_dim, 1, bias=False),
                Norm2dSmart(embed_dim), nn.ReLU(inplace=True)
            ))
            self.attentions.append(nn.MultiheadAttention(embed_dim, 8, batch_first=True))

            # weight init
            for m in self.scale_processors[-1]:
                if isinstance(m, nn.Conv2d):
                    nn.init.xavier_normal_(m.weight, gain=0.05)
                    m.weight.data = standard_snn_clamp(m.weight.data, "weights")

    @staticmethod
    def _safe_minmax(t:torch.Tensor, eps:float=1e-5):
        t_min = t.min(dim=-1, keepdim=True)[0]
        t_max = t.max(dim=-1, keepdim=True)[0]
        return (t - t_min) / (t_max - t_min + eps)

    # -------------------------------------------------------------

    def forward(self, g: "SpikeInfo") -> List["SpikeInfo"]:
        B, N, C = g.firing_rate.shape
        S = int(math.sqrt(N)) if int(math.sqrt(N))**2 == N else 16

        fr2d = g.firing_rate.transpose(1,2).reshape(B,C,S,S)
        tm2d = g.timing_map.reshape(B,1,S,S) if g.timing_map is not None else None
        iv2d = g.interval_map.reshape(B,1,S,S) if g.interval_map is not None else None
        dprint(f"MSP input timing_map: mean {tm2d.mean()}, min {tm2d.min()}, max {tm2d.max()}")
        dprint(f"MSP input interval_map: mean {iv2d.mean()}, min {iv2d.min()}, max {iv2d.max()}")

        outs = []
        for idx,(proc,attn,scale) in enumerate(zip(self.scale_processors,self.attentions,self.patch_scales)):
            feat = proc(fr2d)  # [B,C,H,W]
            Bc,Cc,H,W = feat.shape
            tokens = self._safe_minmax(feat.flatten(2).transpose(1,2))  # [B,HW,C]

            key_pad = tokens.sum(-1) < 1e-6
            key_pad[key_pad.all(dim=1),0] = False

            # -------- bias ----------
            attn_mask = None
            if tm2d is not None and iv2d is not None:
                t_ds = F.adaptive_avg_pool2d(tm2d,(H,W)).flatten(2).squeeze(1)  # [B,HW]
                i_ds = F.adaptive_avg_pool2d(iv2d,(H,W)).flatten(2).squeeze(1)
                fr_ds = F.adaptive_avg_pool2d(fr2d.mean(dim=1, keepdim=True),(H,W)).flatten(2).squeeze(1)  # [B,HW]
                
                # 정규화 및 가중치 계산
                alpha = 1.8  # timing 영향력
                beta = 1.2   # interval 영향력
                gamma = 4.5  # firing rate 영향력
                timing_weight = torch.exp(-alpha * self._safe_minmax(t_ds))  # 빠를수록 큼
                interval_weight = torch.exp(-beta * self._safe_minmax(i_ds))  # 짧을수록 큼
                firing_weight = torch.sigmoid(gamma * fr_ds)  # 높을수록 큼
                
                # 최종 가중치 계산
                combined_weight = timing_weight * interval_weight * firing_weight  # [B,HW]
                bias_1d = combined_weight.mean(0)  # [HW]
                attn_mask = -self.beta * bias_1d.unsqueeze(0).expand(tokens.size(1), -1)  # (L,S)
            # ------------------------

            attn_feat,_ = attn(tokens,tokens,tokens,
                            key_padding_mask=key_pad,
                            attn_mask=attn_mask,
                            need_weights=False)
            attn_feat = torch.sigmoid(attn_feat)  # 0-1 재매핑

            y = torch.linspace(0,1,H,device=feat.device)
            x = torch.linspace(0,1,W,device=feat.device)
            yy,xx = torch.meshgrid(y,x,indexing="ij")
            coords = torch.stack([yy.flatten(),xx.flatten()],1).unsqueeze(0).expand(B,-1,-1)

            outs.append(SpikeInfo(
                firing_rate = attn_feat,
                timing_map  = t_ds.detach() if t_ds is not None else None,
                spike_history = g.spike_history,
                spatial_coords=coords,
                semantic_type=f"scale_{scale}",
                resolution_level=idx+1,
                grid_size=(H,W),
                interval_map=i_ds.detach() if i_ds is not None else None,
                burst_map=None,
                membrane_state=None
            ))

        return outs




# ================== PatchGrouper 클래스 (기존 유지) ==================
class PatchGrouper(nn.Module):
    """✅ 제로패딩 없는 PatchGrouper - 완전제곱수 256개 토큰 보장 (모든 기록용 map은 detach)"""
    
    def __init__(self, target_tokens=256, force_square=True, selection_method="importance"):
        super().__init__()
        self.target_tokens = target_tokens
        self.force_square = force_square
        self.selection_method = selection_method
        
        self.target_grid_size = int(math.sqrt(target_tokens))
        if self.target_grid_size * self.target_grid_size != target_tokens:
            raise ValueError(f"target_tokens {target_tokens} is not a perfect square")
        dprint(f"[INFO] PatchGrouper initialized: target_tokens={target_tokens}, grid_size=({self.target_grid_size}, {self.target_grid_size})")
    
    def forward(self, spike_info_list: List[SpikeInfo]) -> SpikeInfo:
        """✅ 제로패딩 없는 forward pass, 모든 기록용 map은 detach"""
        if not spike_info_list:
            raise ValueError("spike_info_list is empty")
        
        # 1. 스케일별 토큰 결합 (기록용 map들은 무조건 detach)
        fr = torch.cat([si.firing_rate for si in spike_info_list], dim=1)
        tm = self._safe_cat([si.timing_map for si in spike_info_list if si.timing_map is not None], dim=1)
        coords = self._safe_cat([si.spatial_coords for si in spike_info_list if si.spatial_coords is not None], dim=1)
        combined_interval = self._safe_cat([si.interval_map for si in spike_info_list if si.interval_map is not None], dim=1)
        combined_burst = self._safe_cat([si.burst_map for si in spike_info_list if si.burst_map is not None], dim=1)
        
        B, N, C = fr.shape
        
        if DEBUG:
            dprint(f"\n--- [PatchGrouper] Input Processing ---")
            dprint(f" - Combined {len(spike_info_list)} scales -> {N} tokens")
            dprint(f" - Target: {self.target_tokens} tokens ({self.target_grid_size}×{self.target_grid_size})")
        
        # 2. 토큰 수 조정
        if N != self.target_tokens:
            if N > self.target_tokens:
                fr, tm, coords, combined_interval, combined_burst = self._select_top_tokens(
                    fr, tm, coords, combined_interval, combined_burst, self.target_tokens
                )
                dprint(f" - Token selection: {N} -> {self.target_tokens} (NO PADDING)")
            elif N < self.target_tokens:
                fr, tm, coords, combined_interval, combined_burst = self._duplicate_important_tokens(
                    fr, tm, coords, combined_interval, combined_burst, self.target_tokens
                )
                dprint(f" - Token duplication: {N} -> {self.target_tokens} (NO PADDING)")
        else:
            dprint(f" - Perfect match: {N} tokens (NO ADJUSTMENT NEEDED)")
        
        final_grid_size = (self.target_grid_size, self.target_grid_size)
        
        if DEBUG:
            dprint(f"\n--- [PatchGrouper] Output ---")
            dprint(f" - Final tokens: {fr.shape[1]}")
            dprint(f" - Final grid_size: {final_grid_size}")
            dprint(f" - Zero padding: NONE ✅")
        
        return SpikeInfo(
            firing_rate=fr,
            timing_map=tm,
            spike_history=spike_info_list[0].spike_history if spike_info_list else None,
            spatial_coords=coords,
            semantic_type="combined_no_padding",
            resolution_level=len(spike_info_list) + 1,
            grid_size=final_grid_size,
            interval_map=combined_interval,
            burst_map=combined_burst,
            membrane_state=None
        )
    
    @staticmethod
    def _safe_cat(list_of_tensors, dim):
        """None은 제외, 모두 detach해서 cat. 없으면 None."""
        tensors = [t.detach() for t in list_of_tensors if t is not None]
        if not tensors:
            return None
        return torch.cat(tensors, dim=dim)

    def _select_top_tokens(self, firing_rate, timing_map, spatial_coords, interval_map, burst_map, target_count):
        B, N, C = firing_rate.shape
        if self.selection_method == "importance":
            importance_scores = firing_rate.mean(dim=-1)
        elif self.selection_method == "random":
            importance_scores = torch.rand(B, N, device=firing_rate.device)
        elif self.selection_method == "first":
            importance_scores = torch.arange(N, 0, -1, device=firing_rate.device).float().unsqueeze(0).expand(B, -1)
        else:
            importance_scores = firing_rate.mean(dim=-1)
        _, top_indices = torch.topk(importance_scores, target_count, dim=1)
        
        selected_firing_rate = torch.gather(firing_rate, 1, top_indices.unsqueeze(-1).expand(-1, -1, C))
        # 기록용 map들은 반드시 detach
        selected_timing_map = torch.gather(timing_map.detach(), 1, top_indices) if timing_map is not None else None
        selected_coords = torch.gather(spatial_coords.detach(), 1, top_indices.unsqueeze(-1).expand(-1, -1, spatial_coords.shape[-1])) if spatial_coords is not None else None
        selected_interval = torch.gather(interval_map.detach(), 1, top_indices) if interval_map is not None else None
        selected_burst = torch.gather(burst_map.detach(), 1, top_indices) if burst_map is not None else None
        return selected_firing_rate, selected_timing_map, selected_coords, selected_interval, selected_burst
    
    def _duplicate_important_tokens(self, firing_rate, timing_map, spatial_coords, interval_map, burst_map, target_count):
        B, N, C = firing_rate.shape
        needed_tokens = target_count - N
        if self.selection_method == "importance":
            importance_scores = firing_rate.mean(dim=-1)
        else:
            importance_scores = firing_rate.mean(dim=-1)
        _, top_indices = torch.topk(importance_scores, needed_tokens, dim=1)
        
        duplicated_firing_rate = torch.gather(firing_rate, 1, top_indices.unsqueeze(-1).expand(-1, -1, C))
        duplicated_timing_map = torch.gather(timing_map.detach(), 1, top_indices) if timing_map is not None else None
        duplicated_coords = torch.gather(spatial_coords.detach(), 1, top_indices.unsqueeze(-1).expand(-1, -1, spatial_coords.shape[-1])) if spatial_coords is not None else None
        duplicated_interval = torch.gather(interval_map.detach(), 1, top_indices) if interval_map is not None else None
        duplicated_burst = torch.gather(burst_map.detach(), 1, top_indices) if burst_map is not None else None
        
        final_firing_rate = torch.cat([firing_rate, duplicated_firing_rate], dim=1)
        final_timing_map = torch.cat([timing_map.detach(), duplicated_timing_map], dim=1) if timing_map is not None and duplicated_timing_map is not None else timing_map
        final_coords = torch.cat([spatial_coords.detach(), duplicated_coords], dim=1) if spatial_coords is not None and duplicated_coords is not None else spatial_coords
        final_interval = torch.cat([interval_map.detach(), duplicated_interval], dim=1) if interval_map is not None and duplicated_interval is not None else interval_map
        final_burst = torch.cat([burst_map.detach(), duplicated_burst], dim=1) if burst_map is not None and duplicated_burst is not None else burst_map
        return final_firing_rate, final_timing_map, final_coords, final_interval, final_burst

    def get_target_tokens(self):
        return self.target_tokens
    
    def get_target_grid_size(self):
        return (self.target_grid_size, self.target_grid_size)
    
    def validate_output(self, spike_info: SpikeInfo):
        B, N, C = spike_info.firing_rate.shape
        expected_tokens = self.target_tokens
        if N != expected_tokens:
            raise ValueError(f"Output token mismatch: {N} != {expected_tokens}")
        if spike_info.grid_size != (self.target_grid_size, self.target_grid_size):
            raise ValueError(f"Grid size mismatch: {spike_info.grid_size} != {(self.target_grid_size, self.target_grid_size)}")
        dprint(f"[INFO] ✅ PatchGrouper output validation passed: {N} tokens, grid {spike_info.grid_size}")
        return True


# ================== 설정 예시 ==================
def create_patch_grouper_no_padding():
    """제로패딩 없는 PatchGrouper 생성"""
    return PatchGrouper(
        target_tokens=256,          # 16×16 = 완전제곱수
        force_square=True,          # 정사각형 그리드 강제
        selection_method="importance"  # 중요도 기반 선택
    )

# ================== 테스트 함수 ==================
def test_patch_grouper_no_padding():
    """PatchGrouper 테스트"""
    grouper = create_patch_grouper_no_padding()
    
    # 테스트 데이터 생성 (336 토큰 - 기존 문제 케이스)
    B, C = 2, 384
    test_spike_infos = []
    
    for i in range(3):  # 3개 스케일
        N = 112  # 336 / 3 = 112 per scale
        firing_rate = torch.randn(B, N, C)
        timing_map = torch.randn(B, N)
        spatial_coords = torch.randn(B, N, 2)
        
        spike_info = SpikeInfo(
            firing_rate=firing_rate,
            timing_map=timing_map,
            spike_history=None,
            spatial_coords=spatial_coords,
            semantic_type=f"scale_{i}",
            resolution_level=i,
            grid_size=None,
            interval_map=timing_map,
            burst_map=timing_map,
            membrane_state=None
        )
        test_spike_infos.append(spike_info)
    
    # Forward pass
    result = grouper(test_spike_infos)
    
    # 검증
    grouper.validate_output(result)
    
    print(f"✅ Test passed: {result.firing_rate.shape[1]} tokens, grid {result.grid_size}")
    return result



# ================== ✅ 기존 LI 클래스 유지 ==================
class LI(nn.Module):
    """✅ 동적 sparsity ratio를 가진 개선된 LI 클래스"""
    def __init__(
        self,
        embed_dim: int,
        competition_strength: float = 1.0,
        interval_beta: float = 0.7,
        sparsity_ratio_range=(0.01, 0.02),
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.gamma = competition_strength
        self.beta = interval_beta
        self.sparsity_ratio_range = sparsity_ratio_range
        self.msp_attention_processor = nn.Sequential(nn.LayerNorm(embed_dim), nn.Linear(embed_dim, embed_dim // 4), nn.GELU(), nn.Linear(embed_dim // 4, 1))
        self.lateral_inhibition_cnn = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim, bias=False)
        self._init_biological_kernel()
        self.attention_fusion = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Dropout(0.1), nn.Linear(16, 1), nn.Sigmoid())
        self.sparsity_ratio_predictor = nn.Sequential(nn.LayerNorm(3), nn.Linear(3, 16), nn.GELU(), nn.Dropout(0.1), nn.Linear(16, 8), nn.GELU(), nn.Linear(8, 1), nn.Sigmoid())
        self.ratio_history = []

    def _init_biological_kernel(self):
        with torch.no_grad():
            self.lateral_inhibition_cnn.weight.fill_(-0.15)
            self.lateral_inhibition_cnn.weight[:, 0, 1, 1] = 1.0

    def forward(self, spike_info: SpikeInfo) -> SpikeInfo:
        if DEBUG:
            dprint("\n--- [LI] Input ---")
            debug_spike_info(spike_info, "LI Input (from PatchGrouper)")

        B, N, C = spike_info.firing_rate.shape
        si_padded, H, W = self._ensure_square_processing_with_zero_padding(spike_info)
        B_new, N_new, C_new = si_padded.firing_rate.shape
        feats_2d = si_padded.firing_rate.transpose(1, 2).view(B, C_new, H, W)
        inhibited_feats = self.lateral_inhibition_cnn(feats_2d)
        spatial_competition_score = inhibited_feats.flatten(2).norm(dim=1)
        msp_attention_score = self.msp_attention_processor(si_padded.firing_rate).squeeze(-1)
        temporal_priority_score = self._compute_temporal_priority(si_padded)
        sparsity_ratio = self._predict_dynamic_sparsity_ratio(si_padded)
        top_k_mask = self._generate_dynamic_top_k_mask(msp_attention_score, spatial_competition_score, temporal_priority_score, sparsity_ratio)
        processed_features = self._apply_lateral_inhibition(si_padded, top_k_mask)
        
        enhanced_timing_map = si_padded.timing_map.clone() if si_padded.timing_map is not None else None
        if enhanced_timing_map is not None:
            enhanced_timing_map[top_k_mask] *= 0.5
        
        processed_spike_info = si_padded._replace(firing_rate=processed_features, timing_map=enhanced_timing_map)
        
        if DEBUG:
            actual_ratios = [top_k_mask[i].float().mean().item() for i in range(B)]
            avg_ratio = sum(actual_ratios) / len(actual_ratios) if actual_ratios else 0
            self.ratio_history.append(avg_ratio)
            dprint(f"\n--- [LI] Post-Processing Output ---")
            dprint(f"  - Dynamic Sparsity Ratio (avg): {avg_ratio:.2%}")
            debug_spike_info(processed_spike_info, "LI Output (to SC)")
            print_tensor_stats(processed_spike_info.firing_rate, "LI Output Firing Rate")

        return processed_spike_info

    def _ensure_square_processing_with_zero_padding(self, si: SpikeInfo) -> Tuple[SpikeInfo, int, int]:
        B, N, C = si.firing_rate.shape
        if si.grid_size is not None:
            H, W = si.grid_size
            target_tokens = H * W
            if target_tokens == N: return si, H, W
            elif target_tokens > N:
                pad_N = target_tokens - N
                return self._apply_zero_padding(si, pad_N, H, W), H, W
        
        sqrt_N = int(math.sqrt(N))
        if sqrt_N * sqrt_N == N: return si, sqrt_N, sqrt_N
        
        target_sqrt = sqrt_N + 1
        target_tokens = target_sqrt * target_sqrt
        pad_N = target_tokens - N
        return self._apply_zero_padding(si, pad_N, target_sqrt, target_sqrt), target_sqrt, target_sqrt
    
    def _apply_zero_padding(self, si: SpikeInfo, pad_N: int, H: int, W: int) -> SpikeInfo:
        if pad_N <= 0: return si
        B, N, C = si.firing_rate.shape
        device = si.firing_rate.device
        
        pad_firing = torch.zeros(B, pad_N, C, device=device)
        padded_firing = torch.cat([si.firing_rate, pad_firing], dim=1)
        
        padded_timing = si.timing_map
        if si.timing_map is not None:
            max_timing = si.timing_map.max().item() if si.timing_map.numel() > 0 else 1000.0
            pad_timing = torch.full((B, pad_N), max_timing + 1000.0, device=device)
            padded_timing = torch.cat([si.timing_map, pad_timing], dim=1)
        
        padded_interval = si.interval_map
        if si.interval_map is not None:
            max_interval = si.interval_map.max().item() if si.interval_map.numel() > 0 else 1000.0
            pad_interval = torch.full((B, pad_N), max_interval + 1000.0, device=device)
            padded_interval = torch.cat([si.interval_map, pad_interval], dim=1)
        
        padded_burst = si.burst_map
        if si.burst_map is not None:
            pad_burst = torch.zeros(B, pad_N, device=device)
            padded_burst = torch.cat([si.burst_map, pad_burst], dim=1)
            
        padded_coords = si.spatial_coords
        if si.spatial_coords is not None:
            pad_coords = torch.zeros(B, pad_N, 2, device=device)
            padded_coords = torch.cat([si.spatial_coords, pad_coords], dim=1)
            
        return si._replace(firing_rate=padded_firing, timing_map=padded_timing, interval_map=padded_interval, burst_map=padded_burst, spatial_coords=padded_coords, grid_size=(H, W))

    def _compute_temporal_priority(self, spike_info: SpikeInfo) -> torch.Tensor:
        if spike_info.timing_map is None:
            B, N, _ = spike_info.firing_rate.shape
            return torch.ones(B, N, device=spike_info.firing_rate.device)
        
        B, N = spike_info.timing_map.shape
        tm_max = spike_info.timing_map.max(dim=1, keepdim=True)[0]
        timing_normalized = spike_info.timing_map / (tm_max + 1e-6)
        temporal_priority = 1.0 - timing_normalized
        
        if spike_info.interval_map is not None:
            int_max = spike_info.interval_map.max(dim=1, keepdim=True)[0]
            interval_normalized = spike_info.interval_map / (int_max + 1e-6)
            interval_priority = 1.0 - interval_normalized
            temporal_priority = temporal_priority * (1 - self.beta) + interval_priority * self.beta
        
        return temporal_priority

    def _predict_dynamic_sparsity_ratio(self, spike_info: SpikeInfo) -> torch.Tensor:
        mean_firing = spike_info.firing_rate.mean(dim=(1, 2))
        timing_std = spike_info.timing_map.std(dim=1) if spike_info.timing_map is not None else torch.zeros_like(mean_firing)
        interval_mean = spike_info.interval_map.mean(dim=1) if spike_info.interval_map is not None else torch.zeros_like(mean_firing)

        sparsity_input = torch.stack([mean_firing, timing_std, interval_mean], dim=-1)
        raw_sparsity_ratio = self.sparsity_ratio_predictor(sparsity_input).squeeze(-1)
        
        min_ratio, max_ratio = self.sparsity_ratio_range
        sparsity_ratio = min_ratio + (max_ratio - min_ratio) * raw_sparsity_ratio
        
        return sparsity_ratio

    def _generate_dynamic_top_k_mask(self, msp_score: torch.Tensor, spatial_score: torch.Tensor, 
                                   temporal_score: torch.Tensor, sparsity_ratio: torch.Tensor) -> torch.Tensor:
        B, N = msp_score.shape
        combined_input = torch.stack([msp_score, spatial_score, temporal_score], dim=-1)
        fused_scores = self.attention_fusion(combined_input).squeeze(-1)
        
        top_k_masks = []
        for i in range(B):
            k = max(32, int(N * sparsity_ratio[i].item()))
            _, topk_indices = torch.topk(fused_scores[i], k)
            mask = torch.zeros(N, dtype=torch.bool, device=fused_scores.device)
            mask[topk_indices] = True
            top_k_masks.append(mask)
        
        return torch.stack(top_k_masks, dim=0)

    def _apply_lateral_inhibition(self, spike_info: SpikeInfo, mask: torch.Tensor) -> torch.Tensor:
        features = spike_info.firing_rate
        mask_expanded = mask.unsqueeze(-1).float()
        enhanced_features = features * mask_expanded * 1.2
        suppressed_features = features * (1 - mask_expanded) * 0.3
        return enhanced_features + suppressed_features

# ================== ✅ 진짜 Sparse Attention으로 수정된 SC 클래스 ==================
class SC(nn.Module):
    """✅ 진짜 sparse attention SC - 파라미터 레벨 안전성 완전 보장"""
    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        num_heads: int = 12,
        num_encoder_layers: int = 2,
        dim_feedforward: int = None,
        dropout: float = 0.1,
        sparse_ratio: float = 0.7
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.sparse_ratio = sparse_ratio
        self.batch_count = 0

        if dim_feedforward is None:
            dim_feedforward = embed_dim * 4

        # Sparse attention layers
        self.sparse_attention_layers = nn.ModuleList([
            SparseAttentionLayer(embed_dim, num_heads, dropout)
            for _ in range(num_encoder_layers)
        ])

        # Feature enhancer
        self.feature_enhancer = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        # Classifier
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout * 0.5),
            nn.Linear(embed_dim, num_classes)
        )

        # attention_map 저장용 버퍼 등록 (피드백 컨트롤러에서 사용)
        self.register_buffer('attention_map', None)
        # Fixed logits scale
        self.register_buffer('logits_scale', torch.tensor(1.0))

        # Initialize weights conservatively
        for m in self.modules():
            if isinstance(m, nn.Linear):
                gain = 0.5
                if m is self.classifier[-1]:
                    nn.init.xavier_uniform_(m.weight, gain=gain)
                    if m.bias is not None:
                        nn.init.uniform_(m.bias, -0.05, 0.05)
                else:
                    nn.init.xavier_uniform_(m.weight, gain=gain)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        # Gradient safety hooks
        self._register_parameter_hooks()

    def _register_parameter_hooks(self):
        def hook(grad):
            norm = grad.norm().item()
            if norm > 10.0:
                grad = grad / norm * 10.0
            if torch.isnan(grad).any() or torch.isinf(grad).any():
                grad = torch.zeros_like(grad)
            return torch.clamp(grad, -1.0, 1.0)

        for _, param in self.named_parameters():
            if param.requires_grad:
                param.register_hook(hook)

    def _enforce_parameter_bounds(self):
        with torch.no_grad():
            for name, p in self.named_parameters():
                if not p.requires_grad:
                    continue
                # 2D weights
                if 'weight' in name and p.dim() == 2:
                    p.data = torch.clamp(p.data, -2.0, 2.0)
                # biases
                elif 'bias' in name:
                    p.data = torch.clamp(p.data, -1.0, 1.0)
                # LayerNorm weights
                elif 'weight' in name and p.dim() == 1:
                    p.data = torch.clamp(p.data, 0.1, 2.0)
                else:
                    p.data = torch.clamp(p.data, -3.0, 3.0)
                # reinit if NaN/Inf
                if torch.isnan(p.data).any() or torch.isinf(p.data).any():
                    if p.dim() > 1:
                        nn.init.xavier_uniform_(p.data)
                    else:
                        nn.init.zeros_(p.data)
                    p.data = torch.clamp(p.data, -1.0, 1.0)

    def forward(self, spike_info: SpikeInfo) -> torch.Tensor:
        self.batch_count += 1
        if self.batch_count % 5 == 0:
            self._enforce_parameter_bounds()

        # 1) Clean input features
        features = spike_info.firing_rate  # [B, N, C]
        features = torch.nan_to_num(features, nan=0.0, posinf=0.5, neginf=0.0)
        features = torch.clamp(features, 0.0, 2.0)
        B, N, C = features.shape

        # 2) Compute priority & select top-k tokens
        priority = torch.ones(B, N, device=features.device)
        if spike_info.timing_map is not None:
            tm = torch.clamp(spike_info.timing_map, min=0.0)
            priority = 1.0 / (tm + 1e-5)
        if spike_info.interval_map is not None:
            iv = torch.clamp(spike_info.interval_map, min=0.0)
            ip = 1.0 / (iv + 1e-5)
            priority = 0.7 * priority + 0.3 * ip

        priority = torch.nan_to_num(priority, nan=0.0, posinf=1.0, neginf=0.0)
        priority = torch.clamp(priority, 0.0, 5.0)

        k = max(1, int(N * self.sparse_ratio))
        _, idx = torch.topk(priority, k, dim=1)
        idx_sorted, _ = idx.sort(dim=1)

        # 3) Build and save attention_map for FeedbackController
        attn = torch.zeros(B, N, device=features.device, dtype=features.dtype)
        attn.scatter_(1, idx_sorted, 1.0 / k)
        self.attention_map = attn

        # 4) Gather sparse features
        sparse_features = torch.gather(
            features,
            1,
            idx_sorted.unsqueeze(-1).expand(-1, -1, C)
        )  # [B, k, C]

        # 5) Feature enhancement
        x = self.feature_enhancer(sparse_features)
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        x = torch.clamp(x, -2.0, 2.0)

        # 6) Sparse attention layers
        for layer in self.sparse_attention_layers:
            x = layer(x)
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
            x = torch.clamp(x, -2.0, 2.0)

        # 7) Pooling
        pooled = x.mean(dim=1)  # [B, C]
        pooled = torch.nan_to_num(pooled, nan=0.0, posinf=1.0, neginf=-1.0)
        pooled = torch.clamp(pooled, -1.5, 1.5)

        # 8) Classifier & logits normalization
        raw_logits = self.classifier(pooled)  # [B, num_classes]
        raw_logits = torch.nan_to_num(raw_logits, nan=0.0, posinf=3.0, neginf=-3.0)



        # 로그 출력 추가 (DEBUG 모드 또는 training 시)
        if DEBUG or self.training:
            dprint(f"Batch {self.batch_count} Logits:\n{raw_logits}")

        return raw_logits

    def get_last_attention_scores(self):
        scores = []
        for layer in self.sparse_attention_layers:
            if hasattr(layer, 'last_attention_weights') and layer.last_attention_weights is not None:
                scores.append(layer.last_attention_weights)
        return scores

    def compute_per_class_acc(self, logits, labels):
        """클래스별 정확도 계산 및 출력"""
        preds = logits.argmax(dim=1)
        correct = (preds == labels).float()
        per_class_acc = {}
        for cls in range(self.num_classes):
            cls_mask = (labels == cls)
            if cls_mask.sum() > 0:
                per_class_acc[cls] = correct[cls_mask].mean().item() * 100
            else:
                per_class_acc[cls] = 0.0
        dprint(f"Batch {self.batch_count} Per-Class Accuracy: {per_class_acc}")
        return per_class_acc


class ParameterMonitor:
    """파라미터 상태 모니터링 클래스"""
    def __init__(self):
        self.history = []
    
    def check_parameters(self, model):
        """모델 파라미터 상태 체크"""
        max_param = 0
        nan_count = 0
        inf_count = 0
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                max_param = max(max_param, param.abs().max().item())
                nan_count += torch.isnan(param).sum().item()
                inf_count += torch.isinf(param).sum().item()
        
        status = {
            'max_param': max_param,
            'nan_count': nan_count,
            'inf_count': inf_count,
            'is_safe': max_param < 10.0 and nan_count == 0 and inf_count == 0
        }
        
        self.history.append(status)
        return status
class SparseAttentionLayer(nn.Module):
    """🔥 체감형 sparse-attention - 완전 안전 버전 (불필요 clamp 제거)"""
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1, init_gamma: float = 5.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
        self.ffn_norm = nn.LayerNorm(embed_dim)
        self.register_buffer('gamma', torch.tensor(init_gamma))
        self.se_gate = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 4),
            nn.GELU(),
            nn.Linear(embed_dim // 4, embed_dim),
            nn.Sigmoid()
        )
        self.last_attention_weights = None

    @staticmethod
    def _rms(t: torch.Tensor, dim=-1, eps=1e-4):
        var = t.var(dim=dim, keepdim=True, unbiased=False)
        var = torch.clamp(var, min=eps, max=50.0)
        return t / (var + eps).sqrt()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, k, C = x.shape
        residual = x

        # 입력 clamp 제거 (안전하게 남겨두고 싶으면 -8~8 등으로 완화, 일단 완전 제거)
        if DEBUG:
            print(f"[DEBUG][attn] input x: min={x.min().item():.4f}, max={x.max().item():.4f}, mean={x.mean().item():.4f}")

        # Q, K, V projection
        q = self.q_proj(x).view(B, k, self.num_heads, self.head_dim).transpose(1, 2)
        k_ = self.k_proj(x).view(B, k, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, k, self.num_heads, self.head_dim).transpose(1, 2)
        if DEBUG:
            print(f"[DEBUG][attn] q: min={q.min().item():.4f}, max={q.max().item():.4f}, mean={q.mean().item():.4f}")
            print(f"[DEBUG][attn] k: min={k_.min().item():.4f}, max={k_.max().item():.4f}, mean={k_.mean().item():.4f}")
            print(f"[DEBUG][attn] v: min={v.min().item():.4f}, max={v.max().item():.4f}, mean={v.mean().item():.4f}")

        # Attention score 계산
        scores = torch.matmul(q, k_.transpose(-2, -1))
        scores = self._rms(scores)
        scores = torch.nan_to_num(scores, nan=0.0, posinf=1.0, neginf=-1.0)

        # gamma scaling
        scores = scores * self.gamma / math.sqrt(self.head_dim)
        # scores clamp (합리적으로 -10~10 정도만 주석, 필요하면 살릴 것)
        # scores = torch.clamp(scores, -10.0, 10.0)
        if DEBUG:
            print(f"[DEBUG][attn] scores (before softmax): min={scores.min().item():.4f}, max={scores.max().item():.4f}, mean={scores.mean().item():.4f}")

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        if DEBUG:
            print(f"[DEBUG][attn] attn_weights: min={attn.min().item():.4f}, max={attn.max().item():.4f}, mean={attn.mean().item():.4f}")

        self.last_attention_weights = attn.detach()

        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, k, C)
        if DEBUG:
            print(f"[DEBUG][attn] out: min={out.min().item():.4f}, max={out.max().item():.4f}, mean={out.mean().item():.4f}")

        # SE-gate: 0.1~0.9 clamp만 유지 (gradient 폭주 방지)
        gate = self.se_gate(out.mean(dim=1, keepdim=True))
        gate = torch.clamp(gate, 0.1, 0.9)
        out = out * gate

        out = torch.nan_to_num(out, nan=0.0, posinf=1.0, neginf=-1.0)
        # 나머지 clamp 전부 제거

        x = self.norm(residual + self.dropout(out))
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        # clamp 제거
        if DEBUG:
            print(f"[DEBUG][attn] post-norm: min={x.min().item():.4f}, max={x.max().item():.4f}, mean={x.mean().item():.4f}")

        ffn_out = self.ffn(x)
        ffn_out = torch.nan_to_num(ffn_out, nan=0.0, posinf=1.0, neginf=-1.0)
        if DEBUG:
            print(f"[DEBUG][attn] ffn_out: min={ffn_out.min().item():.4f}, max={ffn_out.max().item():.4f}, mean={ffn_out.mean().item():.4f}")

        x = self.ffn_norm(x + ffn_out)
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)
        if DEBUG:
            print(f"[DEBUG][attn] final out: min={x.min().item():.4f}, max={x.max().item():.4f}, mean={x.mean().item():.4f}")

        return x





# ================== FeedbackController 클래스 (기존 유지) ==================
class FeedbackController(nn.Module):
    """
    Channel‑wise feedback that updates SENC thresholds
    based on class‑token attention.
    """
    def __init__(
        self,
        feature_dim: int,          # == embed_dim
        alpha_pos: float   = 0.05,
        alpha_neg: float   = 0.02,
        ema_momentum: float = 0.95,
    ) -> None:
        super().__init__()
        self.alpha_pos   = float(alpha_pos)
        self.alpha_neg   = float(alpha_neg)
        self.momentum    = float(ema_momentum)
        self.feature_dim = int(feature_dim)

        # 🚨 초기부터 embed_dim 크기로 버퍼 생성
        self.register_buffer(
            "ema_activity",
            torch.zeros(self.feature_dim, dtype=torch.float32)
        )

    # ------------------------------------------------------------------
    @torch.no_grad()
    def forward(
        self,
        senc,               # SENC module (threshold update 대상)
        si,                 # SpikeInfo after LI
        att: Optional[torch.Tensor] = None,  # attention map [B,P]
    ):
        if att is None or att.numel() == 0:
            return
        if att.shape[1] != si.firing_rate.shape[1]:
            return

        # 1) normalize attention
        att_norm = att / (att.sum(dim=-1, keepdim=True) + 1e-6)    # [B,P]
        # 2) weighted channel activity
        #    si.firing_rate: [B,P,C] → einsum → [B,C]
        weighted_activity = torch.einsum("bpc,bp->bc", si.firing_rate, att_norm)
        channel_activity  = weighted_activity.mean(dim=0)           # [C]

        # 3) EMA 업데이트
        self.ema_activity.mul_(self.momentum).add_(
            channel_activity, alpha=1.0 - self.momentum
        )

        # 4) Threshold adjust (예시: 간단 가중치 적용)
        delta = torch.where(
            channel_activity > self.ema_activity,
            -self.alpha_pos,
            self.alpha_neg,
        )
# ================== 유틸리티 함수들 (기존 유지) ==================
def get_model_complexity_stats(model: nn.Module) -> Dict:
    param_counts = sum(p.numel() for p in model.parameters())
    trainable_counts = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {'total_parameters': param_counts, 'trainable_parameters': trainable_counts, 'model_size_mb': param_counts * 4 / (1024**2)}

def analyze_spike_patterns(spike_info: SpikeInfo) -> Dict:
    fr, tm = spike_info.firing_rate, spike_info.timing_map
    spike_stats = {'mean_firing_rate': fr.mean().item(), 'sparsity': (fr == 0).float().mean().item()}
    timing_stats = {'mean_timing': tm.mean().item(), 'early_spike_ratio': (tm < tm.mean()).float().mean().item()} if tm is not None else {}
    return {'spike_statistics': spike_stats, 'timing_statistics': timing_stats}

def debug_spike_info(spike_info: SpikeInfo, stage_name: str):
    if not DEBUG: return
    dprint(f"\n[DEBUG_SPIKE_INFO] {stage_name}")
    if spike_info is None:
        dprint("  SpikeInfo is None.")
        return
    dprint(f"  semantic_type: {spike_info.semantic_type}, resolution_level: {spike_info.resolution_level}")
    dprint(f"  grid_size: {spike_info.grid_size}")
    if spike_info.firing_rate is not None:
        dprint(f"  firing_rate: {spike_info.firing_rate.shape}, mean={spike_info.firing_rate.mean():.4f}, std={spike_info.firing_rate.std():.4f}")
    if spike_info.timing_map is not None:
        dprint(f"  timing_map: {spike_info.timing_map.shape}, mean={spike_info.timing_map.mean():.4f}")
    if spike_info.interval_map is not None:
        dprint(f"  interval_map: {spike_info.interval_map.shape}, mean={spike_info.interval_map.mean():.4f}")
    if spike_info.burst_map is not None:
        dprint(f"  burst_map: {spike_info.burst_map.shape}, mean={spike_info.burst_map.mean():.4f}")
    if spike_info.spatial_coords is not None:
        dprint(f"  spatial_coords: {spike_info.spatial_coords.shape}")

if __name__ == "__main__":
    print("🔥 STRAW Layers Module (v3.0) - BiologicalLI + True Sparse Attention!")
    print("✅ Features: BiologicalLI with Zero Padding, SC with True Sparse Attention")
    print("🎯 LI: Biological lateral inhibition + Top-K selection")
    print("🎯 SC: Real sparse attention (token reduction)")
    print("🎯 Computational Efficiency: ~50% reduction in attention complexity")
    print("🧠 Biological realism: Excitatory/Inhibitory separation + LICNN formula")

    # --- Example Usage for Debugging ---
    set_debug_mode(True)
    B, T, C_in, H_in, W_in = 2, 16, 2, 128, 128
    
    # Model components
    senc = SENC(in_channels=C_in, embed_dim=256, time_steps=T, use_pyramid=True, final_tokens=256)
    msp = MSP(embed_dim=256, patch_scales=[4, 8, 16])
    patch_grouper = PatchGrouper()
    li = LI(embed_dim=256)
    sc = SC(embed_dim=256, num_classes=10, sparse_ratio=0.85)

    # Mock input
    mock_input = torch.rand(B, T, C_in, H_in, W_in)
    
    # Forward pass
    senc_out = senc(mock_input)
    msp_out = msp(senc_out)
    grouped_out = patch_grouper(msp_out)
    li_out = li(grouped_out)
    final_logits = sc(li_out)
