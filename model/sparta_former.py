"""
SPARTA-Former: Spiking Self-Attention with Temporal Bias

Spikformer의 SSA 구조에 SPARTA의 temporal features를 attention bias로 통합.

핵심 수식:
    attn = softmax(Q @ K.T / sqrt(d) + λ * temporal_bias) @ V

    where temporal_bias = α*timing_score + β*interval_score + γ*firing_score

Reference:
    - Spikformer: When Spiking Neural Network Meets Transformer (ICLR 2023)
    - SPARTA: Spike-based Attention with Temporal Awareness
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Tuple, Optional, Dict, Any
from functools import partial
import logging

from spikingjelly.activation_based import surrogate, functional
from spikingjelly.activation_based.neuron import LIFNode, ParametricLIFNode
from timm.models.layers import trunc_normal_, DropPath

from .temporal_attention import (
    extract_timing_map,
    extract_interval_map,
    extract_firing_rate,
    TemporalSpikeFeatures,
)
from .layers import SpikeInfo

# Suppress SpikingJelly reset warnings (only suppress 'root' logger warnings)
logging.getLogger('root').setLevel(logging.ERROR)
logging.getLogger('spikingjelly').setLevel(logging.ERROR)

# Module-level PLIF configuration (set by factory function)
_USE_PLIF_DEFAULT = True


def create_lif_node(tau: float = 2.0, v_threshold: float = 1.0,
                    detach_reset: bool = True, use_plif: bool = None) -> nn.Module:
    """
    Create a LIF node with multi-step mode.

    Args:
        tau: membrane time constant (initial value if learnable)
        v_threshold: firing threshold
        detach_reset: whether to detach reset
        use_plif: if True, use ParametricLIFNode (learnable tau). None uses _USE_PLIF_DEFAULT.

    Returns:
        LIF neuron module
    """
    global _USE_PLIF_DEFAULT
    if use_plif is None:
        use_plif = _USE_PLIF_DEFAULT

    if use_plif:
        return ParametricLIFNode(
            init_tau=tau,
            v_threshold=v_threshold,
            detach_reset=detach_reset,
            surrogate_function=surrogate.ATan(alpha=2.0),
            step_mode='m'  # multi-step mode
        )
    else:
        return LIFNode(
            tau=tau,
            v_threshold=v_threshold,
            detach_reset=detach_reset,
            surrogate_function=surrogate.ATan(alpha=2.0),
            step_mode='m'  # multi-step mode
        )


class MLP(nn.Module):
    """Spiking MLP block."""

    def __init__(self, in_features: int, hidden_features: int = None,
                 out_features: int = None, drop: float = 0., use_plif: bool = True):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1_conv = nn.Conv1d(in_features, hidden_features, kernel_size=1, stride=1)
        self.fc1_bn = nn.BatchNorm1d(hidden_features)
        self.fc1_lif = create_lif_node(tau=2.0, detach_reset=True, use_plif=use_plif)

        self.fc2_conv = nn.Conv1d(hidden_features, out_features, kernel_size=1, stride=1)
        self.fc2_bn = nn.BatchNorm1d(out_features)
        self.fc2_lif = create_lif_node(tau=2.0, detach_reset=True, use_plif=use_plif)

        self.c_hidden = hidden_features
        self.c_output = out_features

    def forward(self, x: Tensor) -> Tensor:
        """
        Args:
            x: [T, B, C, N]
        """
        T, B, C, N = x.shape

        x = self.fc1_conv(x.flatten(0, 1))  # [T*B, hidden, N]
        x = self.fc1_bn(x).reshape(T, B, self.c_hidden, N).contiguous()
        x = self.fc1_lif(x)

        x = self.fc2_conv(x.flatten(0, 1))  # [T*B, C, N]
        x = self.fc2_bn(x).reshape(T, B, self.c_output, N).contiguous()
        x = self.fc2_lif(x)

        return x


class TemporalSSA(nn.Module):
    """
    Temporal Spiking Self-Attention

    Spikformer의 SSA에 temporal awareness를 추가한 버전.

    Attention Modes:
        - 'bias': attention score에 temporal bias 추가 (original)
        - 'gating': attention output에 temporal gate 적용 (recommended)
        - 'spike_driven': Spike-Driven style O(N) attention + gating

    핵심 수식 (gating mode):
        attn_out = SSA(Q, K, V)  # standard spiking self-attention
        gate = sigmoid(α*timing + β*interval + γ*firing)
        output = attn_out * gate

    핵심 수식 (spike_driven mode):
        kv = K * V  # element-wise, O(N)
        attn_out = Q * sum(kv)
        gate = sigmoid(α*timing + β*interval + γ*firing)
        output = attn_out * gate

    Args:
        dim: embedding dimension
        num_heads: number of attention heads
        timing_weight: α - weight for first spike timing
        interval_weight: β - weight for inter-spike interval
        firing_weight: γ - weight for firing rate
        bias_scale: λ - scale for temporal bias/gating strength
        learnable_weights: if True, α, β, γ are learnable
        attention_mode: 'bias', 'gating', or 'spike_driven'
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        attn_drop: float = 0.,
        proj_drop: float = 0.,
        timing_weight: float = 0.4,
        interval_weight: float = 0.3,
        firing_weight: float = 0.3,
        bias_scale: float = 1.0,
        learnable_weights: bool = True,
        attention_mode: str = 'gating',  # 'bias', 'gating', or 'spike_driven'
    ):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."
        assert attention_mode in ['bias', 'gating', 'spike_driven'], \
            f"attention_mode must be 'bias', 'gating', or 'spike_driven', got {attention_mode}"

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 0.25  # Spikformer uses fixed scale
        self.attention_mode = attention_mode
        self.bias_scale = nn.Parameter(torch.tensor(bias_scale)) if learnable_weights else bias_scale
        self.learnable_weights = learnable_weights

        # Temporal weight parameters
        if learnable_weights:
            init_weights = torch.tensor([timing_weight, interval_weight, firing_weight])
            init_weights = init_weights / init_weights.sum()
            init_logits = torch.log(init_weights + 1e-8)
            self.temporal_logits = nn.Parameter(init_logits)
        else:
            total = timing_weight + interval_weight + firing_weight
            self.register_buffer('_temporal_weights', torch.tensor([
                timing_weight / total,
                interval_weight / total,
                firing_weight / total
            ]))

        # Q, K, V projections (use PLIF for learnable tau)
        self.q_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=qkv_bias)
        self.q_bn = nn.BatchNorm1d(dim)
        self.q_lif = create_lif_node(tau=2.0, detach_reset=True, use_plif=True)

        self.k_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=qkv_bias)
        self.k_bn = nn.BatchNorm1d(dim)
        self.k_lif = create_lif_node(tau=2.0, detach_reset=True, use_plif=True)

        self.v_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1, bias=qkv_bias)
        self.v_bn = nn.BatchNorm1d(dim)
        self.v_lif = create_lif_node(tau=2.0, detach_reset=True, use_plif=True)

        # Attention processing
        self.attn_lif = create_lif_node(tau=2.0, v_threshold=0.5, detach_reset=True, use_plif=True)

        # Output projection
        self.proj_conv = nn.Conv1d(dim, dim, kernel_size=1, stride=1)
        self.proj_bn = nn.BatchNorm1d(dim)
        self.proj_lif = create_lif_node(tau=2.0, detach_reset=True, use_plif=True)

        # For visualization
        self.last_attn_weights = None
        self.last_temporal_bias = None

    def get_temporal_weights(self) -> Tensor:
        """Get normalized temporal weights [α, β, γ]."""
        if self.learnable_weights:
            return F.softmax(self.temporal_logits, dim=0)
        return self._temporal_weights

    @property
    def alpha(self) -> float:
        return self.get_temporal_weights()[0].item()

    @property
    def beta(self) -> float:
        return self.get_temporal_weights()[1].item()

    @property
    def gamma(self) -> float:
        return self.get_temporal_weights()[2].item()

    def _safe_normalize(self, x: Tensor, eps: float = 1e-6) -> Tensor:
        """Min-max normalize to [0, 1], NaN-safe."""
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        x_min = x.min(dim=-1, keepdim=True).values
        x_max = x.max(dim=-1, keepdim=True).values
        denom = (x_max - x_min).clamp(min=eps)
        return (x - x_min) / denom

    def compute_temporal_bias(self, spike_history: Tensor, target_n: int = None) -> Tensor:
        """
        Compute temporal bias from spike history.

        Args:
            spike_history: [T, B, C, H, W]
            target_n: target number of tokens (for interpolation)

        Returns:
            temporal_bias: [B, N] where N = target_n or H*W
        """
        # Extract temporal features
        timing_map = extract_timing_map(spike_history)      # [B, N]
        interval_map = extract_interval_map(spike_history)  # [B, N]
        firing_rate = extract_firing_rate(spike_history)    # [B, N]

        # Interpolate to target size if needed
        if target_n is not None and timing_map.shape[1] != target_n:
            timing_map = F.interpolate(
                timing_map.unsqueeze(1), size=target_n, mode='linear', align_corners=False
            ).squeeze(1)
            interval_map = F.interpolate(
                interval_map.unsqueeze(1), size=target_n, mode='linear', align_corners=False
            ).squeeze(1)
            firing_rate = F.interpolate(
                firing_rate.unsqueeze(1), size=target_n, mode='linear', align_corners=False
            ).squeeze(1)

        # Normalize to [0, 1]
        timing_norm = self._safe_normalize(timing_map)
        interval_norm = self._safe_normalize(interval_map)
        firing_norm = self._safe_normalize(firing_rate)

        # Compute scores (higher = more important)
        timing_score = 1.0 - timing_norm      # Early spike = high score
        interval_score = 1.0 - interval_norm  # Short interval = high score
        firing_score = firing_norm            # High firing = high score

        # Weighted sum
        weights = self.get_temporal_weights()
        temporal_bias = (
            weights[0] * timing_score +
            weights[1] * interval_score +
            weights[2] * firing_score
        )

        return temporal_bias

    def compute_temporal_gate(self, spike_history: Tensor, target_n: int = None) -> Tensor:
        """
        Compute temporal gate from spike history.

        Args:
            spike_history: [T, B, C, H, W]
            target_n: target number of tokens

        Returns:
            gate: [B, N] values in [0, 1] via sigmoid
        """
        temporal_score = self.compute_temporal_bias(spike_history, target_n)  # [B, N]
        bias_scale = self.bias_scale if isinstance(self.bias_scale, float) else self.bias_scale.abs()
        gate = torch.sigmoid(bias_scale * temporal_score)  # [B, N], 0~1
        return gate

    def forward(self, x: Tensor, spike_history: Optional[Tensor] = None) -> Tensor:
        """
        Args:
            x: [T, B, C, N] input features
            spike_history: [T, B, C, H, W] spike history for temporal awareness

        Returns:
            output: [T, B, C, N]
        """
        T, B, C, N = x.shape

        # Q, K, V projections through spiking neurons
        x_for_qkv = x.flatten(0, 1)  # [T*B, C, N]

        q = self.q_conv(x_for_qkv)
        q = self.q_bn(q).reshape(T, B, C, N).contiguous()
        q = self.q_lif(q)
        q = q.transpose(-1, -2).reshape(T, B, N, self.num_heads, self.head_dim)
        q = q.permute(0, 1, 3, 2, 4).contiguous()  # [T, B, heads, N, head_dim]

        k = self.k_conv(x_for_qkv)
        k = self.k_bn(k).reshape(T, B, C, N).contiguous()
        k = self.k_lif(k)
        k = k.transpose(-1, -2).reshape(T, B, N, self.num_heads, self.head_dim)
        k = k.permute(0, 1, 3, 2, 4).contiguous()  # [T, B, heads, N, head_dim]

        v = self.v_conv(x_for_qkv)
        v = self.v_bn(v).reshape(T, B, C, N).contiguous()
        v = self.v_lif(v)
        v = v.transpose(-1, -2).reshape(T, B, N, self.num_heads, self.head_dim)
        v = v.permute(0, 1, 3, 2, 4).contiguous()  # [T, B, heads, N, head_dim]

        # Compute temporal gate/bias if spike_history provided
        temporal_gate = None
        if spike_history is not None:
            if self.attention_mode == 'bias':
                temporal_bias = self.compute_temporal_bias(spike_history, target_n=N)  # [B, N]
                self.last_temporal_bias = temporal_bias.detach()
            else:  # 'gating' or 'spike_driven'
                temporal_gate = self.compute_temporal_gate(spike_history, target_n=N)  # [B, N]
                self.last_temporal_bias = temporal_gate.detach()

        # ===== ATTENTION MODE DISPATCH =====
        if self.attention_mode == 'spike_driven':
            # Spike-Driven Attention: Q * (K * V), O(N) linear complexity
            # Reference: Spike-Driven Transformer (NIPS 2023)
            kv = k * v  # [T, B, heads, N, head_dim] element-wise
            kv_sum = kv.sum(dim=3, keepdim=True)  # [T, B, heads, 1, head_dim] - global context
            out = q * kv_sum  # [T, B, heads, N, head_dim] - broadcast multiply

            # Apply temporal gate if available
            if temporal_gate is not None:
                # gate: [B, N] -> [1, B, 1, N, 1]
                gate_expanded = temporal_gate.unsqueeze(0).unsqueeze(2).unsqueeze(-1)
                out = out * gate_expanded

            out = out.transpose(3, 4).reshape(T, B, C, N).contiguous()

            # Store for visualization (dummy attention map for spike_driven)
            self.last_attn_weights = temporal_gate.unsqueeze(-1).expand(-1, -1, N).detach() if temporal_gate is not None else None

        else:  # 'bias' or 'gating' mode - use standard Q @ K.T attention
            # Standard Spiking Self-Attention: Q @ K.T @ V
            attn = q @ k.transpose(-2, -1)  # [T, B, heads, N, N]

            # Add temporal bias for 'bias' mode
            if self.attention_mode == 'bias' and spike_history is not None:
                bias_scale = self.bias_scale if isinstance(self.bias_scale, float) else self.bias_scale.abs()
                temporal_bias_expanded = temporal_bias.unsqueeze(0).unsqueeze(2).unsqueeze(3)
                # [1, B, 1, 1, N] - bias for each key position
                attn = attn + bias_scale * temporal_bias_expanded

            # Apply scale
            attn = attn * self.scale

            # Store attention weights for visualization
            self.last_attn_weights = attn.detach().mean(dim=(0, 2))  # [B, N, N]

            # Attention @ V
            out = attn @ v  # [T, B, heads, N, head_dim]

            # Apply temporal gate for 'gating' mode
            if self.attention_mode == 'gating' and temporal_gate is not None:
                # gate: [B, N] -> [1, B, 1, N, 1]
                gate_expanded = temporal_gate.unsqueeze(0).unsqueeze(2).unsqueeze(-1)
                out = out * gate_expanded

            out = out.transpose(3, 4).reshape(T, B, C, N).contiguous()

        # Post-attention LIF
        out = self.attn_lif(out)

        # Output projection
        out = out.flatten(0, 1)  # [T*B, C, N]
        out = self.proj_conv(out)
        out = self.proj_bn(out).reshape(T, B, C, N)
        out = self.proj_lif(out)

        return out

    def extra_repr(self) -> str:
        w = self.get_temporal_weights()
        return (
            f'dim={self.dim}, num_heads={self.num_heads}, mode={self.attention_mode}, '
            f'α={w[0].item():.3f}, β={w[1].item():.3f}, γ={w[2].item():.3f}'
        )


class Block(nn.Module):
    """Transformer block with TemporalSSA."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.,
        qkv_bias: bool = False,
        drop: float = 0.,
        attn_drop: float = 0.,
        drop_path: float = 0.,
        timing_weight: float = 0.4,
        interval_weight: float = 0.3,
        firing_weight: float = 0.3,
        bias_scale: float = 1.0,
        learnable_weights: bool = True,
        attention_mode: str = 'gating',
    ):
        super().__init__()

        self.attn = TemporalSSA(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            timing_weight=timing_weight,
            interval_weight=interval_weight,
            firing_weight=firing_weight,
            bias_scale=bias_scale,
            learnable_weights=learnable_weights,
            attention_mode=attention_mode,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)

    def forward(self, x: Tensor, spike_history: Optional[Tensor] = None) -> Tensor:
        """
        Args:
            x: [T, B, C, N]
            spike_history: [T, B, C, H, W]
        """
        x = x + self.drop_path(self.attn(x, spike_history))
        x = x + self.drop_path(self.mlp(x))
        return x


class SPS(nn.Module):
    """
    Spiking Patch Splitting - Encoder from Spikformer.

    4-stage convolutional encoder with MaxPool downsampling.
    128x128 → 64 → 32 → 16 → 8 (with embed_dim channels)
    """

    def __init__(
        self,
        img_size_h: int = 128,
        img_size_w: int = 128,
        patch_size: int = 16,
        in_channels: int = 2,
        embed_dims: int = 256,
    ):
        super().__init__()
        self.image_size = [img_size_h, img_size_w]
        self.patch_size = patch_size
        self.C = in_channels
        self.H = img_size_h // patch_size
        self.W = img_size_w // patch_size
        self.num_patches = self.H * self.W
        self.embed_dims = embed_dims

        # Stage 1: input → embed_dims//8
        self.proj_conv = nn.Conv2d(in_channels, embed_dims//8, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj_bn = nn.BatchNorm2d(embed_dims//8)
        self.proj_lif = create_lif_node(tau=2.0, detach_reset=True, use_plif=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Stage 2: embed_dims//8 → embed_dims//4
        self.proj_conv1 = nn.Conv2d(embed_dims//8, embed_dims//4, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj_bn1 = nn.BatchNorm2d(embed_dims//4)
        self.proj_lif1 = create_lif_node(tau=2.0, detach_reset=True, use_plif=True)
        self.maxpool1 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Stage 3: embed_dims//4 → embed_dims//2
        self.proj_conv2 = nn.Conv2d(embed_dims//4, embed_dims//2, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj_bn2 = nn.BatchNorm2d(embed_dims//2)
        self.proj_lif2 = create_lif_node(tau=2.0, detach_reset=True, use_plif=True)
        self.maxpool2 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Stage 4: embed_dims//2 → embed_dims
        self.proj_conv3 = nn.Conv2d(embed_dims//2, embed_dims, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj_bn3 = nn.BatchNorm2d(embed_dims)
        self.proj_lif3 = create_lif_node(tau=2.0, detach_reset=True, use_plif=True)
        self.maxpool3 = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # Relative position encoding
        self.rpe_conv = nn.Conv2d(embed_dims, embed_dims, kernel_size=3, stride=1, padding=1, bias=False)
        self.rpe_bn = nn.BatchNorm2d(embed_dims)
        self.rpe_lif = create_lif_node(tau=2.0, detach_reset=True, use_plif=True)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Args:
            x: [T, B, C, H, W]

        Returns:
            features: [T, B, embed_dims, N] where N = (H//16) * (W//16)
            spike_history: [T, B, embed_dims, H', W'] for temporal bias
        """
        T, B, C, H, W = x.shape

        # Stage 1
        x = self.proj_conv(x.flatten(0, 1))  # [T*B, embed//8, H, W]
        x = self.proj_bn(x).reshape(T, B, -1, H, W).contiguous()
        x = self.proj_lif(x).flatten(0, 1).contiguous()
        x = self.maxpool(x)  # [T*B, embed//8, H//2, W//2]

        # Stage 2
        x = self.proj_conv1(x)
        x = self.proj_bn1(x).reshape(T, B, -1, H//2, W//2).contiguous()
        x = self.proj_lif1(x).flatten(0, 1).contiguous()
        x = self.maxpool1(x)  # [T*B, embed//4, H//4, W//4]

        # Stage 3
        x = self.proj_conv2(x)
        x = self.proj_bn2(x).reshape(T, B, -1, H//4, W//4).contiguous()
        x = self.proj_lif2(x).flatten(0, 1).contiguous()
        x = self.maxpool2(x)  # [T*B, embed//2, H//8, W//8]

        # Stage 4
        x = self.proj_conv3(x)
        x = self.proj_bn3(x).reshape(T, B, -1, H//8, W//8).contiguous()
        spike_history = self.proj_lif3(x)  # [T, B, embed, H//8, W//8] - save for temporal bias
        x = spike_history.flatten(0, 1).contiguous()
        x = self.maxpool3(x)  # [T*B, embed, H//16, W//16]

        # RPE
        x_rpe = self.rpe_conv(x)
        x_rpe = self.rpe_bn(x_rpe).reshape(T, B, -1, H//16, W//16).contiguous()
        x_rpe = self.rpe_lif(x_rpe).flatten(0, 1)
        x = x + x_rpe

        # Flatten spatial dims
        x = x.reshape(T, B, self.embed_dims, -1).contiguous()  # [T, B, C, N]

        return x, spike_history


class SPARTAFormer(nn.Module):
    """
    SPARTA-Former: Spikformer with Temporal Attention Bias

    Architecture:
        SPS Encoder → [TemporalSSA Block × depth] → Classifier

    Args:
        img_size: input image size (H, W)
        patch_size: patch size for tokenization
        in_channels: input channels (2 for DVS)
        num_classes: number of output classes
        embed_dim: embedding dimension
        depth: number of transformer blocks
        num_heads: number of attention heads
        mlp_ratio: MLP hidden dim ratio
        timing_weight: α for temporal bias
        interval_weight: β for temporal bias
        firing_weight: γ for temporal bias
        bias_scale: λ for temporal bias strength
        learnable_weights: if True, temporal weights are learnable
        drop_rate: dropout rate
        drop_path_rate: stochastic depth rate
    """

    def __init__(
        self,
        img_size: int = 128,
        patch_size: int = 16,
        in_channels: int = 2,
        num_classes: int = 11,
        embed_dim: int = 256,
        depth: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 4.,
        timing_weight: float = 0.4,
        interval_weight: float = 0.3,
        firing_weight: float = 0.3,
        bias_scale: float = 1.0,
        learnable_weights: bool = True,
        attention_mode: str = 'gating',  # 'bias', 'gating', or 'spike_driven'
        qkv_bias: bool = False,
        drop_rate: float = 0.,
        attn_drop_rate: float = 0.,
        drop_path_rate: float = 0.,
        **kwargs,
    ):
        super().__init__()

        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.depth = depth
        self.img_size = img_size
        self.attention_mode = attention_mode

        # Patch embedding (SPS encoder)
        self.patch_embed = SPS(
            img_size_h=img_size,
            img_size_w=img_size,
            patch_size=patch_size,
            in_channels=in_channels,
            embed_dims=embed_dim,
        )
        num_patches = self.patch_embed.num_patches

        # Positional embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))

        # Stochastic depth decay rule
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]

        # Transformer blocks
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[i],
                timing_weight=timing_weight,
                interval_weight=interval_weight,
                firing_weight=firing_weight,
                bias_scale=bias_scale,
                learnable_weights=learnable_weights,
                attention_mode=attention_mode,
            )
            for i in range(depth)
        ])

        # Classification head
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        # Initialize weights
        trunc_normal_(self.pos_embed, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x: Tensor) -> Tensor:
        """
        Args:
            x: [T, B, C, H, W]

        Returns:
            features: [T, B, embed_dim]
        """
        # Encode patches
        x, spike_history = self.patch_embed(x)  # [T, B, C, N], [T, B, C, H', W']

        # Transformer blocks with temporal bias
        for blk in self.blocks:
            x = blk(x, spike_history)

        # Global average pooling over tokens
        x = x.mean(dim=3)  # [T, B, C]

        return x

    def forward(self, x: Tensor) -> Tuple[Tensor, Optional[Dict]]:
        """
        Args:
            x: [B, T, C, H, W] input tensor

        Returns:
            logits: [B, num_classes]
            mapping_info: None (for compatibility)
        """
        # Handle input format
        if x.dim() == 4:
            x = x.unsqueeze(1)  # [B, C, H, W] → [B, 1, C, H, W]

        # Permute to [T, B, C, H, W]
        x = x.permute(1, 0, 2, 3, 4).contiguous()

        # Reset all spiking neurons
        functional.reset_net(self)

        # Forward features
        x = self.forward_features(x)  # [T, B, C]

        # Average over time and classify
        x = x.mean(dim=0)  # [B, C]
        x = self.norm(x)
        logits = self.head(x)  # [B, num_classes]

        return logits, None

    def forward_with_info(self, x: Tensor) -> Tuple[Tensor, Optional[SpikeInfo]]:
        """Forward with SpikeInfo for visualization."""
        # Handle input format
        if x.dim() == 4:
            x = x.unsqueeze(1)

        x = x.permute(1, 0, 2, 3, 4).contiguous()
        functional.reset_net(self)

        # Get patch embeddings and spike history
        encoded, spike_history = self.patch_embed(x)

        # Through blocks
        features = encoded
        for blk in self.blocks:
            features = blk(features, spike_history)

        # Pool and classify
        pooled = features.mean(dim=3)  # [T, B, C]
        pooled = pooled.mean(dim=0)    # [B, C]
        pooled = self.norm(pooled)
        logits = self.head(pooled)

        # Create SpikeInfo
        T, B, C, H, W = spike_history.shape
        spike_info = SpikeInfo(
            firing_rate=spike_history.mean(dim=0).flatten(2).transpose(1, 2),  # [B, N, C]
            timing_map=extract_timing_map(spike_history),
            spike_history=spike_history,
            spatial_coords=None,
            semantic_type="sparta_former",
            resolution_level=0,
            grid_size=(H, W),
            interval_map=extract_interval_map(spike_history),
            burst_map=None,
            membrane_state=None,
        )

        return logits, spike_info

    def get_temporal_weights(self) -> Dict[str, float]:
        """Get current temporal weights from all blocks."""
        weights = {}
        for i, blk in enumerate(self.blocks):
            w = blk.attn.get_temporal_weights()
            weights[f'block_{i}'] = {
                'alpha': w[0].item(),
                'beta': w[1].item(),
                'gamma': w[2].item(),
            }
        return weights

    def get_complexity_stats(self) -> Dict[str, Any]:
        """Get model complexity statistics."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        # Layer-wise parameter counts
        encoder_params = sum(p.numel() for p in self.patch_embed.parameters())
        block_params = sum(p.numel() for p in self.blocks.parameters())
        head_params = sum(p.numel() for p in self.head.parameters())
        norm_params = sum(p.numel() for p in self.norm.parameters())

        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'embed_dim': self.embed_dim,
            'depth': self.depth,
            'num_classes': self.num_classes,
            'layer_parameters': {
                'patch_embed (SPS)': encoder_params,
                'transformer_blocks': block_params,
                'norm': norm_params,
                'head': head_params,
            }
        }


def create_sparta_former(cfg=None, **kwargs) -> SPARTAFormer:
    """Factory function for SPARTAFormer."""
    global _USE_PLIF_DEFAULT

    defaults = {
        'img_size': 128,
        'patch_size': 16,
        'in_channels': 2,
        'num_classes': 11,
        'embed_dim': 256,
        'depth': 2,
        'num_heads': 8,
        'mlp_ratio': 4.,
        'timing_weight': 0.4,
        'interval_weight': 0.3,
        'firing_weight': 0.3,
        'bias_scale': 1.0,
        'learnable_weights': True,
        'attention_mode': 'gating',  # 'bias', 'gating', or 'spike_driven'
        'drop_rate': 0.1,
        'drop_path_rate': 0.1,
    }

    # PLIF configuration (module-level setting)
    use_plif = True  # default

    if cfg is not None:
        # Extract from config
        for key in ['num_classes', 'embed_dim', 'depth', 'num_heads',
                    'mlp_ratio', 'drop_rate', 'in_channels']:
            if hasattr(cfg, key):
                defaults[key] = getattr(cfg, key)
            elif isinstance(cfg, dict) and key in cfg:
                defaults[key] = cfg[key]

        # Input size
        if hasattr(cfg, 'input_size'):
            defaults['img_size'] = cfg.input_size
        elif isinstance(cfg, dict) and 'input_size' in cfg:
            defaults['img_size'] = cfg['input_size']

        # PLIF config
        if hasattr(cfg, 'use_plif'):
            use_plif = cfg.use_plif
        elif isinstance(cfg, dict) and 'use_plif' in cfg:
            use_plif = cfg['use_plif']

        # Temporal attention config
        if hasattr(cfg, 'temporal_attention'):
            ta = cfg.temporal_attention
            if hasattr(ta, 'timing_weight'):
                defaults['timing_weight'] = ta.timing_weight
            if hasattr(ta, 'interval_weight'):
                defaults['interval_weight'] = ta.interval_weight
            if hasattr(ta, 'firing_weight'):
                defaults['firing_weight'] = ta.firing_weight
            if hasattr(ta, 'bias_scale'):
                defaults['bias_scale'] = ta.bias_scale
            if hasattr(ta, 'learnable_weights'):
                defaults['learnable_weights'] = ta.learnable_weights
            if hasattr(ta, 'attention_mode'):
                defaults['attention_mode'] = ta.attention_mode
        elif isinstance(cfg, dict) and 'temporal_attention' in cfg:
            ta = cfg['temporal_attention']
            defaults['timing_weight'] = ta.get('timing_weight', 0.4)
            defaults['interval_weight'] = ta.get('interval_weight', 0.3)
            defaults['firing_weight'] = ta.get('firing_weight', 0.3)
            defaults['bias_scale'] = ta.get('bias_scale', 1.0)
            defaults['learnable_weights'] = ta.get('learnable_weights', True)
            defaults['attention_mode'] = ta.get('attention_mode', 'gating')

    defaults.update(kwargs)

    # Set module-level PLIF config BEFORE creating model
    _USE_PLIF_DEFAULT = use_plif

    print(f"[SPARTAFormer Factory] Creating model with:")
    print(f"  num_classes: {defaults['num_classes']}")
    print(f"  embed_dim: {defaults['embed_dim']}")
    print(f"  depth: {defaults['depth']}")
    print(f"  num_heads: {defaults['num_heads']}")
    print(f"  use_plif: {use_plif} ({'ParametricLIFNode' if use_plif else 'LIFNode'})")
    print(f"  attention_mode: {defaults['attention_mode']}")
    print(f"  temporal weights: α={defaults['timing_weight']}, β={defaults['interval_weight']}, γ={defaults['firing_weight']}")
    print(f"  bias_scale: {defaults['bias_scale']}")
    print(f"  learnable_weights: {defaults['learnable_weights']}")

    return SPARTAFormer(**defaults)


# Convenience aliases
sparta_former_small = lambda **kw: create_sparta_former(embed_dim=192, depth=2, num_heads=6, **kw)
sparta_former_base = lambda **kw: create_sparta_former(embed_dim=256, depth=2, num_heads=8, **kw)
sparta_former_large = lambda **kw: create_sparta_former(embed_dim=384, depth=4, num_heads=12, **kw)
