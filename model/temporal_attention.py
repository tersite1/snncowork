"""
Spike Temporal Attention Module

핵심 아이디어:
- timing: 빠른 발화 = 중요한 정보
- interval: 짧은 발화 간격 = 활발한 뉴런
- firing_rate: 높은 발화율 = 강한 신호

이 모듈은 다른 SNN 모델에도 플러그인 가능한 독립적인 어텐션 메커니즘입니다.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Tuple, Optional, NamedTuple


class TemporalSpikeFeatures(NamedTuple):
    """Temporal spike feature container"""
    timing_map: Tensor      # [B, N] 최초 발화 시점
    interval_map: Tensor    # [B, N] 평균 발화 간격
    firing_rate: Tensor     # [B, N] 발화율


def extract_timing_map(spike_history: Tensor, threshold: float = 0.0) -> Tensor:
    """
    Extract first spike timing for each spatial location.
    NaN-safe implementation.
    """
    T, B, C, H, W = spike_history.shape
    device = spike_history.device

    # Sum over channels
    spikes = spike_history.sum(dim=2)  # [T, B, H, W]

    # Find first spike using cumsum trick (avoids inf)
    is_spike = (spikes > threshold).float()

    # Cumulative sum to find first spike
    cumsum = is_spike.cumsum(dim=0)  # [T, B, H, W]

    # First spike is where cumsum first becomes 1
    first_spike_mask = (cumsum == 1) & (is_spike == 1)

    # Time indices
    time_indices = torch.arange(T, device=device, dtype=torch.float32).view(T, 1, 1, 1)

    # Get first spike time (use T as default for no-spike locations)
    timing_map = torch.where(
        first_spike_mask,
        time_indices.expand_as(spikes),
        torch.zeros_like(spikes)
    ).sum(dim=0)  # [B, H, W]

    # For locations with no spikes, set to T
    has_spike = is_spike.sum(dim=0) > 0  # [B, H, W]
    timing_map = torch.where(has_spike, timing_map, torch.full_like(timing_map, float(T)))

    return timing_map.view(B, -1)  # [B, H*W]


def extract_interval_map(spike_history: Tensor, threshold: float = 0.0) -> Tensor:
    """
    Extract average inter-spike interval for each spatial location.
    NaN-safe implementation.
    """
    T, B, C, H, W = spike_history.shape
    device = spike_history.device

    # Sum over channels
    spikes = spike_history.sum(dim=2)  # [T, B, H, W]

    # Count spikes per location
    is_spike = (spikes > threshold).float()
    spike_count = is_spike.sum(dim=0)  # [B, H, W]

    # Estimate interval: T / (spike_count + 1)
    # Clamp spike_count to avoid division issues
    spike_count_safe = spike_count.clamp(min=0.5)
    interval_map = T / spike_count_safe

    # Clamp to reasonable range
    interval_map = interval_map.clamp(max=float(T))

    return interval_map.view(B, -1)  # [B, H*W]


def extract_firing_rate(spike_history: Tensor, threshold: float = 0.0) -> Tensor:
    """
    Extract firing rate for each spatial location.
    """
    T, B, C, H, W = spike_history.shape

    # Sum over channels and time, normalize by T
    spikes = spike_history.sum(dim=2)  # [T, B, H, W]
    is_spike = (spikes > threshold).float()
    firing_rate = is_spike.mean(dim=0)  # [B, H, W]

    return firing_rate.view(B, -1)  # [B, H*W]


def extract_spike_features(
    spike_history: Tensor,
    threshold: float = 0.0
) -> TemporalSpikeFeatures:
    """
    Extract all temporal spike features from spike history.
    """
    timing_map = extract_timing_map(spike_history, threshold)
    interval_map = extract_interval_map(spike_history, threshold)
    firing_rate = extract_firing_rate(spike_history, threshold)

    return TemporalSpikeFeatures(
        timing_map=timing_map,
        interval_map=interval_map,
        firing_rate=firing_rate
    )


class SpikeTemporalAttention(nn.Module):
    """
    Spike Temporal Attention - 발화 패턴 기반 어텐션 (Learnable weights)

    Args:
        embed_dim: embedding dimension
        timing_weight: α - initial weight for timing score (default: 0.4)
        interval_weight: β - initial weight for interval score (default: 0.3)
        firing_weight: γ - initial weight for firing rate score (default: 0.3)
        learnable_weights: if True, weights are learnable parameters (default: True)
    """

    def __init__(
        self,
        embed_dim: int,
        timing_weight: float = 0.4,
        interval_weight: float = 0.3,
        firing_weight: float = 0.3,
        learnable_weights: bool = True,
    ):
        super().__init__()

        self.embed_dim = embed_dim
        self.learnable_weights = learnable_weights

        if learnable_weights:
            # Learnable weights - initialize with log of desired weights
            init_weights = torch.tensor([timing_weight, interval_weight, firing_weight])
            init_weights = init_weights / init_weights.sum()  # Normalize
            # Use inverse softmax to get logits
            init_logits = torch.log(init_weights + 1e-8)
            self.weight_logits = nn.Parameter(init_logits)
        else:
            # Fixed weights (normalized)
            total = timing_weight + interval_weight + firing_weight
            self.register_buffer('_weights', torch.tensor([
                timing_weight / total,
                interval_weight / total,
                firing_weight / total
            ]))

        # Projection layer
        self.proj = nn.Linear(embed_dim, embed_dim)

        # For visualization
        self.last_attention_weights = None
        self.last_spike_features = None

    def get_weights(self) -> Tensor:
        """Get normalized weights [α, β, γ]"""
        if self.learnable_weights:
            return F.softmax(self.weight_logits, dim=0)
        return self._weights

    @property
    def alpha(self) -> float:
        """Timing weight"""
        return self.get_weights()[0].item()

    @property
    def beta(self) -> float:
        """Interval weight"""
        return self.get_weights()[1].item()

    @property
    def gamma(self) -> float:
        """Firing rate weight"""
        return self.get_weights()[2].item()

    def get_learned_weights(self) -> dict:
        """Get current weights as dict."""
        w = self.get_weights()
        return {
            'timing (α)': w[0].item(),
            'interval (β)': w[1].item(),
            'firing (γ)': w[2].item(),
        }

    def _safe_normalize(self, x: Tensor, eps: float = 1e-6) -> Tensor:
        """Min-max normalize to [0, 1], NaN-safe."""
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        x_min = x.min(dim=-1, keepdim=True).values
        x_max = x.max(dim=-1, keepdim=True).values
        denom = (x_max - x_min).clamp(min=eps)
        return (x - x_min) / denom

    def compute_attention_weights(
        self,
        timing_map: Tensor,
        interval_map: Tensor,
        firing_rate: Tensor
    ) -> Tensor:
        """
        Compute attention weights using weighted sum.

        attention = α * timing_score + β * interval_score + γ * firing_score
        """
        # Get weights
        weights = self.get_weights()  # [3]

        # Normalize features to [0, 1]
        timing_norm = self._safe_normalize(timing_map)
        interval_norm = self._safe_normalize(interval_map)
        firing_norm = self._safe_normalize(firing_rate)

        # timing: lower is better (early spike = important) → invert
        timing_score = 1.0 - timing_norm

        # interval: lower is better (short interval = active) → invert
        interval_score = 1.0 - interval_norm

        # firing: higher is better
        firing_score = firing_norm

        # Weighted sum
        attention = (
            weights[0] * timing_score +
            weights[1] * interval_score +
            weights[2] * firing_score
        )

        return attention

    def forward(
        self,
        features: Tensor,
        spike_history: Tensor,
        return_attention: bool = False
    ) -> Tensor:
        """
        Apply temporal attention to features.

        Args:
            features: [B, N, C] token features
            spike_history: [T, B, C, H, W] spike history
            return_attention: if True, also return attention weights

        Returns:
            attended_features: [B, N, C]
        """
        B, N, C = features.shape

        # Extract spike features
        spike_features = extract_spike_features(spike_history)

        # Check dimensions match
        feat_N = spike_features.timing_map.shape[1]
        if feat_N != N:
            # Interpolate to match
            timing_map = F.interpolate(
                spike_features.timing_map.unsqueeze(1), size=N, mode='linear', align_corners=False
            ).squeeze(1)
            interval_map = F.interpolate(
                spike_features.interval_map.unsqueeze(1), size=N, mode='linear', align_corners=False
            ).squeeze(1)
            firing_rate = F.interpolate(
                spike_features.firing_rate.unsqueeze(1), size=N, mode='linear', align_corners=False
            ).squeeze(1)
        else:
            timing_map = spike_features.timing_map
            interval_map = spike_features.interval_map
            firing_rate = spike_features.firing_rate

        # Compute attention
        attn_weights = self.compute_attention_weights(timing_map, interval_map, firing_rate)

        # Softmax normalize
        attn_weights = F.softmax(attn_weights, dim=-1)

        # Store for visualization
        self.last_attention_weights = attn_weights.detach()
        self.last_spike_features = TemporalSpikeFeatures(
            timing_map=timing_map.detach(),
            interval_map=interval_map.detach(),
            firing_rate=firing_rate.detach()
        )

        # Apply attention
        weighted_features = features * attn_weights.unsqueeze(-1)

        # Project
        output = self.proj(weighted_features)

        if return_attention:
            return output, attn_weights
        return output

    def get_attention_stats(self) -> dict:
        """Get attention statistics."""
        if self.last_attention_weights is None:
            return {}

        attn = self.last_attention_weights
        return {
            'attention_mean': attn.mean().item(),
            'attention_std': attn.std().item(),
            'attention_max': attn.max().item(),
            'attention_min': attn.min().item(),
        }

    def extra_repr(self) -> str:
        w = self.get_weights()
        return (
            f'embed_dim={self.embed_dim}, '
            f'learnable={self.learnable_weights}, '
            f'α={w[0].item():.3f}, β={w[1].item():.3f}, γ={w[2].item():.3f}'
        )
