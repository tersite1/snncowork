"""
SimpleSPARTA - Simplified Spiking Neural Network with Temporal Attention

단순화된 SPARTA 모델 - 3단계 파이프라인:
    Encoder → TemporalAttention → Classifier

기존 STRAW의 6단계 파이프라인을 단순화:
    - MSP MultiheadAttention 제거
    - LI sparsity predictor 제거
    - FeedbackController 제거
    - SENC를 2단계로 축소
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Tuple, Optional, Dict, Any

from spikingjelly.activation_based import surrogate, functional

from .layers import PLIFNode, SpikeInfo
from .temporal_attention import SpikeTemporalAttention, extract_spike_features


class SimpleSpikeEncoder(nn.Module):
    """
    2단계 스파이크 인코더 (SENC 단순화)

    128x128 → 32x32 → 16x16 (256 tokens)

    기존 SENC의 4단계 피라미드를 2단계로 축소하여 단순화.
    """

    def __init__(
        self,
        in_channels: int = 2,
        embed_dim: int = 256,
        input_size: int = 128,
        time_steps: int = 16,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.input_size = input_size
        self.time_steps = time_steps

        # Calculate intermediate channels
        mid_channels = embed_dim // 2

        # Stage 1: 128 → 32 (downsample 4x)
        self.stage1_conv1 = nn.Conv2d(in_channels, mid_channels // 2, 3, stride=2, padding=1)
        self.stage1_bn1 = nn.BatchNorm2d(mid_channels // 2)
        self.stage1_lif1 = PLIFNode(
            out_channels=mid_channels // 2,
            init_tau_mean=2.0,
            init_tau_std=0.3,
            v_threshold_mean=0.2,
            v_threshold_std=0.05,
            decay_input=True,
            v_reset=0.0,
            surrogate_function=surrogate.Sigmoid(alpha=2.0),
            step_mode='s'
        )

        self.stage1_conv2 = nn.Conv2d(mid_channels // 2, mid_channels, 3, stride=2, padding=1)
        self.stage1_bn2 = nn.BatchNorm2d(mid_channels)
        self.stage1_lif2 = PLIFNode(
            out_channels=mid_channels,
            init_tau_mean=2.0,
            init_tau_std=0.3,
            v_threshold_mean=0.2,
            v_threshold_std=0.05,
            decay_input=True,
            v_reset=0.0,
            surrogate_function=surrogate.Sigmoid(alpha=2.0),
            step_mode='s'
        )

        # Stage 2: 32 → 16 (downsample 2x)
        self.stage2_conv = nn.Conv2d(mid_channels, embed_dim, 3, stride=2, padding=1)
        self.stage2_bn = nn.BatchNorm2d(embed_dim)
        self.stage2_lif = PLIFNode(
            out_channels=embed_dim,
            init_tau_mean=2.0,
            init_tau_std=0.3,
            v_threshold_mean=0.2,
            v_threshold_std=0.05,
            decay_input=True,
            v_reset=0.0,
            surrogate_function=surrogate.Sigmoid(alpha=2.0),
            step_mode='s'
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """
        Args:
            x: [B, T, C, H, W] input tensor

        Returns:
            features: [B, N, embed_dim] token features (N = 16*16 = 256)
            spike_history: [T, B, embed_dim, H', W'] spike history for attention
        """
        B, T, C, H, W = x.shape
        device = x.device

        # Reset all neuron states
        functional.reset_net(self)

        # Process each timestep
        spike_history = []

        for t in range(T):
            frame = x[:, t]  # [B, C, H, W]

            # Normalize input
            frame = frame / (frame.abs().max() + 1e-6)
            frame = frame * 5.0  # Amplify for spiking

            # Stage 1
            h = self.stage1_conv1(frame)
            h = self.stage1_bn1(h)
            h = self.stage1_lif1(h)

            h = self.stage1_conv2(h)
            h = self.stage1_bn2(h)
            h = self.stage1_lif2(h)

            # Stage 2
            h = self.stage2_conv(h)
            h = self.stage2_bn(h)
            spk = self.stage2_lif(h)

            spike_history.append(spk)

        # Stack spike history: [T, B, C, H', W']
        spike_history = torch.stack(spike_history, dim=0)

        # Compute firing rate as features
        firing_rate = spike_history.mean(dim=0)  # [B, C, H', W']

        # Flatten to tokens: [B, N, C]
        B, C, H_out, W_out = firing_rate.shape
        features = firing_rate.flatten(2).transpose(1, 2)  # [B, H'*W', C]

        return features, spike_history


class SimpleSPARTA(nn.Module):
    """
    SimpleSPARTA - 단순화된 SPARTA 모델

    3단계 파이프라인:
        Encoder → TemporalAttention → Classifier

    Args:
        num_classes: number of output classes
        embed_dim: embedding dimension
        input_size: input image size (default: 128)
        in_channels: input channels (default: 2 for DVS)
        time_steps: number of time steps (default: 16)
        timing_weight: α - attention weight for timing
        interval_weight: β - attention weight for interval
        firing_weight: γ - attention weight for firing rate
        dropout: dropout rate
        debug: enable debug prints
    """

    def __init__(
        self,
        num_classes: int = 11,
        embed_dim: int = 256,
        input_size: int = 128,
        in_channels: int = 2,
        time_steps: int = 16,
        timing_weight: float = 0.4,
        interval_weight: float = 0.3,
        firing_weight: float = 0.3,
        dropout: float = 0.1,
        debug: bool = False,
        **kwargs  # Accept extra kwargs for compatibility
    ):
        super().__init__()

        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.input_size = input_size
        self.in_channels = in_channels
        self.time_steps = time_steps
        self.debug = debug

        # Stage 1: Spike Encoder
        self.encoder = SimpleSpikeEncoder(
            in_channels=in_channels,
            embed_dim=embed_dim,
            input_size=input_size,
            time_steps=time_steps,
        )

        # Stage 2: Temporal Attention (learnable weights by default)
        self.temporal_attn = SpikeTemporalAttention(
            embed_dim=embed_dim,
            timing_weight=timing_weight,
            interval_weight=interval_weight,
            firing_weight=firing_weight,
            learnable_weights=kwargs.get('learnable_weights', True),
        )

        # Stage 3: Classifier
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes)
        )

        # For visualization compatibility
        self.attention_map = None

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self,
        x: Tensor,
        *,
        return_mapping_info: bool = False,
    ) -> Tuple[Tensor, Optional[Dict[str, Any]]]:
        """
        Args:
            x: [B, T, C, H, W] or [B, C, H, W] input tensor
            return_mapping_info: if True, return intermediate info

        Returns:
            logits: [B, num_classes] classification logits
            mapping_info: optional dict with intermediate tensors
        """
        # Handle 4D input
        if x.dim() == 4:
            x = x.unsqueeze(1)  # [B, C, H, W] → [B, 1, C, H, W]

        B, T, C, H, W = x.shape

        if self.debug:
            print(f"\n[SimpleSPARTA] Input: {x.shape}")

        # Stage 1: Encode
        features, spike_history = self.encoder(x)

        if self.debug:
            print(f"[SimpleSPARTA] Encoder output: features={features.shape}, "
                  f"spike_history={spike_history.shape}")

        # Stage 2: Temporal Attention
        attended, attn_weights = self.temporal_attn(
            features, spike_history, return_attention=True
        )
        self.attention_map = attn_weights.detach()

        if self.debug:
            print(f"[SimpleSPARTA] Attention output: {attended.shape}")

        # Global average pooling
        pooled = attended.mean(dim=1)  # [B, embed_dim]

        # Stage 3: Classify
        logits = self.classifier(pooled)

        if self.debug:
            print(f"[SimpleSPARTA] Output logits: {logits.shape}")

        if return_mapping_info:
            # Extract spike features for visualization
            spike_features = extract_spike_features(spike_history)

            # Create SpikeInfo for compatibility
            spike_info = SpikeInfo(
                firing_rate=features,
                timing_map=spike_features.timing_map,
                spike_history=spike_history,
                spatial_coords=None,
                semantic_type="simple_sparta",
                resolution_level=0,
                grid_size=(16, 16),
                interval_map=spike_features.interval_map,
                burst_map=None,
                membrane_state=None,
            )

            return logits, {
                "encoder": spike_info,
                "attention_weights": attn_weights,
                "features": features,
                "attended": attended,
                "final": spike_info,
            }

        return logits, None

    def forward_with_info(self, x: Tensor) -> Tuple[Tensor, Optional[SpikeInfo]]:
        """
        Forward with SpikeInfo for visualization compatibility.

        Args:
            x: input tensor

        Returns:
            logits: classification logits
            spike_info: SpikeInfo for visualization
        """
        logits, mapping_info = self.forward(x, return_mapping_info=True)

        spike_info = None
        if mapping_info and 'final' in mapping_info:
            spike_info = mapping_info['final']

        return logits, spike_info

    def get_complexity_stats(self) -> Dict[str, Any]:
        """Get model complexity statistics."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        encoder_params = sum(p.numel() for p in self.encoder.parameters())
        attn_params = sum(p.numel() for p in self.temporal_attn.parameters())
        classifier_params = sum(p.numel() for p in self.classifier.parameters())

        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'layer_parameters': {
                'encoder': encoder_params,
                'temporal_attention': attn_params,
                'classifier': classifier_params,
            }
        }


def create_simple_sparta(cfg=None, **kwargs) -> SimpleSPARTA:
    """
    Factory function for SimpleSPARTA model.

    Args:
        cfg: configuration object (Namespace or dict)
        **kwargs: override parameters

    Returns:
        SimpleSPARTA model instance
    """
    # Default parameters
    defaults = {
        'num_classes': 11,
        'embed_dim': 256,
        'input_size': 128,
        'in_channels': 2,
        'time_steps': 16,
        'timing_weight': 0.4,
        'interval_weight': 0.3,
        'firing_weight': 0.3,
        'learnable_weights': True,  # α, β, γ are learnable by default
        'dropout': 0.1,
        'debug': False,
    }

    # Extract from config if provided
    if cfg is not None:
        config_keys = [
            'num_classes', 'embed_dim', 'input_size', 'in_channels',
            'time_steps', 'dropout', 'debug'
        ]
        for key in config_keys:
            if hasattr(cfg, key):
                defaults[key] = getattr(cfg, key)
            elif isinstance(cfg, dict) and key in cfg:
                defaults[key] = cfg[key]

        # Handle temporal_attention config
        if hasattr(cfg, 'temporal_attention'):
            ta_cfg = cfg.temporal_attention
            if hasattr(ta_cfg, 'timing_weight'):
                defaults['timing_weight'] = ta_cfg.timing_weight
            if hasattr(ta_cfg, 'interval_weight'):
                defaults['interval_weight'] = ta_cfg.interval_weight
            if hasattr(ta_cfg, 'firing_weight'):
                defaults['firing_weight'] = ta_cfg.firing_weight
            if hasattr(ta_cfg, 'learnable_weights'):
                defaults['learnable_weights'] = ta_cfg.learnable_weights
        elif isinstance(cfg, dict) and 'temporal_attention' in cfg:
            ta_cfg = cfg['temporal_attention']
            defaults['timing_weight'] = ta_cfg.get('timing_weight', 0.4)
            defaults['interval_weight'] = ta_cfg.get('interval_weight', 0.3)
            defaults['firing_weight'] = ta_cfg.get('firing_weight', 0.3)
            defaults['learnable_weights'] = ta_cfg.get('learnable_weights', True)

    # Override with kwargs
    defaults.update(kwargs)

    print(f"[SimpleSPARTA Factory] Creating model with:")
    print(f"  num_classes: {defaults['num_classes']}")
    print(f"  embed_dim: {defaults['embed_dim']}")
    print(f"  timing_weight (α): {defaults['timing_weight']}")
    print(f"  interval_weight (β): {defaults['interval_weight']}")
    print(f"  firing_weight (γ): {defaults['firing_weight']}")
    print(f"  learnable_weights: {defaults.get('learnable_weights', True)}")

    return SimpleSPARTA(**defaults)


# Convenience aliases
simple_sparta_small = lambda **kw: create_simple_sparta(embed_dim=192, **kw)
simple_sparta_base = lambda **kw: create_simple_sparta(embed_dim=256, **kw)
simple_sparta_large = lambda **kw: create_simple_sparta(embed_dim=384, **kw)
