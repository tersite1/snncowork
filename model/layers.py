import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Dict, Optional, NamedTuple
import math
import numpy as np

# ================== 핵심 데이터 구조 ==================
class SpikeInfo(NamedTuple):
    firing_rate: torch.Tensor
    timing_map: torch.Tensor
    spike_history: Optional[torch.Tensor]
    spatial_coords: Optional[torch.Tensor]
    semantic_type: str
    resolution_level: int
    grid_size: Optional[Tuple[int,int]] = None

# ================== 개선된 Surrogate Gradient ==================
class ImprovedSpikeFunction(torch.autograd.Function):
    """개선된 Surrogate Gradient를 가진 Spike 함수"""
    
    @staticmethod
    def forward(ctx, input_tensor, threshold, surrogate_type='gaussian', temperature=1.0):
        ctx.save_for_backward(input_tensor, threshold)
        ctx.surrogate_type = surrogate_type
        ctx.temperature = temperature
        return (input_tensor >= threshold).float()
    
    @staticmethod
    def backward(ctx, grad_output):
        input_tensor, threshold = ctx.saved_tensors
        surrogate_type = ctx.surrogate_type
        temperature = ctx.temperature
        
        if surrogate_type == 'gaussian':
            sigma = 0.5 / temperature
            diff = (input_tensor - threshold) / sigma
            grad_input = grad_output * torch.exp(-0.5 * diff ** 2) / (sigma * math.sqrt(2 * math.pi))
        elif surrogate_type == 'super_spike':
            beta = 5.0 * temperature
            grad_input = grad_output * beta / (1 + beta * torch.abs(input_tensor - threshold)) ** 2
        else:  # triangular
            alpha = 1.0 / temperature
            grad_input = grad_output * torch.clamp(alpha - torch.abs(input_tensor - threshold) / alpha, min=0)
        
        return grad_input, None, None, None

# ================== Adaptive LIF 뉴런 ==================
class AdaptiveThresholdLIF(nn.Module):
    """Adaptive Threshold Learning을 적용한 개선된 LIF 뉴런"""
    
    def __init__(
        self,
        tau_mem: float = 2.0,
        threshold_scale: float = 0.5,
        adaptive_mode: str = "adaptive_rouser",
        dt: float = 1.0,
        learnable: bool = True,
        embed_dim: Optional[int] = None,
        surrogate_type: str = 'super_spike',    # ✅ config에서 받아옴
        temperature: float = 1.0,
        target_activity: float = 0.15           # ✅ config에서 받아옴
    ):
        super().__init__()
        self.adaptive_mode = adaptive_mode
        self.dt = dt
        self.learnable = learnable
        self.surrogate_type = surrogate_type
        self.temperature = temperature
        self.target_activity = target_activity
        
        if learnable and embed_dim is not None:
            # 더 낮은 초기 threshold로 시작
            tau_init = torch.normal(tau_mem, tau_mem * 0.1, (embed_dim,)).clamp(1.0, 5.0)
            thresh_init = torch.normal(threshold_scale, threshold_scale * 0.1, (embed_dim,)).clamp(0.1, 1.0)
            
            self.tau_mem = nn.Parameter(tau_init)
            self.threshold_scale = nn.Parameter(thresh_init)
            
            # Rouser 메커니즘 - nn.Parameter 유지 (학습 안정성)
            if adaptive_mode == "adaptive_rouser":
                self.activity_tracker = nn.Parameter(torch.zeros(embed_dim), requires_grad=False)
        else:
            self.tau_mem = tau_mem
            self.threshold_scale = threshold_scale

    def forward(self, input_current: torch.Tensor, membrane_potential: torch.Tensor):
        B, C, H, W = input_current.shape
        
        if self.learnable and hasattr(self.tau_mem, 'dim'):
            tau_clamped = torch.clamp(self.tau_mem, 1.0, 5.0)
            threshold_clamped = torch.clamp(self.threshold_scale, 0.1, 2.0)
            tau_expanded = tau_clamped.view(1, -1, 1, 1)
            threshold_expanded = threshold_clamped.view(1, -1, 1, 1)
            decay = torch.exp(-self.dt / tau_expanded)
        else:
            decay = math.exp(-self.dt / self.tau_mem)
            threshold_expanded = self.threshold_scale
        
        # 막 전위 업데이트
        membrane_potential = membrane_potential * decay + input_current * (1.0 - decay)
        
        # Adaptive threshold (활동량 기반)
        if self.adaptive_mode == "adaptive_rouser" and self.learnable:
            current_activity = membrane_potential.mean(dim=(0, 2, 3))
            with torch.no_grad():
                self.activity_tracker.copy_(0.9 * self.activity_tracker + 0.1 * current_activity)
            
            activity_ratio = self.activity_tracker / (self.target_activity + 1e-6)
            threshold_multiplier = torch.clamp(1.0 / (activity_ratio + 0.1), 0.3, 3.0)
            dynamic_threshold = threshold_expanded * threshold_multiplier.view(1, -1, 1, 1)
        else:
            dynamic_threshold = threshold_expanded
        
        # 스파이크 생성
        spike = ImprovedSpikeFunction.apply(
            membrane_potential, dynamic_threshold, 
            self.surrogate_type, self.temperature
        )
        
        # 막 전위 리셋
        membrane_potential = membrane_potential * (1.0 - spike)
        
        return spike, membrane_potential, dynamic_threshold

# ================== Phase 1: Spike Encoding Network ==================
class SENC(nn.Module):
    """벡터화 최적화된 SNN 기반 Spike Encoding Network"""
    def __init__(
        self, 
        in_channels: int = 2,           # ✅ config에서 받아옴
        embed_dim: int = 256, 
        input_size: int = 224,
        spatial_down: int = 16,         # ✅ config에서 받아옴
        time_steps: int = 16, 
        threshold_scale: float = 0.5,
        tau_mem: float = 2.0,
        adaptive_threshold: bool = True,
        dt: float = 1.0,
        surrogate_type: str = 'super_spike',    # ✅ config에서 받아옴
        target_activity: float = 0.15           # ✅ config에서 받아옴
    ):
        super().__init__()
        self.T = time_steps
        self.embed_dim = embed_dim
        self.grid_H = self.grid_W = input_size // spatial_down
        self.surrogate_type = surrogate_type
        
        # ✅ Spiking Patch Splitting (이미지 구조 기반)
        self.patch_conv = nn.Conv2d(in_channels, embed_dim // 8, kernel_size=4, stride=4, bias=False)
        self.patch_bn = nn.BatchNorm2d(embed_dim // 8)
        self.patch_lif = AdaptiveThresholdLIF(
            tau_mem=tau_mem, threshold_scale=threshold_scale, 
            adaptive_mode="adaptive_rouser" if adaptive_threshold else "fixed",
            dt=dt, learnable=True, embed_dim=embed_dim // 8, 
            surrogate_type=surrogate_type, target_activity=target_activity
        )
        
        # ✅ Stage 1: [64 channels]
        self.conv1 = nn.Conv2d(embed_dim // 8, embed_dim // 4, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(embed_dim // 4)
        self.lif1 = AdaptiveThresholdLIF(
            tau_mem=tau_mem, threshold_scale=threshold_scale, 
            adaptive_mode="adaptive_rouser" if adaptive_threshold else "fixed",
            dt=dt, learnable=True, embed_dim=embed_dim // 4, 
            surrogate_type=surrogate_type, target_activity=target_activity
        )
        
        # Residual connection for stage 1
        self.res_conv1 = nn.Conv2d(embed_dim // 8, embed_dim // 4, kernel_size=1, bias=False)
        self.res_bn1 = nn.BatchNorm2d(embed_dim // 4)
        
        # ✅ Stage 2: [64 → 128 channels] with downsampling
        self.conv2 = nn.Conv2d(embed_dim // 4, embed_dim // 2, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(embed_dim // 2)
        self.lif2 = AdaptiveThresholdLIF(
            tau_mem=tau_mem, threshold_scale=threshold_scale, 
            adaptive_mode="adaptive_rouser" if adaptive_threshold else "fixed",
            dt=dt, learnable=True, embed_dim=embed_dim // 2, 
            surrogate_type=surrogate_type, target_activity=target_activity
        )
        
        # Residual connection for stage 2
        self.res_conv2 = nn.Conv2d(embed_dim // 4, embed_dim // 2, kernel_size=1, stride=2, bias=False)
        self.res_bn2 = nn.BatchNorm2d(embed_dim // 2)
        
        # ✅ Stage 3: [128 → 256 channels] with downsampling
        self.conv3 = nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(embed_dim)
        self.lif3 = AdaptiveThresholdLIF(
            tau_mem=tau_mem, threshold_scale=threshold_scale, 
            adaptive_mode="adaptive_rouser" if adaptive_threshold else "fixed",
            dt=dt, learnable=True, embed_dim=embed_dim, 
            surrogate_type=surrogate_type, target_activity=target_activity
        )
        
        # Residual connection for stage 3
        self.res_conv3 = nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=1, stride=2, bias=False)
        self.res_bn3 = nn.BatchNorm2d(embed_dim)
        
        # ✅ Final processing (no additional attention here)
        self.final_conv = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1, groups=embed_dim, bias=False)
        self.final_bn = nn.BatchNorm2d(embed_dim)
        self.final_lif = AdaptiveThresholdLIF(
            tau_mem=tau_mem, threshold_scale=threshold_scale, 
            adaptive_mode="adaptive_rouser" if adaptive_threshold else "fixed",
            dt=dt, learnable=True, embed_dim=embed_dim, 
            surrogate_type=surrogate_type, target_activity=target_activity
        )
        
        # Position encoding (벡터화된 버전)
        self.register_buffer('pos_encoding', self.build_pos_encoding_vectorized())

    def build_pos_encoding_vectorized(self) -> torch.Tensor:
        """벡터화된 Position Encoding 생성"""
        C, H, W = self.embed_dim, self.grid_H, self.grid_W
        
        # 벡터화된 좌표 생성
        h_coords = torch.arange(H, dtype=torch.float32).unsqueeze(1).expand(H, W)
        w_coords = torch.arange(W, dtype=torch.float32).unsqueeze(0).expand(H, W)
        
        # 주파수 벡터 생성
        c_half = C // 2
        freqs = 1.0 / (10000 ** (2 * torch.arange(c_half, dtype=torch.float32) / c_half))
        
        # Broadcasting을 이용한 벡터화 계산
        h_freqs = freqs.unsqueeze(-1).unsqueeze(-1) * h_coords.unsqueeze(0)  # [c_half, H, W]
        w_freqs = freqs.unsqueeze(-1).unsqueeze(-1) * w_coords.unsqueeze(0)  # [c_half, H, W]
        
        # Sin/Cos 계산
        pe = torch.zeros(C, H, W)
        pe[:c_half] = torch.sin(h_freqs)
        pe[c_half:C] = torch.cos(w_freqs)
        
        return pe.unsqueeze(0)

    def seq_to_ann_conversion(self, x: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        """시간-배치 차원 변환: [B, T, C, H, W] → [B*T, C, H, W]"""
        B, T, C, H, W = x.shape
        return x.reshape(B * T, C, H, W), B, T

    def ann_to_seq_conversion(self, x: torch.Tensor, B: int, T: int) -> torch.Tensor:
        """배치-시간 차원 복원: [B*T, C, H, W] → [B, T, C, H, W]"""
        BT, C, H, W = x.shape
        return x.reshape(B, T, C, H, W)

    def forward(self, x: torch.Tensor) -> SpikeInfo:
        if x.dim() == 4:
            x = x.unsqueeze(1)
        B, T, C, H, W = x.shape
        device = x.device

        # ✅ seq_to_ann 변환으로 Conv, BN 연산 벡터화
        x_ann, B, T = self.seq_to_ann_conversion(x)
        
        # ✅ ANN backbone: 모든 Conv, BN 연산을 한 번에 처리
        # Patch processing
        patch_out = self.patch_conv(x_ann)
        patch_out = self.patch_bn(patch_out)
        patch_seq = self.ann_to_seq_conversion(patch_out, B, T)
        
        # Stage 1 Conv+BN (patch_out을 입력으로 사용)
        stage1_out = self.conv1(patch_out)
        stage1_out = self.bn1(stage1_out)
        stage1_seq = self.ann_to_seq_conversion(stage1_out, B, T)
        
        # Stage 1 Residual (patch_out 기준)
        stage1_res = self.res_conv1(patch_out)
        stage1_res = self.res_bn1(stage1_res)
        res1_seq = self.ann_to_seq_conversion(stage1_res, B, T)

        # ✅ 시간 루프: LIF 뉴런만 처리 (핵심 dynamics 보존)
        patch_mem = mem1 = mem2 = mem3 = memF = None
        spike_hist = []
        timing_map = None

        for t in range(T):
            # Patch LIF
            if patch_mem is None:
                patch_mem = torch.zeros_like(patch_seq[:, t])
            patch_spk, patch_mem, _ = self.patch_lif(patch_seq[:, t], patch_mem)
            
            # Stage 1 LIF + Residual
            if mem1 is None:
                mem1 = torch.zeros_like(stage1_seq[:, t])
            spk1, mem1, _ = self.lif1(stage1_seq[:, t], mem1)
            spk1 = torch.maximum(spk1, (res1_seq[:, t] > 0.5).float())
            
            # Stage 2: Conv+BN은 현재 스파이크로 처리
            f2 = self.conv2(spk1)
            f2 = self.bn2(f2)
            if mem2 is None:
                mem2 = torch.zeros_like(f2)
            spk2, mem2, _ = self.lif2(f2, mem2)
            
            res2 = self.res_conv2(spk1)
            res2 = self.res_bn2(res2)
            spk2 = torch.maximum(spk2, (res2 > 0.5).float())
            
            # Stage 3
            f3 = self.conv3(spk2)
            f3 = self.bn3(f3)
            if mem3 is None:
                mem3 = torch.zeros_like(f3)
            spk3, mem3, _ = self.lif3(f3, mem3)
            
            res3 = self.res_conv3(spk2)
            res3 = self.res_bn3(res3)
            spk3 = torch.maximum(spk3, (res3 > 0.5).float())
            
            # Final processing
            fF = self.final_conv(spk3)
            fF = self.final_bn(fF)
            if memF is None:
                memF = torch.zeros_like(fF)
                Hf, Wf = fF.shape[2], fF.shape[3]
                timing_map = torch.full((B, Hf, Wf), float(T), device=device)
            
            spkF, memF, _ = self.final_lif(fF, memF)
            spike_hist.append(spkF)

            # 첫 스파이크 시간 기록
            active = spkF.sum(1)
            timing_map[(timing_map == T) & (active > 0.05)] = t

        # 스파이크 기반 firing rate 계산
        spike_tensor = torch.stack(spike_hist, 0)
        firing_rate = spike_tensor.mean(0)

        pe = self.pos_encoding
        if pe.shape[2:] != firing_rate.shape[2:]:
            pe = F.interpolate(pe, size=firing_rate.shape[2:], mode='bilinear', align_corners=False)
        
        final_map = firing_rate + 0.1 * pe
        tokens = final_map.flatten(2).transpose(1, 2)

        return SpikeInfo(
            firing_rate=tokens,
            timing_map=timing_map.flatten(1),
            spike_history=spike_tensor,
            spatial_coords=None,
            semantic_type="global",
            resolution_level=0,
            grid_size=final_map.shape[2:]
        )

# ================== Phase 2: Multi-Scale Processing ==================
class MSP(nn.Module):
    """동적 좌표 생성으로 수정된 Multi-Scale Processor"""
    def __init__(self, embed_dim: int, patch_scales: List[int] = [4, 8, 16]):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_scales = patch_scales

        # stride 매핑
        self.stride_map = {4: 1, 8: 2, 16: 4}

        self.scale_processors = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(embed_dim, embed_dim, 3,
                          stride=self.stride_map[scale], padding=1,
                          groups=embed_dim, bias=False),
                nn.BatchNorm2d(embed_dim),
                nn.GELU(),
                nn.Conv2d(embed_dim, embed_dim, 1, bias=False),
                nn.BatchNorm2d(embed_dim),
                nn.GELU(),
            )
            for scale in patch_scales
        ])

        # ✅ 좌표 캐시 딕셔너리 (동적 생성)
        self.coords_cache = {}

    def get_coords(self, H: int, W: int, device: torch.device) -> torch.Tensor:
        """동적 좌표 생성 (캐시 활용)"""
        key = f"{H}x{W}"
        
        if key not in self.coords_cache:
            # 새로운 크기에 대해 좌표 생성
            y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
            coords = torch.stack([y.flatten(), x.flatten()], dim=1).float()
            self.coords_cache[key] = coords
        
        # 올바른 device로 이동
        return self.coords_cache[key].to(device)

    def forward(self, global_spike_info: SpikeInfo) -> List[SpikeInfo]:
        B, N, C = global_spike_info.firing_rate.shape
        S = int(N ** 0.5)
        fr2d = global_spike_info.firing_rate.transpose(1, 2).view(B, C, S, S)
        tm2d = global_spike_info.timing_map.view(B, S, S)

        outs: List[SpikeInfo] = []
        for proc, scale in zip(self.scale_processors, self.patch_scales):
            x = proc(fr2d)                                        # [B,C,H,W]
            Bp, Cp, H, W = x.shape

            # ✅ 동적 좌표 생성 (모든 크기 지원)
            coords = self.get_coords(H, W, x.device)              # [H*W, 2]
            coords = coords.unsqueeze(0).expand(Bp, -1, -1)       # [B, H*W, 2]

            tokens = x.flatten(2).transpose(1, 2)                 # [B, H*W, C]
            tm_ds = F.adaptive_avg_pool2d(tm2d.unsqueeze(1), (H, W)).squeeze(1).flatten(1)

            outs.append(
                SpikeInfo(
                    firing_rate=tokens,
                    timing_map=tm_ds,
                    spike_history=global_spike_info.spike_history,
                    spatial_coords=coords,
                    semantic_type="local",
                    resolution_level=self.patch_scales.index(scale) + 1,
                    grid_size=(H, W),
                )
            )
        return outs

# ================== Phase 3: Lateral Inhibition ==================
class LI(nn.Module):
    """벡터화 최적화된 Lateral Inhibition"""
    def __init__(self, embed_dim: int, competition_strength: float = 1.0, num_neighbors: int = 8):
        super().__init__()
        self.competition_strength = competition_strength
        self.num_neighbors = num_neighbors
        self.embed_dim = embed_dim

        # 발화율 처리
        self.firing_rate_processor = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        
        # 타이밍 기반 억제
        self.timing_inhibition = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.Tanh()
        )
        
        # 최종 융합
        self.spike_fusion = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )

    def get_neighbors_vectorized(self, spike_info: SpikeInfo) -> torch.Tensor:
        """F.unfold 기반 완전 벡터화된 이웃 탐색"""
        B, N, C = spike_info.firing_rate.shape
        
        if spike_info.grid_size is not None:
            H, W = spike_info.grid_size
        else:
            H = W = int(N**0.5)
        
        # Features를 2D로 변환
        features_2d = spike_info.firing_rate.transpose(1, 2).view(B, C, H, W)
        
        # F.unfold로 3x3 이웃 추출 (벡터화)
        neighbors_unfolded = F.unfold(features_2d, kernel_size=3, padding=1)  # [B, C*9, H*W]
        neighbors_unfolded = neighbors_unfolded.view(B, C, 9, H * W)  # [B, C, 9, N]
        neighbors_unfolded = neighbors_unfolded.permute(0, 3, 2, 1)  # [B, N, 9, C]
        
        # 8개 이웃만 선택 (중앙 제외)
        neighbor_mask = torch.ones(9, dtype=torch.bool)
        neighbor_mask[4] = False  # 중앙 pixel 제외
        selected_neighbors = neighbors_unfolded[:, :, neighbor_mask, :]  # [B, N, 8, C]
        
        return selected_neighbors

    def forward(self, spike_info: SpikeInfo) -> SpikeInfo:
        patch_feats = spike_info.firing_rate
        timing_feats = spike_info.timing_map
        B, N, C = patch_feats.shape

        # 벡터화된 이웃 탐색
        neighbor_feats = self.get_neighbors_vectorized(spike_info)  # [B, N, K, C]
        K = neighbor_feats.size(2)

        # 발화율 기반 흥분
        excited = self.firing_rate_processor(patch_feats)

        # 타이밍 처리 (벡터화)
        # Grid로 변환
        if spike_info.grid_size is not None:
            H, W = spike_info.grid_size
        else:
            H = W = int(N**0.5)
        
        timing_2d = timing_feats.view(B, H, W)
        
        # F.unfold로 이웃 타이밍 추출
        timing_neighbors = F.unfold(timing_2d.unsqueeze(1), kernel_size=3, padding=1)  # [B, 1*9, H*W]
        timing_neighbors = timing_neighbors.view(B, 9, H * W).permute(0, 2, 1)  # [B, N, 9]
        
        # 중앙 제외하고 8개 이웃
        neighbor_mask = torch.ones(9, dtype=torch.bool)
        neighbor_mask[4] = False
        neigh_tims = timing_neighbors[:, :, neighbor_mask]  # [B, N, 8]
        
        # 자기 타이밍
        self_tims = timing_feats.unsqueeze(-1)  # [B, N, 1]
        
        # 타이밍 기반 경쟁 (유사한 타이밍끼리 경쟁)
        dt = torch.abs(self_tims - neigh_tims)  # [B, N, K]
        similarity = torch.exp(-dt * self.competition_strength)  # 유사한 타이밍일수록 강한 경쟁
        
        # 경쟁적 억제 신호
        weighted_neighbors = neighbor_feats * similarity.unsqueeze(-1)  # [B, N, K, C]
        inhib_signal = weighted_neighbors.mean(dim=2)  # [B, N, C]
        inhib_proc = self.timing_inhibition(inhib_signal)

        # 흥분과 억제 융합
        combo = torch.cat([excited, inhib_proc], dim=-1)
        fused = self.spike_fusion(combo)

        # 타이밍 기반 게이팅 (빠른 스파이크 우선)
        timing_priority = torch.softmax(-timing_feats.unsqueeze(-1), dim=1)  # 빠를수록 높은 가중치
        out_feats = fused * timing_priority + patch_feats * (1 - timing_priority) * 0.5

        return SpikeInfo(
            firing_rate=out_feats,
            timing_map=spike_info.timing_map,
            spike_history=spike_info.spike_history,
            spatial_coords=spike_info.spatial_coords,
            semantic_type=spike_info.semantic_type,
            resolution_level=spike_info.resolution_level,
            grid_size=spike_info.grid_size
        )

# ================== Phase 4: Spike Classifier ==================
class SC(nn.Module):
    """강화된 Spike Classifier - 발화율과 타이밍 어텐션"""
    def __init__(self, embed_dim: int, num_classes: int):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        
        # 특징 강화
        self.feature_enhancer = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim * 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim)
        )
        
        # 발화율 헤드
        self.firing_rate_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.LayerNorm(embed_dim // 2),
            nn.GELU()
        )
        
        # 타이밍 헤드  
        self.timing_head = nn.Sequential(
            nn.Linear(1, embed_dim // 4),
            nn.GELU(),
            nn.Linear(embed_dim // 4, embed_dim // 2),
            nn.LayerNorm(embed_dim // 2)
        )
        
        # 통합 분류기
        self.unified_classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(embed_dim // 2, num_classes)
        )
        
        # 어텐션 풀링
        self.attention_pool = nn.MultiheadAttention(embed_dim, num_heads=4, batch_first=True, dropout=0.1)
        
        # 가중치 초기화
        self._init_weights()

    def _init_weights(self):
        """분류기 가중치 초기화"""
        for module in self.unified_classifier:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, spike_info: SpikeInfo) -> torch.Tensor:
        # 특징 강화 (신호 증폭)
        features = self.feature_enhancer(spike_info.firing_rate * 5.0)
        timing = spike_info.timing_map
        
        # 발화율과 타이밍 특징 추출
        firing_features = self.firing_rate_head(features)
        timing_features = self.timing_head(timing.unsqueeze(-1))
        
        # 특징 결합
        combined_features = torch.cat([firing_features, timing_features], dim=-1)
        combined_features = F.layer_norm(combined_features, combined_features.shape[-1:])
        
        # 타이밍 기반 어텐션 풀링 (빠른 스파이크 우선)
        timing_weights = torch.softmax(-timing * 2.0, dim=-1)  # 온도 증가로 집중도 향상
        pooled = torch.sum(combined_features * timing_weights.unsqueeze(-1), dim=1)
        
        # 어텐션 기반 추가 풀링 (선택적)
        if self.training:
            query = pooled.unsqueeze(1)
            pooled_att, _ = self.attention_pool(query, combined_features, combined_features)
            pooled = 0.7 * pooled + 0.3 * pooled_att.squeeze(1)
        
        # 최종 분류
        logits = self.unified_classifier(pooled)
        logits = logits * 3.0  # 출력 범위 확대
        
        return logits

# ================== 유틸리티 함수들 ==================
def get_model_complexity_stats(model: nn.Module) -> Dict:
    """모델 복잡도 통계"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'model_size_mb': total_params * 4 / (1024 * 1024)
    }

def analyze_spike_patterns(spike_info: SpikeInfo) -> Dict:
    """스파이크 패턴 분석"""
    firing_rate = spike_info.firing_rate
    timing_map = spike_info.timing_map
    
    spike_stats = {
        'mean_firing_rate': firing_rate.mean().item(),
        'firing_rate_std': firing_rate.std().item(),
        'sparsity': (firing_rate == 0).float().mean().item(),
        'max_firing_rate': firing_rate.max().item()
    }
    
    timing_stats = {
        'mean_timing': timing_map.mean().item(),
        'timing_std': timing_map.std().item(),
        'early_spike_ratio': (timing_map < timing_map.mean()).float().mean().item()
    }
    
    return {
        'spike_statistics': spike_stats,
        'timing_statistics': timing_stats,
        'overall_activity': 1.0 - spike_stats['sparsity']
    }
