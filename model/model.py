import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional, Tuple

from .layers import SENC, MSP, LI, SC, SpikeInfo

class STRAW(nn.Module):
    """
    최적화된 STRAW: 4단계 파이프라인
    SENC → MSP → LI → SC
    
    핵심 철학 보존:
    - 발화율과 발화타이밍 기반 어텐션
    - 경쟁적 스파이킹 (Lateral Inhibition)
    - Adaptive threshold learning
    - GPU 병렬화로 성능 최적화
    """
    
    def __init__(
        self,
        num_classes: int = 11,  # DVS Gesture 기본값
        embed_dim: int = 384,
        input_size: int = 128,
        time_steps: int = 16,
        patch_scales: list = [4, 8, 16],
        tau_mem: float = 0.5,
        threshold_scale: float = 0.5,
        timing_temperature: float = 2.0,
        dt: float = 1.0,
        dropout: float = 0.2,
        in_channels: int = 2,  # DVS 호환
        adaptive_threshold: bool = True,
        competition_strength: float = 1.0,
        num_neighbors: int = 8
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.input_size = input_size
        self.time_steps = time_steps
        self.patch_scales = patch_scales
        
        print(f"[STRAW] 최적화된 4단계 파이프라인 초기화:")
        print(f"  SENC → MSP → LI → SC (GPU 병렬화)")
        print(f"  num_classes={num_classes}, embed_dim={embed_dim}")
        print(f"  time_steps={time_steps}, competition_strength={competition_strength}")
        
        # Phase 1: 최적화된 Spike Encoding Network
        self.senc = SENC(
            in_channels=in_channels,
            embed_dim=embed_dim,
            input_size=input_size,
            spatial_down=16,
            time_steps=time_steps,
            threshold_scale=threshold_scale,
            tau_mem=tau_mem,
            adaptive_threshold=adaptive_threshold,
            dt=dt,
            surrogate_type='super_spike'
        )
        
        # Phase 2: Multi-Scale Processing
        self.msp = MSP(
            embed_dim=embed_dim,
            patch_scales=patch_scales
        )
        
        # Phase 3: 최적화된 Lateral Inhibition (핵심!)
        self.li = LI(
            embed_dim=embed_dim,
            competition_strength=competition_strength,
            num_neighbors=num_neighbors
        )
        
        # Phase 4: 최적화된 Spike Classifier
        self.sc = SC(
            embed_dim=embed_dim,
            num_classes=num_classes
        )
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # 가중치 초기화
        self.apply(self._init_weights)
        
    
    def _init_weights(self, m):
        """가중치 초기화"""
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor, return_mapping_info: bool = False) -> torch.Tensor:
        """
        최적화된 Forward pass
        
        Args:
            x: Input tensor [B, T, C, H, W] 또는 [B, C, H, W]
            return_mapping_info: 디버깅 정보 반환 여부
            
        Returns:
            logits: [B, num_classes]
        """
        
        print(f"\n[STRAW_FORWARD]")
        print(f"[STRAW_FORWARD] 입력: {x.shape}")
        
        # 차원 처리
        if x.dim() == 4:
            x = x.unsqueeze(1)  # [B, C, H, W] → [B, 1, C, H, W]
        B, T, C, H, W = x.shape
        
        print(f"[STRAW_FORWARD] 입력 통계: min={x.min():.4f}, max={x.max():.4f}, mean={x.mean():.4f}")
        print(f"[STRAW_FORWARD] 스파이크 비율: {(x > 0).float().mean()*100:.2f}%")
        
        # Phase 1: 최적화된 Spike Encoding
        print(f"[STRAW_FORWARD] Phase 1: SENC (최적화된 Spike Encoding)")
        global_spike_info = self.senc(x)
        print(f"[STRAW_FORWARD] SENC 출력: {global_spike_info.firing_rate.shape}")
        print(f"[STRAW_FORWARD] SENC 발화율: mean={global_spike_info.firing_rate.mean():.6f}, "
              f"std={global_spike_info.firing_rate.std():.6f}")
        
        # Phase 2: Multi-Scale Processing
        print(f"[STRAW_FORWARD] Phase 2: MSP (Multi-Scale Processing)")
        multi_scale_spike_infos = self.msp(global_spike_info)
        print(f"[STRAW_FORWARD] MSP 출력: {len(multi_scale_spike_infos)}개 스케일")
        for i, info in enumerate(multi_scale_spike_infos):
            print(f"[STRAW_FORWARD]   스케일 {i}: {info.firing_rate.shape}, "
                  f"발화율 평균={info.firing_rate.mean():.6f}")
        
        # Phase 3: 최적화된 Lateral Inhibition (첫 번째 스케일만 사용)
        print(f"[STRAW_FORWARD] Phase 3: LI (최적화된 Lateral Inhibition)")
        if multi_scale_spike_infos:
            local_spike_info = multi_scale_spike_infos[0]  # 첫 번째 스케일 사용
            inhibited_spike_info = self.li(local_spike_info)
            print(f"[STRAW_FORWARD] LI 출력: {inhibited_spike_info.firing_rate.shape}")
            print(f"[STRAW_FORWARD] LI 후 발화율: mean={inhibited_spike_info.firing_rate.mean():.6f}, "
                  f"std={inhibited_spike_info.firing_rate.std():.6f}")
            
            # Dropout 적용
            inhibited_spike_info = inhibited_spike_info._replace(
                firing_rate=self.dropout(inhibited_spike_info.firing_rate)
            )
            
            final_spike_info = inhibited_spike_info
        else:
            print(f"[STRAW_FORWARD] ⚠️ MSP 출력 없음, global_spike_info 사용")
            final_spike_info = global_spike_info
        
        # Phase 4: 최적화된 Spike Classifier
        print(f"[STRAW_FORWARD] Phase 4: SC (최적화된 Spike Classifier)")
        logits = self.sc(final_spike_info)
        
        print(f"[STRAW_FORWARD] 최종 logits: {logits.shape}")
        print(f"[STRAW_FORWARD] Logits 범위: [{logits.min():.3f}, {logits.max():.3f}]")
        print(f"[STRAW_FORWARD] 예측 분포: {F.softmax(logits, dim=-1)[0][:5].tolist()}")
        print(f"[STRAW_FORWARD] === 최적화된 4단계 Forward 완료 ===\n")
        
        if return_mapping_info:
            mapping_info = {
                'global_spike_info': global_spike_info,
                'multi_scale_spike_infos': multi_scale_spike_infos,
                'final_spike_info': final_spike_info,
                'pipeline': 'SENC → MSP → LI → SC (Optimized)',
                'lateral_inhibition_enabled': True,
                'timing_attention_enabled': True,
                'optimizations': ['seq_to_ann', 'vectorized_neighbors', 'register_buffer', 'sew_residual']
            }
            return logits, mapping_info
        else:
            return logits

    def forward_with_info(self, x: torch.Tensor) -> Tuple[torch.Tensor, SpikeInfo]:
        """training.py 호환을 위한 메서드"""
        logits, mapping_info = self.forward(x, return_mapping_info=True)
        return logits, mapping_info['final_spike_info']

    def get_complexity_stats(self) -> Dict:
        """모델 복잡도 통계"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        # 레이어별 파라미터
        layer_stats = {}
        for name, module in [('SENC', self.senc), ('MSP', self.msp), 
                           ('LI', self.li), ('SC', self.sc)]:
            layer_params = sum(p.numel() for p in module.parameters())
            layer_stats[name] = layer_params
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'layer_parameters': layer_stats,
            'model_size_mb': total_params * 4 / (1024 * 1024),
            'pipeline_stages': 4,
            'optimizations': ['GPU_parallelized', 'seq_to_ann', 'vectorized']
        }

    def get_snn_stats(self) -> Dict:
        """SNN 통계 정보"""
        stats = {}
        
        # SENC LIF 통계
        if hasattr(self.senc.patch_lif, 'activity_tracker'):
            stats['senc_activity'] = self.senc.patch_lif.activity_tracker.mean().item()
        
        return stats

# ================== Model Factory (그대로 유지) ==================
def create_straw_model(
    num_classes: int = 11,
    model_size: str = 'base',
    input_size: int = 128,
    time_steps: int = 16,
    # ✅ 추가: config에서 받아올 파라미터들
    competition_strength: float = 1.0,
    num_neighbors: int = 8,
    patch_scales: list = None,
    embed_dim: int = None,
    **kwargs
) -> STRAW:
    """Config 기반 STRAW 모델 생성"""
    
    # ✅ 수정: 하드코딩 제거, config 우선 사용
    if patch_scales is None:
        patch_scales = [4, 8, 16]  # 기본값만
    
    if embed_dim is None:
        # 기본 embed_dim만 설정
        size_to_embed = {'tiny': 192, 'small': 256, 'base': 384, 'large': 512}
        embed_dim = size_to_embed.get(model_size, 384)
    
    # ✅ 수정: config 값들 직접 사용 (size_configs 제거)
    return STRAW(
        num_classes=num_classes,
        input_size=input_size,
        time_steps=time_steps,
        embed_dim=embed_dim,
        patch_scales=patch_scales,
        competition_strength=competition_strength,  # ✅ config에서 직접
        num_neighbors=num_neighbors,                # ✅ config에서 직접
        **kwargs
    )


# ================== 편의 함수들 (그대로 유지) ==================
def straw_tiny(num_classes: int = 11, **kwargs) -> STRAW:
    return create_straw_model(num_classes, 'tiny', **kwargs)

def straw_small(num_classes: int = 11, **kwargs) -> STRAW:
    return create_straw_model(num_classes, 'small', **kwargs)

def straw_base(num_classes: int = 11, **kwargs) -> STRAW:
    return create_straw_model(num_classes, 'base', **kwargs)

def straw_large(num_classes: int = 11, **kwargs) -> STRAW:
    return create_straw_model(num_classes, 'large', **kwargs)

def print_model_summary(model: STRAW):
    """모델 요약 출력 (기존 함수명 유지)"""
    stats = model.get_complexity_stats()
    
    print("=" * 60)
    print("STRAW Model Summary")
    print("=" * 60)
    print(f"Pipeline: SENC → MSP → LI → SC (4단계)")
    print(f"최적화: GPU 병렬화, seq_to_ann, 벡터화")
    print()
    print(f"Parameters:")
    print(f"  • Total: {stats['total_parameters']:,}")
    print(f"  • Trainable: {stats['trainable_parameters']:,}")
    print(f"  • Model Size: {stats['model_size_mb']:.1f} MB")
    print()
    print(f"Layer-wise Parameters:")
    for layer, params in stats['layer_parameters'].items():
        print(f"  • {layer}: {params:,}")
    print()
    print(f"Key Features:")
    print(f"  • 발화율 + 타이밍 기반 어텐션 ✓")
    print(f"  • GPU 병렬화된 Lateral Inhibition ✓") 
    print(f"  • Adaptive Threshold Learning ✓")
    print(f"  • seq_to_ann 시간 최적화 ✓")
    print(f"  • 벡터화된 이웃 탐색 ✓")
    print(f"  • SEW Residual Connection ✓")
    print("=" * 60)

# ❌ test_simplified_model 함수는 제거하거나 다른 이름으로 변경
# 또는 실제로 필요하다면 아래와 같이 정의:

def test_model_compatibility():
    """모델 호환성 테스트 (이름 변경)"""
    print("[TEST] STRAW 모델 테스트...")
    
    try:
        # 모델 생성
        model = straw_base(num_classes=11, input_size=128, time_steps=16)
        model.eval()
        
        # 테스트 입력
        x = torch.randn(2, 16, 2, 128, 128)
        print(f"[TEST] 입력: {x.shape}")
        
        with torch.no_grad():
            logits = model(x)
            print(f"[TEST] ✅ 출력: {logits.shape}")
            
            stats = model.get_complexity_stats()
            print(f"[TEST] ✅ 파라미터: {stats['total_parameters']:,}")
            
        print("[TEST] ✅ 모든 테스트 통과!")
        return True
        
    except Exception as e:
        print(f"[TEST] ❌ 테스트 실패: {e}")
        return False

if __name__ == "__main__":
    success = test_model_compatibility()  # 함수명 변경
    
    if success:
        print("\n🚀 STRAW 모델 완성!")
        model = straw_base(num_classes=11)
        print_model_summary(model)
    else:
        print("\n❌ 추가 수정 필요")