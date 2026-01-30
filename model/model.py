import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional, Any
import inspect
# 내부 모듈 (동일 폴더의 layers.py 에서 import)
from .layers import (
    SENC,
    MSP,
    PatchGrouper,
    LI,  # ✅ LI 주석 해제 (ablation study용)
    SC,
    FeedbackController,
    SpikeInfo,
)


class STRAW(nn.Module):
    """
    STRAW v2 — **6‑stage spiking pipeline** (LI 활성화)

        SENC → MSP → PatchGrouper → LI → SC → FeedbackController
    """

    def __init__(self, **kwargs) -> None:
        super().__init__()
        
        # 기본값 딕셔너리
        defaults = {
            'num_classes': 11,
            'input_size': 128,
            'in_channels': 2,
            'time_steps': 16,
            'embed_dim': 384,
            'patch_scales': (4, 8, 16),
            'tau_mem': 2.0,
            'threshold_scale': 0.5,
            'dt': 1.0,
            'adaptive_threshold': True,
            'surrogate_type': 'super_spike',
            'temperature': 1.0,
            'target_activity': 0.15,
            'competition_strength': 1.0,
            'interval_beta': 0.7,
            'sparsity_ratio_range': (0.3, 0.9),
            'num_neighbors': 8,
            'lambda_interval': 0.5,
            'kappa_burst': 0.3,
            'dropout': 0.2,
            'debug': True,
        }
        
        # kwargs로 기본값 업데이트
        defaults.update(kwargs)
        
        # 매개변수 추출
        num_classes = defaults['num_classes']
        input_size = defaults['input_size']
        in_channels = defaults['in_channels']
        time_steps = defaults['time_steps']
        embed_dim = defaults['embed_dim']
        patch_scales = defaults['patch_scales']
        tau_mem = defaults['tau_mem']
        threshold_scale = defaults['threshold_scale']
        dt = defaults['dt']
        adaptive_threshold = defaults['adaptive_threshold']
        surrogate_type = defaults['surrogate_type']
        temperature = defaults['temperature']
        target_activity = defaults['target_activity']
        competition_strength = defaults['competition_strength']
        interval_beta = defaults['interval_beta']
        sparsity_ratio_range = defaults['sparsity_ratio_range']
        num_neighbors = defaults['num_neighbors']
        lambda_interval = defaults['lambda_interval']
        kappa_burst = defaults['kappa_burst']
        dropout = defaults['dropout']
        debug = defaults['debug']
        
        self.debug = debug
        self.num_classes = num_classes

        # ------------------------- ➊ ENCODER ------------------------- #
        # SENC : 최신 시그니처에 맞게 **필수 인수만** 전달
        self.senc = SENC(
            in_channels=2,
            embed_dim=embed_dim,
            input_size=input_size,
            time_steps=time_steps,
            # 나머지 하이퍼파라미터는 SENC 가 무시—호환성 유지를 위해
        )

        # ------------------------- ➋ MSP ---------------------------- #
        self.msp = MSP(embed_dim=embed_dim, patch_scales=list(patch_scales))

        # ------------------------- ➌ PATCH GROUP -------------------- #
        self.grouper = PatchGrouper()

        # ------------------------- ➍ LATERAL INHIBITION ------------- #
        self.li = LI(
            embed_dim=embed_dim,
            competition_strength=competition_strength,
            interval_beta=interval_beta,
            sparsity_ratio_range=sparsity_ratio_range,
        )
        if self.debug:
            print(f"[INFO] Using Dynamic LI with sparsity_ratio_range={sparsity_ratio_range}")

        # ------------------------- ➎ CLASSIFIER --------------------- #
        self.sc = SC(embed_dim=embed_dim, num_classes=num_classes)

        # ------------------------- ➏ FEEDBACK ----------------------- #
        self.fb = FeedbackController(feature_dim=embed_dim, alpha_pos=0.2)

        self.dropout = nn.Dropout(dropout)
        self.apply(self._init_weights)


    # ================================================================
    # weight 초기화 util
    # ================================================================
    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    # ================================================================
    # forward
    # ================================================================
    def forward(
        self,
        x: torch.Tensor,
        *,
        return_mapping_info: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:

        if x.dim() == 4:
            x = x.unsqueeze(1)  # [B,C,H,W] → [B,1,C,H,W]
        B, T, C, H, W = x.shape

        if self.debug:
            print("\n[STRAW] ── Forward start (Dynamic LI ENABLED) ──────────")
            print(f" · input shape         : {x.shape}")
            print(f" · spike ratio         : {(x > 0).float().mean()*100:.2f}%")

        # ➊ SENC
        g_info = self.senc(x)
        if self.debug:
            print("[1] SENC   »", g_info.firing_rate.shape,
                  f"fr μ={g_info.firing_rate.mean():.4f}")

        # ➋ MSP
        multi_infos = self.msp(g_info)
        if self.debug:
            for i, si in enumerate(multi_infos):
                print(f"[2] MSP[{i}]»", si.firing_rate.shape,
                      f"fr μ={si.firing_rate.mean():.4f}")

        # ➌ 그룹핑
        comb_info = self.grouper(multi_infos)
        if self.debug:
            print("[3] Group »", comb_info.firing_rate.shape)

        # ➍ Dynamic LI
        li_info = self.li(comb_info)
        li_info = li_info._replace(firing_rate=self.dropout(li_info.firing_rate))
        if self.debug:
            print("[4] Dynamic LI »", li_info.firing_rate.shape,
                  f"fr μ={li_info.firing_rate.mean():.4f}")
            if hasattr(self.li, 'ratio_history') and self.li.ratio_history:
                print(f"    Recent sparsity ratio: {self.li.ratio_history[-1]:.1%}")

        # ➎ Classifier
        logits = self.sc(li_info)
        if self.debug:
            print("[5] SC    » logits", logits.shape,
                  f"logits ∈[{logits.min():.2f},{logits.max():.2f}]")

        # ➏ Feedback (train‑time)
        if self.training:
            self.fb(self.senc, li_info, self.sc.attention_map)
            if self.debug:
                print("[6] FB    » thresholds updated (runtime)")

        if self.debug:
            print("[STRAW] ── Forward done (Dynamic LI ENABLED) ───────────\n")

        if return_mapping_info:
            return logits, {
                "global": g_info,
                "multi_scale": multi_infos,
                "grouped": comb_info,
                "after_li": li_info,
                "final": li_info,
            }
        return logits, None

    # ---------------------------------------------------------------
    def forward_with_info(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[SpikeInfo]]:
        logits, mapping_info = self.forward(x, return_mapping_info=True)
        spike_info = None
        if mapping_info and 'after_li' in mapping_info:
            li = mapping_info['after_li']
            spike_info = li._replace(
                firing_rate=li.firing_rate.detach(),
                timing_map=None if li.timing_map is None else li.timing_map.detach(),
                interval_map=None if li.interval_map is None else li.interval_map.detach(),
            )
        return logits, spike_info

    # ---------------------------------------------------------------
    def get_complexity_stats(self) -> Dict[str, Any]:
        layer_map = {
            "SENC": self.senc,
            "MSP": self.msp,
            "Group": self.grouper,
            "Dynamic_LI": self.li,
            "SC": self.sc,
            "FB": self.fb,
        }
        layer_params = {k: sum(p.numel() for p in m.parameters()) for k, m in layer_map.items()}
        total = sum(layer_params.values())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return dict(total_parameters=total, trainable_parameters=trainable, layer_parameters=layer_params)

# ===================================================================== #
#                               FACTORY                                #
# ===================================================================== #
# ===================================================================== #
#                               FACTORY                                #
# ===================================================================== #
def create_straw_model(cfg=None, **override_kwargs) -> STRAW:
    """
    Factory 함수 — num_classes 매개변수 추적 디버깅 버전 (안전한 self 제거)
    """
    
    print("=" * 80)
    print("[DEBUG] create_straw_model 함수 시작")
    print(f"[DEBUG] cfg 타입: {type(cfg)}")
    print(f"[DEBUG] override_kwargs: {override_kwargs}")
    print("=" * 80)
    
    # STRAW 생성자의 실제 시그니처 검사
    straw_signature = inspect.signature(STRAW.__init__)
    straw_params = list(straw_signature.parameters.keys())
    
    print(f"[DEBUG] 원본 매개변수 리스트: {straw_params}")
    
    # 안전한 'self' 제거 - 존재하는 경우만 제거
    if 'self' in straw_params:
        straw_params.remove('self')
        print(f"[DEBUG] 'self' 제거 후 매개변수 리스트: {straw_params}")
    else:
        print(f"[DEBUG] 'self'가 매개변수 리스트에 없음: {straw_params}")
    
    print(f"[DEBUG] STRAW 생성자가 받는 매개변수들: {straw_params}")
    
    # 기본값 딕셔너리 생성
    final_params = {}
    
    # 각 매개변수별로 기본값 설정
    param_defaults = {
        'num_classes': 11,
        'model_size': "base",
        'input_size': 128,
        'time_steps': 16,
        'in_channels': 2,
        'competition_strength': 1.0,
        'interval_beta': 0.7,
        'sparsity_ratio_range': (0.3, 0.9),
        'patch_scales': [4, 8, 16],
        'embed_dim': 384,
        'dropout': 0.2,
        'debug': True,
        'tau_mem': 2.0,
        'threshold_scale': 0.5,
        'dt': 1.0,
        'adaptive_threshold': True,
        'surrogate_type': "super_spike",
        'temperature': 1.0,
        'target_activity': 0.15,
        'num_neighbors': 8,
        'lambda_interval': 0.5,
        'kappa_burst': 0.3,
    }
    
    # STRAW 생성자가 실제로 받는 매개변수만 선별
    for param_name in straw_params:
        if param_name in param_defaults:
            final_params[param_name] = param_defaults[param_name]
            if param_name == 'num_classes':
                print(f"[DEBUG] ✅ num_classes 기본값 설정: {param_defaults[param_name]}")
    
    # config에서 값 추출
    if cfg is not None:
        print(f"[DEBUG] Config 객체 처리 시작...")
        
        # cfg의 모든 속성 출력
        if hasattr(cfg, '__dict__'):
            print(f"[DEBUG] cfg 속성들: {list(cfg.__dict__.keys())}")
            if 'num_classes' in cfg.__dict__:
                print(f"[DEBUG] cfg.num_classes 발견: {cfg.__dict__['num_classes']}")
        
        config_mapping = {
            'num_classes': 'num_classes',
            'model_size': 'model_size',
            'input_size': 'input_size',
            'time_steps': 'time_steps',
            'in_channels': 'in_channels',
            'embed_dim': 'embed_dim',
            'patch_scales': 'patch_scales',
            'dropout': 'dropout',
            'tau_mem': 'tau_mem',
            'threshold_scale': 'threshold_scale',
            'dt': 'dt',
            'adaptive_threshold': 'adaptive_threshold',
            'surrogate_type': 'surrogate_type',
            'target_activity': 'target_activity',
            'competition_strength': 'competition_strength',
            'num_neighbors': 'num_neighbors',
            'lambda_interval': 'lambda_interval',
            'kappa_burst': 'kappa_burst',
        }
        
        for config_key, param_key in config_mapping.items():
            if param_key in final_params and hasattr(cfg, config_key):
                value = getattr(cfg, config_key)
                if value is not None:
                    old_value = final_params[param_key]
                    final_params[param_key] = value
                    if param_key == 'num_classes':
                        print(f"[DEBUG] 🔥 num_classes CONFIG에서 덮어쓰기: {old_value} → {value}")
        
        # sparse_ratio 특별 처리
        if 'sparsity_ratio_range' in final_params and hasattr(cfg, 'sparse_ratio'):
            sparse_ratio = cfg.sparse_ratio
            if sparse_ratio is not None:
                old_value = final_params['sparsity_ratio_range']
                final_params['sparsity_ratio_range'] = (
                    max(0.1, sparse_ratio - 0.15), 
                    min(0.9, sparse_ratio + 0.15)
                )
                print(f"[DEBUG] sparsity_ratio_range CONFIG에서 계산: {old_value} → {final_params['sparsity_ratio_range']}")
    
    # override_kwargs 적용
    print(f"[DEBUG] override_kwargs 처리 시작...")
    for key, value in override_kwargs.items():
        print(f"[DEBUG] override_kwargs 키: {key} = {value}")
        if key in final_params and value is not None:
            old_value = final_params[key]
            final_params[key] = value
            if key == 'num_classes':
                print(f"[DEBUG] 🚨 num_classes KWARGS에서 덮어쓰기: {old_value} → {value}")
    
    # embed_dim 자동 계산
    if 'embed_dim' in final_params and final_params['embed_dim'] is None:
        size2emb = {"tiny": 192, "small": 256, "base": 384, "large": 512}
        model_size = final_params.get('model_size', 'base')
        final_params['embed_dim'] = size2emb.get(model_size, 384)
        print(f"[DEBUG] embed_dim 자동 계산: {final_params['embed_dim']}")
    
    # patch_scales 리스트 변환
    if 'patch_scales' in final_params and not isinstance(final_params['patch_scales'], list):
        final_params['patch_scales'] = list(final_params['patch_scales'])
    
    # STRAW 생성자가 실제로 받는 매개변수만 필터링
    filtered_params = {k: v for k, v in final_params.items() if k in straw_params}
    
    # 최종 디버깅 정보 출력
    print("=" * 80)
    print("[DEBUG] 🎯 최종 매개변수 상태")
    print(f"[DEBUG] STRAW에 전달될 매개변수 개수: {len(filtered_params)}")
    print(f"[DEBUG] 전달될 매개변수 키들: {list(filtered_params.keys())}")
    
    # num_classes 관련 최종 정보
    if 'num_classes' in filtered_params:
        print(f"[DEBUG] ⭐ 최종 num_classes 값: {filtered_params['num_classes']}")
        print(f"[DEBUG] ⭐ num_classes 타입: {type(filtered_params['num_classes'])}")
    else:
        print(f"[DEBUG] ❌ num_classes가 filtered_params에 없음!")
    
    # filtered_params를 키=값 형태로 출력
    for key, value in filtered_params.items():
        print(f"[DEBUG] {key} = {value}")
    
    print("=" * 80)
    
    # 매개변수 중복 검사
    param_names = list(filtered_params.keys())
    duplicate_check = {}
    for name in param_names:
        if name in duplicate_check:
            print(f"[ERROR] 🔥 중복된 매개변수 발견: {name}")
        duplicate_check[name] = True
    
    # STRAW 인스턴스 생성
    try:
        print(f"[DEBUG] STRAW 생성 시도...")
        print(f"[DEBUG] 전달할 매개변수 dict: {filtered_params}")
        
        # 매개변수를 하나씩 출력
        print("[DEBUG] STRAW(**filtered_params) 호출:")
        for k, v in filtered_params.items():
            print(f"[DEBUG]   {k}={v}")
        
        return STRAW(**filtered_params)
        
    except TypeError as e:
        print(f"[ERROR] 🚨 STRAW 생성 실패: {e}")
        print(f"[ERROR] 전달된 매개변수: {filtered_params}")
        
        # 에러 세부 분석
        error_str = str(e)
        if "multiple values" in error_str:
            print(f"[ERROR] 매개변수 중복 에러 발생!")
            print(f"[ERROR] 에러 메시지: {error_str}")
            
            # 어떤 매개변수가 중복인지 찾기
            import re
            match = re.search(r"argument '(\w+)'", error_str)
            if match:
                duplicate_param = match.group(1)
                print(f"[ERROR] 중복된 매개변수: {duplicate_param}")
        
        raise

# quick aliases
straw_tiny  = lambda **kw: create_straw_model(model_size="tiny",  **kw)
straw_small = lambda **kw: create_straw_model(model_size="small", **kw)
straw_base  = lambda **kw: create_straw_model(model_size="base",  **kw)
straw_large = lambda **kw: create_straw_model(model_size="large", **kw)


def print_model_summary(model: STRAW):
    stats = model.get_complexity_stats()
    print("\n=========== STRAW Summary (Dynamic LI ENABLED) ===========")
    for k, v in stats["layer_parameters"].items():
        print(f"{k:>12}: {v/1e6:6.2f} M params")
    print(f"         TOTAL: {stats['total_parameters']/1e6:6.2f} M | "
          f"trainable {stats['trainable_parameters']/1e6:6.2f} M")


# smoke‑test ------------------------------------------------------------
if __name__ == "__main__":
    net = straw_base(debug=True)  # debug=True → LI 동작 로그
    x = torch.randn(1, 16, 2, 128, 128)
    with torch.no_grad():
        y, mapping_info = net(x, return_mapping_info=True)
    print("Smoke‑test ok →", y.shape)
    print("Dynamic LI output shape:", mapping_info['after_li'].firing_rate.shape)
