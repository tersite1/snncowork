# model/__init__.py - 기존 함수명과 정확히 일치하도록 수정

from .layers import (
    SpikeInfo,
    ImprovedSpikeFunction, 
    AdaptiveThresholdLIF,
    SENC,
    MSP, 
    LI,
    SC,
    get_model_complexity_stats,
    analyze_spike_patterns
)

from .model import (
    STRAW,
    create_straw_model,
    straw_tiny,
    straw_small, 
    straw_base,
    straw_large,
    print_model_summary
    # ❌ test_simplified_model 제거 (존재하지 않음)
)

# 하위 호환성을 위한 alias들
__all__ = [
    # Core classes
    'STRAW',
    'SpikeInfo',
    
    # Layers
    'SENC', 'MSP', 'LI', 'SC',
    'AdaptiveThresholdLIF',
    'ImprovedSpikeFunction',
    
    # Model factory functions  
    'create_straw_model',
    'straw_tiny', 'straw_small', 'straw_base', 'straw_large',
    
    # Utilities
    'print_model_summary',
    'get_model_complexity_stats',
    'analyze_spike_patterns'
]

def get_model_info():
    """모델 정보 반환"""
    return {
        'pipeline': 'SENC → MSP → LI → SC',
        'optimization': 'GPU parallelized',
        'features': ['adaptive_threshold', 'lateral_inhibition', 'timing_attention']
    }
