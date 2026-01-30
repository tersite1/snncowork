# DVS Gesture 실험 가이드

## 개요

**6개 모델**의 DVS Gesture 성능 비교 실험 가이드.
PLIF + Temporal Attention의 효과를 측정하기 위한 ablation study 포함.

**참고**: Spike-FlowNet은 광학 흐름(optical flow) 추정용 모델이라 DVS Gesture 분류 비교에 포함하지 않음.

---

## 1. 모델 구조 비교

| Model | Architecture | Temporal Feature | Attention Type | PLIF | Location |
|-------|-------------|------------------|----------------|------|----------|
| **Spikformer** (Original) | SPS + SSA | ❌ None | Multi-head SSA | ❌ Fixed tau | `/mnt/server7_hard3/snn_team/models/spikformer` |
| **SpikingResformer** | ResNet + DSSA | ❌ None | DSSA (Dynamic Spatial) | ✅ PLIF | `/mnt/server7_hard3/snn_team/models/SpikingResformer` |
| **SEW-ResNet** | Residual Blocks | ❌ None | ❌ None | ✅ PLIF | `/mnt/server7_hard3/snn_team/models/Spike-Element-Wise-ResNet` |
| **STRAW** | Multi-scale Pyramid + LI | MSP scoring | Custom sparse | ❌ PLIFNode | `model/model.py` |
| **SimpleSPARTA** | 2-stage Encoder | α*timing + β*interval + γ*firing | Weighted Sum | ❌ PLIFNode | `model/simple_sparta.py` |
| **SPARTAFormer** | Spikformer SPS + SSA | Temporal Bias in Attention | Multi-head SSA + Bias | ✅ ParametricLIFNode | `model/sparta_former.py` |

### 핵심 차이점

```
Spikformer (원본):
    attn = Q @ K.T @ V

SpikingResformer:
    attn = DSSA(Q, K, V)  # Dynamic Spatial Spiking Attention
    # Adaptive scaling based on neuron firing rates
    # Uses PLIF (learnable tau)

SEW-ResNet:
    out = x + F(x)  # Element-wise ADD residual connection
    # Uses MultiStepParametricLIFNode (PLIF)

SPARTAFormer (우리 제안):
    attn = (Q @ K.T + λ * temporal_bias) @ V
    where temporal_bias = α*timing + β*interval + γ*firing
```

### 주요 모델 비교

| 특성 | SEW-ResNet | SpikingResformer | SPARTAFormer |
|-----|-----------|------------------|--------------|
| **Architecture** | ResNet (CNN) | ResNet + Transformer | Transformer (SSA) |
| **PLIF** | ✅ | ✅ | ✅ |
| **Temporal Feature** | ❌ 없음 | ❌ 없음 | ✅ timing + interval + firing |
| **Attention** | ❌ 없음 | ✅ DSSA | ✅ Multi-head SSA + Temporal Bias |
| **DVS Gesture 지원** | ✅ 공식 지원 | ✅ 공식 지원 | ✅ 지원 |
| **CIFAR10-DVS 지원** | ✅ 공식 지원 | ✅ 공식 지원 | ✅ 지원 |

---

## 2. 데이터셋 경로

```bash
# 주요 실험 데이터셋
/mnt/server7_hard3/snn_team/DvsGesture/events_np  # DVS Gesture (11 classes)
/mnt/server7_hard3/snn_team/cifar10dvs            # CIFAR10-DVS (10 classes) - Spikformer 비교용

# 추가 데이터셋 (확장 실험용)
/mnt/server7_hard3/snn_team/asl-dvs
/mnt/server7_hard3/snn_team/dailydvs-200
```

### 데이터셋별 설정

| Dataset | Classes | Input Size | Time Steps | Config Key |
|---------|---------|------------|------------|------------|
| DVS Gesture | 11 | 128×128 | 16 | `dataset_name: dvs_gesture` |
| CIFAR10-DVS | 10 | 128×128 | 16 | `dataset_name: cifar10dvs` |

---

## 3. 실험 구성

### 3.1 Baseline 실험 (PLIF 효과 측정)

각 모델에서 PLIF 사용 여부에 따른 성능 비교:

| Experiment | Model | PLIF | Temporal Attn | Config |
|------------|-------|------|---------------|--------|
| E1-A | SPARTAFormer | ✅ ON | ✅ ON | `sparta_former_dvs.yaml` |
| E1-B | SPARTAFormer | ❌ OFF | ✅ ON | `sparta_former_dvs_no_plif.yaml` |
| E1-C | SPARTAFormer | ✅ ON | ❌ OFF | `sparta_former_dvs_no_temporal.yaml` |
| E1-D | SPARTAFormer | ❌ OFF | ❌ OFF | `sparta_former_dvs_baseline.yaml` |

### 3.2 모델 간 비교 실험 (6 Models)

| Experiment | Model | Location | Config/Script |
|------------|-------|----------|---------------|
| E2-A | **Spikformer** (Baseline) | `/mnt/server7_hard3/snn_team/models/spikformer` | `cifar10dvs/train.py` |
| E2-B | **SpikingResformer** | `/mnt/server7_hard3/snn_team/models/SpikingResformer` | `configs/direct_training/dvs128gesture.yaml` |
| E2-C | **SEW-ResNet** | `/mnt/server7_hard3/snn_team/models/Spike-Element-Wise-ResNet` | `dvsgesture/train.py` |
| E2-D | STRAW | V5_STRAW | `configs/base.yaml` |
| E2-E | SimpleSPARTA | V5_STRAW | `configs/simple_sparta_dvs.yaml` |
| E2-F | **SPARTAFormer** | V5_STRAW | `configs/sparta_former_dvs.yaml` |

### 3.3 Temporal Weight 학습 효과

| Experiment | Learnable Weights | Initial α, β, γ |
|------------|------------------|-----------------|
| E3-A | ✅ Learnable | 0.4, 0.3, 0.3 |
| E3-B | ❌ Fixed | 0.4, 0.3, 0.3 |
| E3-C | ❌ Fixed | 0.5, 0.25, 0.25 |
| E3-D | ❌ Fixed | 0.33, 0.33, 0.34 |

---

## 4. Config 파일 설명

### 4.1 SPARTAFormer (권장)

```yaml
# configs/sparta_former_dvs.yaml
model_type: sparta_former
embed_dim: 256
depth: 2
num_heads: 8

temporal_attention:
  timing_weight: 0.4      # α: 최초발화시점
  interval_weight: 0.3    # β: 발화간격
  firing_weight: 0.3      # γ: 발화율
  bias_scale: 1.0         # λ: temporal bias 강도
  learnable_weights: true # α,β,γ 학습 가능

# PLIF 설정 (sparta_former.py 내부)
# use_plif: true → ParametricLIFNode (learnable tau)
# use_plif: false → LIFNode (fixed tau=2.0)
```

### 4.2 SimpleSPARTA

```yaml
# configs/simple_sparta_dvs.yaml
model_type: simple_sparta
embed_dim: 256

temporal_attention:
  timing_weight: 0.4
  interval_weight: 0.3
  firing_weight: 0.3
  learnable_weights: true
```

### 4.3 STRAW (Original)

```yaml
# configs/base.yaml
model_type: straw
embed_dim: 384
patch_scales: [4, 8, 16]
```

---

## 5. 실험 실행 명령어

### 5.0 Spikformer 원본 (Baseline)

```bash
cd /mnt/server7_hard3/snn_team/models/spikformer

# CIFAR10-DVS 학습 (Spikformer 공식 지원)
python cifar10dvs/train.py \
    --model spikformer \
    --dataset cifar10dvs \
    --data-path /mnt/server7_hard3/snn_team/cifar10dvs \
    --batch-size 16 \
    --epochs 200 \
    --T 16 \
    --lr 1e-3 \
    --device cuda:0
```

**참고**: 원본 Spikformer는 DVS Gesture를 직접 지원하지 않음.
공정한 비교를 위해 **CIFAR10-DVS**에서 Spikformer vs SPARTAFormer 비교 권장.

### 5.0b SEW-ResNet (DVS Gesture 지원)

```bash
cd /mnt/server7_hard3/snn_team/models/Spike-Element-Wise-ResNet/dvsgesture

# SEW-ResNet (권장 - 높은 정확도)
python train.py \
    --tb --amp \
    --output-dir ./logs \
    --model SEWResNet \
    --connect_f ADD \
    --device cuda:0 \
    --lr-step-size 64 \
    --epochs 192 \
    --T_train 12 \
    --T 16 \
    --data-path /mnt/server7_hard3/snn_team/DvsGesture/events_np \
    --lr 0.001

# Spiking-ResNet (기본)
python train.py \
    --tb --amp \
    --output-dir ./logs \
    --model SpikingResNet \
    --device cuda:0 \
    --lr-step-size 64 \
    --epochs 192 \
    --T_train 12 \
    --T 16 \
    --data-path /mnt/server7_hard3/snn_team/DvsGesture/events_np

# PlainNet (baseline, residual 없음)
python train.py \
    --tb --amp \
    --output-dir ./logs \
    --model PlainNet \
    --device cuda:0 \
    --lr-step-size 64 \
    --epochs 192 \
    --T_train 12 \
    --T 16 \
    --data-path /mnt/server7_hard3/snn_team/DvsGesture/events_np
```

**SEW-ResNet 주요 옵션**:
- `--model`: `SEWResNet`, `SpikingResNet`, `PlainNet` 중 선택
- `--connect_f`: element-wise 연결 함수 (`ADD`, `AND`, `IAND`)
- `--T_train`: 학습 시 temporal augmentation (예: 12)

### 5.0c SpikingResformer (DVS Gesture + CIFAR10-DVS 지원)

```bash
cd /mnt/server7_hard3/snn_team/models/SpikingResformer

# DVS Gesture 학습 (Direct Training)
python main.py \
    -c configs/direct_training/dvs128gesture.yaml \
    --data-path /mnt/server7_hard3/snn_team/DvsGesture \
    --output-dir ./outputs/dvs_gesture

# CIFAR10-DVS 학습 (Direct Training)
python main.py \
    -c configs/direct_training/cifar10dvs.yaml \
    --data-path /mnt/server7_hard3/snn_team/cifar10dvs \
    --output-dir ./outputs/cifar10dvs

# Multi-GPU 학습 (8 GPU)
torchrun --standalone --nproc-per-node=8 main.py \
    -c configs/direct_training/dvs128gesture.yaml \
    --data-path /mnt/server7_hard3/snn_team/DvsGesture \
    --output-dir ./outputs/dvs_gesture_ddp
```

**SpikingResformer 주요 옵션**:
- `-c, --config`: YAML config 파일 경로
- `--model`: `spikingresformer_dvsg` (DVS Gesture), `spikingresformer_cifar` (CIFAR)
- `--T`: time steps (기본: 16)
- `--amp`: Mixed precision 학습 (기본 활성화)
- `--TET`: Temporal Ensembling Training 사용

**Config 파일 위치**:
- DVS Gesture: `configs/direct_training/dvs128gesture.yaml`
- CIFAR10-DVS: `configs/direct_training/cifar10dvs.yaml`
- Transfer Learning: `configs/transfer/dvs128gesture.yaml`
- `--T`: 추론 시 time steps (예: 16)
- `--lr-step-size`: StepLR scheduler step size (DVS Gesture는 64 권장)

### 5.1 단일 GPU (V5_STRAW)

```bash
cd /mnt/server7_hard3/jaden/V5_STRAW

# SPARTAFormer (우리 제안 모델)
python train.py --config configs/sparta_former_dvs.yaml

# SimpleSPARTA
python train.py --config configs/simple_sparta_dvs.yaml

# STRAW
python train.py --config configs/base.yaml
```

### 5.2 Multi-GPU (DDP)

```bash
# 8 GPU 학습
torchrun --nproc_per_node=8 train.py --config configs/sparta_former_dvs.yaml

# 특정 GPU 지정
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 train.py --config configs/sparta_former_dvs.yaml
```

### 5.3 Ablation Study 실행

```bash
# PLIF ON vs OFF 비교
python train.py --config configs/sparta_former_dvs.yaml           # PLIF ON
python train.py --config configs/sparta_former_dvs_no_plif.yaml   # PLIF OFF

# Temporal Attention ON vs OFF 비교
python train.py --config configs/sparta_former_dvs.yaml              # Temporal ON
python train.py --config configs/sparta_former_dvs_no_temporal.yaml  # Temporal OFF
```

### 5.4 Spikformer vs SPARTAFormer (CIFAR10-DVS 공정 비교)

```bash
# 1. Spikformer 원본 (baseline)
cd /mnt/server7_hard3/snn_team/models/spikformer
python cifar10dvs/train.py --model spikformer --data-path /mnt/server7_hard3/snn_team/cifar10dvs

# 2. SPARTAFormer (우리 제안)
cd /mnt/server7_hard3/jaden/V5_STRAW
python train.py --config configs/sparta_former_cifar10dvs.yaml
```

---

## 6. 성능 측정 지표

### 6.1 주요 지표

| Metric | Description | Target |
|--------|-------------|--------|
| **Top-1 Accuracy** | 최종 분류 정확도 | > 95% |
| **Top-5 Accuracy** | 상위 5개 예측 정확도 | > 99% |
| **Training Loss** | Cross-entropy loss | < 0.1 |
| **Convergence Speed** | 90% 정확도 도달 epoch | < 100 |

### 6.2 모델 효율성 지표

| Metric | Description |
|--------|-------------|
| **Parameters** | 총 파라미터 수 |
| **FLOPs** | 연산량 |
| **Throughput** | samples/second |
| **Memory** | GPU 메모리 사용량 |

### 6.3 Temporal Attention 분석

| Metric | Description |
|--------|-------------|
| **Learned α, β, γ** | 학습된 temporal weights |
| **Temporal Bias Distribution** | bias 값 분포 |
| **Attention Heatmap** | attention weight 시각화 |

---

## 7. 결과 로깅

### 7.1 Neptune.ai 설정 (선택)

```yaml
enable_neptune: true
neptune:
  project: "your-project/sparta"
  run_name: "spartaformer_dvs_exp1"
  tags: ["SPARTAFormer", "DVS-Gesture", "PLIF"]
```

### 7.2 로컬 로깅

결과는 `outputs/` 디렉토리에 저장:

```
outputs/
├── sparta_former_dvs/
│   ├── checkpoints/
│   │   ├── best.pth
│   │   └── last.pth
│   ├── logs/
│   │   └── train.log
│   └── visualizations/
│       ├── attention_heatmap.png
│       └── temporal_weights.png
├── simple_sparta_dvs/
└── straw_dvs/
```

---

## 8. Ablation Config 생성

### 8.1 PLIF OFF 버전

```yaml
# configs/sparta_former_dvs_no_plif.yaml
# sparta_former.py에서 use_plif=False로 변경 필요
# 또는 config에 plif_enabled: false 추가
```

### 8.2 Temporal Attention OFF 버전

```yaml
# configs/sparta_former_dvs_no_temporal.yaml
temporal_attention:
  bias_scale: 0.0  # temporal bias 비활성화
```

### 8.3 Fixed Weights 버전

```yaml
# configs/sparta_former_dvs_fixed_weights.yaml
temporal_attention:
  learnable_weights: false
  timing_weight: 0.4
  interval_weight: 0.3
  firing_weight: 0.3
```

---

## 9. 예상 결과 비교표

| Model | PLIF | Temporal Attn | Expected Acc | Params | Note |
|-------|------|---------------|--------------|--------|------|
| **Spikformer** (Baseline) | ❌ | ❌ None | ~95% | ~2.5M | 원본 모델 (CIFAR10-DVS) |
| **SpikingResformer** | ✅ | DSSA | ~98% | ~1.5M | ResNet + Transformer Hybrid |
| **SEW-ResNet** | ✅ | ❌ None | ~97% | ~1.2M | DVS Gesture 지원 (논문 수치) |
| PlainNet | ❌ | ❌ None | ~90% | ~1.0M | Residual 없는 baseline |
| STRAW | ❌ | MSP scoring | ~94% | ~10M | 복잡한 구조 |
| SimpleSPARTA | ❌ | Weighted Sum | ~92% | ~441K | 경량 모델 |
| SPARTAFormer (no PLIF) | ❌ | Bias | ~95% | ~2.5M | Ablation |
| SPARTAFormer (no Temporal) | ✅ | ❌ | ~96% | ~2.6M | Ablation |
| **SPARTAFormer (Full)** | **✅** | **Bias** | **~97%** | **~2.6M** | **제안 모델** |

### 핵심 질문

1. **PLIF 효과**: SPARTAFormer (PLIF ON) vs (PLIF OFF) → PLIF가 얼마나 도움?
2. **Temporal Bias 효과**: SPARTAFormer (Temporal ON) vs (Temporal OFF) → Temporal Attention이 얼마나 도움?
3. **vs Spikformer**: SPARTAFormer vs Spikformer → 우리 개선이 실제로 효과적?

---

## 10. 트러블슈팅

### 10.1 WARNING 로그 억제

```python
# sparta_former.py 상단에 추가됨
import logging
logging.getLogger('root').setLevel(logging.ERROR)
```

### 10.2 CUDA OOM

```yaml
# batch_size 줄이기
batch_size: 8  # 16 → 8

# gradient accumulation 사용
gradient_accumulation_steps: 2
```

### 10.3 NaN Loss

```yaml
# gradient clipping 강화
grad_clip: 0.5  # 1.0 → 0.5

# learning rate 낮추기
lr: 1.0e-4  # 5.0e-4 → 1.0e-4
```

---

## 11. 실험 체크리스트

### Phase 1: 기본 동작 확인 (DVS Gesture)
- [ ] SPARTAFormer 학습 성공
- [ ] SimpleSPARTA 학습 성공
- [ ] STRAW 학습 성공
- [ ] SEW-ResNet 학습 성공
- [ ] SpikingResformer 학습 성공

### Phase 2: Baseline 비교 (CIFAR10-DVS + DVS Gesture)
- [ ] Spikformer 원본 학습 (CIFAR10-DVS baseline)
- [ ] SPARTAFormer CIFAR10-DVS 학습
- [ ] SEW-ResNet DVS Gesture 학습 (주요 baseline)
- [ ] SpikingResformer DVS Gesture 학습 (DSSA baseline)
- [ ] 성능 비교 (Spikformer vs SEW-ResNet vs SpikingResformer vs SPARTAFormer)

### Phase 3: PLIF Ablation
- [ ] SPARTAFormer + PLIF ON (`sparta_former_dvs.yaml`)
- [ ] SPARTAFormer + PLIF OFF (`sparta_former_dvs_no_plif.yaml`)
- [ ] 결과 비교: PLIF 효과 정량화

### Phase 4: Temporal Attention Ablation
- [ ] Temporal Bias ON (`sparta_former_dvs.yaml`)
- [ ] Temporal Bias OFF (`sparta_former_dvs_no_temporal.yaml`)
- [ ] Pure Spikformer (`sparta_former_dvs_baseline.yaml`)
- [ ] 결과 비교: Temporal Attention 효과 정량화

### Phase 5: 최종 분석
- [ ] 6개 모델 최종 성능 비교표 작성
- [ ] 파라미터 효율성 분석 (Accuracy / Params)
- [ ] PLIF 모델 비교 (SEW-ResNet vs SpikingResformer vs SPARTAFormer)
- [ ] Attention 모델 비교 (SpikingResformer DSSA vs SPARTAFormer Temporal Bias)
- [ ] 학습된 α, β, γ 분석
- [ ] 논문용 Figure 생성

---

## 12. 파일 구조

```
V5_STRAW/
├── configs/
│   ├── base.yaml                          # STRAW (DVS Gesture)
│   ├── simple_sparta_dvs.yaml             # SimpleSPARTA (DVS Gesture)
│   ├── sparta_former_dvs.yaml             # SPARTAFormer (DVS Gesture) - Main
│   ├── sparta_former_cifar10dvs.yaml      # SPARTAFormer (CIFAR10-DVS) - Spikformer 비교용
│   ├── sparta_former_dvs_no_plif.yaml     # Ablation: PLIF OFF
│   ├── sparta_former_dvs_no_temporal.yaml # Ablation: Temporal OFF
│   └── sparta_former_dvs_baseline.yaml    # Ablation: Both OFF (Pure Spikformer)
├── model/
│   ├── model.py              # STRAW 모델
│   ├── simple_sparta.py      # SimpleSPARTA 모델
│   ├── sparta_former.py      # SPARTAFormer 모델 (PLIF + Temporal Bias)
│   ├── temporal_attention.py # Temporal feature extraction
│   └── layers.py             # PLIFNode, SpikeInfo 등
├── train.py                  # 통합 학습 스크립트
├── test.py                   # 평가 스크립트
└── EXPERIMENT_GUIDE.md       # 이 파일

# 외부 참조 (baseline 모델)
/mnt/server7_hard3/snn_team/models/spikformer/                  # Spikformer 원본
/mnt/server7_hard3/snn_team/models/SpikingResformer/            # SpikingResformer (DSSA)
/mnt/server7_hard3/snn_team/models/Spike-Element-Wise-ResNet/   # SEW-ResNet (DVS Gesture 지원)

# 비교 제외 모델
/mnt/server7_hard3/snn_team/models/Spike-FlowNet/               # Optical Flow용 (분류 X)
```

### Config 파일 요약

| Config | Model | Dataset | PLIF | Temporal | 용도 |
|--------|-------|---------|------|----------|------|
| `sparta_former_dvs.yaml` | SPARTAFormer | DVS Gesture | ✅ | ✅ | **주요 실험** |
| `sparta_former_cifar10dvs.yaml` | SPARTAFormer | CIFAR10-DVS | ✅ | ✅ | Spikformer 비교 |
| `sparta_former_dvs_no_plif.yaml` | SPARTAFormer | DVS Gesture | ❌ | ✅ | PLIF Ablation |
| `sparta_former_dvs_no_temporal.yaml` | SPARTAFormer | DVS Gesture | ✅ | ❌ | Temporal Ablation |
| `sparta_former_dvs_baseline.yaml` | SPARTAFormer | DVS Gesture | ❌ | ❌ | Pure Spikformer |
| `simple_sparta_dvs.yaml` | SimpleSPARTA | DVS Gesture | ❌ | ✅ | 경량 모델 |
| `base.yaml` | STRAW | DVS Gesture | ❌ | MSP | 원본 STRAW |

---

## 13. Quick Start

```bash
# 1. 환경 확인
cd /mnt/server7_hard3/jaden/V5_STRAW
python -c "from model import SPARTAFormer; print('OK')"

# 2. SPARTAFormer 학습 시작
python train.py --config configs/sparta_former_dvs.yaml

# 3. 학습 모니터링
tail -f outputs/sparta_former_dvs/logs/train.log

# 4. 결과 확인
python test.py --config configs/sparta_former_dvs.yaml --checkpoint outputs/sparta_former_dvs/checkpoints/best.pth
```

---

---

## 14. 비교 제외 모델

### Spike-FlowNet

**제외 이유**: 광학 흐름(optical flow) 추정용 모델로, DVS Gesture 분류 작업과 무관.

- **Task**: Event-based optical flow estimation
- **Dataset**: MVSEC (Multi-Vehicle Stereo Event Camera)
- **Architecture**: Hybrid SNN-ANN (FlowNetS_spike)
- **Output**: Multi-scale optical flow predictions
- **Location**: `/mnt/server7_hard3/snn_team/models/Spike-FlowNet`
- **Paper**: ECCV 2020

Spike-FlowNet은 두 시점 간의 움직임을 추정하는 모델이므로, 제스처 분류 성능 비교에 적합하지 않음.

---

## 변경 이력

| Date | Change |
|------|--------|
| 2025-01-30 | 초기 문서 작성 |
| 2025-01-30 | PLIF 지원 추가 (ParametricLIFNode) |
| 2025-01-30 | Ablation study config 추가 |
| 2025-01-30 | SEW-ResNet 추가 (DVS Gesture baseline) |
| 2025-01-30 | Spike-FlowNet 제외 사유 추가 (optical flow용) |
| 2025-01-30 | SpikingResformer 추가 (DSSA attention baseline) |
