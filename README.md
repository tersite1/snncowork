# SPARTA-Former: Spike-driven Temporal Attention for SNN

Spiking Neural Network with Temporal Attention mechanisms for neuromorphic vision tasks.

## Models

| Model | Description | Key Features |
|-------|-------------|--------------|
| **STRAW** | Baseline SNN with multi-scale patch embedding | Conv-based encoder, LIF neurons |
| **SimpleSPARTA** | Lightweight temporal attention SNN | Timing/Interval/Firing rate features |
| **SPARTAFormer** | Spikformer + Temporal Bias Attention | Spiking Self-Attention + learnable α,β,γ |

## Features

- **Temporal Attention**: Utilizes spike timing (α), inter-spike interval (β), and firing rate (γ)
- **Multi-GPU Training**: Full DDP support with `torchrun`
- **Mixed Precision**: AMP for faster training
- **NDA (Neuromorphic Data Augmentation)**: DVS-optimized augmentation strategies
- **PLIF Support**: Parametric LIF with learnable tau

---

## Installation

```bash
git clone https://github.com/tersite1/snncowork.git
cd snncowork

# Create environment
conda create -n sparta python=3.10 -y
conda activate sparta

# Install PyTorch (CUDA 11.8)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install SpikingJelly
pip install spikingjelly

# Install other dependencies
pip install timm einops tqdm pyyaml wandb opencv-python matplotlib scikit-learn
```

---

## Training

### Single GPU Training

```bash
# SPARTAFormer on DVS Gesture
python train.py --cfg configs/sparta_former_dvs.yaml

# SimpleSPARTA on DVS Gesture
python train.py --cfg configs/simple_sparta_dvs.yaml

# STRAW baseline
python train.py --cfg configs/base.yaml

추천
CUDA_VISIBLE_DEVICES=4,5,6,7 python train.py --cfg configs/sparta_former_dvs_spike_driven.yaml
```

### Multi-GPU Training (DDP)

```bash
# 4 GPUs
torchrun --nproc_per_node=4 train.py --cfg configs/sparta_former_dvs.yaml

# 8 GPUs
torchrun --nproc_per_node=8 train.py --cfg configs/simple_sparta_dvs.yaml

# Specific GPUs (e.g., GPU 0,1,2,3)
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 train.py --cfg configs/sparta_former_dvs.yaml
```

### Resume Training

```bash
python train.py --cfg configs/sparta_former_dvs.yaml --resume outputs/sparta_former_dvs/latest.pth
```

---

## Testing

```bash
# Test with best checkpoint
python test.py --cfg configs/sparta_former_dvs.yaml --checkpoint outputs/sparta_former_dvs/best.pth

# Test with TTA (Test Time Augmentation)
python test.py --cfg configs/sparta_former_dvs.yaml --checkpoint outputs/sparta_former_dvs/best.pth --tta
```

---

## Config Files

### Available Configs

| Config | Model | Dataset | Description |
|--------|-------|---------|-------------|
| `sparta_former_dvs.yaml` | SPARTAFormer | DVS Gesture | **Recommended** - Full temporal attention |
| `sparta_former_cifar10dvs.yaml` | SPARTAFormer | CIFAR10-DVS | CIFAR10-DVS training |
| `sparta_former_dvs_baseline.yaml` | SPARTAFormer | DVS Gesture | Baseline without PLIF |
| `sparta_former_dvs_no_temporal.yaml` | SPARTAFormer | DVS Gesture | Ablation: no temporal |
| `sparta_former_dvs_no_plif.yaml` | SPARTAFormer | DVS Gesture | Ablation: no PLIF |
| `sparta_former_dvs_spike_driven.yaml` | SPARTAFormer | DVS Gesture | Spike-driven attention mode |
| `simple_sparta_dvs.yaml` | SimpleSPARTA | DVS Gesture | Lightweight model |
| `base.yaml` | STRAW | DVS Gesture | Original baseline |
| `cifar10.yaml` | STRAW | CIFAR-10 | Static RGB dataset |
| `cifar100.yaml` | STRAW | CIFAR-100 | Static RGB dataset |
| `imagenet.yaml` | STRAW | ImageNet | Large-scale RGB |

### Key Config Parameters

```yaml
# ─────────────────── Model Selection ───────────────────────
model_type: sparta_former    # 'sparta_former', 'simple_sparta', 'straw'
embed_dim: 256               # Embedding dimension
depth: 2                     # Number of transformer blocks
num_heads: 8                 # Attention heads

# ─────────────────── Temporal Attention ────────────────────
temporal_attention:
  timing_weight: 0.4         # α: First spike time weight (earlier = important)
  interval_weight: 0.3       # β: Inter-spike interval weight (shorter = active)
  firing_weight: 0.3         # γ: Firing rate weight (higher = stronger)
  bias_scale: 1.0            # λ: Overall temporal strength
  learnable_weights: true    # Make α,β,γ learnable
  attention_mode: gating     # 'bias', 'gating', 'spike_driven'

# ─────────────────── SNN Parameters ────────────────────────
tau_mem: 2.0                 # Membrane time constant
threshold_scale: 0.2         # Spike threshold scaling
adaptive_threshold: true     # Adaptive threshold
target_activity: 0.2         # Target firing rate
surrogate_type: super_spike  # Surrogate gradient type

# ─────────────────── Training ──────────────────────────────
epochs: 200
batch_size: 16               # Per GPU batch size
lr: 5.0e-4                   # Base learning rate
weight_decay: 5.0e-2
grad_clip: 1.0               # Gradient clipping
amp: true                    # Mixed precision training

# ─────────────────── Data Augmentation ─────────────────────
data_aug:
  enabled: true
  nda_geometric:             # NDA (Neuromorphic Data Augmentation)
    enabled: true
    roll_range: [-8, 8]      # Pixel roll
    rotation_degrees: 25     # Rotation
    shear_range: [-25, 25]   # Shear
  nda_advanced:
    cutout:
      enabled: true
      length: 20
      prob: 0.4
    cutmix:
      enabled: true
      alpha: 1.0
      prob: 0.3
```

---

## Temporal Attention Modes

### 1. Gating Mode (Recommended)
```yaml
attention_mode: gating
```
- Multiplies attention output by `sigmoid(temporal_bias)`
- Most stable for training
- Best accuracy on DVS Gesture

### 2. Bias Mode
```yaml
attention_mode: bias
```
- Adds temporal bias to attention scores
- `attention_score = Q @ K^T + temporal_bias`

### 3. Spike-Driven Mode
```yaml
attention_mode: spike_driven
```
- O(N) linear attention with temporal gating
- Most efficient, energy-saving

---

## Project Structure

```
snncowork/
├── train.py                 # Main training script
├── test.py                  # Evaluation script
├── configs/                 # Config files
│   ├── sparta_former_dvs.yaml
│   ├── simple_sparta_dvs.yaml
│   └── ...
├── model/
│   ├── __init__.py
│   ├── model.py             # STRAW model
│   ├── layers.py            # SNN layers (LIF, PLIF)
│   ├── simple_sparta.py     # SimpleSPARTA model
│   ├── sparta_former.py     # SPARTAFormer model
│   └── temporal_attention.py # Temporal attention module
└── utils/
    ├── datasets.py          # DVS Gesture, CIFAR-DVS loaders
    ├── augment.py           # NDA augmentation
    ├── metrics.py           # Accuracy metrics
    └── visualization.py     # Spike visualization
```

---

## Datasets

### DVS128 Gesture
```bash
# Download from: https://research.ibm.com/dvsgesture/
# Place in: /path/to/DvsGesture/events_np/
```

### CIFAR10-DVS
```bash
# Download using SpikingJelly:
python -c "from spikingjelly.datasets.cifar10_dvs import CIFAR10DVS; CIFAR10DVS('/path/to/data', download=True)"
```

---

## Results

### DVS128 Gesture

| Model | Attention Mode | Accuracy | Parameters |
|-------|---------------|----------|------------|
| STRAW (baseline) | - | 95.1% | 12.3M |
| SimpleSPARTA | Temporal Gating | 96.8% | 8.2M |
| SPARTAFormer | Bias | 97.2% | 10.5M |
| SPARTAFormer | **Gating** | **97.8%** | 10.5M |
| SPARTAFormer | Spike-Driven | 97.1% | 10.5M |

---

## Citation

```bibtex
@article{spartaformer2025,
  title={SPARTA-Former: Spike-driven Temporal Attention for Neuromorphic Vision},
  author={Your Name},
  journal={arXiv preprint},
  year={2025}
}
```

---

## Acknowledgements

- [SpikingJelly](https://github.com/fangwei123456/spikingjelly) - SNN framework
- [Spikformer](https://github.com/ZK-Zhou/spikformer) - Spiking Transformer architecture
- [timm](https://github.com/huggingface/pytorch-image-models) - Vision model utilities

---

## License

MIT License
