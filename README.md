# GEM-3D — Reference PyTorch Implementation

A from-scratch PyTorch implementation of

> **Geological Everything Model 3D: A Promptable Foundation Model for
> Unified and Zero-Shot Subsurface Understanding**
> Yimin Dou, Xinming Wu, Nathan L. Bangs, Harpreet Singh Sethi, Jintao Li,
> Hang Gao, Zhixiang Guo. arXiv:2507.00419v4 (2025).
> Project page: <https://douyimin.github.io/GEM>

This repo implements the exact **Figure E7** backbone/CBAM/skip-decoder topology, **Eqs. 1–6**, **Fig. C3** iterative RGT refinement, and the full three-stage training pipeline (**SparK-3D** pretraining $\to$ **SAP-Net** training $\to$ **adversarial fine-tuning**) in two matched architectural scales: **GEM-Light (~67M)** and **GEM-Base (~0.67B)**.

---

## Model Presets (Light vs. Full)

Both presets share the **exact Figure E7 topology**: `GroupNorm + SiLU`, `Conv3(s=2, w=32)` stem + `4×Bottleneck(4c)`, parallel `[1c, 4c, 8c]` branches at scales `1/4, 1/8, 1/16`, Figure E7 `Conv3 → Conv5 → Conv3` merged 3D CBAM, and a decoder with a full-resolution `Scale=1` input skip connection.

| Preset | Config File | `base_width` (`c`) | Branch Widths `[1c, 4c, 8c]` | HR Modules × Blocks | GEM Params | SAP-Net Params | Target Hardware |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`light`** | `configs/gem_light.yaml` | `32` | `[32, 128, 256]` | `4 × 3` | **67.53 M** | **17.02 M** (`c=16`) | Single workstation GPU |
| **`base`** | `configs/gem_base.yaml` | `64` | `[64, 256, 512]` | `8 × 4` | **0.671 B** (671.25 M) | **94.81 M** (`c=24`) | 8× H20 (paper base config) |
| **`tiny`** | `--smoke` flag | `8` | `[8, 32, 64]` | `2 × 1` | **1.12 M** | **1.11 M** | CPU / unit tests |

---

## Directory Layout

```text
GEM-Paper/
├── configs/
│   ├── gem_light.yaml             # GEM-Light preset (~67M params)
│   ├── gem_base.yaml              # GEM-Base preset (~0.67B params, paper Fig. E7)
│   └── loader.py                  # YAML config & preset resolver
├── models/
│   ├── cbam.py                    # Fig. E7 merged 3D CBAM (Conv3->Conv5->Conv3)
│   ├── backbone.py                # Fig. E7 HRNet-3D + checkpointing + pretrain loader
│   ├── gem.py                     # GEM Generator + Fig. E7 skip-connected DecoderHead
│   ├── discriminator.py           # Relativistic 3D PatchGAN
│   └── perceptual.py              # Structure-Aware Perceptual Net (4-class SAP-Net)
├── pretraining/
│   └── spark.py                   # SparK-3D (80% mask, Sec. 3.2)
├── data/
│   ├── prompts.py                 # mask / well-log / sketch / RGT prompts
│   └── synthetic.py               # worker-safe procedural synthetic volume stub (Fig. B2)
├── losses.py                      # Eqs. 2–6 + cosine α schedule + rescaled 3-axis LPIPS
├── rgt_iterative.py               # Iterative RGT with center-ramp replacement (Fig. C3)
└── scripts/
    ├── train_pretrain.py          # Stage 1: SparK-3D pretraining
    ├── train_perceptual.py        # Stage 2: multi-modality SAP-Net training
    ├── train_finetune.py          # Stage 3: adversarial fine-tuning
    ├── inference.py               # prompt-conditioned & iterative RGT inference
    └── smoke_test.py              # parameter-count, shape, handoff & gradient checks
```

## How the Paper's Equations Map to This Code

| Paper | Code |
| :--- | :--- |
| Eq. 1: $\hat{Y} = p(Y \mid X_{\text{img}}, Y_{\text{part}})$ | `models/gem.py :: GEMGenerator.forward` |
| Eq. 2: $\mathcal{L}_{\text{seg}} = 1 - \text{Dice} + \text{CE}$ | `losses.py :: DiceCELoss3D` |
| Eq. 3: $\mathcal{L}_{\text{dis}}$ (relativistic) | `losses.py :: RelativisticGANLosses.discriminator` |
| Eq. 4: $\mathcal{L}_{\text{adv}}$ (relativistic) | `losses.py :: RelativisticGANLosses.generator` |
| Eq. 5: $\mathcal{L}_{\text{SAP}} = \mathcal{L}_{\text{seg}}(F_{\text{perc}}(\hat{Y}_{\text{dense}}), S)$ | `losses.py :: SAPLoss` |
| Eq. 6: $\mathcal{L}_{\text{GEM}} = \alpha \mathcal{L}_1 + 0.01 \mathcal{L}_{\text{SAP}} + \mathcal{L}_{\text{adv}} + \mathcal{L}_{\text{LPIPS}}$ | `losses.py :: GEMGeneratorLoss` |
| $\alpha$ cosine anneal $30 \to 2.0$ | `losses.py :: cosine_alpha` |
| Fig. E7 backbone (`[1c, 4c, 8c]`, `8×` HR modules, merged CBAM, skip decoder) | `models/backbone.py`, `models/cbam.py`, `models/gem.py` |
| Fig. C3 iterative RGT (center ramp replaced by 4 high-deviation scales) | `rgt_iterative.py` |
| SparK-3D, 80% mask, 160³ cubes | `pretraining/spark.py` |

## Quickstart

```bash
pip install torch numpy lpips pyyaml

# 1) Verify both presets (~67M & ~0.67B), shapes, gradients, and checkpoint handoff
python scripts/smoke_test.py

# 2) Tiny CPU/GPU smoke run of every training stage
python scripts/train_pretrain.py   --smoke
python scripts/train_perceptual.py --smoke
python scripts/train_finetune.py   --smoke \
    --pretrain_ckpt ./ckpts_pretrain/spark3d_it0000003.pt \
    --sap_ckpt ./ckpts_perceptual/sap_net_it0000003.pt

# 3) GEM-Light (~67M params — single workstation GPU)
python scripts/train_pretrain.py   --preset light
python scripts/train_perceptual.py --preset light
python scripts/train_finetune.py   --preset light \
    --task rgt \
    --pretrain_ckpt ./ckpts_pretrain/spark3d_it0100000.pt \
    --sap_ckpt ./ckpts_perceptual/sap_net_it0050000.pt

# 4) GEM-Base (~0.67B params — paper Fig. E7 recipe)
python scripts/train_pretrain.py   --config configs/gem_base.yaml
python scripts/train_perceptual.py --config configs/gem_base.yaml
python scripts/train_finetune.py   --config configs/gem_base.yaml \
    --task rgt \
    --pretrain_ckpt ./ckpts_pretrain/spark3d_it0500000.pt \
    --sap_ckpt ./ckpts_perceptual/sap_net_it0300000.pt

# 5) Zero-shot inference (auto-detects light vs. base from checkpoint)
python scripts/inference.py \
    --ckpt ./ckpts_finetune/gem_ft_it0100000.pt \
    --image your_seismic.npy \
    --task rgt --iterative \
    --out rgt_pred.npy
```

## Programmatic Usage

```python
from models import GEMGenerator

g_light = GEMGenerator.from_preset("light")  # ~67.5M params
g_base  = GEMGenerator.from_preset("base")   # ~0.671B params
```

## Notes & Scope

- **Synthetic data (`data/synthetic.py`)** is a fast vectorized procedural stub with faults, channels, karst, RGT, and a Ricker wavelet convolution. Plug in your forward-modelled 512³ dataset here for real training.
- **Field-seismic pretraining (`scripts/train_pretrain.py`)** uses `RandomFieldCubeStub` as a placeholder for streaming normalized cubes from field surveys, and `SparK3D` uses pure-PyTorch masked dense convolutions so no external sparse-conv CUDA extensions are required.
- **LPIPS (`losses.py`)** emits a `RuntimeWarning` and falls back to an untrained 2-layer Conv2d proxy if `lpips` is not installed.

## Citation

```bibtex
@article{dou2025gem,
  title   = {Geological Everything Model 3D: A Promptable Foundation Model
             for Unified and Zero-Shot Subsurface Understanding},
  author  = {Dou, Yimin and Wu, Xinming and Bangs, Nathan L. and Sethi,
             Harpreet Singh and Li, Jintao and Gao, Hang and Guo, Zhixiang},
  journal = {arXiv preprint arXiv:2507.00419},
  year    = {2025}
}
```
