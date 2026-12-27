# GEM-3D — Reference PyTorch Implementation

A from-scratch PyTorch implementation of

> **Geological Everything Model 3D: A Promptable Foundation Model for
> Unified and Zero-Shot Subsurface Understanding**
> Yimin Dou, Xinming Wu, Nathan L. Bangs, Harpreet Singh Sethi, Jintao Li,
> Hang Gao, Zhixiang Guo. arXiv:2507.00419v4 (2025).
> Project page: <https://douyimin.github.io/GEM>

This repo implements the exact **Figure E7** backbone/CBAM/skip-decoder topology, **Eqs. 1–6**, **Fig. C3** iterative RGT refinement, **unified multi-task + instance-level prompting** (`--task mixed`), **DDP (`torchrun`) + AMP (`bf16`/`fp16`)**, and the full three-stage pipeline in two matched architectural scales: **GEM-Light (67.5M)** and **GEM-Base (0.671B)**.

---

## Model Presets (Light vs. Full)

Both presets share the **exact Figure E7 topology**: `GroupNorm + SiLU`, `Conv3(s=2, w=32)` stem + `4×Bottleneck(4c)`, parallel `[1c, 4c, 8c]` branches at scales `1/4, 1/8, 1/16`, Figure E7 `Conv3 → Conv5 → Conv3` merged 3D CBAM, and a decoder with a full-resolution `Scale=1` input skip connection.

| Preset | Config File | `base_width` (`c`) | Branch Widths `[1c, 4c, 8c]` | HR Modules × Blocks | GEM Params | SAP-Net Params | Target Hardware |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`light`** | `configs/gem_light.yaml` | `32` | `[32, 128, 256]` | `4 × 3` | **67.53 M** | **17.02 M** (`c=16`) | Single workstation GPU |
| **`base`** | `configs/gem_base.yaml` | `64` | `[64, 256, 512]` | `8 × 4` | **0.671 B** (671.25 M) | **94.81 M** (`c=24`) | 8× H20 (paper base config) |
| **`tiny`** | `--smoke` flag | `8` | `[8, 32, 64]` | `2 × 1` | **1.12 M** | **1.11 M** | CPU / unit tests |

---

## Unified Multi-Task & 5-Channel Instance Prompting

By default (`finetune.task: mixed`), a **single shared GEM generator** is trained jointly across all 6 subsurface task families (`fault`, `horizon`, `channel`, `karst`, `rgt`, `prop`):
- **Instance-level sparse tasks** (`fault`, `horizon`, `channel`, `karst`): sample individual target instances (75% single-instance, 25% union), generate foreground-aligned `instance_sketch` / `instance_mask` prompts (+ optional negative correction clicks), and train with `L1 + L_adv` (per Fig. 1c).
- **Dense tasks** (`rgt`, `prop`): normalized to `[0, 1]`, prompted primarily via vertical `well_log` traces, and supervised with `α·L1 + 0.01·L_SAP + L_adv + L_LPIPS` (selectively routed per sample inside mixed batches).
- **5-channel prompt layout (`Y_part`)**: `[0: value, 1: indicator, 2: pos_mask, 3: neg_mask, 4: dense_flag]`.

---

## Directory Layout

```text
GEM-Paper/
├── configs/
│   ├── gem_light.yaml             # GEM-Light preset (67.53M params)
│   ├── gem_base.yaml              # GEM-Base preset (0.671B params, paper Fig. E7)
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
│   ├── prompts.py                 # 5-channel instance_sketch / instance_mask / well_log / RGT prompts
│   └── synthetic.py               # worker-safe multi-task + instance synthetic generator (Fig. B2)
├── utils/
│   └── distributed.py             # DDP (torchrun) + AMP (bf16/fp16) helpers
├── losses.py                      # Eqs. 2–6 + per-sample mixed-batch routing + rescaled LPIPS
├── rgt_iterative.py               # Iterative RGT with center-ramp replacement (Fig. C3)
└── scripts/
    ├── train_pretrain.py          # Stage 1: SparK-3D pretraining (DDP + AMP)
    ├── train_perceptual.py        # Stage 2: multi-modality SAP-Net training (DDP + AMP)
    ├── train_finetune.py          # Stage 3: unified multi-task adversarial fine-tuning (DDP + AMP)
    ├── inference.py               # zero-shot prompt & iterative RGT inference (AMP)
    └── smoke_test.py              # parameter-count, mixed-batch, AMP, handoff & shape checks
```

## Quickstart

```bash
pip install torch numpy lpips pyyaml

# 1) Verify both presets (67.53M & 0.671B), mixed-task prompts, AMP, shapes & handoff
python scripts/smoke_test.py

# 2) Tiny CPU/GPU smoke run of the full 3-stage unified pipeline
python scripts/train_pretrain.py   --smoke
python scripts/train_perceptual.py --smoke
python scripts/train_finetune.py   --smoke --task mixed \
    --pretrain_ckpt ./ckpts_pretrain/spark3d_it0000003.pt \
    --sap_ckpt ./ckpts_perceptual/sap_net_it0000003.pt

# 3) Single-GPU GEM-Light (67.53M params, unified multi-task + bf16 AMP)
python scripts/train_pretrain.py   --preset light --amp bf16
python scripts/train_perceptual.py --preset light --amp bf16
python scripts/train_finetune.py   --preset light --task mixed --amp bf16 \
    --pretrain_ckpt ./ckpts_pretrain/spark3d_it0100000.pt \
    --sap_ckpt ./ckpts_perceptual/sap_net_it0050000.pt

# 4) Multi-GPU DDP GEM-Base (0.671B params — 8x H20 paper recipe via torchrun)
torchrun --nproc_per_node=8 scripts/train_pretrain.py   --config configs/gem_base.yaml --amp bf16
torchrun --nproc_per_node=8 scripts/train_perceptual.py --config configs/gem_base.yaml --amp bf16
torchrun --nproc_per_node=8 scripts/train_finetune.py   --config configs/gem_base.yaml --amp bf16 \
    --pretrain_ckpt ./ckpts_pretrain/spark3d_it0500000.pt \
    --sap_ckpt ./ckpts_perceptual/sap_net_it0300000.pt

# 5) Zero-shot inference (auto-detects light vs. base & head from checkpoint)
python scripts/inference.py \
    --ckpt ./ckpts_finetune/gem_ft_it0100000.pt \
    --image your_seismic.npy \
    --task rgt --iterative --amp fp16 \
    --out rgt_pred.npy
```

## Programmatic Usage

```python
from models import GEMGenerator

g_light = GEMGenerator.from_preset("light")  # 67.53M params
g_base  = GEMGenerator.from_preset("base")   # 0.671B params
```

## Notes & Scope

- **Synthetic data (`data/synthetic.py`)** is a fast vectorized procedural stub with instance-labeled faults, horizons, channels, karst, RGT, and impedance-like properties. Plug in your forward-modelled 512³ dataset here for real training.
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
