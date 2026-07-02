# GEM-3D — Reference PyTorch implementation

A faithful, from-scratch PyTorch implementation of

> **Geological Everything Model 3D: A Promptable Foundation Model for
> Unified and Zero-Shot Subsurface Understanding**
> Yimin Dou, Xinming Wu, Nathan L. Bangs, Harpreet Singh Sethi, Jintao Li,
> Hang Gao, Zhixiang Guo. arXiv:2507.00419v4 (2025).
> Project page: <https://douyimin.github.io/GEM>

This repo covers all core architectural and training components described in the paper:
Fig E7 backbone, Eqs 1–6, Figs B2/C3, and the two-stage self-supervised + adversarial training recipe.

---

## Directory layout

```
gem3d/
├── configs/
│   └── gem_base.yaml              # base config (c=64, ~0.67B params)
├── models/
│   ├── cbam.py                    # merged 3D CBAM  (Fig E7)
│   ├── backbone.py                # HRNet-3D        (Fig E7)
│   ├── gem.py                     # GEM Generator, Eq. 1
│   ├── discriminator.py           # Relativistic 3D PatchGAN
│   └── perceptual.py              # Structure-Aware Perceptual Net (c=24)
├── pretraining/
│   └── spark.py                   # SparK-3D (80% mask, Sec 3.2)
├── data/
│   ├── prompts.py                 # mask / well-log / sketch / RGT prompts
│   └── synthetic.py               # procedural stub for the synthetic dataset (Fig B2)
├── losses.py                      # Eqs 2, 3, 4, 5, 6 + cosine α schedule
├── rgt_iterative.py               # Iterative RGT (Fig C3)
└── scripts/
    ├── train_pretrain.py          # SparK pretraining loop
    ├── train_perceptual.py        # SAP-Net training
    ├── train_finetune.py          # full adversarial fine-tuning
    ├── inference.py               # prompt-conditioned or iterative inference
    └── smoke_test.py              # end-to-end shape / gradient check
```

## How the paper's equations map to this code

| Paper | Code |
| :-- | :-- |
| Eq. 1 : Ŷ = p(Y \| X_img, Y_part)                  | `models/gem.py :: GEMGenerator.forward` |
| Eq. 2 : L_seg = 1 − Dice + CE                       | `losses.py :: DiceCELoss3D` |
| Eq. 3 : L_dis (relativistic)                        | `losses.py :: RelativisticGANLosses.discriminator` |
| Eq. 4 : L_adv (relativistic)                        | `losses.py :: RelativisticGANLosses.generator` |
| Eq. 5 : L_SAP = L_seg(F_perc(Ŷ_dense), S)           | `losses.py :: SAPLoss` |
| Eq. 6 : L_GEM = α·L1 + 0.01·L_SAP + L_adv + L_LPIPS | `losses.py :: GEMGeneratorLoss` |
| α cosine anneal 30 → 2.0                            | `losses.py :: cosine_alpha` |
| Fig E7 backbone (HRNet-3D + merged CBAM)            | `models/backbone.py`, `models/cbam.py` |
| Fig B2 synthetic labels                             | `data/synthetic.py` |
| Fig C3 iterative RGT                                | `rgt_iterative.py` |
| SparK, 80% mask, 160³ cubes                         | `pretraining/spark.py` |

## Faithful hyperparameters (see `configs/gem_base.yaml`)

- **Backbone**: HRNet-3D, persistent 1/4-scale branch with width **c=64**, plus 2 low-res branches (widths 2c, 4c). ~**0.67 B** parameters.
- **Pretraining**: 500 k iters, batch 64, 160³ cubes, **80% mask**, AdamW lr=1e-3.
- **Perceptual net**: same architecture but **c=24**, 3 classes {bg, fault, geobody}, Dice+CE, 300 k iters, batch 96, AdamW lr=1e-3.
- **Fine-tuning**: 300 k iters @ **320×400×128**, then 200 k @ **512×512×128** (PyTorch checkpointing), batch 8, random inline/crossline transpose.
- **Optimizer (finetune)**: Adam + TTUR → **G lr=1e-3, D lr=4e-3**, β₁=0, β₂=0.9.
- **LPIPS**: 2D slices randomly sampled along all 3 orthogonal directions of the volume (`net='alex'`).
- **Total training cost (paper)**: ~10 days pretrain + ~13 days finetune on 8× H20.

## Quickstart

```bash
pip install torch numpy lpips pyyaml

# 1) sanity: verifies every module works end-to-end
python scripts/smoke_test.py

# 2) tiny smoke run of each real training script
python scripts/train_pretrain.py   --smoke
python scripts/train_perceptual.py --smoke
python scripts/train_finetune.py   --smoke

# 3) full-size runs (paper recipe) — edit configs first
python scripts/train_pretrain.py   --iters 500000 --batch 64 --cube 160
python scripts/train_perceptual.py --iters 300000 --batch 96
python scripts/train_finetune.py \
    --task rgt \
    --pretrain_ckpt ./ckpts_pretrain/spark3d_it0500000.pt \
    --sap_ckpt ./ckpts_perceptual/sap_net_it0300000.pt

# 4) zero-shot inference
python scripts/inference.py \
    --ckpt ./ckpts_finetune/gem_ft_it0500000.pt \
    --image your_seismic.npy \
    --task rgt \
    --iterative \
    --out rgt_pred.npy
```

## Notes & simplifications

- **Synthetic data (`data/synthetic.py`)** is a *placeholder* procedural generator with faults, channels, karst, RGT and a Ricker convolution. Plug in your real forward-modelled 512³ volumes here to match the paper's dataset construction (Fig B2).
- **Field-seismic streamer for pretraining** is stubbed in `scripts/train_pretrain.py` as `RandomFieldCubeStub`. Replace with a Dataset that streams normalized 160³ cubes from the 500+ field volumes.
- **LPIPS** falls back to a tiny random ConvNet if the `lpips` package isn't installed, so the loop is always runnable.
- **`PromptSampler.sample(mode='rgt_scale')`** and `IterativeRGTEstimator` together implement the Fig C3 procedure.

## License and citation

If you use this reference implementation, please cite the original paper:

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
