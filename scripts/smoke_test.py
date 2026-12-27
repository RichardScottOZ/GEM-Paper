"""
End-to-end smoke test — verifies:
  1. Exact parameter counts for GEM-Light (~67M) and GEM-Base (~0.67B) via YAML configs
  2. Fig. E7 MergedCBAM3D, HRNet3D, DecoderHead (including arbitrary non-16x shapes & checkpointing)
  3. Losses (Eqs. 2–6) with 4-class SAP-Net & rescaled LPIPS
  4. SparK-3D pretraining + safe 1-ch -> 6-ch checkpoint transfer to GEMGenerator
  5. Prompts, SyntheticGEMDataset, and IterativeRGTEstimator (Fig. C3 center replacement)

Run:  python scripts/smoke_test.py
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from configs.loader import load_config
from data.prompts import PromptConfig, PromptSampler
from data.synthetic import SyntheticGEMDataset
from losses import (GEMGeneratorLoss, RelativisticGANLosses,
                    SAPLoss, SliceLPIPSLoss, cosine_alpha)
from models.backbone import load_pretrained_encoder
from models.cbam import MergedCBAM3D
from models.discriminator import PatchDiscriminator3D
from models.gem import GEMGenerator
from models.perceptual import StructureAwarePerceptualNet
from pretraining.spark import SparK3D
from rgt_iterative import IterativeRGTEstimator, RGTIterConfig


torch.manual_seed(0)
DEVICE = torch.device("cpu")
SHAPE = (16, 32, 32)
ODD_SHAPE = (18, 30, 34)  # non-multiple-of-16 stress test
B = 1


def sec(msg):
    print("\n" + "=" * 8, msg, "=" * 8)


def test_presets_and_configs():
    sec("Presets & YAML Parameter Counts (meta device — zero RAM)")
    with torch.device("meta"):
        cfg_light = load_config(preset="light")
        cfg_base = load_config(preset="base")
        g_light = GEMGenerator.from_config(cfg_light)
        g_base = GEMGenerator.from_config(cfg_base)
        s_light = StructureAwarePerceptualNet.from_config(cfg_light)
        s_base = StructureAwarePerceptualNet.from_config(cfg_base)

    pl, pb = g_light.count_parameters(), g_base.count_parameters()
    sl, sb = s_light.count_parameters(), s_base.count_parameters()
    print(f"  GEM-Light (gem_light.yaml): {pl:,} ({pl/1e6:.2f} M)")
    print(f"  GEM-Base  (gem_base.yaml) : {pb:,} ({pb/1e9:.3f} B)")
    print(f"  SAP-Light (c=16, 4 stages): {sl:,} ({sl/1e6:.2f} M)")
    print(f"  SAP-Base  (c=24, 8 stages): {sb:,} ({sb/1e6:.2f} M)")
    assert 60e6 <= pl <= 75e6, f"Expected GEM-Light near 67M, got {pl/1e6:.2f}M"
    assert 0.64e9 <= pb <= 0.70e9, f"Expected GEM-Base near 0.67B, got {pb/1e9:.3f}B"
    print("  ok")


def test_cbam():
    sec("Fig. E7 Merged CBAM 3D")
    m = MergedCBAM3D(channels=16).to(DEVICE)
    x = torch.randn(B, 16, *SHAPE)
    y = m(x)
    assert y.shape == x.shape
    y.sum().backward()
    print("  ok — shape", tuple(y.shape))


def test_generator_odd_shape_and_checkpoint():
    sec("GEM Generator + Discriminator + Non-16x Shape + Checkpointing")
    G = GEMGenerator.from_preset("tiny", out_activation="sigmoid", use_checkpoint=True).to(DEVICE)
    D = PatchDiscriminator3D(image_channels=1, y_channels=1, base=8, n_layers=3).to(DEVICE)

    for shp in (SHAPE, ODD_SHAPE):
        img = torch.randn(B, 1, *shp)
        prompt = torch.zeros(B, 5, *shp)
        y = G(img, prompt)
        assert y.shape == (B, 1, *shp), f"Shape mismatch: {y.shape} vs {(B, 1, *shp)}"
        d_out = D(img, y)
        (y.mean() + d_out.mean()).backward()
        G.zero_grad()
        D.zero_grad()
        print(f"  ok — shape={shp}, G_out={tuple(y.shape)}, D_out={tuple(d_out.shape)}")


def test_losses_together():
    sec("Losses (Eqs. 2, 3, 4, 5, 6)")
    G = GEMGenerator.from_preset("tiny", out_activation="sigmoid").to(DEVICE)
    D = PatchDiscriminator3D(image_channels=1, y_channels=1, base=8, n_layers=3).to(DEVICE)
    sap_net = StructureAwarePerceptualNet.from_preset("tiny", in_channels=1, num_classes=4).to(DEVICE)
    sap = SAPLoss(sap_net, num_classes=4).to(DEVICE)
    lpips = SliceLPIPSLoss(n_slices_per_axis=1).to(DEVICE)
    G_loss = GEMGeneratorLoss(sap, lpips).to(DEVICE)

    img = torch.randn(B, 1, *SHAPE)
    prompt = torch.zeros(B, 5, *SHAPE)
    y_true = torch.rand(B, 1, *SHAPE)
    struct = torch.randint(0, 4, (B, *SHAPE))

    y_fake = G(img, prompt)
    ld = RelativisticGANLosses.discriminator(D(img, y_true), D(img, y_fake.detach()))
    ld.backward()
    print(f"  L_dis = {ld.item():.3f}")

    y_fake = G(img, prompt)
    alpha = cosine_alpha(0, 10)
    total, logs = G_loss(
        y_fake, y_true, D(img, y_true).detach(), D(img, y_fake),
        alpha=alpha, struct_label=struct, is_dense=True,
    )
    total.backward()
    print(f"  alpha={alpha:.2f} L_total={total.item():.3f} L1={logs['L1'].item():.3f} "
          f"L_SAP={logs['L_SAP'].item():.3f} L_LPIPS={logs['L_LPIPS'].item():.3f}")
    print("  ok")


def test_spark_and_handoff():
    sec("SparK 3D + Pretrain -> Finetune Checkpoint Transfer")
    spark = SparK3D.from_preset("tiny", input_size=SHAPE, mask_patch_size=8, mask_ratio=0.80).to(DEVICE)
    x = torch.randn(B, 1, *SHAPE)
    recon, mask, loss = spark(x)
    assert recon.shape == x.shape
    loss.backward()
    print(f"  recon={tuple(recon.shape)} kept={mask.mean().item():.2f} loss={loss.item():.4f}")

    # Verify 1-ch pretrained encoder loads cleanly into 6-ch GEMGenerator
    G = GEMGenerator.from_preset("tiny", image_channels=1, prompt_channels=5).to(DEVICE)
    missing, unexpected = load_pretrained_encoder(G.backbone, spark.encoder.state_dict())
    assert len(missing) == 0 and len(unexpected) == 0, f"missing={missing} unexpected={unexpected}"
    assert torch.allclose(G.backbone.stem_conv[0].weight[:, :1], spark.encoder.stem_conv[0].weight)
    assert torch.count_nonzero(G.backbone.stem_conv[0].weight[:, 1:]).item() == 0
    print("  pretrain -> finetune stem adaptation verified (0 missing, 0 unexpected)")


def test_prompts_and_dataset():
    sec("Prompt Sampler & Synthetic Dataset")
    y = torch.rand(B, 1, *SHAPE)
    ps = PromptSampler(PromptConfig(prompt_channels=5))
    for mode in ["mask", "well_log", "sketch", "rgt_scale"]:
        p = ps.sample(y, mode=mode)
        print(f"  mode={mode:10s} shape={tuple(p.shape)} indicator={p[:, 1].mean().item():.4f}")

    for task in SyntheticGEMDataset.TASKS:
        ds = SyntheticGEMDataset(n_samples=2, task=task, shape=SHAPE,
                                 return_struct_label=True, num_struct_classes=4, seed=0)
        sample = ds[0]
        assert "rgt" in sample and "prop" in sample
        assert sample["struct_label"].max().item() <= 3
        print(f"  task={task:8s} image={tuple(sample['image'].shape)} y={tuple(sample['y'].shape)}")
    print("  ok")


def test_rgt_iterative():
    sec("Iterative RGT (Fig. C3 center replacement)")
    G = GEMGenerator.from_preset("tiny", out_activation="sigmoid").to(DEVICE).eval()
    est = IterativeRGTEstimator(
        G, prompt_channels=5, cfg=RGTIterConfig(max_iters=2, n_new_prompts_per_iter=2)
    )
    img = torch.randn(B, 1, *SHAPE)
    rgt = est(img)
    assert rgt.shape == (B, 1, *SHAPE)
    print(f"  final rgt shape = {tuple(rgt.shape)}")
    print("  ok")


def main():
    test_presets_and_configs()
    test_cbam()
    test_generator_odd_shape_and_checkpoint()
    test_losses_together()
    test_spark_and_handoff()
    test_prompts_and_dataset()
    test_rgt_iterative()
    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
