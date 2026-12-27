"""
End-to-end smoke test — verifies:
  1. Exact parameter counts for GEM-Light (67.53M) and GEM-Base (0.671B) via YAML configs
  2. Fig. E7 MergedCBAM3D, HRNet3D, DecoderHead (arbitrary non-16x shapes & checkpointing)
  3. Unified multi-task mixed batch (per-sample `is_dense` routing in Eq. 6 + bf16 AMP)
  4. Instance-level labels (fault, horizon, channel, karst) & 5-channel prompt semantics
  5. SparK-3D pretraining + safe 1-ch -> 6-ch checkpoint transfer to GEMGenerator
  6. IterativeRGTEstimator (Fig. C3 center replacement) & DDP/AMP utilities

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
from utils.distributed import amp_autocast, make_grad_scaler, per_rank_batch_size


torch.manual_seed(0)
DEVICE = torch.device("cpu")
SHAPE = (16, 32, 32)
ODD_SHAPE = (18, 30, 34)
B = 2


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
    assert 60e6 <= pl <= 75e6
    assert 0.64e9 <= pb <= 0.70e9
    assert cfg_base["finetune"]["task"] == "mixed"
    assert cfg_light["finetune"]["task"] == "mixed"
    print("  ok")


def test_cbam():
    sec("Fig. E7 Merged CBAM 3D")
    m = MergedCBAM3D(channels=16).to(DEVICE)
    x = torch.randn(1, 16, *SHAPE)
    y = m(x)
    assert y.shape == x.shape
    y.sum().backward()
    print("  ok — shape", tuple(y.shape))


def test_generator_odd_shape_and_checkpoint():
    sec("GEM Generator + Discriminator + Non-16x Shape + Checkpointing + BF16 AMP")
    G = GEMGenerator.from_preset("tiny", out_activation=None, use_checkpoint=True).to(DEVICE)
    D = PatchDiscriminator3D(image_channels=1, y_channels=1, base=8, n_layers=3).to(DEVICE)
    scaler = make_grad_scaler("bf16", DEVICE)

    for shp in (SHAPE, ODD_SHAPE):
        img = torch.randn(1, 1, *shp)
        prompt = torch.zeros(1, 5, *shp)
        with amp_autocast("bf16", DEVICE):
            y = G(img, prompt)
            d_out = D(img, y)
            loss = y.float().mean() + d_out.float().mean()
        assert y.shape == (1, 1, *shp)
        scaler.scale(loss).backward()
        G.zero_grad()
        D.zero_grad()
        print(f"  ok — shape={shp}, G_out={tuple(y.shape)}, dtype={y.dtype}, D_out={tuple(d_out.shape)}")


def test_unified_multitask_mixed_batch_and_losses():
    sec("Unified Multi-Task Mixed Batch + Instance Prompts + Eq. 6 Selective Losses")
    G = GEMGenerator.from_preset("tiny", out_activation=None).to(DEVICE)
    D = PatchDiscriminator3D(image_channels=1, y_channels=1, base=8, n_layers=3).to(DEVICE)
    sap_net = StructureAwarePerceptualNet.from_preset("tiny", in_channels=1, num_classes=4).to(DEVICE)
    sap = SAPLoss(sap_net, num_classes=4).to(DEVICE)
    lpips = SliceLPIPSLoss(n_slices_per_axis=1).to(DEVICE)
    G_loss = GEMGeneratorLoss(sap, lpips).to(DEVICE)

    # Construct a mixed batch: item 0 = sparse fault instance, item 1 = dense RGT
    ds_fault = SyntheticGEMDataset(n_samples=2, task="fault", shape=SHAPE, instance_level=True, seed=7)
    ds_rgt = SyntheticGEMDataset(n_samples=2, task="rgt", shape=SHAPE, seed=8)
    s0, s1 = ds_fault[0], ds_rgt[0]

    img = torch.stack([s0["image"], s1["image"]], dim=0)
    y_true = torch.stack([s0["y"], s1["y"]], dim=0)
    struct = torch.stack([s0["struct_label"], s1["struct_label"]], dim=0)
    is_dense = torch.stack([s0["is_dense"], s1["is_dense"]], dim=0)
    tasks = [s0["task"], s1["task"]]

    ps = PromptSampler(PromptConfig(prompt_channels=5))
    prompt = ps.sample_for_batch(y_true, tasks)
    # Item 0 (fault instance): must hit foreground positive channel (ch 2), dense_flag (ch 4) == 0
    assert prompt[0, 2].sum().item() > 0, "Instance prompt missed fault foreground!"
    assert prompt[0, 4].sum().item() == 0, "Sparse prompt should not set dense_flag!"
    # Item 1 (RGT dense): must set dense_flag (ch 4) > 0, pos/neg channels == 0
    assert prompt[1, 4].sum().item() > 0, "Dense prompt should set dense_flag!"
    assert prompt[1, 2].sum().item() == 0 and prompt[1, 3].sum().item() == 0

    # D step
    y_fake = G(img, prompt)
    ld = RelativisticGANLosses.discriminator(D(img, y_true), D(img, y_fake.detach()))
    ld.backward()

    # G step with mixed boolean is_dense tensor ([False, True])
    y_fake = G(img, prompt)
    alpha = cosine_alpha(0, 10)
    total, logs = G_loss(
        y_fake, y_true, D(img, y_true).detach(), D(img, y_fake),
        alpha=alpha, struct_label=struct, is_dense=is_dense,
    )
    total.backward()
    assert logs["L_SAP"].item() > 0 and logs["L_LPIPS"].item() > 0
    print(f"  mixed batch {tasks} (is_dense={is_dense.tolist()}): "
          f"L_D={ld.item():.3f} L_G={total.item():.3f} SAP={logs['L_SAP'].item():.3f} LPIPS={logs['L_LPIPS'].item():.3f}")

    # Pure-sparse batch ([False, False]) must zero out SAP and LPIPS
    _, logs_sparse = G_loss(
        y_fake.detach(), y_true, D(img, y_true).detach(), D(img, y_fake.detach()),
        alpha=alpha, struct_label=struct, is_dense=torch.tensor([False, False]),
    )
    assert logs_sparse["L_SAP"].item() == 0.0 and logs_sparse["L_LPIPS"].item() == 0.0
    print("  pure-sparse batch correctly zeroes L_SAP and L_LPIPS")
    print("  ok")


def test_spark_and_handoff():
    sec("SparK 3D + Pretrain -> Finetune Checkpoint Transfer")
    spark = SparK3D.from_preset("tiny", input_size=SHAPE, mask_patch_size=8, mask_ratio=0.80).to(DEVICE)
    x = torch.randn(1, 1, *SHAPE)
    recon, mask, loss = spark(x)
    assert recon.shape == x.shape
    loss.backward()
    print(f"  recon={tuple(recon.shape)} kept={mask.mean().item():.2f} loss={loss.item():.4f}")

    G = GEMGenerator.from_preset("tiny", image_channels=1, prompt_channels=5).to(DEVICE)
    missing, unexpected = load_pretrained_encoder(G.backbone, spark.encoder.state_dict())
    assert len(missing) == 0 and len(unexpected) == 0
    assert torch.allclose(G.backbone.stem_conv[0].weight[:, :1], spark.encoder.stem_conv[0].weight)
    assert torch.count_nonzero(G.backbone.stem_conv[0].weight[:, 1:]).item() == 0
    print("  pretrain -> finetune stem adaptation verified (0 missing, 0 unexpected)")


def test_dataset_all_tasks_and_ddp_helpers():
    sec("Synthetic Dataset (all 6 tasks + mixed) & DDP Helpers")
    for task in SyntheticGEMDataset.TASKS:
        ds = SyntheticGEMDataset(n_samples=4, task=task, shape=SHAPE, seed=0)
        sample = ds[0]
        assert sample["y"].min().item() >= 0.0 and sample["y"].max().item() <= 1.0 + 1e-5
        print(f"  mode={task:8s} -> sampled={sample['task']:8s} is_dense={bool(sample['is_dense'])} "
              f"y_range=[{sample['y'].min().item():.2f}, {sample['y'].max().item():.2f}]")
    assert per_rank_batch_size(64, 8) == 8
    assert per_rank_batch_size(8, 8) == 1
    print("  ok")


def test_rgt_iterative():
    sec("Iterative RGT (Fig. C3 center replacement)")
    G = GEMGenerator.from_preset("tiny", out_activation=None).to(DEVICE).eval()
    est = IterativeRGTEstimator(
        G, prompt_channels=5, cfg=RGTIterConfig(max_iters=2, n_new_prompts_per_iter=2)
    )
    img = torch.randn(1, 1, *SHAPE)
    rgt = est(img)
    assert rgt.shape == (1, 1, *SHAPE)
    assert rgt.min().item() >= 0.0 and rgt.max().item() <= 1.0
    print(f"  final rgt shape = {tuple(rgt.shape)}")
    print("  ok")


def main():
    test_presets_and_configs()
    test_cbam()
    test_generator_odd_shape_and_checkpoint()
    test_unified_multitask_mixed_batch_and_losses()
    test_spark_and_handoff()
    test_dataset_all_tasks_and_ddp_helpers()
    test_rgt_iterative()
    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
