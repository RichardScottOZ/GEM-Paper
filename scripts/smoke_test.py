"""
End-to-end smoke test — instantiates every component with tiny sizes and
runs one forward/backward pass on each. Passes if all shapes are consistent
and gradients flow.

Run:  python scripts/smoke_test.py
"""
from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.prompts import PromptConfig, PromptSampler
from data.synthetic import SyntheticGEMDataset
from losses import (DiceCELoss3D, GEMGeneratorLoss, RelativisticGANLosses,
                    SAPLoss, SliceLPIPSLoss, cosine_alpha)
from models.cbam import MergedCBAM3D
from models.discriminator import PatchDiscriminator3D
from models.gem import GEMGenerator
from models.perceptual import StructureAwarePerceptualNet
from pretraining.spark import SparK3D
from rgt_iterative import IterativeRGTEstimator, RGTIterConfig


torch.manual_seed(0)
DEVICE = torch.device("cpu")   # smoke: CPU is fine
SHAPE = (16, 32, 32)           # (D, H, W) — tiny for speed
B = 1


def sec(msg):
    print("\n" + "=" * 8, msg, "=" * 8)


def test_cbam():
    sec("CBAM 3D")
    m = MergedCBAM3D(channels=8).to(DEVICE)
    x = torch.randn(B, 8, *SHAPE)
    y = m(x)
    assert y.shape == x.shape
    y.sum().backward()
    print("  ok — shape", tuple(y.shape))


def test_generator_and_disc():
    sec("GEM Generator + Discriminator")
    G = GEMGenerator(image_channels=1, prompt_channels=5,
                     out_channels=1, base_width=8, out_activation="sigmoid").to(DEVICE)
    D = PatchDiscriminator3D(image_channels=1, y_channels=1, base=8, n_layers=3).to(DEVICE)
    img = torch.randn(B, 1, *SHAPE)
    prompt = torch.zeros(B, 5, *SHAPE)
    y = G(img, prompt)
    print(f"  G params = {G.count_parameters()/1e6:.2f} M")
    print(f"  G output = {tuple(y.shape)}   min={y.min().item():.3f} max={y.max().item():.3f}")
    assert y.shape == (B, 1, *SHAPE)

    d_out = D(img, y)
    print(f"  D output = {tuple(d_out.shape)}")

    # backward through both
    (y.mean() + d_out.mean()).backward()
    print("  ok")


def test_losses_together():
    sec("Losses (Eq. 2, 3, 4, 5, 6)")
    # A miniature dense generator (out_channels=1, sigmoid)
    G = GEMGenerator(image_channels=1, prompt_channels=5,
                     out_channels=1, base_width=8, out_activation="sigmoid").to(DEVICE)
    D = PatchDiscriminator3D(image_channels=1, y_channels=1, base=8, n_layers=3).to(DEVICE)
    sap_net = StructureAwarePerceptualNet(in_channels=1, base_width=8, num_classes=3).to(DEVICE)
    sap = SAPLoss(sap_net, num_classes=3).to(DEVICE)
    lpips = SliceLPIPSLoss(n_slices_per_axis=1).to(DEVICE)
    G_loss = GEMGeneratorLoss(sap, lpips).to(DEVICE)

    img = torch.randn(B, 1, *SHAPE)
    prompt = torch.zeros(B, 5, *SHAPE)
    y_true = torch.rand(B, 1, *SHAPE)
    struct = torch.randint(0, 3, (B, *SHAPE))

    # D step
    y_fake = G(img, prompt)
    c_real, c_fake = D(img, y_true), D(img, y_fake.detach())
    ld = RelativisticGANLosses.discriminator(c_real, c_fake)
    ld.backward()
    print(f"  L_dis = {ld.item():.3f}")

    # G step
    y_fake = G(img, prompt)
    c_real2 = D(img, y_true).detach()
    c_fake2 = D(img, y_fake)
    alpha = cosine_alpha(0, 10)
    total, logs = G_loss(y_fake, y_true, c_real2, c_fake2, alpha=alpha,
                          struct_label=struct, is_dense=True)
    total.backward()
    print(f"  alpha={alpha:.2f} L_total={total.item():.3f}")
    for k, v in logs.items():
        try:
            print(f"    {k:10s} = {v.item():.3f}")
        except Exception:
            print(f"    {k:10s} = {v}")
    print("  ok")


def test_spark():
    sec("SparK 3D")
    m = SparK3D(input_size=SHAPE, in_channels=1, base_width=8,
                mask_patch_size=8, mask_ratio=0.80).to(DEVICE)
    x = torch.randn(B, 1, *SHAPE)
    recon, mask, loss = m(x)
    print(f"  recon={tuple(recon.shape)}   mask coverage kept={mask.mean().item():.2f}")
    print(f"  loss = {loss.item():.4f}")
    loss.backward()
    print("  ok")


def test_prompts():
    sec("Prompt sampler")
    y = torch.rand(B, 1, *SHAPE)
    ps = PromptSampler(PromptConfig(prompt_channels=5))
    for mode in ["mask", "well_log", "sketch", "rgt_scale"]:
        p = ps.sample(y, mode=mode)
        indicator_frac = p[:, 1].mean().item()
        print(f"  mode={mode:10s}  prompt_shape={tuple(p.shape)}  indicator frac={indicator_frac:.4f}")
    print("  ok")


def test_dataset():
    sec("Synthetic Dataset")
    for task in SyntheticGEMDataset.TASKS:
        ds = SyntheticGEMDataset(n_samples=2, task=task, shape=SHAPE,
                                 return_struct_label=True, seed=0)
        sample = ds[0]
        print(f"  task={task:8s}  image={tuple(sample['image'].shape)}  "
              f"y={tuple(sample['y'].shape)}  struct={tuple(sample['struct_label'].shape)}")
    print("  ok")


def test_rgt_iterative():
    sec("Iterative RGT (Fig C3)")
    G = GEMGenerator(image_channels=1, prompt_channels=5,
                     out_channels=1, base_width=8, out_activation="sigmoid").to(DEVICE).eval()
    est = IterativeRGTEstimator(G, prompt_channels=5,
                                 cfg=RGTIterConfig(max_iters=2, n_new_prompts_per_iter=2))
    img = torch.randn(B, 1, *SHAPE)
    rgt = est(img)
    print(f"  final rgt shape = {tuple(rgt.shape)}")
    assert rgt.shape == (B, 1, *SHAPE)
    print("  ok")


def main():
    test_cbam()
    test_generator_and_disc()
    test_losses_together()
    test_spark()
    test_prompts()
    test_dataset()
    test_rgt_iterative()
    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
