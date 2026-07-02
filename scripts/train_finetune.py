"""
Stage 3: GEM fine-tuning (Sec. 3.4).

Paper training recipe:
    - Adversarial fine-tuning with a relativistic GAN.
    - Loss Eq. (6):  L_GEM = alpha * L1 + 0.01 * L_SAP + L_adv + L_LPIPS
      with alpha cosine-annealed from 30.0 -> 2.0 over training.
    - Adam + TTUR:  G lr = 1e-3, D lr = 4e-3, betas = (0.0, 0.9)
    - Batch size 8, 500,000 iterations total on 8xH20:
        * First 300k iters: input size 320 x 400 x 128 (D=timeline, HxW=inlinexcrossline)
        * Last  200k iters: input size 512 x 512 x 128 (PyTorch checkpoint mode)
    - Randomly transpose inline/crossline (H<->W) for spatial generalization.
    - Prompts sampled per-batch from labels via PromptSampler.

This script implements the full recipe end-to-end. Plug the SyntheticGEMDataset
in the data loader here with your real synthetic data pipeline (Wu et al.,
CIGChannel, KarstSeg, forward-modeled SEG-Y volumes...).
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.prompts import PromptConfig, PromptSampler
from data.synthetic import SyntheticGEMDataset
from losses import GEMGeneratorLoss, RelativisticGANLosses, SAPLoss, SliceLPIPSLoss, cosine_alpha
from models.discriminator import PatchDiscriminator3D
from models.gem import GEMGenerator
from models.perceptual import StructureAwarePerceptualNet


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="./ckpts_finetune")
    ap.add_argument("--task", default="rgt",
                    choices=["fault", "channel", "karst", "rgt", "prop"])
    ap.add_argument("--pretrain_ckpt", default="")
    ap.add_argument("--sap_ckpt", default="")
    ap.add_argument("--total_iters", type=int, default=500_000)
    ap.add_argument("--stage1_iters", type=int, default=300_000)
    ap.add_argument("--stage1_shape", type=int, nargs=3, default=[128, 320, 400])  # D H W
    ap.add_argument("--stage2_shape", type=int, nargs=3, default=[128, 512, 512])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--g_lr", type=float, default=1e-3)
    ap.add_argument("--d_lr", type=float, default=4e-3)
    ap.add_argument("--beta1", type=float, default=0.0)
    ap.add_argument("--beta2", type=float, default=0.9)
    ap.add_argument("--alpha_start", type=float, default=30.0)
    ap.add_argument("--alpha_end", type=float, default=2.0)
    ap.add_argument("--sap_weight", type=float, default=0.01)
    ap.add_argument("--lpips_slices", type=int, default=2)
    ap.add_argument("--base_width", type=int, default=64)
    ap.add_argument("--prompt_channels", type=int, default=5)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--save_every", type=int, default=5000)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="Tiny smoke-test run.")
    return ap.parse_args()


# --------------------------------------------------------------------------- #
# Data preparation helpers
# --------------------------------------------------------------------------- #
def make_loader(task: str, shape, batch: int, n_workers: int) -> DataLoader:
    ds = SyntheticGEMDataset(
        n_samples=10_000,   # large — the DataLoader will just keep going
        task=task,
        shape=tuple(shape),
        return_struct_label=True,
    )
    return DataLoader(ds, batch_size=batch, shuffle=True, num_workers=n_workers,
                      drop_last=True, pin_memory=torch.cuda.is_available())


def random_transpose_HW(image: torch.Tensor, y: torch.Tensor,
                        struct: torch.Tensor) -> tuple:
    """Randomly swap inline (H) and crossline (W) axes for augmentation."""
    if random.random() < 0.5:
        image = image.transpose(-2, -1).contiguous()
        y = y.transpose(-2, -1).contiguous()
        struct = struct.transpose(-2, -1).contiguous()
    return image, y, struct


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    args = parse_args()
    if args.smoke:
        args.total_iters = 3
        args.stage1_iters = 2
        args.stage1_shape = [32, 32, 32]
        args.stage2_shape = [32, 32, 32]
        args.batch = 1
        args.log_every = 1
        args.save_every = 3
        args.num_workers = 0

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---- Task-specific head config ----
    task_cfg = {
        "fault":   dict(out_channels=1, out_activation="sigmoid", is_dense=False),
        "channel": dict(out_channels=1, out_activation="sigmoid", is_dense=False),
        "karst":   dict(out_channels=1, out_activation="sigmoid", is_dense=False),
        "rgt":     dict(out_channels=1, out_activation="sigmoid", is_dense=True),
        "prop":    dict(out_channels=1, out_activation=None,      is_dense=True),
    }[args.task]

    # ---- Models ----
    G = GEMGenerator(
        image_channels=1,
        prompt_channels=args.prompt_channels,
        out_channels=task_cfg["out_channels"],
        base_width=args.base_width,
        out_activation=task_cfg["out_activation"],
    ).to(device)

    D = PatchDiscriminator3D(image_channels=1, y_channels=task_cfg["out_channels"]).to(device)

    # Load pretrained encoder weights if provided
    if args.pretrain_ckpt and os.path.isfile(args.pretrain_ckpt):
        ckpt = torch.load(args.pretrain_ckpt, map_location="cpu")
        missing, unexpected = G.backbone.load_state_dict(ckpt["encoder"], strict=False)
        print(f"[finetune] loaded pretrain encoder. missing={len(missing)} unexpected={len(unexpected)}")

    # SAP-Net (frozen)
    sap_net = StructureAwarePerceptualNet(in_channels=task_cfg["out_channels"],
                                          base_width=24, num_classes=3).to(device)
    if args.sap_ckpt and os.path.isfile(args.sap_ckpt):
        ckpt = torch.load(args.sap_ckpt, map_location="cpu")
        sap_net.load_state_dict(ckpt["model"], strict=False)
    sap_net.eval()
    for p in sap_net.parameters():
        p.requires_grad_(False)

    # Losses
    sap_loss = SAPLoss(perceptual_net=sap_net, num_classes=3) if task_cfg["is_dense"] else None
    lpips_loss = SliceLPIPSLoss(n_slices_per_axis=args.lpips_slices) if task_cfg["is_dense"] else None
    G_loss_fn = GEMGeneratorLoss(sap_loss=sap_loss, lpips_loss=lpips_loss,
                                 sap_weight=args.sap_weight).to(device)
    rel = RelativisticGANLosses()

    # Optimizers (TTUR)
    opt_G = optim.Adam(G.parameters(), lr=args.g_lr, betas=(args.beta1, args.beta2))
    opt_D = optim.Adam(D.parameters(), lr=args.d_lr, betas=(args.beta1, args.beta2))

    # Prompts
    prompt_sampler = PromptSampler(PromptConfig(prompt_channels=args.prompt_channels))

    # ---- Data loaders (one per stage; swap after stage-1) ----
    def rebuild_loader(shape):
        return make_loader(args.task, shape, args.batch, args.num_workers)

    loader = rebuild_loader(args.stage1_shape)
    data_iter = iter(loader)
    current_stage = 1
    t0 = time.time()

    for it in range(1, args.total_iters + 1):
        # ---- Stage switch (raise input size) ----
        if current_stage == 1 and it > args.stage1_iters:
            print(f"[finetune] switching to stage 2 input size {args.stage2_shape}")
            loader = rebuild_loader(args.stage2_shape)
            data_iter = iter(loader)
            current_stage = 2

        # ---- Fetch a batch ----
        try:
            batch = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            batch = next(data_iter)

        image = batch["image"].to(device, non_blocking=True)
        y_true = batch["y"].to(device, non_blocking=True)
        struct_label = batch["struct_label"].to(device, non_blocking=True)

        # Random inline/crossline swap
        image, y_true, struct_label = random_transpose_HW(image, y_true, struct_label)

        # Sample a prompt from the ground-truth label
        with torch.no_grad():
            y_part = prompt_sampler.sample(y_true).to(device)

        # ---- 1) Discriminator step ----
        with torch.no_grad():
            y_fake = G(image, y_part)
        c_real = D(image, y_true)
        c_fake = D(image, y_fake)
        loss_D = rel.discriminator(c_real, c_fake)

        opt_D.zero_grad(set_to_none=True)
        loss_D.backward()
        opt_D.step()

        # ---- 2) Generator step ----
        y_fake = G(image, y_part)
        c_real = D(image, y_true).detach()   # detach: D not updated here
        c_fake = D(image, y_fake)

        alpha = cosine_alpha(it - 1, args.total_iters,
                             start=args.alpha_start, end=args.alpha_end)
        loss_G, logs = G_loss_fn(
            y_hat=y_fake,
            y_true=y_true,
            c_real=c_real,
            c_fake=c_fake,
            alpha=alpha,
            struct_label=struct_label,
            is_dense=task_cfg["is_dense"],
        )

        opt_G.zero_grad(set_to_none=True)
        loss_G.backward()
        opt_G.step()

        # ---- Logging / checkpointing ----
        if it % args.log_every == 0:
            dt = time.time() - t0
            print(
                f"[ft][stage {current_stage}][it {it}/{args.total_iters}] "
                f"L_D={loss_D.item():.3f} L_G={logs['L_total'].item():.3f} "
                f"L1={logs['L1'].item():.3f} SAP={logs['L_SAP'].item():.3f} "
                f"LPIPS={logs['L_LPIPS'].item():.3f} adv={logs['L_adv_G'].item():.3f} "
                f"alpha={alpha:.2f} time={dt:.1f}s"
            )

        if it % args.save_every == 0 or it == args.total_iters:
            path = os.path.join(args.out_dir, f"gem_ft_it{it:07d}.pt")
            torch.save({
                "iter": it,
                "generator": G.state_dict(),
                "discriminator": D.state_dict(),
                "task": args.task,
                "args": vars(args),
            }, path)
            print(f"[ft] saved {path}")


if __name__ == "__main__":
    main()
