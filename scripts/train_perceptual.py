"""
Stage 2: Train the structure-aware perceptual network (SAP-Net).

Paper (Sec. 3.3):
    - Same architecture as GEM, but base width c = 24.
    - Trained on synthetic data.
    - Input: seismic volume (+ property volume + RGT if available).
    - Output: 3-class segmentation over {fault, channel, karst}.
    - Loss: Eq. (2) Dice + CE
    - Optimizer: AdamW lr=1e-3, betas=(0.9, 0.999)
    - Iters=300,000, batch_size=96 across 8 H20 GPUs.

The trained perceptual net is then frozen and reused inside the SAP loss
during GEM fine-tuning.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.synthetic import SyntheticGEMDataset
from models.perceptual import StructureAwarePerceptualNet
from losses import DiceCELoss3D


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="./ckpts_perceptual")
    ap.add_argument("--iters", type=int, default=300_000)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--base_width", type=int, default=24)
    ap.add_argument("--num_classes", type=int, default=3)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--save_every", type=int, default=5000)
    ap.add_argument("--shape", type=int, nargs=3, default=[128, 160, 160])
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.smoke:
        args.iters, args.batch, args.shape = 3, 1, [32, 32, 32]
        args.num_workers = 0

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    net = StructureAwarePerceptualNet(
        in_channels=1,
        base_width=args.base_width,
        num_classes=args.num_classes,
    ).to(device)
    loss_fn = DiceCELoss3D(num_classes=args.num_classes).to(device)

    ds = SyntheticGEMDataset(
        n_samples=max(args.iters * args.batch, 1024),
        task="rgt",              # any task is fine — we only use image + struct_label
        shape=tuple(args.shape),
        return_struct_label=True,
    )
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                    num_workers=args.num_workers, drop_last=True,
                    pin_memory=(device.type == "cuda"))

    opt = optim.AdamW(net.parameters(), lr=args.lr, betas=(0.9, 0.999))
    net.train()

    it, t0 = 0, time.time()
    while it < args.iters:
        for batch in dl:
            x = batch["image"].to(device, non_blocking=True)
            s = batch["struct_label"].to(device, non_blocking=True)

            logits = net(x)
            loss = loss_fn(logits, s)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            it += 1
            if it % args.log_every == 0:
                print(f"[perc] it={it}/{args.iters} loss={loss.item():.4f} "
                      f"time={time.time() - t0:.1f}s")
            if it % args.save_every == 0 or it == args.iters:
                path = os.path.join(args.out_dir, f"sap_net_it{it:07d}.pt")
                torch.save({"iter": it, "model": net.state_dict(), "args": vars(args)}, path)
                print(f"[perc] saved {path}")
            if it >= args.iters:
                break


if __name__ == "__main__":
    main()
