"""
Stage 1: Self-supervised pretraining of the GEM backbone with SparK.

Paper (Sec. 3.2):
    input_size = 160 x 160 x 160
    batch_size = 64  (8 x NVIDIA H20 GPUs)
    optimizer  = AdamW, lr = 1e-3, betas = (0.9, 0.999)
    iterations = 500,000
    mask_ratio = 0.80
    dataset    = 500+ field seismic volumes

This script is a runnable *template* that:
  1. Wires SparK3D to a data loader (a stub with random cubes here — plug in
     your field-volume streamer).
  2. Runs an AdamW loop.
  3. Saves an encoder-only checkpoint that Stage 3 (finetune) can load.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from pretraining.spark import SparK3D


class RandomFieldCubeStub(Dataset):
    """Placeholder for real field-seismic cube streaming.

    Real usage: replace this with a Dataset that reads random 160^3 cubes
    from your on-disk field volumes (500+ surveys), with amplitude normalization
    to roughly ~[-1, 1] per cube.
    """

    def __init__(self, n: int = 4096, size: int = 160):
        self.n = n
        self.size = size

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        # Structured noise so reconstruction is non-trivial for smoke tests
        x = torch.randn(1, self.size, self.size, self.size) * 0.5
        # Layer-like bias down the D axis
        z = torch.linspace(-0.5, 0.5, self.size).view(-1, 1, 1)
        x = x + 0.3 * torch.sin(6.0 * z)
        return x


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="./ckpts_pretrain")
    ap.add_argument("--iters", type=int, default=500_000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--cube", type=int, default=160)
    ap.add_argument("--base_width", type=int, default=64)
    ap.add_argument("--mask_ratio", type=float, default=0.80)
    ap.add_argument("--mask_patch", type=int, default=16)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=10_000)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="Tiny smoke-test run.")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.smoke:
        args.iters = 3
        args.batch = 1
        args.cube = 32
        args.mask_patch = 8
        args.num_workers = 0

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SparK3D(
        input_size=(args.cube, args.cube, args.cube),
        in_channels=1,
        base_width=args.base_width,
        mask_patch_size=args.mask_patch,
        mask_ratio=args.mask_ratio,
    ).to(device)

    opt = optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999))
    ds = RandomFieldCubeStub(n=max(args.iters * args.batch, 1024), size=args.cube)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.num_workers,
                    drop_last=True, pin_memory=(device.type == "cuda"))

    model.train()
    it = 0
    t0 = time.time()
    loss_ema = None
    while it < args.iters:
        for x in dl:
            x = x.to(device, non_blocking=True)
            recon, mask, loss = model(x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            loss_ema = loss.item() if loss_ema is None else 0.99 * loss_ema + 0.01 * loss.item()
            it += 1
            if it % args.log_every == 0:
                dt = time.time() - t0
                print(f"[pretrain] it={it}/{args.iters} loss={loss.item():.4f} ema={loss_ema:.4f} "
                      f"time={dt:.1f}s")
            if it % args.save_every == 0 or it == args.iters:
                ckpt = {
                    "iter": it,
                    "encoder": model.encoder.state_dict(),
                    "decoder": model.decoder.state_dict(),
                    "args": vars(args),
                }
                path = os.path.join(args.out_dir, f"spark3d_it{it:07d}.pt")
                torch.save(ckpt, path)
                print(f"[pretrain] saved {path}")
            if it >= args.iters:
                break


if __name__ == "__main__":
    main()
