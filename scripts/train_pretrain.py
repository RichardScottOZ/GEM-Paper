"""
Stage 1: Self-supervised pretraining of the GEM Fig. E7 backbone with SparK-3D.

Supports both presets via `--preset light|base` or `--config <yaml>`:
    - Base  (~0.67B): configs/gem_base.yaml  (paper: 160^3, batch 64, 500k iters)
    - Light (~67M)  : configs/gem_light.yaml (workstation: 128^3, batch 8, 100k iters)

Usage:
    python scripts/train_pretrain.py --preset light
    python scripts/train_pretrain.py --config configs/gem_base.yaml --checkpoint
    python scripts/train_pretrain.py --smoke
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from configs.loader import load_config
from models.gem import GEM_PRESETS
from pretraining.spark import SparK3D


class RandomFieldCubeStub(Dataset):
    """Placeholder for real field-seismic cube streaming (500+ surveys)."""

    def __init__(self, n: int = 4096, size=(160, 160, 160)):
        self.n = n
        self.size = tuple(size) if isinstance(size, (list, tuple)) else (size, size, size)

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        D, H, W = self.size
        x = torch.randn(1, D, H, W) * 0.5
        z = torch.linspace(-0.5, 0.5, D).view(-1, 1, 1)
        x = x + 0.3 * torch.sin(6.0 * z)
        return x


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Path to YAML config (e.g. configs/gem_light.yaml)")
    ap.add_argument("--preset", default="base", choices=["light", "base"],
                    help="Model scale preset when --config is omitted (light=~67M, base=~0.67B)")
    ap.add_argument("--out_dir", default="./ckpts_pretrain")
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--cube", type=int, default=None, help="Override cubic input size (D=H=W)")
    ap.add_argument("--mask_ratio", type=float, default=None)
    ap.add_argument("--mask_patch", type=int, default=None)
    ap.add_argument("--checkpoint", action="store_true", help="Enable PyTorch gradient checkpointing")
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--save_every", type=int, default=10_000)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true", help="Tiny CPU/GPU smoke-test run.")
    return ap.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config, args.preset)
    pt = cfg.get("pretrain", {})
    mcfg = dict(cfg.get("model", {}))

    iters = args.iters if args.iters is not None else pt.get("iterations", 500_000)
    batch = args.batch if args.batch is not None else pt.get("batch_size", 64)
    lr = args.lr if args.lr is not None else pt.get("lr", 1e-3)
    betas = tuple(pt.get("betas", [0.9, 0.999]))
    input_size = (args.cube, args.cube, args.cube) if args.cube is not None else tuple(pt.get("input_size", [160, 160, 160]))
    mask_ratio = args.mask_ratio if args.mask_ratio is not None else pt.get("mask_ratio", 0.80)
    mask_patch = args.mask_patch if args.mask_patch is not None else pt.get("mask_patch_size", 16)
    use_ckpt = bool(args.checkpoint or pt.get("use_checkpoint", False))
    num_workers = args.num_workers

    if args.smoke:
        mcfg.update(GEM_PRESETS["tiny"])
        mcfg["preset"] = "tiny"
        iters, batch, input_size, mask_patch, num_workers = 3, 1, (32, 32, 32), 8, 0
        args.log_every = 1

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg_run = {"model": mcfg, "pretrain": {
        "input_size": list(input_size),
        "mask_patch_size": mask_patch,
        "mask_ratio": mask_ratio,
        "use_checkpoint": use_ckpt,
    }}
    model = SparK3D.from_config(cfg_run).to(device)
    enc_params = sum(p.numel() for p in model.encoder.parameters())
    print(f"[pretrain] preset={mcfg.get('preset')} encoder_params={enc_params/1e6:.2f}M "
          f"input={input_size} batch={batch} ckpt={use_ckpt} device={device}")

    opt = optim.AdamW(model.parameters(), lr=lr, betas=betas)
    ds = RandomFieldCubeStub(n=max(iters * batch, 1024), size=input_size)
    dl = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=num_workers,
                    drop_last=True, pin_memory=(device.type == "cuda"))

    model.train()
    it = 0
    t0 = time.time()
    loss_ema = None
    while it < iters:
        for x in dl:
            x = x.to(device, non_blocking=True)
            _, _, loss = model(x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            loss_ema = loss.item() if loss_ema is None else 0.99 * loss_ema + 0.01 * loss.item()
            it += 1
            if it % args.log_every == 0:
                dt = time.time() - t0
                print(f"[pretrain] it={it}/{iters} loss={loss.item():.4f} ema={loss_ema:.4f} time={dt:.1f}s")
            if it % args.save_every == 0 or it == iters:
                ckpt = {
                    "iter": it,
                    "encoder": model.encoder.state_dict(),
                    "decoder": model.decoder.state_dict(),
                    "model_cfg": mcfg,
                    "args": vars(args),
                }
                path = os.path.join(args.out_dir, f"spark3d_it{it:07d}.pt")
                torch.save(ckpt, path)
                print(f"[pretrain] saved {path}")
            if it >= iters:
                break


if __name__ == "__main__":
    main()
