"""
Stage 2: Train the Structure-Aware Perceptual Network (SAP-Net, Sec. 3.3).

Supports single-GPU, multi-GPU DDP (`torchrun`), and AMP (`--amp bf16|fp16|none`).
Trains across randomly sampled {seismic, property, RGT} volumes to segment
{0: bg, 1: fault, 2: channel, 3: karst} using Dice + CE (Eq. 2).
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
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from configs.loader import load_config
from data.synthetic import SyntheticGEMDataset
from losses import DiceCELoss3D
from models.perceptual import SAP_PRESETS, StructureAwarePerceptualNet
from utils.distributed import (
    amp_autocast,
    cleanup_distributed,
    init_distributed,
    make_grad_scaler,
    per_rank_batch_size,
    seed_everything,
    unwrap_model,
    wrap_ddp,
)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Path to YAML config (e.g. configs/gem_light.yaml)")
    ap.add_argument("--preset", default="base", choices=["light", "base"])
    ap.add_argument("--out_dir", default="./ckpts_perceptual")
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None, help="Global batch size (split across DDP ranks)")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--num_classes", type=int, default=None)
    ap.add_argument("--shape", type=int, nargs=3, default=None)
    ap.add_argument("--amp", default=None, choices=["none", "fp16", "bf16"])
    ap.add_argument("--checkpoint", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--save_every", type=int, default=5000)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--smoke", action="store_true")
    return ap.parse_args()


def sample_sap_input(batch: dict, device: torch.device) -> torch.Tensor:
    """Sample per-item inputs across {seismic, rgt, prop} per Paper Sec. 3.3."""
    B = batch["image"].shape[0]
    xs = []
    for b in range(B):
        modality = random.choice(("image", "rgt", "prop"))
        xs.append(batch[modality][b : b + 1])
    return torch.cat(xs, dim=0).to(device, non_blocking=True)


def main():
    args = parse_args()
    dist_info = init_distributed()
    seed_everything(args.seed, rank=dist_info.rank)

    try:
        cfg = load_config(args.config, args.preset)
        pcfg = dict(cfg.get("perceptual", {}))

        iters = args.iters if args.iters is not None else pcfg.get("iterations", 300_000)
        global_batch = args.batch if args.batch is not None else pcfg.get("batch_size", 96)
        lr = args.lr if args.lr is not None else pcfg.get("lr", 1e-3)
        betas = tuple(pcfg.get("betas", [0.9, 0.999]))
        num_classes = args.num_classes if args.num_classes is not None else pcfg.get("num_classes", 4)
        shape = tuple(args.shape) if args.shape is not None else tuple(pcfg.get("input_size", [128, 160, 160]))
        amp_mode = args.amp if args.amp is not None else pcfg.get("amp", "none")
        use_ckpt = bool(args.checkpoint or pcfg.get("use_checkpoint", False))
        num_workers = args.num_workers

        pcfg["num_classes"] = num_classes
        pcfg["use_checkpoint"] = use_ckpt
        if args.smoke:
            pcfg.update(SAP_PRESETS["tiny"])
            pcfg["preset"] = "tiny"
            iters, global_batch, shape, num_workers = 3, max(1, dist_info.world_size), (32, 32, 32), 0
            if args.amp is None:
                amp_mode = "none"
            args.log_every = 1

        local_batch = per_rank_batch_size(global_batch, dist_info.world_size)
        if dist_info.is_main:
            os.makedirs(args.out_dir, exist_ok=True)

        net = StructureAwarePerceptualNet.from_config({"perceptual": pcfg}).to(dist_info.device)
        n_params = net.count_parameters()
        net = wrap_ddp(net, dist_info)
        loss_fn = DiceCELoss3D(num_classes=num_classes).to(dist_info.device)

        if dist_info.is_main:
            print(
                f"[perc] preset={pcfg.get('preset')} params={n_params/1e6:.2f}M "
                f"classes={num_classes} shape={shape} batch={local_batch}x{dist_info.world_size} "
                f"amp={amp_mode} device={dist_info.device}"
            )

        ds = SyntheticGEMDataset(
            n_samples=max(iters * global_batch, 1024),
            task="rgt",
            shape=shape,
            return_struct_label=True,
            num_struct_classes=num_classes,
        )
        sampler = (
            DistributedSampler(ds, num_replicas=dist_info.world_size, rank=dist_info.rank, shuffle=True, drop_last=True)
            if dist_info.distributed
            else None
        )
        dl = DataLoader(
            ds,
            batch_size=local_batch,
            shuffle=(sampler is None),
            sampler=sampler,
            num_workers=num_workers,
            drop_last=True,
            pin_memory=(dist_info.device.type == "cuda"),
        )

        opt = optim.AdamW(net.parameters(), lr=lr, betas=betas)
        scaler = make_grad_scaler(amp_mode, dist_info.device)
        net.train()

        it, epoch = 0, 0
        t0 = time.time()
        while it < iters:
            if sampler is not None:
                sampler.set_epoch(epoch)
            epoch += 1
            for batch_data in dl:
                x = sample_sap_input(batch_data, dist_info.device)
                s = batch_data["struct_label"].to(dist_info.device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                with amp_autocast(amp_mode, dist_info.device):
                    logits = net(x)
                    loss = loss_fn(logits, s)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

                it += 1
                if dist_info.is_main and it % args.log_every == 0:
                    print(f"[perc] it={it}/{iters} loss={loss.item():.4f} time={time.time() - t0:.1f}s")
                if dist_info.is_main and (it % args.save_every == 0 or it == iters):
                    path = os.path.join(args.out_dir, f"sap_net_it{it:07d}.pt")
                    torch.save({
                        "iter": it,
                        "model": unwrap_model(net).state_dict(),
                        "perceptual_cfg": pcfg,
                        "args": vars(args),
                    }, path)
                    print(f"[perc] saved {path}")
                if it >= iters:
                    break
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
