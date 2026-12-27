"""
Stage 2: Train the Structure-Aware Perceptual Network (SAP-Net, Sec. 3.3).

Paper (Sec. 3.3 & Fig. 1b):
    - Identical architecture to GEM (Fig. E7), with base width c = 24 (base)
      or c = 16 (light).
    - Trained on synthetic data with inputs sampled from {seismic, property, RGT}
      volumes so the frozen SAP-Net transfers seamlessly to dense generator
      outputs (RGT / property) inside L_SAP (Eq. 5).
    - Output: 4-class segmentation {0: bg, 1: fault, 2: channel, 3: karst}.
    - Loss: Eq. (2) Dice + CE.
    - Optimizer: AdamW lr=1e-3, betas=(0.9, 0.999), 300k iters, batch 96 (base).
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

from configs.loader import load_config
from data.synthetic import SyntheticGEMDataset
from losses import DiceCELoss3D
from models.perceptual import SAP_PRESETS, StructureAwarePerceptualNet


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="Path to YAML config (e.g. configs/gem_light.yaml)")
    ap.add_argument("--preset", default="base", choices=["light", "base"])
    ap.add_argument("--out_dir", default="./ckpts_perceptual")
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--num_classes", type=int, default=None)
    ap.add_argument("--shape", type=int, nargs=3, default=None)
    ap.add_argument("--checkpoint", action="store_true")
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
    cfg = load_config(args.config, args.preset)
    pcfg = dict(cfg.get("perceptual", {}))

    iters = args.iters if args.iters is not None else pcfg.get("iterations", 300_000)
    batch = args.batch if args.batch is not None else pcfg.get("batch_size", 96)
    lr = args.lr if args.lr is not None else pcfg.get("lr", 1e-3)
    betas = tuple(pcfg.get("betas", [0.9, 0.999]))
    num_classes = args.num_classes if args.num_classes is not None else pcfg.get("num_classes", 4)
    shape = tuple(args.shape) if args.shape is not None else tuple(pcfg.get("input_size", [128, 160, 160]))
    use_ckpt = bool(args.checkpoint or pcfg.get("use_checkpoint", False))
    num_workers = args.num_workers

    pcfg["num_classes"] = num_classes
    pcfg["use_checkpoint"] = use_ckpt
    if args.smoke:
        pcfg.update(SAP_PRESETS["tiny"])
        pcfg["preset"] = "tiny"
        iters, batch, shape, num_workers = 3, 1, (32, 32, 32), 0
        args.log_every = 1

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    net = StructureAwarePerceptualNet.from_config({"perceptual": pcfg}).to(device)
    loss_fn = DiceCELoss3D(num_classes=num_classes).to(device)
    print(f"[perc] preset={pcfg.get('preset')} params={net.count_parameters()/1e6:.2f}M "
          f"classes={num_classes} shape={shape} batch={batch} device={device}")

    ds = SyntheticGEMDataset(
        n_samples=max(iters * batch, 1024),
        task="rgt",
        shape=shape,
        return_struct_label=True,
        num_struct_classes=num_classes,
    )
    dl = DataLoader(ds, batch_size=batch, shuffle=True,
                    num_workers=num_workers, drop_last=True,
                    pin_memory=(device.type == "cuda"))

    opt = optim.AdamW(net.parameters(), lr=lr, betas=betas)
    net.train()

    it, t0 = 0, time.time()
    while it < iters:
        for batch_data in dl:
            x = sample_sap_input(batch_data, device)
            s = batch_data["struct_label"].to(device, non_blocking=True)

            logits = net(x)
            loss = loss_fn(logits, s)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            it += 1
            if it % args.log_every == 0:
                print(f"[perc] it={it}/{iters} loss={loss.item():.4f} time={time.time() - t0:.1f}s")
            if it % args.save_every == 0 or it == iters:
                path = os.path.join(args.out_dir, f"sap_net_it{it:07d}.pt")
                torch.save({
                    "iter": it,
                    "model": net.state_dict(),
                    "perceptual_cfg": pcfg,
                    "args": vars(args),
                }, path)
                print(f"[perc] saved {path}")
            if it >= iters:
                break


if __name__ == "__main__":
    main()
