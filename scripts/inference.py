"""
Zero-shot inference with a trained GEM model (`light` or `base`, unified or single-task).

Automatically reads `model_cfg` (including preset and `out_activation`) from saved
checkpoints, supports AMP (`--amp fp16|bf16|none`, matching Paper App. F float16
inference), and works on arbitrary 3D volume shapes.

Usage examples:
    # Unified model — iterative RGT (Fig. C3) at float16:
    python scripts/inference.py \
        --ckpt ./ckpts_finetune/gem_ft_it0100000.pt \
        --image path/to/seismic.npy \
        --task rgt --iterative --amp fp16 \
        --out ./rgt_prediction.npy

    # Unified model — zero-shot instance segmentation from sparse sketch prompt:
    python scripts/inference.py \
        --ckpt ./ckpts_finetune/gem_ft_it0100000.pt \
        --image path/to/seismic.npy \
        --label path/to/instance_label.npy \
        --task fault --prompt_mode instance_sketch \
        --out ./fault_instance.npy
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from configs.loader import load_config
from data.prompts import PromptConfig, PromptSampler
from models.gem import GEMGenerator
from rgt_iterative import IterativeRGTEstimator, RGTIterConfig
from utils.distributed import amp_autocast


DENSE_TASKS = ("rgt", "prop")


def build_generator(args, device):
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state = ckpt.get("generator", ckpt)

    if args.config is not None or args.preset is not None:
        cfg = load_config(args.config, args.preset)
        mcfg = dict(cfg.get("model", {}))
        if isinstance(ckpt, dict) and "model_cfg" in ckpt and "out_activation" in ckpt["model_cfg"]:
            mcfg["out_activation"] = ckpt["model_cfg"]["out_activation"]
    elif isinstance(ckpt, dict) and "model_cfg" in ckpt:
        mcfg = dict(ckpt["model_cfg"])
    else:
        cfg = load_config(None, "base")
        mcfg = dict(cfg.get("model", {}))

    prompt_channels = args.prompt_channels if args.prompt_channels is not None else mcfg.get("prompt_channels", 5)
    # Respect checkpoint out_activation (None for unified/prop models, sigmoid for legacy single-task)
    out_act = mcfg.get("out_activation", None)

    G = GEMGenerator.from_config(
        {"model": mcfg},
        image_channels=1,
        prompt_channels=prompt_channels,
        out_channels=1,
        out_activation=out_act,
    ).to(device)

    missing, unexpected = G.load_state_dict(state, strict=False)
    print(f"[infer] loaded {args.ckpt} preset={mcfg.get('preset')} out_act={out_act} "
          f"params={G.count_parameters()/1e6:.2f}M missing={len(missing)} unexpected={len(unexpected)}")
    G.eval()
    return G, prompt_channels


def load_image(path: str) -> torch.Tensor:
    x = np.load(path)
    if x.ndim == 3:
        x = x[None, None]
    elif x.ndim == 4:
        x = x[None]
    return torch.from_numpy(x).float()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True, help=".npy file (D, H, W)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None, help="Optional YAML config override")
    ap.add_argument("--preset", default=None, choices=["light", "base"],
                    help="Optional preset override (auto-detected from checkpoint if omitted)")
    ap.add_argument("--task", default="rgt",
                    choices=["mixed", "fault", "horizon", "channel", "karst", "rgt", "prop"])
    ap.add_argument("--prompt_mode", default="instance_sketch",
                    choices=["instance_sketch", "instance_mask", "mask", "well_log", "sketch", "rgt_scale", "empty"])
    ap.add_argument("--label", default="", help="Optional label/well-log .npy for prompt sampling")
    ap.add_argument("--iterative", action="store_true",
                    help="Use IterativeRGTEstimator (Fig. C3)")
    ap.add_argument("--amp", default="none", choices=["none", "fp16", "bf16"],
                    help="Inference precision (paper uses fp16 for ~30GB on 512x512x128)")
    ap.add_argument("--prompt_channels", type=int, default=None)
    ap.add_argument("--rgt_iters", type=int, default=4)
    ap.add_argument("--rgt_topk", type=int, default=4)
    return ap.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    G, prompt_channels = build_generator(args, device)
    image = load_image(args.image).to(device)
    print(f"[infer] image shape: {tuple(image.shape)} amp={args.amp} device={device}")

    with amp_autocast(args.amp, device):
        if args.iterative and args.task == "rgt":
            est = IterativeRGTEstimator(
                G,
                prompt_channels=prompt_channels,
                cfg=RGTIterConfig(max_iters=args.rgt_iters, n_new_prompts_per_iter=args.rgt_topk),
            )
            y = est(image)
        else:
            if args.prompt_mode == "empty":
                prompt = torch.zeros(image.shape[0], prompt_channels, *image.shape[2:], device=device)
            else:
                label = load_image(args.label).to(device) if args.label else image
                sampler = PromptSampler(PromptConfig(prompt_channels=prompt_channels))
                is_dense = args.task in DENSE_TASKS or args.prompt_mode in ("well_log", "rgt_scale")
                prompt = sampler.sample(label, mode=args.prompt_mode, is_dense=is_dense).to(device)

            with torch.no_grad():
                y = G(image, prompt)

    y = y.float()
    if args.task in ("fault", "horizon", "channel", "karst", "rgt"):
        y = y.clamp(0.0, 1.0)

    y_np = y.detach().cpu().numpy()[0, 0]
    np.save(args.out, y_np)
    print(f"[infer] saved {args.out} shape={y_np.shape} min={y_np.min():.3f} max={y_np.max():.3f}")


if __name__ == "__main__":
    main()
