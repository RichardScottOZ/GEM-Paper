"""
Zero-shot inference with a trained GEM model.

Usage examples:
    # Simple prompt-conditioned inference (masks / well logs / sketches):
    python scripts/inference.py \
        --ckpt ./ckpts_finetune/gem_ft_it0500000.pt \
        --image path/to/seismic.npy \
        --prompt_mode mask \
        --task rgt \
        --out ./rgt_prediction.npy

    # Iterative RGT (Fig. C3):
    python scripts/inference.py \
        --ckpt ./ckpts_finetune/gem_ft_it0500000.pt \
        --image path/to/seismic.npy \
        --task rgt --iterative \
        --out ./rgt_prediction.npy
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.prompts import PromptConfig, PromptSampler
from models.gem import GEMGenerator
from rgt_iterative import IterativeRGTEstimator, RGTIterConfig


TASK_HEADS = {
    "fault":   dict(out_channels=1, out_activation="sigmoid"),
    "channel": dict(out_channels=1, out_activation="sigmoid"),
    "karst":   dict(out_channels=1, out_activation="sigmoid"),
    "rgt":     dict(out_channels=1, out_activation="sigmoid"),
    "prop":    dict(out_channels=1, out_activation=None),
}


def build_generator(args, device):
    head = TASK_HEADS[args.task]
    G = GEMGenerator(
        image_channels=1,
        prompt_channels=args.prompt_channels,
        out_channels=head["out_channels"],
        base_width=args.base_width,
        out_activation=head["out_activation"],
    ).to(device)

    ckpt = torch.load(args.ckpt, map_location="cpu")
    state = ckpt.get("generator", ckpt)
    missing, unexpected = G.load_state_dict(state, strict=False)
    print(f"[infer] loaded {args.ckpt}  missing={len(missing)} unexpected={len(unexpected)}")
    G.eval()
    return G


def load_image(path: str) -> torch.Tensor:
    x = np.load(path)
    if x.ndim == 3:
        x = x[None, None]           # (1, 1, D, H, W)
    elif x.ndim == 4:
        x = x[None]                  # (1, C, D, H, W)
    return torch.from_numpy(x).float()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--image", required=True, help=".npy file (D, H, W)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", default="rgt",
                    choices=["fault", "channel", "karst", "rgt", "prop"])
    ap.add_argument("--prompt_mode", default="mask",
                    choices=["mask", "well_log", "sketch", "rgt_scale", "empty"])
    ap.add_argument("--label", default="", help="Optional label .npy for prompt sampling")
    ap.add_argument("--iterative", action="store_true",
                    help="Use IterativeRGTEstimator (Fig. C3)")
    ap.add_argument("--base_width", type=int, default=64)
    ap.add_argument("--prompt_channels", type=int, default=5)
    ap.add_argument("--rgt_iters", type=int, default=4)
    ap.add_argument("--rgt_topk", type=int, default=4)
    return ap.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    G = build_generator(args, device)
    image = load_image(args.image).to(device)
    print(f"[infer] image shape: {tuple(image.shape)}")

    if args.iterative and args.task == "rgt":
        est = IterativeRGTEstimator(
            G, prompt_channels=args.prompt_channels,
            cfg=RGTIterConfig(max_iters=args.rgt_iters,
                              n_new_prompts_per_iter=args.rgt_topk),
        )
        y = est(image)
    else:
        # Build prompt
        if args.prompt_mode == "empty":
            prompt = torch.zeros(image.shape[0], args.prompt_channels,
                                 *image.shape[2:], device=device)
        else:
            if args.label:
                label = load_image(args.label).to(device)
            else:
                # If no label, use the image itself as a fallback (e.g. for sketches
                # placed by hand later — here just sample from the image).
                label = image
            sampler = PromptSampler(PromptConfig(prompt_channels=args.prompt_channels))
            prompt = sampler.sample(label, mode=args.prompt_mode).to(device)

        with torch.no_grad():
            y = G(image, prompt)

    y_np = y.detach().cpu().numpy()[0, 0]
    np.save(args.out, y_np)
    print(f"[infer] saved {args.out} shape={y_np.shape} min={y_np.min():.3f} max={y_np.max():.3f}")


if __name__ == "__main__":
    main()
