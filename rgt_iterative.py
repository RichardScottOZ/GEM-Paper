"""
Iterative RGT estimation (Fig. C3 & Appendix C of arXiv:2507.00419v4).

Exact Fig. C3 procedure:
    Step 1: Feed GEM an initial vertically-uniform RGT scale linspace(0, 1, D)
            placed at the volume center as a pseudo-log prompt.
    Step 2: GEM produces a preliminary RGT prediction Y_1 (which typically has
            a local pinch/misalignment around the artificial linear center).
    Step 3: REPLACE the artificial initial center ramp with K new RGT scales
            (paper default K=4) sampled from Y_1 at columns that deviate most
            from the initial linear scale (excluding the center column itself).
    Step 4: Run inference again to obtain the refined RGT volume Y_2 (healing
            the center region). Repeat until convergence or `max_iters`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class RGTIterConfig:
    max_iters: int = 4
    n_new_prompts_per_iter: int = 4
    stop_delta: float = 1e-3
    value_channel: int = 0
    indicator_channel: int = 1
    dense_channel: int = 4


class IterativeRGTEstimator:
    """Wrap a trained GEM generator and run the Fig. C3 iterative RGT scheme."""

    def __init__(self, generator, prompt_channels: int, cfg: Optional[RGTIterConfig] = None):
        self.G = generator
        self.prompt_channels = prompt_channels
        self.cfg = cfg or RGTIterConfig()

    def _set_col(self, prompt: torch.Tensor, b: int, h: int, w: int, col: torch.Tensor) -> None:
        c = self.cfg
        prompt[b, c.value_channel, :, h, w] = col
        prompt[b, c.indicator_channel, :, h, w] = 1.0
        if c.dense_channel < prompt.shape[1]:
            prompt[b, c.dense_channel, :, h, w] = 1.0

    @torch.no_grad()
    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Estimate RGT volume from a seismic image.

        Args:
            image: (B, 1, D, H, W)
        Returns:
            rgt: (B, 1, D, H, W) in [0, 1]
        """
        self.G.eval()
        B, _, D, H, W = image.shape
        device = image.device

        # ---- Step 1: uniform initial prompt down the center column ----
        prompt = image.new_zeros(B, self.prompt_channels, D, H, W)
        ramp = torch.linspace(0.0, 1.0, D, device=device)
        ch, cw = H // 2, W // 2
        for b in range(B):
            self._set_col(prompt, b, ch, cw, ramp)

        used_hw = torch.zeros(B, H, W, dtype=torch.bool, device=device)
        used_hw[:, ch, cw] = True

        rgt_prev = None
        rgt = None
        linear = ramp.view(1, 1, D, 1, 1)

        for it in range(self.cfg.max_iters):
            rgt = self.G(image, prompt).clamp(0.0, 1.0)  # (B, 1, D, H, W)

            if rgt_prev is not None:
                delta = (rgt - rgt_prev).abs().mean().item()
                if delta < self.cfg.stop_delta:
                    return rgt

            if it == self.cfg.max_iters - 1:
                break

            # ---- Step 3: sample K columns with largest deviation from reference ----
            ref = linear.expand_as(rgt) if it == 0 else rgt_prev
            deviation = (rgt - ref).abs().mean(dim=2).squeeze(1)  # (B, H, W)
            dev = deviation.clone()
            dev[used_hw] = -1.0

            # Replace the artificial center linspace(0,1) prompt after Step 2 (Fig. C3)
            if it == 0:
                prompt.zero_()

            k = min(self.cfg.n_new_prompts_per_iter, max(1, H * W - 1))
            for b in range(B):
                flat = dev[b].view(-1)
                top = torch.topk(flat, k=k).indices
                hs = top // W
                ws = top % W
                for h, w in zip(hs.tolist(), ws.tolist()):
                    used_hw[b, h, w] = True
                    col = rgt[b, 0, :, h, w].detach()
                    self._set_col(prompt, b, h, w, col)

            rgt_prev = rgt

        assert rgt is not None
        return rgt
