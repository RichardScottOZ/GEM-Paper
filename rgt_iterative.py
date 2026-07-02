"""
Iterative RGT estimation (Fig. C3 of the paper).

Procedure (from Appendix C):
    Step 1: Feed GEM an initial vertically-uniform RGT scale [0..1] placed
            at the volume center as a pseudo-log prompt.
    Step 2: GEM produces a preliminary RGT prediction Y1.
    Step 3: Pick K new prompt columns (default K=4) at positions where the
            predicted RGT deviates most from the initial linear scale
            (or the running estimate) and re-inject them as prompts.
    Step 4: Run inference again. Repeat until the deviation stabilizes or
            a max iteration budget is reached.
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


class IterativeRGTEstimator:
    """Wrap a trained GEM generator and run the iterative RGT scheme.

    Args:
        generator: a trained GEMGenerator whose head produces (B, 1, D, H, W)
                   RGT values in [0, 1].
        prompt_channels: must match generator.prompt_channels.
    """

    def __init__(self, generator, prompt_channels: int, cfg: Optional[RGTIterConfig] = None):
        self.G = generator
        self.prompt_channels = prompt_channels
        self.cfg = cfg or RGTIterConfig()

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
        prompt[:, self.cfg.value_channel, :, H // 2, W // 2] = ramp
        prompt[:, self.cfg.indicator_channel, :, H // 2, W // 2] = 1.0

        # Track "user-supplied" prompt positions (b, d, h, w) so we don't overwrite them.
        used = torch.zeros(B, D, H, W, dtype=torch.bool, device=device)
        used[:, :, H // 2, W // 2] = True

        rgt_prev = None
        for it in range(self.cfg.max_iters):
            rgt = self.G(image, prompt)                                  # (B, 1, D, H, W)
            rgt = rgt.clamp(0.0, 1.0)

            if rgt_prev is not None:
                delta = (rgt - rgt_prev).abs().mean().item()
                if delta < self.cfg.stop_delta:
                    return rgt

            # ---- Step 3: add K new prompt columns where |rgt - linear| is highest ----
            linear = ramp.view(1, 1, D, 1, 1).expand_as(rgt)
            deviation = (rgt - linear).abs().mean(dim=2, keepdim=False)  # (B, 1, H, W)

            # Zero out already-used columns
            dev = deviation.squeeze(1).clone()
            dev[used.any(dim=1)] = -1.0

            k = self.cfg.n_new_prompts_per_iter
            for b in range(B):
                flat = dev[b].view(-1)
                top = torch.topk(flat, k=k).indices
                hs = top // W
                ws = top % W
                for h, w in zip(hs.tolist(), ws.tolist()):
                    used[b, :, h, w] = True
                    # Use the *predicted* values along this column as the new prompt
                    col = rgt[b, 0, :, h, w].detach()
                    prompt[b, self.cfg.value_channel, :, h, w] = col
                    prompt[b, self.cfg.indicator_channel, :, h, w] = 1.0

            rgt_prev = rgt

        return rgt
