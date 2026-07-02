"""
Prompt sampling (Y_part) for GEM fine-tuning.

Paper (Sec 3.4):
    "During training, a subset of the 3D label volume Y is randomly selected
     as a prompt (Y_part). This prompt can take arbitrary shapes that are
     easily interpretable or interactive for humans."

Supported prompt modes:
    1. 'mask'      : one or a few 2D-slice masks taken from Y
                     (like the user drawing a mask on an inline/crossline)
    2. 'well_log'  : one or a few vertical (D-axis) 1D traces from Y
                     (well-log-style)
    3. 'sketch'    : a thin sparse curve on a 2D slice from Y
    4. 'rgt_scale' : the RGT-specific initial-prompt of Fig. C3 —
                     a vertical 0->1 ramp aligned to the volume center
                     (used at inference for RGT).

The output Y_part has C = ``prompt_channels`` channels; one channel is
filled with the sampled values on the prompted voxels and the rest are 0.
An "indicator" channel can also be included so the network knows *where*
information was provided.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional, Tuple

import torch


@dataclass
class PromptConfig:
    prompt_channels: int = 5
    # channel layout: [value, indicator, spare0, spare1, spare2]
    value_channel: int = 0
    indicator_channel: int = 1

    # per-mode intensities
    n_slice_masks: Tuple[int, int] = (1, 3)          # min, max
    n_well_logs: Tuple[int, int] = (1, 5)
    n_sketches: Tuple[int, int] = (1, 3)
    sketch_length_frac: float = 0.4                  # relative to slice diag


class PromptSampler:
    """Build Y_part from a full label volume Y (shape (B, 1, D, H, W)).

    Every mode returns a tensor of shape (B, prompt_channels, D, H, W).
    """

    def __init__(self, cfg: Optional[PromptConfig] = None):
        self.cfg = cfg or PromptConfig()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def sample(self, y: torch.Tensor, mode: Optional[str] = None) -> torch.Tensor:
        """Sample Y_part from Y.

        Args:
            y   : (B, 1, D, H, W) ground truth label / property volume
            mode: one of {'mask','well_log','sketch','rgt_scale'} or None
                  (None = random over first three).
        """
        if mode is None:
            mode = random.choice(["mask", "well_log", "sketch"])

        if mode == "mask":
            return self._sample_masks(y)
        if mode == "well_log":
            return self._sample_well_logs(y)
        if mode == "sketch":
            return self._sample_sketches(y)
        if mode == "rgt_scale":
            return self._sample_rgt_scale(y)
        raise ValueError(f"Unknown prompt mode: {mode}")

    # ------------------------------------------------------------------ #
    # Modes
    # ------------------------------------------------------------------ #
    def _empty_prompt(self, y: torch.Tensor) -> torch.Tensor:
        B, _, D, H, W = y.shape
        return y.new_zeros(B, self.cfg.prompt_channels, D, H, W)

    def _write(self, p: torch.Tensor, mask_bool: torch.Tensor, values: torch.Tensor) -> None:
        """Fill value + indicator channels where mask_bool is True."""
        vch = self.cfg.value_channel
        ich = self.cfg.indicator_channel
        # broadcast over batch: mask_bool and values are (B, D, H, W)
        p[:, vch] = torch.where(mask_bool, values, p[:, vch])
        p[:, ich] = torch.where(mask_bool, torch.ones_like(p[:, ich]), p[:, ich])

    def _sample_masks(self, y: torch.Tensor) -> torch.Tensor:
        """Take a small number of full 2D slice masks from Y."""
        B, _, D, H, W = y.shape
        p = self._empty_prompt(y)
        y0 = y[:, 0]  # (B, D, H, W)

        for b in range(B):
            n = random.randint(*self.cfg.n_slice_masks)
            for _ in range(n):
                axis = random.choice(["D", "H", "W"])
                if axis == "D":
                    i = random.randrange(D)
                    m = torch.zeros_like(y0[b], dtype=torch.bool)
                    m[i, :, :] = True
                elif axis == "H":
                    i = random.randrange(H)
                    m = torch.zeros_like(y0[b], dtype=torch.bool)
                    m[:, i, :] = True
                else:
                    i = random.randrange(W)
                    m = torch.zeros_like(y0[b], dtype=torch.bool)
                    m[:, :, i] = True
                self._write(p[b:b + 1], m.unsqueeze(0), y0[b:b + 1])
        return p

    def _sample_well_logs(self, y: torch.Tensor) -> torch.Tensor:
        """Vertical (D-axis) 1D traces at random (H, W) positions."""
        B, _, D, H, W = y.shape
        p = self._empty_prompt(y)
        y0 = y[:, 0]  # (B, D, H, W)

        for b in range(B):
            n = random.randint(*self.cfg.n_well_logs)
            for _ in range(n):
                h = random.randrange(H)
                w = random.randrange(W)
                m = torch.zeros_like(y0[b], dtype=torch.bool)
                m[:, h, w] = True
                self._write(p[b:b + 1], m.unsqueeze(0), y0[b:b + 1])
        return p

    def _sample_sketches(self, y: torch.Tensor) -> torch.Tensor:
        """Thin sparse curve on a random 2D slice."""
        B, _, D, H, W = y.shape
        p = self._empty_prompt(y)
        y0 = y[:, 0]

        for b in range(B):
            n = random.randint(*self.cfg.n_sketches)
            for _ in range(n):
                axis = random.choice(["D", "H", "W"])
                if axis == "D":
                    slc = random.randrange(D)
                    L = int(self.cfg.sketch_length_frac * ((H * H + W * W) ** 0.5))
                    m = torch.zeros_like(y0[b], dtype=torch.bool)
                    ys = self._random_polyline((H, W), L)
                    for (h, w) in ys:
                        m[slc, h, w] = True
                elif axis == "H":
                    slc = random.randrange(H)
                    L = int(self.cfg.sketch_length_frac * ((D * D + W * W) ** 0.5))
                    m = torch.zeros_like(y0[b], dtype=torch.bool)
                    ys = self._random_polyline((D, W), L)
                    for (d, w) in ys:
                        m[d, slc, w] = True
                else:
                    slc = random.randrange(W)
                    L = int(self.cfg.sketch_length_frac * ((D * D + H * H) ** 0.5))
                    m = torch.zeros_like(y0[b], dtype=torch.bool)
                    ys = self._random_polyline((D, H), L)
                    for (d, h) in ys:
                        m[d, h, slc] = True
                self._write(p[b:b + 1], m.unsqueeze(0), y0[b:b + 1])
        return p

    def _sample_rgt_scale(self, y: torch.Tensor) -> torch.Tensor:
        """Initial RGT prompt (Fig. C3): uniform 0..1 ramp on a vertical pseudo-log
        placed at the volume center. Ignores y."""
        B, _, D, H, W = y.shape
        p = self._empty_prompt(y)
        ramp = torch.linspace(0.0, 1.0, D, device=y.device)  # (D,)
        vch, ich = self.cfg.value_channel, self.cfg.indicator_channel
        p[:, vch, :, H // 2, W // 2] = ramp
        p[:, ich, :, H // 2, W // 2] = 1.0
        return p

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _random_polyline(shape: Tuple[int, int], length: int, n_pts: int = 4):
        """Return a list of (row, col) integer pixels along a random polyline."""
        H, W = shape
        pts = [(random.randrange(H), random.randrange(W)) for _ in range(n_pts)]
        line = []
        for (a, b) in zip(pts[:-1], pts[1:]):
            # Bresenham-style linear interp
            r0, c0 = a
            r1, c1 = b
            steps = max(abs(r1 - r0), abs(c1 - c0), 1)
            for t in range(steps + 1):
                r = int(round(r0 + (r1 - r0) * t / steps))
                c = int(round(c0 + (c1 - c0) * t / steps))
                if 0 <= r < H and 0 <= c < W:
                    line.append((r, c))
        # truncate
        return line[:length] if length > 0 else line
