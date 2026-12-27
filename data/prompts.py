"""
Unified multi-task & instance-aware prompt sampling (Y_part) for GEM-3D.

Paper (Sec. 2.1, 2.3, 2.4, 3.4, Fig. 1a, Fig. C3):
    "During training, a subset of the 3D label volume Y is randomly selected
     as a prompt (Y_part). This prompt can take arbitrary shapes that are
     easily interpretable or interactive for humans."

5-Channel Prompt Representation (prompt_channels = 5):
    ch 0 : value       — prompted ground-truth value (0/1 for masks, [0,1] for dense)
    ch 1 : indicator   — 1.0 wherever any prompt was supplied, 0.0 elsewhere
    ch 2 : pos_mask    — 1.0 on positive foreground instance prompts (sparse tasks)
    ch 3 : neg_mask    — 1.0 on negative/background correction prompts (sparse tasks)
    ch 4 : dense_flag  — 1.0 on continuous dense prompts (well logs, RGT scales),
                         disambiguating continuous completion vs binary segmentation

Supported prompt modes:
    1. 'instance_sketch' / 'sketch' : 1–3 sparse foreground strokes sampled directly
       on 2D slices that intersect the target instance (+ optional background clicks).
    2. 'instance_mask'   / 'mask'   : 1–3 2D slice masks intersecting the target.
    3. 'well_log'                   : 1–5 vertical (D-axis) 1D traces from Y.
    4. 'rgt_scale'                  : Fig. C3 center vertical linspace(0, 1, D) ramp.

Use `sample_for_batch(y, tasks)` during unified multi-task training so each item in
a mixed batch receives a task-appropriate interactive prompt.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch


DENSE_TASKS = ("rgt", "prop")


@dataclass
class PromptConfig:
    prompt_channels: int = 5
    # Channel layout: [value, indicator, pos_mask, neg_mask, dense_flag]
    value_channel: int = 0
    indicator_channel: int = 1
    pos_channel: int = 2
    neg_channel: int = 3
    dense_channel: int = 4

    # Per-mode prompt density
    n_slice_masks: Tuple[int, int] = (1, 3)
    n_well_logs: Tuple[int, int] = (1, 5)
    n_sketches: Tuple[int, int] = (1, 3)
    n_neg_points: Tuple[int, int] = (0, 6)
    sketch_points_per_slice: Tuple[int, int] = (8, 32)
    sketch_length_frac: float = 0.4


class PromptSampler:
    """Build Y_part from target label / property volume Y of shape (B, 1, D, H, W)."""

    def __init__(self, cfg: Optional[PromptConfig] = None):
        self.cfg = cfg or PromptConfig()

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def sample(
        self,
        y: torch.Tensor,
        mode: Optional[str] = None,
        is_dense: bool = False,
    ) -> torch.Tensor:
        """Sample Y_part for all items in batch `y` using a single mode."""
        if mode is None:
            mode = (
                random.choice(["well_log", "well_log", "mask"])
                if is_dense
                else random.choice(["instance_sketch", "instance_mask"])
            )

        if mode in ("mask", "instance_mask"):
            return self._sample_masks(y, is_dense=is_dense, prefer_foreground=(not is_dense))
        if mode == "well_log":
            return self._sample_well_logs(y, is_dense=True)
        if mode in ("sketch", "instance_sketch"):
            return self._sample_instance_sketches(y, is_dense=is_dense)
        if mode == "rgt_scale":
            return self._sample_rgt_scale(y)
        raise ValueError(f"Unknown prompt mode: {mode}")

    def sample_for_batch(
        self,
        y: torch.Tensor,
        tasks: Sequence[str],
    ) -> torch.Tensor:
        """Sample task-matched prompts independently for each item in a mixed batch."""
        B = y.shape[0]
        assert len(tasks) == B
        prompts = []
        for b in range(B):
            t = tasks[b]
            yb = y[b : b + 1]
            if t in ("fault", "horizon"):
                mode = random.choice(["instance_sketch", "instance_sketch", "instance_mask"])
                pb = self.sample(yb, mode=mode, is_dense=False)
            elif t in ("channel", "karst"):
                mode = random.choice(["instance_mask", "instance_sketch"])
                pb = self.sample(yb, mode=mode, is_dense=False)
            elif t == "rgt":
                mode = "well_log" if random.random() < 0.80 else "mask"
                pb = self.sample(yb, mode=mode, is_dense=True)
            elif t == "prop":
                mode = "well_log" if random.random() < 0.85 else "mask"
                pb = self.sample(yb, mode=mode, is_dense=True)
            else:
                pb = self.sample(yb, mode=None, is_dense=(t in DENSE_TASKS))
            prompts.append(pb)
        return torch.cat(prompts, dim=0)

    # ------------------------------------------------------------------ #
    # Channel writers
    # ------------------------------------------------------------------ #
    def _empty_prompt(self, y: torch.Tensor) -> torch.Tensor:
        B, _, D, H, W = y.shape
        return y.new_zeros(B, self.cfg.prompt_channels, D, H, W)

    def _write(
        self,
        p: torch.Tensor,
        mask_bool: torch.Tensor,
        values: torch.Tensor,
        is_dense: bool = False,
    ) -> None:
        """Populate value, indicator, and task-disambiguation channels where mask_bool is True."""
        c = self.cfg
        nch = p.shape[1]
        ones = torch.ones_like(p[:, c.indicator_channel])

        p[:, c.value_channel] = torch.where(mask_bool, values, p[:, c.value_channel])
        p[:, c.indicator_channel] = torch.where(mask_bool, ones, p[:, c.indicator_channel])

        if is_dense:
            if c.dense_channel < nch:
                p[:, c.dense_channel] = torch.where(mask_bool, ones, p[:, c.dense_channel])
        else:
            pos = mask_bool & (values > 0.5)
            neg = mask_bool & (values <= 0.5)
            if c.pos_channel < nch:
                p[:, c.pos_channel] = torch.where(pos, ones, p[:, c.pos_channel])
            if c.neg_channel < nch:
                p[:, c.neg_channel] = torch.where(neg, ones, p[:, c.neg_channel])

    # ------------------------------------------------------------------ #
    # Sampling modes
    # ------------------------------------------------------------------ #
    @staticmethod
    def _pick_slice_index(y_vol: torch.Tensor, axis: str, prefer_foreground: bool) -> int:
        D, H, W = y_vol.shape
        dim_map = {"D": (0, (1, 2), D), "H": (1, (0, 2), H), "W": (2, (0, 1), W)}
        _, reduce_dims, size = dim_map[axis]
        if prefer_foreground:
            fg_counts = (y_vol > 0.5).sum(dim=reduce_dims)
            valid = torch.nonzero(fg_counts > 0, as_tuple=False).view(-1)
            if valid.numel() > 0:
                return int(valid[random.randrange(valid.numel())].item())
        return random.randrange(size)

    def _sample_masks(
        self,
        y: torch.Tensor,
        is_dense: bool = False,
        prefer_foreground: bool = True,
    ) -> torch.Tensor:
        """Sample 1–3 orthogonal 2D slice masks (preferring slices intersecting target)."""
        B, _, D, H, W = y.shape
        p = self._empty_prompt(y)
        y0 = y[:, 0]

        for b in range(B):
            n = random.randint(*self.cfg.n_slice_masks)
            for _ in range(n):
                axis = random.choice(("D", "H", "W"))
                idx = self._pick_slice_index(y0[b], axis, prefer_foreground)
                m = torch.zeros_like(y0[b], dtype=torch.bool)
                if axis == "D":
                    m[idx, :, :] = True
                elif axis == "H":
                    m[:, idx, :] = True
                else:
                    m[:, :, idx] = True
                self._write(p[b : b + 1], m.unsqueeze(0), y0[b : b + 1], is_dense=is_dense)
        return p

    def _sample_well_logs(self, y: torch.Tensor, is_dense: bool = True) -> torch.Tensor:
        """Sample 1–5 vertical (D-axis) 1D traces at random (H, W) positions."""
        B, _, D, H, W = y.shape
        p = self._empty_prompt(y)
        y0 = y[:, 0]

        for b in range(B):
            n = random.randint(*self.cfg.n_well_logs)
            for _ in range(n):
                h = random.randrange(H)
                w = random.randrange(W)
                m = torch.zeros_like(y0[b], dtype=torch.bool)
                m[:, h, w] = True
                self._write(p[b : b + 1], m.unsqueeze(0), y0[b : b + 1], is_dense=is_dense)
        return p

    def _sample_instance_sketches(self, y: torch.Tensor, is_dense: bool = False) -> torch.Tensor:
        """Sample sparse human-like foreground strokes directly on the target instance
        on 1–3 intersecting 2D slices, plus optional negative background clicks."""
        B, _, D, H, W = y.shape
        p = self._empty_prompt(y)
        y0 = y[:, 0]

        for b in range(B):
            n = random.randint(*self.cfg.n_sketches)
            m = torch.zeros_like(y0[b], dtype=torch.bool)

            for _ in range(n):
                axis = random.choice(("D", "H", "W"))
                slc = self._pick_slice_index(y0[b], axis, prefer_foreground=(not is_dense))
                if axis == "D":
                    slc2d = y0[b, slc, :, :]
                elif axis == "H":
                    slc2d = y0[b, :, slc, :]
                else:
                    slc2d = y0[b, :, :, slc]

                fg = torch.nonzero(slc2d > 0.5, as_tuple=False) if not is_dense else torch.empty(0, 2)
                if fg.numel() > 0:
                    # Pick a contiguous subset of foreground pixels along the instance trace
                    k_pts = min(fg.shape[0], random.randint(*self.cfg.sketch_points_per_slice))
                    # Sort along one coordinate to form a coherent stroke segment
                    sort_col = random.choice((0, 1))
                    order = torch.argsort(fg[:, sort_col])
                    fg_sorted = fg[order]
                    start = random.randint(0, max(0, fg_sorted.shape[0] - k_pts))
                    stroke = fg_sorted[start : start + k_pts]
                    r_idx, c_idx = stroke[:, 0], stroke[:, 1]
                    if axis == "D":
                        m[slc, r_idx, c_idx] = True
                    elif axis == "H":
                        m[r_idx, slc, c_idx] = True
                    else:
                        m[r_idx, c_idx, slc] = True
                else:
                    # Fallback random polyline (e.g., dense target or empty target)
                    h2, w2 = slc2d.shape
                    L = max(4, int(self.cfg.sketch_length_frac * ((h2 * h2 + w2 * w2) ** 0.5)))
                    for r, c in self._random_polyline((h2, w2), L):
                        if axis == "D":
                            m[slc, r, c] = True
                        elif axis == "H":
                            m[r, slc, c] = True
                        else:
                            m[r, c, slc] = True

            # Optional negative background correction clicks (Sec. 2.1 interactive refinement)
            if not is_dense:
                n_neg = random.randint(*self.cfg.n_neg_points)
                if n_neg > 0:
                    bg = torch.nonzero((y0[b] <= 0.5) & (~m), as_tuple=False)
                    if bg.numel() > 0:
                        sel = torch.randint(0, bg.shape[0], (min(n_neg, bg.shape[0]),), device=y.device)
                        pts = bg[sel]
                        m[pts[:, 0], pts[:, 1], pts[:, 2]] = True

            self._write(p[b : b + 1], m.unsqueeze(0), y0[b : b + 1], is_dense=is_dense)
        return p

    def _sample_rgt_scale(self, y: torch.Tensor) -> torch.Tensor:
        """Initial RGT prompt (Fig. C3): uniform 0..1 ramp down the volume center."""
        B, _, D, H, W = y.shape
        p = self._empty_prompt(y)
        ramp = torch.linspace(0.0, 1.0, D, device=y.device)
        c = self.cfg
        p[:, c.value_channel, :, H // 2, W // 2] = ramp
        p[:, c.indicator_channel, :, H // 2, W // 2] = 1.0
        if c.dense_channel < p.shape[1]:
            p[:, c.dense_channel, :, H // 2, W // 2] = 1.0
        return p

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _random_polyline(shape: Tuple[int, int], length: int, n_pts: int = 4):
        H, W = shape
        pts = [(random.randrange(H), random.randrange(W)) for _ in range(n_pts)]
        line = []
        for a, b in zip(pts[:-1], pts[1:]):
            r0, c0 = a
            r1, c1 = b
            steps = max(abs(r1 - r0), abs(c1 - c0), 1)
            for t in range(steps + 1):
                r = int(round(r0 + (r1 - r0) * t / steps))
                c = int(round(c0 + (c1 - c0) * t / steps))
                if 0 <= r < H and 0 <= c < W:
                    line.append((r, c))
        return line[:length] if length > 0 else line
