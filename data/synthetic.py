"""
Synthetic dataset stub for GEM finetuning (Fig. B2).

The paper generates 1000 synthetic 512^3 volumes with jointly-aligned
labels for property, RGT, horizons, faults, and geobodies via forward
modeling. Reproducing that geoscientific forward-modeling pipeline is
out of scope for this repo, so this module provides:

  1. A ``SyntheticGEMDataset`` PyTorch Dataset that returns a *dictionary*
     of tensors with the same keys and shapes GEM expects:

         {
            "image"       : (1, D, H, W)  seismic
            "y"           : (C, D, H, W)  task-specific target
            "task"        : str           one of {'fault','channel','karst','rgt','prop'}
            "struct_label": (D, H, W)     int64 class map for SAP (3 classes)
         }

  2. A ``ProceduralSyntheticVolume`` generator that produces plausible-shaped
     placeholder volumes (dipping layers + a few random faults + a channel +
     a karst blob) using pure numpy. It is NOT a scientific forward model —
     it just lets the training loop actually run for unit tests / smoke tests.

  Plug in your real Wu-et-al / CIGChannel / KarstSeg loaders here.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


# --------------------------------------------------------------------------- #
# Procedural placeholder volume
# --------------------------------------------------------------------------- #
@dataclass
class ProceduralConfig:
    shape: Tuple[int, int, int] = (128, 160, 160)  # (D, H, W)
    n_faults: int = 3
    dip_amp: float = 6.0
    n_channels: int = 1
    n_karst: int = 1
    noise: float = 0.05


class ProceduralSyntheticVolume:
    """Numpy generator producing (image, rgt, prop, fault, channel, karst)."""

    def __init__(self, cfg: Optional[ProceduralConfig] = None, seed: Optional[int] = None):
        self.cfg = cfg or ProceduralConfig()
        self.rng = np.random.default_rng(seed)

    def _layered_rgt(self) -> np.ndarray:
        D, H, W = self.cfg.shape
        # Base linear RGT along depth
        z = np.linspace(0.0, 1.0, D)[:, None, None]
        # Add smooth 2D undulations (folding) in (H, W)
        yy = np.linspace(0, 2 * math.pi, H)[None, :, None]
        xx = np.linspace(0, 2 * math.pi, W)[None, None, :]
        fold = (
            0.02 * np.sin(2 * yy) * np.cos(3 * xx)
            + 0.015 * np.sin(3 * yy + 1.0) * np.cos(2 * xx + 0.5)
        )
        rgt = np.clip(z + fold, 0.0, 1.0)
        rgt = np.broadcast_to(rgt, self.cfg.shape).copy()
        return rgt.astype(np.float32)

    def _apply_faults(self, rgt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        D, H, W = self.cfg.shape
        fault_mask = np.zeros(self.cfg.shape, dtype=np.uint8)
        for _ in range(self.cfg.n_faults):
            # A random near-vertical plane in (H, W) with dip along D
            h0 = self.rng.integers(H // 4, 3 * H // 4)
            w0 = self.rng.integers(W // 4, 3 * W // 4)
            nh, nw = self.rng.normal(size=2)
            n = math.hypot(nh, nw) + 1e-6
            nh, nw = nh / n, nw / n
            throw = float(self.rng.uniform(0.02, 0.08))  # RGT jump
            width = 1
            for d in range(D):
                # plane offset in (H, W)
                Hh, Ww = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
                sd = nh * (Hh - h0) + nw * (Ww - w0)
                side = sd > 0
                rgt[d] += throw * side
                fault_mask[d, (np.abs(sd) < width)] = 1
        rgt = np.clip(rgt, 0.0, 1.0)
        return rgt, fault_mask

    def _channel_geobody(self) -> np.ndarray:
        D, H, W = self.cfg.shape
        m = np.zeros(self.cfg.shape, dtype=np.uint8)
        for _ in range(self.cfg.n_channels):
            d0 = self.rng.integers(D // 4, 3 * D // 4)
            xs = np.arange(W)
            hs = (H / 2 + 12 * np.sin(2 * math.pi * xs / max(1, W // 3))
                  + self.rng.integers(-8, 8)).astype(int)
            hs = np.clip(hs, 2, H - 3)
            for w, h in zip(xs, hs):
                for dh in (-1, 0, 1):
                    for dd in (-1, 0, 1):
                        m[np.clip(d0 + dd, 0, D - 1), h + dh, w] = 1
        return m

    def _karst_geobody(self) -> np.ndarray:
        D, H, W = self.cfg.shape
        m = np.zeros(self.cfg.shape, dtype=np.uint8)
        for _ in range(self.cfg.n_karst):
            r = self.rng.integers(4, 8)
            cd = self.rng.integers(r, D - r)
            ch = self.rng.integers(r, H - r)
            cw = self.rng.integers(r, W - r)
            zz, yy, xx = np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing="ij")
            ball = ((zz - cd) ** 2 + (yy - ch) ** 2 + (xx - cw) ** 2) < r ** 2
            m[ball] = 1
        return m

    def _property(self, rgt: np.ndarray) -> np.ndarray:
        # A monotonic-ish mapping from RGT to a "property" (like impedance)
        # with small stochastic layer contrast.
        base = 0.4 + 0.6 * rgt
        layers = 0.05 * np.sin(20 * math.pi * rgt)
        return (base + layers).astype(np.float32)

    def _seismic_from_property(self, prop: np.ndarray) -> np.ndarray:
        # Trivial "reflectivity" model: vertical finite-difference of property,
        # then a Ricker-like 1D smoothing along D. Adds noise.
        D = prop.shape[0]
        refl = np.zeros_like(prop)
        refl[1:] = prop[1:] - prop[:-1]
        # 1D Ricker-ish kernel
        t = np.arange(-8, 9)
        wavelet = (1 - 2 * (math.pi * 0.15 * t) ** 2) * np.exp(-(math.pi * 0.15 * t) ** 2)
        wavelet = wavelet / np.abs(wavelet).sum()
        # Convolve along D
        pad = len(wavelet) // 2
        padded = np.pad(refl, ((pad, pad), (0, 0), (0, 0)), mode="edge")
        conv = np.zeros_like(refl)
        for k, w in enumerate(wavelet):
            conv += w * padded[k:k + D]
        conv = conv + self.cfg.noise * self.rng.standard_normal(conv.shape).astype(np.float32)
        # Normalize to ~[-1, 1]
        m = np.abs(conv).max() + 1e-6
        return (conv / m).astype(np.float32)

    def sample(self) -> Dict[str, np.ndarray]:
        rgt = self._layered_rgt()
        rgt, fault_mask = self._apply_faults(rgt)
        channel = self._channel_geobody()
        karst = self._karst_geobody()
        prop = self._property(rgt)
        seismic = self._seismic_from_property(prop)

        # Structural class map (background=0 dominates; overlap prio: fault>channel>karst)
        struct = np.zeros(self.cfg.shape, dtype=np.int64)
        struct[karst > 0] = 3         # karst -> class 3? map to {0,1,2} for 3-class task
        struct[channel > 0] = 2
        struct[fault_mask > 0] = 1
        # Squeeze to 3 classes: {0=bg, 1=fault, 2=channel, 3=karst} -> already ok
        # For a 3-class SAP-Net we map to {0=bg, 1=fault, 2=geobody(chan|karst)}
        # We keep 4-way here and let the training script decide.
        return {
            "seismic": seismic,
            "rgt": rgt,
            "prop": prop,
            "fault": fault_mask,
            "channel": channel,
            "karst": karst,
            "struct4": struct,
        }


# --------------------------------------------------------------------------- #
# Torch Dataset wrapper
# --------------------------------------------------------------------------- #
class SyntheticGEMDataset(Dataset):
    """A tiny in-memory dataset built from ProceduralSyntheticVolume.

    Args:
        n_samples: number of samples per epoch (they are re-generated each get).
        task: which target is returned in "y":
              - 'fault', 'channel', 'karst'  -> sparse mask (out_activation='sigmoid')
              - 'rgt'                        -> dense scalar in [0,1]
              - 'prop'                       -> dense scalar
        return_struct_label: whether to include the 3-class SAP label for L_SAP.
    """

    TASKS = ("fault", "channel", "karst", "rgt", "prop")

    def __init__(self, n_samples: int = 32, task: str = "rgt",
                 shape=(128, 160, 160), return_struct_label: bool = True,
                 seed: Optional[int] = None):
        assert task in self.TASKS
        self.n = n_samples
        self.task = task
        self.gen = ProceduralSyntheticVolume(ProceduralConfig(shape=shape), seed=seed)
        self.return_struct = return_struct_label

    def __len__(self):
        return self.n

    def _to_3class(self, struct4: np.ndarray) -> np.ndarray:
        """Collapse {0=bg,1=fault,2=channel,3=karst} -> {0,1,2}."""
        out = struct4.copy()
        out[out == 3] = 2   # karst -> geobody class
        # class layout for SAP-Net: {0=background, 1=fault, 2=geobody}
        return out

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self.gen.sample()
        x = torch.from_numpy(s["seismic"]).unsqueeze(0)  # (1, D, H, W)
        y_map = {
            "fault":   torch.from_numpy(s["fault"]).unsqueeze(0).float(),
            "channel": torch.from_numpy(s["channel"]).unsqueeze(0).float(),
            "karst":   torch.from_numpy(s["karst"]).unsqueeze(0).float(),
            "rgt":     torch.from_numpy(s["rgt"]).unsqueeze(0).float(),
            "prop":    torch.from_numpy(s["prop"]).unsqueeze(0).float(),
        }
        out = {"image": x, "y": y_map[self.task], "task": self.task}
        if self.return_struct:
            out["struct_label"] = torch.from_numpy(self._to_3class(s["struct4"]))
        return out
