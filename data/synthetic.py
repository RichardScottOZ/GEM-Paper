"""
Synthetic dataset stub for GEM finetuning & SAP-Net training (Fig. B2).

The paper generates 1000 synthetic 512^3 volumes with jointly-aligned
labels for property, RGT, horizons, faults, and geobodies via forward
modeling. This module provides:

  1. `SyntheticGEMDataset` returning:
         {
            "image"       : (1, D, H, W)  seismic
            "rgt"         : (1, D, H, W)  relative geological time in [0, 1]
            "prop"        : (1, D, H, W)  physical property (impedance-like)
            "y"           : (1, D, H, W)  task-specific target
            "task"        : str           one of {'fault','channel','karst','rgt','prop'}
            "struct_label": (D, H, W)     int64 class map ({0:bg, 1:fault, 2:channel, 3:karst})
         }

  2. `ProceduralSyntheticVolume`: fast vectorized numpy placeholder generator
     with worker-safe per-process RNG seeding so DataLoader(num_workers > 0)
     never generates duplicate volumes across workers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info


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
    """Vectorized numpy generator producing (seismic, rgt, prop, fault, channel, karst)."""

    def __init__(self, cfg: Optional[ProceduralConfig] = None, seed: Optional[int] = None):
        self.cfg = cfg or ProceduralConfig()
        self.rng = np.random.default_rng(seed)

    def _layered_rgt(self) -> np.ndarray:
        D, H, W = self.cfg.shape
        z = np.linspace(0.0, 1.0, D, dtype=np.float32)[:, None, None]
        yy = np.linspace(0, 2 * math.pi, H, dtype=np.float32)[None, :, None]
        xx = np.linspace(0, 2 * math.pi, W, dtype=np.float32)[None, None, :]
        fold = (
            0.02 * np.sin(2 * yy) * np.cos(3 * xx)
            + 0.015 * np.sin(3 * yy + 1.0) * np.cos(2 * xx + 0.5)
        )
        rgt = np.clip(z + fold, 0.0, 1.0)
        return np.broadcast_to(rgt, self.cfg.shape).copy()

    def _apply_faults(self, rgt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        D, H, W = self.cfg.shape
        fault_mask = np.zeros(self.cfg.shape, dtype=np.uint8)
        Hh, Ww = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
        dd = np.arange(D, dtype=np.float32)[:, None, None]

        for _ in range(self.cfg.n_faults):
            h0 = float(self.rng.integers(max(1, H // 4), max(2, 3 * H // 4)))
            w0 = float(self.rng.integers(max(1, W // 4), max(2, 3 * W // 4)))
            nh, nw = self.rng.normal(size=2)
            n = math.hypot(nh, nw) + 1e-6
            nh, nw = nh / n, nw / n
            dip = float(self.rng.uniform(-0.15, 0.15))
            throw = float(self.rng.uniform(0.02, 0.08))

            # Vectorized signed distance across all (D, H, W)
            sd = (nh * (Hh - h0) + nw * (Ww - w0))[None, :, :] + dip * (dd - D * 0.5)
            rgt += throw * (sd > 0)
            fault_mask[np.abs(sd) < 1.0] = 1

        np.clip(rgt, 0.0, 1.0, out=rgt)
        return rgt, fault_mask

    def _channel_geobody(self) -> np.ndarray:
        D, H, W = self.cfg.shape
        m = np.zeros(self.cfg.shape, dtype=np.uint8)
        for _ in range(self.cfg.n_channels):
            d0 = int(self.rng.integers(max(1, D // 4), max(2, 3 * D // 4)))
            xs = np.arange(W)
            hs = (
                H / 2
                + min(12.0, H / 4) * np.sin(2 * math.pi * xs / max(1, W // 3))
                + self.rng.integers(-max(1, H // 16), max(2, H // 16))
            ).astype(int)
            hs = np.clip(hs, 1, max(1, H - 2))
            for w, h in zip(xs, hs):
                d_lo, d_hi = max(0, d0 - 1), min(D, d0 + 2)
                h_lo, h_hi = max(0, h - 1), min(H, h + 2)
                m[d_lo:d_hi, h_lo:h_hi, w] = 1
        return m

    def _karst_geobody(self) -> np.ndarray:
        D, H, W = self.cfg.shape
        m = np.zeros(self.cfg.shape, dtype=np.uint8)
        max_r = max(3, min(8, D // 3, H // 3, W // 3))
        for _ in range(self.cfg.n_karst):
            r = int(self.rng.integers(2, max(3, max_r)))
            cd = int(self.rng.integers(r, max(r + 1, D - r)))
            ch = int(self.rng.integers(r, max(r + 1, H - r)))
            cw = int(self.rng.integers(r, max(r + 1, W - r)))
            z0, z1 = max(0, cd - r), min(D, cd + r + 1)
            y0, y1 = max(0, ch - r), min(H, ch + r + 1)
            x0, x1 = max(0, cw - r), min(W, cw + r + 1)
            zz, yy, xx = np.meshgrid(
                np.arange(z0, z1), np.arange(y0, y1), np.arange(x0, x1), indexing="ij"
            )
            ball = ((zz - cd) ** 2 + (yy - ch) ** 2 + (xx - cw) ** 2) < r ** 2
            m[z0:z1, y0:y1, x0:x1][ball] = 1
        return m

    def _property(self, rgt: np.ndarray) -> np.ndarray:
        base = 0.4 + 0.6 * rgt
        layers = 0.05 * np.sin(20 * math.pi * rgt)
        return (base + layers).astype(np.float32)

    def _seismic_from_property(self, prop: np.ndarray) -> np.ndarray:
        D = prop.shape[0]
        refl = np.zeros_like(prop)
        refl[1:] = prop[1:] - prop[:-1]
        t = np.arange(-8, 9, dtype=np.float32)
        wavelet = (1.0 - 2.0 * (math.pi * 0.15 * t) ** 2) * np.exp(-((math.pi * 0.15 * t) ** 2))
        wavelet = wavelet / np.abs(wavelet).sum()
        pad = len(wavelet) // 2
        padded = np.pad(refl, ((pad, pad), (0, 0), (0, 0)), mode="edge")
        conv = np.zeros_like(refl)
        for k, w in enumerate(wavelet):
            conv += w * padded[k : k + D]
        conv = conv + self.cfg.noise * self.rng.standard_normal(conv.shape).astype(np.float32)
        m = float(np.abs(conv).max()) + 1e-6
        return (conv / m).astype(np.float32)

    def sample(self) -> Dict[str, np.ndarray]:
        rgt = self._layered_rgt()
        rgt, fault_mask = self._apply_faults(rgt)
        channel = self._channel_geobody()
        karst = self._karst_geobody()
        prop = self._property(rgt)
        seismic = self._seismic_from_property(prop)

        # 4-class structural label: {0: bg, 1: fault, 2: channel, 3: karst}
        struct4 = np.zeros(self.cfg.shape, dtype=np.int64)
        struct4[karst > 0] = 3
        struct4[channel > 0] = 2
        struct4[fault_mask > 0] = 1
        return {
            "seismic": seismic,
            "rgt": rgt,
            "prop": prop,
            "fault": fault_mask,
            "channel": channel,
            "karst": karst,
            "struct4": struct4,
        }


# --------------------------------------------------------------------------- #
# Torch Dataset wrapper
# --------------------------------------------------------------------------- #
class SyntheticGEMDataset(Dataset):
    """Worker-safe synthetic dataset built from ProceduralSyntheticVolume."""

    TASKS = ("fault", "channel", "karst", "rgt", "prop")

    def __init__(
        self,
        n_samples: int = 32,
        task: str = "rgt",
        shape=(128, 160, 160),
        return_struct_label: bool = True,
        num_struct_classes: int = 4,
        seed: Optional[int] = None,
    ):
        assert task in self.TASKS
        assert num_struct_classes in (3, 4)
        self.n = n_samples
        self.task = task
        self.shape = tuple(shape)
        self.return_struct = return_struct_label
        self.num_struct_classes = num_struct_classes
        self.base_seed = seed
        self._worker_gen: Optional[ProceduralSyntheticVolume] = None
        self._worker_id: Optional[int] = None

    def _get_generator(self) -> ProceduralSyntheticVolume:
        """Lazily initialize an independent RNG per DataLoader worker."""
        info = get_worker_info()
        wid = info.id if info is not None else -1
        if self._worker_gen is None or self._worker_id != wid:
            if self.base_seed is not None:
                seed = self.base_seed + (wid + 1) * 100_003
            elif info is not None:
                seed = info.seed
            else:
                seed = None
            self._worker_gen = ProceduralSyntheticVolume(
                ProceduralConfig(shape=self.shape), seed=seed
            )
            self._worker_id = wid
        return self._worker_gen

    def __len__(self):
        return self.n

    def _format_struct(self, struct4: np.ndarray) -> np.ndarray:
        if self.num_struct_classes == 4:
            return struct4
        out = struct4.copy()
        out[out == 3] = 2  # collapse karst + channel -> geobody
        return out

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        s = self._get_generator().sample()
        x = torch.from_numpy(s["seismic"]).unsqueeze(0)  # (1, D, H, W)
        rgt = torch.from_numpy(s["rgt"]).unsqueeze(0).float()
        prop = torch.from_numpy(s["prop"]).unsqueeze(0).float()
        y_map = {
            "fault": torch.from_numpy(s["fault"]).unsqueeze(0).float(),
            "channel": torch.from_numpy(s["channel"]).unsqueeze(0).float(),
            "karst": torch.from_numpy(s["karst"]).unsqueeze(0).float(),
            "rgt": rgt,
            "prop": prop,
        }
        out: Dict[str, Any] = {
            "image": x,
            "rgt": rgt,
            "prop": prop,
            "y": y_map[self.task],
            "task": self.task,
        }
        if self.return_struct:
            out["struct_label"] = torch.from_numpy(self._format_struct(s["struct4"]))
        return out
