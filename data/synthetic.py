"""
Synthetic dataset stub for GEM unified multi-task fine-tuning & SAP-Net training (Fig. B2).

Paper (Appendix B & Fig. B2):
    Generates jointly-aligned 3D synthetic volumes containing:
      - seismic image (a)
      - physical property volume (b, impedance-like, normalized to [0, 1])
      - relative geological time / RGT volume (c, in [0, 1])
      - instance labels for horizons (d), faults (e), and geobodies (f: channels & karst)

`SyntheticGEMDataset` supports:
    - `task="mixed"` (default, Paper Sec. 3.4 unified foundation-model mode):
      randomly samples a task per item from {fault, horizon, channel, karst, rgt, prop}.
      For structural/geobody tasks it samples an individual instance (or small subset)
      as a binary target with `is_dense=False`; for dense tasks (rgt, prop) it returns
      the full continuous [0, 1] volume with `is_dense=True`.
    - Single-task modes (`fault`, `horizon`, `channel`, `karst`, `rgt`, `prop`) for
      focused ablations or evaluation.

Uses worker-safe lazy RNG initialization so `DataLoader(num_workers > 0)` and
`DistributedSampler` never produce duplicate synthetic volumes across workers/ranks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info


# --------------------------------------------------------------------------- #
# Procedural placeholder volume with instance-level labels (Fig. B2)
# --------------------------------------------------------------------------- #
@dataclass
class ProceduralConfig:
    shape: Tuple[int, int, int] = (128, 160, 160)  # (D, H, W)
    n_faults: int = 3
    n_horizons: int = 5
    n_channels: int = 2
    n_karst: int = 2
    dip_amp: float = 6.0
    noise: float = 0.05


class ProceduralSyntheticVolume:
    """Vectorized numpy generator producing aligned seismic, dense, and instance volumes."""

    def __init__(self, cfg: Optional[ProceduralConfig] = None, seed: Optional[int] = None):
        self.cfg = cfg or ProceduralConfig()
        self.rng = np.random.default_rng(seed)

    def _layered_rgt(self) -> np.ndarray:
        D, H, W = self.cfg.shape
        z = np.linspace(0.0, 1.0, D, dtype=np.float32)[:, None, None]
        yy = np.linspace(0, 2 * math.pi, H, dtype=np.float32)[None, :, None]
        xx = np.linspace(0, 2 * math.pi, W, dtype=np.float32)[None, None, :]
        p1 = float(self.rng.uniform(0.0, 2 * math.pi))
        p2 = float(self.rng.uniform(0.0, 2 * math.pi))
        fold = (
            0.025 * np.sin(2 * yy + p1) * np.cos(3 * xx + p2)
            + 0.015 * np.sin(3 * yy + 1.0) * np.cos(2 * xx + 0.5)
        )
        rgt = np.clip(z + fold, 0.0, 1.0)
        return np.broadcast_to(rgt, self.cfg.shape).copy()

    def _apply_faults(self, rgt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        D, H, W = self.cfg.shape
        fault_inst = np.zeros(self.cfg.shape, dtype=np.int32)
        Hh, Ww = np.meshgrid(
            np.arange(H, dtype=np.float32),
            np.arange(W, dtype=np.float32),
            indexing="ij",
        )
        dd = np.arange(D, dtype=np.float32)[:, None, None]

        for fid in range(1, self.cfg.n_faults + 1):
            h0 = float(self.rng.integers(max(1, H // 5), max(2, 4 * H // 5)))
            w0 = float(self.rng.integers(max(1, W // 5), max(2, 4 * W // 5)))
            nh, nw = self.rng.normal(size=2)
            n = math.hypot(nh, nw) + 1e-6
            nh, nw = nh / n, nw / n
            dip = float(self.rng.uniform(-0.18, 0.18))
            throw = float(self.rng.uniform(0.02, 0.08))

            sd = (nh * (Hh - h0) + nw * (Ww - w0))[None, :, :] + dip * (dd - D * 0.5)
            rgt += throw * (sd > 0)
            fault_inst[np.abs(sd) < 1.0] = fid

        np.clip(rgt, 0.0, 1.0, out=rgt)
        return rgt, fault_inst

    def _horizon_instances(self, rgt: np.ndarray) -> np.ndarray:
        """Extract discrete isochronous horizon surfaces directly from RGT."""
        D = rgt.shape[0]
        horizon_inst = np.zeros(self.cfg.shape, dtype=np.int32)
        half_band = max(0.6 / max(D, 1), 0.012)
        levels = np.linspace(0.15, 0.85, self.cfg.n_horizons)
        for hid, lvl in enumerate(levels, start=1):
            jitter = float(self.rng.uniform(-0.03, 0.03))
            mask = np.abs(rgt - (lvl + jitter)) <= half_band
            horizon_inst[mask] = hid
        return horizon_inst

    def _channel_geobodies(self) -> np.ndarray:
        D, H, W = self.cfg.shape
        inst = np.zeros(self.cfg.shape, dtype=np.int32)
        for cid in range(1, self.cfg.n_channels + 1):
            d0 = int(self.rng.integers(max(1, D // 5), max(2, 4 * D // 5)))
            xs = np.arange(W)
            base_h = float(self.rng.uniform(0.25 * H, 0.75 * H))
            amp = min(10.0, 0.2 * H)
            phase = float(self.rng.uniform(0, 2 * math.pi))
            hs = (base_h + amp * np.sin(2 * math.pi * xs / max(2, W // 2) + phase)).astype(int)
            hs = np.clip(hs, 1, max(1, H - 2))
            for w, h in zip(xs, hs):
                d_lo, d_hi = max(0, d0 - 1), min(D, d0 + 2)
                h_lo, h_hi = max(0, h - 1), min(H, h + 2)
                inst[d_lo:d_hi, h_lo:h_hi, w] = cid
        return inst

    def _karst_geobodies(self) -> np.ndarray:
        D, H, W = self.cfg.shape
        inst = np.zeros(self.cfg.shape, dtype=np.int32)
        max_r = max(3, min(8, D // 3, H // 3, W // 3))
        for kid in range(1, self.cfg.n_karst + 1):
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
            inst[z0:z1, y0:y1, x0:x1][ball] = kid
        return inst

    def _property(self, rgt: np.ndarray) -> np.ndarray:
        """Continuous physical property (impedance-like) normalized cleanly to [0, 1]."""
        freq = float(self.rng.uniform(14.0, 26.0))
        phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
        raw = 0.4 + 0.6 * rgt + 0.06 * np.sin(freq * math.pi * rgt + phase)
        lo, hi = float(raw.min()), float(raw.max())
        norm = (raw - lo) / max(hi - lo, 1e-6)
        return norm.astype(np.float32)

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
        rgt, fault_inst = self._apply_faults(rgt)
        horizon_inst = self._horizon_instances(rgt)
        channel_inst = self._channel_geobodies()
        karst_inst = self._karst_geobodies()
        prop = self._property(rgt)
        seismic = self._seismic_from_property(prop)

        fault_bin = (fault_inst > 0).astype(np.uint8)
        horizon_bin = (horizon_inst > 0).astype(np.uint8)
        channel_bin = (channel_inst > 0).astype(np.uint8)
        karst_bin = (karst_inst > 0).astype(np.uint8)

        # 4-class structural label for SAP-Net: {0: bg, 1: fault, 2: channel, 3: karst}
        struct4 = np.zeros(self.cfg.shape, dtype=np.int64)
        struct4[karst_bin > 0] = 3
        struct4[channel_bin > 0] = 2
        struct4[fault_bin > 0] = 1

        return {
            "seismic": seismic,
            "rgt": rgt,
            "prop": prop,
            "fault": fault_bin,
            "horizon": horizon_bin,
            "channel": channel_bin,
            "karst": karst_bin,
            "fault_inst": fault_inst,
            "horizon_inst": horizon_inst,
            "channel_inst": channel_inst,
            "karst_inst": karst_inst,
            "struct4": struct4,
        }


# --------------------------------------------------------------------------- #
# Torch Dataset wrapper supporting unified multi-task + instance sampling
# --------------------------------------------------------------------------- #
class SyntheticGEMDataset(Dataset):
    """Worker-safe synthetic dataset for unified multi-task or single-task training.

    Args:
        n_samples: virtual epoch length.
        task: "mixed" (unified foundation-model mode sampling across all tasks)
              or a specific task in {'fault','horizon','channel','karst','rgt','prop'}.
        shape: (D, H, W) volume dimensions.
        instance_level: when True, sparse tasks pick a specific target instance ID
              (e.g., one fault plane or one geobody) 75% of the time and a multi-
              instance / full union 25% of the time, enabling zero-shot instance
              segmentation as in Figs. 2–3 of the paper.
        return_struct_label: include SAP-Net structural label map.
        num_struct_classes: 4 ({bg, fault, channel, karst}) or 3 ({bg, fault, geobody}).
    """

    SINGLE_TASKS = ("fault", "horizon", "channel", "karst", "rgt", "prop")
    DENSE_TASKS = ("rgt", "prop")
    TASKS = ("mixed",) + SINGLE_TASKS

    def __init__(
        self,
        n_samples: int = 32,
        task: str = "mixed",
        shape: Sequence[int] = (128, 160, 160),
        instance_level: bool = True,
        return_struct_label: bool = True,
        num_struct_classes: int = 4,
        seed: Optional[int] = None,
    ):
        assert task in self.TASKS, f"Unknown task '{task}'. Choose from {self.TASKS}"
        assert num_struct_classes in (3, 4)
        self.n = n_samples
        self.task = task
        self.shape = tuple(shape)
        self.instance_level = instance_level
        self.return_struct = return_struct_label
        self.num_struct_classes = num_struct_classes
        self.base_seed = seed
        self._worker_gen: Optional[ProceduralSyntheticVolume] = None
        self._worker_id: Optional[int] = None

    def _get_generator(self) -> ProceduralSyntheticVolume:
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

    def __len__(self) -> int:
        return self.n

    def _format_struct(self, struct4: np.ndarray) -> np.ndarray:
        if self.num_struct_classes == 4:
            return struct4
        out = struct4.copy()
        out[out == 3] = 2
        return out

    def _select_target(self, s: Dict[str, np.ndarray], task_name: str, rng: np.random.Generator) -> np.ndarray:
        if task_name in self.DENSE_TASKS:
            return s[task_name].astype(np.float32)

        inst_key = f"{task_name}_inst"
        inst_vol = s[inst_key]
        if self.instance_level:
            ids = np.unique(inst_vol)
            ids = ids[ids > 0]
            if len(ids) > 0:
                # 75% single-instance target, 25% union of all instances
                if float(rng.random()) < 0.75:
                    chosen = int(rng.choice(ids))
                    return (inst_vol == chosen).astype(np.float32)
        return (inst_vol > 0).astype(np.float32)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        gen = self._get_generator()
        s = gen.sample()
        active_task = (
            str(gen.rng.choice(self.SINGLE_TASKS))
            if self.task == "mixed"
            else self.task
        )

        x = torch.from_numpy(s["seismic"]).unsqueeze(0)        # (1, D, H, W)
        rgt = torch.from_numpy(s["rgt"]).unsqueeze(0).float()
        prop = torch.from_numpy(s["prop"]).unsqueeze(0).float()
        y_np = self._select_target(s, active_task, gen.rng)
        y = torch.from_numpy(y_np).unsqueeze(0).float()

        out: Dict[str, Any] = {
            "image": x,
            "rgt": rgt,
            "prop": prop,
            "y": y,
            "task": active_task,
            "is_dense": torch.tensor(active_task in self.DENSE_TASKS, dtype=torch.bool),
        }
        if self.return_struct:
            out["struct_label"] = torch.from_numpy(self._format_struct(s["struct4"]))
        return out
