"""
Sparse Masked Modeling (SparK) for GEM — 3D adaptation (Sec. 3.2).

Paper (Sec. 3.2):
    "We adopt a BERT-style pretraining strategy for convolutional networks,
     specifically leveraging the Sparse Masked Modeling (SparK) approach,
     with tailored modifications for the GEM backbone. During the masked
     image modeling (MIM) process in 3D data, we employ a higher masking
     ratio of 80%, exceeding the 60% used in the original SparK method."

Note:
    This reference implementation uses standard PyTorch dense 3D convolutions
    with zeroed masked cubes (`x * mask`) and per-scale learnable mask tokens
    in the decoder so it runs without external C++/CUDA sparse-conv libraries
    (e.g. MinkowskiEngine / spconv). Plugging in submanifold sparse 3D convs
    in the encoder is recommended for full-scale pretraining to eliminate
    mask-boundary erosion across deep layers.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbone import HRNet3D, make_gn
from models.gem import GEM_PRESETS


class RandomCubeMask3D(nn.Module):
    """Generate a random binary cube-level mask.

    Args:
        input_size: (D, H, W) of the raw input volume (must be divisible by patch_size).
        patch_size: side length of one cube token on the raw resolution.
        mask_ratio: fraction of cubes to mask (paper: 0.80).
    """

    def __init__(self, input_size, patch_size: int = 16, mask_ratio: float = 0.80):
        super().__init__()
        self.input_size = tuple(input_size)
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.grid = tuple(max(1, s // patch_size) for s in self.input_size)

    def sample(self, batch_size: int, device: torch.device, target_size=None) -> torch.Tensor:
        """Return a mask of shape (B, 1, D, H, W) with 1=keep, 0=mask."""
        gD, gH, gW = self.grid
        n_tokens = gD * gH * gW
        n_mask = int(round(n_tokens * self.mask_ratio))

        keep = torch.ones(batch_size, n_tokens, device=device)
        for b in range(batch_size):
            idx = torch.randperm(n_tokens, device=device)[:n_mask]
            keep[b, idx] = 0.0

        keep = keep.view(batch_size, 1, gD, gH, gW)
        out_size = tuple(target_size) if target_size is not None else self.input_size
        keep = F.interpolate(keep, size=out_size, mode="nearest")
        return keep  # (B, 1, D, H, W) in {0, 1}


class SparseDecoder3D(nn.Module):
    """Lightweight hierarchical decoder for SparK-3D with per-scale mask tokens."""

    def __init__(self, branch_channels: Sequence[int], out_channels: int = 1):
        super().__init__()
        c_hi, c_mid, c_lo = branch_channels

        self.mask_token_hi = nn.Parameter(torch.zeros(1, c_hi, 1, 1, 1))
        self.mask_token_mid = nn.Parameter(torch.zeros(1, c_mid, 1, 1, 1))
        self.mask_token_lo = nn.Parameter(torch.zeros(1, c_lo, 1, 1, 1))

        self.up_lo = nn.Sequential(
            nn.Conv3d(c_lo, c_mid, kernel_size=3, padding=1, bias=False),
            make_gn(c_mid),
            nn.SiLU(inplace=True),
        )
        self.up_mid = nn.Sequential(
            nn.Conv3d(2 * c_mid, c_hi, kernel_size=3, padding=1, bias=False),
            make_gn(c_hi),
            nn.SiLU(inplace=True),
        )
        self.refine_hi = nn.Sequential(
            nn.Conv3d(2 * c_hi, c_hi, kernel_size=3, padding=1, bias=False),
            make_gn(c_hi),
            nn.SiLU(inplace=True),
        )

        mid_c = max(c_hi // 2, 16)
        out_c = max(c_hi // 4, 8)
        self.up1 = nn.Sequential(
            nn.Conv3d(c_hi, mid_c, kernel_size=3, padding=1, bias=False),
            make_gn(mid_c),
            nn.SiLU(inplace=True),
        )
        self.up2 = nn.Sequential(
            nn.Conv3d(mid_c, out_c, kernel_size=3, padding=1, bias=False),
            make_gn(out_c),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Conv3d(out_c, out_channels, kernel_size=1)

    def _inject_mask_tokens(self, feats: List[torch.Tensor], mask_full: torch.Tensor):
        hi, mid, lo = feats
        m_hi = F.interpolate(mask_full, size=hi.shape[2:], mode="nearest")
        m_mid = F.interpolate(mask_full, size=mid.shape[2:], mode="nearest")
        m_lo = F.interpolate(mask_full, size=lo.shape[2:], mode="nearest")

        hi = hi * m_hi + self.mask_token_hi * (1.0 - m_hi)
        mid = mid * m_mid + self.mask_token_mid * (1.0 - m_mid)
        lo = lo * m_lo + self.mask_token_lo * (1.0 - m_lo)
        return [hi, mid, lo]

    def forward(self, feats: List[torch.Tensor], mask_full: torch.Tensor) -> torch.Tensor:
        full_size = mask_full.shape[2:]
        half_size = tuple(max(1, (s + 1) // 2) for s in full_size)

        hi, mid, lo = self._inject_mask_tokens(feats, mask_full)
        lo_up = F.interpolate(self.up_lo(lo), size=mid.shape[2:], mode="trilinear", align_corners=False)
        mid_out = self.up_mid(torch.cat([mid, lo_up], dim=1))
        mid_up = F.interpolate(mid_out, size=hi.shape[2:], mode="trilinear", align_corners=False)
        hi_out = self.refine_hi(torch.cat([hi, mid_up], dim=1))

        x = F.interpolate(hi_out, size=half_size, mode="trilinear", align_corners=False)
        x = self.up1(x)
        x = F.interpolate(x, size=full_size, mode="trilinear", align_corners=False)
        x = self.up2(x)
        return self.head(x)


class SparK3D(nn.Module):
    """Full SparK-3D pretraining wrapper: masked Fig. E7 encoder + sparse decoder."""

    def __init__(
        self,
        input_size=(160, 160, 160),
        in_channels: int = 1,
        base_width: int = 64,
        branch_mults: Sequence[int] = (1, 4, 8),
        num_stages: int = 8,
        blocks_per_stage: int = 4,
        stem_width: int = 32,
        mask_patch_size: int = 16,
        mask_ratio: float = 0.80,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.encoder = HRNet3D(
            in_channels=in_channels,
            base_width=base_width,
            branch_mults=branch_mults,
            num_stages=num_stages,
            blocks_per_stage=blocks_per_stage,
            stem_width=stem_width,
            use_checkpoint=use_checkpoint,
        )
        self.decoder = SparseDecoder3D(
            branch_channels=self.encoder.branch_channels,
            out_channels=in_channels,
        )
        self.masker = RandomCubeMask3D(
            input_size=input_size,
            patch_size=mask_patch_size,
            mask_ratio=mask_ratio,
        )

    @classmethod
    def from_preset(cls, preset: str = "base", **overrides: Any) -> "SparK3D":
        if preset not in GEM_PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Choose from {sorted(GEM_PRESETS)}")
        p = GEM_PRESETS[preset]
        kwargs = dict(
            base_width=p["base_width"],
            branch_mults=p["branch_mults"],
            num_stages=p["num_stages"],
            blocks_per_stage=p["blocks_per_stage"],
            stem_width=p["stem_width"],
        )
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], **overrides: Any) -> "SparK3D":
        m = cfg.get("model", {})
        pt = cfg.get("pretrain", {})
        preset = m.get("preset", "base")
        base_kwargs = {}
        if preset in GEM_PRESETS:
            p = GEM_PRESETS[preset]
            base_kwargs.update(
                base_width=p["base_width"],
                branch_mults=p["branch_mults"],
                num_stages=p["num_stages"],
                blocks_per_stage=p["blocks_per_stage"],
                stem_width=p["stem_width"],
            )
        for k in ("base_width", "branch_mults", "num_stages", "blocks_per_stage", "stem_width"):
            if k in m and m[k] is not None:
                base_kwargs[k] = tuple(m[k]) if k == "branch_mults" else m[k]
        if "image_channels" in m:
            base_kwargs["in_channels"] = m["image_channels"]
        if "input_size" in pt:
            base_kwargs["input_size"] = tuple(pt["input_size"])
        if "mask_patch_size" in pt:
            base_kwargs["mask_patch_size"] = pt["mask_patch_size"]
        if "mask_ratio" in pt:
            base_kwargs["mask_ratio"] = pt["mask_ratio"]
        if "use_checkpoint" in pt:
            base_kwargs["use_checkpoint"] = pt["use_checkpoint"]
        base_kwargs.update(overrides)
        return cls(**base_kwargs)

    def forward(self, x: torch.Tensor):
        """
        x : (B, C, D, H, W)
        returns:
            recon : full-resolution reconstruction (B, C, D, H, W)
            mask  : (B, 1, D, H, W) with 1=visible, 0=masked
            loss  : L1 loss on masked voxels only
        """
        mask = self.masker.sample(batch_size=x.size(0), device=x.device, target_size=x.shape[2:])
        masked_x = x * mask
        feats = self.encoder(masked_x)
        recon = self.decoder(feats, mask)

        diff = (recon - x).abs()
        holes = 1.0 - mask
        loss = (diff * holes).sum() / holes.sum().clamp_min(1.0) / x.size(1)
        return recon, mask, loss
