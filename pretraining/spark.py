"""
Sparse Masked Modeling (SparK) for GEM — 3D adaptation.

Paper (Sec. 3.2):
    "We adopt a BERT-style pretraining strategy for convolutional networks,
     specifically leveraging the Sparse Masked Modeling (SparK) approach,
     with tailored modifications for the GEM backbone. During the masked
     image modeling (MIM) process in 3D data, we employ a higher masking
     ratio of 80%, exceeding the 60% used in the original SparK method."

Design:
    - Randomly mask 80% of *cubic tokens* on a coarse mask grid (default: the
      1/16 scale, matching the coarsest backbone branch).
    - The masked input is fed to the GEM backbone treated as a sparse encoder.
    - A lightweight sparse decoder reconstructs the input volume from the
      encoder features + a per-scale learnable mask token (a la SparK).
    - The reconstruction loss is L1 over the masked voxels only.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbone import HRNet3D


class RandomCubeMask3D(nn.Module):
    """Generate a random binary cube-level mask.

    Args:
        input_size: (D, H, W) of the raw input volume.
        patch_size: side length of one cube token on the raw resolution
            (must divide input_size along each axis).
        mask_ratio: fraction of cubes to mask.
    """

    def __init__(self, input_size, patch_size: int = 16, mask_ratio: float = 0.80):
        super().__init__()
        self.input_size = tuple(input_size)
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio

        self.grid = tuple(s // patch_size for s in self.input_size)

    def sample(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Return a mask of shape (B, 1, D, H, W) with 1=keep, 0=mask."""
        gD, gH, gW = self.grid
        n_tokens = gD * gH * gW
        n_mask = int(round(n_tokens * self.mask_ratio))

        # Per-sample independent masking
        keep = torch.ones(batch_size, n_tokens, device=device)
        for b in range(batch_size):
            idx = torch.randperm(n_tokens, device=device)[:n_mask]
            keep[b, idx] = 0.0

        keep = keep.view(batch_size, 1, gD, gH, gW)
        # Upsample to raw resolution using nearest neighbor
        keep = F.interpolate(keep, scale_factor=self.patch_size, mode="nearest")
        return keep  # (B, 1, D, H, W) in {0, 1}


class SparseDecoder3D(nn.Module):
    """Lightweight sparse decoder for SparK-3D.

    Takes the 3 backbone feature maps [1/4, 1/8, 1/16] and reconstructs the
    input volume via successive fusion + upsampling. Simple UNet-like path.
    """

    def __init__(self, branch_channels, out_channels: int = 1):
        super().__init__()
        c_hi, c_mid, c_lo = branch_channels

        # Learnable mask tokens per scale (broadcast additions on masked
        # locations before decoding — SparK-style).
        self.mask_token_hi = nn.Parameter(torch.zeros(1, c_hi, 1, 1, 1))
        self.mask_token_mid = nn.Parameter(torch.zeros(1, c_mid, 1, 1, 1))
        self.mask_token_lo = nn.Parameter(torch.zeros(1, c_lo, 1, 1, 1))

        self.up_lo = nn.Sequential(
            nn.Conv3d(c_lo, c_mid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(c_mid),
            nn.ReLU(inplace=True),
        )
        self.up_mid = nn.Sequential(
            nn.Conv3d(2 * c_mid, c_hi, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(c_hi),
            nn.ReLU(inplace=True),
        )
        self.refine_hi = nn.Sequential(
            nn.Conv3d(2 * c_hi, c_hi, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(c_hi),
            nn.ReLU(inplace=True),
        )
        # 1/4 -> 1/2 -> 1
        self.up1 = nn.Sequential(
            nn.ConvTranspose3d(c_hi, c_hi // 2, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm3d(c_hi // 2),
            nn.ReLU(inplace=True),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose3d(c_hi // 2, c_hi // 4, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm3d(c_hi // 4),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv3d(c_hi // 4, out_channels, kernel_size=1)

    def _inject_mask_tokens(self, feats: List[torch.Tensor], mask_full: torch.Tensor):
        """Downsample the mask to each feature scale and add the learned mask
        token at masked positions."""
        hi, mid, lo = feats
        m_hi = F.interpolate(mask_full, size=hi.shape[2:], mode="nearest")
        m_mid = F.interpolate(mask_full, size=mid.shape[2:], mode="nearest")
        m_lo = F.interpolate(mask_full, size=lo.shape[2:], mode="nearest")

        hi = hi * m_hi + self.mask_token_hi * (1.0 - m_hi)
        mid = mid * m_mid + self.mask_token_mid * (1.0 - m_mid)
        lo = lo * m_lo + self.mask_token_lo * (1.0 - m_lo)
        return [hi, mid, lo]

    def forward(self, feats: List[torch.Tensor], mask_full: torch.Tensor) -> torch.Tensor:
        hi, mid, lo = self._inject_mask_tokens(feats, mask_full)
        lo_up = F.interpolate(self.up_lo(lo), size=mid.shape[2:], mode="trilinear", align_corners=False)
        mid_out = self.up_mid(torch.cat([mid, lo_up], dim=1))
        mid_up = F.interpolate(mid_out, size=hi.shape[2:], mode="trilinear", align_corners=False)
        hi_out = self.refine_hi(torch.cat([hi, mid_up], dim=1))
        x = self.up1(hi_out)
        x = self.up2(x)
        return self.head(x)


class SparK3D(nn.Module):
    """Full SparK-3D pretraining wrapper: masked encoder + sparse decoder."""

    def __init__(
        self,
        input_size=(160, 160, 160),
        in_channels: int = 1,
        base_width: int = 64,
        mask_patch_size: int = 16,
        mask_ratio: float = 0.80,
    ):
        super().__init__()
        # Backbone here takes just the image (no prompt during pretraining)
        self.encoder = HRNet3D(in_channels=in_channels, base_width=base_width)
        self.decoder = SparseDecoder3D(branch_channels=self.encoder.branch_channels,
                                        out_channels=in_channels)
        self.masker = RandomCubeMask3D(
            input_size=input_size,
            patch_size=mask_patch_size,
            mask_ratio=mask_ratio,
        )

    def forward(self, x: torch.Tensor):
        """
        x : (B, C, D, H, W)
        returns:
            recon : full-resolution reconstruction (B, C, D, H, W)
            mask  : (B, 1, D, H, W) with 1=visible, 0=masked
            loss  : L1 loss on masked voxels only
        """
        mask = self.masker.sample(batch_size=x.size(0), device=x.device)
        masked_x = x * mask
        feats = self.encoder(masked_x)
        recon = self.decoder(feats, mask)

        # Loss only on masked voxels
        diff = (recon - x).abs()
        holes = (1.0 - mask)
        loss = (diff * holes).sum() / holes.sum().clamp_min(1.0) / x.size(1)
        return recon, mask, loss
