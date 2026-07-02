"""
GEM generator: G(X_img, Y_part) -> Y_hat  (Eq. 1 of the paper).

- Inputs are concatenated along the channel dim:
      image (1 ch) + prompt (K ch, task-dependent)
- Backbone: HRNet3D at 1/4, 1/8, 1/16 scales.
- Decoder head: fuse the three scales at 1/4 resolution, then two
  transpose-conv upsamples back to full input resolution, producing a
  dense volumetric prediction with a task-specific number of output channels.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import HRNet3D
from .cbam import MergedCBAM3D


class DecoderHead(nn.Module):
    """Fuse multi-scale features at 1/4 then upsample x4 to full resolution."""

    def __init__(self, branch_channels, out_channels: int, out_activation: Optional[str] = None):
        super().__init__()
        c_hi, c_mid, c_lo = branch_channels

        # 1x1 projections + upsample to 1/4 for the two low-res branches
        self.up_mid = nn.Sequential(
            nn.Conv3d(c_mid, c_hi, kernel_size=1, bias=False),
            nn.BatchNorm3d(c_hi),
            nn.ReLU(inplace=True),
        )
        self.up_lo = nn.Sequential(
            nn.Conv3d(c_lo, c_hi, kernel_size=1, bias=False),
            nn.BatchNorm3d(c_hi),
            nn.ReLU(inplace=True),
        )

        # After fusion, a small refinement block + CBAM
        self.refine = nn.Sequential(
            nn.Conv3d(3 * c_hi, c_hi, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(c_hi),
            nn.ReLU(inplace=True),
            MergedCBAM3D(c_hi),
        )

        # Two transposed conv upsamples: 1/4 -> 1/2 -> 1
        self.up1 = nn.Sequential(
            nn.ConvTranspose3d(c_hi, c_hi // 2, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm3d(c_hi // 2),
            nn.ReLU(inplace=True),
            nn.Conv3d(c_hi // 2, c_hi // 2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(c_hi // 2),
            nn.ReLU(inplace=True),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose3d(c_hi // 2, c_hi // 4, kernel_size=2, stride=2, bias=False),
            nn.BatchNorm3d(c_hi // 4),
            nn.ReLU(inplace=True),
            nn.Conv3d(c_hi // 4, c_hi // 4, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(c_hi // 4),
            nn.ReLU(inplace=True),
        )

        self.out_conv = nn.Conv3d(c_hi // 4, out_channels, kernel_size=1)

        if out_activation is None:
            self.out_act = nn.Identity()
        elif out_activation == "sigmoid":
            self.out_act = nn.Sigmoid()
        elif out_activation == "tanh":
            self.out_act = nn.Tanh()
        elif out_activation == "softmax":
            self.out_act = nn.Softmax(dim=1)
        else:
            raise ValueError(f"Unknown out_activation: {out_activation}")

    def forward(self, feats):
        hi, mid, lo = feats
        mid_up = F.interpolate(self.up_mid(mid), size=hi.shape[2:], mode="trilinear", align_corners=False)
        lo_up = F.interpolate(self.up_lo(lo), size=hi.shape[2:], mode="trilinear", align_corners=False)
        x = torch.cat([hi, mid_up, lo_up], dim=1)
        x = self.refine(x)
        x = self.up1(x)
        x = self.up2(x)
        return self.out_act(self.out_conv(x))


class GEMGenerator(nn.Module):
    """The GEM generator G(X_img, Y_part) -> Y_hat.

    Args:
        image_channels: number of channels in X_img (usually 1 for seismic).
        prompt_channels: number of channels reserved for Y_part. During training
            different tasks may fill in different channels (mask, well-log,
            sketch...) with the rest zero. Making this fixed and large enough
            (e.g. 5) lets a single backbone serve every task.
        out_channels: number of output channels of the dense prediction.
            e.g. 1 for a mask/RGT/single property, K for multi-property, etc.
        base_width: c parameter (64 for GEM base, 24 for perceptual net).
        out_activation: {None, 'sigmoid', 'tanh', 'softmax'}.
    """

    def __init__(
        self,
        image_channels: int = 1,
        prompt_channels: int = 5,
        out_channels: int = 1,
        base_width: int = 64,
        num_stages: int = 3,
        blocks_per_stage: int = 4,
        out_activation: Optional[str] = None,
    ):
        super().__init__()
        self.image_channels = image_channels
        self.prompt_channels = prompt_channels
        in_channels = image_channels + prompt_channels

        self.backbone = HRNet3D(
            in_channels=in_channels,
            base_width=base_width,
            num_stages=num_stages,
            blocks_per_stage=blocks_per_stage,
        )
        self.head = DecoderHead(
            branch_channels=self.backbone.branch_channels,
            out_channels=out_channels,
            out_activation=out_activation,
        )

    def forward(self, image: torch.Tensor, prompt: Optional[torch.Tensor] = None,
                return_features: bool = False):
        if prompt is None:
            prompt = image.new_zeros(image.shape[0], self.prompt_channels, *image.shape[2:])
        x = torch.cat([image, prompt], dim=1)
        feats = self.backbone(x)
        y = self.head(feats)
        if return_features:
            return y, feats
        return y

    @torch.no_grad()
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
