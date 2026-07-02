"""
HRNet-3D backbone for GEM (Fig. E7 in the paper).

Design choices from the paper:
  - Pure convolutional (no attention/transformer) so real 3D can fit on H20 GPUs.
  - Persistent 1/4-scale high-resolution branch, width w = 64 (base config).
  - Two additional low-resolution branches (1/8 and 1/16), widths 2w and 4w.
  - Repeated cross-scale fusion from the high-res stream into low-res branches.
  - MergedCBAM3D attention at each resolution.
  - ~0.67 B parameters in the base config (c=64).
  - Same shape family is reused for the Structure-Aware Perceptual Net (c=24).

The generator wraps this backbone with an input stem (image + prompt channels)
and a decoder head that produces a dense volumetric output.
"""
from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cbam import MergedCBAM3D


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
def conv3x3x3(in_c: int, out_c: int, stride: int = 1) -> nn.Conv3d:
    return nn.Conv3d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)


class ResBlock3D(nn.Module):
    """Standard pre-activation-style 3D residual block used in each branch."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = conv3x3x3(channels, channels)
        self.bn1 = nn.BatchNorm3d(channels)
        self.conv2 = conv3x3x3(channels, channels)
        self.bn2 = nn.BatchNorm3d(channels)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + identity)


class Downsample3D(nn.Module):
    """Strided 3x3x3 conv used to move to a lower-resolution branch."""

    def __init__(self, in_c: int, out_c: int, strides: int = 1):
        super().__init__()
        layers = []
        c = in_c
        for i in range(strides):
            next_c = out_c if i == strides - 1 else c
            layers += [conv3x3x3(c, next_c, stride=2), nn.BatchNorm3d(next_c)]
            if i < strides - 1:
                layers.append(nn.ReLU(inplace=True))
            c = next_c
        self.op = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class UpsampleProj3D(nn.Module):
    """1x1x1 conv followed by trilinear upsampling (used in fusion layers)."""

    def __init__(self, in_c: int, out_c: int, scale: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv3d(in_c, out_c, kernel_size=1, bias=False),
            nn.BatchNorm3d(out_c),
        )
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        if self.scale > 1:
            x = F.interpolate(x, scale_factor=self.scale, mode="trilinear", align_corners=False)
        return x


class FuseLayer(nn.Module):
    """Multi-branch fusion. Each output branch is the sum of contributions from
    every input branch, resampled to the target resolution and channel width.

    branch_channels: e.g. [64, 128, 256]
    Contribution i -> j :
      - i == j : identity
      - i <  j (higher-res -> lower-res) : Downsample3D (stride 2 per level)
      - i >  j (lower-res  -> higher-res) : UpsampleProj3D (scale 2**k)
    """

    def __init__(self, branch_channels: Sequence[int]):
        super().__init__()
        self.n = len(branch_channels)
        self.branch_channels = list(branch_channels)
        self.contrib = nn.ModuleList()
        for j in range(self.n):
            row = nn.ModuleList()
            for i in range(self.n):
                if i == j:
                    row.append(nn.Identity())
                elif i < j:
                    row.append(Downsample3D(branch_channels[i], branch_channels[j], strides=j - i))
                else:  # i > j
                    row.append(UpsampleProj3D(branch_channels[i], branch_channels[j], scale=2 ** (i - j)))
            self.contrib.append(row)
        self.act = nn.ReLU(inplace=True)

    def forward(self, xs: List[torch.Tensor]) -> List[torch.Tensor]:
        assert len(xs) == self.n
        outs = []
        for j in range(self.n):
            y = None
            for i in range(self.n):
                c = self.contrib[j][i](xs[i])
                y = c if y is None else y + c
            outs.append(self.act(y))
        return outs


class BranchStage(nn.Module):
    """A stage that runs `blocks_per_branch` ResBlocks + one CBAM per branch,
    then fuses across branches."""

    def __init__(self, branch_channels: Sequence[int], blocks_per_branch: int = 4):
        super().__init__()
        self.branches = nn.ModuleList()
        for c in branch_channels:
            layers: List[nn.Module] = [ResBlock3D(c) for _ in range(blocks_per_branch)]
            layers.append(MergedCBAM3D(c))
            self.branches.append(nn.Sequential(*layers))
        self.fuse = FuseLayer(branch_channels)

    def forward(self, xs: List[torch.Tensor]) -> List[torch.Tensor]:
        xs = [b(x) for b, x in zip(self.branches, xs)]
        return self.fuse(xs)


# --------------------------------------------------------------------------- #
# Full backbone
# --------------------------------------------------------------------------- #
class HRNet3D(nn.Module):
    """HRNet-3D backbone as described in Fig. E7.

    Args:
        in_channels: number of input channels to the stem (e.g., 2 = image+prompt,
            or more if extra prompt maps are stacked).
        base_width: c, the width of the persistent 1/4-scale branch (default 64
            for GEM base; 24 for the perceptual net).
        num_stages: number of BranchStages after the branches are set up.
        blocks_per_stage: how many ResBlocks per branch inside each stage.

    Returns from forward:
        list of feature maps [hi, mid, lo] at scales 1/4, 1/8, 1/16.
    """

    def __init__(
        self,
        in_channels: int,
        base_width: int = 64,
        num_stages: int = 3,
        blocks_per_stage: int = 4,
    ):
        super().__init__()
        c = base_width
        self.branch_channels = (c, 2 * c, 4 * c)

        # ---- Input stem: two strided 3x3x3 convs -> 1/4 scale ----
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, c, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(c),
            nn.ReLU(inplace=True),
            nn.Conv3d(c, c, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm3d(c),
            nn.ReLU(inplace=True),
        )

        # ---- Transitions to create low-resolution branches ----
        # After stem we have a single branch at 1/4. We progressively add
        # branches at 1/8 and 1/16 with widths 2c and 4c.
        self.trans_to_mid = Downsample3D(c, 2 * c, strides=1)
        self.trans_to_lo = Downsample3D(2 * c, 4 * c, strides=1)

        # ---- Stages (Res+CBAM per branch, then fuse) ----
        self.stages = nn.ModuleList(
            [BranchStage(self.branch_channels, blocks_per_branch=blocks_per_stage) for _ in range(num_stages)]
        )

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        # Stem -> 1/4-scale feature map at width c
        hi = self.stem(x)

        # Create mid and lo branches by cascaded downsampling (transitions).
        mid = self.trans_to_mid(hi)
        lo = self.trans_to_lo(mid)

        feats = [hi, mid, lo]
        for stage in self.stages:
            feats = stage(feats)
        return feats  # [1/4, 1/8, 1/16]
