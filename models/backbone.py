"""
HRNet-3D backbone for GEM (Fig. E7 in arXiv:2507.00419v4).

Exact Fig. E7 architecture:
  - Pure 3D convolutional network using GroupNorm + SiLU (micro-batch safe).
  - Stem:
      * Conv3d(in_c -> 32, stride=2) + GN + SiLU    (Scale 1/2)
      * Conv3d(32 -> 32, stride=2) + GN + SiLU      (Scale 1/4)
      * 4 x Bottleneck3D expanding to w = 4*c       (Scale 1/4)
  - Three parallel multi-resolution branches:
      * Scale 1/4  : w = 1 * c  (64  in base, 32  in light)
      * Scale 1/8  : w = 4 * c  (256 in base, 128 in light)
      * Scale 1/16 : w = 8 * c  (512 in base, 256 in light)
  - High-Resolution Modules (8 in base -> ~0.67B params; 4 in light -> ~67M params):
      * Per branch: blocks_per_stage ResBlock3D + MergedCBAM3D
      * Cross-scale FuseLayer with natural branch-width downsampling and
        exact-size trilinear upsampling (safe on arbitrary non-16x shapes).
  - Optional PyTorch gradient checkpointing (`use_checkpoint=True`) per HR module.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .cbam import MergedCBAM3D


# --------------------------------------------------------------------------- #
# Normalization & Building Blocks
# --------------------------------------------------------------------------- #
def make_gn(channels: int, max_groups: int = 32) -> nn.GroupNorm:
    """Choose the largest valid GroupNorm group count <= max_groups."""
    for g in (32, 16, 8, 4, 2, 1):
        if g <= max_groups and channels % g == 0:
            return nn.GroupNorm(g, channels)
    return nn.GroupNorm(1, channels)


def conv3x3x3(in_c: int, out_c: int, stride: int = 1) -> nn.Conv3d:
    return nn.Conv3d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)


class ResBlock3D(nn.Module):
    """3D residual block with GroupNorm + SiLU."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = conv3x3x3(channels, channels)
        self.norm1 = make_gn(channels)
        self.conv2 = conv3x3x3(channels, channels)
        self.norm2 = make_gn(channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        return self.act(out + x)


class Bottleneck3D(nn.Module):
    """3D ResNet bottleneck (1x1x1 -> 3x3x3 -> 1x1x1) with GroupNorm + SiLU."""

    def __init__(self, in_c: int, mid_c: int, out_c: int):
        super().__init__()
        self.conv1 = nn.Conv3d(in_c, mid_c, kernel_size=1, bias=False)
        self.norm1 = make_gn(mid_c)
        self.conv2 = conv3x3x3(mid_c, mid_c)
        self.norm2 = make_gn(mid_c)
        self.conv3 = nn.Conv3d(mid_c, out_c, kernel_size=1, bias=False)
        self.norm3 = make_gn(out_c)
        self.act = nn.SiLU(inplace=True)

        if in_c != out_c:
            self.shortcut: nn.Module = nn.Sequential(
                nn.Conv3d(in_c, out_c, kernel_size=1, bias=False),
                make_gn(out_c),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.norm1(self.conv1(x)))
        out = self.act(self.norm2(self.conv2(out)))
        out = self.norm3(self.conv3(out))
        return self.act(out + self.shortcut(x))


class Downsample3D(nn.Module):
    """Cascaded strided 3x3x3 convs stepping along branch channel widths."""

    def __init__(self, channel_path: Sequence[int]):
        super().__init__()
        assert len(channel_path) >= 2
        layers: List[nn.Module] = []
        n_steps = len(channel_path) - 1
        for k in range(n_steps):
            c_in, c_out = channel_path[k], channel_path[k + 1]
            layers.append(conv3x3x3(c_in, c_out, stride=2))
            layers.append(make_gn(c_out))
            if k < n_steps - 1:
                layers.append(nn.SiLU(inplace=True))
        self.op = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class UpsampleProj3D(nn.Module):
    """1x1x1 projection + GN followed by exact-size trilinear upsampling."""

    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv3d(in_c, out_c, kernel_size=1, bias=False),
            make_gn(out_c),
        )

    def forward(self, x: torch.Tensor, target_size: Tuple[int, int, int]) -> torch.Tensor:
        x = self.proj(x)
        if x.shape[2:] != target_size:
            x = F.interpolate(x, size=target_size, mode="trilinear", align_corners=False)
        return x


class FuseLayer(nn.Module):
    """Cross-scale multi-branch fusion (Fig. E7 middle panel).

    Each output branch j is the SiLU-activated sum of all branches i resampled
    to branch j's exact spatial resolution and channel width.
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
                    row.append(Downsample3D(self.branch_channels[i : j + 1]))
                else:  # i > j
                    row.append(UpsampleProj3D(self.branch_channels[i], self.branch_channels[j]))
            self.contrib.append(row)
        self.act = nn.SiLU(inplace=True)

    def forward(self, xs: Sequence[torch.Tensor]) -> List[torch.Tensor]:
        assert len(xs) == self.n
        outs: List[torch.Tensor] = []
        for j in range(self.n):
            target_size = xs[j].shape[2:]
            y = None
            for i in range(self.n):
                op = self.contrib[j][i]
                if i > j:
                    c = op(xs[i], target_size)
                else:
                    c = op(xs[i])
                    if c.shape[2:] != target_size:
                        c = F.interpolate(c, size=target_size, mode="trilinear", align_corners=False)
                y = c if y is None else y + c
            outs.append(self.act(y))
        return outs


class BranchStage(nn.Module):
    """One High-Resolution Module (Fig. E7): per-branch ResBlocks + CBAM + Fuse."""

    def __init__(self, branch_channels: Sequence[int], blocks_per_branch: int = 4):
        super().__init__()
        self.branches = nn.ModuleList()
        for c in branch_channels:
            layers: List[nn.Module] = [ResBlock3D(c) for _ in range(blocks_per_branch)]
            layers.append(MergedCBAM3D(c))
            self.branches.append(nn.Sequential(*layers))
        self.fuse = FuseLayer(branch_channels)

    def forward(self, *xs: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        updated = [b(x) for b, x in zip(self.branches, xs)]
        return tuple(self.fuse(updated))


# --------------------------------------------------------------------------- #
# Full HRNet-3D Backbone (Fig. E7)
# --------------------------------------------------------------------------- #
class HRNet3D(nn.Module):
    """HRNet-3D backbone matching Figure E7 of arXiv:2507.00419v4.

    Presets:
      - Base (0.67B): base_width=64, branch_mults=(1, 4, 8), num_stages=8, blocks_per_stage=4
      - Light (67M) : base_width=32, branch_mults=(1, 4, 8), num_stages=4, blocks_per_stage=3
      - SAP-Net     : base_width=24 (base) or 16 (light)

    Returns from forward:
      list of 3 feature tensors [hi (1/4), mid (1/8), lo (1/16)].
    """

    def __init__(
        self,
        in_channels: int,
        base_width: int = 64,
        branch_mults: Sequence[int] = (1, 4, 8),
        num_stages: int = 8,
        blocks_per_stage: int = 4,
        stem_width: int = 32,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        assert len(branch_mults) == 3, "HRNet3D expects 3 resolution branches (1/4, 1/8, 1/16)"
        self.in_channels = in_channels
        self.base_width = base_width
        self.branch_mults = tuple(branch_mults)
        self.branch_channels = tuple(base_width * m for m in branch_mults)
        self.use_checkpoint = use_checkpoint

        c = base_width
        stem_out = 4 * c
        w_hi, w_mid, w_lo = self.branch_channels

        # ---- Input stem (Fig. E7 top-left): 2x Conv(s=2, w=32)+GN+SiLU -> 4x Bottleneck(4c) ----
        self.stem_conv = nn.Sequential(
            conv3x3x3(in_channels, stem_width, stride=2),
            make_gn(stem_width),
            nn.SiLU(inplace=True),
            conv3x3x3(stem_width, stem_width, stride=2),
            make_gn(stem_width),
            nn.SiLU(inplace=True),
        )
        self.stem_bottlenecks = nn.Sequential(
            Bottleneck3D(stem_width, c, stem_out),
            Bottleneck3D(stem_out, c, stem_out),
            Bottleneck3D(stem_out, c, stem_out),
            Bottleneck3D(stem_out, c, stem_out),
        )

        # ---- Transition from 4c (1/4) into the 3 parallel branches [1c, 4c, 8c] ----
        self.trans_hi = nn.Sequential(
            conv3x3x3(stem_out, w_hi, stride=1),
            make_gn(w_hi),
            nn.SiLU(inplace=True),
        )
        self.trans_mid = nn.Sequential(
            conv3x3x3(stem_out, w_mid, stride=2),
            make_gn(w_mid),
            nn.SiLU(inplace=True),
        )
        self.trans_lo = nn.Sequential(
            conv3x3x3(stem_out, stem_out, stride=2),
            make_gn(stem_out),
            nn.SiLU(inplace=True),
            conv3x3x3(stem_out, w_lo, stride=2),
            make_gn(w_lo),
            nn.SiLU(inplace=True),
        )

        # ---- High-Resolution Modules ----
        self.stages = nn.ModuleList(
            [
                BranchStage(self.branch_channels, blocks_per_branch=blocks_per_stage)
                for _ in range(num_stages)
            ]
        )

    def set_checkpointing(self, enabled: bool) -> None:
        self.use_checkpoint = bool(enabled)

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        s = self.stem_bottlenecks(self.stem_conv(x))
        feats: Tuple[torch.Tensor, ...] = (
            self.trans_hi(s),
            self.trans_mid(s),
            self.trans_lo(s),
        )
        for stage in self.stages:
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                feats = grad_checkpoint(stage, *feats, use_reentrant=False)
            else:
                feats = stage(*feats)
        return list(feats)


# --------------------------------------------------------------------------- #
# Safe Pretrain -> Finetune Weight Loading Helper
# --------------------------------------------------------------------------- #
def load_pretrained_encoder(
    backbone: HRNet3D,
    encoder_state: Dict[str, torch.Tensor],
) -> Tuple[List[str], List[str]]:
    """Load a 1-channel SparK pretrained encoder into a (1 + K)-channel GEM backbone.

    PyTorch's `load_state_dict(..., strict=False)` still raises RuntimeError when
    a key exists with a different tensor shape (e.g., `stem_conv.0.weight` having
    shape [32, 1, 3, 3, 3] in SparK vs [32, 6, 3, 3, 3] in GEM). This helper copies
    the pretrained image channel(s) into `[:, :src_c]` and zero-initializes the
    prompt channels `[:, src_c:]` so zero-prompt outputs match pretraining at step 0.
    """
    adapted = dict(encoder_state)
    first_key = "stem_conv.0.weight"
    if first_key in adapted:
        src_w = adapted[first_key]
        dst_w = backbone.stem_conv[0].weight
        if src_w.shape != dst_w.shape:
            if (
                src_w.shape[0] == dst_w.shape[0]
                and src_w.shape[2:] == dst_w.shape[2:]
                and src_w.shape[1] < dst_w.shape[1]
            ):
                new_w = dst_w.detach().clone().zero_()
                new_w[:, : src_w.shape[1]] = src_w.to(dtype=dst_w.dtype, device=dst_w.device)
                adapted[first_key] = new_w
            else:
                # Incompatible base width / kernel: drop to avoid crashing
                adapted.pop(first_key)

    missing, unexpected = backbone.load_state_dict(adapted, strict=False)
    return list(missing), list(unexpected)
