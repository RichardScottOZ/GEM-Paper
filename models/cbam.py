"""
Merged CBAM block for 3D volumes (GEM variant).

Paper (Fig. E7, Appendix E):
    "we merged the spatial and channel attention mechanisms into a
     unified form, making the module more concise and computationally
     efficient."

Reference: Woo et al., CBAM: Convolutional Block Attention Module, ECCV 2018.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MergedCBAM3D(nn.Module):
    """Merged channel + spatial attention for 3D feature maps.

    Instead of the original two-stage (channel-then-spatial) design,
    we compute a single joint attention map A(C, D, H, W) that gates
    the input in one pass:

        chan_stats = concat(GAP_c(x), GMP_c(x))          -> B x 2C x 1 x 1 x 1
        chan_att   = sigmoid(MLP(chan_stats))            -> B x C  x 1 x 1 x 1
        spat_stats = concat(mean_c(x), max_c(x))         -> B x 2  x D x H x W
        spat_att   = sigmoid(Conv3D(spat_stats))         -> B x 1  x D x H x W
        A          = sigmoid(alpha * chan_att * spat_att) (broadcast merge)
        out        = x * A
    """

    def __init__(self, channels: int, reduction: int = 16, spatial_kernel: int = 7):
        super().__init__()
        hidden = max(channels // reduction, 4)

        # Channel branch (shared MLP over avg + max pooled statistics).
        self.channel_mlp = nn.Sequential(
            nn.Conv3d(channels, hidden, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden, channels, kernel_size=1, bias=True),
        )

        # Spatial branch (a single 3D conv over the [mean, max] channel-collapsed maps).
        pad = spatial_kernel // 2
        self.spatial_conv = nn.Conv3d(
            2, 1, kernel_size=spatial_kernel, padding=pad, bias=True
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # ---- Channel attention (pre-sigmoid) ----
        avg_c = F.adaptive_avg_pool3d(x, 1)
        max_c = F.adaptive_max_pool3d(x, 1)
        chan_logits = self.channel_mlp(avg_c) + self.channel_mlp(max_c)  # B, C, 1, 1, 1

        # ---- Spatial attention (pre-sigmoid) ----
        avg_s = x.mean(dim=1, keepdim=True)
        max_s = x.amax(dim=1, keepdim=True)
        spat_logits = self.spatial_conv(torch.cat([avg_s, max_s], dim=1))  # B, 1, D, H, W

        # ---- Merged gating (broadcast add before sigmoid) ----
        attn = torch.sigmoid(chan_logits + spat_logits)
        return x * attn
