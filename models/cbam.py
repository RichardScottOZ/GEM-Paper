"""
Merged 3D CBAM block for GEM (Fig. E7, right panel, Appendix E).

Paper (Fig. E7 & Appendix E):
    "we merged the spatial and channel attention mechanisms into a
     unified form, making the module more concise and computationally
     efficient."

Exact Fig. E7 structure:
    Input feature (w)
        -> Conv3d(w -> w/8, k=3) + LN + SiLU
        -> Conv3d(w/8 -> w/8, k=5) + LN + SiLU
        -> Conv3d(w/8 -> w, k=3) + Sigmoid
        -> Elementwise multiply with Input feature (w)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MergedCBAM3D(nn.Module):
    """Unified 3D spatial-channel convolutional attention gate from Fig. E7.

    Uses GroupNorm(1, hidden) as channel-preserving 3D LayerNorm without
    channel-last permutation overhead.
    """

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 4)

        self.gate = nn.Sequential(
            nn.Conv3d(channels, hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(1, hidden),
            nn.SiLU(inplace=True),
            nn.Conv3d(hidden, hidden, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(1, hidden),
            nn.SiLU(inplace=True),
            nn.Conv3d(hidden, channels, kernel_size=3, padding=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gate(x)
