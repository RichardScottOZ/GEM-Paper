"""
Structure-aware 3D discriminator C(.) for GEM.

Used with the relativistic GAN losses in Eqs. (3)-(4) of the paper.
The discriminator takes the concatenation of (subsurface image, target Y)
and returns an *unnormalized* confidence score per patch (PatchGAN-style).

We keep it simple and light: a strided 3D conv stack with LeakyReLU +
InstanceNorm, producing a small 3D score map.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def dblock(in_c: int, out_c: int, stride: int = 2, norm: bool = True) -> nn.Sequential:
    layers = [nn.Conv3d(in_c, out_c, kernel_size=4, stride=stride, padding=1, bias=not norm)]
    if norm:
        layers.append(nn.InstanceNorm3d(out_c, affine=True))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)


class PatchDiscriminator3D(nn.Module):
    """3D PatchGAN-style discriminator returning unnormalized scores.

    Input:  concat([image, y], dim=1)  -> (B, image_ch + y_ch, D, H, W)
    Output: (B, 1, d, h, w) real-valued confidence map (no sigmoid — the
            relativistic loss is applied to raw scores).
    """

    def __init__(self, image_channels: int = 1, y_channels: int = 1, base: int = 64, n_layers: int = 4):
        super().__init__()
        in_c = image_channels + y_channels
        layers = [dblock(in_c, base, stride=2, norm=False)]
        c = base
        for i in range(1, n_layers):
            nc = min(base * (2 ** i), 512)
            stride = 2 if i < n_layers - 1 else 1
            layers.append(dblock(c, nc, stride=stride, norm=True))
            c = nc
        layers.append(nn.Conv3d(c, 1, kernel_size=4, stride=1, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, image: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([image, y], dim=1))
