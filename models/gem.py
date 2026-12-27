"""
GEM generator: G(X_img, Y_part) -> Y_hat  (Eq. 1 & Fig. E7 of arXiv:2507.00419v4).

Supports both architectural presets sharing the exact Fig. E7 topology:
  - "base"  (Full paper model): c=64, widths [64, 256, 512], 8 stages x 4 blocks (~0.67B params)
  - "light" (Workstation 1/10): c=32, widths [32, 128, 256], 4 stages x 3 blocks (~67M params)
  - "tiny"  (CPU smoke tests) : c=8,  widths [8,  32,  64],  2 stages x 1 block  (1.12M params)

DecoderHead matches Fig. E7 (bottom-left):
  - Fuse layer   : concat [1/4, 1/8->1/4, 1/16->1/4] -> 1x1 proj to 4*c -> 4x Bottleneck + Up (1/2)
  - Decode layer1: Conv3(4*c -> 48) + 2x ResBlock(48) + Up (Scale=1)
  - Skip concat  : concatenate raw Scale=1 input [image, prompt] (red arrow in Fig. E7)
  - Decode layer2: Conv3(48 + in_c -> 16) + 2x ResBlock(16) (Scale=1)
  - Output layer : Conv1(16 -> out_channels) + optional activation
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import Bottleneck3D, HRNet3D, ResBlock3D, conv3x3x3, make_gn


GEM_PRESETS: Dict[str, Dict[str, Any]] = {
    "base": dict(
        base_width=64,
        branch_mults=(1, 4, 8),
        num_stages=8,
        blocks_per_stage=4,
        stem_width=32,
        dec_mid_width=48,
        dec_out_width=16,
    ),
    "light": dict(
        base_width=32,
        branch_mults=(1, 4, 8),
        num_stages=4,
        blocks_per_stage=3,
        stem_width=32,
        dec_mid_width=48,
        dec_out_width=16,
    ),
    "tiny": dict(
        base_width=8,
        branch_mults=(1, 4, 8),
        num_stages=2,
        blocks_per_stage=1,
        stem_width=16,
        dec_mid_width=16,
        dec_out_width=8,
    ),
}


class DecoderHead(nn.Module):
    """Fig. E7 decoder: Fuse(4c, 4xBottleneck) -> Decode(48) -> SkipConcat -> Decode(16) -> Out."""

    def __init__(
        self,
        branch_channels: Sequence[int],
        in_channels: int,
        base_width: int,
        out_channels: int,
        dec_mid_width: int = 48,
        dec_out_width: int = 16,
        out_activation: Optional[str] = None,
    ):
        super().__init__()
        fuse_w = 4 * base_width
        total_branch_c = sum(branch_channels)

        # ---- Fuse layer: w = 4*c, 4x Bottleneck + Up -> Scale 1/2 ----
        self.fuse_proj = nn.Sequential(
            nn.Conv3d(total_branch_c, fuse_w, kernel_size=1, bias=False),
            make_gn(fuse_w),
            nn.SiLU(inplace=True),
        )
        self.fuse_bottlenecks = nn.Sequential(
            Bottleneck3D(fuse_w, base_width, fuse_w),
            Bottleneck3D(fuse_w, base_width, fuse_w),
            Bottleneck3D(fuse_w, base_width, fuse_w),
            Bottleneck3D(fuse_w, base_width, fuse_w),
        )

        # ---- Decode layer 1: w = 48, 2x ResBlock + Up -> Scale 1 ----
        self.decode1 = nn.Sequential(
            conv3x3x3(fuse_w, dec_mid_width),
            make_gn(dec_mid_width),
            nn.SiLU(inplace=True),
            ResBlock3D(dec_mid_width),
            ResBlock3D(dec_mid_width),
        )

        # ---- Decode layer 2: Concat(skip) -> w = 16, 2x ResBlock (Scale 1) ----
        self.decode2 = nn.Sequential(
            conv3x3x3(dec_mid_width + in_channels, dec_out_width),
            make_gn(dec_out_width),
            nn.SiLU(inplace=True),
            ResBlock3D(dec_out_width),
            ResBlock3D(dec_out_width),
        )

        self.out_conv = nn.Conv3d(dec_out_width, out_channels, kernel_size=1)

        if out_activation is None:
            self.out_act: nn.Module = nn.Identity()
        elif out_activation == "sigmoid":
            self.out_act = nn.Sigmoid()
        elif out_activation == "tanh":
            self.out_act = nn.Tanh()
        elif out_activation == "softmax":
            self.out_act = nn.Softmax(dim=1)
        else:
            raise ValueError(f"Unknown out_activation: {out_activation}")

    def forward(
        self,
        feats: Sequence[torch.Tensor],
        skip_input: torch.Tensor,
    ) -> torch.Tensor:
        hi, mid, lo = feats
        full_size = skip_input.shape[2:]
        half_size: Tuple[int, int, int] = tuple(max(1, (s + 1) // 2) for s in full_size)

        mid_up = F.interpolate(mid, size=hi.shape[2:], mode="trilinear", align_corners=False)
        lo_up = F.interpolate(lo, size=hi.shape[2:], mode="trilinear", align_corners=False)
        x = torch.cat([hi, mid_up, lo_up], dim=1)

        # Fuse at 1/4 -> upsample to 1/2
        x = self.fuse_bottlenecks(self.fuse_proj(x))
        x = F.interpolate(x, size=half_size, mode="trilinear", align_corners=False)

        # Decode at 1/2 -> upsample to Scale=1
        x = self.decode1(x)
        x = F.interpolate(x, size=full_size, mode="trilinear", align_corners=False)

        # Full-resolution skip concatenation from Input layer (Fig. E7)
        x = torch.cat([x, skip_input], dim=1)
        x = self.decode2(x)
        return self.out_act(self.out_conv(x))


class GEMGenerator(nn.Module):
    """The GEM generator G(X_img, Y_part) -> Y_hat.

    Use `GEMGenerator.from_preset("light")` (~67M params) or
    `GEMGenerator.from_preset("base")` (~0.67B params) for the two standard scales.
    """

    def __init__(
        self,
        image_channels: int = 1,
        prompt_channels: int = 5,
        out_channels: int = 1,
        base_width: int = 64,
        branch_mults: Sequence[int] = (1, 4, 8),
        num_stages: int = 8,
        blocks_per_stage: int = 4,
        stem_width: int = 32,
        dec_mid_width: int = 48,
        dec_out_width: int = 16,
        out_activation: Optional[str] = None,
        use_checkpoint: bool = False,
    ):
        super().__init__()
        self.image_channels = image_channels
        self.prompt_channels = prompt_channels
        in_channels = image_channels + prompt_channels

        self.backbone = HRNet3D(
            in_channels=in_channels,
            base_width=base_width,
            branch_mults=branch_mults,
            num_stages=num_stages,
            blocks_per_stage=blocks_per_stage,
            stem_width=stem_width,
            use_checkpoint=use_checkpoint,
        )
        self.head = DecoderHead(
            branch_channels=self.backbone.branch_channels,
            in_channels=in_channels,
            base_width=base_width,
            out_channels=out_channels,
            dec_mid_width=dec_mid_width,
            dec_out_width=dec_out_width,
            out_activation=out_activation,
        )

    @classmethod
    def from_preset(cls, preset: str = "base", **overrides: Any) -> "GEMGenerator":
        if preset not in GEM_PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Choose from {sorted(GEM_PRESETS)}")
        kwargs = dict(GEM_PRESETS[preset])
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], **overrides: Any) -> "GEMGenerator":
        m = cfg.get("model", cfg)
        preset = m.get("preset")
        kwargs = dict(GEM_PRESETS[preset]) if preset in GEM_PRESETS else {}
        for k in (
            "image_channels",
            "prompt_channels",
            "out_channels",
            "base_width",
            "branch_mults",
            "num_stages",
            "blocks_per_stage",
            "stem_width",
            "dec_mid_width",
            "dec_out_width",
            "out_activation",
            "use_checkpoint",
        ):
            if k in m and m[k] is not None:
                kwargs[k] = tuple(m[k]) if k == "branch_mults" else m[k]
        kwargs.update(overrides)
        return cls(**kwargs)

    def set_checkpointing(self, enabled: bool) -> None:
        self.backbone.set_checkpointing(enabled)

    def forward(
        self,
        image: torch.Tensor,
        prompt: Optional[torch.Tensor] = None,
        return_features: bool = False,
    ):
        if prompt is None and self.prompt_channels > 0:
            prompt = image.new_zeros(image.shape[0], self.prompt_channels, *image.shape[2:])
        x = torch.cat([image, prompt], dim=1) if prompt is not None else image
        feats = self.backbone(x)
        y = self.head(feats, skip_input=x)
        if return_features:
            return y, feats
        return y

    @torch.no_grad()
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
