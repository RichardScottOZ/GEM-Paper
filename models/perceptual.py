"""
Structure-Aware Perceptual Network (SAP-Net).

Paper (Sec. 3.3 & Fig. 1b):
    "The architecture of the structure-aware perceptual network is identical
     to that of GEM (Figure E7), with the only difference being that the base
     width c is set to 24."

    Trained on synthetic data with inputs drawn from {seismic, property, RGT}
    volumes, supervised with a segmentation task over the 3 geological structure
    categories {faults, channels, karst cavities} (+ background = 4 classes)
    using Dice + Cross-Entropy (Eq. 2).

Presets:
    - "base"  : c=24, branch_mults=(1, 4, 8), num_stages=8, blocks_per_stage=4 (94.81M params)
    - "light" : c=16, branch_mults=(1, 4, 8), num_stages=4, blocks_per_stage=3 (17.02M params)
    - "tiny"  : c=8,  branch_mults=(1, 4, 8), num_stages=2, blocks_per_stage=1 (1.11M params)
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import torch
import torch.nn as nn

from .gem import GEMGenerator


NUM_STRUCT_CLASSES = 4  # {0: background, 1: fault, 2: channel, 3: karst}

SAP_PRESETS: Dict[str, Dict[str, Any]] = {
    "base": dict(
        base_width=24,
        branch_mults=(1, 4, 8),
        num_stages=8,
        blocks_per_stage=4,
        stem_width=32,
        dec_mid_width=48,
        dec_out_width=16,
    ),
    "light": dict(
        base_width=16,
        branch_mults=(1, 4, 8),
        num_stages=4,
        blocks_per_stage=3,
        stem_width=32,
        dec_mid_width=32,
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


class StructureAwarePerceptualNet(nn.Module):
    """SAP-Net = GEM Fig. E7 generator architecture with reduced base width c."""

    def __init__(
        self,
        in_channels: int = 1,
        base_width: int = 24,
        num_classes: int = NUM_STRUCT_CLASSES,
        branch_mults: Sequence[int] = (1, 4, 8),
        num_stages: int = 8,
        blocks_per_stage: int = 4,
        stem_width: int = 32,
        dec_mid_width: int = 48,
        dec_out_width: int = 16,
        use_checkpoint: bool = False,
        return_features: bool = False,
    ):
        super().__init__()
        self.net = GEMGenerator(
            image_channels=in_channels,
            prompt_channels=0,
            out_channels=num_classes,
            base_width=base_width,
            branch_mults=branch_mults,
            num_stages=num_stages,
            blocks_per_stage=blocks_per_stage,
            stem_width=stem_width,
            dec_mid_width=dec_mid_width,
            dec_out_width=dec_out_width,
            out_activation=None,
            use_checkpoint=use_checkpoint,
        )
        self.return_features = return_features

    @classmethod
    def from_preset(cls, preset: str = "base", **overrides: Any) -> "StructureAwarePerceptualNet":
        if preset not in SAP_PRESETS:
            raise ValueError(f"Unknown SAP preset '{preset}'. Choose from {sorted(SAP_PRESETS)}")
        kwargs = dict(SAP_PRESETS[preset])
        kwargs.update(overrides)
        return cls(**kwargs)

    @classmethod
    def from_config(cls, cfg: Dict[str, Any], **overrides: Any) -> "StructureAwarePerceptualNet":
        p = cfg.get("perceptual", cfg)
        preset = p.get("preset", cfg.get("model", {}).get("preset"))
        kwargs = dict(SAP_PRESETS[preset]) if preset in SAP_PRESETS else {}
        for k in (
            "in_channels",
            "base_width",
            "num_classes",
            "branch_mults",
            "num_stages",
            "blocks_per_stage",
            "stem_width",
            "dec_mid_width",
            "dec_out_width",
            "use_checkpoint",
        ):
            if k in p and p[k] is not None:
                kwargs[k] = tuple(p[k]) if k == "branch_mults" else p[k]
        kwargs.update(overrides)
        return cls(**kwargs)

    def forward(self, x: torch.Tensor, return_features: Optional[bool] = None):
        rf = self.return_features if return_features is None else return_features
        if rf:
            return self.net(x, prompt=None, return_features=True)
        return self.net(x, prompt=None)

    @torch.no_grad()
    def freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    @torch.no_grad()
    def count_parameters(self) -> int:
        return self.net.count_parameters()
