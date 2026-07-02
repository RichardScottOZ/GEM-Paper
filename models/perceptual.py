"""
Structure-Aware Perceptual Network (SAP-Net).

Paper (Sec. 3.3):
    "The architecture of the structure-aware perceptual network is identical
     to that of GEM (Figure E7), with the only difference being that the base
     width c is set to 24."

    Trained on synthetic data with a segmentation task over 3 classes:
       {faults, channels, karst cavities}
    supervised with Dice + Cross-Entropy (Eq. 2).

At inference (used inside the SAP loss, Eq. 5), we freeze it and use it as a
feature extractor over dense predictions.
"""
from __future__ import annotations

from typing import Iterable, List, Optional

import torch
import torch.nn as nn

from .gem import GEMGenerator


NUM_STRUCT_CLASSES = 3  # {fault, channel, karst}


class StructureAwarePerceptualNet(nn.Module):
    """SAP-Net = GEM generator arch with c=24, seg head over 3 classes.

    - Input channels default to 1 (dense generator output, e.g. RGT or
      an impedance volume). During training you may want to also feed the
      seismic image alongside the target property; we expose ``in_channels``
      to make that flexible.
    - Prompt channels are set to 0 (no prompt input is used in the seg task).
    - Output is class logits, but for the SAP loss (Eq. 5) we typically
      compute softmax over class channels and compare against structural label
      S using the same segmentation loss (Dice + CE).
    """

    def __init__(self, in_channels: int = 1, base_width: int = 24,
                 num_classes: int = NUM_STRUCT_CLASSES,
                 return_features: bool = False,
                 feature_layers: Iterable[str] = ("stem", "stage_last")):
        super().__init__()
        # We piggyback on GEMGenerator but with prompt_channels=0 and softmax head off
        # (Softmax is applied inside the loss for numerical stability.)
        self.net = GEMGenerator(
            image_channels=in_channels,
            prompt_channels=0,
            out_channels=num_classes,
            base_width=base_width,
            out_activation=None,
        )
        self.return_features = return_features
        self.feature_layers = tuple(feature_layers)

    def forward(self, x: torch.Tensor, return_features: Optional[bool] = None):
        rf = self.return_features if return_features is None else return_features
        if rf:
            logits, feats = self.net(x, prompt=None, return_features=True)
            return logits, feats
        return self.net(x, prompt=None)

    # ------- helpers -------
    @torch.no_grad()
    def freeze(self) -> None:
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()
