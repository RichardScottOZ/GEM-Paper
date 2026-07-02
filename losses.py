"""
All losses for GEM.

Equations from the paper:
    Eq. 2  L_seg = 1 - Dice + CE       (segmentation, used by SAP-Net and SAP loss)
    Eq. 3  L_dis                        (relativistic discriminator loss)
    Eq. 4  L_adv                        (relativistic generator/adversarial loss)
    Eq. 5  L_SAP = L_seg(F_perc(Y_hat), S)
    Eq. 6  L_GEM = alpha * L1 + 0.01 * L_SAP + L_adv + L_LPIPS
           where alpha is cosine-annealed from 30 -> 2.0 over training.

LPIPS is a 2D metric; per the paper we compute it by randomly sampling
2D slices along all three orthogonal directions of the output volume.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Eq. 2: multi-class Dice + Cross-Entropy segmentation loss
# --------------------------------------------------------------------------- #
class DiceCELoss3D(nn.Module):
    """Sum of multi-class Dice (over softmaxed probs) + Cross-Entropy.

    Args:
        num_classes: C
        eps:         numerical stability for Dice
        ce_weight:   optional class weights for CE
    """

    def __init__(self, num_classes: int, eps: float = 1e-6,
                 ce_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.num_classes = num_classes
        self.eps = eps
        self.register_buffer("ce_weight", ce_weight if ce_weight is not None else torch.tensor(0.0))
        self.ce = nn.CrossEntropyLoss(weight=ce_weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        logits: (B, C, D, H, W) unnormalized
        target: (B, D, H, W) integer class ids in [0, C-1]
        """
        # CE part
        ce = self.ce(logits, target.long())

        # Dice part
        probs = F.softmax(logits, dim=1)
        one_hot = F.one_hot(target.long(), num_classes=self.num_classes)   # (B, D, H, W, C)
        one_hot = one_hot.permute(0, 4, 1, 2, 3).float()                    # (B, C, D, H, W)

        dims = (0, 2, 3, 4)  # sum over batch + spatial, keep class
        num = 2 * (probs * one_hot).sum(dims) + self.eps
        den = probs.sum(dims) + one_hot.sum(dims) + self.eps
        dice = 1.0 - (num / den).mean()

        return dice + ce


# --------------------------------------------------------------------------- #
# Eqs. 3 & 4: Relativistic GAN losses (LSGAN-style with relativistic average)
# --------------------------------------------------------------------------- #
class RelativisticGANLosses:
    """Least-squares relativistic average GAN losses from Eqs. (3)-(4).

    We keep this as a callable helper rather than a nn.Module because it holds
    no state.
    """

    @staticmethod
    def discriminator(c_real: torch.Tensor, c_fake: torch.Tensor) -> torch.Tensor:
        # L_dis = E[(C(Yr) - E[C(Yf)] - 1)^2 + (C(Yf) - E[C(Yr)] + 1)^2]
        r_mean = c_real.mean()
        f_mean = c_fake.mean()
        term_r = (c_real - f_mean - 1.0).pow(2).mean()
        term_f = (c_fake - r_mean + 1.0).pow(2).mean()
        return term_r + term_f

    @staticmethod
    def generator(c_real: torch.Tensor, c_fake: torch.Tensor) -> torch.Tensor:
        # L_adv = E[(C(Yf) - E[C(Yr)] - 1)^2 + (C(Yr) - E[C(Yf)] + 1)^2]
        r_mean = c_real.mean()
        f_mean = c_fake.mean()
        term_f = (c_fake - r_mean - 1.0).pow(2).mean()
        term_r = (c_real - f_mean + 1.0).pow(2).mean()
        return term_f + term_r


# --------------------------------------------------------------------------- #
# Eq. 5: Structure-Aware Perceptual (SAP) loss
# --------------------------------------------------------------------------- #
class SAPLoss(nn.Module):
    """L_SAP = L_seg(F_perc(Y_hat_dense), S)

    Notes:
      - The perceptual network F_perc is the frozen structure-aware net.
      - S is the structural label (integer class map with 3 classes:
        {fault, channel, karst}), sampled with the training example.
      - Only applies to *dense* outputs (property/RGT). For sparse outputs
        (masks) we simply skip this term at the call-site.
    """

    def __init__(self, perceptual_net: nn.Module, num_classes: int = 3):
        super().__init__()
        self.perc = perceptual_net
        self.perc.eval()
        for p in self.perc.parameters():
            p.requires_grad_(False)
        self.seg_loss = DiceCELoss3D(num_classes=num_classes)

    def forward(self, y_hat_dense: torch.Tensor, struct_label: torch.Tensor) -> torch.Tensor:
        logits = self.perc(y_hat_dense)
        return self.seg_loss(logits, struct_label)


# --------------------------------------------------------------------------- #
# LPIPS on random orthogonal slices of a 3D volume
# --------------------------------------------------------------------------- #
class SliceLPIPSLoss(nn.Module):
    """Compute LPIPS by sampling 2D slices along the 3 orthogonal directions.

    Paper: "a set of two-dimensional slices is randomly extracted along the
    three orthogonal directions of the output volume for the computation of
    LPIPS (Alex) loss."

    Args:
        n_slices_per_axis: how many random slices to sample per axis.
        net: 'alex' (paper), 'vgg', or 'squeeze' — expects `lpips` package.
    """

    def __init__(self, n_slices_per_axis: int = 2, net: str = "alex"):
        super().__init__()
        self.n = n_slices_per_axis
        self._lpips = None
        self._net_name = net

    def _lazy_init(self, device: torch.device) -> None:
        if self._lpips is None:
            try:
                import lpips
                self._lpips = lpips.LPIPS(net=self._net_name).to(device).eval()
                for p in self._lpips.parameters():
                    p.requires_grad_(False)
            except ImportError:
                # Fallback: use plain L1 in the feature space of a shallow conv
                # so the training loop still runs without the `lpips` dep.
                self._lpips = nn.Sequential(
                    nn.Conv2d(3, 16, 3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(16, 16, 3, padding=1),
                ).to(device).eval()
                for p in self._lpips.parameters():
                    p.requires_grad_(False)

    @staticmethod
    def _to_3c(x2d: torch.Tensor) -> torch.Tensor:
        # LPIPS expects (B, 3, H, W) in [-1, 1]. Our volumes are 1-channel.
        # Repeat channel and clamp/rescale to [-1, 1].
        x = x2d.clamp(-1.0, 1.0)
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return x

    def forward(self, y_hat: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        assert y_hat.dim() == 5 and y_hat.shape[1] == 1, "SliceLPIPS expects (B,1,D,H,W)"
        self._lazy_init(y_hat.device)

        B, _, D, H, W = y_hat.shape
        loss = y_hat.new_zeros(())

        # Sample n random indices per axis (axis 2=D, 3=H, 4=W)
        for axis, size in enumerate([D, H, W], start=2):
            idxs = torch.randint(0, size, (self.n,), device=y_hat.device)
            for i in idxs.tolist():
                if axis == 2:
                    a = y_hat[:, :, i, :, :]
                    b = y_true[:, :, i, :, :]
                elif axis == 3:
                    a = y_hat[:, :, :, i, :]
                    b = y_true[:, :, :, i, :]
                else:
                    a = y_hat[:, :, :, :, i]
                    b = y_true[:, :, :, :, i]
                a3 = self._to_3c(a)
                b3 = self._to_3c(b)
                if isinstance(self._lpips, nn.Sequential):
                    # Fallback path
                    loss = loss + F.l1_loss(self._lpips(a3), self._lpips(b3))
                else:
                    loss = loss + self._lpips(a3, b3).mean()

        return loss / (3 * self.n)


# --------------------------------------------------------------------------- #
# Alpha schedule for Eq. 6: cosine anneal from 30 -> 2.0
# --------------------------------------------------------------------------- #
def cosine_alpha(step: int, total_steps: int, start: float = 30.0, end: float = 2.0) -> float:
    """Cosine annealing of the L1 weight alpha across the whole finetune."""
    if total_steps <= 0:
        return end
    t = min(max(step / total_steps, 0.0), 1.0)
    return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * t))


# --------------------------------------------------------------------------- #
# Eq. 6: full GEM generator loss
# --------------------------------------------------------------------------- #
class GEMGeneratorLoss(nn.Module):
    """L_GEM = alpha * L1 + 0.01 * L_SAP + L_adv + L_LPIPS

    The SAP term is skipped for sparse targets (masks) — pass ``is_dense=False``.
    """

    def __init__(
        self,
        sap_loss: Optional[SAPLoss],
        lpips_loss: Optional[SliceLPIPSLoss],
        sap_weight: float = 0.01,
    ):
        super().__init__()
        self.sap = sap_loss
        self.lpips = lpips_loss
        self.sap_weight = sap_weight
        self.rel = RelativisticGANLosses()

    def forward(
        self,
        y_hat: torch.Tensor,
        y_true: torch.Tensor,
        c_real: torch.Tensor,
        c_fake: torch.Tensor,
        alpha: float,
        struct_label: Optional[torch.Tensor] = None,
        is_dense: bool = True,
    ):
        l1 = F.l1_loss(y_hat, y_true)
        adv = self.rel.generator(c_real, c_fake)

        sap = y_hat.new_zeros(())
        if is_dense and self.sap is not None and struct_label is not None:
            sap = self.sap(y_hat, struct_label)

        lpips_val = y_hat.new_zeros(())
        if self.lpips is not None and y_hat.shape[1] == 1:
            lpips_val = self.lpips(y_hat, y_true)

        total = alpha * l1 + self.sap_weight * sap + adv + lpips_val
        return total, {
            "L1": l1.detach(),
            "L_SAP": sap.detach(),
            "L_adv_G": adv.detach(),
            "L_LPIPS": lpips_val.detach(),
            "alpha": torch.tensor(alpha),
            "L_total": total.detach(),
        }
