"""
All losses for GEM (arXiv:2507.00419v4).

Equations from the paper:
    Eq. 2  L_seg = 1 - Dice + CE       (segmentation, used by SAP-Net and SAP loss)
    Eq. 3  L_dis                        (relativistic discriminator loss)
    Eq. 4  L_adv                        (relativistic generator/adversarial loss)
    Eq. 5  L_SAP = L_seg(F_perc(Y_hat), S)
    Eq. 6  L_GEM = alpha * L1 + 0.01 * L_SAP + L_adv + L_LPIPS
           where alpha is cosine-annealed from 30 -> 2.0 over training.

Supports both homogeneous batches (`is_dense: bool`) and unified multi-task
mixed batches (`is_dense: torch.Tensor` of shape `(B,)`), selectively applying
L_SAP and L_LPIPS only to dense items (RGT / property) per Figure 1c.
"""
from __future__ import annotations

import math
import warnings
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Eq. 2: multi-class Dice + Cross-Entropy segmentation loss
# --------------------------------------------------------------------------- #
class DiceCELoss3D(nn.Module):
    """Sum of multi-class Dice (over softmaxed probs) + Cross-Entropy (AMP-safe FP32)."""

    def __init__(
        self,
        num_classes: int = 4,
        eps: float = 1e-6,
        ce_weight: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.eps = eps
        self.ce = nn.CrossEntropyLoss(weight=ce_weight)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Compute segmentation loss in float32 for numerical stability under AMP
        logits_f = logits.float()
        target_l = target.long()
        ce = self.ce(logits_f, target_l)

        probs = F.softmax(logits_f, dim=1)
        one_hot = F.one_hot(target_l, num_classes=self.num_classes)         # (B, D, H, W, C)
        one_hot = one_hot.permute(0, 4, 1, 2, 3).float()                    # (B, C, D, H, W)

        dims = (0, 2, 3, 4)
        num = 2.0 * (probs * one_hot).sum(dims) + self.eps
        den = probs.sum(dims) + one_hot.sum(dims) + self.eps
        dice = 1.0 - (num / den).mean()

        return dice + ce


# --------------------------------------------------------------------------- #
# Eqs. 3 & 4: Relativistic GAN losses (RaLSGAN)
# --------------------------------------------------------------------------- #
class RelativisticGANLosses:
    """Least-squares relativistic average GAN losses from Eqs. (3)-(4)."""

    @staticmethod
    def discriminator(c_real: torch.Tensor, c_fake: torch.Tensor) -> torch.Tensor:
        r = c_real.float()
        f = c_fake.float()
        r_mean = r.mean()
        f_mean = f.mean()
        return (r - f_mean - 1.0).pow(2).mean() + (f - r_mean + 1.0).pow(2).mean()

    @staticmethod
    def generator(c_real: torch.Tensor, c_fake: torch.Tensor) -> torch.Tensor:
        r = c_real.float()
        f = c_fake.float()
        r_mean = r.mean()
        f_mean = f.mean()
        return (f - r_mean - 1.0).pow(2).mean() + (r - f_mean + 1.0).pow(2).mean()


# --------------------------------------------------------------------------- #
# Eq. 5: Structure-Aware Perceptual (SAP) loss
# --------------------------------------------------------------------------- #
class SAPLoss(nn.Module):
    """L_SAP = L_seg(F_perc(Y_hat_dense), S)."""

    def __init__(self, perceptual_net: nn.Module, num_classes: int = 4):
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
    """Compute LPIPS by sampling 2D slices along the 3 orthogonal directions."""

    def __init__(self, n_slices_per_axis: int = 2, net: str = "alex"):
        super().__init__()
        self.n = n_slices_per_axis
        self._lpips = None
        self._net_name = net
        self._warned_fallback = False

    def _lazy_init(self, device: torch.device) -> None:
        if self._lpips is None:
            try:
                import lpips
                self._lpips = lpips.LPIPS(net=self._net_name).to(device).eval()
                for p in self._lpips.parameters():
                    p.requires_grad_(False)
            except ImportError:
                if not self._warned_fallback:
                    warnings.warn(
                        "Package `lpips` is not installed; SliceLPIPSLoss is falling back "
                        "to an untrained 2-layer Conv2d feature L1 proxy. Install `lpips` "
                        "(`pip install lpips`) for real paper-faithful training.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    self._warned_fallback = True
                self._lpips = nn.Sequential(
                    nn.Conv2d(3, 16, 3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(16, 16, 3, padding=1),
                ).to(device).eval()
                for p in self._lpips.parameters():
                    p.requires_grad_(False)

    @staticmethod
    def _rescale_pair_to_3c(a2d: torch.Tensor, b2d: torch.Tensor):
        a2d = a2d.float()
        b2d = b2d.float()
        b_min = b2d.amin(dim=(1, 2, 3), keepdim=True)
        b_max = b2d.amax(dim=(1, 2, 3), keepdim=True)
        scale = (b_max - b_min).clamp_min(1e-5)

        a_norm = (2.0 * (a2d - b_min) / scale - 1.0).clamp(-2.0, 2.0)
        b_norm = 2.0 * (b2d - b_min) / scale - 1.0

        if a_norm.shape[1] == 1:
            a_norm = a_norm.repeat(1, 3, 1, 1)
            b_norm = b_norm.repeat(1, 3, 1, 1)

        h, w = a_norm.shape[2], a_norm.shape[3]
        if h < 32 or w < 32:
            target = (max(h, 32), max(w, 32))
            a_norm = F.interpolate(a_norm, size=target, mode="bilinear", align_corners=False)
            b_norm = F.interpolate(b_norm, size=target, mode="bilinear", align_corners=False)
        return a_norm, b_norm

    def forward(self, y_hat: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
        assert y_hat.dim() == 5 and y_hat.shape[1] == 1, "SliceLPIPS expects (B,1,D,H,W)"
        self._lazy_init(y_hat.device)

        _, _, D, H, W = y_hat.shape
        loss = y_hat.new_zeros((), dtype=torch.float32)

        for axis, size in enumerate([D, H, W], start=2):
            idxs = torch.randint(0, size, (self.n,), device=y_hat.device)
            for i in idxs.tolist():
                if axis == 2:
                    a, b = y_hat[:, :, i, :, :], y_true[:, :, i, :, :]
                elif axis == 3:
                    a, b = y_hat[:, :, :, i, :], y_true[:, :, :, i, :]
                else:
                    a, b = y_hat[:, :, :, :, i], y_true[:, :, :, :, i]
                a3, b3 = self._rescale_pair_to_3c(a, b)
                with torch.amp.autocast(device_type=y_hat.device.type, enabled=False):
                    if isinstance(self._lpips, nn.Sequential):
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
# Eq. 6: full GEM generator loss (supports mixed dense/sparse batches)
# --------------------------------------------------------------------------- #
class GEMGeneratorLoss(nn.Module):
    """L_GEM = alpha * L1 + 0.01 * L_SAP + L_adv + L_LPIPS

    Per Fig. 1c, SAP and LPIPS are applied ONLY to dense items (RGT / property).
    Pass `is_dense` as either a Python bool or a `(B,)` boolean tensor for
    unified multi-task batches containing both mask and dense targets.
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
        is_dense: Union[bool, torch.Tensor] = True,
    ):
        l1 = F.l1_loss(y_hat.float(), y_true.float())
        adv = self.rel.generator(c_real, c_fake)

        # Resolve which batch items are dense (RGT / property) vs sparse (masks)
        if isinstance(is_dense, torch.Tensor):
            dense_idx = torch.nonzero(is_dense.to(y_hat.device), as_tuple=False).view(-1)
            has_dense = dense_idx.numel() > 0
            dense_frac = float(dense_idx.numel()) / max(1, y_hat.shape[0])
        else:
            dense_idx = None
            has_dense = bool(is_dense)
            dense_frac = 1.0 if has_dense else 0.0

        sap = y_hat.new_zeros((), dtype=torch.float32)
        lpips_val = y_hat.new_zeros((), dtype=torch.float32)

        if has_dense:
            yh_d = y_hat[dense_idx] if dense_idx is not None else y_hat
            yt_d = y_true[dense_idx] if dense_idx is not None else y_true
            sl_d = (
                struct_label[dense_idx]
                if (struct_label is not None and dense_idx is not None)
                else struct_label
            )

            if self.sap is not None and sl_d is not None:
                sap = self.sap(yh_d, sl_d) * dense_frac
            if self.lpips is not None and yh_d.shape[1] == 1:
                lpips_val = self.lpips(yh_d, yt_d) * dense_frac

        total = alpha * l1 + self.sap_weight * sap + adv + lpips_val
        return total, {
            "L1": l1.detach(),
            "L_SAP": sap.detach(),
            "L_adv_G": adv.detach(),
            "L_LPIPS": lpips_val.detach(),
            "alpha": torch.tensor(alpha),
            "L_total": total.detach(),
        }
