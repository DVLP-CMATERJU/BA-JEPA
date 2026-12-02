"""Losses — Architecture Module 7 (SSL) and Module 10 (fine-tune)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import cfg


# --------------------------------------------------------------------------- #
# SSL losses                                                                   #
# --------------------------------------------------------------------------- #
def salt_loss(pred_emb: torch.Tensor, target: torch.Tensor,
              token_weight: torch.Tensor = None) -> torch.Tensor:
    """SmoothL1 vs LayerNorm(teacher tokens).  LN is the collapse guard (7.1)."""
    target = F.layer_norm(target, (target.size(-1),))   # stop-grad target already
    loss = F.smooth_l1_loss(pred_emb, target, beta=1.0, reduction="none").mean(-1)  # B×N
    if token_weight is not None:
        w = token_weight.clamp_min(1e-6)
        return (loss * w).sum() / w.sum()
    return loss.mean()


def bjepa_loss(pred_bnd: torch.Tensor, target_bnd: torch.Tensor,
               token_weight: torch.Tensor = None,
               pos_weight: float = None) -> torch.Tensor:
    """BCE-with-logits vs H-edge occupancy (7.3)."""
    pos_weight = cfg.bjepa_pos_weight if pos_weight is None else pos_weight
    pw = torch.tensor(pos_weight, device=pred_bnd.device, dtype=pred_bnd.dtype)
    loss = F.binary_cross_entropy_with_logits(pred_bnd, target_bnd, pos_weight=pw,
                                              reduction="none")  # B×N
    if token_weight is not None:
        w = token_weight.clamp_min(1e-6)
        return (loss * w).sum() / w.sum()
    return loss.mean()


# --------------------------------------------------------------------------- #
# v3.1.2 boundary / topology terms (Architecture Module 9/10)                  #
# --------------------------------------------------------------------------- #
def boundary_dou(bnd_logits: torch.Tensor, bnd_gt: torch.Tensor,
                 eps: float = 1e-6) -> torch.Tensor:
    """Boundary Difference-over-Union (Sun et al., MICCAI 2023) on the boundary
    channel.  ∈[0,1]; 0 = perfect.  Puts gradient on the boundary band -> HD-95."""
    p = torch.sigmoid(bnd_logits)
    inter = (p * bnd_gt).sum()
    diff = (p - bnd_gt).abs().sum()
    return diff / (diff + inter + eps)


def _soft_erode(x):
    return -F.max_pool2d(-x, kernel_size=3, stride=1, padding=1)


def _soft_open(x):
    return F.max_pool2d(_soft_erode(x), kernel_size=3, stride=1, padding=1)


def _soft_skel(x, iters: int):
    x1 = _soft_open(x)
    skel = F.relu(x - x1)
    for _ in range(iters):
        x = _soft_erode(x)
        x1 = _soft_open(x)
        delta = F.relu(x - x1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice(sem_logits: torch.Tensor, sem_gt: torch.Tensor,
                iters: int = 3, eps: float = 1e-6) -> torch.Tensor:
    """soft-clDice (Shit et al., CVPR 2021): topology/connectivity-preserving."""
    p = torch.sigmoid(sem_logits)
    if p.dim() == 3:
        p = p.unsqueeze(1); sem_gt = sem_gt.unsqueeze(1)
    sk_p, sk_g = _soft_skel(p, iters), _soft_skel(sem_gt, iters)
    tprec = (torch.sum(sk_p * sem_gt) + eps) / (torch.sum(sk_p) + eps)
    tsens = (torch.sum(sk_g * p) + eps) / (torch.sum(sk_g) + eps)
    return 1.0 - 2.0 * tprec * tsens / (tprec + tsens + eps)


# --------------------------------------------------------------------------- #
# Fine-tune losses                                                             #
# --------------------------------------------------------------------------- #
class FineTuneLoss(nn.Module):
    """alpha*Dice + beta*Tversky + gamma*(Boundary BCE+Dice[+B-DoU]) + eps*clDice
    [+ delta*Bending].

    ``tv_alpha``/``tv_beta`` are the Tversky FP/FN weights — Optuna-searched in
    v3.1.1 (default 0.3/0.7).  ``bdou_w`` (Boundary-DoU) and ``cldice_w``
    (soft-clDice) are the v3.1.2 boundary/topology terms (default 0.0 ->
    backward-compatible; bench.train_seg passes the cfg/Optuna values).  Uses
    MONAI losses when available; falls back to pure-torch equivalents.
    """

    def __init__(self, a=1.0, b=0.5, g=0.3, d=0.0, boundary_pos_weight=10.0,
                 tv_alpha=0.3, tv_beta=0.7, bdou_w=0.0, cldice_w=0.0, cldice_iters=3):
        super().__init__()
        self.a, self.b, self.g, self.d = a, b, g, d
        self.bdou_w, self.cldice_w, self.cldice_iters = bdou_w, cldice_w, cldice_iters
        self.bce_b = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(boundary_pos_weight))
        try:
            from monai.losses import DiceLoss, TverskyLoss
            self.dice = DiceLoss(sigmoid=True, batch=True)
            self.tversky = TverskyLoss(sigmoid=True, alpha=tv_alpha, beta=tv_beta, batch=True)
            self._monai = True
        except Exception:
            self.dice = _DiceLoss()
            self.tversky = _TverskyLoss(tv_alpha, tv_beta)
            self.bnd_dice = _DiceLoss()
            self._monai = False
        if self._monai:
            from monai.losses import DiceLoss as _DL
            self.bnd_dice = _DL(sigmoid=True, batch=True)

    def set_tversky(self, alpha: float, beta: float) -> None:
        """Update the Tversky FP/FN weights in place (for per-epoch PPO-scheduled
        'dynamic Tversky').  Works for both the MONAI and pure-torch backends —
        each reads ``.alpha``/``.beta`` at forward time."""
        a, b = float(alpha), float(beta)
        try:
            self.tversky.alpha = a
            self.tversky.beta = b
        except Exception:
            pass

    def forward(self, sem_logits, bnd_logits, sem_gt, bnd_gt):
        self.bce_b.pos_weight = self.bce_b.pos_weight.to(sem_logits.device)
        L = self.a * self.dice(sem_logits, sem_gt) + self.b * self.tversky(sem_logits, sem_gt)
        L = L + self.g * (self.bce_b(bnd_logits, bnd_gt) + self.bnd_dice(bnd_logits, bnd_gt))
        if self.bdou_w > 0:
            L = L + self.g * self.bdou_w * boundary_dou(bnd_logits, bnd_gt)
        if self.cldice_w > 0:
            L = L + self.cldice_w * soft_cldice(sem_logits, sem_gt, self.cldice_iters)
        if self.d > 0:
            L = L + self.d * bending_loss(sem_logits)
        return L


class _DiceLoss(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits, target):
        p = torch.sigmoid(logits)
        num = 2 * (p * target).sum() + self.eps
        den = p.sum() + target.sum() + self.eps
        return 1 - num / den


class _TverskyLoss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7, eps=1e-6):
        super().__init__()
        self.alpha, self.beta, self.eps = alpha, beta, eps

    def forward(self, logits, target):
        p = torch.sigmoid(logits)
        tp = (p * target).sum()
        fp = (p * (1 - target)).sum()
        fn = ((1 - p) * target).sum()
        t = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        return 1 - t


def bending_loss(sem_logits: torch.Tensor) -> torch.Tensor:
    """Smoothness regulariser on the predicted probability map (nuclei).

    Penalises the squared second spatial derivative (bending energy).
    """
    p = torch.sigmoid(sem_logits)
    dxx = p[..., :, 2:] - 2 * p[..., :, 1:-1] + p[..., :, :-2]
    dyy = p[..., 2:, :] - 2 * p[..., 1:-1, :] + p[..., :-2, :]
    return (dxx.pow(2).mean() + dyy.pow(2).mean())
