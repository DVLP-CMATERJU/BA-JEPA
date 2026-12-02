"""The supervised objective, Eq. (sup):

    L = lambda_D Dice + lambda_T Tversky
      + lambda_E (BCE_contour + Dice_contour + lambda_B BoundaryDoU)
      + lambda_C softclDice + lambda_R bending

Dice and Tversky are batch-level soft scores with 1e-5 smoothing. lambda_B and
lambda_C together are the enhanced loss; lambda_R is non-zero on nuclei only.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import cfg

SMOOTH = 1e-5


def dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    p = torch.sigmoid(logits)
    return 1.0 - (2.0 * (p * target).sum() + SMOOTH) / (p.sum() + target.sum() + SMOOTH)


def tversky_loss(logits: torch.Tensor, target: torch.Tensor, alpha: float) -> torch.Tensor:
    """Eq. (tversky): alpha_T charges false positives, beta_T = 1 - alpha_T misses."""
    p = torch.sigmoid(logits)
    tp = (p * target).sum()
    fp = (p * (1 - target)).sum()
    fn = ((1 - p) * target).sum()
    return 1.0 - (tp + SMOOTH) / (tp + alpha * fp + (1.0 - alpha) * fn + SMOOTH)


def boundary_dou(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    p = torch.sigmoid(logits)
    diff = (p - target).abs().sum()
    return diff / (diff + (p * target).sum() + eps)


def _erode(x: torch.Tensor) -> torch.Tensor:
    return -F.max_pool2d(-x, kernel_size=3, stride=1, padding=1)


def _open(x: torch.Tensor) -> torch.Tensor:
    return F.max_pool2d(_erode(x), kernel_size=3, stride=1, padding=1)


def soft_skeleton(x: torch.Tensor, iters: int) -> torch.Tensor:
    skel = F.relu(x - _open(x))
    for _ in range(iters):
        x = _erode(x)
        delta = F.relu(x - _open(x))
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_cldice(logits: torch.Tensor, target: torch.Tensor, iters: int,
                eps: float = 1e-6) -> torch.Tensor:
    p = torch.sigmoid(logits)
    sk_p, sk_g = soft_skeleton(p, iters), soft_skeleton(target, iters)
    tprec = ((sk_p * target).sum() + eps) / (sk_p.sum() + eps)
    tsens = ((sk_g * p).sum() + eps) / (sk_g.sum() + eps)
    return 1.0 - 2.0 * tprec * tsens / (tprec + tsens + eps)


def bending_loss(logits: torch.Tensor) -> torch.Tensor:
    """Squared second derivatives of the foreground probability."""
    p = torch.sigmoid(logits)
    dxx = p[..., :, 2:] - 2 * p[..., :, 1:-1] + p[..., :, :-2]
    dyy = p[..., 2:, :] - 2 * p[..., 1:-1, :] + p[..., :-2, :]
    return dxx.pow(2).mean() + dyy.pow(2).mean()


class SupervisedLoss(nn.Module):
    def __init__(self, dataset: str, enhanced: Optional[bool] = None,
                 lambda_B: Optional[float] = None,
                 tversky_alpha: Optional[float] = None) -> None:
        super().__init__()
        enhanced = cfg.enhanced_loss if enhanced is None else enhanced
        self.alpha = cfg.tversky_alpha(dataset) if tversky_alpha is None else tversky_alpha
        self.lambda_B = (cfg.lambda_B if lambda_B is None else lambda_B) if enhanced else 0.0
        self.lambda_C = cfg.lambda_C if enhanced else 0.0
        self.lambda_R = cfg.lambda_R(dataset)
        self.register_buffer("pos_weight", torch.tensor(cfg.contour_pos_weight))

    def forward(self, sem: torch.Tensor, bnd: torch.Tensor,
                sem_gt: torch.Tensor, bnd_gt: torch.Tensor) -> torch.Tensor:
        loss = (cfg.lambda_D * dice_loss(sem, sem_gt)
                + cfg.lambda_T * tversky_loss(sem, sem_gt, self.alpha))
        contour = (F.binary_cross_entropy_with_logits(bnd, bnd_gt, pos_weight=self.pos_weight)
                   + dice_loss(bnd, bnd_gt))
        loss = loss + cfg.lambda_E * contour
        if self.lambda_B > 0:
            loss = loss + cfg.lambda_E * self.lambda_B * boundary_dou(bnd, bnd_gt)
        if self.lambda_C > 0:
            loss = loss + self.lambda_C * soft_cldice(sem, sem_gt, cfg.cldice_iters)
        if self.lambda_R > 0:
            loss = loss + self.lambda_R * bending_loss(sem)
        return loss
