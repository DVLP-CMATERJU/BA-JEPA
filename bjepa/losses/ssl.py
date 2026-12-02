"""The B-JEPA objective, Eqs. (adapt), (salt), (trc), and I-JEPA block masking.

    L_adapt = L_latent + mu * L_bnd,     mu = 0.3

Both terms are evaluated at the masked target positions and weighted by the
tissue indicator w_i. The latent target is a static frozen teacher.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..config import cfg


def _weighted_mean(loss: torch.Tensor, weight: Optional[torch.Tensor]) -> torch.Tensor:
    if weight is None:
        return loss.mean()
    w = weight.clamp_min(1e-6)
    return (loss * w).sum() / w.sum()


def latent_loss(pred: torch.Tensor, target: torch.Tensor,
                weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Eq. (salt): Smooth-L1 against the layer-normalised frozen token."""
    target = F.layer_norm(target, (target.size(-1),))
    return _weighted_mean(F.smooth_l1_loss(pred, target, beta=1.0,
                                           reduction="none").mean(-1), weight)


def boundary_loss(pred: torch.Tensor, target: torch.Tensor,
                  weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Eq. (trc): tissue-weighted BCE against the hematoxylin boundary target."""
    pw = torch.tensor(cfg.ssl_pos_weight, device=pred.device, dtype=pred.dtype)
    return _weighted_mean(F.binary_cross_entropy_with_logits(
        pred, target, pos_weight=pw, reduction="none"), weight)


def cosine_mask_ratio(epoch: int, total_epochs: int) -> float:
    """Target coverage ramped 0.25 -> 0.80 with a cosine ease."""
    lo, hi = cfg.mask_ratio_lo, cfg.mask_ratio_hi
    if total_epochs <= 1:
        return hi
    prog = min(1.0, max(0.0, epoch / (total_epochs - 1)))
    return float(lo + (hi - lo) * 0.5 * (1 - math.cos(math.pi * prog)))


def _block(grid: int, scale: float, aspect: float, rng: np.random.RandomState) -> np.ndarray:
    area = scale * grid * grid
    h = max(1, min(grid, int(round(math.sqrt(area / aspect)))))
    w = max(1, min(grid, int(round(math.sqrt(area * aspect)))))
    top = rng.randint(0, grid - h + 1)
    left = rng.randint(0, grid - w + 1)
    m = np.zeros((grid, grid), bool)
    m[top:top + h, left:left + w] = True
    return m


def sample_masks(ratio: float, rng: np.random.RandomState
                 ) -> Tuple[torch.Tensor, torch.Tensor]:
    """One disjoint (context, target) index pair shared by the whole batch.

    Four target blocks cover about ``ratio`` of the grid; the context block
    excludes them, so the predictor never sees what it must predict.
    """
    grid = cfg.grid
    per_block = float(np.clip(ratio / cfg.n_target_blocks, 0.04, 0.25))
    target = np.zeros((grid, grid), bool)
    for _ in range(cfg.n_target_blocks):
        target |= _block(grid, per_block, rng.uniform(*cfg.target_aspect), rng)
    context = _block(grid, rng.uniform(*cfg.context_scale), 1.0, rng) & ~target

    ctx = np.flatnonzero(context.reshape(-1))
    tgt = np.flatnonzero(target.reshape(-1))
    if ctx.size == 0:
        free = np.flatnonzero(~target.reshape(-1))
        if free.size == 0:
            target.reshape(-1)[tgt[:max(1, tgt.size // 2)]] = False
            tgt = np.flatnonzero(target.reshape(-1))
            free = np.flatnonzero(~target.reshape(-1))
        ctx = free
    if tgt.size < 10:
        pool = np.setdiff1d(np.arange(grid * grid), ctx)
        if pool.size:
            tgt = rng.choice(pool, size=min(pool.size, 10), replace=False)
    return (torch.from_numpy(ctx.astype(np.int64)),
            torch.from_numpy(tgt.astype(np.int64)))
