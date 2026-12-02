"""
I-JEPA context + target block sampling (Architecture Module 4).

A batch-shared mask is sampled once per batch (the I-JEPA MaskCollator pattern),
so context/target token counts are uniform across the batch and the encoder /
predictor stay rectangular.  TRC is applied as a per-token loss weight on
targets (data.py provides each image's tissue mask), which honours
"concentrate SSL on tissue" while keeping batching simple.

The aggregate mask ratio ``r`` is set per epoch by the Dynamic-Mask PPO agent
(Module 7.4); it scales the total target coverage.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch

from .config import GRID, N_TOKENS, cfg


def cosine_mask_ratio(epoch: int, total_epochs: int,
                      lo: float = 0.25, hi: float = 0.80) -> float:
    """Cosine mask-ratio schedule (Architecture 7.4 honest baseline).

    Ramps the aggregate target coverage lo->hi over training with a cosine ease.
    This is the non-RL curriculum the PPO Dynamic-Mask agent must *beat* to earn
    its place (SimMIM shows random/heuristic masking is a strong baseline)."""
    if total_epochs <= 1:
        return hi
    prog = min(1.0, max(0.0, epoch / (total_epochs - 1)))
    return float(lo + (hi - lo) * 0.5 * (1 - math.cos(math.pi * prog)))


def _sample_block(grid: int, scale: float, aspect: float, rng: np.random.RandomState):
    """Return a boolean (grid,grid) mask for one rectangular block."""
    area = scale * grid * grid
    h = int(round(math.sqrt(area / aspect)))
    w = int(round(math.sqrt(area * aspect)))
    h = max(1, min(grid, h))
    w = max(1, min(grid, w))
    top = rng.randint(0, grid - h + 1)
    left = rng.randint(0, grid - w + 1)
    m = np.zeros((grid, grid), dtype=bool)
    m[top:top + h, left:left + w] = True
    return m


def sample_masks(ratio: float, grid: int = GRID, n_target: int = None,
                 rng: np.random.RandomState = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample one (context_indices, target_indices) pair for the whole batch.

    Args:
        ratio: aggregate target coverage in (0,1) — set by PPO per epoch.
    Returns:
        context_indices (LongTensor), target_indices (LongTensor) — disjoint,
        flattened token ids in [0, grid*grid).
    """
    rng = rng or np.random
    n_target = n_target or cfg.n_target_blocks
    # per-block target scale so the union ~ `ratio`
    per_block = float(np.clip(ratio / max(1, n_target), 0.04, 0.25))

    target_mask = np.zeros((grid, grid), dtype=bool)
    for _ in range(n_target):
        ar = rng.uniform(*cfg.target_aspect)
        target_mask |= _sample_block(grid, per_block, ar, rng)

    # context block, then remove target region (I-JEPA: context excludes targets)
    cscale = rng.uniform(*cfg.context_scale)
    context_mask = _sample_block(grid, cscale, 1.0, rng)
    context_mask &= ~target_mask

    flat_ctx = np.flatnonzero(context_mask.reshape(-1))
    flat_tgt = np.flatnonzero(target_mask.reshape(-1))

    # guards: ensure non-empty context and at least 10 target patches
    if flat_ctx.size == 0:
        avail = np.flatnonzero(~target_mask.reshape(-1))
        if avail.size == 0:                       # degenerate: free up some
            target_mask.reshape(-1)[flat_tgt[: max(1, flat_tgt.size // 2)]] = False
            flat_tgt = np.flatnonzero(target_mask.reshape(-1))
            avail = np.flatnonzero(~target_mask.reshape(-1))
        flat_ctx = avail
    if flat_tgt.size < 10:
        # grow targets from the complement of context
        pool = np.setdiff1d(np.arange(grid * grid), flat_ctx, assume_unique=False)
        need = min(pool.size, 10)
        flat_tgt = rng.choice(pool, size=need, replace=False) if pool.size else flat_tgt

    return (torch.from_numpy(flat_ctx.astype(np.int64)),
            torch.from_numpy(flat_tgt.astype(np.int64)))
