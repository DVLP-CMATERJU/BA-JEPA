"""Mixed precision and the optimiser step shared by every training loop."""
from __future__ import annotations

import contextlib
from typing import Iterable, Optional

import torch

from .config import DEVICE


def autocast():
    """fp16 autocast on GPU, a no-op on CPU."""
    if DEVICE.type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.float16)


def make_scaler() -> Optional["torch.amp.GradScaler"]:
    return torch.amp.GradScaler("cuda") if DEVICE.type == "cuda" else None


def backward_step(loss: torch.Tensor, opt: torch.optim.Optimizer, scaler=None,
                  params: Optional[Iterable[torch.nn.Parameter]] = None,
                  max_grad_norm: float = 5.0) -> Optional[float]:
    """Backward, unscale, clip, step, zero. Returns the pre-clip gradient norm."""
    params = list(params) if params is not None else None
    gnorm = None
    if scaler is not None:
        scaler.scale(loss).backward()
        if params is not None:
            scaler.unscale_(opt)
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, max_grad_norm))
        scaler.step(opt)
        scaler.update()
    else:
        loss.backward()
        if params is not None:
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, max_grad_norm))
        opt.step()
    opt.zero_grad(set_to_none=True)
    return gnorm


def warmup_cosine(warmup: int, total: int, offset: int = 1):
    """LR factor: linear warm-up to 1, then cosine decay to 0.

    ``offset=1`` for per-epoch schedules (the first epoch already trains at
    1/warmup), ``offset=0`` for the per-step stage-1 schedule.
    """
    import math

    def factor(step: int) -> float:
        if step < warmup:
            return float(step + offset) / float(warmup)
        prog = (step - warmup) / max(1, total - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
    return factor
