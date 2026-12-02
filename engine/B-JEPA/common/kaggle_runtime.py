"""Shared device + checkpoint layer (Kaggle Execution Plan §4).

This is the heart of GPU<->TPU portability: the SAME stage code runs on either
accelerator.  Import this and never hardcode ``cuda``/``xla`` anywhere else.

Key portability rules baked in (Execution Plan §4):
  1. Save CPU + fp32; load with ``map_location="cpu"`` then ``.to(DEVICE)``.
  2. GradScaler is GPU-only and is recreated fresh each session (never saved).
  3. RNG state is checkpointed so I-JEPA masking / data order resume exactly.
  4. Everything stateful (model, optimizer, scheduler, epoch/step, RNG, PPO) is
     checkpointed.
  5. On TPU use ``xm.save`` / ``xm.optimizer_step``; the shim hides this.
"""
from __future__ import annotations

import contextlib
import os
from typing import Optional

import numpy as np
import torch

# --------------------------------------------------------------------------- #
# 1. Device shim: detect GPU vs TPU, expose a uniform API.                     #
# --------------------------------------------------------------------------- #
USE_TPU = (
    ("TPU_NAME" in os.environ)
    or ("XRT_TPU_CONFIG" in os.environ)
    or (os.environ.get("PJRT_DEVICE", "") == "TPU")
)

if USE_TPU:  # pragma: no cover - exercised only on Kaggle TPU VMs
    import torch_xla.core.xla_model as xm
    import torch_xla.distributed.parallel_loader as pl

    DEVICE = xm.xla_device()

    def wrap_loader(dl):
        return pl.MpDeviceLoader(dl, DEVICE)

    def is_master() -> bool:
        return xm.is_master_ordinal()

    def mark_step() -> None:
        xm.mark_step()

    def barrier() -> None:
        xm.rendezvous("barrier")

    autocast_dtype = torch.bfloat16     # TPU: bf16, NO GradScaler
    USE_SCALER = False
    _DEVICE_TYPE = "xla"
else:
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def wrap_loader(dl):
        return dl

    def is_master() -> bool:
        return True

    def mark_step() -> None:
        pass

    def barrier() -> None:
        pass

    autocast_dtype = torch.float16      # GPU: fp16 AMP + GradScaler
    USE_SCALER = torch.cuda.is_available()
    _DEVICE_TYPE = "cuda" if torch.cuda.is_available() else "cpu"


def amp_autocast():
    """Context manager for mixed precision on the active device."""
    if _DEVICE_TYPE == "cpu":
        return contextlib.nullcontext()
    if USE_TPU:
        return torch.autocast(device_type="xla", dtype=autocast_dtype)
    return torch.autocast(device_type="cuda", dtype=autocast_dtype)


def make_scaler():
    """GradScaler on GPU only; ``None`` on TPU/CPU (Execution Plan §4 rule 2)."""
    if not USE_SCALER:
        return None
    try:                                   # torch >= 2.4 preferred API
        return torch.amp.GradScaler("cuda")
    except (AttributeError, TypeError):    # older torch
        return torch.cuda.amp.GradScaler()


def backward_step(loss, opt, scaler=None, *, params=None,
                  max_grad_norm: Optional[float] = None) -> Optional[float]:
    """Device-agnostic backward + optimizer step + zero_grad.

    Handles GradScaler (GPU), XLA optimizer step (TPU), and optional grad clip.
    ``opt.zero_grad()`` is performed at the END so the next iteration starts
    clean.  Returns the total gradient norm when ``params`` is given (useful for
    the Dynamic-Mask PPO state), else ``None``.
    """
    clip = max_grad_norm if max_grad_norm is not None else float("inf")
    gnorm = None
    if USE_TPU:
        loss.backward()
        if params is not None:
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, clip))
        xm.optimizer_step(opt)             # XLA-aware step + mark_step
    elif scaler is not None:
        scaler.scale(loss).backward()
        if params is not None:
            scaler.unscale_(opt)
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, clip))
        scaler.step(opt)
        scaler.update()
    else:
        loss.backward()
        if params is not None:
            gnorm = float(torch.nn.utils.clip_grad_norm_(params, clip))
        opt.step()
    opt.zero_grad(set_to_none=True)
    return gnorm


# --------------------------------------------------------------------------- #
# 2. Device-AGNOSTIC checkpoint I/O.                                           #
# --------------------------------------------------------------------------- #
def save_ckpt(path, *, model, opt=None, sched=None, epoch=0, step=0,
              ppo=None, extra=None):
    """Save CPU+fp32 state.  Safe across GPU bf16/fp16 and TPU bf16."""
    payload = {
        "model": {k: v.detach().cpu().float() for k, v in model.state_dict().items()},
        "opt": opt.state_dict() if opt is not None else None,
        "sched": sched.state_dict() if sched is not None else None,
        "epoch": epoch,
        "step": step,
        "torch_rng": torch.get_rng_state(),
        "numpy_rng": np.random.get_state(),
        "ppo": ppo.state_dict() if ppo is not None else None,
        "extra": extra,
    }
    if not is_master():
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = str(path) + ".tmp"
    if USE_TPU:
        xm.save(payload, tmp)
    else:
        torch.save(payload, tmp)
    os.replace(tmp, path)                  # atomic: never leave a half-written ckpt


def load_ckpt(path, *, model, opt=None, sched=None, strict: bool = True):
    """Load a checkpoint onto the active device.  Returns the payload dict or
    ``None`` if ``path`` does not exist (i.e. a fresh start)."""
    if not os.path.exists(path):
        return None
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"], strict=strict)
    model.to(DEVICE)
    if opt is not None and ck.get("opt"):
        opt.load_state_dict(ck["opt"])
    if sched is not None and ck.get("sched"):
        sched.load_state_dict(ck["sched"])
    if ck.get("torch_rng") is not None:
        # torch RNG state must be a ByteTensor on CPU.
        rng = ck["torch_rng"]
        if not isinstance(rng, torch.ByteTensor):
            rng = rng.cpu().to(torch.uint8)
        try:
            torch.set_rng_state(rng)
        except Exception:
            pass
    if ck.get("numpy_rng") is not None:
        try:
            np.random.set_state(ck["numpy_rng"])
        except Exception:
            pass
    return ck


def device_info() -> str:
    if USE_TPU:
        return f"TPU (xla) dtype={autocast_dtype}"
    if _DEVICE_TYPE == "cuda":
        return f"GPU {torch.cuda.get_device_name(0)} dtype={autocast_dtype} scaler={USE_SCALER}"
    return "CPU (no acceleration)"
