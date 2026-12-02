"""PEFT for the Stage-3 *secondary* fine-tune regime (Architecture Module 10).

Replaces the previous LLRD + freeze->unfreeze recipe.  The pretrained encoder
base weights stay frozen; we inject low-rank adapters into each attention block's
``qkv``/``proj`` projections and train ONLY the adapters (+ the decoder/heads).
This is the same "don't overwrite what pretraining learned" philosophy that SALT
already applies to the frozen Phikon teacher — now extended to the secondary
regime — at <1% of the encoder's trainable parameters (fewer GPU-h, no two-phase
freeze schedule, no per-layer LR groups).

  * **LoRA** (Hu et al., 2021) — v3.1.1 default.
  * **DoRA** (Liu et al., ICML 2024) — v3.1.2 DEFAULT.  Weight-decomposed LoRA:
    splits each weight into a frozen *direction* (updated by LoRA B·A) and a
    trainable *magnitude* vector; ≥ LoRA at equal params, 0 inference overhead,
    strongest at low-rank / low-label (exactly the low-label curve here).
"""
from __future__ import annotations

import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Global adapter bypass.  While on, every LoRA/DoRA layer returns its frozen base
# projection, so the adapted encoder computes the ORIGINAL pretrained FM exactly.
# The in-domain JEPA objective uses this to read its frozen-teacher targets from
# the same weights (no second 303M copy of Phikon on the GPU).
_BYPASS = {"on": False}


@contextlib.contextmanager
def peft_bypass():
    """Temporarily disable all PEFT adapters (frozen-teacher forward)."""
    prev = _BYPASS["on"]
    _BYPASS["on"] = True
    try:
        yield
    finally:
        _BYPASS["on"] = prev


class LoRALinear(nn.Module):
    """Freeze a ``nn.Linear`` and add a trainable low-rank update.

    ``y = W0 x  +  (alpha / r) * (x A^T) B^T``

    ``A`` is Kaiming-initialised, ``B`` is zero-initialised, so the adapter is an
    exact no-op at init — fine-tuning departs smoothly from the SSL encoder.
    """

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        assert isinstance(base, nn.Linear)
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        self.A = nn.Parameter(torch.zeros(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _BYPASS["on"]:
            return self.base(x)
        return self.base(x) + self.scale * (x @ self.A.t()) @ self.B.t()


class DoRALinear(nn.Module):
    """Weight-decomposed LoRA (Liu et al., ICML 2024).

    ``W = m * V / ||V||``,  ``V = W0 + (alpha/r) * B A``.  ``B`` is zero-init so
    ``V = W0`` and ``m = ||W0||`` at start -> exact no-op at init.  ``m`` (one
    scalar per output channel) is the only extra parameter over LoRA (<<1%).
    """

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0):
        super().__init__()
        assert isinstance(base, nn.Linear)
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        self.A = nn.Parameter(torch.zeros(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        # magnitude = per-output-row norm of the pretrained weight (identity init)
        self.m = nn.Parameter(self.base.weight.detach().norm(dim=1, keepdim=True))  # out×1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _BYPASS["on"]:
            return self.base(x)
        V = self.base.weight + self.scale * (self.B @ self.A)        # out×in
        V = V / (V.norm(dim=1, keepdim=True) + 1e-6)
        W = self.m * V
        return F.linear(x, W, self.base.bias)


_ADAPTERS = {"lora": LoRALinear, "dora": DoRALinear}


def apply_peft(encoder: nn.Module, kind: str = "dora", r: int = 8,
               alpha: float = 16.0) -> int:
    """Freeze all encoder weights, then wrap every block's attention ``qkv`` and
    ``proj`` Linear with the chosen adapter (``kind`` in {"lora","dora"}).

    MUST be called *after* the SSL encoder weights have been loaded (the wrapper
    renames ``...qkv.weight`` -> ``...qkv.base.weight``).  Returns adapted-layer count.
    """
    Adapter = _ADAPTERS.get(kind, DoRALinear)
    for p in encoder.parameters():
        p.requires_grad_(False)
    n = 0
    for blk in encoder.blocks:
        blk.attn.qkv = Adapter(blk.attn.qkv, r, alpha)
        blk.attn.proj = Adapter(blk.attn.proj, r, alpha)
        n += 2
    return n


def apply_lora(encoder: nn.Module, r: int = 8, alpha: float = 16.0) -> int:
    """Back-compat alias for ``apply_peft(kind='lora')``."""
    return apply_peft(encoder, kind="lora", r=r, alpha=alpha)


# --------------------------------------------------------------------------- #
# PEFT for a HuggingFace ViT/DINOv2 backbone (Phikon-v2) — Step-1 'bjepa_fm'.   #
# --------------------------------------------------------------------------- #
def _is_hf_attn_linear(name: str) -> bool:
    """True for the q/k/v/out-projection Linears of a HF ViT/Dinov2 attention
    block, and ONLY those (the MLP 'intermediate.dense'/'output.dense' carry no
    leading '.attention.' so they are excluded).

    Matches both layouts identically (same submodule names):
      * ViTModel   : encoder.layer.{i}.attention.attention.{query,key,value}
                     encoder.layer.{i}.attention.output.dense
      * Dinov2Model: encoder.layer.{i}.attention.attention.{query,key,value}
                     encoder.layer.{i}.attention.output.dense
    """
    leaf = name.rsplit(".", 1)[-1]
    return ".attention." in name and leaf in ("query", "key", "value", "dense")


def apply_peft_hf(model: nn.Module, kind: str = "dora", r: int = 8,
                  alpha: float = 16.0) -> int:
    """Freeze a HuggingFace transformer backbone and wrap every attention
    projection ``Linear`` with the chosen adapter.  Returns the adapted count.

    Architecture-agnostic: walks ``named_modules`` and replaces matching Linears
    in-place via ``setattr`` on their parent, so it never assumes a fixed module
    tree (works for ViTModel, Dinov2Model, …).  The generic ``LoRALinear`` /
    ``DoRALinear`` wrap any ``nn.Linear`` (bias optional), so only this traversal
    is HF-specific — the adapter maths is shared with the student path.
    """
    Adapter = _ADAPTERS.get(kind, DoRALinear)
    for p in model.parameters():
        p.requires_grad_(False)
    # collect first (mutating during named_modules() iteration is unsafe)
    targets = [name for name, mod in model.named_modules()
               if isinstance(mod, nn.Linear) and _is_hf_attn_linear(name)]
    n = 0
    for name in targets:
        parent_name, child = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        setattr(parent, child, Adapter(getattr(parent, child), r, alpha))
        n += 1
    if n == 0:
        # The FM's attention Linears didn't match the q/k/v/dense filter — DoRA
        # would be a silent no-op (the regime collapses to a frozen probe).  Make
        # it LOUD so the result row isn't misread as a real adapter run.
        print("[lora] WARNING: apply_peft_hf wrapped 0 attention Linears — the FM's "
              "module names don't match {query,key,value,dense} under '.attention.'. "
              "DoRA is INACTIVE for this backbone; inspect model.named_modules().",
              flush=True)
    return n


def lora_trainable_params(encoder: nn.Module):
    """The only encoder params left with ``requires_grad`` after :func:`apply_peft`
    are the adapter tensors (LoRA ``A``/``B`` [+ DoRA magnitude ``m``])."""
    return [p for p in encoder.parameters() if p.requires_grad]
