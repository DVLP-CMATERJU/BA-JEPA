"""Parameter-efficient adaptation: LoRA and DoRA (Eqs. dora, params).

The backbone is frozen throughout. Only these adapters train, and after training
they fold back into the frozen weights so inference costs nothing extra.
"""
from __future__ import annotations

import math
from typing import Callable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Low-rank additive update:  W = W0 + (alpha / r) B A.

    ``A`` is Kaiming-initialised and ``B`` is zero, so the adapter is an exact
    no-op at initialisation and training departs smoothly from the pretrained
    weights rather than jumping away from them.
    """

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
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
        return self.base(x) + self.scale * (x @ self.A.t()) @ self.B.t()

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        return self.base.weight + self.scale * (self.B @ self.A)


class DoRALinear(nn.Module):
    """Weight-decomposed low-rank adaptation, Eq. (dora):

        W = m * V / ||V||_c,     V = W0 + (alpha / r) B A

    The norm is taken over the input dimension, giving one value per output
    unit, so ``m`` rescales each output row after its direction is normalised.
    Learning magnitude and direction separately is what distinguishes DoRA from
    LoRA, which learns ``W0 + (alpha/r) BA`` alone.
    """

    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16.0) -> None:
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

        # magnitude initialised to the pretrained row norms, so W == W0 at start
        self.m = nn.Parameter(base.weight.detach().norm(dim=1, keepdim=True))

    def _weight(self) -> torch.Tensor:
        V = self.base.weight + self.scale * (self.B @ self.A)
        V = V / (V.norm(dim=1, keepdim=True) + 1e-6)
        return self.m * V

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self._weight(), self.base.bias)

    @torch.no_grad()
    def merged_weight(self) -> torch.Tensor:
        return self._weight()


ADAPTERS = {"lora": LoRALinear, "dora": DoRALinear}


def is_attention_projection(name: str) -> bool:
    """True for the query, key, value and output projections of an attention
    block, and only those.

    The MLP layers (``intermediate.dense``, ``output.dense`` at block level)
    carry no ``.attention.`` component in their path, so they are excluded.
    Matches both ``ViTModel`` and ``Dinov2Model`` layouts, which name their
    submodules identically.
    """
    leaf = name.rsplit(".", 1)[-1]
    return ".attention." in name and leaf in ("query", "key", "value", "dense")


def is_student_projection(name: str) -> bool:
    """The fused ``qkv`` and output ``proj`` of each 22M student block."""
    return ".attn." in name and name.rsplit(".", 1)[-1] in ("qkv", "proj")


def apply_peft(model: nn.Module, kind: str = "dora", r: int = 8, alpha: float = 16.0,
               predicate: Callable[[str], bool] = is_attention_projection) -> int:
    """Freeze the backbone and wrap every attention projection.

    Returns the number of adapted projections: 96 for a 24-layer ViT
    (4 per block), which is the ``P`` of Eq. (params).
    """
    if kind not in ADAPTERS:
        raise ValueError(f"unknown adapter kind {kind!r}, expected one of {list(ADAPTERS)}")

    for p in model.parameters():
        p.requires_grad_(False)

    Adapter = ADAPTERS[kind]
    targets = [(n, m) for n, m in model.named_modules()
               if isinstance(m, nn.Linear) and predicate(n)]

    for name, module in targets:
        parent = model.get_submodule(name.rsplit(".", 1)[0])
        setattr(parent, name.rsplit(".", 1)[-1], Adapter(module, r, alpha))
    return len(targets)


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def theoretical_adapter_size(n_projections: int, d_in: int, d_out: int,
                             r: int, kind: str = "dora") -> int:
    """Eq. (params): sum over projections of r(d_in + d_out) + d_out.

    The trailing ``d_out`` is the DoRA magnitude vector; LoRA omits it.
    """
    per = r * (d_in + d_out) + (d_out if kind == "dora" else 0)
    return n_projections * per
