"""The compact 22M ViT-S student of the scale-threshold study (scale-study table).

Same 14x14 token grid as Phikon-v2, so the frozen model's tokens are direct
latent targets. Four register tokens absorb high-norm artefacts; they carry no
position and are stripped from every output.
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn

from ..config import cfg


def trunc_normal_(t: torch.Tensor, std: float = 0.02) -> torch.Tensor:
    nn.init.trunc_normal_(t, std=std)
    return t


def init_weights(m: nn.Module) -> None:
    if isinstance(m, nn.Linear):
        trunc_normal_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.LayerNorm):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        attn = ((qkv[0] @ qkv[1].transpose(-2, -1)) * self.scale).softmax(dim=-1)
        return self.proj((attn @ qkv[2]).transpose(1, 2).reshape(b, n, c))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class StudentEncoder(nn.Module):
    def __init__(self, dim: Optional[int] = None, depth: Optional[int] = None,
                 heads: Optional[int] = None, mlp_ratio: Optional[float] = None,
                 n_register: Optional[int] = None) -> None:
        super().__init__()
        self.dim = dim or cfg.student_dim
        self.depth = depth or cfg.student_depth
        self.heads = heads or cfg.student_heads
        self.grid = cfg.grid
        self.n_register = cfg.student_registers if n_register is None else n_register
        self.patch_embed = nn.Conv2d(3, self.dim, cfg.patch, cfg.patch)
        self.pos_embed = nn.Parameter(torch.zeros(1, cfg.n_tokens, self.dim))
        if self.n_register > 0:
            self.register_tokens = nn.Parameter(torch.zeros(1, self.n_register, self.dim))
        self.blocks = nn.ModuleList([Block(self.dim, self.heads,
                                           mlp_ratio or cfg.student_mlp_ratio)
                                     for _ in range(self.depth)])
        self.norm = nn.LayerNorm(self.dim)
        trunc_normal_(self.pos_embed)
        if self.n_register > 0:
            trunc_normal_(self.register_tokens)
        self.apply(init_weights)

    def _with_registers(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.n_register == 0:
            return tokens
        return torch.cat([self.register_tokens.expand(tokens.size(0), -1, -1), tokens], 1)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        return self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed

    def forward_context(self, x: torch.Tensor, ctx_idx: torch.Tensor) -> torch.Tensor:
        """Encode only the visible tokens (strict I-JEPA)."""
        h = self._with_registers(self.patchify(x)[:, ctx_idx, :])
        for blk in self.blocks:
            h = blk(h)
        return self.norm(h)[:, self.n_register:, :]

    def forward_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Four token maps at evenly spaced depths; the last one is normalised."""
        d = self.depth
        taps = {max(0, d // 4 - 1), max(0, d // 2 - 1), max(0, 3 * d // 4 - 1), d - 1}
        h = self._with_registers(self.patchify(x))
        maps = []
        for i, blk in enumerate(self.blocks):
            h = blk(h)
            if i in taps:
                t = (self.norm(h) if i == d - 1 else h)[:, self.n_register:, :]
                maps.append(t.transpose(1, 2).reshape(x.size(0), self.dim,
                                                      self.grid, self.grid))
        return maps

    def probe_features(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.forward_features(x)[-1]

    def export_arch(self) -> dict:
        return {"enc_dim": self.dim, "enc_depth": self.depth, "enc_heads": self.heads,
                "register_tokens": self.n_register}
