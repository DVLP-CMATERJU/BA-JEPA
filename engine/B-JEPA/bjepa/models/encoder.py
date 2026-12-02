"""Student encoder — Architecture Module 5.

A ViT-style token encoder operating on a 14x14 patch grid (224/16), so its token
positions correspond 1:1 with Phikon-v2's patch tokens for the SALT objective.

WHY A ViT (not timm TinyViT directly): I-JEPA encodes only the *visible*
(context) tokens, dropping the rest.  TinyViT's convolutional stages require a
full, dense feature grid and cannot encode an arbitrary token subset, which is
fundamental to I-JEPA-style context masking.  We therefore use a ViT student
sized to the TinyViT regime (the depth/dim/heads are exactly the Optuna search
axes from the spec).  For dense prediction (Stage 2/3) we read tokens from four
intermediate blocks and reshape them to a 14x14 grid — the standard
"frozen-ViT + All-MLP head" pattern (SegDINO/MedDINOv3).
"""
from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn

from ..config import GRID, IMG_SIZE, N_TOKENS, PATCH_SIZE


def trunc_normal_(t, std=0.02):
    nn.init.trunc_normal_(t, std=std)
    return t


class Attention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        assert dim % heads == 0, f"dim {dim} not divisible by heads {heads}"
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class JEPAEncoder(nn.Module):
    def __init__(self, dim=384, depth=12, heads=6, mlp_ratio=4.0,
                 patch_size=PATCH_SIZE, img_size=IMG_SIZE, n_register=0):
        super().__init__()
        self.dim = dim
        self.depth = depth
        self.grid = img_size // patch_size
        self.n_tokens = self.grid * self.grid
        self.n_register = int(n_register)
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_tokens, dim))
        # v3.1.2 — register tokens (Darcet et al. 2024): absorb high-norm dense
        # artifacts.  Position-free (no pos_embed), appended in attention and
        # STRIPPED before any output, so predictor/decoder interfaces are unchanged.
        # n_register == 0 -> exact pre-v3.1.2 behaviour.
        if self.n_register > 0:
            self.register_tokens = nn.Parameter(torch.zeros(1, self.n_register, dim))
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        trunc_normal_(self.pos_embed)
        if self.n_register > 0:
            trunc_normal_(self.register_tokens)
        self.apply(self._init)

    def _prepend_registers(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.n_register > 0:
            reg = self.register_tokens.expand(tokens.size(0), -1, -1)
            return torch.cat([reg, tokens], dim=1)
        return tokens

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        """B×3×H×W -> B×N×dim, with positional embeddings added."""
        x = self.patch_embed(x)                  # B×dim×grid×grid
        x = x.flatten(2).transpose(1, 2)         # B×N×dim
        return x + self.pos_embed

    def forward_context(self, x: torch.Tensor, keep_indices: torch.Tensor) -> torch.Tensor:
        """Encode only the visible (context) tokens (I-JEPA).

        keep_indices: 1D LongTensor of token ids shared across the batch.
        Returns B×len(keep)×dim.
        """
        tokens = self.patchify(x)
        ctx = tokens[:, keep_indices, :]
        r = self.n_register
        ctx = self._prepend_registers(ctx)
        for blk in self.blocks:
            ctx = blk(ctx)
        ctx = self.norm(ctx)
        return ctx[:, r:, :] if r > 0 else ctx        # strip registers

    def forward_features(self, x: torch.Tensor,
                         out_indices: Optional[List[int]] = None) -> List[torch.Tensor]:
        """Full-image forward returning B×dim×grid×grid feature maps from the
        chosen blocks (for the SegFormer head / linear probe)."""
        if out_indices is None:
            # four roughly-even depths (SegFormer expects 4 stages)
            d = self.depth
            out_indices = sorted({max(0, d // 4 - 1), max(0, d // 2 - 1),
                                  max(0, 3 * d // 4 - 1), d - 1})
        tokens = self.patchify(x)
        r = self.n_register
        tokens = self._prepend_registers(tokens)
        feats, g = [], self.grid
        for i, blk in enumerate(self.blocks):
            tokens = blk(tokens)
            if i in out_indices:
                t = self.norm(tokens) if i == self.depth - 1 else tokens
                spatial = t[:, r:, :] if r > 0 else t          # strip registers
                feats.append(spatial.transpose(1, 2).reshape(x.size(0), self.dim, g, g))
        return feats

    @property
    def feature_dim(self) -> int:
        return self.dim

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
