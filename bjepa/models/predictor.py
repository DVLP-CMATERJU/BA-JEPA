"""The stage-1 predictor g_phi and its two heads (Eqs. salt, trc)."""
from __future__ import annotations

import torch
import torch.nn as nn

from ..config import cfg
from .student import Block, init_weights, trunc_normal_


class BoundaryAuxHead(nn.Module):
    """g_bnd: one boundary logit per predicted token."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc(z).squeeze(-1)


class Predictor(nn.Module):
    """Narrow ViT: context tokens plus mask tokens at the target positions, with
    positional embeddings untied from the encoder's."""

    def __init__(self, enc_dim: int) -> None:
        super().__init__()
        d = cfg.pred_dim
        self.pred_dim = d
        self.embed = nn.Linear(enc_dim, d)
        self.pos_embed = nn.Parameter(torch.zeros(1, cfg.n_tokens, d))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList([Block(d, cfg.pred_heads) for _ in range(cfg.pred_depth)])
        self.norm = nn.LayerNorm(d)
        self.emb_head = nn.Linear(d, cfg.embed_dim)
        self.bnd_head = BoundaryAuxHead(d)
        trunc_normal_(self.pos_embed)
        trunc_normal_(self.mask_token)
        self.apply(init_weights)

    def forward(self, ctx: torch.Tensor, ctx_idx: torch.Tensor, tgt_idx: torch.Tensor):
        """Returns (predicted target tokens B x Nt x 1024, boundary logits B x Nt)."""
        x = self.embed(ctx) + self.pos_embed[:, ctx_idx, :]
        m = self.mask_token.expand(ctx.size(0), tgt_idx.numel(), -1) + self.pos_embed[:, tgt_idx, :]
        x = torch.cat([x, m], dim=1)
        for blk in self.blocks:
            x = blk(x)
        tgt = self.norm(x)[:, ctx.size(1):, :]
        return self.emb_head(tgt), self.bnd_head(tgt)
