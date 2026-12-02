"""Flat predictor — Architecture Module 6.

Narrow ViT predictor with two heads:
  * embedding head g_emb -> SALT (Smooth-L1 vs LN(teacher tokens))
  * boundary  head g_bnd -> B-JEPA (BCE vs H-edge occupancy)

I-JEPA mechanics: project encoded context tokens to the predictor width, add
*untied* positional embeddings, append mask tokens at the target positions, run
the transformer, and read off the target-token outputs.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..config import N_TOKENS, TEACHER_DIM
from .boundary import BoundaryAuxHead
from .encoder import Block, trunc_normal_


class JEPAPredictor(nn.Module):
    def __init__(self, enc_dim, pred_dim=384, depth=6, heads=6, mlp_ratio=4.0,
                 n_tokens=N_TOKENS, teacher_dim=TEACHER_DIM):
        super().__init__()
        self.pred_dim = pred_dim
        self.embed = nn.Linear(enc_dim, pred_dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, n_tokens, pred_dim))   # untied
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.blocks = nn.ModuleList([Block(pred_dim, heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(pred_dim)
        self.emb_head = nn.Linear(pred_dim, teacher_dim)        # SALT
        self.bnd_head = BoundaryAuxHead(pred_dim)               # B-JEPA (exported)
        trunc_normal_(self.pos_embed)
        trunc_normal_(self.mask_token, std=0.02)
        self.apply(JEPAPredictor._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, ctx_tokens: torch.Tensor, ctx_indices: torch.Tensor,
                tgt_indices: torch.Tensor):
        """
        ctx_tokens: B×Nc×enc_dim (encoder output for visible tokens)
        ctx_indices: 1D LongTensor (Nc) — token ids of the context
        tgt_indices: 1D LongTensor (Nt) — token ids of the targets
        Returns (pred_emb B×Nt×teacher_dim, pred_bnd B×Nt).
        """
        B = ctx_tokens.size(0)
        x = self.embed(ctx_tokens)                              # B×Nc×pred_dim
        x = x + self.pos_embed[:, ctx_indices, :]
        # mask tokens at target positions
        mt = self.mask_token.expand(B, tgt_indices.numel(), -1)
        mt = mt + self.pos_embed[:, tgt_indices, :]
        n_ctx = x.size(1)
        x = torch.cat([x, mt], dim=1)                           # B×(Nc+Nt)×pred_dim
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        tgt = x[:, n_ctx:, :]                                   # B×Nt×pred_dim
        return self.emb_head(tgt), self.bnd_head(tgt)
