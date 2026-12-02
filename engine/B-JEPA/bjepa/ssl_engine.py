"""Stage 1 SSL engine: model build + one training step.

Combines the student encoder (Module 5), the two-head predictor (Module 6), and
the SALT / B-JEPA / stain losses (Module 7).  The PPO mask scheduler (7.4) lives
in the stage script; here we just consume the per-batch (context, target) masks.
"""
from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn

from .config import cfg
from .losses import bjepa_loss, salt_loss
from .models.encoder import JEPAEncoder
from .models.predictor import JEPAPredictor


class SSLModel(nn.Module):
    """Encoder + predictor bundled so a single state_dict checkpoints both.

    ``backbone='student'`` (default) is the 22M JEPAEncoder trained from scratch.
    ``backbone='phikon'`` makes the context encoder the FROZEN Phikon-v2 FM with
    DoRA/LoRA adapters (Step 2 — B-JEPA boundary-aware *adaptation* of Phikon):
    the predictor + boundary head + adapters learn; Phikon's base stays frozen and
    is the SALT anchor (the cached frozen-Phikon tokens are the target)."""

    def __init__(self, arch: Optional[Dict] = None, backbone: str = "student",
                 grad_checkpointing: bool = False, peft_kind: str = "dora",
                 peft_rank: int = 8, peft_alpha: float = 16.0):
        super().__init__()
        arch = arch or {}
        self.backbone = backbone
        if backbone == "phikon":
            from .teacher import PhikonEncoder
            self.encoder = PhikonEncoder(grad_checkpointing=grad_checkpointing)
            self.encoder.apply_peft(kind=peft_kind, r=peft_rank, alpha=peft_alpha)
        else:
            self.encoder = JEPAEncoder(
                dim=arch.get("enc_dim", cfg.enc_dim),
                depth=arch.get("enc_depth", cfg.enc_depth),
                heads=arch.get("enc_heads", cfg.enc_heads),
                mlp_ratio=arch.get("enc_mlp_ratio", cfg.enc_mlp_ratio),
                n_register=arch.get("register_tokens", cfg.register_tokens),
            )
        self.predictor = JEPAPredictor(
            enc_dim=self.encoder.dim,
            pred_dim=arch.get("pred_dim", cfg.pred_dim),
            depth=arch.get("pred_depth", cfg.pred_depth),
            heads=arch.get("pred_heads", cfg.pred_heads),
        )

    def forward(self, img, ctx_idx, tgt_idx):
        ctx = self.encoder.forward_context(img, ctx_idx)
        return self.predictor(ctx, ctx_idx, tgt_idx)


def build_ssl(arch: Optional[Dict] = None, total_steps: int = 1000,
              backbone: str = "student", grad_checkpointing: bool = False,
              peft_kind: str = "dora", peft_rank: int = 8, peft_alpha: float = 16.0):
    model = SSLModel(arch, backbone=backbone, grad_checkpointing=grad_checkpointing,
                     peft_kind=peft_kind, peft_rank=peft_rank, peft_alpha=peft_alpha)
    # Only the trainable leaves (all of the student; adapters+predictor for Phikon).
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg.ssl_lr, weight_decay=cfg.ssl_weight_decay)
    warmup = max(1, int(cfg.ssl_warmup_epochs / max(1, cfg.ssl_epochs) * total_steps))

    def lr_lambda(step):
        if step < warmup:
            return step / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    return model, opt, sched


def ssl_step(model: SSLModel, batch: Dict, ctx_idx, tgt_idx,
             mu: Optional[float] = None, lam: Optional[float] = None):
    """One forward pass -> total SSL loss + components dict.

    batch keys: img, img_jit, target (B×196×1024), bh (B×196), trc (B×196).
    """
    mu = cfg.mu_bjepa if mu is None else mu
    lam = cfg.lambda_stain if lam is None else lam
    device = batch["img"].device

    # gather teacher / boundary targets + TRC weights at the target tokens
    tgt = batch["target"][:, tgt_idx, :]                # B×Nt×1024
    bh = batch["bh"][:, tgt_idx]                        # B×Nt
    trc_w = batch["trc"][:, tgt_idx]                    # B×Nt (tissue weight)

    pred_emb, pred_bnd = model(batch["img"], ctx_idx, tgt_idx)
    L_salt = salt_loss(pred_emb, tgt, token_weight=trc_w)
    L_bnd = bjepa_loss(pred_bnd, bh, token_weight=trc_w) if mu > 0 else torch.zeros((), device=device)

    L_stain = torch.zeros((), device=device)
    if lam > 0:
        pred_emb_j, _ = model(batch["img_jit"], ctx_idx, tgt_idx)
        L_stain = salt_loss(pred_emb_j, tgt, token_weight=trc_w)

    total = L_salt + lam * L_stain + mu * L_bnd
    comps = {"salt": float(L_salt.detach()),
             "stain": float(L_stain.detach()) if lam > 0 else 0.0,
             "bjepa": float(L_bnd.detach()) if mu > 0 else 0.0,
             "total": float(total.detach())}
    return total, comps


def grad_global_norm(model: nn.Module) -> float:
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().norm(2).item()) ** 2
    return math.sqrt(total)
