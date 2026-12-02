"""Stage 1: B-JEPA on unlabelled TCGA-UT tiles, Eq. (adapt).

    L = L_latent + mu L_bnd (+ lambda_stain L_latent(stain-jittered view))

``target="fm"``: context encoder = frozen Phikon-v2 + DoRA; only the adapters
and the predictor learn; cosine mask schedule; no stain view. Exports
``adapted_phikon.pt`` (the input of (c) and (d')).

``target="student"``: the 22M encoder trained from scratch with the PPO mask
schedule and the stain view (lambda 0.5). Exports ``encoder_final.pt``.

The optimiser steps per batch with a linear warm-up and cosine decay; a
checkpoint is written every epoch and training resumes from it.
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..config import DEVICE, cfg, set_seed
from ..datasets.loaders import TileSource
from ..losses.ssl import boundary_loss, cosine_mask_ratio, latent_loss, sample_masks
from ..models.encoder import FoundationEncoder
from ..models.predictor import Predictor
from ..models.segmodel import adapter_signature
from ..models.student import StudentEncoder
from ..runtime import autocast, backward_step, make_scaler, warmup_cosine
from .ppo import PPOMaskScheduler
from .stage0_cache import CachedSSLDataset

RECIPES = {
    "fm": dict(epochs="ssl_epochs", batch="ssl_batch", stain=0.0, schedule="cosine",
               out="adapter_path", ckpt="latest_fm.ckpt"),
    "student": dict(epochs="student_ssl_epochs", batch="student_ssl_batch",
                    stain="lambda_stain", schedule="ppo", out="student_path",
                    ckpt="latest.ckpt"),
}


class SSLModel(nn.Module):
    def __init__(self, target: str) -> None:
        super().__init__()
        if target == "fm":
            self.encoder = FoundationEncoder(grad_checkpointing=True)
            self.encoder.apply_peft(cfg.peft, cfg.rank, cfg.alpha)
        else:
            self.encoder = StudentEncoder()
        self.predictor = Predictor(self.encoder.dim)

    def forward(self, img, ctx_idx, tgt_idx):
        return self.predictor(self.encoder.forward_context(img, ctx_idx), ctx_idx, tgt_idx)


def ssl_step(model: SSLModel, batch: Dict[str, torch.Tensor], ctx_idx, tgt_idx,
             mu: float, lam: float):
    tgt = batch["target"][:, tgt_idx, :]
    bh = batch["bh"][:, tgt_idx]
    w = batch["trc"][:, tgt_idx]
    pred_emb, pred_bnd = model(batch["img"], ctx_idx, tgt_idx)
    l_lat = latent_loss(pred_emb, tgt, w)
    zero = torch.zeros((), device=l_lat.device)
    l_bnd = boundary_loss(pred_bnd, bh, w) if mu > 0 else zero
    l_stain = zero
    if lam > 0:
        l_stain = latent_loss(model(batch["img_jit"], ctx_idx, tgt_idx)[0], tgt, w)
    total = l_lat + lam * l_stain + mu * l_bnd
    return total, {"latent": float(l_lat.detach()), "boundary": float(l_bnd.detach()),
                   "stain": float(l_stain.detach()), "total": float(total.detach())}


def export(model: SSLModel, target: str, path: str, mu: float) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    aux = {k: v.detach().cpu().float()
           for k, v in model.predictor.bnd_head.state_dict().items()}
    if target == "fm":
        adapter = {k: v.detach().cpu().float()
                   for k, v in model.encoder.named_parameters() if v.requires_grad}
        payload = {"adapter": adapter, "bjepa_aux": aux, "sig": adapter_signature(adapter),
                   "arch": {"peft_kind": cfg.peft, "lora_rank": cfg.rank,
                            "lora_alpha": cfg.alpha, "pred_dim": cfg.pred_dim,
                            "mu_bjepa": float(mu), "backbone": "phikon"}}
    else:
        payload = {"encoder": {k: v.detach().cpu().float()
                               for k, v in model.encoder.state_dict().items()},
                   "bjepa_aux": aux,
                   "arch": {**model.encoder.export_arch(), "pred_dim": cfg.pred_dim,
                            "mu_bjepa": float(mu)}}
    torch.save(payload, path + ".tmp")
    os.replace(path + ".tmp", path)
    return path


def train_stage1(target: str = "fm", source: Optional[TileSource] = None,
                 epochs: Optional[int] = None, mu: Optional[float] = None,
                 out_path: Optional[str] = None, seed: int = 0) -> str:
    recipe = RECIPES[target]
    epochs = epochs or getattr(cfg, recipe["epochs"])
    batch = getattr(cfg, recipe["batch"])
    lam = recipe["stain"] if isinstance(recipe["stain"], float) else getattr(cfg, recipe["stain"])
    mu = cfg.mu if mu is None else mu
    out_path = out_path or getattr(cfg, recipe["out"])
    set_seed(seed)

    ds = CachedSSLDataset(source or TileSource(), jitter=lam > 0)
    loader = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=cfg.num_workers,
                        drop_last=True)
    steps = max(1, len(loader))
    total_steps = steps * epochs
    warmup = max(1, int(min(10, max(1, epochs // 10)) / max(1, epochs) * total_steps))

    model = SSLModel(target).to(DEVICE)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=cfg.ssl_lr, weight_decay=cfg.ssl_weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, warmup_cosine(warmup, total_steps, offset=0))
    scaler = make_scaler()
    ppo = PPOMaskScheduler() if recipe["schedule"] == "ppo" else None

    ckpt = os.path.join(cfg.ssl_dir, recipe["ckpt"])
    start, prev_loss, prev_grad = 0, 1.0, 0.0
    if os.path.exists(ckpt):
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=False)
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        if ppo is not None:
            ppo.load_state_dict(ck.get("ppo"))
        start, prev_loss, prev_grad = ck["epoch"], ck["prev_loss"], ck["prev_grad"]
        print(f"[stage1] resumed {target} at epoch {start}", flush=True)

    print(f"[stage1] {target}: {len(ds)} tiles, {epochs} ep, batch {batch}, mu={mu}, "
          f"lambda_stain={lam}, schedule={recipe['schedule']}, "
          f"trainable {sum(p.numel() for p in trainable) / 1e6:.2f}M", flush=True)

    rng = np.random.RandomState(seed + start)
    for epoch in range(start, epochs):
        state = (epoch / max(1, epochs),
                 float(np.tanh(np.nan_to_num(prev_loss, nan=1.0, posinf=1.0, neginf=0.0))),
                 float(np.tanh(np.nan_to_num(prev_grad, nan=0.0, posinf=1.0, neginf=0.0))))
        ratio = (ppo.act(state) if ppo is not None
                 else cosine_mask_ratio(epoch, epochs))
        model.train()
        losses, gnorms, parts = [], [], []
        for batch_ in loader:
            ctx_idx, tgt_idx = sample_masks(ratio, rng)
            ctx_idx, tgt_idx = ctx_idx.to(DEVICE), tgt_idx.to(DEVICE)
            b = {k: v.to(DEVICE) for k, v in batch_.items()}
            with autocast():
                loss, comps = ssl_step(model, b, ctx_idx, tgt_idx, mu, lam)
            gn = backward_step(loss, opt, scaler, params=list(model.parameters()),
                               max_grad_norm=cfg.grad_clip)
            sched.step()
            losses.append(comps["total"])
            parts.append(comps)
            if gn is not None and np.isfinite(gn):
                gnorms.append(gn)
        mean_loss = float(np.mean(losses)) if losses else prev_loss
        mean_grad = float(np.mean(gnorms)) if gnorms else prev_grad
        if ppo is not None:
            ppo.observe(prev_loss - mean_loss)
        prev_loss, prev_grad = mean_loss, mean_grad
        avg = {k: float(np.mean([p[k] for p in parts])) for k in parts[0]} if parts else {}
        print(f"[stage1] epoch {epoch + 1}/{epochs} ratio={ratio:.2f} "
              + " ".join(f"{k}={v:.4f}" for k, v in avg.items()), flush=True)
        os.makedirs(cfg.ssl_dir, exist_ok=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "ppo": ppo.state_dict() if ppo is not None else None,
                    "epoch": epoch + 1, "prev_loss": prev_loss, "prev_grad": prev_grad},
                   ckpt)

    path = export(model, target, out_path, mu)
    print(f"[stage1] exported {path} ({os.path.getsize(path) / 1e6:.1f} MB)", flush=True)
    return path
