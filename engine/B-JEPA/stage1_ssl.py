#!/usr/bin/env python
"""Stage 1 — SSL PRETRAIN on TCGA (TPU preferred; the ~45 h job).

I-JEPA context/target masking + SALT (frozen-teacher latent prediction) + B-JEPA
(label-free boundary objective) + stain-jitter + Dynamic-Mask PPO mask schedule.

Checkpoints every 30 min (model + opt + sched + epoch + RNG + PPO).  Resumable on
any accelerator.  Exports ``encoder_final.pt`` (encoder f_theta* + B-JEPA boundary
head) when SSL completes — the Stage 2/3 input.

Kaggle:
    Accelerator = TPU v3-8 (or GPU).  Attach repo + state Dataset.
        !python stage1_ssl.py
    bf16 on TPU / fp16 AMP on GPU is handled by the device shim.

Env knobs:
    BJEPA_MU = 0.3        (B-JEPA weight; sweep over {0,0.3,0.75} — v3.1.1)
    BJEPA_LAMBDA = 0.5    (stain-jitter weight; 0 disables stain forward)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bjepa.config import cfg
from bjepa.data import SSLDataset, TileSource
from bjepa.masking import cosine_mask_ratio, sample_masks
from bjepa.ppo import PPOMaskScheduler
from bjepa.runtime import (DEVICE, amp_autocast, backward_step, device_info,
                           load_ckpt, make_scaler, save_ckpt, wrap_loader)
from bjepa.seeding import seed_everything
from bjepa.ssl_engine import build_ssl, ssl_step
from torch.utils.data import DataLoader


def locate_cache() -> Path:
    p = cfg.resolve_read("stage0_cache/cache_meta.json")
    if not Path(p).exists():
        raise FileNotFoundError(
            f"Stage 0 cache not found at {p}. Run stage0_prep.py first and mount "
            f"the state Dataset.")
    return Path(p).parent


def main():
    seed_everything(cfg.seed)
    cfg.mu_bjepa = float(os.environ.get("BJEPA_MU", cfg.mu_bjepa))
    cfg.lambda_stain = float(os.environ.get("BJEPA_LAMBDA", cfg.lambda_stain))
    cfg.ensure_dirs()
    print(f"[stage1] device: {device_info()}  mu={cfg.mu_bjepa} lambda={cfg.lambda_stain}")

    cache_dir = locate_cache()
    meta = json.loads((cache_dir / "cache_meta.json").read_text())
    n_cached = meta["n_cached"]
    index = pd.read_parquet(cache_dir / "tile_index.parquet")
    print(f"[stage1] cache: {cache_dir}  n_cached={n_cached}")

    src = TileSource()
    ds = SSLDataset(src, index, cache_dir, n_cached,
                    use_stain_jitter=cfg.lambda_stain > 0)
    loader = DataLoader(ds, batch_size=cfg.ssl_batch, shuffle=True,
                        num_workers=cfg.num_workers, drop_last=True, pin_memory=False)
    steps_per_epoch = max(1, len(loader))
    total_steps = steps_per_epoch * cfg.ssl_epochs

    model, opt, sched = build_ssl(arch=None, total_steps=total_steps)
    model.to(DEVICE)
    # v3.1.2 — mask schedule: PPO (default) vs cosine baseline vs fixed (7.4).
    use_ppo = cfg.ppo_enabled and cfg.mask_schedule == "ppo"
    ppo = PPOMaskScheduler() if use_ppo else None
    print(f"[stage1] mask schedule = {cfg.mask_schedule}"
          f"{' (PPO)' if use_ppo else ''}")
    scaler = make_scaler()

    ckpt = str(cfg.stage1_dir / "latest.ckpt")
    best = str(cfg.stage1_dir / "best.ckpt")
    ck = load_ckpt(ckpt, model=model, opt=opt, sched=sched, strict=True)
    start_epoch = ck["epoch"] if ck else 0
    extra = (ck.get("extra") if ck else None) or {}
    prev_loss = extra.get("prev_loss", 1.0)
    prev_grad = extra.get("prev_grad", 0.0)
    best_loss = extra.get("best_loss", float("inf"))
    if ck and ppo is not None and ck.get("ppo"):
        ppo.load_state_dict(ck["ppo"])

    tloader = wrap_loader(loader)
    last_save = time.time()
    rng = np.random.RandomState(cfg.seed + start_epoch)

    for epoch in range(start_epoch, cfg.ssl_epochs):
        # ---- PPO picks the aggregate mask ratio for this epoch ---------- #
        state = (epoch / max(1, cfg.ssl_epochs),
                 float(np.tanh(prev_loss)),
                 float(np.tanh(prev_grad)))
        if ppo is not None:
            ratio = ppo.act(state)
        elif cfg.mask_schedule == "cosine":
            ratio = cosine_mask_ratio(epoch, cfg.ssl_epochs)
        else:                                   # "fixed"
            ratio = 0.5

        model.train()
        losses, gnorms = [], []
        for batch in tloader:
            ctx_idx, tgt_idx = sample_masks(ratio, rng=rng)
            ctx_idx = ctx_idx.to(DEVICE)
            tgt_idx = tgt_idx.to(DEVICE)
            b = {k: v.to(DEVICE) for k, v in batch.items()}
            with amp_autocast():
                loss, comps = ssl_step(model, b, ctx_idx, tgt_idx,
                                       mu=cfg.mu_bjepa, lam=cfg.lambda_stain)
            gn = backward_step(loss, opt, scaler,
                               params=list(model.parameters()), max_grad_norm=5.0)
            sched.step()
            losses.append(comps["total"])
            if gn is not None:
                gnorms.append(gn)
            if time.time() - last_save > cfg.save_every_sec:
                save_ckpt(ckpt, model=model, opt=opt, sched=sched, epoch=epoch,
                          ppo=ppo, extra={"prev_loss": prev_loss, "prev_grad": prev_grad,
                                          "best_loss": best_loss})
                last_save = time.time()

        mean_loss = float(np.mean(losses)) if losses else prev_loss
        mean_grad = float(np.mean(gnorms)) if gnorms else prev_grad
        # ---- PPO reward = SSL-loss improvement (Architecture 7.4) ------- #
        reward = prev_loss - mean_loss
        if ppo is not None:
            ppo.observe(reward)
        print(f"[stage1] epoch {epoch+1}/{cfg.ssl_epochs} ratio={ratio:.2f} "
              f"loss={mean_loss:.4f} grad={mean_grad:.3f} reward={reward:+.4f}")
        prev_loss, prev_grad = mean_loss, mean_grad

        if mean_loss < best_loss:
            best_loss = mean_loss
            save_ckpt(best, model=model, epoch=epoch + 1,
                      extra={"best_loss": best_loss})
        save_ckpt(ckpt, model=model, opt=opt, sched=sched, epoch=epoch + 1,
                  ppo=ppo, extra={"prev_loss": prev_loss, "prev_grad": prev_grad,
                                  "best_loss": best_loss})

    # ---- export encoder + B-JEPA boundary head ------------------------- #
    payload = {
        "encoder": {k: v.detach().cpu().float() for k, v in model.encoder.state_dict().items()},
        "bjepa_aux": {k: v.detach().cpu().float() for k, v in model.predictor.bnd_head.state_dict().items()},
        "arch": {"enc_dim": model.encoder.dim, "enc_depth": model.encoder.depth,
                 "enc_heads": cfg.enc_heads, "pred_dim": model.predictor.pred_dim,
                 "register_tokens": model.encoder.n_register},
    }
    torch.save(payload, cfg.encoder_final)
    print(f"[stage1] DONE. exported encoder -> {cfg.encoder_final}")


if __name__ == "__main__":
    main()
