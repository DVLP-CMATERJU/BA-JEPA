#!/usr/bin/env python
"""Stage 2 — ARCHITECTURE SEARCH (proxy labels, GPU).

Optuna NSGA-II + (ASHA-style short budgets) over the student/decoder/loss-weight
search space -> (Dice, IoU, FLOPs, Params) Pareto front.  Resumable trial-by-trial
via a SQLite study (Execution Plan §6).

NOTE on pruning: Optuna pruners are not supported for multi-objective studies, so
we emulate ASHA with a short fixed budget (cfg.optuna_proxy_epochs) per trial —
most weak configs are cheap to evaluate and the population-based NSGA-II sampler
does the heavy lifting.

Kaggle:
    Accelerator = GPU.  Attach repo + state Dataset (with Stage 1 encoder).
        !python stage2_optuna.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import optuna
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bjepa.arch import count_flops, count_params, sample_arch
from bjepa.bench import evaluate, make_loader
from bjepa.config import cfg
from bjepa.data import SegDataset, discover_pairs
from bjepa.losses import FineTuneLoss
from bjepa.models.segmodel import build_segmodel
from bjepa.runtime import (DEVICE, amp_autocast, backward_step, device_info,
                           make_scaler, wrap_loader)
from bjepa.seeding import seed_everything


def get_proxy_loaders():
    """MoNuSeg + GlaS train splits if configured (env BJEPA_PROXY_*), else
    synthetic toy data so the search still runs end-to-end."""
    import os
    img_dir = os.environ.get("BJEPA_PROXY_IMG", "")
    mask_dir = os.environ.get("BJEPA_PROXY_MASK", "")
    if img_dir and mask_dir:
        pairs = discover_pairs(img_dir, mask_dir)
        n_val = max(1, len(pairs) // 5)
        train = SegDataset(pairs=pairs[n_val:], train=True)
        val = SegDataset(pairs=pairs[:n_val], train=False)
    else:
        print("[stage2] no proxy dirs set -> synthetic proxy data")
        train = SegDataset(mode="synthetic", n_synth=32, train=True)
        val = SegDataset(mode="synthetic", n_synth=12, train=False)
    return (make_loader(train, cfg.ft_batch, True),
            make_loader(val, cfg.ft_batch, False))


def load_ssl_encoder_state(enc_dim: int):
    p = Path(cfg.resolve_read("stage1_ssl/encoder_final.pt"))
    if not p.exists():
        return None
    payload = torch.load(p, map_location="cpu", weights_only=False)
    if payload.get("arch", {}).get("enc_dim") != enc_dim:
        return None                              # dims differ -> train from scratch
    return payload["encoder"]


def make_objective(train_loader, val_loader):
    def objective(trial):
        seed_everything(cfg.seed + trial.number)
        arch = sample_arch(trial)
        trial.set_user_attr("arch", arch)
        enc_state = load_ssl_encoder_state(arch["enc_dim"])
        model = build_segmodel(arch, regime="full", encoder_state=enc_state,
                               warm_start=False).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.ft_base_lr, weight_decay=1e-4)
        scaler = make_scaler()
        crit = FineTuneLoss(a=arch["loss_alpha"], b=arch["loss_beta"],
                            g=arch["loss_gamma"],
                            tv_alpha=arch.get("tversky_alpha", 0.3),
                            tv_beta=arch.get("tversky_beta", 0.7),
                            bdou_w=arch.get("boundary_dou_weight", cfg.boundary_dou_weight),
                            cldice_w=arch.get("loss_cldice", cfg.cldice_weight),
                            cldice_iters=cfg.cldice_iters).to(DEVICE)
        tloader = wrap_loader(train_loader)
        for _ in range(cfg.optuna_proxy_epochs):
            model.train()
            for batch in tloader:
                img = batch["img"].to(DEVICE)
                sem = batch["sem"].to(DEVICE)
                bnd = batch["bnd"].to(DEVICE)
                with amp_autocast():
                    sem_l, bnd_l = model(img)
                    loss = crit(sem_l, bnd_l, sem, bnd)
                backward_step(loss, opt, scaler, params=list(model.parameters()),
                              max_grad_norm=5.0)
        val = evaluate(model, val_loader, kind="nuclei")
        params_m = count_params(model) / 1e6
        flops_g = count_flops(model.to("cpu"), cfg.optuna_proxy_img, device="cpu")
        trial.set_user_attr("metrics", {"dice": val["dice"], "iou": val["iou"],
                                        "flops_g": flops_g, "params_m": params_m})
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return val["dice"], val["iou"], flops_g, params_m
    return objective


def main():
    cfg.ensure_dirs()
    print(f"[stage2] device: {device_info()}")
    train_loader, val_loader = get_proxy_loaders()

    storage = f"sqlite:///{cfg.optuna_db}"
    study = optuna.create_study(
        study_name=cfg.optuna_study_name,
        storage=storage,
        load_if_exists=True,
        directions=["maximize", "maximize", "minimize", "minimize"],
        sampler=optuna.samplers.NSGAIISampler(population_size=cfg.optuna_population),
    )
    done = sum(1 for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE)
    remaining = max(0, cfg.optuna_n_trials - done)
    print(f"[stage2] completed trials: {done}; running {remaining} more")
    if remaining > 0:
        study.optimize(make_objective(train_loader, val_loader), n_trials=remaining)

    # ---- pick a deployment point on the Pareto front ------------------- #
    pareto = study.best_trials
    if not pareto:
        print("[stage2] no completed trials yet."); return
    # knee heuristic: maximise Dice+IoU then prefer fewer params
    best = max(pareto, key=lambda t: (t.values[0] + t.values[1], -t.values[3]))
    arch = best.user_attrs["arch"]
    out = {"arch": arch, "values": best.values, "trial": best.number,
           "metrics": best.user_attrs.get("metrics", {}),
           "pareto_size": len(pareto)}
    Path(cfg.pareto_arch).write_text(json.dumps(out, indent=2))
    print(f"[stage2] DONE. pareto={len(pareto)} -> {cfg.pareto_arch}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
