#!/usr/bin/env python
"""Phase 1 — SSL PRETRAIN on TCGA (the B-JEPA encoder).

Same proven SSL objective as ``B-JEPA/stage1_ssl.py`` (I-JEPA context/target
masking + SALT frozen-teacher latent prediction + B-JEPA boundary objective +
stain-jitter + Dynamic-Mask PPO), with the B-JEPA_ENGINE additions:

  * mu-SWEEP   — trains one encoder per value in BJEPA_MU_SWEEP.  The canonical
                 mu (0.3) uses the standard stage1_ssl/ paths so a stored
                 epoch-60 checkpoint is RESUMED (60 -> ssl_epochs); other mus train
                 under stage1_ssl/mu{mu}/ from scratch.  Default = just mu=0.3.
  * STRONGER   — 25k tiles (reuse) or more (BJEPA_MAX_TILES), 100 epochs (resume
                 60 -> 100), 4 register tokens.
  * RESUME     — cross-session restore + checkpoint every ~10 min, per mu; a
                 corrupt/mismatched checkpoint degrades to a fresh start with a
                 warning instead of crashing.
  * VISIBILITY — per-epoch loss components, throughput, %, elapsed, ETA + heartbeat.

Exports ``encoder_final.pt`` (encoder + B-JEPA boundary head + arch incl.
register_tokens) per mu — the Phase-2 input.

Run:  python phase1_ssl.py [--smoke]   or via run_all.py --phases 1
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from bjepa_locator import ensure_importable

ensure_importable()

from bjepa.config import cfg                                       # noqa: E402
from bjepa.data import SSLDataset, TileSource                      # noqa: E402
from bjepa.masking import cosine_mask_ratio, sample_masks          # noqa: E402
from bjepa.ppo import PPOMaskScheduler                             # noqa: E402
from bjepa.runtime import (DEVICE, amp_autocast, backward_step,    # noqa: E402
                           device_info, load_ckpt, make_scaler,
                           save_ckpt, wrap_loader)
from bjepa.seeding import seed_everything                          # noqa: E402
from bjepa.ssl_engine import build_ssl, ssl_step                   # noqa: E402

from config_seg import (apply_ssl_overrides, is_canonical_mu,      # noqa: E402
                        mu_list, mu_tag, ssl_backbone)
from progress import EpochMeter, Heartbeat, banner                 # noqa: E402
from state_sync import commit_hint, restore_state                  # noqa: E402


def _locate_cache() -> Path:
    p = cfg.resolve_read("stage0_cache/cache_meta.json")
    if not Path(p).exists():
        raise FileNotFoundError(
            f"Phase-0 cache not found at {p}. Run phase0_prep.py first (and, on a "
            "fresh Kaggle session, attach the committed state Dataset so resume "
            "can restore it).")
    return Path(p).parent


def _mu_dir(mu: float) -> Path:
    """Where this mu's checkpoints + encoder live.  Canonical mu -> the standard
    stage1_ssl/ (reuses a stored encoder); others -> stage1_ssl/mu{mu}/."""
    d = cfg.stage1_dir if is_canonical_mu(mu) else cfg.stage1_dir / mu_tag(mu)
    d.mkdir(parents=True, exist_ok=True)
    return d


def _enc_fname(backbone: str) -> str:
    # Phikon adaptation exports ONLY adapters+aux (its 307M base reloads from HF),
    # so it lives at adapted_phikon.pt — never overwriting the student encoder.
    return "adapted_phikon.pt" if backbone == "phikon" else "encoder_final.pt"


def _ckpt_fname(backbone: str) -> str:
    return "latest_fm.ckpt" if backbone == "phikon" else "latest.ckpt"


def _best_fname(backbone: str) -> str:
    return "best_fm.ckpt" if backbone == "phikon" else "best.ckpt"


def _encoder_rel(mu: float, backbone: str = "student") -> str:
    """Relative (to state_root) encoder path for this mu — matches phase2."""
    fn = _enc_fname(backbone)
    if is_canonical_mu(mu):
        return f"stage1_ssl/{fn}"
    return f"stage1_ssl/{mu_tag(mu)}/{fn}"


def _ckpt_rel(mu: float, backbone: str = "student") -> str:
    """Relative (to state_root) resumable SSL checkpoint path for this mu."""
    fn = _ckpt_fname(backbone)
    if is_canonical_mu(mu):
        return f"stage1_ssl/{fn}"
    return f"stage1_ssl/{mu_tag(mu)}/{fn}"


def _ckpt_epoch(path: Path) -> int:
    """Read just the 'epoch' from a checkpoint (best-effort; -1 if unreadable)."""
    try:
        import torch
        return int(torch.load(path, map_location="cpu",
                              weights_only=False).get("epoch", -1))
    except Exception:
        return -1


def _ssl_pending(mu: float, backbone: str = "student") -> bool:
    """True if SSL still has epochs to run for this mu.

    Pending when: a resumable checkpoint exists with epoch < target (e.g. the
    committed epoch-60 checkpoint vs BJEPA_SSL_EPOCHS=100), OR no encoder exists
    yet.  NOT pending when the encoder is exported and the checkpoint is already
    at/over the target (so a finished encoder is reused without re-training)."""
    enc = Path(cfg.resolve_read(_encoder_rel(mu, backbone)))
    ck = Path(cfg.resolve_read(_ckpt_rel(mu, backbone)))
    if ck.exists():
        ep = _ckpt_epoch(ck)
        if 0 <= ep < cfg.ssl_epochs:
            return True                 # resumable below target -> keep training
        return False                    # at/over target -> done
    return not enc.exists()             # no ckpt: pending only if no encoder yet


def _resume(ckpt: str, model, opt, sched):
    """Robust resume: try strict, then lax, then fresh — never crash the run."""
    for strict in (True, False):
        try:
            ck = load_ckpt(ckpt, model=model, opt=opt, sched=sched, strict=strict)
            if ck is not None and not strict:
                print(f"[phase1]   resumed {ckpt} with strict=False "
                      "(arch differs slightly; non-matching tensors kept fresh)",
                      flush=True)
            return ck
        except Exception as e:
            print(f"[phase1]   resume strict={strict} failed: {e}", flush=True)
    print("[phase1]   -> starting this mu FRESH (no usable checkpoint).", flush=True)
    return None


def _export(model, out_path: Path, mu: float) -> Path:
    payload = {
        "encoder": {k: v.detach().cpu().float()
                    for k, v in model.encoder.state_dict().items()},
        "bjepa_aux": {k: v.detach().cpu().float()
                      for k, v in model.predictor.bnd_head.state_dict().items()},
        "arch": {"enc_dim": model.encoder.dim, "enc_depth": model.encoder.depth,
                 "enc_heads": cfg.enc_heads, "pred_dim": model.predictor.pred_dim,
                 "register_tokens": model.encoder.n_register, "mu_bjepa": float(mu)},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_path) + ".tmp"
    torch.save(payload, tmp)
    Path(tmp).replace(out_path)                # atomic
    print(f"[phase1] mu={mu:g} DONE. exported encoder -> {out_path}  "
          f"(register_tokens={model.encoder.n_register})", flush=True)
    return out_path


def _export_phikon(model, out_path: Path, mu: float) -> Path:
    """Export ONLY the B-JEPA-adapted Phikon pieces (Step 2): the trainable DoRA
    adapters + the SSL boundary head.  Phikon's 307M frozen base is NOT saved (it
    reloads from HF), so this file is tiny (a few MB).  Phase-2 'bjepa_fm_ssl'
    rebuilds Phikon, re-applies DoRA, and loads these adapters into it."""
    import hashlib
    adapter = {k: v.detach().cpu().float()
               for k, v in model.encoder.named_parameters() if v.requires_grad}
    aux = {k: v.detach().cpu().float()
           for k, v in model.predictor.bnd_head.state_dict().items()}
    sig = hashlib.sha1(json.dumps(sorted(adapter.keys())).encode()).hexdigest()[:8]
    payload = {
        "adapter": adapter,
        "bjepa_aux": aux,
        "sig": sig,
        "arch": {"peft_kind": cfg.peft_kind, "lora_rank": cfg.lora_rank,
                 "lora_alpha": cfg.lora_alpha, "pred_dim": model.predictor.pred_dim,
                 "mu_bjepa": float(mu), "backbone": "phikon"},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_path) + ".tmp"
    torch.save(payload, tmp)
    Path(tmp).replace(out_path)                # atomic
    print(f"[phase1] mu={mu:g} DONE. exported adapted-Phikon ({len(adapter)} "
          f"adapter tensors, sig={sig}) -> {out_path}", flush=True)
    return out_path


def _force_ssl() -> bool:
    return os.environ.get("BJEPA_FORCE_SSL", "").strip().lower() in ("1", "true", "yes", "on")


def _train_one_mu(mu: float, loader, steps_per_epoch: int, total_steps: int,
                  smoke: bool, backbone: str = "student") -> Path:
    apply_ssl_overrides(cfg, smoke=smoke, mu=mu, backbone=backbone)   # set cfg.mu_bjepa
    d = _mu_dir(mu)
    ckpt = str(d / _ckpt_fname(backbone))
    best = str(d / _best_fname(backbone))
    enc_out = d / _enc_fname(backbone)
    _export_fn = _export_phikon if backbone == "phikon" else _export

    # SAFETY: if an encoder already exists but there is NO resumable SSL
    # checkpoint, training would restart from epoch 0 and OVERWRITE the good
    # encoder with a worse from-scratch one (and burn ~2h).  Reuse it instead.
    if enc_out.exists() and not os.path.exists(ckpt) and not _force_ssl() and not smoke:
        print(f"[phase1] mu={mu:g}: encoder exists ({enc_out}) and no resumable SSL "
              "checkpoint -> REUSING it (set BJEPA_FORCE_SSL=1 to retrain).", flush=True)
        return enc_out

    model, opt, sched = build_ssl(
        arch=None, total_steps=total_steps, backbone=backbone,
        grad_checkpointing=(backbone == "phikon"),
        peft_kind=cfg.peft_kind, peft_rank=cfg.lora_rank, peft_alpha=cfg.lora_alpha)
    model.to(DEVICE)
    use_ppo = cfg.ppo_enabled and cfg.mask_schedule == "ppo"
    ppo = PPOMaskScheduler() if use_ppo else None
    scaler = make_scaler()

    ck = _resume(ckpt, model, opt, sched)
    start_epoch = ck["epoch"] if ck else 0
    extra = (ck.get("extra") if ck else None) or {}
    prev_loss = extra.get("prev_loss", 1.0)
    prev_grad = extra.get("prev_grad", 0.0)
    best_loss = extra.get("best_loss", float("inf"))
    if ck and ppo is not None and ck.get("ppo"):
        try:
            ppo.load_state_dict(ck["ppo"])
        except Exception as e:
            print(f"[phase1]   PPO state not restored ({e}); continuing.", flush=True)

    banner(f"PHASE 1 — SSL pretrain (mu={mu:g})",
           device=device_info(), epochs=cfg.ssl_epochs, batch=cfg.ssl_batch,
           steps_per_epoch=steps_per_epoch, total_steps=total_steps,
           register_tokens=cfg.register_tokens, mu_bjepa=cfg.mu_bjepa,
           mask_schedule=cfg.mask_schedule, out_dir=str(d),
           resume_from=f"epoch {start_epoch}" if ck else "scratch")

    if start_epoch >= cfg.ssl_epochs:
        print(f"[phase1] mu={mu:g} already at target epochs; exporting encoder.",
              flush=True)
        return _export_fn(model, enc_out, mu)

    tloader = wrap_loader(loader)
    rng = np.random.RandomState(cfg.seed + start_epoch)
    meter = EpochMeter(cfg.ssl_epochs, start_epoch=start_epoch, label=f"ssl mu{mu:g}")
    last_save = time.time()

    for epoch in range(start_epoch, cfg.ssl_epochs):
        # fp16 ViT-L can throw a transient inf/nan grad-norm (the GradScaler then
        # skips that step — harmless).  Sanitize before it reaches the PPO, else
        # tanh(nan) -> nan logits -> Categorical() crashes the whole run.
        _pl = float(np.nan_to_num(prev_loss, nan=1.0, posinf=1.0, neginf=0.0))
        _pg = float(np.nan_to_num(prev_grad, nan=0.0, posinf=1.0, neginf=0.0))
        state = (epoch / max(1, cfg.ssl_epochs),
                 float(np.tanh(_pl)), float(np.tanh(_pg)))
        if ppo is not None:
            ratio = ppo.act(state)
        elif cfg.mask_schedule == "cosine":
            ratio = cosine_mask_ratio(epoch, cfg.ssl_epochs)
        else:
            ratio = 0.5

        model.train()
        losses, gnorms = [], []
        comp_acc = {"salt": [], "bjepa": [], "stain": []}
        hb = Heartbeat(period_sec=60.0, label=f"ssl mu{mu:g} ep{epoch + 1}")
        for bi, batch in enumerate(tloader):
            ctx_idx, tgt_idx = sample_masks(ratio, rng=rng)
            ctx_idx = ctx_idx.to(DEVICE); tgt_idx = tgt_idx.to(DEVICE)
            b = {k: v.to(DEVICE) for k, v in batch.items()}
            with amp_autocast():
                loss, comps = ssl_step(model, b, ctx_idx, tgt_idx,
                                       mu=cfg.mu_bjepa, lam=cfg.lambda_stain)
            gn = backward_step(loss, opt, scaler,
                               params=list(model.parameters()), max_grad_norm=5.0)
            sched.step()
            losses.append(comps["total"])
            for k in comp_acc:
                comp_acc[k].append(comps[k])
            if gn is not None and np.isfinite(gn):
                gnorms.append(gn)        # drop inf/nan so mean_grad stays finite
            hb.beat(bi + 1, steps_per_epoch, loss=f"{comps['total']:.4f}",
                    ratio=f"{ratio:.2f}")
            if time.time() - last_save > cfg.save_every_sec:
                save_ckpt(ckpt, model=model, opt=opt, sched=sched, epoch=epoch,
                          ppo=ppo, extra={"prev_loss": prev_loss,
                                          "prev_grad": prev_grad, "best_loss": best_loss})
                last_save = time.time()
                print(f"[phase1]   mu={mu:g} checkpoint (epoch {epoch + 1}, "
                      f"step {bi + 1}/{steps_per_epoch})", flush=True)

        mean_loss = float(np.mean(losses)) if losses else prev_loss
        mean_grad = float(np.mean(gnorms)) if gnorms else prev_grad
        reward = prev_loss - mean_loss
        if ppo is not None:
            ppo.observe(reward)
        meter.end_epoch(epoch, loss=mean_loss,
                        salt=float(np.mean(comp_acc["salt"])),
                        bjepa=float(np.mean(comp_acc["bjepa"])) if comp_acc["bjepa"] else 0.0,
                        stain=float(np.mean(comp_acc["stain"])) if comp_acc["stain"] else 0.0,
                        ratio=ratio, grad=mean_grad, reward=reward)
        prev_loss, prev_grad = mean_loss, mean_grad

        if mean_loss < best_loss:
            best_loss = mean_loss
            save_ckpt(best, model=model, epoch=epoch + 1, extra={"best_loss": best_loss})
        save_ckpt(ckpt, model=model, opt=opt, sched=sched, epoch=epoch + 1,
                  ppo=ppo, extra={"prev_loss": prev_loss, "prev_grad": prev_grad,
                                  "best_loss": best_loss})

    return _export_fn(model, enc_out, mu)


def finalize_fm_adapter(mu: float = None, source: str = "latest") -> list:
    """Export ``adapted_phikon.pt`` from an EXISTING FM checkpoint — NO re-training
    and NO TCGA load.  Use when the Step-2 SSL adaptation already converged but was
    cut off before the 30/30 export (e.g. a session timeout / crash near the end).

    Rebuilds Phikon+DoRA, loads ``latest_fm.ckpt`` (or ``best_fm.ckpt``), and writes
    the tiny adapter file that Phase-2 'bjepa_fm_ssl' consumes.  Phikon downloads
    from HF (~1 GB) but TileSource/TCGA is never touched.  ``source`` in
    {'latest','best'}.
    """
    backbone = "phikon"
    apply_ssl_overrides(cfg, backbone=backbone)
    cfg.ensure_dirs()
    restore_state(cfg)
    mus = [float(mu)] if mu is not None else mu_list()
    fname = _ckpt_fname(backbone) if source == "latest" else _best_fname(backbone)
    outs = []
    for m in mus:
        rel = (f"stage1_ssl/{fname}" if is_canonical_mu(m)
               else f"stage1_ssl/{mu_tag(m)}/{fname}")
        ckpt = Path(cfg.resolve_read(rel))
        if not ckpt.exists():
            print(f"[finalize] mu={m:g}: no {fname} at {ckpt} -> skip", flush=True)
            continue
        model, _opt, _sched = build_ssl(
            backbone=backbone, grad_checkpointing=False, peft_kind=cfg.peft_kind,
            peft_rank=cfg.lora_rank, peft_alpha=cfg.lora_alpha)
        ck = load_ckpt(str(ckpt), model=model, strict=False)
        ep = (ck or {}).get("epoch", "?")
        print(f"[finalize] mu={m:g}: loaded {fname} (epoch {ep}); exporting adapters "
              "(no TCGA, no re-train)...", flush=True)
        enc_out = _mu_dir(m) / _enc_fname(backbone)
        outs.append(_export_phikon(model, enc_out, m))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    commit_hint(cfg)
    return outs


def run(smoke: bool = False):
    # ---- build the (shared) cache + SSL dataset ONCE ---------------------- #
    backbone = ssl_backbone()                     # 'student' (default) or 'phikon'
    apply_ssl_overrides(cfg, smoke=smoke, backbone=backbone)   # cache/epochs/batch
    seed_everything(cfg.seed)
    cfg.ensure_dirs()
    restore_state(cfg)

    mus = mu_list()
    # ---- skip Phase 1 ONLY if SSL is complete for every mu ---------------- #
    # "Complete" = encoder exported AND checkpoint at/over BJEPA_SSL_EPOCHS.  A
    # committed epoch-60 checkpoint with target=100 is NOT complete -> we fall
    # through and resume 60->100.  When complete, no Phase-0 cache / TCGA is
    # needed (Phase 2 reads encoder_final.pt directly via cfg.resolve_read).
    if not _force_ssl() and not smoke and not any(_ssl_pending(mu, backbone) for mu in mus):
        print(f"[phase1] SSL ({backbone}) already complete for all {len(mus)} mu(s) "
              f"(>= {cfg.ssl_epochs} epochs) -> skipping Phase 1 "
              "(set BJEPA_FORCE_SSL=1 to retrain).", flush=True)
        return [Path(cfg.resolve_read(_encoder_rel(mu, backbone))) for mu in mus]

    cache_dir = _locate_cache()
    meta = json.loads((cache_dir / "cache_meta.json").read_text())
    n_cached = meta["n_cached"]
    index = pd.read_parquet(cache_dir / "tile_index.parquet")

    src = TileSource()
    ds = SSLDataset(src, index, cache_dir, n_cached,
                    use_stain_jitter=cfg.lambda_stain > 0)
    loader = DataLoader(ds, batch_size=cfg.ssl_batch, shuffle=True,
                        num_workers=cfg.num_workers, drop_last=True, pin_memory=False)
    steps_per_epoch = max(1, len(loader))
    total_steps = steps_per_epoch * cfg.ssl_epochs

    banner("PHASE 1 — SSL pretrain (TCGA)",
           device=device_info(), backbone=backbone, n_cached=n_cached,
           ssl_epochs=cfg.ssl_epochs, batch=cfg.ssl_batch,
           steps_per_epoch=steps_per_epoch, mu_sweep=[f"{m:g}" for m in mus])

    outs = []
    for mu in mus:
        outs.append(_train_one_mu(mu, loader, steps_per_epoch, total_steps, smoke,
                                  backbone=backbone))
    commit_hint(cfg)
    return outs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="tiny SSL (few epochs) to validate plumbing fast")
    run(smoke=ap.parse_args().smoke)
