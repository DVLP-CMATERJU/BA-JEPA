#!/usr/bin/env python
"""Phase 2 — BENCHMARK on GlaS + PanNuke (the FULL bucket-A+B grid).

What this phase provides:
  * DISTINCT regimes  — probe (PRIMARY frozen 1-conv) + lora + dora as SEPARATE
    rows; LoRA and DoRA each get their own, clearly-labelled row.
  * PanNuke 3-FOLD CV — rotate which fold is the test set; rows tagged with `fold`.
  * MULTI-SEED        — default seeds 0,1 (env BJEPA_SEEDS); mean+/-std in verdict.
  * mu-SWEEP          — benchmark every pretrained encoder in BJEPA_MU_SWEEP; rows
    tagged with `mu` (canonical 0.3 reuses a stored encoder verbatim).
  * PHIKON teacher row (opt-in via BJEPA_METHODS=...,phikon) — the enforced frozen
    teacher linear-probe reference.
  * INTRA-COMBO RESUME — each combo checkpoints (model+opt+epoch+best) every
    ~10 min, so a Kaggle 9h cutoff *mid-combo* resumes that combo (not just whole
    combos), wasting <=10 min.

Also: the no-encoder guard, native-resolution stitched eval (GT
never down-sized), both-dice reporting, results.parquet append-resume.

Run:  python phase2_bench.py [--smoke|--mini|--full]   or run_all.py --phases 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from bjepa_locator import ensure_importable

ensure_importable()

from bjepa.config import cfg                                       # noqa: E402
from bjepa.models.segmodel import build_segmodel, default_arch     # noqa: E402
from bjepa.runtime import DEVICE, device_info, load_ckpt, save_ckpt  # noqa: E402
from bjepa.seeding import seed_everything                          # noqa: E402
# proven helpers: the Phikon teacher-probe reference + boundary warm-start head
from stage3_benchmark import PhikonProbe, make_aux                 # noqa: E402

from config_seg import (SELECT_METRIC, apply_ssl_overrides,        # noqa: E402
                        is_canonical_mu, mu_list, mu_tag, scfg)
from progress import EpochMeter, banner, fmt_dur                   # noqa: E402
from seg_data import FullImageDataset, TiledSegDataset, get_eval_splits  # noqa: E402
from seg_eval import evaluate_native                               # noqa: E402
from state_sync import restore_state                               # noqa: E402

# Results go UNDER the writable, committable state root (/kaggle/working/bjepa_state
# on Kaggle), NOT next to the (read-only) code mount.  Listed in state_sync's
# restore dirs so finished combos survive a session cutoff too.
OUT_DIR = Path(cfg.state_root) / "stage2_bench"
CKPT_DIR = OUT_DIR / "combo_ckpts"


# --------------------------------------------------------------------------- #
# encoder discovery (one per mu)                                               #
# --------------------------------------------------------------------------- #
def _encoder_rel(mu: float) -> str:
    """Relative path (under state_root) of the encoder for this mu.  Canonical
    mu (0.3) lives at the standard stage1_ssl/encoder_final.pt so a stored encoder
    is reused as-is; other mus live under stage1_ssl/mu{mu}/."""
    if is_canonical_mu(mu):
        return "stage1_ssl/encoder_final.pt"
    return f"stage1_ssl/{mu_tag(mu)}/encoder_final.pt"


def _load_encoder(mu: float):
    p = Path(cfg.resolve_read(_encoder_rel(mu)))
    if p.exists():
        payload = torch.load(p, map_location="cpu", weights_only=False)
        print(f"[phase2] mu={mu:g}: loaded SSL encoder <- {p}", flush=True)
        return payload
    print(f"[phase2] mu={mu:g}: NO encoder at {p}", flush=True)
    return None


def _arch_from_payload(enc_payload) -> dict:
    """Seg arch matched to the SSL encoder so its weights load fully (and the
    scratch baseline has the SAME shape for a fair comparison)."""
    arch = default_arch()
    if enc_payload is not None:
        a = enc_payload.get("arch", {})
        for k in ("enc_dim", "enc_depth", "enc_heads", "register_tokens"):
            if k in a and a[k] is not None:
                arch[k] = int(a[k])
    return arch


def _encoder_signature(enc_payload) -> str:
    """Short fingerprint tying a result row to a specific pretraining."""
    if enc_payload is None:
        return "none"
    try:
        flat = []
        for k in sorted(enc_payload["encoder"].keys())[:8]:
            flat.append(float(enc_payload["encoder"][k].float().sum().item()))
        return hashlib.sha1(json.dumps(flat).encode()).hexdigest()[:12]
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------- #
# model build — probe / lora / dora / phikon                                   #
# --------------------------------------------------------------------------- #
def build_model(method, regime, arch, enc_payload, aux, fm_adapter=None,
                enable_hv=False, enable_jepa=False):
    """method in {scratch, bjepa, phikon, bjepa_fm, bjepa_fm_ssl};
    regime in {probe, lora, dora, full}.

    'lora'/'dora' map to the engine's single frozen-base 'lora' regime, told apart
    by the PEFT adapter kind (separate result rows).  'full' UNFREEZES the encoder
    (SegFormer head, no adapters) — the deployment regime, highest Dice.

    Backbones:
      * 'scratch'/'bjepa'        — the 22M student ViT (random / SSL-pretrained).
      * 'phikon'                 — frozen Phikon-v2 1-conv linear-probe REFERENCE.
      * 'bjepa_fm'               — Phikon-v2 FM backbone + DoRA + SegFormer/Boundary
                                   head, fine-tuned on seg (Step 1; no SSL).
      * 'bjepa_fm_ssl'           — same, but the DoRA adapters are INITIALISED from
                                   the B-JEPA boundary-aware SSL adaptation of Phikon
                                   (Step 2; ``fm_adapter`` carries the adapter state).
    """
    if method == "phikon":
        # PhikonProbe/PhikonTeacher keep _mean/_std as registered BUFFERS, so one
        # .to(DEVICE) moves the entire probe (conv heads + teacher.model + every
        # buffer) onto the device -> the cuda/cpu mismatch is impossible.
        return PhikonProbe().to(DEVICE)
    eff_arch = dict(arch)
    if regime in ("lora", "dora"):
        eff_arch["peft_kind"] = "dora" if regime == "dora" else "lora"
        eng_regime = "lora"
    elif regime == "full":
        eng_regime = "full"          # encoder UNFROZEN + SegFormer head
    else:
        eng_regime = "probe"
    if method in ("bjepa_fm", "bjepa_fm_ssl"):
        # Phikon FM backbone.  The boundary objective's effect lives in the
        # *adapted features* (DoRA), so the decoder boundary head re-learns rather
        # than warm-starting (the SSL aux dim != decoder hidden dim anyway).
        ad = fm_adapter.get("adapter") if (method == "bjepa_fm_ssl" and fm_adapter) else None
        return build_segmodel(eff_arch, regime=eng_regime, backbone="phikon",
                              warm_start=False, phikon_adapter_state=ad,
                              enable_hv=enable_hv, enable_jepa=enable_jepa)
    enc_state = enc_payload["encoder"] if (method == "bjepa" and enc_payload) else None
    warm = method == "bjepa"
    return build_segmodel(eff_arch, regime=eng_regime, encoder_state=enc_state,
                          bjepa_aux=aux if warm else None, warm_start=warm)


# --------------------------------------------------------------------------- #
# adapted-Phikon discovery (Step 2 — one per mu, like the student encoder)      #
# --------------------------------------------------------------------------- #
def _fm_adapter_rel(mu: float) -> str:
    """Relative path (under state_root) of the B-JEPA-adapted Phikon adapters for
    this mu.  Canonical mu reuses stage1_ssl/adapted_phikon.pt; others nest."""
    if is_canonical_mu(mu):
        return "stage1_ssl/adapted_phikon.pt"
    return f"stage1_ssl/{mu_tag(mu)}/adapted_phikon.pt"


def _load_fm_adapter(mu: float):
    """Load the SSL-adapted Phikon adapter payload for this mu, or None."""
    p = Path(cfg.resolve_read(_fm_adapter_rel(mu)))
    if p.exists():
        payload = torch.load(p, map_location="cpu", weights_only=False)
        n = len(payload.get("adapter", {}))
        print(f"[phase2] mu={mu:g}: loaded adapted-Phikon adapters ({n} tensors) "
              f"<- {p}", flush=True)
        return payload
    return None


# --------------------------------------------------------------------------- #
# fast per-epoch validation — SEMANTIC dice/iou only (no watershed/AJI/PQ/HD95).
# The full instance pipeline is ~50x slower and only needed at the final TEST.
# (Without this, PanNuke's 1250-image val fold => ~14 min/epoch.)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _fast_val(model, val_loader) -> dict:
    from bjepa.runtime import amp_autocast
    model.eval()
    dices, ious = [], []
    for batch in val_loader:
        img = batch["img"].to(DEVICE)
        sem = batch["sem"].to(DEVICE).float()
        with amp_autocast():
            sem_l, _ = model(img)
        p = (torch.sigmoid(sem_l) > 0.5).float()
        g = (sem > 0.5).float()
        d = (1, 2, 3) if p.dim() == 4 else (1, 2)
        inter = (p * g).sum(d); psum = p.sum(d); gsum = g.sum(d)
        dice = (2 * inter + 1e-6) / (psum + gsum + 1e-6)
        iou = (inter + 1e-6) / (psum + gsum - inter + 1e-6)
        dices += [float(x) for x in dice.flatten().cpu()]
        ious += [float(x) for x in iou.flatten().cpu()]
    return {"dice": float(np.mean(dices)) if dices else float("nan"),
            "iou": float(np.mean(ious)) if ious else float("nan"),
            "object_dice": float("nan")}


# --------------------------------------------------------------------------- #
# in-domain JEPA term + validation routing (shared with semi_cotrain)          #
# --------------------------------------------------------------------------- #
def uses_jepa(model) -> bool:
    return getattr(model, "jepa", None) is not None and scfg.jepa_lambda > 0


def jepa_adapt_loss(model, img, bh, trc, epoch, epochs, rng):
    """lambda-free L_adapt on one batch: one batch-shared I-JEPA mask (4 target
    blocks, cosine ratio schedule over the epochs), context patches dropped
    before the encoder.  Returns (L_adapt, components)."""
    from bjepa.masking import cosine_mask_ratio, sample_masks
    from bjepa.runtime import amp_autocast
    ratio = cosine_mask_ratio(epoch, epochs, lo=scfg.jepa_mask_lo, hi=scfg.jepa_mask_hi)
    ctx_idx, tgt_idx = sample_masks(ratio, rng=rng)
    with amp_autocast():
        la, comps = model.jepa_loss(img, bh, trc, ctx_idx, tgt_idx, mu=scfg.jepa_mu)
    comps["ratio"] = ratio
    return la, comps


def validate(model, val_loader, kind, select_metric):
    """Selection metrics.  A loader tagged with ``_full_val`` is scored on its full
    validation images with the test read-out ; otherwise the cheap
    tile dice (dice/iou) or the tile-level instance metrics."""
    full = getattr(val_loader, "_full_val", None)
    if full is not None:
        from seg_eval import full_image_validate
        return full_image_validate(model, full, val_loader._full_dataset)
    if select_metric in ("dice", "iou"):
        return _fast_val(model, val_loader)
    from bjepa.bench import evaluate
    return evaluate(model, val_loader, kind)


# --------------------------------------------------------------------------- #
# local trainer — best-val on a configurable metric (semantic dice), works for
# any kind (incl. pannuke), and RESUMES mid-combo from a checkpoint.
# --------------------------------------------------------------------------- #
def _train(model, train_loader, val_loader, *, regime, kind, dataset,
           epochs, select_metric="dice", verbose_tag="",
           ckpt_path=None, best_path=None, out_extra=None):
    from bjepa.bench import evaluate
    from bjepa.hv import hv_loss
    from bjepa.losses import FineTuneLoss
    from bjepa.ppo import PPOMaskScheduler          # reused as a generic per-epoch PPO-HPO controller
    from bjepa.runtime import amp_autocast, backward_step, make_scaler, wrap_loader

    use_hv = getattr(model, "hv_head", None) is not None
    use_jepa = uses_jepa(model)

    model.to(DEVICE)
    if regime == "probe":
        model.set_encoder_trainable(False)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=cfg.probe_lr, weight_decay=1e-4)
    elif regime == "full":
        # deployment regime: UNFREEZE the encoder (low LR) + heads (higher LR).
        model.set_encoder_trainable(True)
        groups = [{"params": list(model.encoder.parameters()), "lr": scfg.full_enc_lr},
                  {"params": model.dec_and_heads_params(), "lr": cfg.ft_dec_lr}]
        opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    else:                                            # lora / dora
        groups = model.lora_and_heads_groups(cfg.ft_base_lr, dec_lr=cfg.ft_dec_lr)
        opt = torch.optim.AdamW(groups, weight_decay=1e-4)

    scaler = make_scaler()
    delta = 0.1 if kind == "nuclei" else 0.0
    # fixed Tversky alpha by task kind (the PPO scheduler is OFF by default; see
    # config_seg).  nuclei -> recall-leaning; gland -> balanced.  beta = 1 - alpha.
    fixed_alpha = (scfg.tversky_alpha_nuclei if kind == "nuclei"
                   else scfg.tversky_alpha_gland)
    crit = FineTuneLoss(
        a=1.0, b=0.5, g=0.3, d=delta,
        tv_alpha=fixed_alpha, tv_beta=1.0 - fixed_alpha,
        bdou_w=scfg.boundary_dou_weight if scfg.use_enhanced_loss else 0.0,
        cldice_w=scfg.cldice_weight if scfg.use_enhanced_loss else 0.0,
        cldice_iters=scfg.cldice_iters).to(DEVICE)

    # ---- resume this combo if a checkpoint exists ------------------------ #
    start_epoch, best_metric, best_state = 0, -1.0, None
    tv_ppo_state = None
    if ckpt_path and os.path.exists(ckpt_path):
        ck = load_ckpt(ckpt_path, model=model, opt=opt, strict=False)
        if ck:
            start_epoch = int(ck.get("epoch", 0))
            _extra0 = ck.get("extra") or {}
            best_metric = float(_extra0.get("best_metric", -1.0))
            tv_ppo_state = _extra0.get("tv_ppo")
            print(f"[phase2]   resume {verbose_tag} from epoch {start_epoch} "
                  f"(best so far {best_metric:.4f})", flush=True)

    # ---- cosine LR schedule with warm-up (per-epoch; pure optimization) --- #
    # Plain fixed-LR AdamW under-fits in 60-80 epochs; a warm-up + cosine decay to
    # ~0 converges to a sharper minimum -> higher Dice for the SAME epoch budget.
    # Built fresh and fast-forwarded by ``start_epoch`` so resume keeps the curve
    # (avoids the LambdaLR 'initial_lr' requirement on a freshly-built optimizer).
    warmup = max(1, epochs // 10)

    def _lr_factor(ep: int) -> float:
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        prog = (ep - warmup) / max(1, epochs - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    # Resume cleanly via last_epoch (no step()-before-optimizer warning): a freshly
    # built optimizer lacks 'initial_lr', so seed it before using last_epoch>=0.
    if start_epoch > 0:
        for grp in opt.param_groups:
            grp.setdefault("initial_lr", grp["lr"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_factor,
                                              last_epoch=start_epoch - 1)

    # ---- dynamic Tversky: a PPO actor-critic picks alpha each epoch -------- #
    # (Strategy 2) The loss self-tunes its FP/FN balance during training;
    # reward = per-epoch gain in the selection metric.  CPU, +0 GPU-h, resumed
    # from the combo checkpoint so it survives a session cutoff.
    tv_agent = None
    if scfg.tversky_ppo:
        tv_agent = PPOMaskScheduler(actions=list(scfg.tversky_ppo_actions), state_dim=3)
        if tv_ppo_state is not None:
            try:
                tv_agent.load_state_dict(tv_ppo_state)
            except Exception:
                pass
    last_alpha = float(fixed_alpha)               # logged tv_a when PPO is off
    prev_val_score = max(best_metric, 0.0)
    prev_loss = 1.0

    tloader = wrap_loader(train_loader)
    meter = EpochMeter(epochs, start_epoch=start_epoch, label=verbose_tag)
    last_save = time.time()
    trainable = [p for p in model.parameters() if p.requires_grad]

    for epoch in range(start_epoch, epochs):
        # PPO chooses this epoch's Tversky alpha (beta = 1 - alpha)
        if tv_agent is not None:
            state = (epoch / max(1, epochs), float(prev_val_score),
                     float(np.tanh(prev_loss)))
            last_alpha = float(tv_agent.act(state))
            crit.set_tversky(last_alpha, 1.0 - last_alpha)
        model.train()
        ep_losses, ep_jepa = [], []
        mask_rng = np.random.RandomState(9173 + epoch)   # resume-stable JEPA masks
        for batch in tloader:
            img = batch["img"].to(DEVICE)
            sem = batch["sem"].to(DEVICE)
            bnd = batch["bnd"].to(DEVICE)
            with amp_autocast():
                if use_hv:
                    sem_l, bnd_l, hv_l = model(img, return_hv=True)
                else:
                    sem_l, bnd_l = model(img)
                loss = crit(sem_l, bnd_l, sem, bnd)
            if use_hv:
                # HV (mse + gradient) loss, computed in fp32 outside autocast so the
                # Sobel conv is numerically safe; foreground focus = semantic GT.
                hv_t = batch["hv"].to(DEVICE).float()
                focus = (sem > 0.5).float()
                loss = loss + scfg.hv_weight * hv_loss(
                    hv_l.float(), hv_t, focus, w_msge=scfg.hv_msge_weight,
                    ksize=scfg.hv_loss_ksize)
            if use_jepa:
                # in-domain JEPA: the JEPA objective on the SAME tiles, same step.
                la, jc = jepa_adapt_loss(model, img, batch["bh"].to(DEVICE),
                                         batch["trc"].to(DEVICE), epoch, epochs, mask_rng)
                loss = loss + scfg.jepa_lambda * la
                ep_jepa.append((jc["salt"], jc["bnd"]))
            backward_step(loss, opt, scaler, params=trainable, max_grad_norm=5.0)
            ep_losses.append(float(loss.detach()))
        prev_loss = float(np.mean(ep_losses)) if ep_losses else prev_loss
        val = validate(model, val_loader, kind, select_metric)
        score = val.get(select_metric, float("nan"))
        if use_jepa and ep_jepa and ((epoch + 1) % max(1, epochs // 6) == 0
                                     or epoch == epochs - 1):
            js, jb = np.mean(ep_jepa, axis=0)
            print(f"[jepa] {verbose_tag} ep {epoch + 1}: L_salt {js:.4f}  L_bnd {jb:.4f}  "
                  f"(lambda {scfg.jepa_lambda}, mu {scfg.jepa_mu})", flush=True)
        # PPO reward = improvement in the selection metric this epoch
        if tv_agent is not None:
            tv_agent.observe((score - prev_val_score) if not np.isnan(score) else 0.0)
            if not np.isnan(score):
                prev_val_score = score
        improved = (not np.isnan(score)) and score > best_metric
        if improved:
            best_metric = score
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            if best_path:
                save_ckpt(best_path, model=model, epoch=epoch + 1,
                          extra={"best_metric": best_metric, "tversky_alpha": last_alpha})
        # time-gated latest checkpoint (resume point) + at the very end
        if ckpt_path and (time.time() - last_save > cfg.save_every_sec
                          or epoch == epochs - 1):
            save_ckpt(ckpt_path, model=model, opt=opt, epoch=epoch + 1,
                      extra={"best_metric": best_metric,
                             "tv_ppo": tv_agent.state_dict() if tv_agent else None})
            last_save = time.time()
        if (epoch + 1) % max(1, epochs // 6) == 0 or epoch == epochs - 1:
            meter.end_epoch(epoch, val_dice=val.get("dice", float("nan")),
                            val_objdice=val.get("object_dice", float("nan")),
                            best=best_metric, tv_a=last_alpha)
        sched.step()
    if out_extra is not None:
        out_extra["tversky_alpha_final"] = float(last_alpha)
        out_extra["tversky_ppo_updates"] = int(tv_agent.total_updates) if tv_agent else 0
    # restore best-val weights (prefer the on-disk best for resumed combos)
    if best_path and os.path.exists(best_path):
        load_ckpt(best_path, model=model, strict=False)
    elif best_state is not None:
        model.load_state_dict(best_state)
    return best_metric


def _split_train_val(samples, seed, val_frac=0.2):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(samples))
    n_val = max(1, int(len(samples) * val_frac))
    val = [samples[i] for i in perm[:n_val]]
    tr = [samples[i] for i in perm[n_val:]]
    if not tr:                                        # tiny sets: don't starve train
        tr, val = val, val
    return tr, val


def _loader(ds, batch_size, shuffle):
    bs = max(1, min(batch_size, len(ds)))
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=0,
                      drop_last=False, pin_memory=False)


# --------------------------------------------------------------------------- #
# one (mu, dataset, fold, budget, seed, method, regime) combo                   #
# --------------------------------------------------------------------------- #
def _run_combo(mu, dataset, fold, train_samples, val_samples, test_samples, budget,
               seed, method, regime, arch, enc_payload, aux, *, epochs, max_test,
               enc_sig, verbose, fm_adapter=None):
    seed_everything(seed)
    kind = scfg.kind(dataset)
    # PanNuke gives an explicit validation fold (fold2); GlaS has none -> carve it.
    if val_samples is None:
        tr_samples, val_s = _split_train_val(train_samples, seed)
    else:
        tr_samples, val_s = train_samples, val_samples
    # cap the per-epoch validation subset (selection only) so a huge val fold
    # (PanNuke fold2 = 1250 imgs) doesn't make every epoch crawl.
    if scfg.val_max and len(val_s) > scfg.val_max:
        ridx = np.random.RandomState(seed + 7).permutation(len(val_s))[:scfg.val_max]
        val_s = [val_s[i] for i in sorted(ridx)]

    # HoVer-style HV instance decoder: nuclei datasets (pannuke/consep) + FM
    # methods only.  GlaS (gland) and the student methods keep the watershed path.
    use_hv = (scfg.use_hv and kind == "nuclei"
              and method in ("bjepa_fm", "bjepa_fm_ssl"))

    train_ds = TiledSegDataset(tr_samples, train=True, label_budget=budget, seed=seed,
                               with_hv=use_hv)
    val_ds = TiledSegDataset(val_s, train=False, seed=seed + 100)   # val = sem-dice only
    test_ds = FullImageDataset(test_samples, max_images=max_test)

    train_loader = _loader(train_ds, scfg.ft_batch, True)
    val_loader = _loader(val_ds, scfg.ft_batch, False)
    test_loader = _loader(test_ds, 1, False)

    model = build_model(method, regime, arch, enc_payload, aux,
                        fm_adapter=fm_adapter, enable_hv=use_hv).to(DEVICE)
    tag = f"{mu_tag(mu)}_{dataset}_f{fold}_b{budget}_s{seed}_{method}_{regime}"
    peft_kind = regime if regime in ("lora", "dora") else "n/a"
    print(f"[phase2] train {tag}: {len(train_ds)} tiles / {len(tr_samples)} imgs, "
          f"{epochs} epochs, kind={kind}, "
          f"loss={'enhanced(B-DoU+clDice)' if scfg.use_enhanced_loss else 'base'}, "
          f"stain_aug={scfg.stain_aug_mode}", flush=True)

    ckpt_path = str(CKPT_DIR / f"{tag}.latest.ckpt")
    best_path = str(CKPT_DIR / f"{tag}.best.ckpt")
    # phikon (frozen teacher) and probe never need mid-combo resume of a big base,
    # but checkpointing is cheap+safe, so keep it uniform.
    ft_extra = {}
    _train(model, train_loader, val_loader, regime=regime, kind=kind,
           dataset=dataset, epochs=epochs, select_metric=SELECT_METRIC,
           verbose_tag=tag, ckpt_path=ckpt_path, best_path=best_path,
           out_extra=ft_extra)

    tm = evaluate_native(model, test_loader, dataset, verbose=verbose,
                         tta=scfg.tta_ops())
    row = {"mu": float(mu), "dataset": dataset, "fold": int(fold),
           "budget": budget, "seed": seed, "method": method, "regime": regime,
           "peft_kind": peft_kind,
           # ---- pixel-level (semantic) ----
           "semantic_dice": tm["dice"], "iou": tm["iou"],
           "precision": tm["precision"], "recall": tm["recall"],
           "f1": tm["f1"], "accuracy": tm["accuracy"],
           # ---- instance-level ----
           "object_dice": tm["object_dice"], "object_f1": tm["object_f1"],
           "object_precision": tm["object_precision"],
           "object_recall": tm["object_recall"],
           "aji": tm["aji"], "pq": tm["pq"], "bpq": tm["bpq"],
           "dq": tm["dq"], "sq": tm["sq"],
           # ---- boundary ----
           "hd95": tm["hd95"],
           # ---- dynamic Tversky (PPO) ----
           "tversky_alpha_final": ft_extra.get("tversky_alpha_final", float("nan")),
           "tversky_ppo_updates": ft_extra.get("tversky_ppo_updates", 0),
           # ---- bookkeeping ----
           "mean_pred": tm["n_pred"], "mean_gt": tm["n_gt"],
           # decoder + data-scale provenance (lets a clean cell tell a full-data HV
           # row apart from an old capped / watershed / segformer row; the resume
           # key omits all three)
           "use_hv": bool(use_hv), "n_train": int(len(tr_samples)),
           "decoder": arch.get("decoder", "segformer"),
           "has_encoder": (method in ("bjepa_fm", "bjepa_fm_ssl")
                           or (method == "bjepa" and enc_payload is not None)),
           "encoder_sig": ("phikon-fm" if method == "bjepa_fm"
                           else f"phikon-fm-ssl:{(fm_adapter or {}).get('sig', '?')}"
                           if method == "bjepa_fm_ssl"
                           else enc_sig if method == "bjepa" else "n/a"),
           "per_image_dice": json.dumps([float(x) for x in tm["_per_image"]["dice"]])}
    # combo done -> drop its checkpoints (free disk; the row is the durable record)
    for p in (ckpt_path, best_path):
        try:
            if os.path.exists(p):
                os.remove(p)
        except OSError:
            pass
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


# --------------------------------------------------------------------------- #
# verdict — bjepa vs scratch, averaged across folds+seeds, per (regime, mu)     #
# --------------------------------------------------------------------------- #
def _paired_pvalue(b_rows, s_rows):
    """Paired Wilcoxon over per-image dice, paired within each (fold,seed) and
    concatenated across them.  Returns NaN if not computable."""
    try:
        from scipy.stats import wilcoxon
    except Exception:
        return float("nan")
    bb, ss = [], []
    for _, br in b_rows.iterrows():
        match = s_rows[(s_rows.fold == br.fold) & (s_rows.seed == br.seed)]
        if match.empty:
            continue
        try:
            bp = np.array(json.loads(br["per_image_dice"]))
            sp = np.array(json.loads(match.iloc[0]["per_image_dice"]))
        except Exception:
            continue
        n = min(len(bp), len(sp))
        if n:
            bb.append(bp[:n]); ss.append(sp[:n])
    if not bb:
        return float("nan")
    bb = np.concatenate(bb); ss = np.concatenate(ss)
    if len(bb) > 1 and np.any(bb != ss):
        try:
            return float(wilcoxon(bb, ss).pvalue)
        except Exception:
            return float("nan")
    return 1.0


def _verdict(df: pd.DataFrame):
    print("\n" + "=" * 84)
    print("  VERDICT — B-JEPA vs scratch  (d = bjepa - scratch; goal: dice up, hd95 down)")
    print("  values are mean over seeds; n = #seeds; p = paired Wilcoxon on per-image dice")
    print("=" * 84)
    hdr = (f"  {'mu':>4s} {'dataset':8s} {'regime':6s} {'bud':>3s} | "
           f"{'d_sem':>8s} {'d_obj':>8s} {'d_aji':>8s} {'d_hd95':>9s} "
           f"{'n':>3s} {'p(dice)':>8s}")
    print(hdr)
    print("  " + "-" * 80)
    keys = ["mu", "dataset", "regime", "budget"]
    for (mu, ds, regime, budget), g in df.groupby(keys):
        b = g[g.method == "bjepa"]; s = g[g.method == "scratch"]
        if b.empty or s.empty:
            continue
        d_sem = b["semantic_dice"].mean() - s["semantic_dice"].mean()
        d_obj = b["object_dice"].mean() - s["object_dice"].mean()
        d_aji = b["aji"].mean() - s["aji"].mean()
        d_hd = b["hd95"].mean() - s["hd95"].mean()
        p = _paired_pvalue(b, s)
        win = "WIN" if (d_sem > 0 and (np.isnan(p) is False) and p < 0.05) else ""
        nfs = b[["fold", "seed"]].drop_duplicates().shape[0]
        print(f"  {mu:>4.2f} {ds:8s} {regime:6s} {budget:>3} | "
              f"{d_sem:>+8.4f} {d_obj:>+8.4f} {d_aji:>+8.4f} {d_hd:>+9.3f} "
              f"{nfs:>3d} {p:>8.4f}  {win}", flush=True)
    # also surface the phikon teacher reference if present
    ph = df[df.method == "phikon"]
    if not ph.empty:
        print("  " + "-" * 80)
        for (mu, ds, regime, budget), g in ph.groupby(keys):
            print(f"  {mu:>4.2f} {ds:8s} {regime:6s} {budget:>3} | "
                  f"phikon-probe sem_dice={g['semantic_dice'].mean():.4f} "
                  f"aji={g['aji'].mean():.4f} hd95={g['hd95'].mean():.3f}", flush=True)
    print("=" * 84 + "\n")

    # ---- the FM grid: (a) phikon  (b) bjepa_fm  (c) bjepa_fm_ssl ---- #
    # The contribution stands iff (c) >= (b) >= (a) on the INSTANCE metrics
    # (object_dice / aji / bpq) while matching on semantic_dice (~Phikon ceiling).
    fm = df[df.method.isin(["phikon", "bjepa_fm", "bjepa_fm_ssl"])]
    if not fm.empty:
        print("=" * 92)
        print("  FM GRID — Phikon is the BACKBONE; B-JEPA boundary objective adapts it")
        print("    (a) phikon=frozen+probe  (b) bjepa_fm=+DoRA+boundary  (c) bjepa_fm_ssl=+B-JEPA SSL")
        print("    compared on aji/bpq/object_dice at matched semantic_dice")
        print("=" * 92)
        print(f"  {'dataset':8s} {'method':13s} {'reg':5s} {'mu':>4s} | "
              f"{'sem':>7s} {'obj':>7s} {'aji':>7s} {'bpq':>7s} {'hd95':>7s} {'n':>2s}")
        print("  " + "-" * 88)
        order = {"phikon": 0, "bjepa_fm": 1, "bjepa_fm_ssl": 2}
        for ds in sorted(fm["dataset"].unique()):
            sub = fm[fm.dataset == ds]
            rowk = sub.groupby(["method", "regime", "mu"])
            for (method, regime, mu), g in sorted(
                    rowk, key=lambda kv: (order.get(kv[0][0], 9), kv[0][2])):
                print(f"  {ds:8s} {method:13s} {regime:5s} {mu:>4.2f} | "
                      f"{g['semantic_dice'].mean():>7.4f} {g['object_dice'].mean():>7.4f} "
                      f"{g['aji'].mean():>7.4f} {g['bpq'].mean():>7.4f} "
                      f"{g['hd95'].mean():>7.2f} {len(g):>2d}", flush=True)
            print("  " + "-" * 88)
        print("=" * 92 + "\n")


# --------------------------------------------------------------------------- #
# main driver                                                                  #
# --------------------------------------------------------------------------- #
def run(mode: str = "mini"):
    apply_ssl_overrides(cfg)          # keep register_tokens etc consistent w/ SSL
    restore_state(cfg)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    mus = mu_list()
    allow_random = os.environ.get("BJEPA_ALLOW_RANDOM", "") == "1"

    # ---- resolve the benchmark grid ------------------------------------- #
    if mode == "smoke":
        budgets, seeds = [0], [0]
        methods = [m for m in scfg.methods if m in ("scratch", "bjepa")] or ["scratch", "bjepa"]
        regimes = ["lora"]
        epochs, max_test, verbose = scfg.smoke_epochs, scfg.smoke_max_test, True
        os.environ.setdefault("BJEPA_PANNUKE_STREAM_TOTAL", str(scfg.smoke_pannuke))
    else:
        budgets = list(scfg.budgets)
        seeds = list(scfg.seeds)
        methods = list(scfg.methods)
        regimes = list(scfg.regimes)
        epochs, max_test, verbose = None, None, False
    # phikon (frozen 307M teacher linear-probe) is a single REFERENCE row: run it
    # once per (mu,dataset) at the first seed + full labels + probe only.
    ref_seed = seeds[0] if seeds else 0

    # ---- which mus have a student encoder / an adapted-Phikon ----------- #
    payloads = {mu: _load_encoder(mu) for mu in mus}
    fm_adapters = {mu: _load_fm_adapter(mu) for mu in mus}
    have_any = any(p is not None for p in payloads.values())
    have_fm_ssl = any(p is not None for p in fm_adapters.values())
    # The 'bjepa' (student) method needs an SSL encoder or its rows are just
    # random-init == scratch.  Only abort when 'bjepa' is requested AND nothing
    # else useful would run (no FM methods that work straight off Phikon).
    fm_methods_present = any(m in methods for m in ("bjepa_fm", "bjepa_fm_ssl", "phikon"))
    if "bjepa" in methods and not have_any:
        msg = ("\n" + "!" * 72 +
               "\n[phase2] NO SSL ENCODER FOUND for any mu in "
               f"{[f'{m:g}' for m in mus]}.\n"
               "[phase2] 'bjepa' rows would be RANDOM INIT == scratch -> meaningless.\n"
               "[phase2] Run Phase 1 first (and attach the committed state Dataset).\n"
               + "!" * 72)
        if allow_random or fm_methods_present:
            why = ("BJEPA_ALLOW_RANDOM=1" if allow_random
                   else "FM methods present -> just dropping 'bjepa'")
            print(msg + f"\n[phase2] {why}: dropping 'bjepa' (student), keeping the rest.\n",
                  flush=True)
            methods = [m for m in methods if m != "bjepa"]
        else:
            print(msg + "\n[phase2] Aborting (set BJEPA_ALLOW_RANDOM=1 for scratch-only).\n",
                  flush=True)
            sys.exit(3)
    if "bjepa_fm_ssl" in methods and not have_fm_ssl:
        print("[phase2] NOTE: 'bjepa_fm_ssl' requested but NO adapted-Phikon found "
              f"({_fm_adapter_rel(mus[0])}). Run Phase 1 with BJEPA_SSL_BACKBONE=phikon "
              "first; skipping bjepa_fm_ssl until then (other methods still run).",
              flush=True)

    banner("PHASE 2 — GlaS + PanNuke benchmark (FULL grid)",
           device=device_info(), datasets=",".join(scfg.datasets),
           mus=[f"{m:g}" for m in mus], budgets=budgets, seeds=seeds,
           methods=methods, regimes=regimes, select_metric=SELECT_METRIC,
           stain_aug=scfg.stain_aug_mode, tta=scfg.tta_mode, mode=mode)

    # Distinct filename so the engine's richer schema (mu/fold/peft_kind +
    # distinct lora/dora rows) is never mixed with an older
    # results.parquet in an attached state.  The engine builds its own
    # complete grid fresh while still REUSING the cache + encoder.
    results_path = OUT_DIR / "results_engine.parquet"
    rows = pd.read_parquet(results_path).to_dict("records") if results_path.exists() else []
    # the resume key INCLUDES the decoder so a U-Net run does not collide with a
    # prior SegFormer row of the same (mu,dataset,fold,budget,seed,method,regime):
    # both decoders coexist in the parquet for a clean A/B.
    done = {(r.get("mu"), r["dataset"], r.get("fold", 0), r["budget"], r["seed"],
             r["method"], r["regime"], r.get("decoder", "segformer")) for r in rows}

    for mu in mus:
        enc_payload = payloads[mu]
        fm_adapter = fm_adapters[mu]
        enc_sig = _encoder_signature(enc_payload)
        arch = _arch_from_payload(enc_payload)
        aux = make_aux(enc_payload)
        # drop methods that have no usable weights for THIS mu
        mu_methods = list(methods)
        if enc_payload is None and "bjepa" in mu_methods:
            mu_methods.remove("bjepa")
            print(f"[phase2] mu={mu:g}: no student encoder -> skipping 'bjepa'.",
                  flush=True)
        if fm_adapter is None and "bjepa_fm_ssl" in mu_methods:
            mu_methods.remove("bjepa_fm_ssl")
            print(f"[phase2] mu={mu:g}: no adapted-Phikon -> skipping 'bjepa_fm_ssl'.",
                  flush=True)

        for dataset in scfg.datasets:
            dataset = dataset.strip()
            if dataset not in ("glas", "pannuke"):
                continue
            print(f"\n[phase2] === mu={mu:g}  dataset={dataset} ===", flush=True)
            # re-fit the Macenko stain reference for THIS dataset (clears any fit
            # left by Phase 0/1 on TCGA or by the previous dataset).  The first
            # train dataset built below fits it; val/test of this dataset reuse it.
            if scfg.stain_per_dataset:
                from bjepa.stain import reset_normalizer
                reset_normalizer()
            try:
                splits = get_eval_splits(dataset, seed=0)
            except Exception as e:
                import traceback
                print(f"[phase2] SKIP '{dataset}' (mu={mu:g}) — data load failed: {e}",
                      flush=True)
                traceback.print_exc()
                continue

            for fold, train_samples, val_samples, test_samples in splits:
                if not train_samples or not test_samples:
                    print(f"[phase2] SKIP {dataset} split {fold} — empty "
                          f"(train={len(train_samples)}, test={len(test_samples)})",
                          flush=True)
                    continue
                print(f"[phase2] {dataset} split {fold}: {len(train_samples)} train / "
                      f"{0 if val_samples is None else len(val_samples)} val / "
                      f"{len(test_samples)} test images", flush=True)
                for budget in budgets:
                    for seed in seeds:
                        for method in mu_methods:
                            # phikon is a frozen probe-only reference: force its
                            # regime to "probe" so it still runs its ONE row even
                            # when the grid drops "probe" (e.g. full,lora,dora).
                            method_regimes = (["probe"] if method == "phikon"
                                              else regimes)
                            for regime in method_regimes:
                                # phikon teacher-probe = ONE reference row
                                # (teacher is mu-independent -> only the first mu).
                                if method == "phikon" and (
                                        seed != ref_seed or budget != 0
                                        or mu != mus[0]):
                                    continue
                                # bjepa_fm (Step 1) has NO SSL -> mu-independent;
                                # run its rows once, at the first mu only (avoids
                                # identical duplicate rows across the mu-sweep).
                                if method == "bjepa_fm" and mu != mus[0]:
                                    continue
                                key = (float(mu), dataset, int(fold), budget, seed,
                                       method, regime, arch.get("decoder", "segformer"))
                                if key in done:
                                    print(f"[phase2] skip done {key}", flush=True)
                                    continue
                                ep = epochs or (scfg.probe_epochs if regime == "probe"
                                                else scfg.ft_epochs)
                                mt = max_test if max_test is not None else (
                                    scfg.glas_max_test if dataset == "glas" else
                                    scfg.pannuke_max_test)
                                mt = mt if mt and mt > 0 else None
                                print(f"[phase2] RUN {key}", flush=True)
                                try:
                                    row = _run_combo(
                                        mu, dataset, fold, train_samples, val_samples,
                                        test_samples, budget, seed, method, regime,
                                        arch, enc_payload, aux, epochs=ep,
                                        max_test=mt, enc_sig=enc_sig, verbose=verbose,
                                        fm_adapter=fm_adapter)
                                except Exception as e:
                                    import traceback
                                    print(f"[phase2] FAILED {key}: {e}", flush=True)
                                    traceback.print_exc()
                                    continue
                                rows.append(row)
                                pd.DataFrame(rows).to_parquet(results_path, index=False)
                                done.add(key)
                                print(f"[phase2]   sem_dice={row['semantic_dice']:.4f} "
                                      f"iou={row['iou']:.4f} "
                                      f"obj_dice={row['object_dice']:.4f} "
                                      f"aji={row['aji']:.4f} bpq={row['bpq']:.4f} "
                                      f"hd95={row['hd95']:.3f}",
                                      flush=True)

    df = pd.DataFrame(rows)
    if not df.empty:
        _verdict(df)
        cols = ["mu", "dataset", "fold", "budget", "seed", "method", "regime",
                "semantic_dice", "iou", "f1", "object_dice", "aji", "bpq", "hd95"]
        cols = [c for c in cols if c in df.columns]
        print(df[cols].to_string(index=False), flush=True)
    print(f"[phase2] DONE. results -> {results_path}", flush=True)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--mini", action="store_true")
    g.add_argument("--full", action="store_true")
    a = ap.parse_args()
    mode = "smoke" if a.smoke else "full" if a.full else "mini"
    run(mode=mode)
