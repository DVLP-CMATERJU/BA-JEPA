"""Semi-supervised co-training (Mean-Teacher) for the FM+DoRA seg model.

Method `bjepa_fm_semi`.  Same frozen-Phikon + DoRA + boundary/HV
pipeline as `bjepa_fm` (method (b)), but trained with:

    K labeled target images   -> supervised FineTuneLoss (+ HV)         [L_sup]
    the REST of the train pool -> UNLABELED, Mean-Teacher consistency    [L_cons]

    L = L_sup(X_lab) + lambda(t) * MSE( sigma(student(X_unlab + noise)),
                                        sigma(teacher(X_unlab)).detach() )

Teacher = EMA of the student; lambda(t) = sigmoid ramp-up.  The unlabeled data is
IN-DOMAIN (the target train pool minus the K labeled images), so there is no
TCGA->target domain gap.

Reuses `FineTuneLoss` + `hv_loss` verbatim (so L_sup is identical to (b)), plus
`build_model` / `evaluate_native` from the engine.  CPU-testable via
`selftest_semi.py` (tiny-ViT stub, no download).
"""
from __future__ import annotations

import copy
import json
import math
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from bjepa_locator import ensure_importable

ensure_importable()

from bjepa.config import cfg                                          # noqa: E402
from bjepa.runtime import (DEVICE, amp_autocast, backward_step,       # noqa: E402
                           make_scaler, wrap_loader)
from bjepa.losses import FineTuneLoss                                 # noqa: E402
from bjepa.hv import hv_loss                                          # noqa: E402
from bjepa.seeding import seed_everything                             # noqa: E402
from config_seg import scfg, SELECT_METRIC                            # noqa: E402


# --------------------------------------------------------------------------- #
def _ema_update(teacher, student, decay: float) -> None:
    """teacher <- decay*teacher + (1-decay)*student (params); copy buffers."""
    with torch.no_grad():
        for t, s in zip(teacher.parameters(), student.parameters()):
            t.mul_(decay).add_(s.detach(), alpha=1.0 - decay)
        for tb, sb in zip(teacher.buffers(), student.buffers()):
            tb.copy_(sb)


def _rampup(epoch: int, length: int) -> float:
    """Standard Mean-Teacher sigmoid ramp-up in [0, 1]."""
    if length <= 0:
        return 1.0
    x = min(1.0, max(0.0, epoch / float(length)))
    return float(math.exp(-5.0 * (1.0 - x) ** 2))


def train_semi(model, labeled_loader, unlabeled_loader, val_loader, *, regime, kind,
               epochs, lambda_cons=1.0, ema_decay=0.99, rampup_epochs=None,
               noise_std=0.1, select_metric="dice", verbose_tag=""):
    """Mean-Teacher co-training.  Returns (best-val model, best_metric).

    ``val_loader=None`` skips model selection (used by the selftest).
    """
    import phase2_bench  # local import: no circular dependency (phase2 !-> semi)

    use_hv = getattr(model, "hv_head", None) is not None
    use_jepa = phase2_bench.uses_jepa(model)
    model.to(DEVICE)

    if regime == "full":
        model.set_encoder_trainable(True)
        groups = [{"params": list(model.encoder.parameters()), "lr": scfg.full_enc_lr},
                  {"params": model.dec_and_heads_params(), "lr": cfg.ft_dec_lr}]
        opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    elif regime == "probe":
        model.set_encoder_trainable(False)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                lr=cfg.probe_lr, weight_decay=1e-4)
    else:                                                   # lora / dora
        opt = torch.optim.AdamW(
            model.lora_and_heads_groups(cfg.ft_base_lr, dec_lr=cfg.ft_dec_lr),
            weight_decay=1e-4)

    # EMA teacher (forward-only). Base Phikon weights never change -> only the
    # adapters/decoder/heads actually get EMA'd; the frozen base stays equal.
    teacher = copy.deepcopy(model).to(DEVICE)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()

    scaler = make_scaler()
    delta = 0.1 if kind == "nuclei" else 0.0
    alpha = (scfg.tversky_alpha_nuclei if kind == "nuclei"
             else scfg.tversky_alpha_gland)
    crit = FineTuneLoss(
        a=1.0, b=0.5, g=0.3, d=delta,
        tv_alpha=alpha, tv_beta=1.0 - alpha,
        bdou_w=scfg.boundary_dou_weight if scfg.use_enhanced_loss else 0.0,
        cldice_w=scfg.cldice_weight if scfg.use_enhanced_loss else 0.0,
        cldice_iters=scfg.cldice_iters).to(DEVICE)

    warmup = max(1, epochs // 10)

    def _lrf(ep: int) -> float:
        if ep < warmup:
            return float(ep + 1) / float(warmup)
        prog = (ep - warmup) / max(1, epochs - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lrf)
    rampup_epochs = (epochs // 2) if rampup_epochs is None else rampup_epochs
    trainable = [p for p in model.parameters() if p.requires_grad]
    ul_iter = iter(unlabeled_loader) if unlabeled_loader is not None else None
    best_metric, best_state = -1.0, None

    for epoch in range(epochs):
        model.train()
        w = float(lambda_cons) * _rampup(epoch, rampup_epochs)
        mask_rng = np.random.RandomState(9173 + epoch)
        ep_jepa = []
        for batch in wrap_loader(labeled_loader):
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
                hv_t = batch["hv"].to(DEVICE).float()
                focus = (sem > 0.5).float()
                loss = loss + scfg.hv_weight * hv_loss(
                    hv_l.float(), hv_t, focus, w_msge=scfg.hv_msge_weight,
                    ksize=scfg.hv_loss_ksize)

            # ---- one unlabeled batch: consistency (+ JEPA) --------------- #
            # With the in-domain JEPA branch the unlabelled batch is drawn every
            # step (L_adapt needs no labels), even before the consistency ramp-up.
            ub = None
            if ul_iter is not None and (w > 1e-6 or use_jepa):
                try:
                    ub = next(ul_iter)
                except StopIteration:
                    ul_iter = iter(unlabeled_loader)
                    ub = next(ul_iter)
            if w > 1e-6 and ub is not None:
                uimg = ub["img"].to(DEVICE)
                with torch.no_grad():
                    t_sem = torch.sigmoid(teacher(uimg)[0])
                with amp_autocast():
                    s_sem = torch.sigmoid(model(uimg + torch.randn_like(uimg) * noise_std)[0])
                    cons = F.mse_loss(s_sem, t_sem)
                loss = loss + w * cons

            # ---- in-domain JEPA: L_adapt on labelled + unlabelled tiles ---- #
            # One batch-shared mask; both sets go through ONE context forward.
            if use_jepa:
                parts = []
                if scfg.jepa_semi_on != "unlab" or ub is None:
                    parts.append(batch)
                if ub is not None:
                    parts.append(ub)
                jimg = torch.cat([p["img"] for p in parts]).to(DEVICE)
                jbh = torch.cat([p["bh"] for p in parts]).to(DEVICE)
                jtrc = torch.cat([p["trc"] for p in parts]).to(DEVICE)
                la, jc = phase2_bench.jepa_adapt_loss(model, jimg, jbh, jtrc,
                                                      epoch, epochs, mask_rng)
                loss = loss + scfg.jepa_lambda * la
                ep_jepa.append((jc["salt"], jc["bnd"]))

            backward_step(loss, opt, scaler, params=trainable, max_grad_norm=5.0)
            _ema_update(teacher, model, ema_decay)

        if use_jepa and ep_jepa and ((epoch + 1) % max(1, epochs // 6) == 0
                                     or epoch == epochs - 1):
            js, jb = np.mean(ep_jepa, axis=0)
            print(f"[jepa] {verbose_tag} ep {epoch + 1}: L_salt {js:.4f}  L_bnd {jb:.4f}",
                  flush=True)

        # ---- validation / selection (student) ------------------------------ #
        if val_loader is not None:
            val = phase2_bench.validate(model, val_loader, kind, select_metric)
            score = val.get(select_metric, float("nan"))
            if (not np.isnan(score)) and score > best_metric:
                best_metric = score
                best_state = {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()}
        sched.step()

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_metric


# --------------------------------------------------------------------------- #
# driver: low-label semi-supervised sweep, resumable via its own parquet        #
# --------------------------------------------------------------------------- #
def run_semi(dataset, regimes=("dora",), budgets=(4, 8, 16), seeds=(0, 1, 2),
             epochs=None, lambda_cons=1.0, ema_decay=0.99, noise_std=0.1,
             out_dir=None, max_test=None):
    import seg_data
    import seg_eval
    import phase2_bench
    from bjepa.models.segmodel import default_arch

    kind = scfg.kind(dataset)
    use_hv = bool(scfg.use_hv and kind == "nuclei")
    epochs = int(epochs or scfg.ft_epochs)
    out_dir = out_dir or os.path.join(str(cfg.state_root), "stage2_semi")
    os.makedirs(out_dir, exist_ok=True)
    pq = os.path.join(out_dir, "results_semi.parquet")
    rows = pd.read_parquet(pq).to_dict("records") if os.path.exists(pq) else []
    done = {(r["dataset"], r["regime"], int(r["budget"]), int(r["seed"]),
             round(float(r["lambda"]), 3)) for r in rows}

    for fold, tr_all, val_s, test_s in seg_data.get_eval_splits(dataset, seed=0):
        if val_s is None:
            tr_pool, val_s = phase2_bench._split_train_val(tr_all, 0)
        else:
            tr_pool = tr_all
        if scfg.val_max and len(val_s) > scfg.val_max:
            ridx = np.random.RandomState(7).permutation(len(val_s))[:scfg.val_max]
            val_s = [val_s[i] for i in sorted(ridx)]
        val_ds = seg_data.TiledSegDataset(val_s, train=False, seed=100)
        test_ds = seg_data.FullImageDataset(test_s, max_images=max_test)
        val_loader = phase2_bench._loader(val_ds, scfg.ft_batch, False)
        test_loader = phase2_bench._loader(test_ds, 1, False)

        for regime in regimes:
            for budget in budgets:
                for seed in seeds:
                    key = (dataset, regime, int(budget), int(seed),
                           round(float(lambda_cons), 3))
                    if key in done:
                        print(f"[semi] skip done {key}", flush=True)
                        continue
                    seed_everything(int(seed))
                    perm = np.random.RandomState(int(seed)).permutation(len(tr_pool))
                    b = int(budget) if budget and budget > 0 else len(tr_pool)
                    lab = [tr_pool[i] for i in perm[:b]]
                    unlab = [tr_pool[i] for i in perm[b:]]
                    print(f"[semi] RUN {key}: {len(lab)} labeled / {len(unlab)} unlabeled "
                          f"/ {len(val_s)} val / {len(test_s)} test", flush=True)
                    lab_ds = seg_data.TiledSegDataset(lab, train=True, seed=int(seed),
                                                      with_hv=use_hv)
                    ul_loader = None
                    if unlab:
                        ul_ds = seg_data.TiledSegDataset(unlab, train=True,
                                                         seed=int(seed) + 1, with_hv=False)
                        ul_loader = phase2_bench._loader(ul_ds, scfg.ft_batch, True)
                    lab_loader = phase2_bench._loader(lab_ds, scfg.ft_batch, True)

                    arch = default_arch()
                    model = phase2_bench.build_model(
                        "bjepa_fm", regime, arch, None, None, enable_hv=use_hv).to(DEVICE)
                    try:
                        model, bestv = train_semi(
                            model, lab_loader, ul_loader, val_loader,
                            regime=regime, kind=kind, epochs=epochs,
                            lambda_cons=lambda_cons, ema_decay=ema_decay,
                            noise_std=noise_std, select_metric=SELECT_METRIC,
                            verbose_tag=f"semi_{dataset}_b{budget}_s{seed}")
                        tm = seg_eval.evaluate_native(model, test_loader, dataset,
                                                      verbose=False, tta=scfg.tta_ops())
                    except Exception as e:
                        import traceback
                        print(f"[semi] FAILED {key}: {e}", flush=True)
                        traceback.print_exc()
                        del model
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        continue
                    row = {"dataset": dataset, "regime": regime, "budget": int(budget),
                           "seed": int(seed), "lambda": float(lambda_cons),
                           "method": "bjepa_fm_semi", "use_hv": bool(use_hv),
                           "semantic_dice": tm["dice"], "object_dice": tm["object_dice"],
                           "aji": tm["aji"], "bpq": tm["bpq"], "hd95": tm["hd95"],
                           "best_val": float(bestv),
                           "per_image_dice": json.dumps(
                               [float(x) for x in tm["_per_image"]["dice"]])}
                    rows.append(row)
                    pd.DataFrame(rows).to_parquet(pq, index=False)
                    done.add(key)
                    print(f"[semi]   aji={row['aji']:.4f} bpq={row['bpq']:.4f} "
                          f"obj={row['object_dice']:.4f} sem={row['semantic_dice']:.4f}",
                          flush=True)
                    del model
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
    return pd.DataFrame(rows)
