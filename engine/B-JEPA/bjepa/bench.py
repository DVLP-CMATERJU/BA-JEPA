"""Training + evaluation helpers shared by Stage 2 (proxy) and Stage 3 (benchmark).

Implements the v3.1.1 fine-tune recipe (Architecture Module 10 / Part 6.5):
  * two regimes: frozen probe (PRIMARY) and LoRA-PEFT secondary (low-rank adapters
    in attention; encoder base frozen — replaces LLRD + freeze->unfreeze)
  * best-val checkpoint restore before test
  * instance post-processing + the full metric suite (incl. mandatory HD-95)
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import metrics as M
from .config import cfg
from .losses import FineTuneLoss
from .postprocess import to_instances
from .runtime import (DEVICE, amp_autocast, backward_step, load_ckpt, make_scaler,
                      save_ckpt, wrap_loader)

BENCH_PRIMARY = {"monuseg": "aji", "consep": "pq", "glas": "object_dice", "crag": "object_dice"}
BENCH_KIND = {"monuseg": "nuclei", "consep": "nuclei", "glas": "gland", "crag": "gland"}


def _post_params(kind: str):
    if kind == "gland":
        return dict(sem_thr=0.5, bnd_thr=0.6, min_size=200)
    return dict(sem_thr=0.5, bnd_thr=0.5, min_size=10)


@torch.no_grad()
def predict_maps(model, img: torch.Tensor):
    sem_logits, bnd_logits = model(img)
    return torch.sigmoid(sem_logits), torch.sigmoid(bnd_logits)


# v3.1.2 — D4 test-time augmentation (label-preserving for histology).  Each op
# is (forward, inverse) on a B×C×H×W tensor; probabilities are averaged.
def _d4_tensor_ops():
    def r1(x): return torch.rot90(x, 1, dims=(-2, -1))
    def r2(x): return torch.rot90(x, 2, dims=(-2, -1))
    def r3(x): return torch.rot90(x, 3, dims=(-2, -1))
    def h(x):  return torch.flip(x, dims=(-1,))
    def v(x):  return torch.flip(x, dims=(-2,))
    return [
        (lambda x: x, lambda x: x),
        (r1, r3), (r2, r2), (r3, r1),
        (h, h), (v, v),
        (lambda x: h(r1(x)), lambda x: r3(h(x))),
        (lambda x: v(r1(x)), lambda x: r3(v(x))),
    ]


@torch.no_grad()
def predict_maps_tta(model, img: torch.Tensor):
    """Average sem/bnd probabilities over the 8-element D4 group."""
    sem_sum = bnd_sum = None
    for fwd, inv in _d4_tensor_ops():
        s, b = predict_maps(model, fwd(img))
        s, b = inv(s), inv(b)
        sem_sum = s if sem_sum is None else sem_sum + s
        bnd_sum = b if bnd_sum is None else bnd_sum + b
    n = float(len(_d4_tensor_ops()))
    return sem_sum / n, bnd_sum / n


@torch.no_grad()
def evaluate(model, loader, kind: str, tta: bool = False) -> Dict:
    """Per-image metrics aggregated to means.  Returns a dict including the
    primary instance metric, Dice/IoU and HD-95.

    ``tta`` enables D4 test-time augmentation — use ONLY for the final test eval
    (not per-epoch validation; it is 8x the forward cost)."""
    model.eval()
    pp = _post_params(kind)
    rows = {"dice": [], "iou": [], "aji": [], "pq": [], "object_dice": [],
            "object_f1": [], "hd95": []}
    for batch in loader:
        img = batch["img"].to(DEVICE)
        with amp_autocast():
            sem_p, bnd_p = (predict_maps_tta(model, img) if tta
                            else predict_maps(model, img))
        sem_p = sem_p.float().cpu().numpy()
        bnd_p = bnd_p.float().cpu().numpy()
        inst_gt = batch["inst"].numpy()
        for i in range(img.size(0)):
            sp = sem_p[i, 0]; bp = bnd_p[i, 0]; gt = inst_gt[i]
            pred_inst = to_instances(sp, bp, **pp)
            sem_bin = sp > pp["sem_thr"]
            gt_bin = gt > 0
            rows["dice"].append(M.dice_score(sem_bin, gt_bin))
            rows["iou"].append(M.iou_score(sem_bin, gt_bin))
            rows["aji"].append(M.get_fast_aji(gt, pred_inst))
            rows["pq"].append(M.get_fast_pq(gt, pred_inst)["pq"])
            rows["object_dice"].append(M.object_dice(gt, pred_inst))
            rows["object_f1"].append(M.object_f1(gt, pred_inst)["f1"])
            rows["hd95"].append(M.hd95(sem_bin, gt_bin))
    out = {k: float(np.nanmean(v)) if len(v) else float("nan") for k, v in rows.items()}
    out["_per_image"] = rows
    return out


def _build_optimizer(model, regime: str, arch: Dict):
    if regime == "probe":
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=cfg.probe_lr, weight_decay=1e-4)
    # LoRA-PEFT secondary regime: adapters at base_lr, decoder/heads at dec_lr.
    groups = model.lora_and_heads_groups(cfg.ft_base_lr, dec_lr=cfg.ft_dec_lr)
    return torch.optim.AdamW(groups, weight_decay=1e-4)


def train_seg(model, train_loader, val_loader, *, regime: str, dataset: str,
              arch: Dict, epochs: int, ckpt_path: Optional[str] = None,
              best_path: Optional[str] = None, save_every: int = None,
              delta_bending: float = 0.0) -> Dict:
    """Train a SegModel and return best-val metrics; the model is restored to
    its best-val weights in place."""
    save_every = save_every or cfg.save_every_sec
    kind = BENCH_KIND[dataset]
    primary = BENCH_PRIMARY[dataset]
    model.to(DEVICE)

    if regime == "probe":
        model.set_encoder_trainable(False)
    # regime == "lora": enable_lora() (at build time) already froze the encoder base
    # and left only the adapters trainable — do NOT touch encoder grads here.

    opt = _build_optimizer(model, regime, arch)
    scaler = make_scaler()
    crit = FineTuneLoss(a=arch.get("loss_alpha", 1.0), b=arch.get("loss_beta", 0.5),
                        g=arch.get("loss_gamma", 0.3), d=delta_bending,
                        tv_alpha=arch.get("tversky_alpha", 0.3),
                        tv_beta=arch.get("tversky_beta", 0.7),
                        bdou_w=arch.get("boundary_dou_weight", cfg.boundary_dou_weight),
                        cldice_w=arch.get("loss_cldice", cfg.cldice_weight),
                        cldice_iters=cfg.cldice_iters).to(DEVICE)

    start_epoch, best_metric, best_state = 0, -1.0, None
    if ckpt_path:
        ck = load_ckpt(ckpt_path, model=model, opt=opt, strict=False)
        if ck:
            start_epoch = ck["epoch"]
            extra = ck.get("extra") or {}
            best_metric = extra.get("best_metric", -1.0)

    tloader = wrap_loader(train_loader)
    last_save = time.time()

    for epoch in range(start_epoch, epochs):
        model.train()
        for batch in tloader:
            img = batch["img"].to(DEVICE)
            sem = batch["sem"].to(DEVICE)
            bnd = batch["bnd"].to(DEVICE)
            with amp_autocast():
                sem_l, bnd_l = model(img)
                loss = crit(sem_l, bnd_l, sem, bnd)
            backward_step(loss, opt, scaler,
                          params=[p for p in model.parameters() if p.requires_grad],
                          max_grad_norm=5.0)
            if ckpt_path and time.time() - last_save > save_every:
                save_ckpt(ckpt_path, model=model, opt=opt, epoch=epoch,
                          extra={"best_metric": best_metric})
                last_save = time.time()

        # ---- validation + best-val tracking ---- #
        val = evaluate(model, val_loader, kind)
        score = val.get(primary, float("nan"))
        if not np.isnan(score) and score > best_metric:
            best_metric = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if best_path:
                save_ckpt(best_path, model=model, epoch=epoch,
                          extra={"best_metric": best_metric, "val": {k: val[k] for k in val if k != '_per_image'}})
        if ckpt_path:
            save_ckpt(ckpt_path, model=model, opt=opt, epoch=epoch + 1,
                      extra={"best_metric": best_metric})

    # restore best-val before returning (Architecture Part 6.5 Step 4)
    if best_state is not None:
        model.load_state_dict(best_state)
    final = evaluate(model, val_loader, kind)
    final["best_metric"] = best_metric
    final["primary"] = primary
    return final


def make_loader(dataset, batch_size, shuffle, num_workers=None):
    nw = cfg.num_workers if num_workers is None else num_workers
    # NEVER drop_last for the small benchmark sets / low-label budgets — a budget
    # of 4 images with batch 8 would otherwise yield zero training batches.
    bs = min(batch_size, len(dataset)) if len(dataset) > 0 else batch_size
    return DataLoader(dataset, batch_size=max(1, bs), shuffle=shuffle,
                      num_workers=nw, drop_last=False, pin_memory=False)
