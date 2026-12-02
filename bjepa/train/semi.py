"""Semi-supervised co-training, configurations (d) and (d'), Eq. (semi).

    L = L_sup(labelled) + lambda(t) * || sigma(f_s(x + n)) - sigma(f_t(x)) ||^2

K annotated images train the student; the rest of the same training pool is
used without labels. The teacher is an exponential moving average of the
student (decay 0.99, buffers copied), lambda(t) follows the sigmoid ramp over
the first half of training, and n is Gaussian noise with sigma 0.1.
"""
from __future__ import annotations

import copy
import math
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from ..config import DEVICE, cfg, set_seed
from ..datasets.loaders import cap_validation, label_budget, split_train_val
from ..datasets.tiles import FullImageDataset, TiledSegDataset
from ..inference import evaluate_native, validate
from ..losses.supervised import SupervisedLoss
from ..models.segmodel import build_model, save_checkpoint
from ..runtime import autocast, backward_step, make_scaler, warmup_cosine
from .stage2_supervised import Split, make_loader, supervised_loss


def rampup(epoch: int, length: int) -> float:
    if length <= 0:
        return 1.0
    x = min(1.0, max(0.0, epoch / float(length)))
    return float(math.exp(-5.0 * (1.0 - x) ** 2))


@torch.no_grad()
def ema_update(teacher, student, decay: float) -> None:
    for t, s in zip(teacher.parameters(), student.parameters()):
        t.mul_(decay).add_(s.detach(), alpha=1.0 - decay)
    for tb, sb in zip(teacher.buffers(), student.buffers()):
        tb.copy_(sb)


def train_semi(model, labelled_loader, unlabelled_loader, val_loader, dataset: str,
               epochs: int, enhanced: Optional[bool] = None) -> float:
    """Mean-Teacher training in place; restores the best validation epoch."""
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.param_groups(), weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, warmup_cosine(max(1, epochs // 10), epochs, offset=1))
    teacher = copy.deepcopy(model).to(DEVICE)
    for p in teacher.parameters():
        p.requires_grad_(False)
    teacher.eval()
    scaler = make_scaler()
    criterion = SupervisedLoss(dataset, enhanced).to(DEVICE)
    trainable = [p for p in model.parameters() if p.requires_grad]
    ramp_len = int(cfg.rampup_fraction * epochs)
    select = cfg.select_metric(dataset)
    unlab_iter = iter(unlabelled_loader) if unlabelled_loader is not None else None
    best, best_state = -1.0, None

    for epoch in range(epochs):
        model.train()
        w = cfg.lambda_max * rampup(epoch, ramp_len)
        for batch in labelled_loader:
            loss = supervised_loss(model, batch, criterion)
            if w > 1e-6 and unlab_iter is not None:
                try:
                    ub = next(unlab_iter)
                except StopIteration:
                    unlab_iter = iter(unlabelled_loader)
                    ub = next(unlab_iter)
                x = ub["image"].to(DEVICE)
                with torch.no_grad():
                    target = torch.sigmoid(teacher(x)[0])
                with autocast():
                    pred = torch.sigmoid(model(x + torch.randn_like(x) * cfg.noise_std)[0])
                    loss = loss + w * F.mse_loss(pred, target)
            backward_step(loss, opt, scaler, params=trainable, max_grad_norm=cfg.grad_clip)
            ema_update(teacher, model, cfg.ema_decay)

        score = validate(model, val_loader, dataset).get(select, float("nan"))
        if not np.isnan(score) and score > best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"[semi] epoch {epoch + 1}/{epochs} lambda={w:.3f} val_{select}={score:.4f}",
              flush=True)
        sched.step()

    if best_state is not None:
        model.load_state_dict(best_state)
    return best


def run_semi_cell(dataset: str, split: Split, budget: int, seed: int,
                  method: str = "bjepa_fm_semi", epochs: Optional[int] = None,
                  enhanced: Optional[bool] = None, ops: Optional[Sequence[str]] = None,
                  save_to: Optional[str] = None) -> Dict[str, object]:
    """One (K, seed) cell. Validation is carved once with seed 0; the labelled set
    is the first K of a seed-``seed`` permutation of the remaining pool."""
    pool, val, test = split
    if val is None:
        pool, val = split_train_val(pool, 0)
    val = cap_validation(val, 0)
    set_seed(seed)
    labelled, unlabelled = label_budget(pool, budget, seed, keep_order=False)

    use_hv = cfg.use_hv and cfg.kind(dataset) == "nuclei"
    lab_loader = make_loader(TiledSegDataset(labelled, train=True, use_hv=use_hv), True)
    unlab_loader = (make_loader(TiledSegDataset(unlabelled, train=True), True)
                    if unlabelled else None)
    val_loader = make_loader(TiledSegDataset(val, train=False), False)

    model = build_model(method, dataset, use_hv=use_hv)
    epochs = epochs or cfg.epochs(dataset, method)
    print(f"[semi] {dataset}/{method} K={budget or 'all'} s{seed}: {len(labelled)} labelled, "
          f"{len(unlabelled)} unlabelled, {len(val)} val, {len(test)} test", flush=True)
    best = train_semi(model, lab_loader, unlab_loader, val_loader, dataset, epochs, enhanced)
    if save_to:
        save_checkpoint(model, save_to, dataset=dataset, method=method, seed=seed,
                        budget=budget, best_val=best)

    res = evaluate_native(model, FullImageDataset(test), dataset, ops)
    per_image = res.pop("_per_image")
    row = {"dataset": dataset, "method": method, "seed": seed, "budget": budget,
           "use_hv": use_hv, "n_labelled": len(labelled), "n_unlabelled": len(unlabelled),
           "epochs": epochs, "best_val": best, **res}
    print(f"[semi] TEST aji={row['aji']:.4f} pq={row['pq']:.4f} "
          f"obj={row['object_dice']:.4f}", flush=True)
    return {"row": row, "per_image": per_image, "model": model}
