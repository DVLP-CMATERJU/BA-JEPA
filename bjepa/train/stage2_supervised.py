"""Stage 2: the supervised read-out, one experiment cell, and the result store.

Protocol details that move the numbers:
  * the stain reference is fitted on a training image before any dataset is
    built (the first image of the seed-0 carved split; the train fold on PanNuke);
  * GlaS and CoNSeP carve 20% of the training pool for selection, PanNuke uses
    its validation fold; validation is capped at 64 images;
  * selection is object Dice on glands and semantic Dice on nuclei, evaluated
    every epoch, and the best epoch is restored before testing.
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import DEVICE, cfg, set_seed
from ..datasets.loaders import (Sample, cap_validation, label_budget, load_dataset,
                                pannuke_split, split_train_val)
from ..datasets.tiles import FullImageDataset, TiledSegDataset
from ..inference import evaluate_native, validate
from ..losses.hv import distance_loss
from ..losses.supervised import SupervisedLoss
from ..models.segmodel import build_model, save_checkpoint
from ..runtime import autocast, backward_step, make_scaler, warmup_cosine
from ..stain import prime_normalizer

Split = Tuple[List[Sample], Optional[List[Sample]], List[Sample]]


def load_split(dataset: str, fold: int = 0, max_train: int = 0,
               max_test: int = 0) -> Split:
    """(training pool, validation or None, test). None means carve per seed."""
    if dataset == "pannuke":
        return pannuke_split(fold, max_train, max_test)
    train, test = load_dataset(dataset)
    return train, None, test


def prime_stain(split: Split) -> None:
    pool, val, _ = split
    reference = pool if val is not None else split_train_val(pool, 0)[0]
    prime_normalizer(reference[0].load()[0])


def carve(pool: Sequence[Sample], val: Optional[Sequence[Sample]], seed: int
          ) -> Tuple[List[Sample], List[Sample]]:
    train, val = (split_train_val(pool, seed) if val is None
                  else (list(pool), list(val)))
    return train, cap_validation(val, seed)


def make_loader(ds, shuffle: bool) -> DataLoader:
    return DataLoader(ds, batch_size=max(1, min(cfg.batch, len(ds))), shuffle=shuffle,
                      num_workers=cfg.num_workers, drop_last=False)


def supervised_loss(model, batch: Dict[str, torch.Tensor], criterion) -> torch.Tensor:
    image = batch["image"].to(DEVICE)
    sem_gt, bnd_gt = batch["sem"].to(DEVICE), batch["bnd"].to(DEVICE)
    with autocast():
        sem, bnd, hv = model(image)
        loss = criterion(sem, bnd, sem_gt, bnd_gt)
    if hv is not None:
        loss = loss + cfg.hv_weight * distance_loss(
            hv.float(), batch["hv"].to(DEVICE).float(), (sem_gt > 0.5).float())
    return loss


def train_model(model, train_loader, val_loader, dataset: str, epochs: int,
                enhanced: Optional[bool] = None, tag: str = "",
                curve: Optional[List[float]] = None) -> float:
    """Train in place, restore the best validation epoch, return its score."""
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.param_groups(), weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, warmup_cosine(max(1, epochs // 10), epochs, offset=1))
    scaler = make_scaler()
    criterion = SupervisedLoss(dataset, enhanced).to(DEVICE)
    trainable = [p for p in model.parameters() if p.requires_grad]
    select = cfg.select_metric(dataset)
    best, best_state = -1.0, None
    report_every = max(1, epochs // 6)

    for epoch in range(epochs):
        model.train()
        t0, losses = time.time(), []
        for batch in train_loader:
            loss = supervised_loss(model, batch, criterion)
            backward_step(loss, opt, scaler, params=trainable, max_grad_norm=cfg.grad_clip)
            losses.append(float(loss.detach()))
        val = validate(model, val_loader, dataset)
        score = val.get(select, float("nan"))
        if curve is not None:
            curve.append(float(val.get("dice", float("nan"))))
        if not np.isnan(score) and score > best:
            best = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if (epoch + 1) % report_every == 0 or epoch + 1 == epochs:
            print(f"[stage2] {tag} epoch {epoch + 1}/{epochs} loss={np.mean(losses):.4f} "
                  f"val_{select}={score:.4f} best={best:.4f} ({time.time() - t0:.0f}s)",
                  flush=True)
        sched.step()

    if best_state is not None:
        model.load_state_dict(best_state)
    return best


def run_cell(dataset: str, method: str, split: Split, seed: int = 0, fold: int = 0,
             budget: int = 0, keep_order: bool = True, epochs: Optional[int] = None,
             regime: Optional[str] = None, decoder: Optional[str] = None,
             use_hv: Optional[bool] = None, rank: Optional[int] = None,
             alpha: Optional[float] = None, enhanced: Optional[bool] = None,
             ops: Optional[Sequence[str]] = None,
             object_hausdorff: bool = False, det_radii: Optional[Sequence[float]] = None,
             save_to: Optional[str] = None, verbose: bool = False) -> Dict[str, object]:
    """Train one configuration on one split and score it on the test set.

    The stain normaliser must already be primed (``prime_stain``).
    """
    set_seed(seed)
    pool, val, test = split
    train, val = carve(pool, val, seed)
    train, _ = label_budget(train, budget, seed, keep_order)

    model = build_model(method, dataset, regime=regime, decoder=decoder,
                        use_hv=use_hv, rank=rank, alpha=alpha)
    has_hv = model.hv_head is not None
    train_loader = make_loader(TiledSegDataset(train, train=True, use_hv=has_hv), True)
    val_loader = make_loader(TiledSegDataset(val, train=False), False)
    epochs = epochs or cfg.epochs(dataset, method)
    info = model.report()
    tag = f"{dataset}/{method}/f{fold}/b{budget or 'all'}/s{seed}"
    print(f"[stage2] {tag}: {len(train_loader.dataset)} tiles from {len(train)} images, "
          f"{len(val)} val, {epochs} ep, {info['regime']}+{info['decoder']}, "
          f"hv={has_hv}, trainable {info['trainable_M']:.3f}M", flush=True)

    best = train_model(model, train_loader, val_loader, dataset, epochs, enhanced, tag)
    if save_to:
        save_checkpoint(model, save_to, dataset=dataset, method=method, seed=seed,
                        fold=fold, budget=budget, best_val=best)

    res = evaluate_native(model, FullImageDataset(test), dataset, ops,
                          object_hausdorff=object_hausdorff, det_radii=det_radii,
                          verbose=verbose)
    per_image = res.pop("_per_image")
    row = {"dataset": dataset, "method": method, "seed": seed, "fold": fold,
           "budget": budget, "regime": info["regime"], "decoder": info["decoder"],
           "use_hv": has_hv, "enhanced_loss": cfg.enhanced_loss if enhanced is None else enhanced,
           "epochs": epochs, "n_train": len(train), "n_test": len(test),
           "rank": rank or cfg.rank, "trainable_M": round(info["trainable_M"], 3),
           "select_metric": cfg.select_metric(dataset), "best_val": best, **res}
    print(f"[stage2] {tag} TEST dice={row['dice']:.4f} obj={row['object_dice']:.4f} "
          f"aji={row['aji']:.4f} pq={row['pq']:.4f} hd95={row['hd95']:.2f}", flush=True)
    return {"row": row, "per_image": per_image, "model": model}


# --------------------------------------------------------------------------- #
# result store (one JSON line per cell)                                        #
# --------------------------------------------------------------------------- #
def results_path(name: str) -> str:
    os.makedirs(cfg.bench_dir, exist_ok=True)
    return os.path.join(cfg.bench_dir, name)


def load_results(path: str) -> List[Dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def append_result(path: str, row: Dict, per_image: Optional[Dict] = None) -> None:
    rec = dict(row)
    if per_image is not None:
        rec["per_image"] = per_image
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")


def already_done(rows: Sequence[Dict], **key) -> bool:
    return any(all(r.get(k) == v for k, v in key.items()) for r in rows)
