"""Native-resolution inference: tiling, dihedral TTA, Gaussian stitching, scoring.

Eq. (stitch):  y(u) = sum_k g_k(u) y_k(u) / sum_k g_k(u),
               g_k(u) = exp(-||u - c_k||^2 / 2 sigma_g^2),  sigma_g = 0.3 x 224

Stride 168 against a 224 tile gives every pixel at least two votes. The
distance maps are direction-sensitive, so a model with a distance head is read
out from a single un-augmented pass (as in HoVer-Net and CellViT).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .config import DEVICE, cfg
from .datasets.tiles import tile_coords, to_tensor
from .metrics import aggregate, score_image
from .metrics.instance import pixel_scores
from .postprocess import hv_to_instances, morph_clean, to_instances
from .runtime import autocast

D4_OPS: Dict[str, List[str]] = {
    "id": [],
    "r90": ["rot90"],
    "r180": ["rot90", "rot90"],
    "r270": ["rot90", "rot90", "rot90"],
    "h": ["hflip"],
    "v": ["vflip"],
    "hr90": ["hflip", "rot90"],
    "vr90": ["vflip", "rot90"],
}


def tta_ops(mode: Optional[str] = None) -> List[str]:
    mode = cfg.tta if mode is None else mode
    if mode == "none":
        return ["id"]
    if mode == "flips":
        return ["id", "h", "v", "r180"]
    return list(D4_OPS)


def _step(arr: np.ndarray, name: str, inverse: bool = False) -> np.ndarray:
    if name == "rot90":
        return np.rot90(arr, -1 if inverse else 1)
    return np.fliplr(arr) if name == "hflip" else np.flipud(arr)


def d4_apply(arr: np.ndarray, op: str) -> np.ndarray:
    for s in D4_OPS[op]:
        arr = _step(arr, s)
    return np.ascontiguousarray(arr)


def d4_invert(arr: np.ndarray, op: str) -> np.ndarray:
    for s in reversed(D4_OPS[op]):
        arr = _step(arr, s, inverse=True)
    return np.ascontiguousarray(arr)


def make_window(tile: int) -> np.ndarray:
    if cfg.stitch != "gaussian":
        return np.ones((tile, tile), np.float32)
    ax = np.arange(tile, dtype=np.float32) - (tile - 1) / 2.0
    sig = max(1.0, cfg.stitch_sigma * tile)
    g = np.exp(-(ax ** 2) / (2.0 * sig ** 2))
    return np.maximum(np.outer(g, g).astype(np.float32), 1e-3)


@torch.no_grad()
def predict_single(model, norm_u8: np.ndarray, want_hv: bool = False,
                   window: Optional[np.ndarray] = None):
    """Stitched (sem, bnd) probabilities, plus the H x W x 2 distance maps if asked."""
    t = cfg.tile
    window = make_window(t) if window is None else window
    h, w = norm_u8.shape[:2]
    coords = tile_coords(h, w, t, cfg.stride)
    sem = np.zeros((h, w), np.float32)
    bnd = np.zeros((h, w), np.float32)
    hv = np.zeros((h, w, 2), np.float32) if want_hv else None
    wsum = np.zeros((h, w), np.float32)
    for b in range(0, len(coords), cfg.eval_batch):
        chunk = coords[b:b + cfg.eval_batch]
        batch = torch.stack([to_tensor(norm_u8[y:y + t, x:x + t])
                             for y, x in chunk]).to(DEVICE)
        with autocast():
            sem_l, bnd_l, hv_l = model(batch)
        sp = torch.sigmoid(sem_l).float().cpu().numpy()
        bp = torch.sigmoid(bnd_l).float().cpu().numpy()
        hp = hv_l.float().cpu().numpy() if want_hv else None
        for j, (y, x) in enumerate(chunk):
            sem[y:y + t, x:x + t] += sp[j, 0] * window
            bnd[y:y + t, x:x + t] += bp[j, 0] * window
            if want_hv:
                hv[y:y + t, x:x + t] += np.moveaxis(hp[j], 0, -1) * window[..., None]
            wsum[y:y + t, x:x + t] += window
    wsum = np.maximum(wsum, 1e-6)
    if want_hv:
        return sem / wsum, bnd / wsum, hv / wsum[..., None]
    return sem / wsum, bnd / wsum


@torch.no_grad()
def predict_full(model, norm_u8: np.ndarray, ops: Sequence[str],
                 window: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """(sem, bnd) averaged over the TTA transforms."""
    window = make_window(cfg.tile) if window is None else window
    if list(ops) == ["id"]:
        return predict_single(model, norm_u8, window=window)
    h, w = norm_u8.shape[:2]
    sem = np.zeros((h, w), np.float32)
    bnd = np.zeros((h, w), np.float32)
    for op in ops:
        s, b = predict_single(model, d4_apply(norm_u8, op), window=window)
        sem += d4_invert(s, op)
        bnd += d4_invert(b, op)
    return sem / len(ops), bnd / len(ops)


def has_hv(model) -> bool:
    return getattr(model, "hv_head", None) is not None


@torch.no_grad()
def predict_instances(model, norm_u8: np.ndarray, dataset: str,
                      ops: Optional[Sequence[str]] = None) -> Dict[str, np.ndarray]:
    """Probability maps, the cleaned foreground and the instance map of one image."""
    pp = dict(cfg.postproc(dataset))
    fill, speck = pp.pop("fill_hole_max", 0), pp.pop("speck_min", 0)
    ops = tta_ops() if ops is None else ops
    if has_hv(model):
        sem, bnd, hv = predict_single(model, norm_u8, want_hv=True)
        inst = hv_to_instances(sem, np.transpose(hv, (2, 0, 1)), sem_thr=pp["sem_thr"])
    else:
        sem, bnd = predict_full(model, norm_u8, ops)
        hv = None
        inst = to_instances(sem, bnd, **pp)
    return {"sem": sem, "bnd": bnd, "hv": hv, "inst": inst,
            "sem_bin": morph_clean(sem > pp["sem_thr"], fill, speck)}


@torch.no_grad()
def evaluate_native(model, dataset_items, dataset: str,
                    ops: Optional[Sequence[str]] = None, object_hausdorff: bool = False,
                    det_radii: Optional[Sequence[float]] = None,
                    verbose: bool = False) -> Dict[str, object]:
    """Score a ``FullImageDataset`` at native resolution.

    Returns the per-metric means plus ``_per_image`` (metric -> list).
    """
    model.eval()
    haus_k = 16 if dataset == "consep" else None
    rows = []
    for k in range(len(dataset_items)):
        norm_u8, gt, name = dataset_items[k]
        out = predict_instances(model, norm_u8, dataset, ops)
        rows.append(score_image(gt, out["inst"], out["sem_bin"], object_hausdorff,
                                det_radii, haus_k))
        if verbose:
            r = rows[-1]
            print(f"  {name}: gt={r['n_gt']:.0f} pred={r['n_pred']:.0f} "
                  f"dice={r['dice']:.4f} obj_dice={r['object_dice']:.4f} "
                  f"aji={r['aji']:.4f} pq={r['pq']:.4f} hd95={r['hd95']:.2f}", flush=True)
    res: Dict[str, object] = dict(aggregate(rows))
    res["_per_image"] = {k: [r[k] for r in rows] for k in (rows[0] if rows else {})}
    return res


GLAND_TILE_PP = dict(sem_thr=0.5, bnd_thr=0.6, min_size=200)
NUCLEI_TILE_PP = dict(sem_thr=0.5, bnd_thr=0.5, min_size=10)


@torch.no_grad()
def evaluate_tiles(model, loader, dataset: str) -> Dict[str, float]:
    """Per-tile instance validation, used when selection is on object Dice."""
    from .metrics import aggregated_jaccard, hd95, object_dice, object_f1, panoptic_quality
    model.eval()
    pp = GLAND_TILE_PP if cfg.kind(dataset) == "gland" else NUCLEI_TILE_PP
    rows = []
    for batch in loader:
        with autocast():
            sem_l, bnd_l, _ = model(batch["image"].to(DEVICE))
        sp = torch.sigmoid(sem_l).float().cpu().numpy()
        bp = torch.sigmoid(bnd_l).float().cpu().numpy()
        gts = batch["inst"].numpy()
        for i in range(len(gts)):
            gt = gts[i]
            inst = to_instances(sp[i, 0], bp[i, 0], **pp)
            sem_bin, gt_bin = sp[i, 0] > pp["sem_thr"], gt > 0
            px = pixel_scores(sem_bin, gt_bin)
            rows.append({"dice": px["dice"], "iou": px["iou"],
                         "aji": aggregated_jaccard(gt, inst),
                         "pq": panoptic_quality(gt, inst)["pq"],
                         "object_dice": object_dice(gt, inst),
                         "object_f1": object_f1(gt, inst)["f1"],
                         "hd95": hd95(sem_bin, gt_bin)})
    return aggregate(rows)


@torch.no_grad()
def fast_validation(model, loader) -> Dict[str, float]:
    """Per-tile semantic Dice / IoU at threshold 0.5, the default selection signal."""
    model.eval()
    dices, ious = [], []
    for batch in loader:
        with autocast():
            sem_l, _, _ = model(batch["image"].to(DEVICE))
        p = (torch.sigmoid(sem_l) > 0.5).float()
        g = (batch["sem"].to(DEVICE).float() > 0.5).float()
        inter, ps, gs = (p * g).sum((1, 2, 3)), p.sum((1, 2, 3)), g.sum((1, 2, 3))
        dices += ((2 * inter + 1e-6) / (ps + gs + 1e-6)).cpu().tolist()
        ious += ((inter + 1e-6) / (ps + gs - inter + 1e-6)).cpu().tolist()
    return {"dice": float(np.mean(dices)) if dices else float("nan"),
            "iou": float(np.mean(ious)) if ious else float("nan"),
            "object_dice": float("nan")}


def validate(model, loader, dataset: str) -> Dict[str, float]:
    metric = cfg.select_metric(dataset)
    if metric in ("dice", "iou"):
        return fast_validation(model, loader)
    return evaluate_tiles(model, loader, dataset)
