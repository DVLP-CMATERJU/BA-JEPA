"""Pixel and instance metrics: Dice, IoU, AJI, Panoptic Quality, object Dice, object F1.

Semantic Dice is blind to how a mask is partitioned, so a model can score highly
while merging every pair of touching objects; the instance metrics expose that.

Pairwise overlaps come from one bincount over the label product, O(H*W) rather
than O(H*W*n_objects); the values equal the per-object loop exactly.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from ..config import cfg

EPS = 1e-6


def pixel_scores(pred_bin: np.ndarray, gt_bin: np.ndarray) -> Dict[str, float]:
    p, g = pred_bin.astype(bool), gt_bin.astype(bool)
    tp = int((p & g).sum())
    fp = int((p & ~g).sum())
    fn = int((~p & g).sum())
    tn = int(p.size - tp - fp - fn)
    prec = (tp + EPS) / (tp + fp + EPS)
    rec = (tp + EPS) / (tp + fn + EPS)
    return {"dice": float((2 * tp + EPS) / (2 * tp + fp + fn + EPS)),
            "iou": float((tp + EPS) / (tp + fp + fn + EPS)),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(2 * prec * rec / (prec + rec + EPS)),
            "accuracy": float((tp + tn + EPS) / (tp + fp + fn + tn + EPS))}


def remap_label(inst: np.ndarray) -> np.ndarray:
    """Consecutive ids 1..K, background 0."""
    ids = np.unique(inst)
    ids = ids[ids != 0]
    lut = np.zeros(int(inst.max()) + 1 if inst.size else 1, np.int32)
    lut[ids] = np.arange(1, len(ids) + 1, dtype=np.int32)
    return lut[np.maximum(inst, 0)]


def pairwise_overlap(gt: np.ndarray, pred: np.ndarray
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(intersection, union, gt_area, pred_area) for consecutive-labelled maps.

    Union is filled only where the pair overlaps, as in the HoVer-Net reference.
    """
    n_g, n_p = int(gt.max()), int(pred.max())
    g_area = np.bincount(gt.ravel(), minlength=n_g + 1)[1:].astype(np.float64)
    p_area = np.bincount(pred.ravel(), minlength=n_p + 1)[1:].astype(np.float64)
    both = (gt > 0) & (pred > 0)
    codes = (gt[both].astype(np.int64) - 1) * n_p + (pred[both].astype(np.int64) - 1)
    inter = np.bincount(codes, minlength=n_g * n_p).reshape(n_g, n_p).astype(np.float64)
    union = np.where(inter > 0, g_area[:, None] + p_area[None, :] - inter, 0.0)
    return inter, union, g_area, p_area


def aggregated_jaccard(gt: np.ndarray, pred: np.ndarray) -> float:
    """Eq. (aji). Each ground-truth object takes its best-IoU prediction; every
    unmatched object on either side is charged to the denominator."""
    gt, pred = remap_label(gt), remap_label(pred)
    if gt.max() == 0 and pred.max() == 0:
        return 1.0
    if gt.max() == 0 or pred.max() == 0:
        return 0.0
    inter, union, g_area, p_area = pairwise_overlap(gt, pred)
    iou = inter / (union + EPS)
    best = np.argmax(iou, axis=1)
    paired_g = np.nonzero(iou.max(axis=1) > 0.0)[0]
    paired_p = best[paired_g]
    total_i = inter[paired_g, paired_p].sum()
    total_u = union[paired_g, paired_p].sum()
    total_u += g_area[np.setdiff1d(np.arange(len(g_area)), paired_g)].sum()
    total_u += p_area[np.setdiff1d(np.arange(len(p_area)), paired_p)].sum()
    return float(total_i / (total_u + EPS))


def panoptic_quality(gt: np.ndarray, pred: np.ndarray,
                     match_iou: float = None) -> Dict[str, float]:
    """Eq. (pq): PQ = DQ x SQ, with a unique match at IoU > 0.5."""
    match_iou = cfg.match_iou if match_iou is None else match_iou
    gt, pred = remap_label(gt), remap_label(pred)
    if gt.max() == 0 and pred.max() == 0:
        return {"dq": 1.0, "sq": 1.0, "pq": 1.0}
    if gt.max() == 0 or pred.max() == 0:
        return {"dq": 0.0, "sq": 0.0, "pq": 0.0}
    inter, union, _, _ = pairwise_overlap(gt, pred)
    iou = inter / (union + EPS)
    n_g, n_p = iou.shape
    pairs = np.argwhere(iou > match_iou)
    matched, used_g, used_p = [], set(), set()
    for k in np.argsort(-iou[pairs[:, 0], pairs[:, 1]]):
        g, p = pairs[k]
        if g in used_g or p in used_p:
            continue
        used_g.add(g)
        used_p.add(p)
        matched.append(iou[g, p])
    tp = len(matched)
    dq = tp / (tp + 0.5 * (n_p - tp) + 0.5 * (n_g - tp) + EPS)
    sq = sum(matched) / (tp + EPS) if tp else 0.0
    return {"dq": float(dq), "sq": float(sq), "pq": float(dq * sq)}


def _directed_object_dice(inter: np.ndarray, a_area: np.ndarray,
                          b_area: np.ndarray) -> float:
    """Rows index the reference objects; each takes its largest-overlap partner."""
    total = a_area.sum()
    if total == 0:
        return 0.0
    best = np.argmax(inter, axis=1)
    i = inter[np.arange(len(a_area)), best]
    d = np.where(i > 0, 2.0 * i / (a_area + b_area[best] + EPS), 0.0)
    return float(((a_area / total) * d).sum())


def object_dice(gt: np.ndarray, pred: np.ndarray) -> float:
    """The GlaS object Dice: area-weighted, symmetrised over both directions."""
    gt, pred = remap_label(gt), remap_label(pred)
    if gt.max() == 0 and pred.max() == 0:
        return 1.0
    if gt.max() == 0 or pred.max() == 0:
        return 0.0
    inter, _, g_area, p_area = pairwise_overlap(gt, pred)
    return 0.5 * (_directed_object_dice(inter.T, p_area, g_area)
                  + _directed_object_dice(inter, g_area, p_area))


def object_f1(gt: np.ndarray, pred: np.ndarray, match_iou: float = None) -> Dict[str, float]:
    """IoU-matched detection F1 (distinct from the centroid F1 of ``detection``)."""
    match_iou = cfg.match_iou if match_iou is None else match_iou
    gt, pred = remap_label(gt), remap_label(pred)
    n_g, n_p = int(gt.max()), int(pred.max())
    if n_g == 0 and n_p == 0:
        return {"f1": 1.0, "precision": 1.0, "recall": 1.0}
    if n_g == 0 or n_p == 0:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0}
    inter, union, _, _ = pairwise_overlap(gt, pred)
    tp = int(((inter / (union + EPS)).max(axis=1) > match_iou).sum())
    prec = tp / (n_p + EPS)
    rec = tp / (n_g + EPS)
    return {"f1": float(2 * prec * rec / (prec + rec + EPS)),
            "precision": float(prec), "recall": float(rec)}
