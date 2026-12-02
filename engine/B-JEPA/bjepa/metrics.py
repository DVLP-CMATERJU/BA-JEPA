"""Segmentation metrics — Architecture Part 6.

Pixel: Dice, IoU, Precision, Recall, F1, Accuracy.
Nuclei instance: AJI, PQ / bPQ (fast HoVer-Net-style implementations).
Gland instance: Object-Dice, Object-F1 (with object Precision/Recall).
Boundary: HD-95 (mandatory in every table — Part 6).

``pixel_scores`` returns the full pixel-level dict in one pass (no extra cost) so
callers report Dice/IoU/Precision/Recall/F1/Accuracy together.  For a binary
foreground mask, pixel-F1 is mathematically identical to Dice; it is reported
explicitly because the benchmark table lists it as its own column.
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


# --------------------------------------------------------------------------- #
# pixel-level                                                                  #
# --------------------------------------------------------------------------- #
def _confusion(pred_bin: np.ndarray, gt_bin: np.ndarray):
    """Return (tp, fp, fn, tn) pixel counts as Python ints."""
    p = pred_bin.astype(bool); g = gt_bin.astype(bool)
    tp = int(np.logical_and(p, g).sum())
    fp = int(np.logical_and(p, ~g).sum())
    fn = int(np.logical_and(~p, g).sum())
    tn = int(p.size - tp - fp - fn)
    return tp, fp, fn, tn


def dice_score(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-6) -> float:
    p = pred_bin.astype(bool); g = gt_bin.astype(bool)
    inter = np.logical_and(p, g).sum()
    return float((2 * inter + eps) / (p.sum() + g.sum() + eps))


def iou_score(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-6) -> float:
    p = pred_bin.astype(bool); g = gt_bin.astype(bool)
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    return float((inter + eps) / (union + eps))


def precision_score(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-6) -> float:
    tp, fp, _fn, _tn = _confusion(pred_bin, gt_bin)
    return float((tp + eps) / (tp + fp + eps))


def recall_score(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-6) -> float:
    tp, _fp, fn, _tn = _confusion(pred_bin, gt_bin)
    return float((tp + eps) / (tp + fn + eps))


def f1_score(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-6) -> float:
    """Pixel F1 (== Dice for a binary mask; reported as its own table column)."""
    tp, fp, fn, _tn = _confusion(pred_bin, gt_bin)
    prec = (tp + eps) / (tp + fp + eps)
    rec = (tp + eps) / (tp + fn + eps)
    return float(2 * prec * rec / (prec + rec + eps))


def accuracy_score(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-6) -> float:
    tp, fp, fn, tn = _confusion(pred_bin, gt_bin)
    return float((tp + tn + eps) / (tp + fp + fn + tn + eps))


def pixel_scores(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-6) -> dict:
    """All pixel-level metrics in a single pass over the masks."""
    tp, fp, fn, tn = _confusion(pred_bin, gt_bin)
    prec = (tp + eps) / (tp + fp + eps)
    rec = (tp + eps) / (tp + fn + eps)
    return {
        "dice": float((2 * tp + eps) / (2 * tp + fp + fn + eps)),
        "iou": float((tp + eps) / (tp + fp + fn + eps)),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(2 * prec * rec / (prec + rec + eps)),
        "accuracy": float((tp + tn + eps) / (tp + fp + fn + tn + eps)),
    }


# --------------------------------------------------------------------------- #
# instance helpers                                                             #
# --------------------------------------------------------------------------- #
def remap_label(pred: np.ndarray) -> np.ndarray:
    """Relabel an instance map to contiguous ids 1..K (0 = background)."""
    pred = pred.copy()
    ids = list(np.unique(pred))
    if 0 in ids:
        ids.remove(0)
    out = np.zeros_like(pred, dtype=np.int32)
    for new_id, old_id in enumerate(ids, start=1):
        out[pred == old_id] = new_id
    return out


def _pairwise(true: np.ndarray, pred: np.ndarray):
    true_ids = list(np.unique(true)); pred_ids = list(np.unique(pred))
    # Callers remap to contiguous 1..K, but a fully-foreground map can have NO
    # background label (no 0).  Keep the "[0] is background" invariant so the
    # label->column lookup below never runs off the end of pred_masks.
    if not true_ids or true_ids[0] != 0:
        true_ids = [0] + true_ids
    if not pred_ids or pred_ids[0] != 0:
        pred_ids = [0] + pred_ids
    true_masks = [None] + [true == t for t in true_ids[1:]]
    pred_masks = [None] + [pred == p for p in pred_ids[1:]]
    nt, npd = len(true_ids) - 1, len(pred_ids) - 1
    inter = np.zeros((nt, npd), dtype=np.float64)
    union = np.zeros((nt, npd), dtype=np.float64)
    pred_col = {p: j for j, p in enumerate(pred_ids[1:])}   # label value -> 0-based column
    for ti in range(1, len(true_ids)):
        tm = true_masks[ti]
        for pi in np.unique(pred[tm]):
            if pi == 0:
                continue
            j = pred_col[pi]
            pm = pred_masks[j + 1]
            inter_v = np.logical_and(tm, pm).sum()
            inter[ti - 1, j] = inter_v
            union[ti - 1, j] = tm.sum() + pm.sum() - inter_v
    return true_ids, pred_ids, true_masks, pred_masks, inter, union


def get_fast_aji(true: np.ndarray, pred: np.ndarray) -> float:
    true = remap_label(true); pred = remap_label(pred)
    if true.max() == 0 and pred.max() == 0:
        return 1.0
    if true.max() == 0 or pred.max() == 0:
        return 0.0
    true_ids, pred_ids, true_masks, pred_masks, inter, union = _pairwise(true, pred)
    iou = inter / (union + 1e-6)
    if iou.shape[1] == 0:
        return 0.0
    paired_pred = np.argmax(iou, axis=1)
    iou_max = np.max(iou, axis=1)
    paired_true = np.nonzero(iou_max > 0.0)[0]
    paired_pred = paired_pred[paired_true]
    overall_inter = inter[paired_true, paired_pred].sum()
    overall_union = union[paired_true, paired_pred].sum()
    paired_true_set = set((paired_true + 1).tolist())
    paired_pred_set = set((paired_pred + 1).tolist())
    for ti in range(1, len(true_ids)):
        if ti not in paired_true_set:
            overall_union += true_masks[ti].sum()
    for pi in range(1, len(pred_ids)):
        if pi not in paired_pred_set:
            overall_union += pred_masks[pi].sum()
    return float(overall_inter / (overall_union + 1e-6))


def get_fast_pq(true: np.ndarray, pred: np.ndarray, match_iou: float = 0.5):
    """Return dict with dq, sq, pq (binary panoptic quality)."""
    true = remap_label(true); pred = remap_label(pred)
    if true.max() == 0 and pred.max() == 0:
        return {"dq": 1.0, "sq": 1.0, "pq": 1.0}
    if true.max() == 0 or pred.max() == 0:
        return {"dq": 0.0, "sq": 0.0, "pq": 0.0}
    true_ids, pred_ids, _, _, inter, union = _pairwise(true, pred)
    iou = inter / (union + 1e-6)
    nt, npd = iou.shape
    # greedy unique matching at iou > match_iou (>=0.5 guarantees uniqueness)
    paired_iou = []
    if nt > 0 and npd > 0:
        pairs = np.argwhere(iou > match_iou)
        used_t, used_p = set(), set()
        order = np.argsort(-iou[pairs[:, 0], pairs[:, 1]]) if len(pairs) else []
        for k in order:
            t, p = pairs[k]
            if t in used_t or p in used_p:
                continue
            used_t.add(t); used_p.add(p)
            paired_iou.append(iou[t, p])
    tp = len(paired_iou)
    fp = npd - tp
    fn = nt - tp
    dq = tp / (tp + 0.5 * fp + 0.5 * fn + 1e-6)
    sq = (sum(paired_iou) / (tp + 1e-6)) if tp > 0 else 0.0
    return {"dq": float(dq), "sq": float(sq), "pq": float(dq * sq)}


def _object_dice_directed(S: np.ndarray, G: np.ndarray) -> float:
    g_ids = np.unique(G); g_ids = g_ids[g_ids != 0]
    total_area = sum((G == i).sum() for i in g_ids)
    if total_area == 0:
        return 0.0
    acc = 0.0
    for i in g_ids:
        gi = G == i
        overlap = S[gi]
        ids = np.unique(overlap); ids = ids[ids != 0]
        if ids.size == 0:
            d = 0.0
        else:
            best = max(ids, key=lambda p: np.logical_and(gi, S == p).sum())
            sj = S == best
            inter = np.logical_and(gi, sj).sum()
            d = 2.0 * inter / (gi.sum() + sj.sum() + 1e-6)
        acc += (gi.sum() / total_area) * d
    return acc


def object_dice(true: np.ndarray, pred: np.ndarray) -> float:
    """Symmetric object-level Dice (GlaS/CRAG primary)."""
    true = remap_label(true); pred = remap_label(pred)
    if true.max() == 0 and pred.max() == 0:
        return 1.0
    if true.max() == 0 or pred.max() == 0:
        return 0.0
    return float(0.5 * (_object_dice_directed(pred, true) + _object_dice_directed(true, pred)))


def object_f1(true: np.ndarray, pred: np.ndarray, iou_thr: float = 0.5):
    true = remap_label(true); pred = remap_label(pred)
    nt, npd = int(true.max()), int(pred.max())
    if nt == 0 and npd == 0:
        return {"f1": 1.0, "precision": 1.0, "recall": 1.0}
    if nt == 0 or npd == 0:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0}
    _, _, _, _, inter, union = _pairwise(true, pred)
    iou = inter / (union + 1e-6)
    tp = int((iou.max(axis=1) > iou_thr).sum()) if iou.shape[1] else 0
    fp = npd - tp
    fn = nt - tp
    prec = tp / (tp + fp + 1e-6)
    rec = tp / (tp + fn + 1e-6)
    f1 = 2 * prec * rec / (prec + rec + 1e-6)
    return {"f1": float(f1), "precision": float(prec), "recall": float(rec)}


def _surface_coords(mask: np.ndarray) -> np.ndarray:
    from skimage.segmentation import find_boundaries
    b = find_boundaries(mask.astype(bool), mode="inner")
    ys, xs = np.nonzero(b)
    return np.stack([ys, xs], axis=1) if ys.size else np.empty((0, 2))


def hd95(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    """95th-percentile (symmetric) Hausdorff distance on mask boundaries."""
    a = _surface_coords(pred_bin)
    b = _surface_coords(gt_bin)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return float("nan")
    d = cdist(a, b)
    fwd = np.percentile(d.min(axis=1), 95)
    bwd = np.percentile(d.min(axis=0), 95)
    return float(max(fwd, bwd))
