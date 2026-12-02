"""Boundary metrics: HD-95 and the GlaS object-level Hausdorff distance.

HD-95 is the larger of the two directed 95th-percentile distances between the
predicted and reference foreground boundaries.

Object-Hausdorff (Sirinukunwattana et al., 2017):

    H(G,S) = 1/2 [ sum_i w_i H(G_i, S_sigma(i)) + sum_j w~_j H(G_tau(j), S_j) ]

with area weights, sigma/tau the largest-overlap counterpart, and H the full
(maximum) symmetric Hausdorff. An object with no overlap takes the counterpart
at the smallest Hausdorff distance.
"""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree
from skimage.segmentation import find_boundaries

from .instance import remap_label


def boundary_points(mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(find_boundaries(mask.astype(bool), mode="inner"))
    return np.stack([ys, xs], axis=1).astype(np.float64)


def hd95(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    """NaN when either boundary is empty; ``aggregate`` skips those images."""
    a, b = boundary_points(pred_bin), boundary_points(gt_bin)
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    fwd = np.percentile(cKDTree(b).query(a, k=1)[0], 95)
    bwd = np.percentile(cKDTree(a).query(b, k=1)[0], 95)
    return float(max(fwd, bwd))


def _object_index(inst: np.ndarray) -> Dict[int, Tuple]:
    """label -> (boundary points, k-d tree, area, bbox, centroid), from bounding boxes."""
    out: Dict[int, Tuple] = {}
    for label, sl in enumerate(ndi.find_objects(inst), start=1):
        if sl is None:
            continue
        ys, xs = sl
        y0, x0 = max(0, ys.start - 1), max(0, xs.start - 1)
        sub = inst[y0:ys.stop + 1, x0:xs.stop + 1] == label
        yy, xx = np.nonzero(find_boundaries(sub, mode="inner"))
        if yy.size == 0:
            yy, xx = np.nonzero(sub)
        pts = np.stack([yy + y0, xx + x0], axis=1).astype(np.float64)
        out[label] = (pts, cKDTree(pts), int(sub.sum()), sl, pts.mean(axis=0))
    return out


def _hausdorff(a: Tuple, b: Tuple) -> float:
    return float(max(b[1].query(a[0], k=1)[0].max(), a[1].query(b[0], k=1)[0].max()))


def _directed(a_inst, b_inst, a_idx, b_idx, fallback_k: Optional[int]) -> float:
    total = float(sum(r[2] for r in a_idx.values()))
    if total <= 0 or not b_idx:
        return float("nan")
    b_ids = sorted(b_idx)
    b_tree = cKDTree(np.array([b_idx[j][4] for j in b_ids]))
    acc = 0.0
    for i, rec in a_idx.items():
        sl = rec[3]
        ov = b_inst[sl][a_inst[sl] == i]
        ov = ov[ov != 0]
        if ov.size:
            lab, cnt = np.unique(ov, return_counts=True)
            h = _hausdorff(rec, b_idx[int(lab[np.argmax(cnt)])])
        else:
            k = len(b_ids) if fallback_k is None else min(fallback_k, len(b_ids))
            near = np.atleast_1d(b_tree.query(rec[4], k=k)[1])
            h = min(_hausdorff(rec, b_idx[b_ids[int(t)]]) for t in near)
        acc += (rec[2] / total) * h
    return acc


def object_hausdorff(gt_inst: np.ndarray, pred_inst: np.ndarray,
                     fallback_k: Optional[int] = None) -> float:
    """NaN if either map is empty. ``fallback_k`` limits the no-overlap search to
    the k nearest counterparts by centroid (16 on CoNSeP); None searches all."""
    gt = remap_label(np.asarray(gt_inst, np.int32))
    pred = remap_label(np.asarray(pred_inst, np.int32))
    if gt.max() == 0 or pred.max() == 0:
        return float("nan")
    g_idx, p_idx = _object_index(gt), _object_index(pred)
    return float(0.5 * (_directed(gt, pred, g_idx, p_idx, fallback_k)
                        + _directed(pred, gt, p_idx, g_idx, fallback_k)))
