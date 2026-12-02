"""Centroid-matched detection F1, the nuclei-literature convention.

Not the IoU-matched object F1 of ``metrics.instance``: HoVer-Net and its
successors match by Hungarian assignment on centroid distance and discard pairs
beyond a radius. The radius moves the number materially, so a sweep is reported
rather than a single value; pin it to whichever published column is being
compared against.
"""
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
import scipy.ndimage as ndi
from scipy.optimize import linear_sum_assignment

from ..config import cfg


def centroids(inst: np.ndarray) -> np.ndarray:
    """Centre of mass of every object, as (N, 2) in (row, col)."""
    ids = np.unique(inst)
    ids = ids[ids != 0]
    if len(ids) == 0:
        return np.empty((0, 2), np.float64)
    coords = ndi.center_of_mass(inst > 0, inst, ids)
    return np.asarray(coords, dtype=np.float64).reshape(-1, 2)


def pair_coordinates(set_a: np.ndarray, set_b: np.ndarray, radius: float
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hungarian assignment on centroid distance, then drop distant pairs.

    Returns (paired, unpaired_a, unpaired_b) as index arrays.
    """
    if len(set_a) == 0 or len(set_b) == 0:
        return (np.empty((0, 2), int), np.arange(len(set_a)), np.arange(len(set_b)))

    dist = np.linalg.norm(set_a[:, None, :] - set_b[None, :, :], axis=-1)
    rows, cols = linear_sum_assignment(dist)

    keep = dist[rows, cols] <= radius
    rows, cols = rows[keep], cols[keep]

    paired = np.stack([rows, cols], axis=1)
    unpaired_a = np.setdiff1d(np.arange(len(set_a)), rows)
    unpaired_b = np.setdiff1d(np.arange(len(set_b)), cols)
    return paired, unpaired_a, unpaired_b


def detection_f1(gt_inst: np.ndarray, pred_inst: np.ndarray,
                 radius: float = None) -> Dict[str, float]:
    """Centroid-matched detection F1 at one radius."""
    radius = cfg.det_radius if radius is None else radius
    g = centroids(gt_inst)
    p = centroids(pred_inst)

    if len(g) == 0 and len(p) == 0:
        return {"f1": 1.0, "precision": 1.0, "recall": 1.0,
                "tp": 0, "fp": 0, "fn": 0, "radius": float(radius)}

    paired, unpaired_g, unpaired_p = pair_coordinates(g, p, radius)
    tp = len(paired)
    fn = len(unpaired_g)
    fp = len(unpaired_p)

    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    return {"f1": float(f1), "precision": float(precision), "recall": float(recall),
            "tp": tp, "fp": fp, "fn": fn, "radius": float(radius)}


def detection_sweep(gt_inst: np.ndarray, pred_inst: np.ndarray,
                    radii: Sequence[float] = (6, 12, 15, 20)) -> Dict[str, float]:
    """Detection F1 across several radii.

    Always report the sweep alongside any single value: the radius alone can
    move the number by more than the gap between competing published systems.
    """
    out: Dict[str, float] = {}
    for r in radii:
        res = detection_f1(gt_inst, pred_inst, r)
        out[f"det_f1@{int(r)}"] = res["f1"]
        out[f"precision@{int(r)}"] = res["precision"]
        out[f"recall@{int(r)}"] = res["recall"]
    return out
