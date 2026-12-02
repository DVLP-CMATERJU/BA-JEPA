"""Every evaluation metric reported in the main results.

Semantic scores and HD-95 are computed on the cleaned foreground mask; the
instance scores on the instance map. Both are scored at native resolution.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .boundary import boundary_points, hd95, object_hausdorff
from .detection import centroids, detection_f1, detection_sweep, pair_coordinates
from .instance import (aggregated_jaccard, object_dice, object_f1, pairwise_overlap,
                       panoptic_quality, pixel_scores, remap_label)

METRIC_KEYS = ("dice", "iou", "precision", "recall", "f1", "accuracy", "aji",
               "pq", "bpq", "dq", "sq", "object_dice", "object_f1",
               "object_precision", "object_recall", "hd95", "n_pred", "n_gt")

HIGHER_IS_BETTER = {k: True for k in METRIC_KEYS}
HIGHER_IS_BETTER.update(hd95=False, obj_hausdorff=False, n_pred=True, n_gt=True)


def score_image(gt_inst: np.ndarray, pred_inst: np.ndarray, sem_bin: np.ndarray,
                with_object_hausdorff: bool = False,
                det_radii: Optional[Sequence[float]] = None,
                haus_fallback_k: Optional[int] = None) -> Dict[str, float]:
    gt_inst = np.asarray(gt_inst, np.int32)
    pred_inst = np.asarray(pred_inst, np.int32)
    gt_bin = gt_inst > 0
    row: Dict[str, float] = dict(pixel_scores(sem_bin, gt_bin))
    pq = panoptic_quality(gt_inst, pred_inst)
    of1 = object_f1(gt_inst, pred_inst)
    row.update(aji=aggregated_jaccard(gt_inst, pred_inst),
               pq=pq["pq"], bpq=pq["pq"], dq=pq["dq"], sq=pq["sq"],
               object_dice=object_dice(gt_inst, pred_inst),
               object_f1=of1["f1"], object_precision=of1["precision"],
               object_recall=of1["recall"],
               hd95=hd95(sem_bin, gt_bin),
               n_pred=float(len(np.unique(pred_inst)) - 1),
               n_gt=float(len(np.unique(gt_inst)) - 1))
    if with_object_hausdorff:
        row["obj_hausdorff"] = object_hausdorff(gt_inst, pred_inst, haus_fallback_k)
    if det_radii:
        row.update(detection_sweep(gt_inst, pred_inst, det_radii))
    return row


def safe_mean(values) -> float:
    arr = np.asarray(list(values), np.float64)
    if arr.size == 0 or np.all(np.isnan(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def aggregate(rows: List[Dict[str, float]]) -> Dict[str, float]:
    """NaN-aware mean over per-image rows."""
    if not rows:
        return {}
    return {k: safe_mean(r[k] for r in rows) for k in rows[0]}


__all__ = ["pixel_scores", "remap_label", "pairwise_overlap", "aggregated_jaccard",
           "panoptic_quality", "object_dice", "object_f1", "hd95",
           "boundary_points", "object_hausdorff", "centroids", "pair_coordinates",
           "detection_f1", "detection_sweep", "score_image", "safe_mean",
           "aggregate", "METRIC_KEYS", "HIGHER_IS_BETTER"]
