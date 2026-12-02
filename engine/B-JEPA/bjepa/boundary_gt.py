"""Boundary targets.

Two distinct boundary objects live here:

  * ``h_edge_target`` — the LABEL-FREE B-JEPA target B_H(x) (Architecture 7.3):
        B_H(x) = Pool_{pxp}( 1[ ||grad H(x)||_2 >= tau_e ] )
    computed from the Hematoxylin channel (H stains nuclei -> its edges are
    membranes).  Returned at patch-grid resolution (GRID x GRID), values in
    [0,1] (occupancy fraction per patch), used with BCEWithLogits.

  * ``make_boundary_gt`` — the SUPERVISED boundary GT from instance labels
    (Architecture Module 9, Stage 3 only): 1-px erosion border of foreground.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import GRID, IMG_SIZE, PATCH_SIZE


def h_edge_target(H: np.ndarray, grid: int = GRID, patch_size: int = PATCH_SIZE,
                  tau: float = 0.10, occupancy: float = 0.10) -> np.ndarray:
    """Label-free boundary occupancy from the H channel.

    Args:
        H: HxW float in [0,1] (Hematoxylin intensity from stain.py).
        tau: gradient-magnitude threshold (on the [0,1] H channel).
        occupancy: a patch is "boundary" if its edge-pixel fraction >= this.
    Returns:
        (grid, grid) float32 in {0,1} occupancy map.
    """
    H = H.astype(np.float32)
    if H.ndim == 3:
        H = H.mean(axis=2)
    h = grid * patch_size
    if H.shape != (h, h):
        H = cv2.resize(H, (h, h), interpolation=cv2.INTER_LINEAR)
    gx = cv2.Sobel(H, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(H, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    edges = (grad >= tau).astype(np.float32)
    # Average-pool edge indicator into patches, then threshold by occupancy.
    pooled = cv2.resize(edges, (grid, grid), interpolation=cv2.INTER_AREA)
    return (pooled >= occupancy).astype(np.float32)


def make_boundary_gt(instance_mask: np.ndarray) -> np.ndarray:
    """Supervised pixel boundary GT from an instance/binary mask (Stage 3).

    Uses per-instance erosion so touching objects keep a separating contour,
    which is what the watershed split needs (Architecture Module 9).
    """
    inst = instance_mask
    boundary = np.zeros(inst.shape[:2], dtype=np.float32)
    kernel = np.ones((3, 3), np.uint8)
    ids = np.unique(inst)
    ids = ids[ids != 0]
    if ids.size == 0:
        # binary foreground fallback
        fg = (inst > 0).astype(np.uint8)
        er = cv2.erode(fg, kernel)
        return (fg - er).astype(np.float32)
    for i in ids:
        obj = (inst == i).astype(np.uint8)
        er = cv2.erode(obj, kernel)
        boundary = np.maximum(boundary, (obj - er).astype(np.float32))
    return boundary


def semantic_gt(instance_mask: np.ndarray) -> np.ndarray:
    """Binary foreground GT from an instance mask."""
    return (instance_mask > 0).astype(np.float32)
