"""From probability maps to instances.

Glands: seeds are the confident interior away from the predicted contour,
flooded over the negative distance transform of the foreground (Eq. markers).
Nuclei with a distance head: the HoVer-Net read-out, where the Sobel energy of
the distance maps marks the ridge between touching nuclei. Nuclei without one
(the probe) seed from distance-transform peaks instead.
"""
from __future__ import annotations

import cv2
import numpy as np
import scipy.ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from .config import cfg


def morph_clean(sem_bin: np.ndarray, fill_hole_max: int, speck_min: int) -> np.ndarray:
    """Fill holes up to ``fill_hole_max`` px and drop specks below ``speck_min`` px."""
    if not cfg.morph_cleanup or not sem_bin.any():
        return sem_bin
    out = sem_bin.copy()
    if fill_hole_max > 0:
        holes = ndi.binary_fill_holes(out) & ~out
        if holes.any():
            lab, n = ndi.label(holes)
            sizes = np.bincount(lab.ravel(), minlength=n + 1)
            out |= (sizes <= fill_hole_max)[lab] & (lab > 0)
    if speck_min > 0:
        lab, n = ndi.label(out)
        if n:
            sizes = np.bincount(lab.ravel(), minlength=n + 1)
            out &= (sizes >= speck_min)[lab] & (lab > 0)
    return out


def remove_small(lab: np.ndarray, min_size: int) -> np.ndarray:
    """Zero objects below ``min_size`` px, keeping the other labels."""
    if min_size <= 0 or lab.max() == 0:
        return lab
    too_small = np.bincount(lab.ravel()) < min_size
    too_small[0] = False
    out = lab.copy()
    out[too_small[lab]] = 0
    return out


def _peak_markers(seed: np.ndarray, min_distance: int):
    d = ndi.distance_transform_edt(seed)
    if float(d.max()) <= 0:
        return None
    coords = peak_local_max(d, min_distance=max(1, int(min_distance)),
                            labels=seed, exclude_border=False)
    if len(coords) == 0:
        return None
    peaks = np.zeros(d.shape, bool)
    peaks[tuple(coords.T)] = True
    markers, n = ndi.label(peaks, structure=np.ones((3, 3)))
    return markers if n else None


def to_instances(sem_prob: np.ndarray, bnd_prob: np.ndarray, sem_thr: float = 0.5,
                 bnd_thr: float = 0.5, min_size: int = 10, markers: str = "interior",
                 peak_min_distance: int = 5, **_) -> np.ndarray:
    """Contour-seeded watershed; extra keys (the cleanup sizes) are ignored."""
    fg = sem_prob > sem_thr
    if not fg.any():
        return np.zeros(fg.shape, np.int32)
    interior = ndi.binary_opening(fg & (bnd_prob < bnd_thr), structure=np.ones((3, 3)))
    seed = interior if interior.any() else fg
    marker_img = _peak_markers(seed, peak_min_distance) if markers == "peaks" else None
    if marker_img is None:
        marker_img = ndi.label(seed)[0]
    inst = watershed(-ndi.distance_transform_edt(fg), marker_img, mask=fg).astype(np.int32)
    if min_size > 0:
        inst = remove_small(inst, min_size)
        ids = np.unique(inst)
        lut = np.zeros(int(inst.max()) + 1, np.int32)
        lut[ids[ids > 0]] = np.arange(1, int((ids > 0).sum()) + 1)
        inst = lut[inst]
    return inst


def hv_to_instances(sem_prob: np.ndarray, hv: np.ndarray, sem_thr: float = 0.5,
                    min_size: int = None, grad_ksize: int = None,
                    marker_thr: float = None) -> np.ndarray:
    """HoVer-Net distance-map watershed. ``hv``: 2 x H x W in [-1, 1]."""
    min_size = cfg.hv_min_size if min_size is None else min_size
    grad_ksize = cfg.hv_grad_ksize if grad_ksize is None else grad_ksize
    marker_thr = cfg.hv_marker_thr if marker_thr is None else marker_thr
    sem_prob = np.asarray(sem_prob, np.float32)
    hv = np.asarray(hv, np.float32)

    blb = ndi.label((sem_prob >= sem_thr).astype(np.int32))[0]
    blb = remove_small(blb, min_size)
    blb[blb > 0] = 1
    if blb.sum() == 0:
        return np.zeros_like(blb, np.int32)

    h_dir = cv2.normalize(hv[0], None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    v_dir = cv2.normalize(hv[1], None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    sobelh = cv2.Sobel(h_dir, cv2.CV_32F, 1, 0, ksize=grad_ksize)
    sobelv = cv2.Sobel(v_dir, cv2.CV_32F, 0, 1, ksize=grad_ksize)
    sobelh = 1 - cv2.normalize(sobelh, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    sobelv = 1 - cv2.normalize(sobelv, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)

    overall = np.maximum(sobelh, sobelv) - (1 - blb)
    overall[overall < 0] = 0
    dist = -cv2.GaussianBlur(((1.0 - overall) * blb).astype(np.float32), (3, 3), 0)

    marker = blb - (overall >= marker_thr).astype(np.int32)
    marker[marker < 0] = 0
    marker = ndi.binary_fill_holes(marker).astype(np.uint8)
    marker = cv2.morphologyEx(marker, cv2.MORPH_OPEN,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    marker = remove_small(ndi.label(marker)[0], min_size)
    return watershed(dist, markers=marker, mask=blb).astype(np.int32)
