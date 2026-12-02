"""Instance post-processing — Architecture Part 6.5 Step 4.

semantic ∧ ¬boundary -> markers -> marker-controlled watershed -> instances.

Two marker modes (chosen per object kind, NOT an architecture change — pure
classical post-processing):
  * ``"interior"`` (DEFAULT, unchanged) — markers = connected components of the
    boundary-suppressed interior.  Used for glands (large, rarely touching after
    boundary suppression) and as the universal fallback.
  * ``"peaks"`` — markers = local maxima of the interior distance transform, so
    touching *nuclei* (which a single connected component would merge) are split
    into separate seeds before watershed.  Falls back to ``"interior"`` whenever
    skimage's peak finder is unavailable or yields no peaks.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed


def _peak_markers(seed_mask: np.ndarray, min_distance: int):
    """Local-maxima markers of the seed's distance transform (touching-nuclei
    split).  Returns an int32 label image, or ``None`` if unavailable/empty."""
    if not seed_mask.any():
        return None
    try:
        from skimage.feature import peak_local_max
    except Exception:
        return None
    d = ndi.distance_transform_edt(seed_mask)
    if float(d.max()) <= 0:
        return None
    try:
        coords = peak_local_max(d, min_distance=max(1, int(min_distance)),
                                labels=seed_mask, exclude_border=False)
    except Exception:
        return None
    if coords is None or len(coords) == 0:
        return None
    peaks = np.zeros(d.shape, dtype=bool)
    peaks[tuple(coords.T)] = True
    # merge peaks that are 8-connected (one seed per nucleus)
    markers, n = ndi.label(peaks, structure=np.ones((3, 3)))
    return markers.astype(np.int32) if n > 0 else None


def to_instances(sem_prob: np.ndarray, bnd_prob: np.ndarray,
                 sem_thr: float = 0.5, bnd_thr: float = 0.5,
                 min_size: int = 10, markers: str = "interior",
                 peak_min_distance: int = 5) -> np.ndarray:
    """Return an int32 instance map.  Nuclei: small kernels + ``markers="peaks"``;
    glands: larger kernels + higher ``bnd_thr`` + ``markers="interior"``."""
    fg = sem_prob > sem_thr
    if not fg.any():
        return np.zeros_like(fg, dtype=np.int32)
    interior = ndi.binary_opening(fg & (bnd_prob < bnd_thr), structure=np.ones((3, 3)))
    seed = interior if interior.any() else fg
    marker_img = None
    if markers == "peaks":
        marker_img = _peak_markers(seed, peak_min_distance)   # may be None -> fallback
    if marker_img is None:
        marker_img, _ = ndi.label(seed)
    inst = watershed(-ndi.distance_transform_edt(fg), marker_img, mask=fg)
    inst = inst.astype(np.int32)
    # drop tiny objects
    if min_size > 0:
        out = np.zeros_like(inst)
        k = 1
        for i in np.unique(inst):
            if i == 0:
                continue
            obj = inst == i
            if obj.sum() >= min_size:
                out[obj] = k
                k += 1
        inst = out
    return inst
