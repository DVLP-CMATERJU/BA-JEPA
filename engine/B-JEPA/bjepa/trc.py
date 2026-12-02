"""Tissue Region Conditioning (TRC) — Architecture Module 2 (from US-JEPA's USrc).

Produces a patch-grid boolean tissue mask used to (a) drop near-empty tiles in
Stage 0 and (b) restrict / weight I-JEPA target tokens to tissue in Stage 1.

Otsu + morphological close + optional pen-mark/artifact removal
(``wsi-tile-cleanup``) + HSV-saturation fallback for fatty/necrotic tissue.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import GRID, PATCH_SIZE

try:
    from wsi_tile_cleanup import filters as _wtc
    _HAS_WTC = True
except Exception:  # pragma: no cover
    _HAS_WTC = False


def trc_mask(img_rgb: np.ndarray, patch_size: int = PATCH_SIZE,
             grid: int = GRID) -> np.ndarray:
    """Return a (grid, grid) boolean tissue mask at patch resolution.

    ``True`` = tissue.  Robust to all-background tiles.
    """
    if img_rgb.ndim == 2:
        img_rgb = np.stack([img_rgb] * 3, axis=-1)
    img_rgb = np.ascontiguousarray(img_rgb[..., :3]).astype(np.uint8)

    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    # Otsu on inverted gray: dark (stained) regions become foreground.
    _, bg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    tissue = cv2.morphologyEx(
        (bg > 0).astype(np.uint8),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )

    # HSV-saturation fallback: catches fatty/necrotic tissue Otsu may miss.
    hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
    sat = (hsv[..., 1] > 15).astype(np.uint8)
    tissue = np.clip(tissue + sat, 0, 1).astype(np.uint8)

    # Pen-mark / black-artifact removal.
    if _HAS_WTC:
        try:
            for col in ("red", "green", "blue"):
                if _wtc.pen_percent(img_rgb, col) > 0.01:
                    pen = _wtc.pen_mask(img_rgb, col).astype(np.uint8)
                    tissue = tissue * (1 - pen)
        except Exception:
            pass

    # Downsample to patch grid; a patch is tissue if >50% of its pixels are.
    h = grid * patch_size
    if tissue.shape != (h, h):
        tissue_full = cv2.resize(tissue.astype(np.float32), (h, h),
                                 interpolation=cv2.INTER_AREA)
    else:
        tissue_full = tissue.astype(np.float32)
    pooled = cv2.resize(tissue_full, (grid, grid), interpolation=cv2.INTER_AREA)
    return pooled > 0.5


def tissue_fraction(mask: np.ndarray) -> float:
    return float(mask.mean()) if mask.size else 0.0
