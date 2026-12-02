"""Stain normalisation and the annotation-free signals of stage 0 (Eqs. od, bh, trc).

Macenko normalisation (torchstain) maps every image onto a reference tile and
unmixes the hematoxylin channel. Hematoxylin binds to nuclei, so the gradient of
that channel peaks at membranes: an annotation-free boundary signal.

The normaliser is a process-wide singleton fitted once on a *training* image.
"""
from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np
import torch

from .config import cfg

try:
    import torchstain
    _HAS_TORCHSTAIN = True
except Exception:                                   # pragma: no cover
    _HAS_TORCHSTAIN = False


def _chw255(rgb_uint8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(rgb_uint8)).permute(2, 0, 1).float()


def _h_proxy(rgb_uint8: np.ndarray) -> np.ndarray:
    """Red-channel optical density, used when decomposition is unavailable."""
    od = -np.log10((rgb_uint8.astype(np.float32) + 1.0) / 256.0)[..., 0]
    od = od - od.min()
    rng = od.max() if od.max() > 1e-6 else 1.0
    return np.clip(od / rng, 0.0, 1.0).astype(np.float32)


class MacenkoNormalizer:
    """Fit on one reference tile; ``normalize`` returns (RGB uint8, H in [0, 1])."""

    def __init__(self) -> None:
        self.fitted = False
        self.norm = (torchstain.normalizers.MacenkoNormalizer(backend="torch")
                     if _HAS_TORCHSTAIN else None)

    def fit(self, reference_uint8: np.ndarray) -> "MacenkoNormalizer":
        if self.norm is not None:
            try:
                self.norm.fit(_chw255(reference_uint8))
                self.fitted = True
            except Exception:
                self.fitted = False
        return self

    def normalize(self, rgb_uint8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.norm is None or not self.fitted:
            return rgb_uint8, _h_proxy(rgb_uint8)
        try:
            norm, hema, _ = self.norm.normalize(I=_chw255(rgb_uint8), stains=True)
            h = hema.cpu().numpy().astype(np.float32)
            h = h.mean(axis=2) if h.ndim == 3 else h
            if h.size and float(h.max()) > 1.0:
                h = h / 255.0
            return norm.cpu().numpy().astype(np.uint8), np.clip(h, 0.0, 1.0)
        except Exception:                           # near-empty tile
            return rgb_uint8, _h_proxy(rgb_uint8)

    def stain_jitter(self, rgb_uint8: np.ndarray, sigma: float) -> np.ndarray:
        """Stain-space jitter of the student's second view (stage 1, 22M only)."""
        if self.norm is None or not self.fitted:
            noise = np.random.randn(*rgb_uint8.shape).astype(np.float32) * (sigma * 255.0)
            return np.clip(rgb_uint8.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        try:
            _, hema, eosin = self.norm.normalize(I=_chw255(rgb_uint8), stains=True)
            he = torch.stack([hema.float(), eosin.float()])
            he = he + sigma * 255.0 * torch.randn_like(he)
            out = he.mean(0).clamp(0, 255).cpu().numpy().astype(np.uint8)
            return np.stack([out] * 3, axis=-1) if out.ndim == 2 else out
        except Exception:
            return rgb_uint8


_NORMALIZER: Optional[MacenkoNormalizer] = None


def get_normalizer(reference_uint8: Optional[np.ndarray] = None) -> MacenkoNormalizer:
    """The singleton; the first reference it sees owns it until ``reset``."""
    global _NORMALIZER
    if _NORMALIZER is None:
        _NORMALIZER = MacenkoNormalizer()
    if reference_uint8 is not None and not _NORMALIZER.fitted:
        _NORMALIZER.fit(reference_uint8)
    return _NORMALIZER


def reset_normalizer() -> None:
    global _NORMALIZER
    _NORMALIZER = None


def prime_normalizer(reference_uint8: np.ndarray) -> MacenkoNormalizer:
    """Re-fit on a known training image. Never call this with test data."""
    reset_normalizer()
    return get_normalizer(reference_uint8)


def resize_tile(rgb: np.ndarray, size: Optional[int] = None) -> np.ndarray:
    size = size or cfg.tile
    if rgb.ndim == 2:
        rgb = np.stack([rgb] * 3, axis=-1)
    rgb = rgb[..., :3]
    if rgb.shape[:2] != (size, size):
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb.astype(np.uint8))


def boundary_target(hema: np.ndarray, tau_e: Optional[float] = None,
                    tau_o: Optional[float] = None) -> np.ndarray:
    """Eq. (bh): thresholded Sobel magnitude of H, pooled to the token grid,
    thresholded again by occupancy. Returns a binary (grid, grid) map."""
    tau_e = cfg.tau_e if tau_e is None else tau_e
    tau_o = cfg.tau_o if tau_o is None else tau_o
    h = hema.astype(np.float32)
    if h.ndim == 3:
        h = h.mean(axis=2)
    if h.shape != (cfg.tile, cfg.tile):
        h = cv2.resize(h, (cfg.tile, cfg.tile), interpolation=cv2.INTER_LINEAR)
    gx = cv2.Sobel(h, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(h, cv2.CV_32F, 0, 1, ksize=3)
    edges = (np.sqrt(gx * gx + gy * gy) >= tau_e).astype(np.float32)
    pooled = cv2.resize(edges, (cfg.grid, cfg.grid), interpolation=cv2.INTER_AREA)
    return (pooled >= tau_o).astype(np.float32)


def tissue_mask(rgb_uint8: np.ndarray) -> np.ndarray:
    """Eq. (trc): a token is tissue when over half its pixels are.

    Otsu on grey, closed with a 5x5 ellipse, OR a saturation fallback that
    catches pale fatty or necrotic tissue. Returns a boolean (grid, grid) map.
    """
    rgb = np.ascontiguousarray(rgb_uint8[..., :3]).astype(np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, bg = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    tissue = cv2.morphologyEx((bg > 0).astype(np.uint8), cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    sat = (cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 1] > 15).astype(np.uint8)
    tissue = np.clip(tissue + sat, 0, 1).astype(np.float32)
    if tissue.shape != (cfg.tile, cfg.tile):
        tissue = cv2.resize(tissue, (cfg.tile, cfg.tile), interpolation=cv2.INTER_AREA)
    pooled = cv2.resize(tissue, (cfg.grid, cfg.grid), interpolation=cv2.INTER_AREA)
    return pooled > 0.5


def randstainna(rgb_uint8: np.ndarray, sigma: Optional[float] = None) -> np.ndarray:
    """RandStainNA: re-statisticise each channel in a random colour space (LAB/HSV)."""
    sigma = cfg.stain_aug_sigma if sigma is None else sigma
    if np.random.rand() < 0.5:
        fwd, inv = cv2.COLOR_RGB2LAB, cv2.COLOR_LAB2RGB
    else:
        fwd, inv = cv2.COLOR_RGB2HSV, cv2.COLOR_HSV2RGB
    try:
        x = cv2.cvtColor(np.ascontiguousarray(rgb_uint8), fwd).astype(np.float32)
        for c in range(3):
            m, s = float(x[..., c].mean()), float(x[..., c].std()) + 1e-6
            tm = m * (1.0 + np.random.uniform(-sigma, sigma))
            ts = s * (1.0 + np.random.uniform(-sigma, sigma))
            x[..., c] = (x[..., c] - m) / s * ts + tm
        x = np.clip(x, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(cv2.cvtColor(x, inv))
    except Exception:
        return rgb_uint8
