"""Macenko stain normalization + Hematoxylin (H) channel extraction.

Architecture Module 1.  Uses ``torchstain`` (GPU/torch backend).  The H channel
feeds B-JEPA's boundary target (boundary_gt.py) and stain-space jitter (7.2).

Robustness:
  * a try/except falls back to identity on tiles that fail decomposition
    (<5% tissue), as mandated by the spec ("try/except -> identity").
  * if torchstain is unavailable we degrade to a luminosity-based H proxy so the
    pipeline still runs end-to-end (useful for smoke tests).
"""
from __future__ import annotations

import numpy as np
import torch

try:
    import torchstain
    _HAS_TORCHSTAIN = True
except Exception:  # pragma: no cover
    _HAS_TORCHSTAIN = False


def _to_tensor_255(img_uint8: np.ndarray, device) -> torch.Tensor:
    """HxWx3 uint8 -> CxHxW float tensor in [0,255] (torchstain convention)."""
    t = torch.from_numpy(np.ascontiguousarray(img_uint8)).permute(2, 0, 1).float()
    return t.to(device)


class MacenkoStain:
    """Wraps torchstain's MacenkoNormalizer with H/E decomposition + jitter."""

    def __init__(self, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        self.fitted = False
        if _HAS_TORCHSTAIN:
            self.norm = torchstain.normalizers.MacenkoNormalizer(backend="torch")
        else:
            self.norm = None

    # -- fit on one clean reference tile from TCGA itself ------------------ #
    def fit(self, reference_uint8: np.ndarray) -> "MacenkoStain":
        if self.norm is not None:
            try:
                self.norm.fit(_to_tensor_255(reference_uint8, self.device))
                self.fitted = True
            except Exception:
                self.fitted = False
        return self

    # -- normalize: returns (norm_uint8 HxWx3, H_channel HxW in [0,1]) ----- #
    def normalize(self, img_uint8: np.ndarray):
        if self.norm is None or not self.fitted:
            return img_uint8, self._h_proxy(img_uint8)
        try:
            t = _to_tensor_255(img_uint8, self.device)
            norm, H, _E = self.norm.normalize(I=t, stains=True)
            # torchstain returns HxWx3 uint8-range tensors for norm; H is HxWx3.
            norm_np = norm.detach().cpu().numpy().astype(np.uint8)
            H_np = H.detach().cpu().numpy()
            # Collapse H (HxWx3, 0..255) to a single intensity in [0,1].
            if H_np.ndim == 3:
                H_gray = H_np.mean(axis=2)
            else:
                H_gray = H_np
            H_gray = H_gray.astype(np.float32)
            mx = float(H_gray.max()) if H_gray.size else 1.0
            if mx > 1.0:
                H_gray = H_gray / 255.0
            return norm_np, np.clip(H_gray, 0.0, 1.0)
        except Exception:
            # <5% tissue / degenerate SVD -> identity fallback (spec mandate).
            return img_uint8, self._h_proxy(img_uint8)

    @staticmethod
    def _h_proxy(img_uint8: np.ndarray) -> np.ndarray:
        """Optical-density based H proxy when Macenko is unavailable/failed.

        Hematoxylin absorbs in the red channel; OD of the red channel is a cheap
        nuclei-emphasising surrogate.  Returns HxW float in [0,1].
        """
        rgb = img_uint8.astype(np.float32) + 1.0
        od = -np.log10(rgb / 256.0)               # optical density per channel
        h = od[..., 0]                            # red-channel OD ~ hematoxylin
        h = h - h.min()
        rng = h.max() if h.max() > 1e-6 else 1.0
        return np.clip(h / rng, 0.0, 1.0).astype(np.float32)

    # -- stain-space jitter (Architecture 7.2) ---------------------------- #
    def stain_jitter(self, img_uint8: np.ndarray, sigma: float = 0.05) -> np.ndarray:
        """Perturb in stain (H/E) space and reconstruct an RGB uint8 image.

        Falls back to a mild RGB jitter when full decomposition is unavailable.
        """
        if self.norm is None or not self.fitted:
            noise = np.random.randn(*img_uint8.shape).astype(np.float32) * (sigma * 255.0)
            return np.clip(img_uint8.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        try:
            t = _to_tensor_255(img_uint8, self.device)
            # Re-stain by perturbing the target stain matrix slightly: simplest
            # robust approximation of stain-space jitter using the normalizer.
            norm, H, E = self.norm.normalize(I=t, stains=True)
            HE = torch.stack([H.float(), E.float()])
            HE = HE + sigma * 255.0 * torch.randn_like(HE)
            recon = HE.mean(0).clamp(0, 255)       # coarse recombination
            recon_np = recon.detach().cpu().numpy().astype(np.uint8)
            if recon_np.ndim == 2:
                recon_np = np.stack([recon_np] * 3, axis=-1)
            return recon_np
        except Exception:
            return img_uint8


def rand_stain_na(img_uint8: np.ndarray, sigma: float = 0.20) -> np.ndarray:
    """RandStainNA-style stain augmentation (Shi et al., MICCAI 2022).

    Bridges stain *normalization* and *augmentation* by re-statisticising each
    channel (random target mean/std within ±sigma) in a randomly chosen colour
    space (LAB or HSV).  Validated to improve nuclei-segmentation generalisation
    across scanners.  Pure-OpenCV, ~free; used as Stage-3 train augmentation
    (Architecture Module 1).  Returns an HxWx3 uint8 RGB image.
    """
    try:
        import cv2 as _cv2
    except Exception:
        return img_uint8
    if np.random.rand() < 0.5:
        fwd, inv = _cv2.COLOR_RGB2LAB, _cv2.COLOR_LAB2RGB
    else:
        fwd, inv = _cv2.COLOR_RGB2HSV, _cv2.COLOR_HSV2RGB
    try:
        x = _cv2.cvtColor(np.ascontiguousarray(img_uint8), fwd).astype(np.float32)
        for c in range(3):
            m, s = float(x[..., c].mean()), float(x[..., c].std()) + 1e-6
            tm = m * (1.0 + np.random.uniform(-sigma, sigma))
            ts = s * (1.0 + np.random.uniform(-sigma, sigma))
            x[..., c] = (x[..., c] - m) / s * ts + tm
        x = np.clip(x, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(_cv2.cvtColor(x, inv))
    except Exception:
        return img_uint8


_SINGLETON: MacenkoStain | None = None


def reset_normalizer() -> None:
    """Drop the process-wide normalizer so the next ``get_normalizer`` re-fits.

    Used to re-fit the Macenko reference PER DATASET (GlaS vs PanNuke have very
    different staining): without this, the first dataset to touch the singleton
    fixes the reference for the whole process (otherwise the reference would depend on run order).
    """
    global _SINGLETON
    _SINGLETON = None


def get_normalizer(device: str | torch.device = "cpu",
                   reference_uint8: np.ndarray | None = None) -> MacenkoStain:
    """Process-wide singleton; fit once on a reference tile (until reset)."""
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = MacenkoStain(device=device)
        if reference_uint8 is not None:
            _SINGLETON.fit(reference_uint8)
    elif reference_uint8 is not None and not _SINGLETON.fitted:
        _SINGLETON.fit(reference_uint8)
    return _SINGLETON
