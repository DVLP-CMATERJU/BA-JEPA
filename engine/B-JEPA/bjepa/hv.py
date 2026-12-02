"""HoVer-style horizontal/vertical distance-map instance decoding (nuclei).

The semantic+boundary -> watershed readout fuses *touching* nuclei, which caps
PanNuke/CoNSeP bPQ at the "watershed ceiling" (~0.33).  This module adds the
proven HoVer-Net instance mechanism as a DECODER add-on: a 2-channel HV
regression head, an MSE + gradient (MSGE) loss, and a distance-map watershed
that splits clustered nuclei by the HV gradient ridge between their centres.

Crucially this touches ONLY the readout.  The encoder + B-JEPA boundary-aware
SSL adaptation are unchanged; HV is computed from the same
fused decoder features the boundary head already consumes, and is gated to the
nuclei datasets + FM methods (``scfg.use_hv``).

Reference: Graham et al., "HoVer-Net" (Medical Image Analysis, 2019); the
target-gen / loss / post-proc mirror vqdang/hover_net (targets.py, utils.py,
post_proc.py).  CellViT (2023) validates the same recipe on a ViT/FM backbone.
"""
from __future__ import annotations

import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.segmentation import watershed


# --------------------------------------------------------------------------- #
# 1. target generation (numpy; per instance-ID map)                            #
# --------------------------------------------------------------------------- #
def hv_targets(inst: np.ndarray) -> np.ndarray:
    """Instance-ID map ``(H, W)`` -> ``(2, H, W)`` float32 HV maps in ``[-1, 1]``.

    Channel 0 = horizontal (x) distance-to-centroid, channel 1 = vertical (y).
    Background pixels are 0.  Each side of every instance is normalised
    independently so the centroid is 0 and the instance's extreme pixels reach
    -1 / +1 (HoVer-Net ``gen_instance_hv_map``)."""
    inst = np.asarray(inst)
    h, w = inst.shape[:2]
    x_map = np.zeros((h, w), np.float32)
    y_map = np.zeros((h, w), np.float32)
    ids = [i for i in np.unique(inst) if i != 0]
    for iid in ids:
        ys, xs = np.where(inst == iid)
        if ys.size < 2:
            continue
        # centre of mass (float); distance of each instance pixel to it
        dx = xs.astype(np.float32) - xs.mean()
        dy = ys.astype(np.float32) - ys.mean()
        # normalise the negative and positive sides separately into [-1, 0] / [0, 1]
        neg = dx < 0
        if neg.any():
            dx[neg] /= -dx[neg].min()
        pos = dx > 0
        if pos.any():
            dx[pos] /= dx[pos].max()
        neg = dy < 0
        if neg.any():
            dy[neg] /= -dy[neg].min()
        pos = dy > 0
        if pos.any():
            dy[pos] /= dy[pos].max()
        x_map[ys, xs] = dx
        y_map[ys, xs] = dy
    return np.stack([x_map, y_map], axis=0)


# D4 algebra for an HV map, so a map computed on the FULL image can be cropped and
# augmented instead of being recomputed per crop.
# np.rot90(k=1): new[i, j] = old[j, W-1-i]  =>  x' = y, y' = W-1-x
#   => new x-map = rot(old y-map), new y-map = -rot(old x-map)
# np.fliplr:      x' = W-1-x               =>  new x-map = -flip(x-map)
def hv_rot90(hv: np.ndarray, k: int) -> np.ndarray:
    for _ in range(k % 4):
        hv = np.stack([np.rot90(hv[1]), -np.rot90(hv[0])])
    return hv


def hv_fliplr(hv: np.ndarray) -> np.ndarray:
    return np.stack([-np.fliplr(hv[0]), np.fliplr(hv[1])])


# --------------------------------------------------------------------------- #
# 2. HV head (torch) — parallels BoundaryHead, off the same fused features      #
# --------------------------------------------------------------------------- #
class HVHead(nn.Module):
    """2-conv head over fused decoder features -> 2-channel HV map in [-1, 1]."""

    def __init__(self, in_ch: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, in_ch // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(in_ch // 2, 2, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.head(feat))            # B×2×H×W in [-1, 1]


# --------------------------------------------------------------------------- #
# 3. loss = MSE(HV) + MSGE(gradient of HV, inside nuclei)                       #
# --------------------------------------------------------------------------- #
def _sobel_kernels(size: int, device, dtype):
    """HoVer-Net's (normalised) Sobel kernels; device/dtype-agnostic (the
    reference hard-codes cuda, which breaks the CPU self-test and AMP)."""
    assert size % 2 == 1, "sobel size must be odd"
    r = torch.arange(-(size // 2), size // 2 + 1, dtype=dtype, device=device)
    hh, vv = torch.meshgrid(r, r, indexing="ij")
    denom = hh * hh + vv * vv + 1e-15
    kh = (hh / denom).view(1, 1, size, size)
    kv = (vv / denom).view(1, 1, size, size)
    # With indexing="ij", hh varies along ROWS (y) and vv along COLUMNS (x), so the
    # x-derivative kernel is vv/denom.  Return (d/dx, d/dy) so _grad_hv takes the
    # x-map along x and the y-map along y.  BJEPA_SOBEL_FIX=0 gives
    # the swapped kernels of the tile-level recipe.
    if os.environ.get("BJEPA_SOBEL_FIX", "1").strip() != "0":
        return kv, kh
    return kh, kv


def _grad_hv(hv: torch.Tensor, kh: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
    """Gradient of the H channel along x and the V channel along y. ``hv`` is
    B×2×H×W (channel 0 horizontal, 1 vertical)."""
    pad = kh.shape[-1] // 2
    gh = F.conv2d(hv[:, 0:1], kh, padding=pad)
    gv = F.conv2d(hv[:, 1:2], kv, padding=pad)
    return torch.cat([gh, gv], dim=1)                 # B×2×H×W


def hv_loss(pred: torch.Tensor, target: torch.Tensor, focus: torch.Tensor,
            w_mse: float = 1.0, w_msge: float = 1.0, ksize: int = 5) -> torch.Tensor:
    """``pred``/``target``: B×2×H×W HV maps.  ``focus``: B×1×H×W foreground mask
    (nuclei) — the MSGE term is computed only inside nuclei (HoVer-Net)."""
    mse = ((pred - target) ** 2).mean()
    kh, kv = _sobel_kernels(ksize, pred.device, pred.dtype)
    pg = _grad_hv(pred, kh, kv)
    tg = _grad_hv(target, kh, kv)
    f = focus.expand(-1, 2, -1, -1).to(pred.dtype)    # broadcast over both channels
    msge = (f * (pg - tg) ** 2).sum() / (f.sum() + 1e-8)
    return w_mse * mse + w_msge * msge


# --------------------------------------------------------------------------- #
# 4. post-processing — HoVer-Net __proc_np_hv (distance-map watershed)          #
# --------------------------------------------------------------------------- #
def _remove_small(lab: np.ndarray, min_size: int) -> np.ndarray:
    """Zero out labelled objects with area < ``min_size`` (labels preserved).
    Pure-numpy so it is robust across skimage versions on Kaggle."""
    if min_size <= 0 or lab.max() == 0:
        return lab
    counts = np.bincount(lab.ravel())
    too_small = counts < min_size
    too_small[0] = False                              # never drop background
    out = lab.copy()
    out[too_small[lab]] = 0
    return out


def hv_to_instances(sem_prob: np.ndarray, hv: np.ndarray,
                    sem_thr: float = 0.5, min_size: int = 10,
                    grad_ksize: int = 21, marker_thr: float = 0.4) -> np.ndarray:
    """``sem_prob``: H×W foreground probability; ``hv``: 2×H×W HV map in [-1, 1]
    (channel 0 horizontal, 1 vertical).  Returns an int32 instance map.

    Mirrors HoVer-Net ``__proc_np_hv``: the |Sobel| of the H/V maps gives high
    energy on the ridge BETWEEN touching nuclei; subtracting it from the
    foreground carves per-nucleus markers, then a distance-map watershed grows
    them back to the foreground boundary."""
    sem_prob = np.asarray(sem_prob, np.float32)
    hv = np.asarray(hv, np.float32)

    blb = (sem_prob >= sem_thr).astype(np.int32)
    blb = ndi.label(blb)[0]
    blb = _remove_small(blb, min_size)
    blb[blb > 0] = 1
    if blb.sum() == 0:
        return np.zeros_like(blb, np.int32)

    h_dir = cv2.normalize(hv[0], None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    v_dir = cv2.normalize(hv[1], None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)

    sobelh = cv2.Sobel(h_dir, cv2.CV_32F, 1, 0, ksize=grad_ksize)
    sobelv = cv2.Sobel(v_dir, cv2.CV_32F, 0, 1, ksize=grad_ksize)
    sobelh = 1 - cv2.normalize(sobelh, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    sobelv = 1 - cv2.normalize(sobelv, None, 0, 1, cv2.NORM_MINMAX, dtype=cv2.CV_32F)

    overall = np.maximum(sobelh, sobelv)
    overall = overall - (1 - blb)
    overall[overall < 0] = 0

    dist = (1.0 - overall) * blb
    dist = -cv2.GaussianBlur(dist.astype(np.float32), (3, 3), 0)   # basins

    overall = (overall >= marker_thr).astype(np.int32)
    marker = blb - overall
    marker[marker < 0] = 0
    marker = ndi.binary_fill_holes(marker).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    marker = cv2.morphologyEx(marker, cv2.MORPH_OPEN, kernel)
    marker = ndi.label(marker)[0]
    marker = _remove_small(marker, min_size)

    inst = watershed(dist, markers=marker, mask=blb)
    return inst.astype(np.int32)
