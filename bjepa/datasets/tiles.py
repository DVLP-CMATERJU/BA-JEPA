"""Torch datasets: annotated tiles, full images for evaluation, and the targets.

Images are Macenko-normalised once, then cut into the same 224 px / stride-168
grid used at inference. The shared normaliser is fitted on a training image:
either primed explicitly or claimed by the first training dataset built.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from scipy import ndimage as ndi
from torch.utils.data import Dataset

from ..config import IMAGENET_MEAN, IMAGENET_STD, cfg
from ..stain import get_normalizer, randstainna
from .loaders import Sample

_MEAN = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
_STD = torch.tensor(IMAGENET_STD).view(3, 1, 1)


def to_tensor(rgb_uint8: np.ndarray) -> torch.Tensor:
    """HxWx3 uint8 -> ImageNet-normalised 3xHxW float tensor."""
    t = torch.from_numpy(np.ascontiguousarray(rgb_uint8[..., :3])).permute(2, 0, 1)
    return (t.float().div(255.0) - _MEAN) / _STD


def from_tensor(t: torch.Tensor) -> np.ndarray:
    x = (t.detach().cpu() * _STD + _MEAN).clamp(0, 1)
    return (x.permute(1, 2, 0).numpy() * 255.0).astype(np.uint8)


def tile_coords(h: int, w: int, tile: int, stride: int) -> List[Tuple[int, int]]:
    """Top-left corners covering the image, the last tile flush to each edge."""
    def axis(n: int) -> List[int]:
        if n <= tile:
            return [0]
        pos = list(range(0, n - tile + 1, stride))
        if pos[-1] != n - tile:
            pos.append(n - tile)
        return pos
    return [(y, x) for y in axis(h) for x in axis(w)]


def _normalizer_for(samples: Sequence[Sample]):
    """The shared normaliser; if still unfitted, the first sample becomes the reference."""
    norm = get_normalizer()
    if not norm.fitted and samples:
        norm = get_normalizer(samples[0].load()[0])
    return norm


def pad_to_tile(arr: np.ndarray, tile: int) -> np.ndarray:
    h, w = arr.shape[:2]
    py, px = max(0, tile - h), max(0, tile - w)
    if py or px:
        pad = ((0, py), (0, px), (0, 0)) if arr.ndim == 3 else ((0, py), (0, px))
        arr = np.pad(arr, pad, mode="reflect")
    return arr


# --------------------------------------------------------------------------- #
# supervised targets                                                           #
# --------------------------------------------------------------------------- #
def contour_targets(inst: np.ndarray) -> np.ndarray:
    """1 px inner outline of every object, so touching objects keep a divider."""
    h, w = inst.shape[:2]
    out = np.zeros((h, w), np.float32)
    kernel = np.ones((3, 3), np.uint8)
    for i, sl in enumerate(ndi.find_objects(inst), start=1):
        if sl is None:
            continue
        box = (slice(max(0, sl[0].start - 1), min(h, sl[0].stop + 1)),
               slice(max(0, sl[1].start - 1), min(w, sl[1].stop + 1)))
        obj = (inst[box] == i).astype(np.uint8)
        edge = (obj - cv2.erode(obj, kernel)).astype(np.float32)
        out[box] = np.maximum(out[box], edge)
    return out


def hv_targets(inst: np.ndarray) -> np.ndarray:
    """Eq. (hv) targets: per-object x/y offsets from the centroid, each side
    scaled to [-1, 0] / [0, 1]. Returns (2, H, W) float32."""
    hx = np.zeros(inst.shape, np.float32)
    hy = np.zeros(inst.shape, np.float32)
    for i in np.unique(inst):
        if i == 0:
            continue
        ys, xs = np.where(inst == i)
        if ys.size < 2:
            continue
        dx = xs.astype(np.float32) - xs.mean()
        dy = ys.astype(np.float32) - ys.mean()
        for d in (dx, dy):
            neg = d < 0
            if neg.any():
                d[neg] /= -d[neg].min()
            pos = d > 0
            if pos.any():
                d[pos] /= d[pos].max()
        hx[ys, xs] = dx
        hy[ys, xs] = dy
    return np.stack([hx, hy], axis=0)


def _aug_d4(img: np.ndarray, inst: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    k = np.random.randint(0, 4)
    if k:
        img, inst = np.rot90(img, k), np.rot90(inst, k)
    if np.random.rand() < 0.5:
        img, inst = np.fliplr(img), np.fliplr(inst)
    return np.ascontiguousarray(img), np.ascontiguousarray(inst)


class TiledSegDataset(Dataset):
    """Every overlapping tile of every annotated image.

    ``train`` enables dihedral flips/rotations and RandStainNA (p = 0.5);
    ``use_hv`` also returns the distance-map target.
    """

    def __init__(self, samples: Sequence[Sample], train: bool = True,
                 use_hv: bool = False, with_labels: bool = True) -> None:
        if not samples:
            raise ValueError("TiledSegDataset got no samples")
        self.train = train
        self.use_hv = use_hv
        self.with_labels = with_labels
        self.norm = _normalizer_for(samples)
        t = cfg.tile
        self.images: List[np.ndarray] = []
        self.labels: List[np.ndarray] = []
        self.index: List[Tuple[int, int, int]] = []
        for k, s in enumerate(samples):
            rgb, inst = s.load()
            rgb, inst = pad_to_tile(rgb, t), pad_to_tile(inst, t)
            self.images.append(np.ascontiguousarray(self.norm.normalize(rgb)[0]))
            self.labels.append(inst.astype(np.int32))
            self.index += [(k, y, x) for y, x in
                           tile_coords(rgb.shape[0], rgb.shape[1], t, cfg.stride)]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        k, y, x = self.index[i]
        t = cfg.tile
        img = np.ascontiguousarray(self.images[k][y:y + t, x:x + t])
        inst = np.ascontiguousarray(self.labels[k][y:y + t, x:x + t])
        if self.train:
            img, inst = _aug_d4(img, inst)
            if cfg.stain_aug == "randstainna" and np.random.rand() < cfg.stain_aug_p:
                img = randstainna(img)
        out = {"image": to_tensor(img)}
        if not self.with_labels:
            return out
        out["sem"] = torch.from_numpy((inst > 0).astype(np.float32))[None]
        out["bnd"] = torch.from_numpy(contour_targets(inst))[None]
        out["inst"] = torch.from_numpy(inst.astype(np.int32))
        if self.use_hv:
            out["hv"] = torch.from_numpy(hv_targets(inst))
        return out


class FullImageDataset(Dataset):
    """Whole normalised images at native resolution, for evaluation.

    Items are (normalised RGB uint8, instance map, name); the ground truth is
    never resized.
    """

    def __init__(self, samples: Sequence[Sample]) -> None:
        self.samples = list(samples)
        self.norm = get_normalizer()
        if not self.norm.fitted:
            raise RuntimeError("prime the stain normaliser on a training image first")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> Tuple[np.ndarray, np.ndarray, str]:
        rgb, inst = self.samples[i].load()
        rgb, inst = pad_to_tile(rgb, cfg.tile), pad_to_tile(inst, cfg.tile)
        return (np.ascontiguousarray(self.norm.normalize(rgb)[0]),
                inst.astype(np.int32), self.samples[i].name)
