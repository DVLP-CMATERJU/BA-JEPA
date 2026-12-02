"""Datasets and tile sources.

  * ``TileSource``        — random-access source of raw TCGA-UT H&E tiles
                            (HuggingFace / local folder / synthetic).
  * ``SSLDataset``        — Stage 1: student input + cached SALT/B-JEPA/TRC rows.
  * ``SegDataset``        — Stage 2/3: image + semantic/boundary/instance GT.

All tiles are returned as 224x224 so the student grid is exactly 14x14 = 196.
"""
from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .boundary_gt import h_edge_target, make_boundary_gt, semantic_gt
from .config import GRID, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, N_TOKENS, TEACHER_DIM, cfg
from .stain import get_normalizer, rand_stain_na


def _aug_d4(img: np.ndarray, inst: np.ndarray):
    """Label-preserving D4 dihedral transform of an (image, instance-map) pair
    (histology has no canonical orientation; Architecture Module 1 / PathDino)."""
    k = np.random.randint(0, 4)
    if k:
        img = np.rot90(img, k); inst = np.rot90(inst, k)
    if np.random.rand() < 0.5:
        img = np.fliplr(img); inst = np.fliplr(inst)
    return np.ascontiguousarray(img), np.ascontiguousarray(inst)

_IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def _resize_uint8(img: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    img = img[..., :3]
    if img.shape[:2] != (size, size):
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(img.astype(np.uint8))


def _imagenet_normalize(img01: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (img01 - mean) / std


def to_student_tensor(img_uint8: np.ndarray) -> torch.Tensor:
    """HxWx3 uint8 -> normalized 3xHxW float tensor for the student encoder."""
    t = torch.from_numpy(_resize_uint8(img_uint8)).permute(2, 0, 1).float().div_(255.0)
    return _imagenet_normalize(t)


# --------------------------------------------------------------------------- #
# Tile source                                                                  #
# --------------------------------------------------------------------------- #
class TileSource:
    """Stable, index-addressable source of raw H&E tiles (uint8 HxWx3)."""

    def __init__(self, mode: Optional[str] = None):
        self.mode = mode or cfg.tile_source_mode
        self._hf = None
        self._files: List[str] = []
        self._n = 0
        if self.mode == "hf":
            self._init_hf()
        elif self.mode == "folder":
            self._init_folder()
        elif self.mode == "synthetic":
            self._n = cfg.cache_max_tiles
        else:
            raise ValueError(f"unknown tile_source_mode={self.mode}")

    def _init_hf(self):
        from datasets import concatenate_datasets, load_dataset
        ds = load_dataset(cfg.hf_dataset, cfg.hf_config)
        parts = [ds[k] for k in ("train", "valid", "validation", "test") if k in ds]
        self._hf = concatenate_datasets(parts) if len(parts) > 1 else parts[0]
        # find the image column
        self._img_key = None
        for k, v in self._hf.features.items():
            if v.__class__.__name__ == "Image":
                self._img_key = k
                break
        if self._img_key is None:
            self._img_key = "image"
        self._n = len(self._hf)

    def _init_folder(self):
        root = cfg.tile_folder
        if not root:
            raise ValueError("tile_source_mode='folder' requires cfg.tile_folder")
        files = []
        for ext in _IMG_EXT:
            files += glob.glob(os.path.join(root, "**", f"*{ext}"), recursive=True)
        self._files = sorted(files)
        self._n = len(self._files)

    def __len__(self) -> int:
        return self._n

    def get(self, i: int) -> np.ndarray:
        if self.mode == "hf":
            rec = self._hf[int(i)]
            img = rec[self._img_key]
            arr = np.array(img.convert("RGB")) if hasattr(img, "convert") else np.asarray(img)
            return _resize_uint8(arr)
        if self.mode == "folder":
            arr = cv2.cvtColor(cv2.imread(self._files[i], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            return _resize_uint8(arr)
        # synthetic: deterministic pseudo-tissue tile (smoke tests / CI)
        rng = np.random.RandomState(int(i) + 1234)
        base = rng.randint(150, 230, size=(IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        # scatter darker "nuclei" blobs so H-edges / TRC are non-trivial
        for _ in range(rng.randint(15, 40)):
            cx, cy = rng.randint(0, IMG_SIZE, 2)
            r = rng.randint(4, 12)
            cv2.circle(base, (cx, cy), r, (90, 70, 140), -1)
        return base


# --------------------------------------------------------------------------- #
# Stage 1 SSL dataset                                                          #
# --------------------------------------------------------------------------- #
class SSLDataset(Dataset):
    """Yields student input + cached SALT target + B-JEPA target + TRC mask.

    Cache rows are read lazily (per-worker memmap handles).  The student image
    is re-derived on the fly via Macenko (cheap relative to the cached Phikon
    forward pass, which is the expensive part Stage 0 eliminated).
    """

    def __init__(self, tile_source: TileSource, tile_index, cache_dir: Path,
                 n_cached: int, use_stain_jitter: bool = True):
        self.src = tile_source
        self.index = tile_index.reset_index(drop=True)
        self.cache_dir = Path(cache_dir)
        self.n_cached = n_cached
        self.use_jitter = use_stain_jitter
        self._emb = None
        self._bh = None
        self._trc = None
        # fit the Macenko normalizer on the persisted reference tile
        ref_path = self.cache_dir / "macenko_reference.npy"
        ref = np.load(ref_path) if ref_path.exists() else self.src.get(0)
        self.norm = get_normalizer(reference_uint8=ref)
        # The cached B_H was built at tau_e = occupancy = 0.10 (Stage 0), which marks
        # ~99.9% of tissue tokens as boundary.  When cfg asks for another tau_e /
        # occupancy (the calibrated 1.20), B_H is recomputed from the H channel of
        # the same Macenko pass.
        self._cached_tau, self._cached_occ = 0.10, 0.10
        try:
            m = json.loads((self.cache_dir / "cache_meta.json").read_text())
            self._cached_tau = float(m.get("h_edge_tau", 0.10))
            self._cached_occ = float(m.get("h_edge_occupancy", 0.10))
        except Exception:
            pass

    def _ensure_memmaps(self):
        if self._emb is None:
            self._emb = np.memmap(self.cache_dir / "phikon_emb.fp16.memmap",
                                  dtype=np.float16, mode="r",
                                  shape=(self.n_cached, N_TOKENS, TEACHER_DIM))
            self._bh = np.memmap(self.cache_dir / "h_edge.u8.memmap",
                                 dtype=np.uint8, mode="r",
                                 shape=(self.n_cached, N_TOKENS))
            self._trc = np.memmap(self.cache_dir / "trc_mask.u8.memmap",
                                  dtype=np.uint8, mode="r",
                                  shape=(self.n_cached, N_TOKENS))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        self._ensure_memmaps()
        row = self.index.iloc[i]
        cache_row = int(row["cache_row"])
        src_idx = int(row["src_index"])

        raw = self.src.get(src_idx)
        norm_u8, H = self.norm.normalize(raw)
        img = to_student_tensor(norm_u8)

        if self.use_jitter:
            jit_u8 = self.norm.stain_jitter(norm_u8, sigma=cfg.stain_jitter_sigma)
            img_jit = to_student_tensor(jit_u8)
        else:
            img_jit = img

        target = torch.from_numpy(np.asarray(self._emb[cache_row]).astype(np.float32))
        if abs(cfg.h_edge_tau - self._cached_tau) > 1e-9 \
                or abs(cfg.h_edge_occupancy - self._cached_occ) > 1e-9:
            bh = torch.from_numpy(h_edge_target(H, tau=cfg.h_edge_tau,
                                                occupancy=cfg.h_edge_occupancy)
                                  .reshape(-1).astype(np.float32))
        else:
            bh = torch.from_numpy(np.asarray(self._bh[cache_row]).astype(np.float32))
        trc = torch.from_numpy(np.asarray(self._trc[cache_row]).astype(np.float32))
        return {"img": img, "img_jit": img_jit, "target": target, "bh": bh, "trc": trc}


# --------------------------------------------------------------------------- #
# Stage 2/3 segmentation dataset                                               #
# --------------------------------------------------------------------------- #
DATASET_SPECS = {
    # Point these at preprocessed (image, instance-mask) folders on Kaggle.
    # Each spec: {root, img_subdir, mask_subdir, mask_kind, split files}.
    "monuseg": {"primary": "aji"},
    "consep": {"primary": "pq"},
    "glas": {"primary": "object_dice"},
    "crag": {"primary": "object_dice"},
}


def _load_instance_mask(path: str) -> np.ndarray:
    p = path.lower()
    if p.endswith(".npy"):
        return np.load(path).astype(np.int32)
    if p.endswith(".mat"):
        from scipy.io import loadmat
        m = loadmat(path)
        for key in ("inst_map", "instance_map", "instances", "mask"):
            if key in m:
                return m[key].astype(np.int32)
        # fall back to the first 2D array
        for v in m.values():
            if isinstance(v, np.ndarray) and v.ndim == 2:
                return v.astype(np.int32)
        raise ValueError(f"no instance map found in {path}")
    arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise FileNotFoundError(path)
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr.astype(np.int32)


def discover_pairs(img_dir: str, mask_dir: str) -> List[tuple]:
    """Pair images and masks by filename stem."""
    imgs = {}
    for ext in _IMG_EXT:
        for f in glob.glob(os.path.join(img_dir, f"*{ext}")):
            imgs[Path(f).stem] = f
    pairs = []
    for ext in (*_IMG_EXT, ".npy", ".mat"):
        for f in glob.glob(os.path.join(mask_dir, f"*{ext}")):
            stem = Path(f).stem
            for cand in (stem, stem.replace("_anno", ""), stem.replace("_mask", "")):
                if cand in imgs:
                    pairs.append((imgs[cand], f))
                    break
    return sorted(set(pairs))


class SegDataset(Dataset):
    """Generic instance-segmentation dataset for the four challenge sets.

    Provide either explicit ``pairs`` [(img_path, mask_path), ...] or
    (img_dir, mask_dir).  ``mode='synthetic'`` generates toy data for smoke tests.
    """

    def __init__(self, pairs: Optional[List[tuple]] = None,
                 img_dir: str = "", mask_dir: str = "",
                 train: bool = True, label_budget: int = 0,
                 mode: str = "real", n_synth: int = 24, seed: int = 0):
        self.train = train
        self.mode = mode
        if mode == "synthetic":
            self.pairs = [None] * n_synth
        else:
            self.pairs = pairs if pairs is not None else discover_pairs(img_dir, mask_dir)
            if not self.pairs:
                raise ValueError(f"no (image,mask) pairs found in {img_dir} / {mask_dir}")
        # low-label curve: subsample the TRAIN split to `label_budget` images
        if train and label_budget and label_budget > 0 and mode != "synthetic":
            rng = np.random.RandomState(seed)
            idx = rng.permutation(len(self.pairs))[:label_budget]
            self.pairs = [self.pairs[i] for i in sorted(idx)]
        try:
            ref = self._read_image(0) if mode != "synthetic" else None
        except Exception:
            ref = None
        self.norm = get_normalizer(reference_uint8=ref)

    def _read_image(self, i: int) -> np.ndarray:
        img_path, _ = self.pairs[i]
        arr = cv2.cvtColor(cv2.imread(img_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        return _resize_uint8(arr)

    def __len__(self) -> int:
        return len(self.pairs)

    def _synth_item(self, i: int):
        rng = np.random.RandomState(i + 1)
        img = rng.randint(170, 230, (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        inst = np.zeros((IMG_SIZE, IMG_SIZE), np.int32)
        k = 1
        for _ in range(rng.randint(8, 20)):
            cx, cy = rng.randint(20, IMG_SIZE - 20, 2)
            r = rng.randint(6, 14)
            cv2.circle(img, (cx, cy), r, (90, 70, 140), -1)
            cv2.circle(inst, (cx, cy), r, k, -1)
            k += 1
        return img, inst

    def __getitem__(self, i: int):
        if self.mode == "synthetic":
            raw, inst = self._synth_item(i)
        else:
            raw = self._read_image(i)
            _, mpath = self.pairs[i]
            inst = _load_instance_mask(mpath)
            if inst.shape[:2] != (IMG_SIZE, IMG_SIZE):
                inst = cv2.resize(inst, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        norm_u8, _H = self.norm.normalize(raw)
        # v3.1.2 — Stage-3 train augmentation: D4 dihedral (geometric, on img+inst)
        # + RandStainNA (photometric, on img).  No-op for val/test (train=False).
        if self.train and cfg.rand_stain_na:
            norm_u8, inst = _aug_d4(np.ascontiguousarray(norm_u8),
                                    np.ascontiguousarray(inst))
            if np.random.rand() < 0.5:
                norm_u8 = rand_stain_na(norm_u8, sigma=0.20)
        img = to_student_tensor(norm_u8)
        sem = torch.from_numpy(semantic_gt(inst))[None]            # 1xHxW
        bnd = torch.from_numpy(make_boundary_gt(inst))[None]       # 1xHxW
        return {"img": img, "sem": sem, "bnd": bnd,
                "inst": torch.from_numpy(inst.astype(np.int32))}
