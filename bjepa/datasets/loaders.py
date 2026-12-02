"""Dataset loaders.

    TCGA-UT   unlabelled tiles for stage 1 (gated on HuggingFace)
    GlaS      colorectal glands, official 85 train / 80 test
    PanNuke   nuclei over 19 tissues, three folds, canonical rotation
    CoNSeP    colorectal nuclei, official 27 train / 14 test

Datasets are found by content, never by folder name. No data ships here.
"""
from __future__ import annotations

import glob
import os
import re
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy import ndimage as ndi

from ..config import cfg
from ..stain import resize_tile

KAGGLE_INPUT = "/kaggle/input"
IMAGE_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def _search_roots(explicit: str = "") -> List[str]:
    roots = [explicit] if explicit else []
    if os.path.isdir(KAGGLE_INPUT):
        roots.append(KAGGLE_INPUT)
    return [r for r in roots if r and os.path.isdir(r)]


def read_rgb(path: str) -> np.ndarray:
    arr = cv2.imread(path, cv2.IMREAD_COLOR)
    if arr is None:
        from PIL import Image
        return np.ascontiguousarray(np.array(Image.open(path).convert("RGB")))
    return np.ascontiguousarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def load_instance_map(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        return np.load(path).astype(np.int32)
    if ext == ".mat":
        from scipy.io import loadmat
        mat = loadmat(path)
        for key in ("inst_map", "instance_map", "instances", "mask"):
            if key in mat:
                return np.asarray(mat[key]).astype(np.int32)
        for v in mat.values():
            if isinstance(v, np.ndarray) and v.ndim == 2:
                return v.astype(np.int32)
        raise KeyError(f"no instance map in {path}")
    arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if arr is None:
        raise FileNotFoundError(path)
    return (arr[..., 0] if arr.ndim == 3 else arr).astype(np.int32)


class Sample:
    """One annotated image on disk, loaded lazily."""

    def __init__(self, image_path: str, label_path: str) -> None:
        self.image_path = image_path
        self.label_path = label_path

    @property
    def name(self) -> str:
        return os.path.splitext(os.path.basename(self.image_path))[0]

    def load(self) -> Tuple[np.ndarray, np.ndarray]:
        rgb = read_rgb(self.image_path)
        inst = load_instance_map(self.label_path)
        if inst.shape[:2] != rgb.shape[:2]:
            inst = cv2.resize(inst, (rgb.shape[1], rgb.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
        return rgb, inst


class NpySample(Sample):
    """One PanNuke patch, read from the memory-mapped fold arrays."""

    def __init__(self, images: np.ndarray, masks: np.ndarray, index: int,
                 fold: int) -> None:
        self.images, self.masks, self.index, self.fold = images, masks, index, fold

    @property
    def name(self) -> str:
        return f"fold{self.fold}_{self.index}"

    def load(self) -> Tuple[np.ndarray, np.ndarray]:
        rgb = np.asarray(self.images[self.index]).astype(np.uint8)
        return rgb, pannuke_masks_to_instances(np.asarray(self.masks[self.index]))


# --------------------------------------------------------------------------- #
# GlaS                                                                         #
# --------------------------------------------------------------------------- #
def find_glas_root(root: Optional[str] = None) -> str:
    """The deepest directory holding at least 160 ``*_anno`` images."""
    counts = {}
    for base in _search_roots(root or cfg.glas_root) or ["."]:
        for anno in glob.glob(os.path.join(base, "**", "*_anno.*"), recursive=True):
            if os.path.splitext(anno)[1].lower() not in IMAGE_EXT:
                continue
            d = os.path.dirname(anno)
            while len(d) >= len(base):
                counts[d] = counts.get(d, 0) + 1
                parent = os.path.dirname(d)
                if parent == d:
                    break
                d = parent
    found = [d for d, c in counts.items() if c >= 160]
    if not found:
        raise FileNotFoundError(
            "GlaS not found. Set BJEPA_GLAS_ROOT to the Warwick-QU folder "
            "(train_1.bmp + train_1_anno.bmp ...), or attach it on Kaggle.")
    return max(found, key=lambda d: d.count(os.sep))


def load_glas(root: Optional[str] = None) -> Tuple[List[Sample], List[Sample]]:
    """Official split: names starting with ``test`` (testA + testB) are test."""
    root = find_glas_root(root)
    train, test = [], []
    for anno in sorted(glob.glob(os.path.join(root, "**", "*_anno.*"), recursive=True)):
        stem, ext = os.path.splitext(os.path.basename(anno))
        if ext.lower() not in IMAGE_EXT:
            continue
        image = os.path.join(os.path.dirname(anno), stem[:-len("_anno")] + ext)
        if not os.path.exists(image):
            continue
        is_test = os.path.basename(image).lower().startswith("test")
        (test if is_test else train).append(Sample(image, anno))
    if len(train) != 85 or len(test) != 80:
        raise RuntimeError(f"GlaS split looks wrong under {root}: {len(train)} train / "
                           f"{len(test)} test, expected the official 85 / 80")
    return train, test


# --------------------------------------------------------------------------- #
# PanNuke                                                                      #
# --------------------------------------------------------------------------- #
def pannuke_masks_to_instances(mask: np.ndarray) -> np.ndarray:
    """(H, W, 6) PanNuke mask -> one instance map with globally unique ids.

    Channels 0-4 are nucleus types (5 is background). Id-style channels are
    relabelled; binary channels are split by connected components.
    """
    mask = np.asarray(mask, np.float32)
    fg = mask[..., :5]
    inst = np.zeros(mask.shape[:2], np.int32)
    running = 0
    id_style = fg.size and float(np.nanmax(fg)) > 1.5
    for c in range(min(5, mask.shape[2])):
        ch = fg[..., c]
        if id_style:
            for v in np.unique(ch[ch > 0]):
                running += 1
                inst[ch == v] = running
        else:
            lab, n = ndi.label(ch > 0.5)
            inst[lab > 0] = lab[lab > 0] + running
            running += int(n)
    return inst


def _masks_for(images_npy: Path) -> Optional[str]:
    parent, grand = images_npy.parent, images_npy.parent.parent
    cands = [parent / "masks.npy", grand / "masks.npy"]
    cands += [grand / d / "masks.npy" for d in ("Masks", "masks", "MASKS", "Mask", "mask")]
    for c in cands:
        if c.exists():
            return str(c)
    hits = sorted(grand.rglob("masks.npy"))
    return str(hits[0]) if hits else None


def _fold_number(path: str) -> int:
    s = path.lower().replace("\\", "/")
    for pat in (r"part[\s_-]*([0-9]+)", r"classification[\s_-]*([0-9]+)",
                r"fold[\s_-]*([0-9]+)"):
        m = re.search(pat, s)
        if m:
            return int(m.group(1))
    return 1


def find_pannuke_folds(root: Optional[str] = None) -> List[Tuple[str, str]]:
    """[(images.npy, masks.npy)] for folds 1, 2, 3, in order."""
    roots = _search_roots(root or cfg.pannuke_root) or ["."]
    pairs, seen = [], set()
    for r in roots:
        for img in sorted(Path(r).rglob("images.npy")):
            if str(img) in seen:
                continue
            m = _masks_for(img)
            if m:
                pairs.append((str(img), m))
                seen.add(str(img))
    pairs.sort(key=lambda p: (_fold_number(p[0]), p[0]))
    return pairs


def load_pannuke_fold(fold: int, root: Optional[str] = None,
                      limit: Optional[int] = None) -> List[Sample]:
    """All patches of one fold (1-based) as lazy samples."""
    folds = find_pannuke_folds(root)
    if len(folds) < 3:
        raise FileNotFoundError(
            f"PanNuke needs all three folds, found {len(folds)}. Set "
            f"BJEPA_PANNUKE_ROOT or attach Fold 1/2/3 (images.npy + masks.npy).")
    img_path, mask_path = folds[fold - 1]
    images = np.load(img_path, mmap_mode="r")
    masks = np.load(mask_path, mmap_mode="r")
    n = min(len(images), len(masks))
    n = n if not limit else min(n, limit)
    return [NpySample(images, masks, i, fold) for i in range(n)]


def pannuke_rotation(k: int) -> Tuple[int, int, int]:
    """Rotation k: train on fold k+1, validate on k+2, test on k+3 (mod 3)."""
    return (k % 3) + 1, ((k + 1) % 3) + 1, ((k + 2) % 3) + 1


def cap_samples(samples: Sequence[Sample], cap: int, seed: int) -> List[Sample]:
    """A seeded random subset of at most ``cap`` samples, in dataset order."""
    if not cap or cap <= 0 or len(samples) <= cap:
        return list(samples)
    idx = np.sort(np.random.RandomState(seed).permutation(len(samples))[:cap])
    return [samples[i] for i in idx]


def pannuke_split(k: int = 0, max_train: int = 0, max_test: int = 0, seed: int = 0,
                  root: Optional[str] = None
                  ) -> Tuple[List[Sample], List[Sample], List[Sample]]:
    """(train, val, test) of rotation k. Zero caps use every patch (the ladder);
    the 500/400 caps reproduce the qualitative models, 800/400 the semi run."""
    per_fold = 0 if (max_train == 0 or max_test == 0) else max(max_train, max_test)
    tr, va, te = (cap_samples(load_pannuke_fold(f, root), per_fold, seed)
                  for f in pannuke_rotation(k))
    return (cap_samples(tr, max_train, seed), cap_samples(va, max_test, seed + 1),
            cap_samples(te, max_test, seed + 2))


# --------------------------------------------------------------------------- #
# CoNSeP                                                                       #
# --------------------------------------------------------------------------- #
def find_consep_root(root: Optional[str] = None) -> str:
    root = root or cfg.consep_root
    if root and os.path.isdir(os.path.join(root, "Train", "Images")):
        return root
    cands = []
    for base in _search_roots() or ["."]:
        for d in glob.glob(os.path.join(base, "**", "Train", "Images"), recursive=True):
            r = os.path.dirname(os.path.dirname(d))
            if os.path.isdir(os.path.join(r, "Test", "Images")):
                cands.append(r)
    if not cands:
        raise FileNotFoundError(
            "CoNSeP not found. Set BJEPA_CONSEP_ROOT to the folder holding "
            "Train/{Images,Labels} and Test/{Images,Labels}.")
    return cands[0]


def load_consep(root: Optional[str] = None) -> Tuple[List[Sample], List[Sample]]:
    root = find_consep_root(root)

    def collect(split: str) -> List[Sample]:
        images = {os.path.splitext(f)[0]: os.path.join(root, split, "Images", f)
                  for f in os.listdir(os.path.join(root, split, "Images"))
                  if os.path.splitext(f)[1].lower() in IMAGE_EXT}
        out = []
        lab_dir = os.path.join(root, split, "Labels")
        for f in sorted(os.listdir(lab_dir)):
            stem, ext = os.path.splitext(f)
            if ext.lower() in (".mat", ".npy", *IMAGE_EXT) and stem in images:
                out.append(Sample(images[stem], os.path.join(lab_dir, f)))
        return out

    train, test = collect("Train"), collect("Test")
    if len(train) != 27 or len(test) != 14:
        raise RuntimeError(f"CoNSeP split looks wrong: {len(train)} train / "
                           f"{len(test)} test, expected the official 27 / 14")
    return train, test


def load_dataset(name: str, **kw) -> Tuple[List[Sample], List[Sample]]:
    name = name.lower()
    if name == "glas":
        return load_glas(**kw)
    if name == "consep":
        return load_consep(**kw)
    raise ValueError(f"{name!r}: PanNuke is fold-based, use load_pannuke_fold")


# --------------------------------------------------------------------------- #
# TCGA-UT (stage 1)                                                            #
# --------------------------------------------------------------------------- #
class TileSource:
    """Index-addressable raw H&E tiles, resized to 224 px.

    ``hf`` reads the gated ``dakomura/tcga-ut`` dataset; the token is taken from
    the environment (``HF_TOKEN``) by the HuggingFace client and never stored.
    ``folder`` reads every image under ``cfg.tcga_folder``.
    """

    def __init__(self, source: Optional[str] = None) -> None:
        self.source = source or cfg.tcga_source
        if self.source == "hf":
            from datasets import concatenate_datasets, load_dataset as hf_load
            ds = hf_load(cfg.tcga_repo, cfg.tcga_config)
            parts = [ds[k] for k in ("train", "valid", "validation", "test") if k in ds]
            self.hf = concatenate_datasets(parts) if len(parts) > 1 else parts[0]
            self.key = next((k for k, v in self.hf.features.items()
                             if type(v).__name__ == "Image"), "image")
            self.n = len(self.hf)
        elif self.source == "folder":
            if not cfg.tcga_folder:
                raise ValueError("set BJEPA_TCGA_FOLDER for the folder source")
            self.files = sorted(f for ext in IMAGE_EXT for f in glob.glob(
                os.path.join(cfg.tcga_folder, "**", f"*{ext}"), recursive=True))
            self.n = len(self.files)
        else:
            raise ValueError(f"unknown TCGA source {self.source!r}")

    def __len__(self) -> int:
        return self.n

    def get(self, i: int) -> np.ndarray:
        if self.source == "hf":
            img = self.hf[int(i)][self.key]
            arr = np.array(img.convert("RGB")) if hasattr(img, "convert") else np.asarray(img)
            return resize_tile(arr)
        return resize_tile(read_rgb(self.files[i]))


# --------------------------------------------------------------------------- #
# splits                                                                       #
# --------------------------------------------------------------------------- #
def split_train_val(samples: Sequence[Sample], seed: int = 0
                    ) -> Tuple[List[Sample], List[Sample]]:
    """Carve 20% of a training pool for checkpoint selection."""
    perm = np.random.RandomState(seed).permutation(len(samples))
    n_val = max(1, int(len(samples) * cfg.val_fraction))
    val = [samples[i] for i in perm[:n_val]]
    train = [samples[i] for i in perm[n_val:]]
    return (train, val) if train else (val, val)


def cap_validation(samples: Sequence[Sample], seed: int = 0) -> List[Sample]:
    """At most ``cfg.val_max`` validation images (PanNuke's fold is ~2600)."""
    if not cfg.val_max or len(samples) <= cfg.val_max:
        return list(samples)
    idx = np.random.RandomState(seed + 7).permutation(len(samples))[:cfg.val_max]
    return [samples[i] for i in sorted(idx)]


def label_budget(samples: Sequence[Sample], k: int, seed: int = 0,
                 keep_order: bool = True) -> Tuple[List[Sample], List[Sample]]:
    """K annotated images and the rest as the unlabelled pool; ``k <= 0`` is all.

    Supervised runs keep the labelled subset in dataset order; the
    semi-supervised runs keep permutation order.
    """
    perm = np.random.RandomState(seed).permutation(len(samples))
    k = len(samples) if k <= 0 else min(k, len(samples))
    lab = sorted(perm[:k]) if keep_order else perm[:k]
    return [samples[i] for i in lab], [samples[i] for i in perm[k:]]
