"""GlaS + PanNuke data — native-resolution tiling.

The shared ``bjepa.data.SegDataset`` resizes the GT instance mask down to 224
(bjepa/data.py: ``cv2.resize(inst, (224,224), INTER_NEAREST)``).  That merges
touching objects BEFORE the model is scored and makes instance metrics unreliable.
Here the GT is NEVER down-sized:

  * TRAIN/VAL: each native image is cut into overlapping 224 tiles; the model
    sees full-resolution crops and the per-tile instance crop is exact.
  * TEST: the full native image + full-res GT are handed to ``seg_eval`` which
    does sliding-window inference + stitching and scores at native resolution.

Two source adapters behind one ``Sample`` contract (``.load() -> (rgb_uint8,
inst_int32)`` at native resolution):

  * ``FilePairSample``  — GlaS: (image.bmp, <stem>_anno.bmp instance mask).
  * ``ArraySample``     — PanNuke: in-memory (image, instance) from the .npy folds.

Both reuse the shared stain normaliser + GT builders, so the model contract is
byte-for-byte identical to the rest of the pipeline.
"""
from __future__ import annotations

import io
import os
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
from scipy import ndimage as ndi
from torch.utils.data import Dataset

from bjepa_locator import ensure_importable

ensure_importable()      # make the proven bjepa package importable, any order

# proven pipeline pieces (encoder contract, GT, stain norm) — unchanged
from bjepa.boundary_gt import h_edge_target, make_boundary_gt, semantic_gt
from bjepa.config import N_TOKENS
from bjepa.data import _load_instance_mask, to_student_tensor
from bjepa.hv import hv_fliplr, hv_rot90, hv_targets
from bjepa.stain import get_normalizer, rand_stain_na
from bjepa.trc import trc_mask

from config_seg import scfg

_IMG_EXT = (".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff")


# --------------------------------------------------------------------------- #
# sample adapters                                                              #
# --------------------------------------------------------------------------- #
class Sample:
    """Abstract: ``.load()`` returns (rgb_uint8 HxWx3, inst_int32 HxW), native."""
    def load(self) -> Tuple[np.ndarray, np.ndarray]:  # pragma: no cover
        raise NotImplementedError


def _read_rgb(path: str) -> np.ndarray:
    arr = cv2.imread(path, cv2.IMREAD_COLOR)
    if arr is not None:
        return np.ascontiguousarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
    from PIL import Image
    return np.ascontiguousarray(np.array(Image.open(path).convert("RGB")))


class FilePairSample(Sample):
    def __init__(self, img_path: str, mask_path: str):
        self.img_path = img_path
        self.mask_path = mask_path

    def load(self):
        rgb = _read_rgb(self.img_path)
        inst = _load_instance_mask(self.mask_path).astype(np.int32)
        if inst.shape[:2] != rgb.shape[:2]:
            # only ever UPSAMPLE a mask to the image (never downsize the GT);
            # GlaS anno already matches the image, so this is defensive.
            inst = cv2.resize(inst, (rgb.shape[1], rgb.shape[0]),
                              interpolation=cv2.INTER_NEAREST)
        return rgb, inst


class ArraySample(Sample):
    def __init__(self, rgb: np.ndarray, inst: np.ndarray):
        self._rgb = np.ascontiguousarray(rgb.astype(np.uint8))
        self._inst = np.ascontiguousarray(inst.astype(np.int32))

    def load(self):
        return self._rgb, self._inst


# --------------------------------------------------------------------------- #
# tiling geometry (identical math to monuseg_data)                            #
# --------------------------------------------------------------------------- #
def tile_coords(H: int, W: int, tile: int, stride: int) -> List[Tuple[int, int]]:
    def _axis(n: int) -> List[int]:
        if n <= tile:
            return [0]
        pos = list(range(0, n - tile + 1, stride))
        if pos[-1] != n - tile:
            pos.append(n - tile)
        return pos
    return [(y, x) for y in _axis(H) for x in _axis(W)]


def _pad_to_min(arr: np.ndarray, tile: int) -> np.ndarray:
    H, W = arr.shape[:2]
    py, px = max(0, tile - H), max(0, tile - W)
    if py or px:
        pad = ((0, py), (0, px), (0, 0)) if arr.ndim == 3 else ((0, py), (0, px))
        arr = np.pad(arr, pad, mode="reflect")
    return arr


def _fit_normalizer(samples: List[Sample]):
    ref = None
    if samples:
        try:
            ref, _ = samples[0].load()
        except Exception:
            ref = None
    return get_normalizer(reference_uint8=ref)


# --------------------------------------------------------------------------- #
# TRAIN/VAL — tiled                                                           #
# --------------------------------------------------------------------------- #
class TiledSegDataset(Dataset):
    """Flatten (image -> overlapping 224 tiles); each item is one tile dict
    {img, sem, bnd, inst} matching the shared trainer's contract.

    ``with_hv``   also emits the HoVer HV target.  It is computed ONCE on the full
                  image and then cropped + D4-transformed with the HV channel
                  algebra (``scfg.hv_full_image``; fix #8), so objects cut by the
                  tile border keep their true centroid.
    ``with_jepa`` also emits the label-free in-domain JEPA targets of the tile:
                  ``bh``  (196,) H-edge boundary occupancy B_H at threshold tau_e,
                  ``trc`` (196,) tissue weights.  They come from the H channel /
                  pixels only (never from the annotation), follow the same D4
                  transform as the image, and are identical for labelled and
                  unlabelled images."""

    def __init__(self, samples: List[Sample], train: bool = True,
                 label_budget: int = 0, seed: int = 0,
                 tile: int = None, stride: int = None, with_hv: bool = False,
                 with_jepa: bool = False, jepa_tau: float = None):
        if not samples:
            raise ValueError("TiledSegDataset got no samples")
        self.tile = tile or scfg.tile
        self.stride = stride or scfg.stride
        self.train = train
        self.with_hv = with_hv      # also emit HoVer HV target (nuclei FM path)
        self.with_jepa = with_jepa

        if train and label_budget and label_budget > 0:
            rng = np.random.RandomState(seed)
            idx = rng.permutation(len(samples))[:label_budget]
            samples = [samples[i] for i in sorted(idx)]
        self.samples = samples
        self.norm = _fit_normalizer(samples)

        self._imgs: List[np.ndarray] = []
        self._insts: List[np.ndarray] = []
        self._Hs: List[np.ndarray] = []
        self._index: List[Tuple[int, int, int]] = []
        for ii, s in enumerate(self.samples):
            raw, inst = s.load()
            raw = _pad_to_min(raw, self.tile)
            inst = _pad_to_min(inst, self.tile)
            norm_u8, H = self.norm.normalize(raw)
            self._imgs.append(np.ascontiguousarray(norm_u8))
            self._insts.append(inst)
            if with_jepa:
                self._Hs.append(np.ascontiguousarray(H, dtype=np.float16))
            for (y, x) in tile_coords(raw.shape[0], raw.shape[1], self.tile, self.stride):
                self._index.append((ii, y, x))
        self._hvs = ([hv_targets(m) for m in self._insts]
                     if (with_hv and scfg.hv_full_image) else None)
        if with_jepa:
            if jepa_tau is None:
                jepa_tau = scfg.jepa_tau if scfg.jepa_tau > 0 else \
                    calibrate_h_edge_tau(self.samples, seed=seed)
            self.jepa_tau = float(jepa_tau)

    def __len__(self) -> int:
        return len(self._index)

    @staticmethod
    def _aug_d4(img: np.ndarray, inst: np.ndarray):
        k = np.random.randint(0, 4)
        if k:
            img = np.rot90(img, k); inst = np.rot90(inst, k)
        if np.random.rand() < 0.5:
            img = np.fliplr(img); inst = np.fliplr(inst)
        return np.ascontiguousarray(img), np.ascontiguousarray(inst)

    def __getitem__(self, k: int):
        ii, y, x = self._index[k]
        t = self.tile
        img_crop = self._imgs[ii][y:y + t, x:x + t]
        inst_crop = self._insts[ii][y:y + t, x:x + t]
        hv_crop = self._hvs[ii][:, y:y + t, x:x + t] if self._hvs is not None else None
        h_crop = self._Hs[ii][y:y + t, x:x + t] if self.with_jepa else None

        if self.train and scfg.augment:
            if scfg.aug_d4:
                # same RNG draws, same order as _aug_d4, applied to every map
                kk = np.random.randint(0, 4)
                if kk:
                    img_crop, inst_crop = np.rot90(img_crop, kk), np.rot90(inst_crop, kk)
                    if hv_crop is not None:
                        hv_crop = hv_rot90(hv_crop, kk)
                    if h_crop is not None:
                        h_crop = np.rot90(h_crop, kk)
                if np.random.rand() < 0.5:
                    img_crop, inst_crop = np.fliplr(img_crop), np.fliplr(inst_crop)
                    if hv_crop is not None:
                        hv_crop = hv_fliplr(hv_crop)
                    if h_crop is not None:
                        h_crop = np.fliplr(h_crop)
            img_crop = np.ascontiguousarray(img_crop)
            # v3.1.2 stain augmentation (bucket-C C1).  Default "randstainna"
            # (the validated nuclei-generalisation aug); "jitter" keeps the old
            # Macenko stain-space jitter; "none" disables.  Macenko *normalization*
            # of the tile already happened in __init__ — this only perturbs.
            if scfg.stain_aug_mode != "none" and scfg.stain_aug_p > 0 \
                    and np.random.rand() < scfg.stain_aug_p:
                if scfg.stain_aug_mode == "randstainna":
                    img_crop = np.ascontiguousarray(
                        rand_stain_na(img_crop, sigma=scfg.stain_aug_sigma))
                else:
                    img_crop = np.ascontiguousarray(
                        self.norm.stain_jitter(img_crop, sigma=scfg.stain_aug_sigma))
        img_crop = np.ascontiguousarray(img_crop)
        inst_crop = np.ascontiguousarray(inst_crop)

        img = to_student_tensor(img_crop)
        sem = torch.from_numpy(semantic_gt(inst_crop))[None]
        bnd = torch.from_numpy(make_boundary_gt(inst_crop))[None]
        out = {"img": img, "sem": sem, "bnd": bnd,
               "inst": torch.from_numpy(inst_crop.astype(np.int32))}
        if self.with_hv:
            hv = hv_crop if hv_crop is not None else hv_targets(inst_crop)
            out["hv"] = torch.from_numpy(np.ascontiguousarray(hv, dtype=np.float32))
        if self.with_jepa:
            # B_H from the (geometrically augmented) H channel; TRC from the pixels.
            bh = h_edge_target(np.asarray(h_crop, dtype=np.float32), tau=self.jepa_tau,
                               occupancy=scfg.jepa_occupancy)
            out["bh"] = torch.from_numpy(bh.reshape(-1).astype(np.float32))
            out["trc"] = torch.from_numpy(trc_mask(img_crop).reshape(-1).astype(np.float32))
        return out


# --------------------------------------------------------------------------- #
# in-domain tau_e calibration for B_H (label-free; train images only)          #
# --------------------------------------------------------------------------- #
# |Sobel_3x3| of an H channel in [0,1] is at most 4*sqrt(2) ~ 5.7, so 0.05..5.0 spans it.
TAU_GRID = tuple(float(v) for v in np.round(np.arange(0.05, 5.001, 0.025), 3))


def _h_grad(H: np.ndarray) -> np.ndarray:
    """Sobel gradient magnitude of a 224x224 H crop (the maths of h_edge_target)."""
    H = np.asarray(H, dtype=np.float32)
    gx = cv2.Sobel(H, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(H, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def calibrate_h_edge_tau(samples: List[Sample], target_pos: float = None,
                         occupancy: float = None, max_images: int = 60,
                         max_tiles: int = 400, seed: int = 0) -> float:
    """Pick tau_e so that ~``target_pos`` of TISSUE tokens are B_H-positive.

    The same rule as the TCGA stage-1 target (25 %), applied to
    the target-domain training images.  Uses pixels only (never annotations), so
    labelled and unlabelled images may both be used.  Needs the Macenko
    normaliser primed (it is, once any TiledSegDataset/prime step has run)."""
    target_pos = scfg.jepa_target_pos if target_pos is None else target_pos
    occupancy = scfg.jepa_occupancy if occupancy is None else occupancy
    rng = np.random.RandomState(seed + 12345)
    norm = _fit_normalizer(samples)
    pick = rng.permutation(len(samples))[:max_images]
    tiles = []
    t = scfg.tile
    for i in pick:
        raw, _ = samples[int(i)].load()
        raw = _pad_to_min(raw, t)
        u8, H = norm.normalize(raw)
        for (y, x) in tile_coords(raw.shape[0], raw.shape[1], t, scfg.stride):
            tiles.append((u8[y:y + t, x:x + t], H[y:y + t, x:x + t]))
    if len(tiles) > max_tiles:
        tiles = [tiles[j] for j in rng.permutation(len(tiles))[:max_tiles]]
    grid = int(np.sqrt(N_TOKENS))
    pos = np.zeros(len(TAU_GRID)); tis = 0
    for u8, H in tiles:
        tm = trc_mask(np.ascontiguousarray(u8)).reshape(-1)
        if not tm.any():
            continue
        g = _h_grad(H)
        tis += int(tm.sum())
        for j, tau in enumerate(TAU_GRID):
            pooled = cv2.resize((g >= tau).astype(np.float32), (grid, grid),
                                interpolation=cv2.INTER_AREA)
            pos[j] += int(((pooled >= occupancy).reshape(-1) & tm).sum())
    if tis == 0:
        print("[jepa] tau_e calibration found no tissue; using 1.20", flush=True)
        return 1.20
    rates = pos / tis
    j = int(np.argmin(np.abs(rates - target_pos)))
    if j in (0, len(TAU_GRID) - 1):
        print(f"[jepa] WARNING: tau_e calibration hit the grid edge ({TAU_GRID[j]}); "
              f"set BJEPA_JEPA_TAU explicitly", flush=True)
    print(f"[jepa] in-domain tau_e = {TAU_GRID[j]:.3f} -> {100 * rates[j]:.1f}% of tissue "
          f"tokens B_H-positive (target {100 * target_pos:.0f}%, occ {occupancy}, "
          f"{len(tiles)} tiles; tau 0.10 would give {100 * rates[2]:.1f}%)", flush=True)
    return float(TAU_GRID[j])


# --------------------------------------------------------------------------- #
# TEST — full native image (tiling/stitching happens in seg_eval)             #
# --------------------------------------------------------------------------- #
class FullImageDataset(Dataset):
    def __init__(self, samples: List[Sample], max_images: Optional[int] = None):
        if not samples:
            raise ValueError("FullImageDataset got no samples")
        if max_images and max_images > 0:
            samples = samples[:max_images]
        self.samples = samples
        self.norm = _fit_normalizer(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        raw, inst = self.samples[i].load()
        raw = _pad_to_min(raw, scfg.tile)
        inst = _pad_to_min(inst, scfg.tile)
        norm_u8, _H = self.norm.normalize(raw)
        return {"img_u8": torch.from_numpy(np.ascontiguousarray(norm_u8)),
                "inst": torch.from_numpy(inst.astype(np.int32))}


# --------------------------------------------------------------------------- #
# GlaS discovery (file pairs by stem; *_anno = instance mask)                  #
# --------------------------------------------------------------------------- #
def _glas_root() -> Optional[str]:
    env = os.environ.get("BJEPA_GLAS_ROOT", "")
    if env and Path(env).exists():
        return env
    for v in ("BJEPA_GLAS_TRAIN_IMG",):     # allow explicit dir override below
        if os.environ.get(v):
            return None
    base = Path("/kaggle/input")
    if base.exists():
        for d in base.iterdir():
            if d.is_dir() and "glas" in d.name.lower():
                return str(d)
        # otherwise any dir containing a *_anno.* file
        for d in base.iterdir():
            if d.is_dir():
                for f in d.rglob("*_anno*"):
                    if f.suffix.lower() in _IMG_EXT:
                        return str(d)
    return None


def _glas_pairs_from_tree(root: str) -> Tuple[List[Sample], List[Sample]]:
    """GlaS Warwick layout: train_K.bmp / train_K_anno.bmp,
    testA_K.bmp / testA_K_anno.bmp, testB_K.bmp / testB_K_anno.bmp."""
    root = Path(root)
    imgs, annos = {}, {}
    for f in root.rglob("*"):
        if f.suffix.lower() not in _IMG_EXT:
            continue
        stem = f.stem
        if stem.endswith("_anno"):
            annos[stem[:-5]] = str(f)
        elif "anno" not in stem.lower():
            imgs[stem] = str(f)
    train, test = [], []
    for stem, ip in imgs.items():
        mp = annos.get(stem)
        if mp is None:
            continue
        bucket = test if stem.lower().startswith("test") else train
        bucket.append(FilePairSample(ip, mp))
    return train, test


def load_glas() -> Tuple[List[Sample], List[Sample]]:
    ti = os.environ.get("BJEPA_GLAS_TRAIN_IMG", "")
    tm = os.environ.get("BJEPA_GLAS_TRAIN_MASK", "")
    ei = os.environ.get("BJEPA_GLAS_TEST_IMG", "")
    em = os.environ.get("BJEPA_GLAS_TEST_MASK", "")
    if ti and tm and ei and em:
        return (_pairs_from_dirs(ti, tm), _pairs_from_dirs(ei, em))
    root = _glas_root()
    if root is None:
        raise FileNotFoundError(
            "GlaS not found. Set BJEPA_GLAS_ROOT to the GlaS folder, or the "
            "BJEPA_GLAS_{TRAIN,TEST}_{IMG,MASK} dir env vars.")
    print(f"[data] GlaS root: {root}", flush=True)
    train, test = _glas_pairs_from_tree(root)
    if train and not test:
        rng = np.random.RandomState(0)
        perm = rng.permutation(len(train))
        n_test = max(1, len(train) // 4)
        test = [train[i] for i in sorted(perm[:n_test])]
        train = [train[i] for i in sorted(perm[n_test:])]
        print(f"[data] GlaS had no test split -> holdout {len(train)}/{len(test)}",
              flush=True)
    return train, test


def _pairs_from_dirs(img_dir: str, mask_dir: str) -> List[Sample]:
    imgs = {}
    for f in Path(img_dir).rglob("*"):
        if f.suffix.lower() in _IMG_EXT and "anno" not in f.stem.lower():
            imgs[f.stem] = str(f)
    out = []
    for f in Path(mask_dir).rglob("*"):
        if f.suffix.lower() not in (*_IMG_EXT, ".npy", ".mat"):
            continue
        for cand in (f.stem, f.stem.replace("_anno", ""), f.stem.replace("_mask", "")):
            if cand in imgs:
                out.append(FilePairSample(imgs[cand], str(f)))
                break
    return out


# --------------------------------------------------------------------------- #
# PanNuke — HuggingFace dataset (messawey/PanNukePatched) or local .npy         #
# --------------------------------------------------------------------------- #
# messawey/PanNukePatched layout (verified):
#   image : 192x192 RGB (PIL)        mask : (192,192,6) float
#   channels 0-4 = 5 nuclei-type BINARY masks (values {0,1}), channel 5 = bg.
# NOTE: this "Patched" build stores BINARY type masks, not per-type instance IDs,
# so individual nuclei are recovered with connected components (per type channel,
# then offset-merged).  pannuke_masks_to_instances also handles the standard
# instance-ID PanNuke layout (max channel value > 1).
def _stack_mask(m) -> np.ndarray:
    """Coerce the nested (H,W,6) mask (Python lists or numpy object arrays) to a
    dense float32 array."""
    arr = np.asarray(m)
    if arr.dtype != object and arr.ndim == 3:
        return arr.astype(np.float32)
    return np.stack([np.stack([np.asarray(c, dtype=np.float32) for c in row])
                     for row in m])


def pannuke_masks_to_instances(mask6: np.ndarray) -> np.ndarray:
    """(H,W,6) PanNuke mask -> single instance map with globally-unique IDs.

    Per type channel 0-4: if the channel holds instance IDs (max>1) relabel them;
    if it is binary (this dataset) split touching-free nuclei via connected
    components.  Channel 5 (background) is ignored."""
    mask6 = np.asarray(mask6, dtype=np.float32)
    fg = mask6[..., :5]
    inst = np.zeros(mask6.shape[:2], np.int32)
    running = 0
    id_style = float(np.nanmax(fg)) > 1.5 if fg.size else False
    for c in range(min(5, mask6.shape[2])):
        ch = fg[..., c]
        if id_style:
            ids = np.unique(ch); ids = ids[ids > 0]
            for vid in ids:
                running += 1
                inst[ch == vid] = running
        else:
            lab, n = ndi.label(ch > 0.5)
            pos = lab > 0
            inst[pos] = lab[pos] + running
            running += int(n)
    return inst.astype(np.int32)


def _decode_hf_image(cell) -> np.ndarray:
    """A parquet/HF 'image' cell -> uint8 HxWx3 RGB."""
    from PIL import Image
    if isinstance(cell, dict):                       # parquet: {'bytes','path'}
        if cell.get("bytes"):
            return np.array(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"),
                            dtype=np.uint8)
        cell = cell.get("path")
    if isinstance(cell, str):
        return np.array(Image.open(cell).convert("RGB"), dtype=np.uint8)
    if hasattr(cell, "convert"):                     # already a PIL image
        return np.array(cell.convert("RGB"), dtype=np.uint8)
    return np.asarray(cell, dtype=np.uint8)


def _pannuke_parquet_shards(repo: str):
    """Return (train_files, test_files) parquet paths in the HF dataset repo."""
    from huggingface_hub import list_repo_files
    files = [f for f in list_repo_files(repo, repo_type="dataset")
             if f.endswith(".parquet")]
    tr_key = os.environ.get("PANNUKE_TRAIN_KEY", "train")
    te_key = os.environ.get("PANNUKE_TEST_KEY", "test")
    train = sorted(f for f in files if tr_key in Path(f).name)
    test = sorted(f for f in files if te_key in Path(f).name)
    if not train:                                    # fall back: all -> train
        train = sorted(files)
    return train, test


def _load_pannuke_hf(max_train: int, max_test: int, seed: int):
    """Load capped, organ-SPREAD samples from the HF parquet shards.

    Downloads only a spread of shards (not the full 64 GB): picks shards evenly
    across the file list so the MINI sees multiple organs, and samples within
    each.  Needs internet (Kaggle: enable it) + huggingface_hub + pandas."""
    import pandas as pd
    from huggingface_hub import hf_hub_download

    repo = os.environ.get("PANNUKE_HF", "messawey/PanNukePatched")
    train_files, test_files = _pannuke_parquet_shards(repo)
    print(f"[data] PanNuke HF repo={repo}  train_shards={len(train_files)} "
          f"test_shards={len(test_files)}", flush=True)

    def _load(file_list, cap, tag):
        if not file_list:
            return []
        per_shard = 241                               # ~rows/shard in this build
        n_need = max(1, (cap // per_shard) + 1) if cap else len(file_list)
        n_sh = min(len(file_list), max(2, n_need)) if cap else len(file_list)
        pick = np.linspace(0, len(file_list) - 1, n_sh).round().astype(int)
        pick = sorted(set(int(i) for i in pick))
        per = (cap // len(pick) + 1) if cap else None
        out: List[Sample] = []
        for k, idx in enumerate(pick):
            local = hf_hub_download(repo, file_list[idx], repo_type="dataset")
            df = pd.read_parquet(local)
            if per and per < len(df):
                df = df.sample(per, random_state=seed + idx)
            for _, r in df.iterrows():
                rgb = _decode_hf_image(r["image"])
                inst = pannuke_masks_to_instances(_stack_mask(r["mask"]))
                out.append(ArraySample(rgb, inst))
                if cap and len(out) >= cap:
                    break
            print(f"[data]   {tag}: shard {k + 1}/{len(pick)} -> {len(out)} samples",
                  flush=True)
            if cap and len(out) >= cap:
                break
        return out

    train = _load(train_files, max_train, "train")
    if test_files:
        test = _load(test_files, max_test, "test")
    else:                                             # no test shards -> holdout
        rng = np.random.RandomState(0)
        perm = rng.permutation(len(train))
        n_test = max(1, len(train) // 4)
        test = [train[i] for i in perm[:n_test]]
        train = [train[i] for i in perm[n_test:]]
    return train, test


def _mask_for_images(img_npy: Path) -> Optional[str]:
    """Find the masks.npy paired with an images.npy.

    Handles the canonical andrewmvd PanNuke layout where ``Images/`` and
    ``Masks/`` are SIBLING folders (``Part 1/Images/images.npy`` ->
    ``Part 1/Masks/masks.npy``) as well as the simpler same-folder / one-up
    layouts.  Returns the mask path str, or ``None`` if none is found.
    """
    parent = img_npy.parent               # .../Images
    gp = parent.parent                    # .../Part 1  (or dataset root)
    cands = [parent / "masks.npy", gp / "masks.npy"]
    for name in ("Masks", "masks", "MASKS", "Mask", "mask"):   # sibling folder
        cands.append(gp / name / "masks.npy")
    for mp in cands:
        try:
            if mp.exists():
                return str(mp)
        except OSError:
            continue
    # last resort: any masks.npy under the grandparent.  Safe for andrewmvd —
    # its hovernet_format/ files are NOT named masks.npy, so this never picks them.
    try:
        hits = sorted(gp.rglob("masks.npy"))
        if hits:
            return str(hits[0])
    except OSError:
        pass
    return None


def _fold_sort_key(img_npy: str):
    """Stable fold-1/2/3 ordering from messy Kaggle paths.

    'Part 1' / '...-classification-2' / 'fold3' -> 1 / 2 / 3.  Part 1 carries no
    trailing number in its slug, so an un-numbered path defaults to fold 1.
    """
    import re
    s = img_npy.lower().replace("\\", "/")
    for pat in (r"part[\s_-]*([0-9]+)", r"classification[\s_-]*([0-9]+)",
                r"fold[\s_-]*([0-9]+)"):
        m = re.search(pat, s)
        if m:
            return (int(m.group(1)), s)
    return (1, s)


def _find_pannuke_npy() -> List[Tuple[str, str]]:
    """Discover [(images.npy, masks.npy), ...] folds (env override, then scan).

    Scans PANNUKE_ROOT + every /kaggle/input dataset (and cwd) for ``images.npy``
    and pairs each with its ``masks.npy`` via :func:`_mask_for_images` (so the
    andrewmvd sibling Images/Masks layout is auto-detected — no env needed).
    ``types.npy`` and the per-sample hovernet_format files are ignored.  Folds are
    returned in stable Part-1/2/3 order.
    """
    ii = [p for p in os.environ.get("PANNUKE_IMAGES", "").split(",") if p]
    mm = [p for p in os.environ.get("PANNUKE_MASKS", "").split(",") if p]
    if ii and mm:
        return list(zip(ii, mm))
    roots = []
    if os.environ.get("PANNUKE_ROOT"):
        roots.append(Path(os.environ["PANNUKE_ROOT"]))
    base = Path("/kaggle/input")
    if base.exists():
        roots += [d for d in base.iterdir() if d.is_dir()]
    roots.append(Path("."))                                   # local / dev runs
    pairs, seen = [], set()
    for r in roots:
        try:
            imgs = sorted(Path(r).rglob("images.npy"))
        except OSError:
            continue
        for img_npy in imgs:
            key = str(img_npy)
            if key in seen:
                continue
            mp = _mask_for_images(img_npy)
            if mp:
                pairs.append((key, mp))
                seen.add(key)
    pairs.sort(key=lambda t: _fold_sort_key(t[0]))
    return pairs


def _load_pannuke_npy(folds, max_train, max_test, seed):
    def _fold(ip, mp, cap):
        imgs = np.load(ip, mmap_mode="r"); masks = np.load(mp, mmap_mode="r")
        n = min(len(imgs), len(masks)); idx = np.arange(n)
        if cap and cap > 0 and n > cap:
            idx = np.sort(np.random.RandomState(seed).permutation(n)[:cap])
        return [ArraySample(np.asarray(imgs[i]).astype(np.uint8),
                            pannuke_masks_to_instances(np.asarray(masks[i])))
                for i in idx]
    train = _fold(folds[0][0], folds[0][1], max_train)
    if len(folds) >= 2:
        test = _fold(folds[1][0], folds[1][1], max_test)
    else:
        rng = np.random.RandomState(0); perm = rng.permutation(len(train))
        n_test = max(1, len(train) // 4)
        test = [train[i] for i in perm[:n_test]]; train = [train[i] for i in perm[n_test:]]
    return train, test


def load_pannuke(max_train: int = 0, max_test: int = 0,
                 seed: int = 0) -> Tuple[List[Sample], List[Sample]]:
    """Prefer local .npy folds if attached; else stream from the HF dataset."""
    folds = _find_pannuke_npy()
    if folds:
        print(f"[data] PanNuke: {len(folds)} local .npy fold(s)", flush=True)
        train, test = _load_pannuke_npy(folds, max_train, max_test, seed)
    else:
        train, test = _load_pannuke_hf(max_train, max_test, seed)
    print(f"[data] PanNuke: {len(train)} train / {len(test)} test samples",
          flush=True)
    return train, test


# --------------------------------------------------------------------------- #
# unified entry point                                                          #
# --------------------------------------------------------------------------- #
def get_samples(dataset: str, seed: int = 0) -> Tuple[List[Sample], List[Sample]]:
    """Return (train_samples, test_samples) for 'glas' or 'pannuke'."""
    d = dataset.lower()
    if d == "glas":
        train, test = load_glas()
        if scfg.glas_max_test:
            test = test[:scfg.glas_max_test]
        return train, test
    if d == "pannuke":
        return load_pannuke(max_train=scfg.pannuke_max_train,
                            max_test=scfg.pannuke_max_test, seed=seed)
    raise ValueError(f"unknown dataset {dataset!r} (expected glas|pannuke)")


# --------------------------------------------------------------------------- #
# 3-fold cross-validation (bucket B) — PanNuke ships 3 folds                    #
# --------------------------------------------------------------------------- #
def _load_npy_fold(ip: str, mp: str, cap: int, seed: int) -> List[Sample]:
    """One PanNuke .npy fold -> list[ArraySample] (instance maps via CC/relabel)."""
    imgs = np.load(ip, mmap_mode="r")
    masks = np.load(mp, mmap_mode="r")
    n = min(len(imgs), len(masks))
    idx = np.arange(n)
    if cap and cap > 0 and n > cap:
        idx = np.sort(np.random.RandomState(seed).permutation(n)[:cap])
    return [ArraySample(np.asarray(imgs[i]).astype(np.uint8),
                        pannuke_masks_to_instances(np.asarray(masks[i])))
            for i in idx]


def _cap_samples(samples: List[Sample], cap: int, seed: int) -> List[Sample]:
    if not cap or cap <= 0 or len(samples) <= cap:
        return samples
    idx = np.sort(np.random.RandomState(seed).permutation(len(samples))[:cap])
    return [samples[i] for i in idx]


def _load_pannuke_pool(cap: int, seed: int) -> List[Sample]:
    """All available PanNuke samples as ONE pool (for CV when canonical 3-fold
    .npy is not attached).  Uses local .npy if present, else streams a spread of
    HF shards up to ``cap`` total."""
    npy = _find_pannuke_npy()
    if npy:
        pool: List[Sample] = []
        per = (cap // len(npy) + 1) if cap else 0
        for ip, mp in npy:
            pool += _load_npy_fold(ip, mp, per, seed)
        return pool[:cap] if cap else pool
    tr, te = _load_pannuke_hf(cap, max(1, cap // 4) if cap else 0, seed)
    return list(tr) + list(te)


def get_pannuke_folds(n_folds: int, seed: int) -> List[List[Sample]]:
    """Return ``n_folds`` lists of samples.

    Preference order:
      1. ``n_folds`` local .npy folds (the canonical PanNuke fold1/2/3) -> each
         .npy file is one CV fold (true full 3-fold CV when attached).
      2. otherwise stream/pool a feasible number of patches and partition into
         ``n_folds`` (HF cannot download the full 64 GB; attach the .npy for full).
    """
    npy = _find_pannuke_npy()
    if len(npy) >= n_folds:
        # per-raw-fold cap: generous enough that the TRAIN fold can still reach
        # pannuke_max_train (get_eval_splits caps each role afterwards).  0 = all.
        mt, me = scfg.pannuke_max_train, scfg.pannuke_max_test
        cap = 0 if (mt == 0 or me == 0) else max(mt, me)
        print(f"[data] PanNuke: {len(npy)} local .npy folds (using {n_folds}; "
              f"per-fold cap={cap or 'all'}) -> "
              f"{[_fold_sort_key(p[0])[0] for p in npy[:n_folds]]}", flush=True)
        return [_load_npy_fold(npy[k][0], npy[k][1], cap, seed) for k in range(n_folds)]
    stream_total = int(os.environ.get("BJEPA_PANNUKE_STREAM_TOTAL", "3000"))
    if scfg.pannuke_max_train and scfg.pannuke_max_train > 0:
        stream_total = max(stream_total,
                           scfg.pannuke_max_train + 2 * (scfg.pannuke_max_test or 0))
    print(f"[data] PanNuke: no {n_folds} local .npy folds found -> streaming "
          f"~{stream_total} patches and partitioning into {n_folds}. (Attach the "
          f"PanNuke fold1/2/3 .npy for the full fold split.)", flush=True)
    pool = _load_pannuke_pool(stream_total, seed)
    if not pool:
        return []
    perm = np.random.RandomState(seed).permutation(len(pool))
    return [[pool[i] for i in perm[k::n_folds]] for k in range(n_folds)]


def get_eval_splits(dataset: str, seed: int = 0):
    """Return [(split_id, train, val, test)] — a SINGLE split per dataset.

    * glas: official/holdout train + test; ``val`` is None (phase2 carves a
      validation slice out of train).
    * pannuke: the dataset's 3 canonical folds used as
      **fold1 -> train, fold2 -> validation, fold3 -> test** (the standard PanNuke
      protocol).  If 3 local folds are not attached, a streamed pool is split
      3 ways (train / val / test).
    """
    d = dataset.lower()
    if d == "glas":
        train, test = get_samples("glas", seed=seed)
        return [(0, train, None, test)]
    if d == "pannuke":
        folds = [f for f in get_pannuke_folds(3, seed) if f]
        if len(folds) >= 3:
            train = _cap_samples(folds[0], scfg.pannuke_max_train, seed)
            val = _cap_samples(folds[1], scfg.pannuke_max_test, seed + 1)
            test = _cap_samples(folds[2], scfg.pannuke_max_test, seed + 2)
            print(f"[data] PanNuke split: fold1->train({len(train)})  "
                  f"fold2->val({len(val)})  fold3->test({len(test)})", flush=True)
            return [(0, train, val, test)]
        # not enough folds -> single train/test; phase2 carves val from train
        train, test = get_samples("pannuke", seed=seed)
        return [(0, train, None, test)]
    train, test = get_samples(d, seed=seed)
    return [(0, train, None, test)]
