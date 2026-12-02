"""CoNSeP registration + O(H*W) instance metrics (numerically identical).

Verbatim from the module that produced the CoNSeP results (kaggle_consep_final /
kaggle_recheck wrote it at runtime; it now lives in the engine).  ``install()``
registers CoNSeP (kind=nuclei, one split: 27 train / 14 test) with seg_data and
phase2_bench, and swaps in fast metric kernels that the runner checks against
the stock ones before use.
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import List, Tuple
import numpy as np
from bjepa_locator import ensure_importable
ensure_importable()
from bjepa import metrics as M

_IMG_EXT = (".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff")
_MASK_EXT = (".mat", ".npy", *_IMG_EXT)


def consep_root() -> str:
    env = os.environ.get("BJEPA_CONSEP_ROOT", "")
    cands: List[Path] = [Path(env)] if env else []
    for base in (Path("/kaggle/input"), Path("/content"), Path.cwd()):
        try:
            if base.exists():
                cands += [p.parent.parent for p in base.rglob("Train/Images")]
        except OSError:
            continue
    for c in cands:
        if (c / "Train" / "Images").is_dir() and (c / "Test" / "Images").is_dir():
            return str(c)
    raise FileNotFoundError("CoNSeP not found; set BJEPA_CONSEP_ROOT to the dir "
                            "holding Train/ and Test/")


def _pairs(img_dir: Path, lab_dir: Path):
    from seg_data import FilePairSample
    imgs = {p.stem: p for p in Path(img_dir).iterdir()
            if p.suffix.lower() in _IMG_EXT}
    out = []
    for m in sorted(Path(lab_dir).iterdir(), key=lambda q: q.name):
        if m.suffix.lower() not in _MASK_EXT:
            continue
        ip = imgs.get(m.stem)
        if ip is not None:
            out.append(FilePairSample(str(ip), str(m)))
    return out


def load_consep() -> Tuple[list, list]:
    root = Path(consep_root())
    train = _pairs(root / "Train" / "Images", root / "Train" / "Labels")
    test = _pairs(root / "Test" / "Images", root / "Test" / "Labels")
    if not train or not test:
        raise FileNotFoundError(f"CoNSeP at {root}: paired {len(train)}/{len(test)} "
                                "(expected 27/14) - check Labels/*.mat")
    return train, test


class _Area:
    __slots__ = ("_a",)

    def __init__(self, a):
        self._a = float(a)

    def sum(self):
        return self._a


def remap_label_fast(pred: np.ndarray) -> np.ndarray:
    ids = np.unique(pred)
    ids = ids[ids != 0]
    if ids.size == 0:
        return np.zeros(pred.shape, np.int32)
    idx = np.clip(np.searchsorted(ids, pred.ravel()), 0, ids.size - 1)
    hit = ids[idx] == pred.ravel()
    return np.where(hit, idx + 1, 0).astype(np.int32).reshape(pred.shape)


def _pairwise_fast(true: np.ndarray, pred: np.ndarray):
    true = np.asarray(true, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    nt = int(true.max()) if true.size else 0
    npd = int(pred.max()) if pred.size else 0
    t_area = np.bincount(true.ravel(), minlength=nt + 1).astype(np.float64)
    p_area = np.bincount(pred.ravel(), minlength=npd + 1).astype(np.float64)
    inter = np.zeros((nt, npd), dtype=np.float64)
    if nt and npd:
        fg = true > 0
        codes = true[fg] * (npd + 1) + pred[fg]
        cnt = np.bincount(codes, minlength=(nt + 1) * (npd + 1))
        inter = cnt.reshape(nt + 1, npd + 1)[1:, 1:].astype(np.float64)
    union = (t_area[1:, None] + p_area[None, 1:] - inter) if (nt and npd) \
        else np.zeros((nt, npd), dtype=np.float64)
    true_masks = [None] + [_Area(t_area[i]) for i in range(1, nt + 1)]
    pred_masks = [None] + [_Area(p_area[j]) for j in range(1, npd + 1)]
    return (list(range(nt + 1)), list(range(npd + 1)),
            true_masks, pred_masks, inter, union)


def object_dice_fast(true: np.ndarray, pred: np.ndarray) -> float:
    true = M.remap_label(true)
    pred = M.remap_label(pred)
    if true.max() == 0 and pred.max() == 0:
        return 1.0
    if true.max() == 0 or pred.max() == 0:
        return 0.0
    _, _, _, _, inter, _ = _pairwise_fast(true, pred)
    ta = np.bincount(true.ravel())[1:].astype(np.float64)
    pa = np.bincount(pred.ravel())[1:].astype(np.float64)

    def _dir(I, aG, aS):
        tot = aG.sum()
        if tot <= 0 or I.shape[1] == 0:
            return 0.0
        j = np.argmax(I, axis=1)
        best = I[np.arange(I.shape[0]), j]
        d = 2.0 * best / (aG + aS[j] + 1e-6)
        d[best == 0] = 0.0
        return float(((aG / tot) * d).sum())

    return float(0.5 * (_dir(inter, ta, pa) + _dir(inter.T, pa, ta)))


def hd95_fast(pred_bin: np.ndarray, gt_bin: np.ndarray) -> float:
    from scipy.spatial import cKDTree
    a = M._surface_coords(pred_bin)
    b = M._surface_coords(gt_bin)
    if a.shape[0] == 0 or b.shape[0] == 0:
        return float("nan")
    fwd = np.percentile(cKDTree(b).query(a, k=1)[0], 95)
    bwd = np.percentile(cKDTree(a).query(b, k=1)[0], 95)
    return float(max(fwd, bwd))


def install_fast_metrics():
    M.remap_label = remap_label_fast
    M._pairwise = _pairwise_fast
    M.object_dice = object_dice_fast
    M.hd95 = hd95_fast


def install(fast_metrics: bool = True, verbose: bool = True):
    import seg_data, config_seg
    from config_seg import scfg
    config_seg.DATASET_KIND["consep"] = "nuclei"
    scfg.cv_folds["consep"] = 1
    _os = getattr(seg_data, "_orig_get_samples", seg_data.get_samples)
    _ospl = getattr(seg_data, "_orig_get_eval_splits", seg_data.get_eval_splits)
    seg_data._orig_get_samples = _os
    seg_data._orig_get_eval_splits = _ospl

    def get_samples(dataset, seed=0):
        if dataset.lower() == "consep":
            return load_consep()
        return _os(dataset, seed=seed)

    def get_eval_splits(dataset, seed=0):
        if dataset.lower() == "consep":
            tr, te = load_consep()
            return [(0, tr, None, te)]
        return _ospl(dataset, seed=seed)

    seg_data.get_samples = get_samples
    seg_data.get_eval_splits = get_eval_splits
    try:
        import phase2_bench
        phase2_bench.get_eval_splits = get_eval_splits
    except Exception:
        pass
    if fast_metrics:
        install_fast_metrics()
    if verbose:
        print("[consep] registered (kind=nuclei, folds=1) + fast metrics", flush=True)
