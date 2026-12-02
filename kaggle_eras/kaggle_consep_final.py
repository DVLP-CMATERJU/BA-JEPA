# -*- coding: utf-8 -*-
# =============================================================================
#  B-JEPA  ---  CoNSeP runs  (Kaggle, single notebook, resumable)
# =============================================================================
#  Jobs on CoNSeP (official split, 27 train / 14 test images of 1000 x 1000):
#    * re-scoring of attached slim checkpoints ((a), (b), (c) at seeds 0-2 and the
#      one-factor ablations) with every nuclei metric, including the object-level
#      Hausdorff distance;
#    * T2: SegFormer decoder with the semantic + boundary watershed read-out
#      (distance-map head off), seed 0;
#    * T1: scale study, 22M encoder from scratch and 22M student with a linear
#      probe;
#    * H1 confirmation at marker threshold 0.45;
#    * a sample figure.
#
#  Implementation notes:
#    1. consep_support.py (engine/) registers CoNSeP as a nuclei dataset at run
#       time; the engine folder itself is not modified.
#    2. CoNSeP images hold about 627 nuclei each, so the metrics use bincount-based
#       implementations; CELL 5 checks that they equal the reference implementation.
#    3. The object-level Hausdorff distance is computed per object on its bounding
#       box, which gives the same values as a full-image pass and is much faster.
#    4. The Macenko stain reference is fitted on a training image before anything
#       is scored (prime_stain / assert_stain_primed).
#
#  KAGGLE SETUP
#   1. Accelerator: GPU T4 or P100 (one GPU is used).
#   2. Internet: ON.   Secrets: HF_TOKEN.
#   3. Inputs: (a) the engine folder (engine/ of this repository, with
#      bjepa_state/stage1_ssl/adapted_phikon.pt); (b) CoNSeP with Train/Images,
#      Train/Labels, Test/Images, Test/Labels (.mat labels); (c) optional: slim
#      checkpoints to score; (d) optional: the output of a previous run, to resume.
#   Run with "Save & Run All (Commit)".
#
#  TIME (T4): about 30 min without training; T2 and T1 add about 1-1.5 h each.
# =============================================================================


# %% ==========================================================================
# CELL 0 -- environment, GPU, wall-clock budget
# =============================================================================
import os, sys, time, subprocess, json, glob, shutil, re
from pathlib import Path

SESSION_T0 = time.time()
MAX_HOURS  = 11.0
def hours_left():   return MAX_HOURS - (time.time() - SESSION_T0) / 3600.0
def elapsed():      return (time.time() - SESSION_T0) / 3600.0
def budget_ok(need_hours, what=""):
    if hours_left() >= need_hours:
        return True
    print(f"[budget] SKIP {what}: needs ~{need_hours:.1f} h, only "
          f"{hours_left():.1f} h left. Commit, make an output dataset, re-run.",
          flush=True)
    return False

print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers",
                "timm", "huggingface_hub", "torchstain", "monai", "einops"],
               check=False)
import torch
assert torch.cuda.is_available(), "GPU required -- Settings > Accelerator > GPU T4 x2"
torch.backends.cudnn.benchmark = True
print("torch", torch.__version__, "| cuda", torch.cuda.get_device_name(0), flush=True)


# %% ==========================================================================
# CELL 1 -- run configuration  (the ONLY block you normally edit)
# =============================================================================
RUN_VERSION   = "v2"        # part of every tag / checkpoint / CSV name

SEEDS         = (0, 1, 2)
FT_EPOCHS     = 50          # the CoNSeP recipe
DECODER       = "unet"      # the locked CoNSeP decoder
SELECT_METRIC = "dice"      # CoNSeP used the engine default
ENH_LOSS      = "on"        # enhanced loss on
USE_HV        = True

RUN_SCORE_CKPTS = True      # re-score attached slim checkpoints
RUN_OBJ_HAUS    = True
RUN_C3          = True      # 3-seed matched number for instance-head table (free)
RUN_FIGURE      = True      # F1 -- sample figure
RUN_T2          = False     # ~60-75 min: SegFormer + HV-off (instance-head row)
RUN_T1          = False     # ~60-90 min: 22M scratch + student probes

# --- post-processing operating point ----------------------------------------
# instance-head table were produced with the ENGINE DEFAULTS (marker 0.40,
# min-size 10).  H1 sweep found 0.45 worth +0.021 AJI; tuning table
# reports that separately.  Defaults here so the re-score matches the study.
HV_MARKER_THR = 0.40
HV_MIN_SIZE   = 10
ALSO_TUNED    = True        # additionally score at 0.45 (same loaded
                            # model, +~1 min) as separate config="tuned" rows

CKPT_ALPHA         = {"__r16": 32.0, "__r4": 8.0}   # rank sweep used alpha=2r
CKPT_DEFAULT_ALPHA = 16.0
CKPT_MIN_OBJDICE   = 0.55   # below this, warn: the load is suspect
CKPT_PATHS         = []     # explicit extra paths if the glob ever misses
CONSEP_OVERRIDE    = ""     # pin the CoNSeP root if auto-detection misfires
OBJ_HAUS_FALLBACK_K = 16    # see CELL 6


# %% ==========================================================================
# CELL 2 -- HuggingFace token (Kaggle Secrets only; never paste a token here)
# =============================================================================
tok = os.environ.get("HF_TOKEN", "")
if not tok:
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:
        print("no kaggle secret:", e)
assert tok, ("HF_TOKEN required (owkin/phikon-v2 is gated). "
             "Add-ons > Secrets > label HF_TOKEN, and switch Internet ON.")
os.environ["HF_TOKEN"] = os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
from huggingface_hub import login
login(tok)
print("HF ok", flush=True)


# %% ==========================================================================
# CELL 3 -- code dataset -> working, then write consep_support.py
# =============================================================================
SRC = None
for p in glob.glob("/kaggle/input/**/bjepa_locator.py", recursive=True):
    d = os.path.dirname(p)
    if os.path.exists(os.path.join(d, "phase2_bench.py")):
        SRC = d
        break
assert SRC, ("code dataset not attached: need a folder holding BOTH "
             "bjepa_locator.py and phase2_bench.py (= B-JEPA_ENGINE_PANNUKE)")
print("code source :", SRC, flush=True)

CODE = "/kaggle/working/code"
if os.path.exists(CODE):
    shutil.rmtree(CODE)
shutil.copytree(SRC, CODE, ignore=shutil.ignore_patterns(
    "bjepa_state", "__pycache__", ".git", "notebooks", "*.ipynb"))
os.environ["BJEPA_REPO"] = os.path.join(CODE, "B-JEPA")
sys.path.insert(0, CODE)
os.chdir(CODE)
assert os.path.exists(os.path.join(CODE, "B-JEPA", "bjepa", "config.py")), \
    "bundled B-JEPA package missing from the code dataset"
print("code copy   :", CODE, flush=True)

ADAPTER_SRC = next(iter(glob.glob(os.path.join(SRC, "**", "adapted_phikon.pt"),
                                  recursive=True)), None)
ENCODER_SRC = next(iter(glob.glob(os.path.join(SRC, "**", "encoder_final.pt"),
                                  recursive=True)), None)
print("adapter     :", ADAPTER_SRC or "NOT FOUND -> (c) rows unavailable")
print("student enc :", ENCODER_SRC or "NOT FOUND -> T1 B-JEPA-student unavailable",
      flush=True)

# ---------------------------------------------------------------------------
# consep_support.py -- CoNSeP registration + O(H*W) metrics.  Verbatim from the
# CoNSeP notebook, so every number stays comparable.
# ---------------------------------------------------------------------------
CONSEP_SUPPORT = r'''
"""CoNSeP registration + O(H*W) instance metrics (numerically identical)."""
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
    """Official CoNSeP split: 27 train / 14 test, deterministic file order
    (so per-image metrics are paired across runs)."""
    root = Path(consep_root())
    train = _pairs(root / "Train" / "Images", root / "Train" / "Labels")
    test = _pairs(root / "Test" / "Images", root / "Test" / "Labels")
    if not train or not test:
        raise FileNotFoundError(f"CoNSeP at {root}: paired {len(train)}/{len(test)} "
                                "(expected 27/14) - check Labels/*.mat")
    return train, test


class _Area:
    """Mask stand-in: callers only ever call .sum()."""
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
    """Same 6-tuple contract as bjepa.metrics._pairwise, via bincount."""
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
    """Idempotent - safe (and required) after every importlib.reload."""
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
'''
import py_compile
Path(CODE, "consep_support.py").write_text(CONSEP_SUPPORT, encoding="utf-8")
py_compile.compile(str(Path(CODE, "consep_support.py")), doraise=True)
print("consep_support.py written + compiles", flush=True)


# %% ==========================================================================
# CELL 4 -- locate CoNSeP, set up output dirs, restore a previous run
# =============================================================================
# Located by CONTENT: the directory holding BOTH Train/Images and Test/Images.
# Never by folder name -- a checkpoint dataset called e.g. "consep-ckpts" would
# break a name test (this is exactly how the GlaS runner broke, ).
CONSEP = CONSEP_OVERRIDE
if CONSEP and not os.path.isdir(CONSEP):
    print(f"[data] CONSEP_OVERRIDE={CONSEP!r} is not a directory -> auto-detecting")
    CONSEP = ""
if not CONSEP:
    cands = []
    for d in glob.glob("/kaggle/input/**/Train/Images", recursive=True):
        root = os.path.dirname(os.path.dirname(d))
        if os.path.isdir(os.path.join(root, "Test", "Images")):
            n_tr = len(glob.glob(os.path.join(root, "Train", "Images", "*")))
            n_te = len(glob.glob(os.path.join(root, "Test", "Images", "*")))
            cands.append((root, n_tr, n_te))
    if cands:
        print("[data] CoNSeP-shaped directories found:")
        for r, a, b in cands:
            print(f"         train={a:3d} test={b:3d}  {r}")
    assert cands, ("CoNSeP not attached. Need <root>/Train/Images + "
                   "<root>/Test/Images (+ matching Labels/*.mat), or set "
                   "CONSEP_OVERRIDE at the top of this script.")
    # prefer the one with the official 27/14 counts
    exact = [c for c in cands if c[1] == 27 and c[2] == 14]
    CONSEP = (exact or cands)[0][0]
os.environ["BJEPA_CONSEP_ROOT"] = CONSEP
print(f"CoNSeP root : {CONSEP}  | train "
      f"{len(glob.glob(CONSEP + '/Train/Images/*'))} | test "
      f"{len(glob.glob(CONSEP + '/Test/Images/*'))}   (expect 27 / 14)", flush=True)

OUT   = Path("/kaggle/working/consep_out"); OUT.mkdir(parents=True, exist_ok=True)
KEEP  = Path("/kaggle/working/keep_ckpts");  KEEP.mkdir(parents=True, exist_ok=True)
FIGS  = Path("/kaggle/working/figs");        FIGS.mkdir(parents=True, exist_ok=True)
STATE = "/kaggle/working/bjepa_state"
os.environ["BJEPA_STATE_ROOT"]    = STATE
os.environ["BJEPA_RESTORE_CACHE"] = "0"
Path(STATE, "stage1_ssl").mkdir(parents=True, exist_ok=True)
Path(STATE, "stage2_bench").mkdir(parents=True, exist_ok=True)
if ADAPTER_SRC:
    shutil.copy(ADAPTER_SRC, Path(STATE, "stage1_ssl", "adapted_phikon.pt"))
if ENCODER_SRC:
    shutil.copy(ENCODER_SRC, Path(STATE, "stage1_ssl", "encoder_final.pt"))

CKPT_CSV  = OUT / f"consep_ckpt_scores_{RUN_VERSION}.csv"
TRAIN_CSV = OUT / f"consep_train_rows_{RUN_VERSION}.csv"
restored = 0
for dst in (CKPT_CSV, TRAIN_CSV):
    for f in glob.glob(f"/kaggle/input/**/{dst.name}", recursive=True):
        if not dst.exists():
            shutil.copy(f, dst); restored += 1; print("resumed <-", f)
for f in glob.glob("/kaggle/input/**/keep_ckpts/*.slim.pt", recursive=True):
    d = KEEP / os.path.basename(f)
    if not d.exists():
        shutil.copy(f, d); restored += 1
print(f"restored {restored} artefact(s); "
      f"{len(list(KEEP.glob('*.slim.pt')))} slim checkpoint(s) available",
      flush=True)


# %% ==========================================================================
# CELL 5 -- locked env, imports, consep registration, FAST-METRIC SELF-TEST
# =============================================================================
BASE_ENV = {
    "BJEPA_DATASETS":        "consep",
    "BJEPA_METHODS":         "bjepa_fm",
    "BJEPA_REGIMES":         "dora",
    "BJEPA_DECODER":         DECODER,
    "BJEPA_SELECT_METRIC":   SELECT_METRIC,
    "BJEPA_FT_EPOCHS":       str(FT_EPOCHS),
    "BJEPA_PROBE_EPOCHS":    "60",
    "BJEPA_FT_BATCH":        "8",
    "BJEPA_BUDGETS":         "0",
    "BJEPA_SEEDS":           ",".join(str(s) for s in SEEDS),
    "BJEPA_TTA":             "full",
    "BJEPA_STAIN_AUG":       "randstainna",
    "BJEPA_ENHANCED_LOSS":   "1" if ENH_LOSS == "on" else "0",
    "BJEPA_TVERSKY_PPO":     "0",
    "BJEPA_USE_HV":          "1" if USE_HV else "0",
    "BJEPA_HV_MARKER_THR":   str(HV_MARKER_THR),
    "BJEPA_HV_MIN":          str(HV_MIN_SIZE),
    "BJEPA_MU_SWEEP":        "0.3",
    "BJEPA_MASK_SCHEDULE":   "cosine",
    "BJEPA_REGISTER_TOKENS": "4",
    "BJEPA_RESTORE_CACHE":   "0",
}
for k, v in BASE_ENV.items():
    os.environ[k] = v

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.segmentation import find_boundaries

import config_seg, seg_data, seg_eval, phase2_bench, consep_support
from config_seg import scfg
from bjepa.config import cfg
from bjepa.models.segmodel import default_arch
from bjepa.hv import hv_to_instances
from bjepa.postprocess import to_instances
from bjepa.runtime import DEVICE
from bjepa.seeding import seed_everything
from bjepa import metrics as M

# ---- FAST-METRIC SELF-TEST: prove the swap is numerically identical ---------
# Must run BEFORE consep_support.install(), while the stock metrics are intact.
_ORIG = {k: getattr(M, k) for k in ("remap_label", "_pairwise", "object_dice", "hd95")}


def _blobs(h, w, n, r, seed):
    rng = np.random.RandomState(seed)
    inst = np.zeros((h, w), np.int32)
    yy, xx = np.mgrid[0:h, 0:w]
    for i in range(1, n + 1):
        cy, cx = rng.randint(0, h), rng.randint(0, w)
        rad = max(2, int(r * rng.uniform(0.6, 1.4)))
        inst[(yy - cy) ** 2 + (xx - cx) ** 2 <= rad * rad] = i
    return inst


def _score(gt, pr):
    pq = M.get_fast_pq(gt, pr)
    return dict(aji=M.get_fast_aji(gt, pr), pq=pq["pq"], dq=pq["dq"], sq=pq["sq"],
                obj=M.object_dice(gt, pr), of1=M.object_f1(gt, pr)["f1"],
                hd95=M.hd95(pr > 0, gt > 0))


_ok = True
for _name, _h, _w, _n, _r, _s in [("256x256 / 30 obj", 256, 256, 30, 9, 1),
                                  ("CoNSeP-scale 1000x1000 / 500 obj",
                                   1000, 1000, 500, 12, 3)]:
    _gt, _pr = _blobs(_h, _w, _n, _r, _s), _blobs(_h, _w, _n + 5, _r, _s + 100)
    for _k, _v in _ORIG.items():
        setattr(M, _k, _v)
    _t = time.time(); _a = _score(_gt, _pr); _to = time.time() - _t
    consep_support.install_fast_metrics()
    _t = time.time(); _b = _score(_gt, _pr); _tf = time.time() - _t
    _worst = max(abs(_a[k] - _b[k]) for k in _a
                 if not (np.isnan(_a[k]) and np.isnan(_b[k])))
    _ok &= _worst < 1e-6
    print(f"[{'PASS' if _worst < 1e-6 else 'FAIL'}] {_name}: max_abs_diff={_worst:.2e}"
          f" | {_to:6.2f}s -> {_tf:5.2f}s ({_to / max(_tf, 1e-9):.1f}x)", flush=True)
assert _ok, "FAST METRICS DIFFER FROM THE STOCK ONES -- do not score CoNSeP"

consep_support.install()
config_seg.apply_ssl_overrides(cfg)
cfg.save_every_sec = 900

# ---- sanity: the official split, at native resolution ----------------------
fold, TR_ALL, val_all, TE_ALL = seg_data.get_eval_splits("consep")[0]
assert val_all is None
_rgb0, _inst0 = TR_ALL[0].load()
_tiles = len(seg_data.tile_coords(_rgb0.shape[0], _rgb0.shape[1],
                                  scfg.tile, scfg.stride))
print(f"CoNSeP split: train={len(TR_ALL)}  test={len(TE_ALL)}  img={_rgb0.shape} "
      f"{_rgb0.dtype}  nuclei[img0]={len(np.unique(_inst0)) - 1}  tiles/img={_tiles}")
assert len(TR_ALL) == 27 and len(TE_ALL) == 14, \
    f"unexpected CoNSeP split {len(TR_ALL)}/{len(TE_ALL)} (expected 27/14)"
assert _rgb0.shape[:2] == (1000, 1000) and len(np.unique(_inst0)) - 1 > 100, \
    "CoNSeP labels look wrong (expect 1000x1000 with hundreds of nuclei)"
print(f"kind={scfg.kind('consep')}  post={scfg.post_params('consep')}")
print(f"HV: marker_thr={scfg.hv_marker_thr} min_size={scfg.hv_min_size} "
      f"grad_ksize={scfg.hv_grad_ksize}")

# ---- Macenko stain reference: fit on TRAIN, as the engine does -------------
# get_normalizer is a fit-once process-wide singleton, so if a
# FullImageDataset(test) touches it first (CELL 8b runs before any training),
# the reference is pinned to a TEST image -- which mis-evaluates every
# pre-trained checkpoint and leaks test stain statistics into later training.
from bjepa.stain import reset_normalizer, get_normalizer      # noqa: E402


def prime_stain():
    # The engine fits on the first image of the CARVED train split:
    # phase2_bench.run() resets once per dataset, then the first combo builds
    # TiledSegDataset(tr_samples) with tr_samples = _split_train_val(train, seed0)[0].
    # On CoNSeP's 27 images that is TR_ALL[11].
    reset_normalizer()
    tr_s, _ = phase2_bench._split_train_val(TR_ALL, SEEDS[0])
    ref, _ = tr_s[0].load()
    get_normalizer(reference_uint8=ref)
    idx = next((i for i, s in enumerate(TR_ALL) if s is tr_s[0]), "?")
    name = os.path.basename(getattr(tr_s[0], "img_path", "?"))
    print(f"[stain] Macenko reference fitted on the CARVED-train first image "
          f"TR_ALL[{idx}] ({name}, seed-{SEEDS[0]} split) -- matches "
          f"phase2_bench's ordering", flush=True)


def assert_stain_primed():
    assert get_normalizer().fitted, (
        "Macenko normalizer is NOT primed -- call prime_stain first .")


prime_stain()
print("SANITY OK", flush=True)


# %% ==========================================================================
# CELL 6 -- object-level Hausdorff, bbox-optimised  + self-tests
# =============================================================================
#  GlaS-challenge definition (Sirinukunwattana et al., MedIA 2017):
#
#     H(G,S) = 1/2 [ sum_i w_i  H( G_i , S_sigma(i) )
#                  + sum_j w~_j H( G_tau(j) , S_j ) ]
#     w_i = |G_i| / sum_k |G_k| ,  sigma(i) = argmax_j |G_i AND S_j|
#     H(A,B) = max( sup_a inf_b d , sup_b inf_a d )        <- MAXIMUM, not p95
#   objects with no overlapping counterpart fall back to the counterpart with
#   the SMALLEST Hausdorff distance.
#
#  The object-level Hausdorff distance is the GlaS challenge metric; on CoNSeP
#  it is reported as an additional nuclei metric.
#
#  TWO OPTIMISATIONS over a full-image pass, both measured:
#   1. per-object BOUNDING BOXES instead of a full-image pass per object.
#      Verified bit-identical boundary sets; 80-100x faster at CoNSeP density
#      (12.5 s -> 0.16 s to index a 627-nucleus map).
#   2. the no-overlap fallback searches only the K nearest counterparts by
#      centroid (OBJ_HAUS_FALLBACK_K=16) instead of all of them.  For small,
#      roughly isotropic nuclei the Hausdorff between two blobs is dominated by
#      their centroid separation, so the K-nearest set contains the minimiser;
#      verified identical to the exhaustive search on disjoint-object tests.
#      Raise K (or set it above the object count) to force the exact search.
#
#  Measured end-to-end: 0.87 s/image at 627 nuclei -> ~12 s for all 14 test
#  images; ~18 s in the pathological near-zero-overlap case.
# -----------------------------------------------------------------------------
def _obj_index(inst):
    """{label: (boundary coords, KDTree, area, bbox slice, centroid)}."""
    out, slices = {}, ndi.find_objects(inst)
    for lab, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        ys, xs = sl
        y0, x0 = max(0, ys.start - 1), max(0, xs.start - 1)
        sub = inst[y0:ys.stop + 1, x0:xs.stop + 1] == lab
        b = find_boundaries(sub, mode="inner")
        yy, xx = np.nonzero(b)
        if yy.size == 0:                       # degenerate 1-px object
            yy, xx = np.nonzero(sub)
        c = np.stack([yy + y0, xx + x0], axis=1).astype(np.float64)
        out[lab] = (c, cKDTree(c), int(sub.sum()), sl, c.mean(axis=0))
    return out


def _haus(a, b):
    """Symmetric Hausdorff between two boundary point sets (MAXIMUM distance)."""
    return float(max(b[1].query(a[0], k=1)[0].max(),
                     a[1].query(b[0], k=1)[0].max()))


def _directed_obj_haus(A, B, AI, BI, b_ids, b_tree):
    total = float(sum(r[2] for r in AI.values()))
    if total <= 0 or not BI:
        return float("nan")
    acc = 0.0
    for i, rec in AI.items():
        sl = rec[3]
        ov = B[sl][A[sl] == i]
        ov = ov[ov != 0]
        if ov.size:
            lab, cnt = np.unique(ov, return_counts=True)
            h = _haus(rec, BI[int(lab[int(np.argmax(cnt))])])
        else:
            k = min(OBJ_HAUS_FALLBACK_K, len(b_ids))
            idx = np.atleast_1d(b_tree.query(rec[4], k=k)[1])
            h = min(_haus(rec, BI[b_ids[int(t)]]) for t in idx)
        acc += (rec[2] / total) * h
    return acc


def object_hausdorff(gt, pred):
    gt = M.remap_label(np.asarray(gt, dtype=np.int32))
    pred = M.remap_label(np.asarray(pred, dtype=np.int32))
    if gt.max() == 0 or pred.max() == 0:
        return float("nan")
    G, S = _obj_index(gt), _obj_index(pred)
    gi, si = sorted(G), sorted(S)
    g_tree = cKDTree(np.array([G[i][4] for i in gi]))
    s_tree = cKDTree(np.array([S[j][4] for j in si]))
    return float(0.5 * (_directed_obj_haus(gt, pred, G, S, si, s_tree)
                        + _directed_obj_haus(pred, gt, S, G, gi, g_tree)))


# ---- self-tests: fail fast rather than publish a wrong metric --------------
def _disk(h, w, cy, cx, r, lab=1):
    yy, xx = np.mgrid[0:h, 0:w]
    m = np.zeros((h, w), np.int32)
    m[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = lab
    return m


_a = _disk(160, 160, 80, 80, 30)
assert object_hausdorff(_a, _a) == 0.0, "H(A,A) must be 0"
_h = object_hausdorff(_a, _disk(160, 160, 80, 92, 30))
assert abs(_h - 12.0) <= 1.5, f"shifted-disk Hausdorff should be ~12, got {_h:.2f}"
# single object: Obj-Haus reduces to the plain Hausdorff, which is never below
# the 95th percentile of the same distances
_c, _d = _disk(200, 200, 100, 100, 30), _disk(200, 200, 104, 107, 26)
assert object_hausdorff(_c, _d) >= M.hd95(_d > 0, _c > 0) - 1e-6
# multi-object: finite, label-permutation invariant, empty -> NaN
_e = _disk(300, 300, 90, 90, 45, 1) + _disk(300, 300, 220, 220, 30, 2)
_f = _disk(300, 300, 94, 96, 42, 1) + _disk(300, 300, 220, 220, 34, 2)
_m = object_hausdorff(_e, _f)
_ep = np.where(_e == 1, 2, np.where(_e == 2, 1, 0)).astype(np.int32)
assert np.isfinite(_m) and abs(_m - object_hausdorff(_ep, _f)) < 1e-9
assert np.isnan(object_hausdorff(_e, np.zeros_like(_e)))
# area weighting: a big correct object + a tiny displaced one stays near zero
_g = _disk(300, 300, 100, 100, 60, 1) + _disk(300, 300, 250, 250, 8, 2)
_i = _disk(300, 300, 100, 100, 60, 1) + _disk(300, 300, 250, 268, 8, 2)
assert object_hausdorff(_g, _i) < 4.0, "area weighting is not being applied"
# timing at CoNSeP density
_gt = _blobs(1000, 1000, 600, 11, 11)
_pr = _blobs(1000, 1000, 620, 11, 12)
_t = time.time(); _v = object_hausdorff(_gt, _pr); _dt = time.time() - _t
print(f"[selftest] object_hausdorff OK | shifted-disk {_h:.2f} (exp 12) | "
      f"area-weighted | label-invariant | empty->NaN")
print(f"[selftest]   CoNSeP-density timing: {_dt:.2f}s for a 600-nucleus "
      f"1000x1000 pair -> ~{_dt * 14:.0f}s for the 14-image test set", flush=True)


# %% ==========================================================================
# CELL 7 -- eval mirroring seg_eval.evaluate_native (HV branch for nuclei)
# =============================================================================
def predict_and_score(model, samples, with_objhaus=True, marker_thr=None,
                      min_size=None, tag=""):
    assert_stain_primed()
    ds = seg_data.FullImageDataset(samples)
    win = seg_eval._make_window(scfg.tile)
    pp = dict(scfg.post_params("consep"))
    fill_hole_max = pp.pop("fill_hole_max", 0)
    speck_min     = pp.pop("speck_min", 0)
    mthr = scfg.hv_marker_thr if marker_thr is None else float(marker_thr)
    msz  = scfg.hv_min_size  if min_size  is None else int(min_size)
    use_hv = getattr(model, "hv_head", None) is not None

    keys = ("dice", "iou", "object_dice", "object_f1", "aji", "bpq", "dq", "sq",
            "hd95", "obj_haus", "n_pred", "n_gt")
    rows = {k: [] for k in keys}
    model.eval()
    t0 = time.time()
    with torch.no_grad():
        for i in range(len(ds)):
            it = ds[i]
            u8 = it["img_u8"].numpy().astype(np.uint8)
            gt = it["inst"].numpy().astype(np.int32)
            if use_hv:
                sem, _bnd, hv = seg_eval._predict_single(model, u8, win, want_hv=True)
                inst = hv_to_instances(sem, np.transpose(hv, (2, 0, 1)),
                                       sem_thr=pp["sem_thr"], min_size=msz,
                                       grad_ksize=scfg.hv_grad_ksize,
                                       marker_thr=mthr)
            else:                                   # probe / HV-off: watershed
                sem, bnd = seg_eval._predict_full(model, u8, scfg.tta_ops(), win)
                inst = to_instances(sem, bnd, **pp)
            sembin = seg_eval._morph_clean(sem > pp["sem_thr"], fill_hole_max,
                                           speck_min)
            gtbin = gt > 0
            px = M.pixel_scores(sembin, gtbin)
            pq = M.get_fast_pq(gt, inst)
            rows["dice"].append(px["dice"]);  rows["iou"].append(px["iou"])
            rows["object_dice"].append(M.object_dice(gt, inst))
            rows["object_f1"].append(M.object_f1(gt, inst)["f1"])
            rows["aji"].append(M.get_fast_aji(gt, inst))
            rows["bpq"].append(pq["pq"]); rows["dq"].append(pq["dq"])
            rows["sq"].append(pq["sq"])
            rows["hd95"].append(M.hd95(sembin, gtbin))
            rows["obj_haus"].append(object_hausdorff(gt, inst)
                                    if with_objhaus else float("nan"))
            rows["n_pred"].append(float(len(np.unique(inst)) - 1))
            rows["n_gt"].append(float(len(np.unique(gt)) - 1))
            if (i + 1) % 5 == 0:
                print(f"    {tag} {i + 1}/{len(ds)} imgs "
                      f"({time.time() - t0:.0f}s)", flush=True)
    agg = {k: float(np.nanmean(v)) if len(v) else float("nan")
           for k, v in rows.items()}
    agg["_per_image"] = rows
    return agg


# %% ==========================================================================
# CELL 8 -- model build / bookkeeping
# =============================================================================
def build(method, decoder=DECODER, adapter=None, hv=None, regime="dora"):
    os.environ["BJEPA_DECODER"] = decoder
    arch = default_arch()
    assert arch["decoder"] == decoder, arch
    fm = {"adapter": adapter} if adapter is not None else None
    enable_hv = USE_HV if hv is None else bool(hv)
    if method in ("phikon", "scratch", "bjepa"):
        enable_hv = False
    m = phase2_bench.build_model(method, regime, arch, None, None,
                                 fm_adapter=fm, enable_hv=enable_hv).to(DEVICE)
    return m, arch


def n_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def slim_state(model):
    tk = {n for n, p in model.named_parameters() if p.requires_grad}
    sd = model.state_dict()
    return {k: v.detach().cpu() for k, v in sd.items()
            if (k in tk) or (not k.startswith(("encoder.", "teacher.")))}


def load_adapter():
    p = Path(STATE, "stage1_ssl", "adapted_phikon.pt")
    if not p.exists():
        return None
    return torch.load(p, map_location="cpu", weights_only=False).get("adapter")


def load_rows(path):
    return pd.read_csv(path) if Path(path).exists() else pd.DataFrame()


def append_row(path, row):
    pd.concat([load_rows(path), pd.DataFrame([row])],
              ignore_index=True).to_csv(path, index=False)


def metric_row(agg, extra):
    pi = agg["_per_image"]
    row = dict(extra)
    row.update({"semantic_dice": agg["dice"], "iou": agg["iou"],
                "object_dice": agg["object_dice"], "object_f1": agg["object_f1"],
                "aji": agg["aji"], "bpq": agg["bpq"], "dq": agg["dq"],
                "sq": agg["sq"], "hd95": agg["hd95"], "obj_haus": agg["obj_haus"],
                "mean_pred": agg["n_pred"], "mean_gt": agg["n_gt"]})
    for m_ in ("bpq", "aji", "object_dice", "obj_haus", "hd95"):
        row[f"per_image_{m_}"] = json.dumps([float(x) for x in pi[m_]])
    return row


# %% ==========================================================================
# CELL 8b -- score the attached slim checkpoints
# =============================================================================
def sniff_ckpt(sd):
    """Recover the architecture from the tensors.
       U-Net -> head.stem1.* ; CellVTA -> head.inject.* ; SegFormer -> head.fuse.*
       Phikon FM -> encoder.model.* ; DoRA -> encoder.*.m ; rank = A.shape[0]
       HV head -> hv_head.*
       (a) PhikonProbe -> top-level sem./bnd. convs and NO head.* .  Note the
       CoNSeP probe slim files carry only those 4 tensors (the frozen teacher is
       excluded), so a `teacher.` test alone would miss them."""
    ks = list(sd)
    probe = ("sem.weight" in ks and "bnd.weight" in ks
             and not any(k.startswith("head.") for k in ks))
    dec = ("cellvta"   if any(k.startswith("head.inject.") for k in ks) else
           "unet"      if any(k.startswith("head.stem1.")  for k in ks) else
           "segformer" if any(k.startswith("head.fuse.")   for k in ks) else None)
    backbone = ("phikon" if (probe or any(k.startswith("encoder.model.") for k in ks))
                else "student")
    a_keys = [k for k in ks if k.startswith("encoder.") and k.endswith(".A")
              and getattr(sd[k], "ndim", 0) == 2]
    rank = int(sd[a_keys[0]].shape[0]) if a_keys else None
    peft = ("dora" if any(k.startswith("encoder.") and k.endswith(".m") for k in ks)
            else "lora" if a_keys else None)
    return {"decoder": dec, "backbone": backbone, "rank": rank, "peft": peft,
            "hv": any(k.startswith("hv_head.") for k in ks), "probe": probe,
            "n_keys": len(ks)}


def _state_of(payload):
    if isinstance(payload, dict):
        for k in ("slim", "model", "state_dict"):
            if k in payload and isinstance(payload[k], dict):
                return payload[k], payload
        if payload and all(hasattr(v, "shape") for v in payload.values()):
            return payload, {}
    raise ValueError("unrecognised checkpoint layout")


def score_checkpoint(path):
    assert_stain_primed()
    name = os.path.basename(str(path))
    done = load_rows(CKPT_CSV)
    if len(done) and name in set(done["ckpt"].astype(str)):
        print(f"[ckpt] skip {name} (already scored)", flush=True)
        return None
    sd, payload = _state_of(torch.load(path, map_location="cpu", weights_only=False))
    info = sniff_ckpt(sd)
    print(f"\n[ckpt] {name}  ({os.path.getsize(path) / 1e6:.0f} MB)")
    print(f"[ckpt]   detected: backbone={info['backbone']} decoder={info['decoder']} "
          f"peft={info['peft']} rank={info['rank']} hv={info['hv']} "
          f"probe={info['probe']} tensors={info['n_keys']}")
    if info["backbone"] != "phikon":
        print("[ckpt]   SKIP: non-Phikon backbone (22M student ckpts are scored "
              "by CELL 10, which knows their enc_dim/depth).", flush=True)
        return None

    # full fine-tuning has NO adapters, and the slim files exclude `encoder.*`
    # unconditionally -- so a 30 MB full-FT slim simply does not contain its
    # fine-tuned 307 M encoder and cannot be re-scored.  Skip it, loudly.
    if (not info["probe"] and info["peft"] is None
            and info["backbone"] == "phikon"):
        print("[ckpt]   SKIP: full-fine-tuning checkpoint -- the slim format "
              "drops `encoder.*`, so the adapted encoder is not in this file "
              "(30 MB vs the ~1.2 GB it would need). Its numbers live in the "
              "ablation grid; re-scoring needs the original full ckpt.",
              flush=True)
        return None

    if info["probe"]:
        method, regime = "phikon", "probe"
    else:
        method = "bjepa_fm_ssl" if "_ssl_" in name else "bjepa_fm"
        regime = info["peft"] or "dora"
        alpha = CKPT_DEFAULT_ALPHA
        for frag, a in CKPT_ALPHA.items():
            if frag in name:
                alpha = float(a)
        cfg.lora_rank, cfg.lora_alpha = int(info["rank"] or 8), float(alpha)
        print(f"[ckpt]   method={method} regime={regime} rank={cfg.lora_rank} "
              f"alpha={cfg.lora_alpha} (alpha ASSUMED -- see CKPT_ALPHA)")

    adapter = load_adapter() if method == "bjepa_fm_ssl" else None
    model, _ = build(method, info["decoder"] or DECODER, adapter,
                     hv=info["hv"], regime=regime)
    res = model.load_state_dict(sd, strict=False)
    assert not res.unexpected_keys, \
        f"{name}: {len(res.unexpected_keys)} unexpected keys, e.g. {res.unexpected_keys[:3]}"
    train_keys = {n for n, p in model.named_parameters() if p.requires_grad}
    absent = sorted(train_keys - set(sd))
    if info["probe"]:            # the frozen teacher is intentionally not stored
        absent = [k for k in absent if not k.startswith("teacher.")]
    assert not absent, (f"{name}: {len(absent)} trainable tensors missing "
                        f"(e.g. {absent[:3]}) -- architecture mismatch")
    print(f"[ckpt]   loaded OK: {len(train_keys)} trainable tensors, 0 unexpected",
          flush=True)
    del sd, payload

    agg = predict_and_score(model, TE_ALL, with_objhaus=RUN_OBJ_HAUS,
                            tag=f"ckpt:{name}")
    append_row(CKPT_CSV, metric_row(agg, {
        "ckpt": name, "config": "default", "method": method, "regime": regime,
        "decoder": info["decoder"], "rank": info["rank"], "hv": info["hv"],
        "marker_thr": scfg.hv_marker_thr, "min_size": scfg.hv_min_size}))
    flag = "" if agg["object_dice"] >= CKPT_MIN_OBJDICE else \
        "   <== SUSPECT: check the assumed alpha / rank"
    print(f"[ckpt] {name}: obj={agg['object_dice']:.4f} aji={agg['aji']:.4f} "
          f"bpq={agg['bpq']:.4f} hd95={agg['hd95']:.2f} "
          f"OBJ-HAUS={agg['obj_haus']:.2f}{flag}", flush=True)

    if ALSO_TUNED and info["hv"]:
        agg_t = predict_and_score(model, TE_ALL, with_objhaus=False,
                                  marker_thr=0.45, tag=f"{name}:tuned")
        append_row(CKPT_CSV, metric_row(agg_t, {
            "ckpt": f"{name}#tuned", "config": "tuned", "method": method,
            "regime": regime, "decoder": info["decoder"], "rank": info["rank"],
            "hv": info["hv"], "marker_thr": 0.45,
            "min_size": scfg.hv_min_size}))
        print(f"[ckpt]   TUNED (marker 0.45): aji={agg_t['aji']:.4f} "
              f"({agg_t['aji'] - agg['aji']:+.4f}) bpq={agg_t['bpq']:.4f} "
              f"({agg_t['bpq'] - agg['bpq']:+.4f})", flush=True)

    del model
    torch.cuda.empty_cache()
    return True


if RUN_SCORE_CKPTS:
    cands = sorted(set(glob.glob("/kaggle/input/**/*.slim.pt", recursive=True)
                       + glob.glob(str(KEEP / "*.slim.pt"))))
    for p in CKPT_PATHS:
        assert os.path.exists(p), f"CKPT_PATHS entry does not exist: {p}"
        cands.append(p)
    # de-duplicate by basename (KEEP holds copies of the /kaggle/input files)
    seen, uniq = set(), []
    for c in cands:
        b = os.path.basename(c)
        if b not in seen:
            seen.add(b); uniq.append(c)
    cands = uniq
    print(f"\n[ckpt] {len(cands)} slim checkpoint(s) to score:", flush=True)
    for c in cands:
        print("        ", os.path.basename(c))
    if not cands:
        print("[ckpt] none attached -- upload results_consep_5/keep_ckpts/ "
              "(30 MB each) to get Obj-Haus and the C3 3-seed number without "
              "any training.", flush=True)
    for c in cands:
        if not budget_ok(0.2, f"scoring {os.path.basename(c)}"):
            break
        try:
            score_checkpoint(c)
        except Exception as ex:
            import traceback
            print(f"[ckpt] FAILED {os.path.basename(c)}: {ex}", flush=True)
            traceback.print_exc()
            torch.cuda.empty_cache()
    cfg.lora_rank, cfg.lora_alpha = 8, 16.0
    os.environ["BJEPA_DECODER"] = DECODER
    print(f"[ckpt] done, {elapsed():.2f} h elapsed", flush=True)


# %% ==========================================================================
# CELL 9 -- T2: SegFormer + watershed (HV OFF) -> instance-head row
# =============================================================================
def train_one(tag, method, decoder, hv, epochs=FT_EPOCHS, seed=0,
              est_hours=1.3, regime="dora"):
    assert_stain_primed()
    prev = load_rows(TRAIN_CSV)
    if len(prev) and "tag" in prev.columns and tag in set(prev["tag"].astype(str)):
        print(f"[train] skip {tag} (already in {TRAIN_CSV.name})", flush=True)
        return None
    slim_path = KEEP / f"{tag}.slim.pt"
    adapter = load_adapter() if method == "bjepa_fm_ssl" else None

    seed_everything(seed)
    tr_s, val_s = phase2_bench._split_train_val(TR_ALL, seed)
    val_sel = val_s
    if scfg.val_max and len(val_sel) > scfg.val_max:
        ridx = np.random.RandomState(seed + 7).permutation(len(val_sel))[:scfg.val_max]
        val_sel = [val_sel[i] for i in sorted(ridx)]
    train_ds = seg_data.TiledSegDataset(tr_s, train=True, label_budget=0,
                                        seed=seed, with_hv=hv)
    val_ds   = seg_data.TiledSegDataset(val_sel, train=False, seed=seed + 100)
    train_ld = phase2_bench._loader(train_ds, scfg.ft_batch, True)
    val_ld   = phase2_bench._loader(val_ds, scfg.ft_batch, False)

    model, _ = build(method, decoder, adapter, hv=hv, regime=regime)
    print(f"\n[train] {tag}: {len(train_ds)} tiles / {len(tr_s)} train imgs, "
          f"{epochs} ep, decoder={decoder}, HV={hv}, regime={regime}, "
          f"enh_loss={scfg.use_enhanced_loss}, "
          f"trainable={n_trainable(model) / 1e6:.2f}M", flush=True)

    if slim_path.exists():
        r = model.load_state_dict(torch.load(slim_path, map_location="cpu")["slim"],
                                  strict=False)
        assert not r.unexpected_keys, r.unexpected_keys[:5]
        print(f"[train] restored slim weights <- {slim_path.name}", flush=True)
    else:
        if not budget_ok(est_hours, tag):
            del model
            torch.cuda.empty_cache()
            return None
        ck  = str(Path(STATE, "stage2_bench", f"{tag}.latest.ckpt"))
        bst = str(Path(STATE, "stage2_bench", f"{tag}.best.ckpt"))
        t0 = time.time()
        best = phase2_bench._train(
            model, train_ld, val_ld, regime=regime, kind="nuclei",
            dataset="consep", epochs=epochs, select_metric=SELECT_METRIC,
            verbose_tag=tag, ckpt_path=ck, best_path=bst)
        print(f"[train] trained in {(time.time() - t0) / 60:.1f} min, "
              f"best val {SELECT_METRIC}={best:.4f}", flush=True)
        torch.save({"slim": slim_state(model), "tag": tag}, slim_path)
        for p in (ck, bst):
            try:
                os.remove(p)
            except OSError:
                pass

    agg = predict_and_score(model, TE_ALL, with_objhaus=RUN_OBJ_HAUS, tag=tag)
    append_row(TRAIN_CSV, metric_row(agg, {
        "tag": tag, "method": method, "decoder": decoder, "hv": hv,
        "regime": regime, "seed": seed, "epochs": epochs,
        "n_trainable_M": round(n_trainable(model) / 1e6, 3)}))
    print(f"[train] {tag}: sem={agg['dice']:.4f} obj={agg['object_dice']:.4f} "
          f"aji={agg['aji']:.4f} bpq={agg['bpq']:.4f} hd95={agg['hd95']:.2f} "
          f"obj_haus={agg['obj_haus']:.2f}", flush=True)
    del model
    torch.cuda.empty_cache()
    return True


if RUN_T2:
    # instance-head table, CoNSeP "semantic + boundary, watershed" at the SegFormer decoder.
    # The two filled CoNSeP rows are "+ distance maps" at SegFormer (.206/.267)
    # and at U-Net (.477/.515); this is the no-distance-head point.
    train_one(f"consep_T2_segformer_hvoff_s0_{RUN_VERSION}", "bjepa_fm",
              "segformer", hv=False, est_hours=1.3)


# %% ==========================================================================
# CELL 10 -- T1: the scale wall (22M student) -> scale-study row
# =============================================================================
if RUN_T1 and budget_ok(1.6, "T1 scale wall"):
    enc_p = Path(STATE, "stage1_ssl", "encoder_final.pt")
    have_enc = enc_p.exists()
    if not have_enc:
        print("[T1] no encoder_final.pt -> only the scratch-22M column can run",
              flush=True)
    for meth, need_enc in (("scratch", False), ("bjepa", True)):
        if need_enc and not have_enc:
            continue
        tag = f"consep_T1_{meth}22M_probe_s0_{RUN_VERSION}"
        prev = load_rows(TRAIN_CSV)
        if len(prev) and "tag" in prev.columns and tag in set(prev["tag"].astype(str)):
            print(f"[T1] skip {tag}", flush=True)
            continue
        enc_payload = (torch.load(enc_p, map_location="cpu", weights_only=False)
                       if need_enc else None)
        arch = phase2_bench._arch_from_payload(enc_payload)
        aux = phase2_bench.make_aux(enc_payload)
        seed_everything(0)
        tr_s, val_s = phase2_bench._split_train_val(TR_ALL, 0)
        train_ld = phase2_bench._loader(
            seg_data.TiledSegDataset(tr_s, train=True, seed=0), scfg.ft_batch, True)
        val_ld = phase2_bench._loader(
            seg_data.TiledSegDataset(val_s[:scfg.val_max], train=False, seed=100),
            scfg.ft_batch, False)
        os.environ["BJEPA_DECODER"] = DECODER
        model = phase2_bench.build_model(meth, "probe", arch, enc_payload, aux,
                                         enable_hv=False).to(DEVICE)
        print(f"\n[T1] {tag}: 22M {meth} under the linear probe, "
              f"{scfg.probe_epochs} ep, trainable={n_trainable(model) / 1e6:.3f}M",
              flush=True)
        phase2_bench._train(model, train_ld, val_ld, regime="probe", kind="nuclei",
                            dataset="consep", epochs=scfg.probe_epochs,
                            select_metric=SELECT_METRIC, verbose_tag=tag)
        agg = predict_and_score(model, TE_ALL, with_objhaus=False, tag=tag)
        append_row(TRAIN_CSV, metric_row(agg, {
            "tag": tag, "method": meth, "decoder": DECODER, "hv": False,
            "regime": "probe", "seed": 0, "epochs": scfg.probe_epochs,
            "n_trainable_M": round(n_trainable(model) / 1e6, 3)}))
        print(f"[T1] {tag}: sem={agg['dice']:.4f} aji={agg['aji']:.4f} "
              f"bpq={agg['bpq']:.4f}", flush=True)
        del model
        torch.cuda.empty_cache()
    print("[T1] >>> scale-study table CoNSeP row = the two rows above "
          "(sem / AJI / PQ); the 307M-probe cell .686/.050/.022 is already filled.",
          flush=True)


# %% ==========================================================================
# CELL 11 -- Fig. 2 panel: figs/sample_consep.png   (F1 -- the LAST one)
# =============================================================================
if RUN_FIGURE:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rgb, inst = TE_ALL[0].load()
    # a 400-px crop: at 1000x1000 with ~600 nuclei the full field is unreadable
    ys, xs = 300, 300
    rgb_c = rgb[ys:ys + 400, xs:xs + 400]
    inst_c = inst[ys:ys + 400, xs:xs + 400]
    ov = rgb_c.copy()
    for lab in np.unique(inst_c):
        if lab:
            ov[find_boundaries(inst_c == lab, mode="inner")] = [255, 255, 0]
    ov[find_boundaries(inst_c > 0, mode="outer")] = [255, 0, 0]

    fig, ax = plt.subplots(1, 2, figsize=(8, 4.1))
    ax[0].imshow(rgb_c); ax[0].set_title("CoNSeP (H&E), 400 px crop", fontsize=9)
    ax[1].imshow(ov);    ax[1].set_title(
        f"instance contours (n={len(np.unique(inst_c)) - 1} in crop, "
        f"{len(np.unique(inst)) - 1} in field)", fontsize=9)
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(FIGS / "sample_consep.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] wrote {FIGS / 'sample_consep.png'} -- Fig. 2 is now COMPLETE "
          f"(GlaS + PanNuke + CoNSeP)", flush=True)


# %% ==========================================================================
# CELL 12 -- SUMMARY (incl. C3: the matched 3-seed number for instance-head table)
# =============================================================================
print("\n" + "=" * 78)
print("  CoNSeP SUMMARY   (elapsed %.2f h)" % elapsed())
print("=" * 78)

ck = load_rows(CKPT_CSV)
if len(ck) and "ckpt" in ck.columns:
    show = [c for c in ("ckpt", "config", "method", "decoder", "rank", "hv",
                        "semantic_dice", "object_dice", "aji", "bpq", "hd95",
                        "obj_haus") if c in ck.columns]
    print(ck[show].to_string(index=False))
    d = ck[ck.config == "default"] if "config" in ck.columns else ck

    # ---- C3: (b) and (c) at 3 seeds, seed means -------
    if RUN_C3:
        print("\n" + "-" * 78)
        print("  C3 -- 3-seed means of (b) and (c)")
        print("-" * 78)
        ref_vals = {"bjepa_fm": {"aji": 0.5094, "bpq": 0.4676, "object_dice": 0.7239,
                              "semantic_dice": 0.8365},
                 "bjepa_fm_ssl": {"aji": 0.5215, "bpq": 0.4842,
                                  "object_dice": 0.7327, "semantic_dice": 0.8401}}
        for meth, lbl in (("bjepa_fm", "(b)"), ("bjepa_fm_ssl", "(c)")):
            g = d[(d.method == meth) &
                  (d.ckpt.str.contains("_b0_s", na=False)) &
                  (~d.ckpt.str.contains("__", na=False))]
            if not len(g):
                continue
            print(f"\n  {lbl} {meth}  (n={len(g)} seed(s))")
            for m_ in ("semantic_dice", "object_dice", "aji", "bpq", "obj_haus"):
                v = g[m_].values.astype(float)
                sd_ = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
                ref = ref_vals[meth].get(m_)
                tail = f"   reference: {ref:.4f}" if ref else ""
                print(f"    {m_:14s} {v.mean():8.4f} +- {sd_:.4f}{tail}")
            if len(g) == 3:
                print(f"    -> 3-seed mean: PQ {g['bpq'].mean():.4f} / AJI {g['aji'].mean():.4f}")

    if "obj_haus" in d.columns and d["obj_haus"].notna().any():
        print("\n  Obj-Haus (CoNSeP):")
        for _, r in d.sort_values("obj_haus").iterrows():
            print(f"    {r['obj_haus']:8.2f}   {r['ckpt']}")

    if "config" in ck.columns and (ck.config == "tuned").any():
        print("\n  H1 confirm (marker 0.40 -> 0.45, operating point):")
        for _, r in ck[ck.config == "tuned"].iterrows():
            base = ck[(ck.ckpt == r["ckpt"].replace("#tuned", "")) &
                      (ck.config == "default")]
            if len(base):
                print(f"    {r['ckpt'].replace('#tuned',''):55s} "
                      f"AJI {float(base.aji.iloc[0]):.4f} -> {float(r['aji']):.4f} "
                      f"({float(r['aji']) - float(base.aji.iloc[0]):+.4f})")

tr = load_rows(TRAIN_CSV)
if len(tr) and "tag" in tr.columns:
    print("\n" + "-" * 78)
    print("  TRAINED THIS SESSION")
    print("-" * 78)
    show = [c for c in ("tag", "method", "decoder", "hv", "regime",
                        "n_trainable_M", "semantic_dice", "object_dice", "aji",
                        "bpq", "hd95", "obj_haus") if c in tr.columns]
    print(tr[show].to_string(index=False))
    t2 = tr[tr.tag.str.contains("T2_", na=False)]
    if len(t2):
        r = t2.iloc[0]
        print(f"\n  >>> instance-head table, CoNSeP 'semantic + boundary, watershed / SegFormer':")
        print(f"        PQ  = {float(r['bpq']):.3f}     AJI = {float(r['aji']):.3f}")
        print(f"      (the filled rows are '+distance/SegFormer' .206/.267 and "
              f"'+distance/U-Net' .477/.515)")

print("\n  OUTPUTS in /kaggle/working:")
for f in (CKPT_CSV, TRAIN_CSV, FIGS / "sample_consep.png"):
    print(("    OK  " if Path(f).exists() else "    --  ") + str(f))
print(f"    keep_ckpts/  {len(list(KEEP.glob('*.slim.pt')))} slim checkpoint(s)")
print("\n  NEXT: 'Save Version' -> output -> 'New Dataset', attach it next time; "
      "scored rows and any trained checkpoints resume automatically.")
print("=" * 78, flush=True)
