# -*- coding: utf-8 -*-
# =============================================================================
#  B-JEPA  ---  pipeline checks and image-level nuclei runs  (Kaggle, resumable)
# =============================================================================
#  The engine folder is copied to /kaggle/working/code; the options below are
#  applied at run time to the jobs that ask for them ("fixed" pipeline).
#
#  JOBS  (edit JOB_ORDER in CELL 1; remove an entry to skip it)
#   C    CPU checks (~5-15 min):
#         C1  positive rate of the stage-0 boundary target on the real cache
#         C2  tau_e calibration on GlaS / CoNSeP / PanNuke images
#         C3  Sobel axis unit test of the distance-map gradient loss
#         C4  distance-map targets: per crop vs whole image, D4 equivariance
#         C5  label accounting (the validation carve is labelled)
#         C6  split overlap between the supervised and co-training arms
#         C7  co-training checkpoint metadata (only if attached)
#         C8  unit test of the calibrated stage-1 target
#   E1   CoNSeP post-processing tuned on validation images
#   E2   CoNSeP distance head off: identity vs D4 test-time augmentation
#   T5   supervised (b) on exactly the co-training splits
#   T3b  CoNSeP (b), image-level pipeline, seeds 0/1/2
#   T4b  PanNuke (b), image-level pipeline, folds in PANNUKE_FOLDS
#   T7   CoNSeP (d) K=16 seed 0, checkpoint with budget metadata
#   T1   stage-1 pretraining with a calibrated tau_e (resumable)
#   T2   GlaS (c) x 3 seeds                                       [needs T1]
#   T3c  CoNSeP (c), image-level pipeline, 3 seeds                 [needs T1]
#   T4c  PanNuke (c), image-level pipeline                         [needs T1]
#
#  IMAGE-LEVEL PIPELINE ("fixed" jobs)
#   * nuclei checkpoint selection on whole-image AJI of the validation images;
#   * distance-map targets computed on the whole image, then cropped and
#     D4-transformed;
#   * Sobel kernels of the gradient loss: d/dx on the x-map, d/dy on the y-map;
#   * stage-1 boundary target recomputed with a calibrated tau_e (25% positive).
#
#  KAGGLE SETUP
#   Accelerator: GPU T4 (or CPU for job C alone).   Internet: ON.
#   Secrets: HF_TOKEN (owkin/phikon-v2 and dakomura/tcga-ut).
#   Inputs: the engine folder (engine/ of this repository), the datasets, and
#   optionally the output of a previous run (recheck_out/, recheck_state/).
#   Run with "Save & Run All (Commit)".
# =============================================================================


# %% ==========================================================================
# CELL 0 -- environment, wall-clock budget
# =============================================================================
import os, sys, time, subprocess, json, glob, shutil, traceback, hashlib
from pathlib import Path

SESSION_T0 = time.time()
MAX_HOURS = float(os.environ.get("RECHECK_MAX_HOURS", "11.3"))
def elapsed():     return (time.time() - SESSION_T0) / 3600.0
def hours_left():  return MAX_HOURS - elapsed()
DEFERRED = []          # everything the wall-clock guard pushed to the next session
def budget_ok(need, what=""):
    if hours_left() >= need:
        return True
    DEFERRED.append((what, need))
    print(f"[budget] SKIP {what}: needs ~{need:.1f} h, {hours_left():.1f} h left "
          "-> commit, attach the output, re-run (it resumes).", flush=True)
    return False

INPUT_ROOT = os.environ.get("RECHECK_INPUT_ROOT", "/kaggle/input")
WORK = Path(os.environ.get("RECHECK_WORK", "/kaggle/working"))
LOCAL_CODE = os.environ.get("RECHECK_LOCAL_CODE", "")     # local self-test only
ON_KAGGLE = os.path.isdir("/kaggle/input") and not LOCAL_CODE

if ON_KAGGLE:
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers",
                    "timm", "huggingface_hub", "torchstain", "monai", "einops"],
                   check=False)
import numpy as np
import torch
HAVE_GPU = torch.cuda.is_available()
if HAVE_GPU:
    torch.backends.cudnn.benchmark = True
print("torch", torch.__version__, "| GPU:",
      torch.cuda.get_device_name(0) if HAVE_GPU else "NONE (only the C job runs)",
      flush=True)


# %% ==========================================================================
# CELL 1 -- configuration  (the ONLY block you normally edit)
# =============================================================================
RUN_VERSION = "r1"
JOB_ORDER = ["T6"]                     # CellVTA decoder cell, 6 runs
# CellVTA decoder cell with the calibrated adapter:
#   JOB_ORDER = ["T6"]  and  T6_DECODER = "cellvta"   (6 runs, ~8-10 h, GlaS only)
# everything: ["C", "E1", "E2", "T5", "T3b", "T7", "T1", "T2", "T3c", "T4b", "T4c"]
if os.environ.get("RECHECK_JOBS"):
    JOB_ORDER = [j.strip() for j in os.environ["RECHECK_JOBS"].split(",") if j.strip()]

SEEDS          = (0, 1, 2)
PANNUKE_FOLDS  = (2,)          # one fold per session
GLAS_EPOCHS    = 50            # the GlaS recipe
CONSEP_EPOCHS  = 50            # the CoNSeP recipe
PANNUKE_EPOCHS = 15            # the PanNuke recipe 

# T5 -- matched (b) on the semi splits.  0 = "all labels" (costs ~1.7 h/seed on GlaS)
T5_BUDGETS    = {"glas": (16, 8), "consep": (4,)}   # session 8: the cells still on stored (d)
T5_ALSO_SEMI  = True           # matched (b) rows are done and skip; only (d) trains
# (c) arms for T2/T3c/T4c: "c_new" = new calibrated-tau adapter (T1);
# add "c_old" to also run the ORIGINAL adapter through the same pipeline.
C_ARMS        = ("c_new",)
T6_DECODER    = "cellvta"      # decoder for job T6: "segformer" (done, session 7) | "cellvta"
T2_TRAIN_B_IF_NO_SLIMS = False # train GlaS (b) x3 here if the v2 slims are absent

# T1 -- stage-1 SSL
SSL_EPOCHS      = 30           # what the reference adapter was trained for
SSL_BATCH       = 32
TAU_TARGET_POS  = 0.25         # calibrate tau_e so ~25% of TISSUE tokens are boundary
TAU_OCC         = 0.10         # occupancy kept at the original 0.10
TAU_OVERRIDE    = None         # e.g. 0.45 to skip calibration
TAU_GRID        = tuple(np.round(np.arange(0.05, 1.501, 0.025), 3))
N_CAL_TILES     = 800
TILE_FETCH      = "stream"     # "stream" (first 25,002 TCGA-UT tiles only) | "full"
SSL_STOP_MARGIN_H = 0.35       # stop SSL (after a checkpoint) with this much time left

# E1 grid (CoNSeP H1)
E1_MARKERS = (0.35, 0.40, 0.45, 0.50)
E1_MINS    = (5, 10, 15, 20)

# Wall-clock estimates on a T4 (hours) used by budget_ok
EST = {"E1": 0.9, "E2": 0.3, "t5_glas": 0.8, "t5_consep": 0.9, "consep": 1.5,
       "pannuke": 3.8, "glas": 2.0, "t7": 1.6, "ssl_min": 1.0}

GLAS_OVERRIDE = ""             # pin dataset roots if auto-detection misfires
CONSEP_OVERRIDE = ""


# %% ==========================================================================
# CELL 2 -- HuggingFace token (Kaggle Secrets / env only; never paste it here)
# =============================================================================
tok = os.environ.get("HF_TOKEN", "")
if not tok and ON_KAGGLE:
    try:
        from kaggle_secrets import UserSecretsClient
        tok = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:
        print("no kaggle secret:", e)
NEEDS_GPU = [j for j in JOB_ORDER if j != "C"]
if tok:
    os.environ["HF_TOKEN"] = os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
    from huggingface_hub import login
    login(tok)
    print("HF ok", flush=True)
else:
    assert not (NEEDS_GPU and HAVE_GPU), (
        "HF_TOKEN required for the GPU jobs (Phikon-v2 + TCGA-UT). "
        "Add-ons > Secrets > HF_TOKEN, Internet ON.")
    print("[hf] no token -> CPU checks only", flush=True)


# %% ==========================================================================
# CELL 3 -- code dataset -> working copy, consep_support.py
# =============================================================================
def iglob(pattern):
    return sorted(glob.glob(os.path.join(INPUT_ROOT, "**", pattern), recursive=True))

ENGINE_MODULES = ("bjepa_locator.py", "phase2_bench.py", "seg_data.py", "seg_eval.py",
                  "config_seg.py", "semi_cotrain.py", "phase1_ssl.py", "progress.py",
                  "state_sync.py")

def _is_prev_output(path):
    """True for a path inside a PREVIOUS RUN of this notebook (whose committed
    /kaggle/working also contains a copy of code/).  Never use it as the engine."""
    p = path.replace("\\", "/")
    if "/recheck_out" in p or "/recheck_state" in p:
        return True
    d = Path(path if os.path.isdir(path) else os.path.dirname(path))
    for up in (d, *d.parents):
        if (up / "recheck_out").exists() or (up / "recheck_state").exists():
            return True
        if up.parent == up or str(up) == INPUT_ROOT:
            break
    return False

SRC = LOCAL_CODE or None
if not SRC:
    # Score every candidate: prefer the folder with the most engine modules AND a
    # bundled B-JEPA/ package.  Folder NAMES are never used (a dataset called
    # "...(LATEST)/B-JEPA_ENGINE_PANNUKE" and a plain one both work).
    cands = []
    for p in iglob("phase2_bench.py"):
        d = os.path.dirname(p)
        if _is_prev_output(d):
            continue
        n_mod = sum(os.path.exists(os.path.join(d, m)) for m in ENGINE_MODULES)
        has_pkg = os.path.exists(os.path.join(d, "B-JEPA", "bjepa", "config.py"))
        if n_mod >= 5 and os.path.exists(os.path.join(d, "bjepa_locator.py")):
            cands.append((has_pkg, n_mod, -len(d), d))
    cands.sort(reverse=True)
    if cands:
        SRC = cands[0][3]
        if len(cands) > 1:
            print(f"[code] {len(cands)} engine-shaped folders found; using the most "
                  f"complete one:", flush=True)
            for h, n, _, d in cands:
                print(f"         modules={n}/{len(ENGINE_MODULES)} pkg={bool(h)}  {d}")
assert SRC, ("code dataset not attached: need a folder holding bjepa_locator.py + "
             "phase2_bench.py + B-JEPA/ (= B-JEPA_ENGINE_PANNUKE)")
CODE = str(WORK / "code")
if os.path.exists(CODE):
    shutil.rmtree(CODE)
shutil.copytree(SRC, CODE, ignore=shutil.ignore_patterns(
    "bjepa_state", "__pycache__", ".git", "notebooks", "*.ipynb"))

# Engine modules that live OUTSIDE the engine folder (e.g. semi_cotrain.py sitting
# at the dataset root next to it) are pulled in here, so the working copy is whole.
added = []
for m in ENGINE_MODULES:
    if os.path.exists(os.path.join(CODE, m)):
        continue
    hits = [p for p in iglob(m) if not _is_prev_output(p)]
    # nearest first: same dataset as SRC, then shortest path
    hits.sort(key=lambda p: (os.path.commonprefix([p, SRC]) != os.path.dirname(SRC),
                             len(p)))
    if hits:
        shutil.copy(hits[0], os.path.join(CODE, m))
        added.append((m, hits[0]))
os.environ["BJEPA_REPO"] = os.path.join(CODE, "B-JEPA")
sys.path.insert(0, CODE)
os.chdir(CODE)
assert os.path.exists(os.path.join(CODE, "B-JEPA", "bjepa", "config.py")), \
    f"the bundled B-JEPA/bjepa package is missing from {SRC}"
missing = [m for m in ENGINE_MODULES if not os.path.exists(os.path.join(CODE, m))]
assert not missing, f"engine modules not found anywhere in the input: {missing}"
print("code:", SRC, "->", CODE, flush=True)
for m, p in added:
    print(f"[code]   pulled in {m} from {p}", flush=True)

# Verbatim from kaggle_consep_final.py.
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
'''
import py_compile
Path(CODE, "consep_support.py").write_text(CONSEP_SUPPORT, encoding="utf-8")
py_compile.compile(str(Path(CODE, "consep_support.py")), doraise=True)


# %% ==========================================================================
# CELL 4 -- locate inputs, output dirs, stage-1 isolation, restore previous run
# =============================================================================
def _not_ours(p):
    return "recheck_state" not in p and "recheck_out" not in p

# ---- datasets, by CONTENT (never by folder name) ---------------------------
_ANNO_EXT = (".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg")
GLAS = GLAS_OVERRIDE
if not GLAS:
    sub = {}
    for a in iglob("*_anno.*"):
        if os.path.splitext(a)[1].lower() not in _ANNO_EXT:
            continue
        d = os.path.dirname(a)
        while len(d) > len(INPUT_ROOT):
            sub[d] = sub.get(d, 0) + 1
            d = os.path.dirname(d)
    ok = [d for d, c in sub.items() if c >= 160]
    GLAS = max(ok, key=lambda d: d.count(os.sep)) if ok else ""
HAVE_GLAS = bool(GLAS)
if HAVE_GLAS:
    os.environ["BJEPA_GLAS_ROOT"] = GLAS

CONSEP = CONSEP_OVERRIDE
if not CONSEP:
    cands = []
    for d in iglob("Train/Images"):
        root = os.path.dirname(os.path.dirname(d))
        if os.path.isdir(os.path.join(root, "Test", "Images")):
            cands.append((root, len(glob.glob(root + "/Train/Images/*")),
                          len(glob.glob(root + "/Test/Images/*"))))
    exact = [c for c in cands if c[1] == 27 and c[2] == 14]
    CONSEP = (exact or cands)[0][0] if cands else ""
HAVE_CONSEP = bool(CONSEP)
if HAVE_CONSEP:
    os.environ["BJEPA_CONSEP_ROOT"] = CONSEP

_pn = [p for p in iglob("images.npy") if _not_ours(p)]
HAVE_PANNUKE = len(_pn) >= 3
print(f"GlaS   : {GLAS or 'NOT ATTACHED'}\nCoNSeP : {CONSEP or 'NOT ATTACHED'}\n"
      f"PanNuke: {len(_pn)} images.npy {'(OK)' if HAVE_PANNUKE else '(need 3 folds)'}",
      flush=True)

# ---- the ORIGINAL stage-0 cache + adapter (read-only) -----------------------
_cm = [p for p in iglob("stage0_cache/cache_meta.json") if _not_ours(p)]
OLD_CACHE = Path(_cm[0]).parent if _cm else None
_oa = [p for p in iglob("stage1_ssl/adapted_phikon.pt") if _not_ours(p)]
_oa.sort(key=lambda p: (not p.startswith(SRC), p))     # prefer the engine's own
OLD_ADAPTER = _oa[0] if _oa else None
HAVE_EMB = bool(OLD_CACHE and (OLD_CACHE / "phikon_emb.fp16.memmap").exists())
print(f"old stage0 cache : {OLD_CACHE or 'NOT FOUND'} "
      f"(phikon_emb {'present' if HAVE_EMB else 'MISSING -> T1 impossible'})")
print(f"old adapter      : {OLD_ADAPTER or 'NOT FOUND'}", flush=True)

def find_input(name):
    hits = [p for p in iglob(name) if _not_ours(p)]
    return hits[0] if hits else None

# ---- outputs ----------------------------------------------------------------
OUT = WORK / "recheck_out";    OUT.mkdir(parents=True, exist_ok=True)
SLIMS = OUT / "slims";         SLIMS.mkdir(parents=True, exist_ok=True)
STATE = WORK / "recheck_state"
for d in ("stage1_ssl", "stage2", "tcga_tiles"):
    (STATE / d).mkdir(parents=True, exist_ok=True)

# Stage-1 isolation: a FRESH state root, and an input-state "shim" that exposes
# ONLY the old stage-0 cache.  So phase1_ssl can never resume from / silently
# reuse the old stage1_ssl/latest_fm.ckpt or adapted_phikon.pt.
SHIM = Path("/tmp/recheck_shim") if ON_KAGGLE else WORK / "_shim"
if SHIM.exists():
    shutil.rmtree(SHIM)
SHIM.mkdir(parents=True)
if OLD_CACHE:
    try:
        os.symlink(str(OLD_CACHE), str(SHIM / "stage0_cache"),
                   target_is_directory=True)
    except OSError:
        pass                                        # local Windows: C1 reads OLD_CACHE directly
os.environ["BJEPA_STATE_ROOT"] = str(STATE)
os.environ["BJEPA_INPUT_STATE"] = str(SHIM)
os.environ["BJEPA_RESTORE_CACHE"] = "0"

# ---- restore a previous run of THIS notebook --------------------------------
# Several previous outputs may be attached at once: take the NEWEST first, so a
# later version's rows/checkpoints win over an older one's.
def _newest_first(name):
    ds = glob.glob(os.path.join(INPUT_ROOT, "**", name), recursive=True)
    def _mt(d):
        return max([f.stat().st_mtime for f in Path(d).rglob("*") if f.is_file()],
                   default=0)
    return sorted(ds, key=_mt, reverse=True)

restored = 0
_prev_outs = _newest_first("recheck_out")
if len(_prev_outs) > 1:
    print(f"[resume] {len(_prev_outs)} previous outputs attached; newest first:")
    for d in _prev_outs:
        print("          ", d)
for prev in _prev_outs:
    for f in Path(prev).rglob("*"):
        if f.is_file():
            dst = OUT / f.relative_to(prev)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, dst); restored += 1
_prev_states = _newest_first("recheck_state")
# ONE global decision: if ANY attached output says stage 1 finished, skip the big
# stage-1 leftovers everywhere (tiles ~3.8 GB, latest/best_fm ~2.5 GB) -- an older
# output must not drag them back in.
_ssl_done = False
for prev in _prev_states:
    _pm = Path(prev, "stage1_ssl", "recheck_ssl_meta.json")
    if _pm.exists():
        try:
            _ssl_done |= bool(json.loads(_pm.read_text()).get("done", False))
        except Exception:
            pass
for prev in _prev_states:
    for sub_ in ("stage1_ssl", "stage2", "tcga_tiles"):
        if _ssl_done and sub_ == "tcga_tiles":
            continue                     # 3.8 GB only needed while stage 1 is running
        for f in Path(prev, sub_).glob("*"):
            if _ssl_done and f.suffix == ".ckpt" and sub_ == "stage1_ssl":
                continue                 # finished: keep only the adapter + meta
            dst = STATE / sub_ / f.name
            if f.is_file() and not dst.exists():
                shutil.copy(f, dst); restored += 1
print(f"[resume] restored {restored} file(s) from a previous run", flush=True)

# ---- provenance: exactly which attached dataset every input came from -------
def _ds_of(p):
    """The attached-dataset name a path belongs to (the first path element under
    the input root), so nothing is ambiguous in the log."""
    if not p:
        return "-"
    rel = os.path.relpath(str(p), INPUT_ROOT)
    return rel.split(os.sep)[0] if not rel.startswith("..") else str(p)

_prov = [("engine code", SRC), ("bjepa package", os.path.join(SRC, "B-JEPA")),
         ("stage0 cache", OLD_CACHE), ("old adapter", OLD_ADAPTER),
         ("GlaS", GLAS), ("CoNSeP", CONSEP), ("PanNuke fold 1", _pn[0] if _pn else None),
         ("previous output", _prev_outs[0] if _prev_outs else None)]
print("\n[inputs] what came from where")
for what, p in _prov:
    print(f"    {what:16s} {_ds_of(p) if p else 'NOT ATTACHED':45s} {p or ''}")
for m, p in added:
    print(f"    {('+ ' + m):16s} {_ds_of(p):45s} {p}")
print(flush=True)

TRAIN_CSV = OUT / f"train_rows_{RUN_VERSION}.csv"
E1_CSV = OUT / f"E1_consep_h1_grid_{RUN_VERSION}.csv"
E2_CSV = OUT / f"E2_hvoff_tta_{RUN_VERSION}.csv"
SSL_META = STATE / "stage1_ssl" / "recheck_ssl_meta.json"
SUMMARY = {}

# What carried over, so a resume is visible at a glance rather than inferred.
def _nrows(p):
    try:
        with open(p, encoding="utf-8") as fh:
            return max(0, sum(1 for _ in fh) - 1)
    except OSError:
        return 0
_done_n = _nrows(TRAIN_CSV)
print(f"[resume] carried over: {_done_n} trained/scored row(s), {_nrows(E1_CSV)} E1 grid "
      f"row(s), {_nrows(E2_CSV)} E2 row(s), "
      f"{len(list(SLIMS.glob('*.slim.pt')))} slim checkpoint(s)")
if _done_n:
    print("[resume]   those jobs will SKIP; only unfinished ones run.")
_ssl_state = ("done" if (SSL_META.exists()
                         and json.loads(SSL_META.read_text()).get("done"))
              else "resumable checkpoint" if (STATE / "stage1_ssl" / "latest_fm.ckpt").exists()
              else "not started")
print(f"[resume]   stage 1 (T1): {_ssl_state}", flush=True)


# %% ==========================================================================
# CELL 5 -- locked env, imports, fast-metric self-test
# =============================================================================
BASE_ENV = {
    "BJEPA_METHODS": "bjepa_fm", "BJEPA_REGIMES": "dora", "BJEPA_DECODER": "unet",
    "BJEPA_FT_BATCH": "8", "BJEPA_TTA": "full", "BJEPA_STAIN_AUG": "randstainna",
    "BJEPA_ENHANCED_LOSS": "1", "BJEPA_TVERSKY_PPO": "0", "BJEPA_USE_HV": "1",
    "BJEPA_HV_MARKER_THR": "0.40", "BJEPA_HV_MIN": "10", "BJEPA_MU_SWEEP": "0.3",
    "BJEPA_MASK_SCHEDULE": "cosine", "BJEPA_REGISTER_TOKENS": "4",
    "BJEPA_RESTORE_CACHE": "0", "PANNUKE_MAX_TRAIN": "0", "PANNUKE_MAX_TEST": "0",
    # stage 1 (read by phase1_ssl at call time)
    "BJEPA_SSL_BACKBONE": "phikon", "BJEPA_FORCE_SSL": "1",
    "BJEPA_FM_SSL_EPOCHS": str(SSL_EPOCHS), "BJEPA_FM_SSL_BATCH": str(SSL_BATCH),
}
for k, v in BASE_ENV.items():
    os.environ[k] = v

import pandas as pd
import cv2
import torch.nn.functional as F

import config_seg, seg_data, seg_eval, phase2_bench, consep_support
import semi_cotrain
from config_seg import scfg
from bjepa.config import cfg, N_TOKENS, TEACHER_DIM
from bjepa.models.segmodel import default_arch
from bjepa.hv import hv_to_instances
from bjepa.runtime import DEVICE
from bjepa.seeding import seed_everything
from bjepa.stain import reset_normalizer, get_normalizer
from bjepa.boundary_gt import h_edge_target
from bjepa.trc import trc_mask, tissue_fraction
from bjepa import metrics as M
import bjepa.hv as HV
import bjepa.bench as BENCH
import bjepa.data as BD

assert str(cfg.state_root) == str(STATE), (cfg.state_root, STATE)
assert str(cfg.input_state) == str(SHIM), (cfg.input_state, SHIM)

_ORIG_M = {k: getattr(M, k) for k in ("remap_label", "_pairwise", "object_dice", "hd95")}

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
    return dict(aji=M.get_fast_aji(gt, pr), pq=pq["pq"], obj=M.object_dice(gt, pr),
                hd95=M.hd95(pr > 0, gt > 0))

_worst = 0.0
for _h, _n, _s in ((256, 30, 1), (600, 200, 3)):
    _gt, _pr = _blobs(_h, _h, _n, 10, _s), _blobs(_h, _h, _n + 5, 10, _s + 100)
    for _k, _v in _ORIG_M.items():
        setattr(M, _k, _v)
    _a = _score(_gt, _pr)
    consep_support.install_fast_metrics()
    _b = _score(_gt, _pr)
    _worst = max(_worst, max(abs(_a[k] - _b[k]) for k in _a))
assert _worst < 1e-6, f"fast metrics differ from stock ones ({_worst:.2e})"
print(f"[selftest] fast metrics == stock (max diff {_worst:.1e})", flush=True)
consep_support.install()
config_seg.apply_ssl_overrides(cfg)
cfg.save_every_sec = 900
cfg.lora_rank, cfg.lora_alpha = 8, 16.0


# %% ==========================================================================
# CELL 6 -- the runtime patches (#2, #8, #9, #10) and the pipeline switch
# =============================================================================
# ---- #9: MSGE Sobel kernels ---------------------------------------------------
# bjepa.hv._sobel_kernels builds hh,vv = meshgrid(r, r, indexing="ij"): hh varies
# along ROWS (y) and vv along COLUMNS (x).  kh = hh/denom is then applied to the
# x-map (channel 0) -> it differentiates the x-map along y.  Fix = swap.
_ORIG_SOBEL = HV._sobel_kernels

def _sobel_fixed(size, device, dtype):
    kh, kv = _ORIG_SOBEL(size, device, dtype)
    return kv, kh

# ---- #8: HV targets from the FULL image, cropped + D4-transformed ------------
# np.rot90(k=1): new[i, j] = old[j, W-1-i]  =>  x' = y, y' = W-1-x
#   => new x-map =  rot(old y-map), new y-map = -rot(old x-map)
# np.fliplr:     x' = W-1-x          =>  new x-map = -flip(x-map), y-map = flip(y-map)
def hv_rot90(hv, k):
    for _ in range(k % 4):
        hv = np.stack([np.rot90(hv[1]), -np.rot90(hv[0])])
    return hv

def hv_fliplr(hv):
    return np.stack([-np.fliplr(hv[0]), np.fliplr(hv[1])])

_ORIG_TSD_INIT = seg_data.TiledSegDataset.__init__
_ORIG_TSD_GETITEM = seg_data.TiledSegDataset.__getitem__
PIPE = {"fixed": False}

def _tsd_init(self, *a, **k):
    _ORIG_TSD_INIT(self, *a, **k)
    self._hvs = ([HV.hv_targets(m) for m in self._insts]
                 if (PIPE["fixed"] and self.with_hv) else None)

def _tsd_getitem(self, k):
    hvs = getattr(self, "_hvs", None)
    if hvs is None:
        return _ORIG_TSD_GETITEM(self, k)
    ii, y, x = self._index[k]
    t = self.tile
    img = self._imgs[ii][y:y + t, x:x + t]
    inst = self._insts[ii][y:y + t, x:x + t]
    hv = hvs[ii][:, y:y + t, x:x + t]
    if self.train and scfg.augment:
        if scfg.aug_d4:                       # same RNG draws, same order as _aug_d4
            kk = np.random.randint(0, 4)
            if kk:
                img, inst, hv = np.rot90(img, kk), np.rot90(inst, kk), hv_rot90(hv, kk)
            if np.random.rand() < 0.5:
                img, inst, hv = np.fliplr(img), np.fliplr(inst), hv_fliplr(hv)
        img = np.ascontiguousarray(img)
        inst = np.ascontiguousarray(inst)
        if scfg.stain_aug_mode != "none" and scfg.stain_aug_p > 0 \
                and np.random.rand() < scfg.stain_aug_p:
            if scfg.stain_aug_mode == "randstainna":
                img = np.ascontiguousarray(
                    seg_data.rand_stain_na(img, sigma=scfg.stain_aug_sigma))
            else:
                img = np.ascontiguousarray(
                    self.norm.stain_jitter(img, sigma=scfg.stain_aug_sigma))
    img = np.ascontiguousarray(img)
    inst = np.ascontiguousarray(inst)
    return {"img": seg_data.to_student_tensor(img),
            "sem": torch.from_numpy(seg_data.semantic_gt(inst))[None],
            "bnd": torch.from_numpy(seg_data.make_boundary_gt(inst))[None],
            "inst": torch.from_numpy(inst.astype(np.int32)),
            "hv": torch.from_numpy(np.ascontiguousarray(hv, dtype=np.float32))}

seg_data.TiledSegDataset.__init__ = _tsd_init
seg_data.TiledSegDataset.__getitem__ = _tsd_getitem

def set_pipeline(fixed):
    """fixed=True -> #8 + #9 on (and #2 via select='aji_full').  False = the
    exact original pipeline (datasets built while False never get _hvs)."""
    PIPE["fixed"] = bool(fixed)
    HV._sobel_kernels = _sobel_fixed if fixed else _ORIG_SOBEL

# ---- #2: full-image HV-watershed AJI validation ------------------------------
_ORIG_EVAL = BENCH.evaluate

@torch.no_grad()
def full_image_validate(model, full, dataset):
    model.eval()
    win = seg_eval._make_window(scfg.tile)
    pp = scfg.post_params(dataset)
    use_hv = getattr(model, "hv_head", None) is not None
    r = {"aji": [], "bpq": [], "dice": []}
    for u8, gt in full:
        if use_hv:
            sem, _b, hv = seg_eval._predict_single(model, u8, win, want_hv=True)
            inst = hv_to_instances(sem, np.transpose(hv, (2, 0, 1)),
                                   sem_thr=pp["sem_thr"], min_size=scfg.hv_min_size,
                                   grad_ksize=scfg.hv_grad_ksize,
                                   marker_thr=scfg.hv_marker_thr)
        else:
            from bjepa.postprocess import to_instances
            sem, bnd = seg_eval._predict_single(model, u8, win)
            q = {k: v for k, v in pp.items() if k not in ("fill_hole_max", "speck_min")}
            inst = to_instances(sem, bnd, **q)
        sb = seg_eval._morph_clean(sem > pp["sem_thr"], pp.get("fill_hole_max", 0),
                                   pp.get("speck_min", 0))
        r["aji"].append(M.get_fast_aji(gt, inst))
        r["bpq"].append(M.get_fast_pq(gt, inst)["pq"])
        r["dice"].append(M.pixel_scores(sb, gt > 0)["dice"])
    out = {k: float(np.nanmean(v)) for k, v in r.items()}
    out["object_dice"] = float("nan")
    return out

def _evaluate_router(model, loader, kind, tta=False):
    full = getattr(loader, "_full_val", None)
    if full is None:
        return _ORIG_EVAL(model, loader, kind, tta=tta)
    return full_image_validate(model, full, loader._full_dataset)

BENCH.evaluate = _evaluate_router            # routes ONLY loaders tagged _full_val

# ---- #10: stage-1 target recomputed with a new tau ---------------------------
_ORIG_SSL_GETITEM = BD.SSLDataset.__getitem__
SSL_TAU = {"tau": None, "occ": None}

def _ssl_getitem(self, i):
    if SSL_TAU["tau"] is None:
        return _ORIG_SSL_GETITEM(self, i)
    self._ensure_memmaps()
    row = self.index.iloc[i]
    cache_row, src_idx = int(row["cache_row"]), int(row["src_index"])
    raw = self.src.get(src_idx)
    norm_u8, H = self.norm.normalize(raw)          # identical to the Stage-0 H
    img = BD.to_student_tensor(norm_u8)
    if self.use_jitter:
        img_jit = BD.to_student_tensor(
            self.norm.stain_jitter(norm_u8, sigma=cfg.stain_jitter_sigma))
    else:
        img_jit = img
    target = torch.from_numpy(np.asarray(self._emb[cache_row]).astype(np.float32))
    bh = torch.from_numpy(h_edge_target(H, tau=SSL_TAU["tau"],
                                        occupancy=SSL_TAU["occ"])
                          .reshape(-1).astype(np.float32))
    trc = torch.from_numpy(np.asarray(self._trc[cache_row]).astype(np.float32))
    return {"img": img, "img_jit": img_jit, "target": target, "bh": bh, "trc": trc}

BD.SSLDataset.__getitem__ = _ssl_getitem
FIX_OK = True        # set False by C3/C4 if a fix fails its own test
print("[patches] #2 router, #8 HV dataset, #9 sobel switch, #10 SSL target installed "
      "(all OFF until a job turns them on)", flush=True)


# %% ==========================================================================
# CELL 7 -- shared helpers
# =============================================================================
def load_rows(p):
    return pd.read_csv(p) if Path(p).exists() else pd.DataFrame()

def append_row(p, row):
    pd.concat([load_rows(p), pd.DataFrame([row])], ignore_index=True).to_csv(p, index=False)

def done_tags(p):
    d = load_rows(p)
    return set(d["tag"].astype(str)) if len(d) and "tag" in d.columns else set()

def save_json(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, default=float), encoding="utf-8")

_DATA = {}
def data(dataset):
    """(train_all, val_or_None, test) -- loaded once."""
    if dataset not in _DATA:
        if dataset == "pannuke":
            folds = [f for f in seg_data.get_pannuke_folds(3, 0) if f]
            assert len(folds) >= 3, "PanNuke needs 3 real .npy folds"
            _DATA[dataset] = folds
        else:
            tr, te = seg_data.get_samples(dataset)
            _DATA[dataset] = (tr, None, te)
            if dataset == "consep":
                assert (len(tr), len(te)) == (27, 14), (len(tr), len(te))
            if dataset == "glas":
                assert len(tr) == 85 and len(te) == 80, (len(tr), len(te))
    return _DATA[dataset]

def rotation(k):
    f = data("pannuke")
    return f[k % 3], f[(k + 1) % 3], f[(k + 2) % 3]

def prime_stain(dataset, fold=0):
    """Engine ordering: the Macenko reference = first image of the (seed-0 carved)
    TRAIN split; PanNuke = the fold's train image 0.  Re-primed before every job."""
    reset_normalizer()
    if dataset == "pannuke":
        first = rotation(fold)[0][0]
    else:
        first = phase2_bench._split_train_val(data(dataset)[0], 0)[0][0]
    ref, _ = first.load()
    get_normalizer(reference_uint8=ref)
    assert get_normalizer().fitted, "Macenko normalizer failed to fit"

def build(method, hv, adapter=None, regime="dora", decoder="unet"):
    os.environ["BJEPA_DECODER"] = decoder
    arch = default_arch()
    fm = {"adapter": adapter} if adapter is not None else None
    return phase2_bench.build_model(method, regime, arch, None, None, fm_adapter=fm,
                                    enable_hv=bool(hv)).to(DEVICE)

def slim_state(model):
    tk = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items()
            if (k in tk) or (not k.startswith(("encoder.", "teacher.")))}

def load_slim(model, path):
    pay = torch.load(path, map_location="cpu", weights_only=False)
    sd = pay
    if isinstance(pay, dict):
        for k in ("slim", "model", "state_dict"):
            if k in pay and isinstance(pay[k], dict):
                sd = pay[k]
                break
    pay = pay if isinstance(pay, dict) else {}
    r = model.load_state_dict(sd, strict=False)
    assert not r.unexpected_keys, r.unexpected_keys[:5]
    miss = sorted({n for n, p in model.named_parameters() if p.requires_grad} - set(sd))
    assert not miss, f"{os.path.basename(str(path))}: missing trainable {miss[:3]}"
    return pay

def adapter_payload(which):
    if which == "c_old":
        p = OLD_ADAPTER
    else:
        meta = json.loads(SSL_META.read_text()) if SSL_META.exists() else {}
        p = STATE / "stage1_ssl" / "adapted_phikon.pt"
        if not (meta.get("done") and p.exists()):
            return None
    if not p:
        return None
    return torch.load(p, map_location="cpu", weights_only=False)

def full_list(samples):
    ds = seg_data.FullImageDataset(samples)
    return [(ds[i]["img_u8"].numpy().astype(np.uint8),
             ds[i]["inst"].numpy().astype(np.int32)) for i in range(len(ds))]

def score_test(model, dataset, test_samples, tta):
    ld = phase2_bench._loader(seg_data.FullImageDataset(test_samples), 1, False)
    return seg_eval.evaluate_native(model, ld, dataset, verbose=False, tta=tta)

def metric_row(tm, extra):
    row = dict(extra)
    for k in ("dice", "object_dice", "object_f1", "aji", "bpq", "dq", "sq", "hd95",
              "n_pred", "n_gt"):
        row[k] = float(tm[k])
    for k in ("aji", "bpq"):
        row[f"per_image_{k}"] = json.dumps([float(x) for x in tm["_per_image"][k]])
    return row

def free():
    """Call AFTER `del model` at the call site (a helper cannot drop the caller's
    reference)."""
    import gc
    gc.collect()
    if HAVE_GPU:
        torch.cuda.empty_cache()


# %% ==========================================================================
# CELL 8 -- the generic train-and-score job
# =============================================================================
def train_job(tag, dataset, arm, seed, epochs, select, enh, fixed, split,
              trainer="phase2", lam=0.0, est=1.5, save_meta=None, decoder="unet"):
    """arm: 'b' | 'c_new' | 'c_old' | 'd'.   split: ('carve',) | ('fold', k) |
    ('semi', K).   select: 'dice' | 'object_dice' | 'aji_full' (#2 fix)."""
    tag = f"{tag}_{RUN_VERSION}"
    if tag in done_tags(TRAIN_CSV):
        print(f"[job] skip {tag} (done)", flush=True)
        return None
    if fixed and not FIX_OK:
        print(f"[job] SKIP {tag}: a fix failed its self-test (see C3/C4)", flush=True)
        return None
    adapter = None
    if arm in ("c_new", "c_old"):
        pay = adapter_payload(arm)
        if pay is None:
            print(f"[job] SKIP {tag}: {arm} adapter not available "
                  f"({'run T1 to completion first' if arm == 'c_new' else 'no old adapter'})",
                  flush=True)
            return None
        adapter = pay["adapter"]
    kind = scfg.kind(dataset)
    use_hv = bool(scfg.use_hv and kind == "nuclei")
    method = "bjepa_fm_ssl" if arm.startswith("c_") else "bjepa_fm"
    set_pipeline(fixed)
    scfg.use_enhanced_loss = bool(enh)
    try:
        # ---- splits (mirrors _run_combo / run_semi / kaggle_pannuke_final) -----
        if split[0] == "fold":
            prime_stain("pannuke", split[1])
            tr_s, val_s, te_s = rotation(split[1])
            seed_everything(seed)
            if scfg.val_max and len(val_s) > scfg.val_max:
                ridx = np.random.RandomState(7).permutation(len(val_s))[:scfg.val_max]
                val_s = [val_s[i] for i in sorted(ridx)]
            val_seed, unlab = seed + 100, []
        elif split[0] == "carve":
            prime_stain(dataset)
            tr_all, _, te_s = data(dataset)
            seed_everything(seed)
            tr_s, val_s = phase2_bench._split_train_val(tr_all, seed)
            if scfg.val_max and len(val_s) > scfg.val_max:
                ridx = np.random.RandomState(seed + 7).permutation(len(val_s))[:scfg.val_max]
                val_s = [val_s[i] for i in sorted(ridx)]
            val_seed, unlab = seed + 100, []
        else:                                         # ('semi', K): run_semi's split
            prime_stain(dataset)
            tr_all, _, te_s = data(dataset)
            pool, val_s = phase2_bench._split_train_val(tr_all, 0)
            if scfg.val_max and len(val_s) > scfg.val_max:
                ridx = np.random.RandomState(7).permutation(len(val_s))[:scfg.val_max]
                val_s = [val_s[i] for i in sorted(ridx)]
            val_seed = 100
            seed_everything(seed)
            perm = np.random.RandomState(seed).permutation(len(pool))
            K = int(split[1]) if split[1] and split[1] > 0 else len(pool)
            tr_s = [pool[i] for i in perm[:K]]
            unlab = [pool[i] for i in perm[K:]]
        val_ds = seg_data.TiledSegDataset(val_s, train=False, seed=val_seed)
        train_ds = seg_data.TiledSegDataset(tr_s, train=True, label_budget=0, seed=seed,
                                            with_hv=use_hv)
        val_ld = phase2_bench._loader(val_ds, scfg.ft_batch, False)
        ul_ld = None
        if arm == "d" and unlab:
            ul_ld = phase2_bench._loader(seg_data.TiledSegDataset(
                unlab, train=True, seed=seed + 1, with_hv=False), scfg.ft_batch, True)
        train_ld = phase2_bench._loader(train_ds, scfg.ft_batch, True)
        sel = select
        if select == "aji_full":
            val_ld._full_val = full_list(val_s)
            val_ld._full_dataset = dataset
            sel = "aji"
        if fixed and use_hv:
            assert train_ds._hvs is not None, "#8 patch did not engage"
        model = build(method, use_hv, adapter, decoder=decoder)
        slim = SLIMS / f"{tag}.slim.pt"
        print(f"\n[job] {tag}: {dataset} arm={arm} seed={seed} split={split} "
              f"lab={len(tr_s)} val={len(val_s)} unlab={len(unlab)} test={len(te_s)} "
              f"ep={epochs} select={select} enh={enh} fixed={fixed} hv={use_hv} "
              f"trainer={trainer} lam={lam}", flush=True)
        best = float("nan")
        if slim.exists():
            best = float(load_slim(model, slim).get("best_val", float("nan")))
            print(f"[job]   restored {slim.name} (no retrain)", flush=True)
        else:
            if not budget_ok(est, tag):
                del model
                free()
                return None
            t0 = time.time()
            if trainer == "semi":
                model, best = semi_cotrain.train_semi(
                    model, train_ld, ul_ld, val_ld, regime="dora", kind=kind,
                    epochs=epochs, lambda_cons=lam, ema_decay=0.99, noise_std=0.1,
                    select_metric=sel, verbose_tag=tag)
            else:
                ck = str(STATE / "stage2" / f"{tag}.latest.ckpt")
                bst = str(STATE / "stage2" / f"{tag}.best.ckpt")
                best = phase2_bench._train(
                    model, train_ld, val_ld, regime="dora", kind=kind, dataset=dataset,
                    epochs=epochs, select_metric=sel, verbose_tag=tag,
                    ckpt_path=ck, best_path=bst)
                for p in (ck, bst):
                    if os.path.exists(p):
                        os.remove(p)
            meta = {"slim": slim_state(model), "tag": tag, "best_val": float(best),
                    "decoder": decoder,
                    "dataset": dataset, "arm": arm, "seed": seed, "split": list(split),
                    "lambda": lam, "select": select, "enh": enh, "fixed": fixed}
            meta.update(save_meta or {})
            torch.save(meta, slim)
            print(f"[job]   trained {(time.time() - t0) / 60:.1f} min, best val "
                  f"{sel}={best:.4f}", flush=True)
        tm = score_test(model, dataset, te_s, scfg.tta_ops())
        row = metric_row(tm, {
            "tag": tag, "dataset": dataset, "arm": arm, "seed": seed,
            "split": "/".join(map(str, split)), "trainer": trainer, "lambda": lam,
            "select": select, "enh": enh, "fixed": fixed, "hv": use_hv,
            "epochs": epochs, "decoder": decoder,
            "n_lab_train": len(tr_s), "n_val": len(val_s),
            "n_unlab": len(unlab), "n_test": len(te_s), "best_val": best})
        append_row(TRAIN_CSV, row)
        print(f"[job]   {tag}: aji={row['aji']:.4f} bpq={row['bpq']:.4f} "
              f"obj={row['object_dice']:.4f} dice={row['dice']:.4f}", flush=True)
        del model
        free()
        return row
    finally:
        set_pipeline(False)


# %% ==========================================================================
# CELL 9 -- JOB C : CPU-only checks
# =============================================================================
def _grad_mag(H):
    H = H.astype(np.float32)
    if H.shape != (224, 224):
        H = cv2.resize(H, (224, 224), interpolation=cv2.INTER_LINEAR)
    gx = cv2.Sobel(H, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(H, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)

def _pos_rates(grad, tissue, taus, occs):
    """Fraction of TISSUE tokens that h_edge_target marks positive, per (tau, occ).
    Same maths as bjepa.boundary_gt.h_edge_target (asserted in C8)."""
    out = {}
    for t in taus:
        pooled = cv2.resize((grad >= t).astype(np.float32), (14, 14),
                            interpolation=cv2.INTER_AREA).reshape(-1)
        for o in occs:
            pos = pooled >= o
            out[(float(t), float(o))] = (int(pos[tissue].sum()), int(tissue.sum()))
    return out

def c1_cache_saturation():
    if OLD_CACHE is None:
        print("[C1] old stage0_cache not attached -> skip"); return
    n = json.loads((OLD_CACHE / "cache_meta.json").read_text())["n_cached"]
    bh = np.memmap(OLD_CACHE / "h_edge.u8.memmap", np.uint8, "r", shape=(n, N_TOKENS))
    tr = np.memmap(OLD_CACHE / "trc_mask.u8.memmap", np.uint8, "r", shape=(n, N_TOKENS))
    res = {"n_tiles": n, "pos_all_tokens": float(bh.mean()),
           "pos_tissue_tokens": float(bh[tr > 0].mean()),
           "tissue_token_frac": float((tr > 0).mean()),
           "all_ones_tiles": float((bh.min(1) == 1).mean()),
           "tau_e": cfg.h_edge_tau, "occupancy": cfg.h_edge_occupancy}
    SUMMARY["C1"] = res; save_json("C1_cache_saturation.json", res)
    print(f"[C1] REAL stage-0 target: {100 * res['pos_tissue_tokens']:.2f}% of tissue "
          f"tokens positive, {100 * res['all_ones_tiles']:.1f}% of tiles all-ones "
          f"(tau_e={cfg.h_edge_tau}, occ={cfg.h_edge_occupancy})  -> #10 CONFIRMED"
          if res["pos_tissue_tokens"] > 0.9 else "[C1] target not saturated?!", flush=True)

def c2_tau_proxy():
    rows, taus, occs = [], TAU_GRID, (0.10, 0.25)
    srcs = []
    if HAVE_GLAS:
        srcs.append(("glas", [s.load()[0] for s in data("glas")[0][:40]]))
    if HAVE_CONSEP:
        srcs.append(("consep", [s.load()[0] for s in data("consep")[0][:15]]))
    if HAVE_PANNUKE:
        arr = np.load(_pn[0], mmap_mode="r")
        idx = np.random.RandomState(0).permutation(len(arr))[:120]
        srcs.append(("pannuke", [np.asarray(arr[i]).astype(np.uint8) for i in sorted(idx)]))
    if not srcs:
        print("[C2] no segmentation dataset attached -> skip"); return
    rng = np.random.RandomState(0)
    for name, imgs in srcs:
        reset_normalizer()
        norm = get_normalizer(reference_uint8=imgs[0])
        acc = {}
        for im in imgs:
            for _ in range(max(1, 8 if im.shape[0] > 400 else 1)):
                y = rng.randint(0, max(1, im.shape[0] - 224 + 1))
                x = rng.randint(0, max(1, im.shape[1] - 224 + 1))
                crop = np.ascontiguousarray(im[y:y + 224, x:x + 224, :3])
                if crop.shape[:2] != (224, 224):
                    continue
                nu8, H = norm.normalize(crop)
                tis = trc_mask(nu8).reshape(-1).astype(bool)
                if tis.mean() < cfg.trc_tissue_threshold:
                    continue
                for key, (p, t) in _pos_rates(_grad_mag(H), tis, taus, occs).items():
                    a = acc.setdefault(key, [0, 0]); a[0] += p; a[1] += t
        for (t, o), (p, n_) in acc.items():
            rows.append({"dataset": name, "tau_e": t, "occ": o,
                         "pos_rate_tissue": p / max(1, n_)})
    reset_normalizer()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "C2_tau_proxy.csv", index=False)
    SUMMARY["C2"] = {}
    for name in df.dataset.unique():
        d = df[(df.dataset == name) & (df.occ == TAU_OCC)]
        at10 = float(d[np.isclose(d.tau_e, 0.10)].pos_rate_tissue.iloc[0])
        best = d.iloc[(d.pos_rate_tissue - TAU_TARGET_POS).abs().argmin()]
        SUMMARY["C2"][name] = {"pos_at_0.10": at10, "tau_for_target": float(best.tau_e)}
        print(f"[C2] {name:8s}: tau_e=0.10 -> {100 * at10:5.1f}% positive;  "
              f"{100 * TAU_TARGET_POS:.0f}% target -> tau_e~{best.tau_e:.3f} "
              f"(occ {TAU_OCC})", flush=True)

def c3_sobel_axis():
    global FIX_OK
    Hh, Ww = 64, 64
    yy, xx = torch.meshgrid(torch.arange(Hh, dtype=torch.float32),
                            torch.arange(Ww, dtype=torch.float32), indexing="ij")
    hv = torch.stack([xx / Ww, yy / Hh])[None]         # x-map ramps along x, y along y
    inner = (slice(None), slice(None), slice(8, -8), slice(8, -8))
    kh, kv = _ORIG_SOBEL(5, "cpu", torch.float32)
    g_old = HV._grad_hv(hv, kh, kv)[inner]
    kh2, kv2 = _sobel_fixed(5, "cpu", torch.float32)
    g_new = HV._grad_hv(hv, kh2, kv2)[inner]
    # cv2.Sobel(dx=1) on the x-map = what hv_to_instances uses at inference
    ref = cv2.Sobel(hv[0, 0].numpy(), cv2.CV_32F, 1, 0, ksize=5)[8:-8, 8:-8]
    res = {"old_dxmap_mean_abs": float(g_old[:, 0].abs().mean()),
           "old_dymap_mean_abs": float(g_old[:, 1].abs().mean()),
           "fixed_dxmap_mean": float(g_new[:, 0].mean()),
           "fixed_dymap_mean": float(g_new[:, 1].mean()),
           "cv2_sobel_dx_sign": float(np.sign(ref.mean()))}
    ok = (res["old_dxmap_mean_abs"] < 1e-5 and res["old_dymap_mean_abs"] < 1e-5
          and res["fixed_dxmap_mean"] > 1e-3 and res["fixed_dymap_mean"] > 1e-3
          and np.sign(res["fixed_dxmap_mean"]) == res["cv2_sobel_dx_sign"])
    FIX_OK &= ok
    SUMMARY["C3"] = dict(res, passed=ok); save_json("C3_sobel_axis.json", SUMMARY["C3"])
    print(f"[C3] {'PASS' if ok else 'FAIL'}: on a pure x-ramp the ORIGINAL MSGE "
          f"gradient is {res['old_dxmap_mean_abs']:.1e} (blind to the x-map -> #9 "
          f"CONFIRMED); fixed = {res['fixed_dxmap_mean']:.3f}, same sign as the "
          f"inference cv2.Sobel(dx=1)", flush=True)

def c4_hv_targets():
    global FIX_OK
    # (a) D4 equivariance of the channel algebra (objects fully inside the image)
    inst = np.zeros((96, 96), np.int32)
    yy, xx = np.mgrid[0:96, 0:96]
    rng = np.random.RandomState(0)
    for i in range(1, 9):
        cy, cx = rng.randint(15, 81, size=2)
        a, b = rng.randint(4, 11, size=2)
        inst[((yy - cy) / a) ** 2 + ((xx - cx) / b) ** 2 <= 1] = i
    base = HV.hv_targets(inst)
    worst = 0.0
    for k in range(4):
        for fl in (False, True):
            t_inst, t_hv = np.rot90(inst, k), hv_rot90(base, k)
            if fl:
                t_inst, t_hv = np.fliplr(t_inst), hv_fliplr(t_hv)
            worst = max(worst, float(np.abs(HV.hv_targets(np.ascontiguousarray(t_inst))
                                            - t_hv).max()))
    ok_d4 = worst < 1e-5
    # (b) end-to-end: patched dataset item == full-image HV, cropped + same D4 draws
    big = _blobs(448, 448, 120, 12, 5)
    rgb = np.full((448, 448, 3), 200, np.uint8); rgb[big > 0] = (90, 60, 140)
    old_sa = scfg.stain_aug_p
    scfg.stain_aug_p = 0.0
    set_pipeline(True)
    try:
        reset_normalizer()
        ds = seg_data.TiledSegDataset([seg_data.ArraySample(rgb, big)], train=True,
                                      seed=0, with_hv=True)
        full_hv = HV.hv_targets(ds._insts[0])
        worst_e2e = 0.0
        for kidx in range(len(ds)):
            np.random.seed(1000 + kidx); it = ds[kidx]
            np.random.seed(1000 + kidx)
            kk = np.random.randint(0, 4); fl = np.random.rand() < 0.5
            ii, y, x = ds._index[kidx]
            exp = full_hv[:, y:y + 224, x:x + 224]
            exp = hv_rot90(exp, kk)
            if fl:
                exp = hv_fliplr(exp)
            worst_e2e = max(worst_e2e, float(np.abs(it["hv"].numpy() - exp).max()))
            ins = ds._insts[0][y:y + 224, x:x + 224]
            ins = np.rot90(ins, kk); ins = np.fliplr(ins) if fl else ins
            assert np.array_equal(it["inst"].numpy(), ins)
    finally:
        set_pipeline(False); scfg.stain_aug_p = old_sa; reset_normalizer()
    ok_e2e = worst_e2e < 1e-6
    # (c) how different per-crop targets are (the size of #8), real CoNSeP if present
    if HAVE_CONSEP:
        ref_inst = data("consep")[0][0].load()[1].astype(np.int32); src = "CoNSeP train[0]"
    else:
        ref_inst = big; src = "synthetic 448x448"
    fh = HV.hv_targets(ref_inst)
    diffs, fg = 0, 0
    for (y, x) in seg_data.tile_coords(ref_inst.shape[0], ref_inst.shape[1], 224, 168):
        crop = ref_inst[y:y + 224, x:x + 224]
        d = np.abs(HV.hv_targets(crop) - fh[:, y:y + 224, x:x + 224]).max(0)
        m = crop > 0
        diffs += int((d[m] > 0.05).sum()); fg += int(m.sum())
    res = {"d4_max_err": worst, "e2e_max_err": worst_e2e, "passed": ok_d4 and ok_e2e,
           "percrop_src": src, "percrop_fg_pixels_off_by_gt_0.05": diffs / max(1, fg)}
    FIX_OK &= res["passed"]
    SUMMARY["C4"] = res; save_json("C4_hv_targets.json", res)
    print(f"[C4] {'PASS' if res['passed'] else 'FAIL'}: D4 algebra err {worst:.1e}, "
          f"patched-dataset err {worst_e2e:.1e}.  #8 size ({src}): "
          f"{100 * res['percrop_fg_pixels_off_by_gt_0.05']:.1f}% of nucleus pixels get a "
          f"per-crop HV target off by >0.05", flush=True)

def c5_c6_splits():
    split = phase2_bench._split_train_val
    rows5, rows6 = [], []
    for ds_, n_all, Ks in (("glas", 85, (8, 16, 0)), ("consep", 27, (4, 8, 16, 0))):
        idx = list(range(n_all))
        pool0, val0 = split(idx, 0)
        for K in Ks:
            k_eff = K if K else len(pool0)
            rows5.append({"dataset": ds_, "K_claimed": K or "all", "n_train_labelled": k_eff,
                          "n_val_labelled": len(val0), "total_labelled": k_eff + len(val0),
                          "claimed_frac": round(k_eff / n_all, 3),
                          "true_frac": round((k_eff + len(val0)) / n_all, 3)})
        for s in SEEDS:
            pool_s, val_s = split(idx, s)
            for K in Ks:
                d_lab = set(pool0[i] for i in np.random.RandomState(s).permutation(
                    len(pool0))[:(K or len(pool0))])
                if K:
                    b_lab = set(pool_s[i] for i in np.random.RandomState(s).permutation(
                        len(pool_s))[:K])
                else:
                    b_lab = set(pool_s)
                rows6.append({"dataset": ds_, "seed": s, "K": K or "all",
                              "b_vs_d_labelled_overlap": len(b_lab & d_lab),
                              "K_eff": len(d_lab),
                              "b_val_equals_d_val": set(val_s) == set(val0),
                              "b_trains_on_d_val_imgs": len(b_lab & set(val0)),
                              "d_trains_on_b_val_imgs": len(d_lab & set(val_s))})
    d5, d6 = pd.DataFrame(rows5), pd.DataFrame(rows6)
    d5.to_csv(OUT / "C5_label_accounting.csv", index=False)
    d6.to_csv(OUT / "C6_split_overlap.csv", index=False)
    print("[C5] label accounting (the val carve is labelled too -> #1):")
    print(d5.to_string(index=False))
    print("[C6] (b) per-seed carve vs (d) seed-0 carve (#3/#5):")
    print(d6.to_string(index=False), flush=True)
    SUMMARY["C5"] = rows5; SUMMARY["C6"] = rows6

def c7_dsemi_meta():
    hits = [p for p in iglob("dsemi*.ckpt") if _not_ours(p)]
    if not hits:
        print("[C7] no dsemi*.ckpt attached -> skip (already known locally: extra=None)")
        return
    res = []
    for p in hits:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        st = ck.get("model", ck.get("state_dict", {})) if isinstance(ck, dict) else {}
        res.append({"path": p, "epoch": ck.get("epoch") if isinstance(ck, dict) else None,
                    "extra": str(ck.get("extra")) if isinstance(ck, dict) else None,
                    "has_hv_head": any(k.startswith("hv_head.") for k in st),
                    "top_keys": sorted(ck)[:8] if isinstance(ck, dict) else None})
        del ck
    SUMMARY["C7"] = res; save_json("C7_dsemi_meta.json", res)
    for r in res:
        print(f"[C7] {r['path']}: epoch={r['epoch']} extra={r['extra']} "
              f"hv_head={r['has_hv_head']}  -> budget NOT recoverable if extra is None",
              flush=True)

def c8_ssl_patch_test():
    """Builds a 6-tile fake Stage-0 cache with the REAL caching maths, then checks
    the patched SSLDataset reproduces the cached B_H at the old tau and gives
    h_edge_target(H, new_tau) at a new tau."""
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    src = BD.TileSource(mode="synthetic")
    reset_normalizer()
    ref = src.get(0)
    np.save(tmp / "macenko_reference.npy", ref)
    norm = get_normalizer(reference_uint8=ref)
    n = 6
    bh = np.memmap(tmp / "h_edge.u8.memmap", np.uint8, "w+", shape=(n, N_TOKENS))
    tr = np.memmap(tmp / "trc_mask.u8.memmap", np.uint8, "w+", shape=(n, N_TOKENS))
    em = np.memmap(tmp / "phikon_emb.fp16.memmap", np.float16, "w+",
                   shape=(n, N_TOKENS, TEACHER_DIM))
    Hs = []
    for i in range(n):
        nu8, H = norm.normalize(src.get(i)); Hs.append(H)
        bh[i] = (h_edge_target(H, tau=0.10, occupancy=0.10).reshape(-1) >= 0.5)
        tr[i] = trc_mask(nu8).reshape(-1).astype(np.uint8)
    bh.flush(); tr.flush(); em.flush(); del bh, tr, em
    index = pd.DataFrame({"cache_row": range(n), "src_index": range(n)})
    ds = BD.SSLDataset(src, index, tmp, n, use_stain_jitter=False)
    stored = np.memmap(tmp / "h_edge.u8.memmap", np.uint8, "r", shape=(n, N_TOKENS))
    SSL_TAU.update(tau=0.10, occ=0.10)
    same_old = all(np.array_equal(ds[i]["bh"].numpy(), stored[i].astype(np.float32))
                   for i in range(n))
    SSL_TAU.update(tau=0.45, occ=0.10)
    same_new = all(np.array_equal(ds[i]["bh"].numpy(),
                                  h_edge_target(Hs[i], tau=0.45, occupancy=0.10)
                                  .reshape(-1).astype(np.float32)) for i in range(n))
    # the fast rate helper used by the calibration == the real h_edge_target
    g = _grad_mag(Hs[1]); tis = np.ones(N_TOKENS, bool)
    p, t = _pos_rates(g, tis, (0.3,), (0.10,))[(0.3, 0.10)]
    same_rate = p == int(h_edge_target(Hs[1], tau=0.3, occupancy=0.10).sum())
    SSL_TAU.update(tau=None, occ=None)
    reset_normalizer()
    ok = same_old and same_new and same_rate
    SUMMARY["C8"] = {"passed": ok, "reproduces_cache_at_old_tau": same_old,
                     "new_tau_matches_h_edge_target": same_new,
                     "calib_helper_matches": same_rate}
    save_json("C8_ssl_patch.json", SUMMARY["C8"])
    print(f"[C8] {'PASS' if ok else 'FAIL'}: SSL target patch "
          f"(old-tau reproduces cache={same_old}, new-tau={same_new}, "
          f"calibration helper={same_rate})", flush=True)
    return ok

def job_C():
    for fn in (c3_sobel_axis, c4_hv_targets, c8_ssl_patch_test, c1_cache_saturation,
               c5_c6_splits, c2_tau_proxy, c7_dsemi_meta):
        try:
            fn()
        except Exception as ex:
            print(f"[C] {fn.__name__} FAILED: {ex}", flush=True); traceback.print_exc()
    print(f"[C] fixes self-tested: FIX_OK={FIX_OK}", flush=True)


# %% ==========================================================================
# CELL 10 -- JOB E1 (CoNSeP H1 on validation) and E2 (HV-off, fair TTA)
# =============================================================================
def job_E1():
    if not HAVE_CONSEP:
        print("[E1] CoNSeP not attached -> skip"); return
    if not budget_ok(EST["E1"], "E1"):
        return
    tr_all, _, te = data("consep")
    have = load_rows(E1_CSV)
    pp = scfg.post_params("consep")
    win = seg_eval._make_window(scfg.tile)
    for arm, stem in (("b", "bjepa_fm_dora"), ("c_old", "bjepa_fm_ssl_dora")):
        for s in SEEDS:
            name = f"mu0.3_consep_f0_b0_s{s}_{stem}.slim.pt"
            p = find_input(name)
            if not p:
                print(f"[E1] {name} not attached -> skip"); continue
            if len(have) and ((have.arm == arm) & (have.seed == s)).any():
                print(f"[E1] skip {arm} s{s} (done)"); continue
            prime_stain("consep")
            model = build("bjepa_fm_ssl" if arm == "c_old" else "bjepa_fm", True,
                          (adapter_payload("c_old") or {}).get("adapter")
                          if arm == "c_old" else None)
            load_slim(model, p); model.eval()
            val_s = phase2_bench._split_train_val(tr_all, s)[1]   # this model's own val
            rows = []
            for split_name, samples in (("val", val_s), ("test", te)):
                for u8, gt in full_list(samples):
                    with torch.no_grad():
                        sem, _b, hv = seg_eval._predict_single(model, u8, win, want_hv=True)
                    hv = np.transpose(hv, (2, 0, 1))
                    for mk in E1_MARKERS:
                        for mn in E1_MINS:
                            inst = hv_to_instances(sem, hv, sem_thr=pp["sem_thr"],
                                                   min_size=mn,
                                                   grad_ksize=scfg.hv_grad_ksize,
                                                   marker_thr=mk)
                            rows.append({"arm": arm, "seed": s, "split": split_name,
                                         "marker": mk, "min_size": mn,
                                         "aji": M.get_fast_aji(gt, inst),
                                         "bpq": M.get_fast_pq(gt, inst)["pq"]})
            g = (pd.DataFrame(rows).groupby(["arm", "seed", "split", "marker",
                                              "min_size"], as_index=False)
                 [["aji", "bpq"]].mean())
            for _, r in g.iterrows():
                append_row(E1_CSV, r.to_dict())
            print(f"[E1] {arm} s{s} scored on {len(val_s)} val + {len(te)} test imgs",
                  flush=True)
            del model
            free()
    d = load_rows(E1_CSV)
    if not len(d):
        return
    SUMMARY["E1"] = {}
    for arm in d.arm.unique():
        a = d[d.arm == arm]
        v = a[a.split == "val"].groupby(["marker", "min_size"]).aji.mean()
        t = a[a.split == "test"].groupby(["marker", "min_size"])[["aji", "bpq"]].mean()
        vsel = v.idxmax()
        res = {"n_seeds": int(a.seed.nunique()), "val_selected": list(vsel),
               "test_aji_default_0.40_10": float(t.loc[(0.40, 10), "aji"]),
               "test_aji_test_selected_0.45_10": float(t.loc[(0.45, 10), "aji"]),
               "test_aji_at_val_selected": float(t.loc[vsel, "aji"]),
               "test_bpq_at_val_selected": float(t.loc[vsel, "bpq"]),
               "test_oracle": [list(t.aji.idxmax()), float(t.aji.max())]}
        SUMMARY["E1"][arm] = res
        print(f"[E1] {arm}: val-selected (marker,min)={vsel} -> test AJI "
              f"{res['test_aji_at_val_selected']:.4f} vs default "
              f"{res['test_aji_default_0.40_10']:.4f} vs marker 0.45 "
              f"{res['test_aji_test_selected_0.45_10']:.4f}", flush=True)

def job_E2():
    if not HAVE_CONSEP:
        print("[E2] CoNSeP not attached -> skip"); return
    if not budget_ok(EST["E2"], "E2"):
        return
    done = set(load_rows(E2_CSV).get("tag", pd.Series(dtype=str)).astype(str))
    _, _, te = data("consep")
    for name, hv, ttas in (
            ("mu0.3_consep_f0_b0_s0_bjepa_fm_dora__hvoff.slim.pt", False,
             (("id", ["id"]), ("d4", scfg.tta_ops()))),
            ("mu0.3_consep_f0_b0_s0_bjepa_fm_dora.slim.pt", True, (("id", ["id"]),))):
        p = find_input(name)
        if not p:
            print(f"[E2] {name} not attached -> skip"); continue
        prime_stain("consep")
        model = build("bjepa_fm", hv); load_slim(model, p)
        for tname, ops in ttas:
            tag = f"{name}#{tname}"
            if tag in done:
                continue
            tm = score_test(model, "consep", te, ops)
            append_row(E2_CSV, metric_row(tm, {"tag": tag, "hv": hv, "tta": tname}))
            print(f"[E2] {tag}: aji={tm['aji']:.4f} bpq={tm['bpq']:.4f}", flush=True)
        del model
        free()
    SUMMARY["E2"] = load_rows(E2_CSV)[["tag", "aji", "bpq"]].to_dict("records") \
        if E2_CSV.exists() else []


# %% ==========================================================================
# CELL 11 -- JOBS T5 / T3b / T4b / T7 (no new adapter needed)
# =============================================================================
def job_T5():
    for ds_ in ("glas", "consep"):
        if not (HAVE_GLAS if ds_ == "glas" else HAVE_CONSEP):
            print(f"[T5] {ds_} not attached -> skip"); continue
        ep = GLAS_EPOCHS if ds_ == "glas" else CONSEP_EPOCHS
        sel = "object_dice" if ds_ == "glas" else "dice"   # what the semi runs used
        for K in T5_BUDGETS[ds_]:
            for s in SEEDS:
                est = EST[f"t5_{ds_}"] * (4 if K == 0 else 1)
                train_job(f"T5_{ds_}_bmatched_K{K}_s{s}", ds_, "b", s, ep, sel,
                          enh=False, fixed=False, split=("semi", K), trainer="semi",
                          lam=0.0, est=est)
                if T5_ALSO_SEMI:
                    train_job(f"T5_{ds_}_dsemi_K{K}_s{s}", ds_, "d", s, ep, sel,
                              enh=False, fixed=False, split=("semi", K),
                              trainer="semi", lam=1.0, est=2 * est)

def job_T3b():
    if not HAVE_CONSEP:
        print("[T3b] CoNSeP not attached -> skip"); return
    for s in SEEDS:
        train_job(f"T3_consep_b_fixed_s{s}", "consep", "b", s, CONSEP_EPOCHS,
                  "aji_full", enh=True, fixed=True, split=("carve",), est=EST["consep"])

def job_T4b():
    if not HAVE_PANNUKE:
        print("[T4b] PanNuke (3 folds) not attached -> skip"); return
    for k in PANNUKE_FOLDS:
        train_job(f"T4_pannuke_b_fixed_f{k}", "pannuke", "b", 0, PANNUKE_EPOCHS,
                  "aji_full", enh=True, fixed=True, split=("fold", k), est=EST["pannuke"])

def job_T7():
    if not HAVE_CONSEP:
        print("[T7] CoNSeP not attached -> skip"); return
    train_job("T7_consep_dsemi_K16_s0", "consep", "d", 0, CONSEP_EPOCHS, "dice",
              enh=False, fixed=False, split=("semi", 16), trainer="semi", lam=1.0,
              est=EST["t7"], save_meta={"budget": 16, "note": "Fig. panel (d)"})


# %% ==========================================================================
# CELL 12 -- JOB T1 : stage-1 SSL with a calibrated tau_e
# =============================================================================
class LocalTiles:
    """TCGA-UT tiles 0..n-1 (already _resize_uint8'ed), memmapped."""
    def __init__(self, path, n):
        self.path, self.n, self._mm = str(path), int(n), None
    def __len__(self):
        return self.n
    def get(self, i):
        if self._mm is None:
            self._mm = np.memmap(self.path, np.uint8, "r", shape=(self.n, 224, 224, 3))
        return np.array(self._mm[int(i)])

def ensure_tcga_tiles(n_need):
    """Stream ONLY the first n_need rows of dakomura/tcga-ut (in TileSource's
    split order) instead of downloading the whole dataset."""
    meta_p = STATE / "tcga_tiles" / "tiles.json"
    data_p = STATE / "tcga_tiles" / "tiles.u8"
    if meta_p.exists() and data_p.exists():
        m = json.loads(meta_p.read_text())
        if m.get("complete") and m.get("n") == n_need:
            return LocalTiles(data_p, n_need)
    from datasets import load_dataset
    print(f"[T1] streaming the first {n_need} TCGA-UT tiles ...", flush=True)
    dsd = load_dataset(cfg.hf_dataset, cfg.hf_config, streaming=True)
    mm = np.memmap(data_p, np.uint8, "w+", shape=(n_need, 224, 224, 3))
    i, t0, key = 0, time.time(), None
    for split in ("train", "valid", "validation", "test"):
        if split not in dsd or i >= n_need:
            continue
        for rec in dsd[split]:
            if key is None:
                key = next(k for k, v in rec.items() if hasattr(v, "convert"))
            v = rec[key]
            mm[i] = BD._resize_uint8(np.array(v.convert("RGB")))
            i += 1
            if i % 2500 == 0:
                print(f"[T1]   {i}/{n_need} tiles ({time.time() - t0:.0f}s)", flush=True)
            if i >= n_need:
                break
    mm.flush(); del mm
    assert i == n_need, f"only {i} tiles streamed (need {n_need})"
    meta_p.write_text(json.dumps({"n": n_need, "complete": True, "key": key}))
    return LocalTiles(data_p, n_need)

def check_alignment(src, index, n_cached, n_rows=64):
    """The recomputed target is only valid if tile src_index i is the SAME image
    Stage 0 cached.  Checks tile 0 == macenko_reference and the TRC masks /
    tissue fractions / old-tau targets of random rows against the cache."""
    ref = np.load(OLD_CACHE / "macenko_reference.npy")
    ref_ok = bool(np.array_equal(src.get(0), ref))
    trc_mm = np.memmap(OLD_CACHE / "trc_mask.u8.memmap", np.uint8, "r",
                       shape=(n_cached, N_TOKENS))
    bh_mm = np.memmap(OLD_CACHE / "h_edge.u8.memmap", np.uint8, "r",
                      shape=(n_cached, N_TOKENS))
    reset_normalizer()
    norm = get_normalizer(reference_uint8=ref)
    rows = index.sample(n=min(n_rows, len(index)), random_state=0)
    a_trc, a_bh, d_tf = [], [], []
    for _, r in rows.iterrows():
        nu8, H = norm.normalize(src.get(int(r.src_index)))
        tm = trc_mask(nu8)
        a_trc.append(float((tm.reshape(-1).astype(np.uint8) == trc_mm[int(r.cache_row)]).mean()))
        d_tf.append(abs(tissue_fraction(tm) - float(r.tissue_fraction)))
        b = (h_edge_target(H, tau=0.10, occupancy=0.10).reshape(-1) >= 0.5)
        a_bh.append(float((b.astype(np.uint8) == bh_mm[int(r.cache_row)]).mean()))
    res = {"tile0_equals_macenko_reference": ref_ok,
           "trc_token_agreement": float(np.mean(a_trc)),
           "median_tissue_fraction_abs_diff": float(np.median(d_tf)),
           "old_tau_target_agreement": float(np.mean(a_bh))}
    res["passed"] = (ref_ok and res["trc_token_agreement"] > 0.98
                     and res["median_tissue_fraction_abs_diff"] < 1e-3)
    return res, norm

def calibrate_tau(src, index, norm):
    rows = index.sample(n=min(N_CAL_TILES, len(index)), random_state=1)
    trc_mm = np.memmap(OLD_CACHE / "trc_mask.u8.memmap", np.uint8, "r",
                       shape=(int(index.cache_row.max()) + 1, N_TOKENS))
    acc = {}
    for _, r in rows.iterrows():
        _nu8, H = norm.normalize(src.get(int(r.src_index)))
        tis = trc_mm[int(r.cache_row)].astype(bool)
        for key, (p, t) in _pos_rates(_grad_mag(H), tis, TAU_GRID, (TAU_OCC,)).items():
            a = acc.setdefault(key, [0, 0]); a[0] += p; a[1] += t
    rates = {k[0]: v[0] / max(1, v[1]) for k, v in acc.items()}
    tau = min(rates, key=lambda t: abs(rates[t] - TAU_TARGET_POS))
    pd.DataFrame({"tau_e": list(rates), "pos_rate_tissue": list(rates.values())}) \
        .to_csv(OUT / "T1_tau_calibration_tcga.csv", index=False)
    return float(tau), rates

class _StopForTime(Exception):
    pass

def job_T1():
    meta = json.loads(SSL_META.read_text()) if SSL_META.exists() else {}
    adp = STATE / "stage1_ssl" / "adapted_phikon.pt"
    if meta.get("done") and adp.exists():
        print(f"[T1] new adapter already done (tau_e={meta['tau']}) -> skip"); return
    if not (HAVE_GPU and HAVE_EMB):
        print("[T1] needs GPU + the old stage0_cache WITH phikon_emb.fp16.memmap -> skip")
        return
    if not budget_ok(EST["ssl_min"], "T1 stage-1 SSL"):
        return
    n_cached = json.loads((OLD_CACHE / "cache_meta.json").read_text())["n_cached"]
    index = pd.read_parquet(OLD_CACHE / "tile_index.parquet")
    n_need = int(index.src_index.max()) + 1
    if TILE_FETCH == "stream":
        src = ensure_tcga_tiles(n_need)
    else:
        src = BD.TileSource(mode="hf")               # full download (original path)
    al, norm = check_alignment(src, index, n_cached)
    save_json("T1_alignment.json", al)
    print(f"[T1] alignment: {al}", flush=True)
    assert al["passed"], ("TCGA tiles do NOT line up with the cached rows -> the "
                          "recomputed target would be wrong. Set TILE_FETCH='full'.")
    if "tau" in meta:                    # resume: NEVER change tau mid-training
        tau = float(meta["tau"])
        print(f"[T1] resuming with the SAME tau_e={tau} as the checkpoint", flush=True)
    else:
        if TAU_OVERRIDE is not None:
            tau, rates = float(TAU_OVERRIDE), {}
        else:
            tau, rates = calibrate_tau(src, index, norm)
        meta.update({"tau": tau, "occ": TAU_OCC, "target_pos": TAU_TARGET_POS,
                     "pos_rate_at_tau": rates.get(tau),
                     "pos_rate_at_0.10": rates.get(0.1)})
    meta.update({"ssl_epochs": SSL_EPOCHS, "ssl_batch": SSL_BATCH, "done": False})
    SSL_META.write_text(json.dumps(meta, indent=2, default=float))
    print(f"[T1] tau_e={tau} occ={TAU_OCC}: "
          f"{100 * (meta['pos_rate_at_tau'] or float('nan')):.1f}% of tissue tokens "
          f"positive (was {100 * (meta['pos_rate_at_0.10'] or float('nan')):.1f}% at 0.10)",
          flush=True)

    import phase1_ssl
    orig_ts, orig_save = phase1_ssl.TileSource, phase1_ssl.save_ckpt
    phase1_ssl.TileSource = lambda *a, **k: src

    def _guarded_save(path, **kw):
        orig_save(path, **kw)
        if str(path).endswith("latest_fm.ckpt") and hours_left() < SSL_STOP_MARGIN_H:
            raise _StopForTime()
    phase1_ssl.save_ckpt = _guarded_save
    SSL_TAU.update(tau=tau, occ=TAU_OCC)
    cfg.h_edge_tau, cfg.h_edge_occupancy = tau, TAU_OCC
    reset_normalizer()                      # SSLDataset must fit on the cache reference
    finished = False
    try:
        phase1_ssl.run()
        finished = True
    except _StopForTime:
        print("[T1] time budget reached -> checkpoint saved; attach this output and "
              "re-run to continue stage 1", flush=True)
    finally:
        phase1_ssl.TileSource, phase1_ssl.save_ckpt = orig_ts, orig_save
        SSL_TAU.update(tau=None, occ=None)
        cfg.h_edge_tau, cfg.h_edge_occupancy = 0.10, 0.10
        reset_normalizer()
        if HAVE_GPU:
            torch.cuda.empty_cache()
    if finished and adp.exists():
        pay = torch.load(adp, map_location="cpu", weights_only=False)
        meta.update({"done": True, "sig": pay.get("sig"),
                     "n_adapter_tensors": len(pay.get("adapter", {})),
                     "sha1": hashlib.sha1(adp.read_bytes()).hexdigest()[:12]})
        SSL_META.write_text(json.dumps(meta, indent=2, default=float))
        print(f"[T1] DONE: new adapter {adp} ({meta['n_adapter_tensors']} tensors, "
              f"sha1 {meta['sha1']})", flush=True)
    SUMMARY["T1"] = meta


# %% ==========================================================================
# CELL 13 -- JOBS T2 / T3c / T4c  (need the new adapter from T1)
# =============================================================================
def job_T2():
    if not HAVE_GLAS:
        print("[T2] GlaS not attached -> skip"); return
    # (b) reference: your enh-ON U-Net slims, scored here with the same stain ref
    for s in SEEDS:
        tag = f"T2_glas_b_v2slim_s{s}_{RUN_VERSION}"
        p = find_input(f"glas_bjepa_fm_unet_enhon_s{s}_v2.slim.pt")
        if tag in done_tags(TRAIN_CSV):
            continue
        if p:
            if not budget_ok(0.2, tag):
                continue
            prime_stain("glas")
            m = build("bjepa_fm", False); load_slim(m, p)
            tm = score_test(m, "glas", data("glas")[2], scfg.tta_ops())
            append_row(TRAIN_CSV, metric_row(tm, {"tag": tag, "dataset": "glas",
                                                  "arm": "b", "seed": s,
                                                  "split": "carve", "trainer": "slim"}))
            print(f"[T2] (b) slim s{s}: aji={tm['aji']:.4f} bpq={tm['bpq']:.4f}", flush=True)
            del m
            free()
        elif T2_TRAIN_B_IF_NO_SLIMS:
            train_job(f"T2_glas_b_s{s}", "glas", "b", s, GLAS_EPOCHS, "object_dice",
                      enh=True, fixed=False, split=("carve",), est=EST["glas"])
    for arm in C_ARMS:
        for s in SEEDS:
            train_job(f"T2_glas_{arm}_s{s}", "glas", arm, s, GLAS_EPOCHS, "object_dice",
                      enh=True, fixed=False, split=("carve",), est=EST["glas"])

def job_T3c():
    if not HAVE_CONSEP:
        print("[T3c] CoNSeP not attached -> skip"); return
    for arm in C_ARMS:
        for s in SEEDS:
            train_job(f"T3_consep_{arm}_fixed_s{s}", "consep", arm, s, CONSEP_EPOCHS,
                      "aji_full", enh=True, fixed=True, split=("carve",),
                      est=EST["consep"])

def job_T4c():
    if not HAVE_PANNUKE:
        print("[T4c] PanNuke (3 folds) not attached -> skip"); return
    for arm in C_ARMS:
        for k in PANNUKE_FOLDS:
            train_job(f"T4_pannuke_{arm}_fixed_f{k}", "pannuke", arm, 0, PANNUKE_EPOCHS,
                      "aji_full", enh=True, fixed=True, split=("fold", k),
                      est=EST["pannuke"])


# %% ==========================================================================
# CELL 13b -- JOB T6 : decoder sweep with the NEW adapter (contribution 2)
# =============================================================================
# The reference decoder-capacity claim rests on one GlaS SegFormer run (n=1) made with
# the saturated-target adapter.  T6 repeats that cell with the recalibrated adapter,
# using EXACTLY the T2 recipe (object_dice selection, enhanced loss, 50 ep, carve
# split) so that the decoder is the only thing that differs from the T2 U-Net rows.
# Seed is the OUTER loop: if the guard defers, the finished runs are still (b)/(c) pairs.
def job_T6():
    if not HAVE_GLAS:
        print("[T6] GlaS not attached -> skip"); return
    for s in SEEDS:
        for arm in ("b",) + tuple(C_ARMS):
            train_job(f"T6_glas_{arm}_{T6_DECODER}_s{s}", "glas", arm, s, GLAS_EPOCHS,
                      "object_dice", enh=True, fixed=False, split=("carve",),
                      est=EST["glas"], decoder=T6_DECODER)


# %% ==========================================================================
# CELL 14 -- run the jobs
# =============================================================================
JOBS = {"C": job_C, "E1": job_E1, "E2": job_E2, "T5": job_T5, "T3b": job_T3b,
        "T4b": job_T4b, "T7": job_T7, "T1": job_T1, "T2": job_T2, "T3c": job_T3c,
        "T4c": job_T4c, "T6": job_T6}
for j in JOB_ORDER:
    if j != "C" and not HAVE_GPU:
        print(f"[run] {j}: no GPU -> skipped"); continue
    print(f"\n{'=' * 78}\n[run] JOB {j}   (elapsed {elapsed():.2f} h, "
          f"{hours_left():.2f} h left)\n{'=' * 78}", flush=True)
    try:
        JOBS[j]()
    except Exception as ex:
        print(f"[run] JOB {j} FAILED: {ex}", flush=True)
        traceback.print_exc()
        set_pipeline(False)
        if HAVE_GPU:
            torch.cuda.empty_cache()


# %% ==========================================================================
# CELL 15 -- summary (also written to recheck_out/SUMMARY.md)
# =============================================================================
# (d) semi numbers already in the reference parquets (per seed 0/1/2: AJI, bPQ)
D_SEMI = {("glas", 16): [(.733226, .687290), (.736417, .666521), (.718053, .674041)],
          ("glas", 8): [(.692679, .576137), (.628009, .571801), (.730913, .698315)],
          ("glas", 0): [(.728661, .672112), (.738577, .685500), (.730929, .673712)],
          ("consep", 4): [(.474754, .416161), (.068799, .066358), (.465040, .413504)],
          ("consep", 8): [(.473441, .419227), (.497701, .447058), (.494174, .445159)],
          ("consep", 16): [(.513479, .472657), (.487094, .438528), (.509019, .471627)],
          ("consep", 0): [(.500585, .458311), (.511410, .472218), (.506994, .477006)]}
REF_VALUES = {"consep b (n=3)": (.5094, .4676),
             "consep c (n=3)": (.5215, .4842),
             "glas b (enh-ON, n=3)": (.7224, .6720),
             "glas c (enh-ON, n=3)": (.7155, .6618)}

lines = [f"# B-JEPA recheck ({RUN_VERSION}), {time.strftime('%Y-%m-%d %H:%M')}",
         f"elapsed {elapsed():.2f} h, FIX_OK={FIX_OK}", ""]
for k in ("C1", "C3", "C4", "C8", "C2", "E1", "T1"):
    if k in SUMMARY:
        lines.append(f"## {k}\n```\n{json.dumps(SUMMARY[k], indent=1, default=float)}\n```")
tr = load_rows(TRAIN_CSV)
if len(tr):
    show = [c for c in ("tag", "arm", "seed", "split", "fixed", "select", "enh",
                        "n_lab_train", "n_val", "aji", "bpq", "object_dice", "dice",
                        "hd95", "best_val") if c in tr.columns]
    lines += ["## all trained / scored rows", "```", tr[show].to_string(index=False), "```"]
    t5 = tr[tr.tag.str.startswith("T5_") & (tr.arm == "b")] if "arm" in tr.columns else []
    if len(t5):
        lines += ["## T5: (d) semi - matched (b), SAME split, per seed (AJI)", "```"]
        fresh = {}
        for _, r in tr.iterrows():
            t = str(r.tag)
            if t.startswith("T5_") and "_dsemi_K" in t:
                parts = t.split("_")          # T5_<ds>_dsemi_K<k>_s<seed>_<ver>
                fresh[(parts[1], int(parts[3][1:]), int(parts[4][1:]))] = float(r.aji)
            elif t.startswith("T7_consep_dsemi_K16_s0"):
                fresh[("consep", 16, 0)] = float(r.aji)
        for (ds_, K), grp in t5.groupby([t5.dataset, t5.split.str.split("/").str[1]]):
            K = int(K); dv = D_SEMI.get((ds_, K))
            dvals, src = [], []
            for s in grp.seed:
                s = int(s)
                if (ds_, K, s) in fresh:
                    dvals.append(fresh[(ds_, K, s)]); src.append("fresh")
                elif dv:
                    dvals.append(dv[s][0]); src.append("stored")
                else:
                    dvals.append(float("nan")); src.append("none")
            deltas = [dd - float(b) for dd, b in zip(dvals, grp.aji)]
            tag_src = "fresh" if all(x == "fresh" for x in src) else                       "STORED" if all(x == "stored" for x in src) else "mixed"
            lines.append(f"{ds_} K={K} [(d) {tag_src}]: matched (b) AJI {grp.aji.mean():.4f} "
                         f"(n={len(grp)}) | (d) {np.nanmean(dvals):.4f}"
                         f" | delta per seed {np.round(deltas, 4).tolist()} "
                         f"| mean {np.nanmean(deltas):+.4f} | (d) wins {sum(d > 0 for d in deltas)}/{len(deltas)}")
        lines.append("```")
    for pref, title in (("T3_consep_", "T3 CoNSeP fixed pipeline"),
                        ("T4_pannuke_", "T4 PanNuke fixed pipeline"),
                        ("T2_glas_", "T2 GlaS (b) vs (c)-new"),
                        ("T6_glas_", "T6 GlaS decoder sweep")):
        g = tr[tr.tag.str.startswith(pref)]
        if len(g):
            lines += [f"## {title}", "```"]
            keys = ["decoder", "arm"] if ("decoder" in g.columns and pref == "T6_glas_") else ["arm"]
            for key, a in g.groupby(keys):
                arm = " ".join(map(str, key)) if isinstance(key, tuple) else str(key)
                lines.append(f"{arm:6s} n={len(a)}  AJI {a.aji.mean():.4f} +- "
                             f"{a.aji.std(ddof=1) if len(a) > 1 else float('nan'):.4f}  "
                             f"bPQ {a.bpq.mean():.4f}  obj {a.object_dice.mean():.4f}")
            lines.append("```")
    lines += ["reference values (AJI, bPQ): " + json.dumps(REF_VALUES)]
for p, t in ((E2_CSV, "E2"),):
    d = load_rows(p)
    if len(d):
        lines += [f"## {t}", "```", d[["tag", "aji", "bpq", "object_dice"]].to_string(index=False), "```"]
if DEFERRED:
    lines += ["## DEFERRED to the next session (ran out of wall clock)", "```"]
    lines += [f"{w:42s} needs ~{h:.1f} h" for w, h in DEFERRED]
    lines += [f"(session used {elapsed():.2f} h of {MAX_HOURS} h)",
              "Re-run with the output attached: finished jobs skip, these continue.", "```"]
(OUT / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
print(f"\n[done] outputs in {OUT} and {STATE}.  Save Version -> Output -> New Dataset; "
      "attach it next session to resume.", flush=True)
