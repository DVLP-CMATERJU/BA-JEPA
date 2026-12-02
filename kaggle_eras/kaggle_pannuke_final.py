# -*- coding: utf-8 -*-
# =============================================================================
#  B-JEPA  ---  PanNuke runs  (Kaggle, single notebook, resumable)
# =============================================================================
#  Jobs on PanNuke (three folds, 19 tissue types):
#    * configurations (b) and (c) on the three-fold rotation, one result row per
#      fold, reported as mean +- standard deviation over folds;
#    * H2: Optuna TPE search over the training configuration on a reduced PanNuke
#      proxy task;
#    * centroid-matched detection F1 (the HoVer-Net / CellViT convention);
#    * object-level Hausdorff distance, training curve and per-image McNemar test;
#    * a sample figure.
#
#  KAGGLE SETUP
#   1. Accelerator: GPU T4 or P100 (one GPU is used).
#   2. Internet: ON.   Secrets: HF_TOKEN.
#   3. Inputs: (a) the engine folder (engine/ of this repository); (b) PanNuke
#      folds 1-3 (images.npy, masks.npy per fold); (c) optional: the output of a
#      previous run of this notebook, to resume.
#   Run with "Save & Run All (Commit)".  Every stage resumes from the attached output.
# =============================================================================


# %% ==========================================================================
# CELL 0 -- environment, GPU, wall-clock budget
# =============================================================================
import os, sys, time, subprocess, json, glob, shutil, re
from pathlib import Path

SESSION_T0 = time.time()
MAX_HOURS  = 11.0          # Kaggle kills at 12 h; stop early so the output commits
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
FOLDS          = (0, 1, 2)      # rotation k: train=F_k, val=F_(k+1), test=F_(k+2)
LADDER_METHODS = ("bjepa_fm", "bjepa_fm_ssl")   # (b) and (c); (a) is in the log
FT_EPOCHS      = 15             # / used 15
DECODER        = "unet"         # the locked PanNuke decoder
SELECT_METRIC  = "dice"         # PanNuke used the engine default (fast semantic val)
ENH_LOSS       = "on"           # (b) had the enhanced loss ON
USE_HV         = True           # the HoVer HV instance decoder -- PanNuke needs it

# Data scale.  0 = every image in the fold (~2634).  
PANNUKE_MAX_TRAIN = 0           # try 650 to match "~2,600 tiles/fold"
PANNUKE_MAX_TEST  = 0

RUN_SCORE_CKPTS = True          # score checkpoints you ALREADY have (~12 min each)
RUN_FREE_BARS   = True          # CELL 13: error bars recoverable from the log
RUN_LADDER      = False         # R1: the GPU re-run.  OFF by default -- it is the
                                # only expensive thing here (15-21 h at full data).
RUN_H2          = False         # T4: Optuna TPE proxy search (~4-5 h)
RUN_MCNEMAR     = True          # D4
RUN_FIGURE      = True          # F1
RUN_OBJ_HAUS    = True          # object-level Hausdorff everywhere
RUN_DET_F1      = True          # M1

# --- post-processing operating point ----------------------------------------
# the full-label table was produced with the ENGINE DEFAULTS (marker 0.40, min-size 10).
# H1 sweep found 0.48 / 20 is worth +0.029 bPQ; tuning table reports that
# separately.  Keep defaults here so the ladder reproduces the full-label table, and let the
# script additionally report the tuned point.
HV_MARKER_THR = 0.40
HV_MIN_SIZE   = 10
HV_TUNED      = (0.48, 20)      # H1 winner
LADDER_ALSO_TUNED = True        # after the default pass, re-score the SAME loaded
                                # model at HV_TUNED (+~6 min/fold, no reload) so
                                # tuning table's +0.029 is confirmed on this run too.
                                # Written as separate rows tagged config="tuned";
                                # the default rows are never overwritten.

# --- M1 Det-F1 --------------------------------------------------------------
# HoVer-Net matches a predicted nucleus to a GT nucleus by CENTROID distance
# using Hungarian assignment (metrics/stats_utils.py: pair_coordinates(setA,
# setB, radius)).  The numeric radius lives in the CALLER, which I could not
# verify from a primary source, so this reports a SWEEP and you pick the one
# matching whichever reference Det-F1 column you compare against.
DET_F1_RADIUS  = 12.0           # the reported value
DET_F1_SWEEP   = (6.0, 12.0, 15.0, 20.0)

CKPT_ALPHA         = {}         # filename-substring -> LoRA/DoRA alpha override
CKPT_DEFAULT_ALPHA = 16.0
CKPT_SAVE_MAPS     = False      # PanNuke test folds are big; maps are ~2 GB
CKPT_MIN_OBJDICE   = 0.60       # below this, warn: the load is suspect
CKPT_MAX_TEST      = 400        # cap images when scoring a loose checkpoint
CKPT_PATHS         = []         # explicit extra paths, if the glob ever misses
PANNUKE_OVERRIDE   = ""         # pin the PanNuke root if auto-detection misfires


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
# CELL 3 -- locate the code dataset, copy it to working, put it on sys.path
#           (B-JEPA_ENGINE_PANNUKE itself is NEVER modified -- import only)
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
print("adapter     :", ADAPTER_SRC or "NOT FOUND -> method (c) will be skipped",
      flush=True)


# %% ==========================================================================
# CELL 4 -- locate PanNuke, set up output dirs, restore a previous run
# =============================================================================
# Located by CONTENT: a fold is a directory holding images.npy with a sibling
# masks.npy.  Never by folder name -- a checkpoint dataset called e.g.
# "bjepa-pannuke-ckpts" would match a name test and break the run.
PANNUKE_DIRS = []
if PANNUKE_OVERRIDE:
    os.environ["PANNUKE_ROOT"] = PANNUKE_OVERRIDE
    print("PanNuke root: (pinned)", PANNUKE_OVERRIDE, flush=True)
else:
    for img in sorted(glob.glob("/kaggle/input/**/images.npy", recursive=True)):
        d = os.path.dirname(img)
        sib = [os.path.join(d, m) for m in ("masks.npy", "Masks.npy")]
        if any(os.path.exists(s) for s in sib):
            PANNUKE_DIRS.append(d)
    if not PANNUKE_DIRS:                       # andrewmvd Images/Masks layout
        for img in sorted(glob.glob("/kaggle/input/**/Images/images.npy",
                                    recursive=True)):
            PANNUKE_DIRS.append(os.path.dirname(img))
    print(f"PanNuke     : {len(PANNUKE_DIRS)} candidate fold dir(s)")
    for d in PANNUKE_DIRS:
        print("             ", d)

OUT   = Path("/kaggle/working/pannuke_out"); OUT.mkdir(parents=True, exist_ok=True)
KEEP  = Path("/kaggle/working/keep_ckpts");  KEEP.mkdir(parents=True, exist_ok=True)
FIGS  = Path("/kaggle/working/figs");        FIGS.mkdir(parents=True, exist_ok=True)
STATE = "/kaggle/working/bjepa_state"
os.environ["BJEPA_STATE_ROOT"]    = STATE
os.environ["BJEPA_RESTORE_CACHE"] = "0"
Path(STATE, "stage1_ssl").mkdir(parents=True, exist_ok=True)
Path(STATE, "stage2_bench").mkdir(parents=True, exist_ok=True)
if ADAPTER_SRC:
    shutil.copy(ADAPTER_SRC, Path(STATE, "stage1_ssl", "adapted_phikon.pt"))

LADDER_CSV = OUT / "pannuke_ladder_rows.csv"
CKPT_CSV   = OUT / "pannuke_ckpt_scores.csv"
restored = 0
for nm, dst in (("pannuke_ladder_rows.csv", LADDER_CSV),
                ("pannuke_ckpt_scores.csv", CKPT_CSV),
                ("pannuke_h2_best.json", OUT / "pannuke_h2_best.json"),
                ("pannuke_h2.db", Path("/kaggle/working/pannuke_h2.db"))):
    for f in glob.glob(f"/kaggle/input/**/{nm}", recursive=True):
        if not dst.exists():
            shutil.copy(f, dst); restored += 1; print("resumed <-", f)
for f in glob.glob("/kaggle/input/**/keep_ckpts/*.slim.pt", recursive=True):
    d = KEEP / os.path.basename(f)
    if not d.exists():
        shutil.copy(f, d); restored += 1
PERIMG = {m: next(iter(glob.glob(f"/kaggle/input/**/perimg_{m}.csv", recursive=True)),
                  None) for m in "abc"}
_have = ",".join(k for k, v in PERIMG.items() if v) or "none"
print(f"restored {restored} artefact(s); attached perimg CSVs: {_have}", flush=True)


# %% ==========================================================================
# CELL 5 -- the locked PanNuke environment, then import the engine
#           (config_seg builds its singleton at import time -> env comes FIRST)
# =============================================================================
BASE_ENV = {
    "BJEPA_DATASETS":        "pannuke",
    "BJEPA_METHODS":         "bjepa_fm",
    "BJEPA_REGIMES":         "dora",
    "BJEPA_DECODER":         DECODER,
    "BJEPA_SELECT_METRIC":   SELECT_METRIC,
    "BJEPA_FT_EPOCHS":       str(FT_EPOCHS),
    "BJEPA_FT_BATCH":        "8",
    "BJEPA_BUDGETS":         "0",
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
    "PANNUKE_MAX_TRAIN":     str(PANNUKE_MAX_TRAIN),
    "PANNUKE_MAX_TEST":      str(PANNUKE_MAX_TEST),
    "BJEPA_RESTORE_CACHE":   "0",
}
for k, v in BASE_ENV.items():
    os.environ[k] = v

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from skimage.segmentation import find_boundaries

import config_seg, seg_data, seg_eval, phase2_bench
from config_seg import scfg
from bjepa.config import cfg
from bjepa.models.segmodel import default_arch
from bjepa.hv import hv_to_instances
from bjepa.postprocess import to_instances
from bjepa.runtime import DEVICE
from bjepa.seeding import seed_everything
from bjepa import metrics as M

config_seg.apply_ssl_overrides(cfg)
cfg.save_every_sec = 900
print("state root  :", cfg.state_root, flush=True)

# ---- load the three canonical folds ONCE and rotate them ourselves ---------
# seg_data.get_eval_splits("pannuke") returns only ONE assignment
# (F0 train / F1 val / F2 test).  The reference protocol rotates it, so we call
# get_pannuke_folds directly and build the rotation here.  No engine edit.
t0 = time.time()
FOLDS_DATA = [f for f in seg_data.get_pannuke_folds(3, 0) if f]
print(f"[data] loaded {len(FOLDS_DATA)} fold(s) in {time.time() - t0:.0f}s: "
      f"{[len(f) for f in FOLDS_DATA]} images", flush=True)
assert len(FOLDS_DATA) >= 3, (
    "PanNuke needs THREE local .npy folds for the reference 3-fold protocol. "
    "Fewer were found, which makes the engine stream ~3000 patches from "
    "HuggingFace instead -- a different, smaller dataset. Attach fold1/2/3.")

_rgb0, _inst0 = FOLDS_DATA[0][0].load()
_tiles = len(seg_data.tile_coords(_rgb0.shape[0], _rgb0.shape[1],
                                  scfg.tile, scfg.stride))
print(f"[data] image={_rgb0.shape} {_rgb0.dtype}  nuclei[img0]="
      f"{len(np.unique(_inst0)) - 1}  tiles/image={_tiles}")
print(f"[data] kind={scfg.kind('pannuke')}  post={scfg.post_params('pannuke')}")
print(f"[data] HV: marker_thr={scfg.hv_marker_thr} min_size={scfg.hv_min_size} "
      f"grad_ksize={scfg.hv_grad_ksize}")
_n_tr = len(FOLDS_DATA[0])
print(f"\n[data] SCALE CHECK -- train fold holds {_n_tr} images "
      f"=> {_n_tr * _tiles} tiles/epoch, {(_n_tr * _tiles) // scfg.ft_batch} "
      f"steps/epoch at batch {scfg.ft_batch}.")
print(f"[data]   reported '~2,600 train tiles/fold' (~{2600 // _tiles} "
      f"images). You are at {_n_tr * _tiles} tiles.")
print(f"[data]   -> rough ladder cost {(_n_tr * _tiles) / 10500 * 3.0:.1f} h "
      f"per fold-method, {(_n_tr * _tiles) / 10500 * 3.0 * 6:.1f} h for all 6.",
      flush=True)


def rotation(k):
    """Canonical PanNuke split k: train=F_k, val=F_(k+1), test=F_(k+2)."""
    return (FOLDS_DATA[k % 3], FOLDS_DATA[(k + 1) % 3], FOLDS_DATA[(k + 2) % 3])


# ---- Macenko stain reference: always fit on the TRAIN fold -----------------
# CRITICAL.  bjepa.stain.get_normalizer is a PROCESS-WIDE singleton, "fit once
# ... until reset".  phase2_bench.run() resets it per dataset and builds TRAIN
# first, so the reference is a TRAINING image.  This script scores checkpoints
# (CELL 8b) before it trains (CELL 9); without priming, FullImageDataset(test)
# would claim the singleton and pin the reference to a TEST image for the whole
# session -- which mis-evaluates every pre-trained checkpoint and leaks test
# stain statistics into any training that follows.  (On GlaS this cost 0.157
# AJI; PanNuke is far more stain-diverse and proved insensitive, but correct is
# correct.)  Called again per fold so each CV fold uses its own train fold.
from bjepa.stain import reset_normalizer, get_normalizer      # noqa: E402


def prime_stain(train_samples, tag=""):
    reset_normalizer()
    ref, _ = train_samples[0].load()
    get_normalizer(reference_uint8=ref)
    print(f"[stain] Macenko reference re-fitted on TRAIN{tag} image 0 "
          f"({len(train_samples)} imgs)", flush=True)


print("SANITY OK", flush=True)


# %% ==========================================================================
# CELL 6 -- object-level Hausdorff + centroid-matched detection F1, self-tested
# =============================================================================
#  (1) object_hausdorff -- identical to kaggle_glas_final.py CELL 6.  For each
#      object take the MAXIMUM symmetric boundary distance to its
#      maximum-overlap counterpart, area-weight, and average both directions;
#      objects with no overlap fall back to the nearest counterpart.
#      On PanNuke it is reported as an additional metric.
#
#  (2) det_f1 -- CENTROID-matched detection F1, the HoVer-Net / CellViT / NuLite
#      convention.  object_f1 is IoU-matched and is a different metric.
#      Method: Hungarian assignment on the centroid distance matrix, then drop
#      pairs further apart than `radius` -- HoVer-Net's pair_coordinates(setA,
#      setB, radius) in metrics/stats_utils.py.
#      The matching radius is DET_F1_RADIUS; the full sweep
#        is printed and saved.  Check which radius the study you compare with
#        uses before pasting a number.
# -----------------------------------------------------------------------------
def _obj_boundaries(inst):
    out = {}
    ids = np.unique(inst)
    for i in ids[ids != 0]:
        m = inst == i
        b = find_boundaries(m, mode="inner")
        ys, xs = np.nonzero(b)
        if ys.size == 0:
            ys, xs = np.nonzero(m)
        c = np.stack([ys, xs], axis=1).astype(np.float64)
        out[int(i)] = (c, cKDTree(c), int(m.sum()))
    return out


def _haus(a, b):
    ca, ta, _ = a
    cb, tb, _ = b
    return float(max(tb.query(ca, k=1)[0].max(), ta.query(cb, k=1)[0].max()))


def _directed_obj_haus(A, B, A_bnd, B_bnd, A_ids):
    total = float(sum(A_bnd[i][2] for i in A_ids))
    if total <= 0 or not B_bnd:
        return float("nan")
    acc = 0.0
    for i in A_ids:
        ov = B[A == i]
        ov = ov[ov != 0]
        if ov.size:
            lab, cnt = np.unique(ov, return_counts=True)
            h = _haus(A_bnd[i], B_bnd[int(lab[int(np.argmax(cnt))])])
        else:
            h = min(_haus(A_bnd[i], B_bnd[j]) for j in B_bnd)
        acc += (A_bnd[i][2] / total) * h
    return acc


def object_hausdorff(gt, pred):
    gt   = M.remap_label(np.asarray(gt,   dtype=np.int32))
    pred = M.remap_label(np.asarray(pred, dtype=np.int32))
    if gt.max() == 0 or pred.max() == 0:
        return float("nan")
    G, S = _obj_boundaries(gt), _obj_boundaries(pred)
    return float(0.5 * (_directed_obj_haus(gt, pred, G, S, sorted(G))
                        + _directed_obj_haus(pred, gt, S, G, sorted(S))))


def _centroids(inst):
    ids = np.unique(inst)
    ids = ids[ids != 0]
    if ids.size == 0:
        return np.empty((0, 2))
    cs = ndi.center_of_mass(np.ones_like(inst, dtype=np.uint8), inst, ids)
    return np.asarray(cs, dtype=np.float64).reshape(-1, 2)


def det_f1(gt, pred, radius=12.0):
    """Centroid-matched detection F1 (HoVer-Net convention)."""
    g, p = _centroids(np.asarray(gt, np.int32)), _centroids(np.asarray(pred, np.int32))
    ng, npd = len(g), len(p)
    if ng == 0 and npd == 0:
        return {"f1": 1.0, "precision": 1.0, "recall": 1.0, "tp": 0, "fp": 0, "fn": 0}
    if ng == 0 or npd == 0:
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0,
                "tp": 0, "fp": npd, "fn": ng}
    D = cdist(g, p)
    ri, ci = linear_sum_assignment(D)
    tp = int((D[ri, ci] <= radius).sum())
    fp, fn = npd - tp, ng - tp
    prec = tp / (tp + fp + 1e-9)
    rec = tp / (tp + fn + 1e-9)
    return {"f1": float(2 * prec * rec / (prec + rec + 1e-9)),
            "precision": float(prec), "recall": float(rec),
            "tp": tp, "fp": fp, "fn": fn}


# ---- self-tests: fail fast rather than publish a wrong metric --------------
def _disk(h, w, cy, cx, r, lab=1):
    yy, xx = np.mgrid[0:h, 0:w]
    m = np.zeros((h, w), np.int32)
    m[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = lab
    return m

_a = _disk(160, 160, 80, 80, 30)
assert object_hausdorff(_a, _a) == 0.0
_h = object_hausdorff(_a, _disk(160, 160, 80, 92, 30))
assert abs(_h - 12.0) <= 1.5, f"shifted-disk Hausdorff should be ~12, got {_h:.2f}"
_c, _d = _disk(200, 200, 100, 100, 30), _disk(200, 200, 104, 107, 26)
assert object_hausdorff(_c, _d) >= M.hd95(_d > 0, _c > 0) - 1e-6, \
    "single-object Obj-Haus must be >= HD-95"
assert np.isnan(object_hausdorff(_a, np.zeros_like(_a)))

# a synthetic nuclei field: 3 matched + 1 missed GT + 1 spurious prediction
_g = np.zeros((200, 200), np.int32)
_p = np.zeros((200, 200), np.int32)
for _i, (_y, _x) in enumerate([(40, 40), (40, 120), (120, 40), (120, 120)], 1):
    _g = np.where(_disk(200, 200, _y, _x, 9) > 0, _i, _g)
for _i, (_y, _x) in enumerate([(42, 41), (40, 123), (121, 42), (175, 175)], 1):
    _p = np.where(_disk(200, 200, _y, _x, 9) > 0, _i, _p)
_r = det_f1(_g, _p, radius=12.0)
assert (_r["tp"], _r["fp"], _r["fn"]) == (3, 1, 1), _r
assert abs(_r["f1"] - 0.75) < 1e-6, _r          # 2*3 / (2*3 + 1 + 1)
# tolerance, not equality: the 1e-9 smoothing in prec/rec keeps a perfect match
# a hair under 1.0, which is harmless but is NOT exactly 1.0
assert abs(det_f1(_g, _g)["f1"] - 1.0) < 1e-6
assert det_f1(_g, _p, radius=1.0)["tp"] == 0    # radius smaller than every offset
assert det_f1(_g, np.zeros_like(_g))["f1"] == 0.0   # empty -> exact 0 branch
print(f"[selftest] object_hausdorff OK (shifted-disk {_h:.2f}, exp 12) | "
      f"det_f1 OK (tp/fp/fn 3/1/1, F1 {_r['f1']:.3f}, radius-sensitive, "
      f"empty->0)", flush=True)


# %% ==========================================================================
# CELL 7 -- eval mirroring seg_eval.evaluate_native's HV branch
# =============================================================================
# PanNuke + an HV head takes evaluate_native's HV path: ONE id-only forward
# (HV channels are direction-sensitive, so D4 TTA is not applied to them), then
# hv_to_instances.  This reproduces that exactly and additionally records
# Obj-Haus and Det-F1.
def predict_and_score(model, samples, max_images=None, with_objhaus=True,
                      with_detf1=True, marker_thr=None, min_size=None, tag=""):
    ds = seg_data.FullImageDataset(samples, max_images=max_images)
    win = seg_eval._make_window(scfg.tile)
    pp = dict(scfg.post_params("pannuke"))
    fill_hole_max = pp.pop("fill_hole_max", 0)
    speck_min     = pp.pop("speck_min", 0)
    mthr = scfg.hv_marker_thr if marker_thr is None else float(marker_thr)
    msz  = scfg.hv_min_size  if min_size  is None else int(min_size)
    use_hv = getattr(model, "hv_head", None) is not None

    keys = ("dice", "iou", "object_dice", "object_f1", "aji", "bpq", "dq", "sq",
            "hd95", "obj_haus", "det_f1", "det_prec", "det_rec", "n_pred", "n_gt")
    rows = {k: [] for k in keys}
    for r in DET_F1_SWEEP:
        rows[f"det_f1_r{r:g}"] = []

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
            else:                                   # (a) phikon probe: watershed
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
            if with_detf1:
                d = det_f1(gt, inst, DET_F1_RADIUS)
                rows["det_f1"].append(d["f1"]); rows["det_prec"].append(d["precision"])
                rows["det_rec"].append(d["recall"])
                for r in DET_F1_SWEEP:
                    rows[f"det_f1_r{r:g}"].append(det_f1(gt, inst, r)["f1"])
            else:
                for k in ("det_f1", "det_prec", "det_rec"):
                    rows[k].append(float("nan"))
                for r in DET_F1_SWEEP:
                    rows[f"det_f1_r{r:g}"].append(float("nan"))
            rows["n_pred"].append(float(len(np.unique(inst)) - 1))
            rows["n_gt"].append(float(len(np.unique(gt)) - 1))
            if (i + 1) % 100 == 0:
                print(f"    {tag} {i + 1}/{len(ds)} imgs "
                      f"({time.time() - t0:.0f}s)", flush=True)
    agg = {k: float(np.nanmean(v)) if len(v) else float("nan")
           for k, v in rows.items()}
    agg["_per_image"] = rows
    return agg


# %% ==========================================================================
# CELL 8 -- model build / slim checkpoints / row bookkeeping
# =============================================================================
def build(method, decoder=DECODER, adapter=None, hv=None):
    os.environ["BJEPA_DECODER"] = decoder
    arch = default_arch()
    assert arch["decoder"] == decoder, arch
    fm = {"adapter": adapter} if adapter is not None else None
    enable_hv = USE_HV if hv is None else bool(hv)
    if method == "phikon":
        enable_hv = False                      # a frozen probe has no fused feats
    m = phase2_bench.build_model(method, "dora", arch, None, None,
                                 fm_adapter=fm, enable_hv=enable_hv).to(DEVICE)
    return m, arch


def n_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def slim_state(model):
    tk = {n for n, p in model.named_parameters() if p.requires_grad}
    sd = model.state_dict()
    return {k: v.detach().cpu() for k, v in sd.items()
            if (k in tk) or (not k.startswith("encoder."))}


def load_adapter():
    p = Path(STATE, "stage1_ssl", "adapted_phikon.pt")
    if not p.exists():
        return None
    return torch.load(p, map_location="cpu", weights_only=False).get("adapter")


def load_rows(path):
    # a bare DataFrame(), not DataFrame(columns=["tag"]) -- seeding a "tag" column
    # here leaves an all-NaN "tag" column in the checkpoint CSV, whose rows are
    # keyed on "ckpt" instead.  Every caller guards on len() first.
    return pd.read_csv(path) if Path(path).exists() else pd.DataFrame()


def append_row(path, row):
    df = load_rows(path)
    pd.concat([df, pd.DataFrame([row])], ignore_index=True).to_csv(path, index=False)


def metric_row(agg, extra):
    pi = agg["_per_image"]
    row = dict(extra)
    row.update({"semantic_dice": agg["dice"], "iou": agg["iou"],
                "object_dice": agg["object_dice"], "object_f1": agg["object_f1"],
                "aji": agg["aji"], "bpq": agg["bpq"], "dq": agg["dq"],
                "sq": agg["sq"], "hd95": agg["hd95"],
                "obj_haus": agg["obj_haus"], "det_f1": agg["det_f1"],
                "det_precision": agg["det_prec"], "det_recall": agg["det_rec"],
                "mean_pred": agg["n_pred"], "mean_gt": agg["n_gt"]})
    for r in DET_F1_SWEEP:
        row[f"det_f1_r{r:g}"] = agg[f"det_f1_r{r:g}"]
    for m_ in ("bpq", "aji", "object_dice", "det_f1", "obj_haus"):
        row[f"per_image_{m_}"] = json.dumps([float(x) for x in pi[m_]])
    return row


# %% ==========================================================================
# CELL 8b -- score checkpoints you ALREADY HAVE (no training, ~12 min each)
#            -> Det-F1 (M1) and Obj-Haus for PanNuke, available today.
# =============================================================================
def sniff_ckpt(sd):
    """Recover the architecture from the tensors (same routine as the GlaS run):
       U-Net -> head.stem1.* ; CellVTA -> head.inject.* ; SegFormer -> head.fuse.*
       Phikon -> encoder.model.* ; DoRA -> encoder.*.m ; rank = A.shape[0]
       HV head -> hv_head.*
       (a) frozen probe -> PhikonProbe is a DIFFERENT module tree: teacher.* plus
       top-level sem./bnd. convs, with no encoder.* or head.* at all."""
    ks = list(sd)
    probe = (any(k.startswith("teacher.") for k in ks)
             and "sem.weight" in ks and "bnd.weight" in ks)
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
        for k in ("model", "slim", "state_dict"):
            if k in payload and isinstance(payload[k], dict):
                return payload[k], payload
        if payload and all(hasattr(v, "shape") for v in payload.values()):
            return payload, {}
    raise ValueError("unrecognised checkpoint layout")


def score_checkpoint(path, test_samples):
    name = os.path.basename(str(path))
    done = load_rows(CKPT_CSV)
    if len(done) and name in set(done["ckpt"].astype(str)):
        print(f"[ckpt] skip {name} (already scored)", flush=True)
        return None
    t0 = time.time()
    sd, payload = _state_of(torch.load(path, map_location="cpu", weights_only=False))
    info = sniff_ckpt(sd)
    print(f"\n[ckpt] {name}  ({os.path.getsize(path) / 1e9:.2f} GB, "
          f"{time.time() - t0:.0f}s to load)")
    print(f"[ckpt]   detected: backbone={info['backbone']} decoder={info['decoder']} "
          f"peft={info['peft']} rank={info['rank']} hv={info['hv']} "
          f"probe={info['probe']} tensors={info['n_keys']}")
    if payload.get("epoch") is not None or payload.get("extra"):
        print(f"[ckpt]   provenance: epoch={payload.get('epoch')} "
              f"extra={payload.get('extra')}")
    if info["backbone"] != "phikon":
        print("[ckpt]   SKIP: non-Phikon backbone.", flush=True)
        return None

    method = "phikon" if info["probe"] else "bjepa_fm"
    if info["probe"]:
        print("[ckpt]   NOTE: a frozen linear probe -> watershed path, no HV.")
    else:
        alpha = CKPT_DEFAULT_ALPHA
        for frag, a in CKPT_ALPHA.items():
            if frag in name:
                alpha = float(a)
        cfg.lora_rank, cfg.lora_alpha = int(info["rank"]), float(alpha)
        print(f"[ckpt]   rank={cfg.lora_rank} alpha={cfg.lora_alpha} "
              f"(alpha is ASSUMED -- not stored; see CKPT_ALPHA)")

    model, _ = build(method, info["decoder"] or DECODER, hv=info["hv"])
    res = model.load_state_dict(sd, strict=False)
    assert not res.unexpected_keys, \
        f"{name}: {len(res.unexpected_keys)} unexpected keys, e.g. {res.unexpected_keys[:3]}"
    tk = {n for n, p in model.named_parameters() if p.requires_grad}
    absent = sorted(tk - set(sd))
    assert not absent, (f"{name}: {len(absent)} trainable tensors missing "
                        f"(e.g. {absent[:3]}) -- architecture mismatch")
    print(f"[ckpt]   loaded OK: {len(tk)} trainable tensors present, 0 unexpected",
          flush=True)
    del sd, payload

    agg = predict_and_score(model, test_samples, max_images=CKPT_MAX_TEST,
                            with_objhaus=RUN_OBJ_HAUS, with_detf1=RUN_DET_F1,
                            tag=f"ckpt:{name}")
    row = metric_row(agg, {"ckpt": name, "path": str(path),
                           "decoder": info["decoder"], "peft": info["peft"],
                           "rank": info["rank"], "hv": info["hv"],
                           "n_test": min(CKPT_MAX_TEST or len(test_samples),
                                         len(test_samples))})
    append_row(CKPT_CSV, row)
    flag = "" if agg["object_dice"] >= CKPT_MIN_OBJDICE else \
        "   <== SUSPECT: check the assumed alpha / rank"
    print(f"[ckpt] {name}: obj={agg['object_dice']:.4f} aji={agg['aji']:.4f} "
          f"bpq={agg['bpq']:.4f} hd95={agg['hd95']:.2f} "
          f"DET-F1={agg['det_f1']:.4f} OBJ-HAUS={agg['obj_haus']:.2f}{flag}",
          flush=True)
    del model
    torch.cuda.empty_cache()
    return row


if RUN_SCORE_CKPTS:
    train_f0, _, test_f2 = rotation(0)   # F2 = the test fold of split 0
    # the attached checkpoints were trained on a train fold, so score them under
    # a TRAIN-fitted reference -- never let FullImageDataset(test) claim it first
    prime_stain(train_f0, tag=" F0")
    cands = []
    for pat in ("/kaggle/input/**/*.best.ckpt", "/kaggle/input/**/*.latest.ckpt",
                "/kaggle/input/**/*.slim.pt", str(KEEP / "*.slim.pt")):
        cands += glob.glob(pat, recursive=True)
    # a *.latest.ckpt is only useful when its *.best.ckpt sibling is absent
    bests = {os.path.basename(c)[:-len(".best.ckpt")] for c in cands
             if c.endswith(".best.ckpt")}
    cands = [c for c in cands if not (c.endswith(".latest.ckpt") and
                                      os.path.basename(c)[:-len(".latest.ckpt")] in bests)]
    for p in CKPT_PATHS:
        assert os.path.exists(p), f"CKPT_PATHS entry does not exist: {p}"
        cands.append(p)
    # our own ladder slim files are already scored in CELL 9
    cands = [c for c in cands
             if not re.match(r"^pn_\w+_f\d_\w+\.slim\.pt$", os.path.basename(c))]
    cands = sorted(set(cands))
    print(f"\n[ckpt] {len(cands)} checkpoint(s) found to score:", flush=True)
    for c in cands:
        print("        ", c)
    if not cands:
        print("[ckpt] none attached -- upload e.g. results_pannuke_all/'NEW RUN'/"
              "qual_pannuke_v2/ckpts/b.best.ckpt to get Det-F1 + Obj-Haus "
              "without running the ladder.", flush=True)
    for c in cands:
        if not budget_ok(0.35, f"scoring {os.path.basename(c)}"):
            break
        try:
            score_checkpoint(c, test_f2)
        except Exception as ex:
            import traceback
            print(f"[ckpt] FAILED {os.path.basename(c)}: {ex}", flush=True)
            traceback.print_exc()
            torch.cuda.empty_cache()
    cfg.lora_rank, cfg.lora_alpha = 8, 16.0
    os.environ["BJEPA_DECODER"] = DECODER
    print(f"[ckpt] done, {elapsed():.2f} h elapsed", flush=True)


# %% ==========================================================================
# CELL 9 -- R1: the canonical 3-fold ladder for (b) and (c), one fold at a time
# =============================================================================
CURVES = {}


def _patched_fast_val(orig, key):
    """Capture the per-epoch validation curve for free (closes D3)."""
    def wrapper(model, val_loader):
        out = orig(model, val_loader)
        CURVES.setdefault(key, []).append(float(out.get("dice", float("nan"))))
        return out
    return wrapper


def run_fold(method, k, est_hours=3.0):
    tag = f"pn_{method}_f{k}_{DECODER}"
    slim_path = KEEP / f"{tag}.slim.pt"
    prev = load_rows(LADDER_CSV)
    if len(prev) and tag in set(prev["tag"].astype(str)):
        print(f"[ladder] skip {tag} (already in {LADDER_CSV.name})", flush=True)
        return None

    adapter = load_adapter() if method == "bjepa_fm_ssl" else None
    if method == "bjepa_fm_ssl" and adapter is None:
        print(f"[ladder] SKIP {tag}: no adapted_phikon.pt -> (c) unavailable",
              flush=True)
        return None

    train_s, val_s, test_s = rotation(k)
    prime_stain(train_s, tag=f" F{k}")      # per-fold reference, no CV leakage
    seed_everything(0)                                  # used seed 0
    val_sel = val_s
    if scfg.val_max and len(val_sel) > scfg.val_max:
        ridx = np.random.RandomState(7).permutation(len(val_sel))[:scfg.val_max]
        val_sel = [val_sel[i] for i in sorted(ridx)]

    use_hv = USE_HV and method in ("bjepa_fm", "bjepa_fm_ssl")
    train_ds = seg_data.TiledSegDataset(train_s, train=True, label_budget=0,
                                        seed=0, with_hv=use_hv)
    val_ds   = seg_data.TiledSegDataset(val_sel, train=False, seed=100)
    train_ld = phase2_bench._loader(train_ds, scfg.ft_batch, True)
    val_ld   = phase2_bench._loader(val_ds, scfg.ft_batch, False)

    model, _ = build(method, DECODER, adapter, hv=use_hv)
    print(f"\n[ladder] {tag}: split {k} -> train F{k}({len(train_s)}) "
          f"val F{(k + 1) % 3}({len(val_s)}) test F{(k + 2) % 3}({len(test_s)}); "
          f"{len(train_ds)} tiles, {FT_EPOCHS} ep, HV={use_hv}, "
          f"enh_loss={scfg.use_enhanced_loss}, trainable="
          f"{n_trainable(model) / 1e6:.2f}M", flush=True)

    if slim_path.exists():
        r = model.load_state_dict(torch.load(slim_path, map_location="cpu")["slim"],
                                  strict=False)
        assert not r.unexpected_keys, r.unexpected_keys[:5]
        print(f"[ladder] restored slim weights <- {slim_path.name} (no retrain)",
              flush=True)
    else:
        if not budget_ok(est_hours, tag):
            del model
            torch.cuda.empty_cache()
            return None
        ck  = str(Path(STATE, "stage2_bench", f"{tag}.latest.ckpt"))
        bst = str(Path(STATE, "stage2_bench", f"{tag}.best.ckpt"))
        orig_fv = phase2_bench._fast_val
        phase2_bench._fast_val = _patched_fast_val(orig_fv, tag)
        t0 = time.time()
        try:
            best = phase2_bench._train(
                model, train_ld, val_ld, regime="dora", kind="nuclei",
                dataset="pannuke", epochs=FT_EPOCHS, select_metric=SELECT_METRIC,
                verbose_tag=tag, ckpt_path=ck, best_path=bst)
        finally:
            phase2_bench._fast_val = orig_fv
        print(f"[ladder] trained in {(time.time() - t0) / 60:.1f} min, "
              f"best val {SELECT_METRIC}={best:.4f}", flush=True)
        torch.save({"slim": slim_state(model), "tag": tag, "best_val": float(best)},
                   slim_path)
        if CURVES.get(tag):
            pd.DataFrame({"epoch": range(1, len(CURVES[tag]) + 1),
                          "val_dice": CURVES[tag]}).to_csv(
                OUT / f"curve_{tag}.csv", index=False)
        for p in (ck, bst):
            try:
                os.remove(p)
            except OSError:
                pass

    agg = predict_and_score(model, test_s, with_objhaus=RUN_OBJ_HAUS,
                            with_detf1=RUN_DET_F1, tag=tag)
    row = metric_row(agg, {"tag": tag, "method": method, "fold": k,
                           "config": "default", "decoder": DECODER,
                           "enh": ENH_LOSS, "n_train": len(train_s),
                           "n_test": len(test_s),
                           "marker_thr": scfg.hv_marker_thr,
                           "min_size": scfg.hv_min_size})
    append_row(LADDER_CSV, row)
    print(f"[ladder] {tag}: sem={agg['dice']:.4f} obj={agg['object_dice']:.4f} "
          f"aji={agg['aji']:.4f} bpq={agg['bpq']:.4f} hd95={agg['hd95']:.2f} "
          f"det_f1={agg['det_f1']:.4f} obj_haus={agg['obj_haus']:.2f}", flush=True)

    if LADDER_ALSO_TUNED and use_hv:
        mt, ms = HV_TUNED
        agg_t = predict_and_score(model, test_s, with_objhaus=False,
                                  with_detf1=RUN_DET_F1, marker_thr=mt,
                                  min_size=ms, tag=f"{tag}:tuned")
        append_row(LADDER_CSV, metric_row(agg_t, {
            "tag": f"{tag}_tuned", "method": method, "fold": k,
            "config": "tuned", "decoder": DECODER, "enh": ENH_LOSS,
            "n_train": len(train_s), "n_test": len(test_s),
            "marker_thr": mt, "min_size": ms}))
        print(f"[ladder] {tag} TUNED (marker {mt}, min-size {ms}): "
              f"bpq={agg_t['bpq']:.4f} ({agg_t['bpq'] - agg['bpq']:+.4f}) "
              f"aji={agg_t['aji']:.4f} ({agg_t['aji'] - agg['aji']:+.4f})",
              flush=True)

    del model
    torch.cuda.empty_cache()
    return row


if RUN_LADDER:
    _per_unit = max(0.8, (_n_tr * _tiles) / 10500 * 3.0)
    for _m in LADDER_METHODS:
        for _k in FOLDS:
            run_fold(_m, _k, est_hours=_per_unit)
    print(f"\n[ladder] done, {elapsed():.2f} h elapsed", flush=True)


# %% ==========================================================================
# CELL 10 -- T4: Optuna TPE search on a reduced PanNuke proxy
# =============================================================================
if RUN_H2 and budget_ok(4.5, "T4 Optuna H2"):
    try:
        import optuna
    except ModuleNotFoundError:
        os.system("pip -q install optuna")
        import optuna
    from bjepa.bench import evaluate

    PROXY_TRAIN, PROXY_EP, N_TRIALS = 300, 8, 20
    tr_s, val_s, _te = rotation(0)
    tr_s = tr_s[:PROXY_TRAIN]
    val_s = val_s[:64]
    tr_ld = phase2_bench._loader(
        seg_data.TiledSegDataset(tr_s, train=True, seed=0, with_hv=USE_HV),
        scfg.ft_batch, True)
    val_ld = phase2_bench._loader(
        seg_data.TiledSegDataset(val_s, train=False, seed=100), scfg.ft_batch, False)
    print(f"[H2] proxy: {len(tr_s)} train / {len(val_s)} val imgs, "
          f"{PROXY_EP} ep, {N_TRIALS} trials", flush=True)

    def objective(trial):
        r = trial.suggest_categorical("lora_rank", [4, 8, 16])
        cfg.lora_rank, cfg.lora_alpha = r, 2.0 * r
        cfg.ft_base_lr = trial.suggest_float("ft_base_lr", 2e-5, 3e-4, log=True)
        cfg.ft_dec_lr  = trial.suggest_float("ft_dec_lr", 1e-4, 2e-3, log=True)
        scfg.boundary_dou_weight  = trial.suggest_float("bdou_w", 0.0, 0.6)
        scfg.cldice_weight        = trial.suggest_float("cldice_w", 0.0, 0.3)
        scfg.tversky_alpha_nuclei = trial.suggest_float("tv_alpha", 0.2, 0.6)
        torch.manual_seed(0); np.random.seed(0)
        model, _ = build("bjepa_fm", DECODER, hv=USE_HV)
        try:
            phase2_bench._train(model, tr_ld, val_ld, regime="dora", kind="nuclei",
                                dataset="pannuke", epochs=PROXY_EP,
                                select_metric="dice", verbose_tag=f"h2_t{trial.number}")
            m = evaluate(model, val_ld, "nuclei")
            score = float(m.get("aji", float("nan")))
        finally:
            del model
            torch.cuda.empty_cache()
        print(f"[H2] trial {trial.number}: rank={r} val_AJI={score:.4f}", flush=True)
        return score

    study = optuna.create_study(direction="maximize", study_name="pannuke_h2",
                                sampler=optuna.samplers.TPESampler(seed=0),
                                storage="sqlite:////kaggle/working/pannuke_h2.db",
                                load_if_exists=True)
    study.optimize(objective, n_trials=N_TRIALS, catch=(Exception,))
    print("BEST val AJI:", study.best_value)
    print("BEST params :", study.best_params)
    json.dump({"best_value": study.best_value, "best_params": study.best_params},
              open(OUT / "pannuke_h2_best.json", "w"), indent=2)
    cfg.lora_rank, cfg.lora_alpha = 8, 16.0
    print("[H2] >>> tuning table PanNuke/H2 row: rank "
          f"{study.best_params.get('lora_rank')}, boundary "
          f"{study.best_params.get('bdou_w', float('nan')):.2f}, Tversky "
          f"{study.best_params.get('tv_alpha', float('nan')):.2f} "
          f"(proxy {study.best_value:.3f})", flush=True)


# %% ==========================================================================
# CELL 11 -- D4: McNemar exact test on paired per-image bPQ
# =============================================================================
if RUN_MCNEMAR:
    from scipy.stats import binomtest

    def perimg_from_ladder(method):
        df = load_rows(LADDER_CSV)
        if not len(df) or "method" not in df.columns:
            return None
        if "config" in df.columns:
            df = df[df.config == "default"]          # never mix operating points
        sel = df[df.method == method].sort_values("fold")
        if sel.empty:
            return None
        return np.concatenate([np.array(json.loads(x))
                               for x in sel["per_image_bpq"]])

    V, src = {}, {}
    for key, meth in (("b", "bjepa_fm"), ("c", "bjepa_fm_ssl")):
        v = perimg_from_ladder(meth)
        if v is not None:
            V[key], src[key] = v, "this run (3-fold concat)"
    for key in "abc":                       # fall back to the attached CSVs
        if key not in V and PERIMG.get(key):
            V[key] = pd.read_csv(PERIMG[key])["bpq"].values
            src[key] = os.path.basename(PERIMG[key])

    if len(V) < 2:
        print("[D4] need two methods' per-image bPQ -- run CELL 9 or attach the "
              "perimg_{a,b,c}.csv files. Skipping.", flush=True)
    else:
        def mcnemar(lo, hi, tau):
            sl, sh = (lo >= tau).astype(int), (hi >= tau).astype(int)
            b01 = int(((sl == 0) & (sh == 1)).sum())
            b10 = int(((sl == 1) & (sh == 0)).sum())
            n = b01 + b10
            p = 1.0 if n == 0 else binomtest(min(b01, b10), n, 0.5,
                                             alternative="two-sided").pvalue
            return b01, b10, n, p

        lines = ["# PanNuke -- S3 McNemar exact test (paired, success = bPQ >= tau)",
                 "", "Sources: " + "; ".join(f"{k}={v}" for k, v in src.items()), ""]
        print("\n[D4] McNemar (paired per-image bPQ)")
        for tau in (0.4, 0.5, 0.6):
            lines += [f"## tau = {tau}", "",
                      "| pair | discordant (0->1 / 1->0) | n_disc | p |",
                      "|---|---|---|---|"]
            for hi, lo in (("c", "b"), ("c", "a"), ("b", "a")):
                if hi in V and lo in V:
                    n = min(len(V[hi]), len(V[lo]))
                    b01, b10, nd, p = mcnemar(V[lo][:n], V[hi][:n], tau)
                    tagp = "OK" if p < 0.05 else "NS"
                    lines.append(f"| {hi} vs {lo} | {b01} / {b10} | {nd} | "
                                 f"{p:.4f} {tagp} |")
                    print(f"     tau={tau}  {hi} vs {lo}: {b01}/{b10} "
                          f"n={nd} p={p:.4f} {tagp}")
            lines.append("")
        (OUT / "pannuke_s3_mcnemar.md").write_text("\n".join(lines), encoding="utf-8")
        print(f"[D4] wrote {OUT / 'pannuke_s3_mcnemar.md'}", flush=True)


# %% ==========================================================================
# CELL 12 -- Fig. 2 panel: figs/sample_pannuke.png  (F1, blocks compilation)
# =============================================================================
if RUN_FIGURE:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, _, te = rotation(0)
    pick = 0
    for i in range(min(200, len(te))):
        _r, _i = te[i].load()
        if 15 <= len(np.unique(_i)) - 1 <= 45:     # a readable nuclei density
            pick = i
            break
    rgb, inst = te[pick].load()
    ov = rgb.copy()
    ov[find_boundaries(inst > 0, mode="outer")] = [255, 0, 0]
    for lab in np.unique(inst):
        if lab:
            ov[find_boundaries(inst == lab, mode="inner")] = [255, 255, 0]

    fig, ax = plt.subplots(1, 2, figsize=(8, 4.1))
    ax[0].imshow(rgb); ax[0].set_title("PanNuke (H&E)", fontsize=9)
    ax[1].imshow(ov);  ax[1].set_title(
        f"instance contours (n={len(np.unique(inst)) - 1})", fontsize=9)
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(FIGS / "sample_pannuke.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] wrote {FIGS / 'sample_pannuke.png'} (test image #{pick})",
          flush=True)


# %% ==========================================================================
# CELL 13 -- R1 for free: the error bars already recoverable from the log
# =============================================================================
if RUN_FREE_BARS:
    C_FOLDS = {"semantic_dice": [.8354, .8441, .8317], "iou": [.7322, .7437, .7302],
               "object_dice": [.7954, .7966, .7863], "aji": [.6424, .6436, .6331],
               "bpq": [.6121, .6164, .6033], "hd95": [25.39, 23.87, 25.16]}
    B_FOLDS = {"bpq": [.6196, .6192, .6123]}
    print("\n" + "=" * 78)
    print("  R1 -- stored per-fold values")
    print("=" * 78)
    print("  (c) bjepa_fm_ssl  [every fold]:")
    for k, v in C_FOLDS.items():
        v = np.array(v)
        print(f"    {k:14s} {v.mean():8.4f} $\\pm$ {v.std(ddof=1):.4f}"
              f"     folds {list(np.round(v, 4))}")
    print("\n  (b) bjepa_fm      [bPQ per fold]:")
    for k, v in B_FOLDS.items():
        v = np.array(v)
        print(f"    {k:14s} {v.mean():8.4f} $\\pm$ {v.std(ddof=1):.4f}"
              f"     folds {list(np.round(v, 4))}")
    print(f"  => (b) 3-fold bPQ {np.mean(B_FOLDS['bpq']):.4f}")
    print("=" * 78, flush=True)


# %% ==========================================================================
# CELL 14 -- SUMMARY
# =============================================================================
print("\n" + "=" * 78)
print("  PanNuke SUMMARY   (elapsed %.2f h)" % elapsed())
print("=" * 78)

lad = load_rows(LADDER_CSV)
if len(lad) and "method" in lad.columns:
    show = [c for c in ("tag", "method", "fold", "config", "semantic_dice",
                        "object_dice", "aji", "bpq", "hd95", "det_f1", "obj_haus")
            if c in lad.columns]
    print(lad[show].to_string(index=False))
    dflt = lad[lad.config == "default"] if "config" in lad.columns else lad
    ref_vals = {"semantic_dice": (0.8397, 0.8371), "object_dice": (0.7933, 0.7928),
             "aji": (0.6398, 0.6397), "bpq": (0.6270, 0.6106),
             "hd95": (24.89, 24.81)}
    for meth, lbl, idx in (("bjepa_fm", "(b)", 0), ("bjepa_fm_ssl", "(c)", 1)):
        g = dflt[dflt.method == meth]
        if not len(g):
            continue
        print(f"\n  {lbl} {meth} -- mean +- fold-std over n={len(g)} fold(s)")
        for m_ in ("semantic_dice", "object_dice", "aji", "bpq", "hd95",
                   "det_f1", "obj_haus"):
            if m_ not in g.columns:
                continue
            v = g[m_].values.astype(float)
            sd = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
            ref = f"   reference {ref_vals[m_][idx]:.4f}" if m_ in ref_vals else ""
            print(f"    {m_:14s} {v.mean():8.4f} +- {sd:.4f}{ref}")
        if len(g) == 3:
            print(f"    -> PanNuke {lbl}: mean +- fold-std over three folds")

ck = load_rows(CKPT_CSV)
if len(ck) and "ckpt" in ck.columns:
    print("\n" + "-" * 78)
    print("  EXISTING CHECKPOINTS scored (single-fold diagnostics)")
    print("-" * 78)
    cc = [c for c in ("ckpt", "decoder", "rank", "hv", "n_test", "semantic_dice",
                      "object_dice", "aji", "bpq", "hd95", "det_f1", "obj_haus")
          if c in ck.columns]
    print(ck[cc].to_string(index=False))
    best = ck.loc[ck["bpq"].idxmax()]
    print(f"\n  best by bPQ: {best['ckpt']}")
    print(f"    Det-F1 (M1) at radius {DET_F1_RADIUS:g} px = "
          f"{float(best['det_f1']):.4f}")
    sweep = [(r, float(best[f"det_f1_r{r:g}"])) for r in DET_F1_SWEEP
             if f"det_f1_r{r:g}" in ck.columns]
    if sweep:
        print("    radius sweep: " +
              "  ".join(f"{r:g}px={v:.4f}" for r, v in sweep))
    print(f"    Obj-Haus = {float(best['obj_haus']):.2f} "
          f"(additional metric)")

print("\n  OUTPUTS in /kaggle/working:")
for f in (LADDER_CSV, CKPT_CSV, OUT / "pannuke_s3_mcnemar.md",
          OUT / "pannuke_h2_best.json", FIGS / "sample_pannuke.png"):
    print(("    OK  " if Path(f).exists() else "    --  ") + str(f))
for c in sorted(OUT.glob("curve_*.csv")):
    print("    OK  ", c)
print(f"    keep_ckpts/  {len(list(KEEP.glob('*.slim.pt')))} slim checkpoint(s)")
print("\n  NEXT: 'Save Version' -> output -> 'New Dataset', attach it next time; "
      "per-fold ladder progress, checkpoints and the Optuna study all resume.")
print("=" * 78, flush=True)
