# -*- coding: utf-8 -*-
# =============================================================================
#  B-JEPA  ---  GlaS runs  (Kaggle, single notebook, resumable)
# =============================================================================
#  Jobs on GlaS (Warwick-QU, 85 train / 80 test images):
#    * configuration (b) at three seeds, scored at native resolution with every
#      gland metric: semantic Dice, object Dice, object F1, AJI, bPQ, HD-95 and
#      the object-level Hausdorff distance of the GlaS challenge;
#    * H1: post-processing sweep (marker threshold x minimum size x semantic
#      threshold), chosen on validation images and reported on test images;
#    * scoring of any checkpoint attached under /kaggle/input (CELL 8b);
#    * optional extras (off by default): SegFormer and CellVTA decoders, and
#      co-training seeds at K = 8 and 16.
#
#  The Macenko stain reference is fitted on a training image before anything is
#  scored (prime_stain), and every entry point checks this (assert_stain_primed).
#  RUN_VERSION is part of every tag, checkpoint, cache and CSV name.
#
#  KAGGLE SETUP
#   1. Accelerator: GPU T4 or P100 (one GPU is used).
#   2. Internet: ON (Phikon-v2 is downloaded from Hugging Face).
#   3. Secrets: HF_TOKEN.
#   4. Inputs: (a) the engine folder (engine/ of this repository: bjepa_locator.py,
#      phase2_bench.py, B-JEPA/); (b) the GlaS dataset (any folder whose name
#      contains "glas" or that holds *_anno.bmp files); (c) optional: the output
#      of a previous run of this notebook, to resume; (d) optional: checkpoints
#      to score.
#   Run with "Save & Run All (Commit)".  Every stage resumes from the attached output.
#
#  TIME (T4): about 5 h for the default jobs (three seeds of 75-95 min, plus
#  evaluation and the H1 sweep).  Each optional extra adds 2.5-5 h.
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
# Version stamp, part of every tag, checkpoint, cache and CSV filename, so the
# outputs of runs with another version are never reused for "resume".
RUN_VERSION    = "v2"

SEEDS          = (0, 1, 2)      # the reference GlaS rows are 3-seed means
ENH_VARIANTS   = ("on",)        # "on" = canonical; add "off" for 
FT_EPOCHS      = 50             # / used 50
DECODER        = "unet"         # the locked GlaS decoder
SELECT_METRIC  = "object_dice"  # CRITICAL on GlaS -- pixel dice collapses instances

RUN_SCORE_CKPTS= True           # score checkpoints you ALREADY have -> Obj-Haus
                                # in ~8 min each, no training.  Runs FIRST.
RUN_TRAIN_B    = True           # (b) bjepa_fm, the row everything else needs
RUN_ENGINE_GATE= True           # verify our eval == engine evaluate_native (seed 0)
RUN_OBJ_HAUS   = True           # M2
RUN_H1_SWEEP   = True           # T3
RUN_FIGURE     = True           # F1

# --- RUN_SCORE_CKPTS settings ----------------------------------------------
# Any *.best.ckpt / *.latest.ckpt / *.slim.pt found under /kaggle/input is
# scored.  Upload the ones to score as a Kaggle dataset, e.g. the (b) checkpoint
# b.best.ckpt (1.24 GB), c.best.ckpt, the co-training model dsemi.best.ckpt or
# the H2-tuned btuned_s2.best.ckpt (rank 16 -> set its alpha below).
#
# The decoder, PEFT kind, adapter RANK and HV head are all auto-detected from the
# tensor names/shapes.  The LoRA/DoRA **alpha** cannot be recovered from weights,
# so it is assumed to be the engine default 16.0.  That is right for every run
# that did not override it; the H2 config used alpha=32 with rank 16.
# Map filename-substring -> alpha for any exception:
CKPT_ALPHA         = {"btuned": 32.0}
CKPT_DEFAULT_ALPHA = 16.0
CKPT_SAVE_MAPS     = True       # ~100 MB/ckpt, lets H1 re-run later without a GPU
CKPT_MIN_OBJDICE   = 0.70       # below this, warn loudly: the load is suspect
# Belt-and-braces: any extra checkpoint paths to score even if the auto-discovery
# glob misses them.  Auto-discovery already covers BOTH the real Kaggle mount
# (/kaggle/input/<slug>/b.best.ckpt) and the URL-style nesting you may have used
# (/kaggle/input/datasets/<user>/<slug>/b.best.ckpt) -- it is a recursive glob.
CKPT_PATHS = [
    # "/kaggle/input/bjepa-fm-best-glas/b.best.ckpt",
]
# Pin the GlaS folder here if auto-detection ever picks the wrong dataset.
GLAS_OVERRIDE = ""              # e.g. "/kaggle/input/glasmiccai2015-gland-segmentation"

RUN_SEGFORMER  = False          # B1  (+ ~3.5 h)  decoder confound at n=3
RUN_CELLVTA    = False          # B2  (+ ~2.5 h)  pairs with B1
RUN_SEMI_SEEDS = False          # D5  (+ ~5 h)    (d') semi+SSL-init at n=3,
                                #                 K in {8,16}; (d) is already n=3

# H1 grid.  GlaS uses markers="interior": the MARKER threshold is bnd_thr (the
# boundary probability above which a pixel is carved out of the marker interior).
H1_SEM_THR  = (0.40, 0.45, 0.50, 0.55, 0.60)
H1_BND_THR  = (0.40, 0.50, 0.60, 0.70, 0.80)     # default 0.60
H1_MIN_SIZE = (100, 200, 400, 800)               # default 200
H1_SELECT   = "aji"                              # tuned on val, reported on test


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
#           (the engine folder itself is NEVER modified -- read-only import)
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

# the B-JEPA-adapted Phikon adapters -- only needed for method (c) in B1
ADAPTER_SRC = next(iter(glob.glob(os.path.join(SRC, "**", "adapted_phikon.pt"),
                                  recursive=True)), None)
print("adapter     :", ADAPTER_SRC or "NOT FOUND -> (c) rows will be skipped",
      flush=True)


# %% ==========================================================================
# CELL 4 -- locate GlaS, set up output dirs, restore anything from a prior run
# =============================================================================
# GlaS is located by CONTENT (how many *_anno.* files live under a directory),
# never by folder name.  Name matching is unsafe: a checkpoint dataset called
# e.g. "bjepa-fm-best-glas" also contains the substring "glas" AND sorts before
# "glasmiccai2015-...", so it would be picked as the GlaS root.  GlaS ships 165
# annotated images (85 train + 80 test), all as <stem>_anno.<ext>.
_ANNO_EXT = (".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg")
GLAS = GLAS_OVERRIDE or os.environ.get("BJEPA_GLAS_ROOT", "")
if GLAS and not os.path.isdir(GLAS):
    print(f"[data] BJEPA_GLAS_ROOT={GLAS!r} is not a directory -> auto-detecting")
    GLAS = ""
if not GLAS:
    subtree = {}
    for a in glob.glob("/kaggle/input/**/*_anno.*", recursive=True):
        if os.path.splitext(a)[1].lower() not in _ANNO_EXT:
            continue
        d = os.path.dirname(a)
        while len(d) > len("/kaggle/input"):        # credit every ancestor
            subtree[d] = subtree.get(d, 0) + 1
            d = os.path.dirname(d)
    if subtree:
        print("[data] directories holding GlaS-style annotations:")
        for d, c in sorted(subtree.items(), key=lambda kv: -kv[1])[:8]:
            print(f"         {c:4d}  {d}")
    # deepest directory whose subtree already holds the whole dataset = tightest root
    ok_roots = [d for d, c in subtree.items() if c >= 160]
    assert ok_roots, (
        "GlaS not found. Attach the Warwick-QU / GlaS MICCAI 2015 dataset (165 "
        "*_anno.bmp files), or set GLAS_OVERRIDE at the top of this script.\n"
        f"    directories with any *_anno.* file: {sorted(subtree)[:5] or 'none'}")
    GLAS = max(ok_roots, key=lambda d: d.count(os.sep))
os.environ["BJEPA_GLAS_ROOT"] = GLAS
n_anno = len([a for a in glob.glob(GLAS + "/**/*_anno.*", recursive=True)
              if os.path.splitext(a)[1].lower() in _ANNO_EXT])
print(f"GlaS root   : {GLAS}  ({n_anno} annotation files)", flush=True)
assert n_anno >= 160, f"expected >=165 GlaS annotations, found {n_anno} at {GLAS}"

OUT   = Path("/kaggle/working/glas_out");    OUT.mkdir(parents=True, exist_ok=True)
KEEP  = Path("/kaggle/working/keep_ckpts");  KEEP.mkdir(parents=True, exist_ok=True)
CACHE = Path("/kaggle/working/glas_cache");  CACHE.mkdir(parents=True, exist_ok=True)
FIGS  = Path("/kaggle/working/figs");        FIGS.mkdir(parents=True, exist_ok=True)
STATE = "/kaggle/working/bjepa_state"
os.environ["BJEPA_STATE_ROOT"]    = STATE
os.environ["BJEPA_RESTORE_CACHE"] = "0"     # never copy the 10 GB TCGA cache
Path(STATE, "stage1_ssl").mkdir(parents=True, exist_ok=True)
Path(STATE, "stage2_bench").mkdir(parents=True, exist_ok=True)
Path(STATE, "stage2_semi").mkdir(parents=True, exist_ok=True)

if ADAPTER_SRC:
    shutil.copy(ADAPTER_SRC, Path(STATE, "stage1_ssl", "adapted_phikon.pt"))

RESULTS_CSV     = OUT / f"glas_rows_{RUN_VERSION}.csv"
H1_CSV          = OUT / f"glas_h1_postproc_{RUN_VERSION}.csv"
CKPT_SCORES_CSV = OUT / f"glas_ckpt_scores_{RUN_VERSION}.csv"
restored = 0
for pat, dst in ((f"/kaggle/input/**/{RESULTS_CSV.name}", RESULTS_CSV),
                 (f"/kaggle/input/**/{H1_CSV.name}",      H1_CSV),
                 (f"/kaggle/input/**/{CKPT_SCORES_CSV.name}", CKPT_SCORES_CSV)):
    for f in glob.glob(pat, recursive=True):
        if not dst.exists():
            shutil.copy(f, dst); restored += 1; print("resumed <-", f)
for f in glob.glob("/kaggle/input/**/keep_ckpts/*.slim.pt", recursive=True):
    d = KEEP / os.path.basename(f)
    if not d.exists():
        shutil.copy(f, d); restored += 1
for f in glob.glob("/kaggle/input/**/glas_cache/*.npz", recursive=True):
    d = CACHE / os.path.basename(f)
    if not d.exists():
        shutil.copy(f, d); restored += 1
for f in glob.glob("/kaggle/input/**/stage2_semi_ssl/results_semi.parquet",
                   recursive=True):          # D5 resume
    d = Path(STATE, "stage2_semi_ssl", "results_semi.parquet")
    d.parent.mkdir(parents=True, exist_ok=True)
    if not d.exists():
        shutil.copy(f, d); restored += 1
print(f"restored {restored} artefact(s) from previous commits", flush=True)


# %% ==========================================================================
# CELL 5 -- the locked GlaS environment, then import the engine
#           (config_seg builds its singleton at import time, so env comes FIRST)
# =============================================================================
BASE_ENV = {
    "BJEPA_DATASETS":       "glas",
    "BJEPA_METHODS":        "bjepa_fm",
    "BJEPA_REGIMES":        "dora",
    "BJEPA_DECODER":        DECODER,
    "BJEPA_SELECT_METRIC":  SELECT_METRIC,
    "BJEPA_FT_EPOCHS":      str(FT_EPOCHS),
    "BJEPA_FT_BATCH":       "8",
    "BJEPA_BUDGETS":        "0",
    "BJEPA_SEEDS":          ",".join(str(s) for s in SEEDS),
    "BJEPA_TTA":            "full",
    "BJEPA_STAIN_AUG":      "randstainna",
    "BJEPA_ENHANCED_LOSS":  "1",
    "BJEPA_TVERSKY_PPO":    "0",
    "BJEPA_USE_HV":         "0",       # glands never use the HV head anyway
    "BJEPA_MU_SWEEP":       "0.3",
    "BJEPA_MASK_SCHEDULE":  "cosine",
    "BJEPA_REGISTER_TOKENS":"4",
    "GLAS_MAX_TEST":        "0",       # all 80 test images (testA 60 + testB 20)
    "BJEPA_RESTORE_CACHE":  "0",
}
for k, v in BASE_ENV.items():
    os.environ[k] = v

import numpy as np
import pandas as pd
import config_seg, seg_data, seg_eval, phase2_bench
from config_seg import scfg
from bjepa.config import cfg
from bjepa.models.segmodel import default_arch
from bjepa.postprocess import to_instances
from bjepa.runtime import DEVICE
from bjepa.seeding import seed_everything
from bjepa import metrics as M

config_seg.apply_ssl_overrides(cfg)          # register tokens / save cadence
cfg.save_every_sec = 900                     # 1.25 GB checkpoints -- don't thrash
print("state root  :", cfg.state_root, flush=True)

# ---- sanity: the official GlaS split, at native resolution ------------------
fold, tr_all, val_all, te_all = seg_data.get_eval_splits("glas", seed=0)[0]
assert val_all is None, "GlaS carves its val out of train (phase2 contract)"
rgb0, inst0 = tr_all[0].load()
print(f"GlaS split  : train={len(tr_all)}  test={len(te_all)}  "
      f"img={rgb0.shape} {rgb0.dtype}  glands[img0]={len(np.unique(inst0)) - 1}")
assert len(tr_all) == 85 and len(te_all) == 80, \
    f"unexpected GlaS split {len(tr_all)}/{len(te_all)} (expected 85/80)"
assert scfg.kind("glas") == "gland"
print("post-proc   :", scfg.post_params("glas"))
print("tiles/image :", len(seg_data.tile_coords(rgb0.shape[0], rgb0.shape[1],
                                                scfg.tile, scfg.stride)))

# Test A / Test B membership -- the reference "Test A and B average" is the
# image-weighted 0.75*A + 0.25*B, which is exactly the pooled 80-image mean.
TEST_IS_A = np.array([os.path.basename(s.img_path).lower().startswith("testa")
                      for s in te_all])
print(f"test A={int(TEST_IS_A.sum())}  test B={int((~TEST_IS_A).sum())}  "
      f"-> pooled mean == 0.75*A + 0.25*B", flush=True)
assert TEST_IS_A.sum() == 60 and (~TEST_IS_A).sum() == 20

# ---- Macenko stain reference: fit on TRAIN, exactly as the engine does ------
# CRITICAL.  bjepa.stain.get_normalizer is a PROCESS-WIDE singleton, "fit once
# on a reference tile (until reset)".  phase2_bench.run() calls
# reset_normalizer() once per dataset and then builds the TRAIN dataset first,
# so the reference is always a TRAINING image.
#
# This script scores checkpoints (CELL 8b) BEFORE it trains (CELL 9).  Without
# the priming below, the first thing to touch the singleton is
# FullImageDataset(te_all) inside CELL 8b, which pins the reference to a TEST
# image for the whole session.  That has two consequences, both bad:
#   1. every previously-trained checkpoint is evaluated under a stain reference
#      it was never trained on -> its scores collapse (measured: the 
#      GlaS (b) fell from AJI 0.755 to 0.598);
#   2. the models trained later in the SAME session inherit the test-derived
#      reference, i.e. test-set stain statistics leak into training.
# Priming here fixes both and reproduces the engine's ordering.
from bjepa.stain import reset_normalizer, get_normalizer      # noqa: E402


def prime_stain():
    reset_normalizer()
    tr_s, _ = phase2_bench._split_train_val(tr_all, SEEDS[0])
    ref, _ = tr_s[0].load()
    get_normalizer(reference_uint8=ref)
    name = os.path.basename(getattr(tr_s[0], "img_path", "?"))
    print(f"[stain] Macenko reference fitted on TRAIN image {name} "
          f"(seed-{SEEDS[0]} carved split), matching phase2_bench's order",
          flush=True)


prime_stain()
print("SANITY OK", flush=True)


# %% ==========================================================================
# CELL 6 -- GlaS object-level Hausdorff  (M2)  + self-test
# =============================================================================
#  Sirinukunwattana et al., "Gland Segmentation in Colon Histology Images: The
#  GlaS Challenge Contest" (MedIA 2017), Eq. for H(G,S):
#
#     H(G,S) = 1/2 [ sum_i w_i  H( G_i , S_sigma(i) )
#                  + sum_j w~_j H( G_tau(j) , S_j ) ]
#
#     w_i    = |G_i| / sum_k |G_k|      sigma(i) = argmax_j |G_i AND S_j|
#     w~_j   = |S_j| / sum_k |S_k|      tau(j)   = argmax_i |G_i AND S_j|
#     H(A,B) = max( sup_a inf_b d(a,b) , sup_b inf_a d(a,b) )   <- MAXIMUM, not p95
#
#  When an object has no overlapping counterpart the reference implementation
#  falls back to the counterpart with the SMALLEST Hausdorff distance.
#
#  This is NOT HD-95, and the two differ in BOTH ways:
#    * statistic   -- per-object MAXIMUM boundary deviation vs the 95th percentile
#                     (the percentile deliberately discards the worst 5%);
#    * aggregation -- area-weighted mean over objects vs one percentile taken over
#                     the whole union boundary of the image.
#  For a single object the first difference alone applies and Obj-Haus >= HD-95 is
#  guaranteed.  With several objects the two aggregations are NOT ordered: a small
#  badly-placed gland can lift HD-95 above the area-weighted mean.  So the true
#  GlaS Obj-Haus is not derivable from 51.74 in either direction -- it has to be
#  measured, which is what this script does.  (In practice missed / spurious
#  glands trigger the nearest-counterpart fallback below, whose distances are
#  large, which is why published GlaS Obj-Haus values sit at 50-160 px.)
# -----------------------------------------------------------------------------
from scipy.spatial import cKDTree
from skimage.segmentation import find_boundaries


def _obj_boundaries(inst):
    """{label: (Nx2 boundary coords, KDTree, area)} for every non-zero label."""
    out = {}
    ids = np.unique(inst)
    for i in ids[ids != 0]:
        m = inst == i
        b = find_boundaries(m, mode="inner")
        ys, xs = np.nonzero(b)
        if ys.size == 0:                      # degenerate 1-px object
            ys, xs = np.nonzero(m)
        c = np.stack([ys, xs], axis=1).astype(np.float64)
        out[int(i)] = (c, cKDTree(c), int(m.sum()))
    return out


def _haus(a, b):
    """Symmetric Hausdorff between two boundary point sets (MAXIMUM distance)."""
    ca, ta, _ = a
    cb, tb, _ = b
    return float(max(tb.query(ca, k=1)[0].max(), ta.query(cb, k=1)[0].max()))


def _directed_obj_haus(A, B, A_bnd, B_bnd, A_ids):
    """sum_i w_i * H(A_i, B_argmax-overlap(i)), weights = area fraction of A."""
    total = float(sum(A_bnd[i][2] for i in A_ids))
    if total <= 0 or not B_bnd:
        return float("nan")
    acc = 0.0
    for i in A_ids:
        mask_i = A == i
        ov = B[mask_i]
        ov = ov[ov != 0]
        if ov.size:
            lab, cnt = np.unique(ov, return_counts=True)
            j = int(lab[int(np.argmax(cnt))])
            h = _haus(A_bnd[i], B_bnd[j])
        else:                                  # no overlap -> nearest counterpart
            h = min(_haus(A_bnd[i], B_bnd[j]) for j in B_bnd)
        acc += (A_bnd[i][2] / total) * h
    return acc


def object_hausdorff(gt, pred):
    """GlaS object-level Hausdorff distance (lower is better). NaN if either
    map is empty."""
    gt   = M.remap_label(np.asarray(gt,   dtype=np.int32))
    pred = M.remap_label(np.asarray(pred, dtype=np.int32))
    if gt.max() == 0 or pred.max() == 0:
        return float("nan")
    G = _obj_boundaries(gt)
    S = _obj_boundaries(pred)
    g_ids, s_ids = sorted(G), sorted(S)
    d1 = _directed_obj_haus(gt,   pred, G, S, g_ids)   # GT-weighted
    d2 = _directed_obj_haus(pred, gt,   S, G, s_ids)   # pred-weighted
    return float(0.5 * (d1 + d2))


# ---- self-test: fail fast rather than publish a wrong metric ----------------
def _disk(h, w, cy, cx, r, lab=1):
    yy, xx = np.mgrid[0:h, 0:w]
    m = np.zeros((h, w), np.int32)
    m[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = lab
    return m

_a = _disk(160, 160, 80, 80, 30)
assert object_hausdorff(_a, _a) == 0.0, "H(A,A) must be 0"

_b = _disk(160, 160, 80, 92, 30)                    # same radius, shifted by 12
_h = object_hausdorff(_a, _b)
assert abs(_h - 12.0) <= 1.5, f"shifted-disk Hausdorff should be ~12, got {_h:.2f}"

# SINGLE object: Obj-Haus reduces to the plain Hausdorff on the same boundary
# point sets, and a maximum is never below the 95th percentile of the same
# distances -> Obj-Haus >= HD-95 is guaranteed HERE.  (It is NOT guaranteed for
# multi-object images: Obj-Haus is an area-weighted MEAN over per-object maxima,
# whereas HD-95 is one percentile over the whole union boundary, so a single
# small badly-placed object can push HD-95 above the weighted mean.  Do not
# assume an ordering on real images -- measure it.)
_c = _disk(200, 200, 100, 100, 30)
_d = _disk(200, 200, 104, 107, 26)
_oh   = object_hausdorff(_c, _d)
_hd95 = M.hd95(_d > 0, _c > 0)
assert _oh >= _hd95 - 1e-6, "single-object Obj-Haus must be >= HD-95"

# multi-object: must stay finite and label-permutation invariant
_e = _disk(300, 300, 90, 90, 45, 1) + _disk(300, 300, 220, 220, 30, 2)
_f = _disk(300, 300, 94, 96, 42, 1) + _disk(300, 300, 220, 220, 34, 2)
_m = object_hausdorff(_e, _f)
_ep = np.where(_e == 1, 2, np.where(_e == 2, 1, 0)).astype(np.int32)
assert np.isfinite(_m) and abs(_m - object_hausdorff(_ep, _f)) < 1e-9
assert np.isnan(object_hausdorff(_e, np.zeros_like(_e)))     # empty -> NaN
print(f"[selftest] object_hausdorff OK | shifted-disk={_h:.2f} (exp 12) | "
      f"1-object {_oh:.2f} >= HD-95 {_hd95:.2f} | 2-object {_m:.2f} finite, "
      f"label-invariant, empty->NaN", flush=True)


# %% ==========================================================================
# CELL 7 -- eval that mirrors seg_eval.evaluate_native but KEEPS the prob maps
#           (glands never take the HV branch, so this is the same code path)
# =============================================================================
def predict_and_score(model, samples, keep_maps=False, with_objhaus=False,
                      pp_override=None, tag=""):
    """D4-TTA stitched native-resolution prediction + the full metric suite."""
    ds  = seg_data.FullImageDataset(samples)
    win = seg_eval._make_window(scfg.tile)
    ops = scfg.tta_ops()
    pp  = dict(scfg.post_params("glas")) if pp_override is None else dict(pp_override)
    fill_hole_max = pp.pop("fill_hole_max", 0)
    speck_min     = pp.pop("speck_min", 0)

    rows = {k: [] for k in ("dice", "iou", "object_dice", "object_f1", "aji",
                            "bpq", "hd95", "obj_haus", "n_pred", "n_gt")}
    maps = []
    model.eval()
    t0 = time.time()
    with torch.no_grad():
        for i in range(len(ds)):
            it     = ds[i]
            u8     = it["img_u8"].numpy().astype(np.uint8)
            gt     = it["inst"].numpy().astype(np.int32)
            sem, bnd = seg_eval._predict_full(model, u8, ops, win)
            inst   = to_instances(sem, bnd, **pp)
            sembin = seg_eval._morph_clean(sem > pp["sem_thr"], fill_hole_max,
                                           speck_min)
            gtbin  = gt > 0
            px = M.pixel_scores(sembin, gtbin)
            rows["dice"].append(px["dice"])
            rows["iou"].append(px["iou"])
            rows["object_dice"].append(M.object_dice(gt, inst))
            rows["object_f1"].append(M.object_f1(gt, inst)["f1"])
            rows["aji"].append(M.get_fast_aji(gt, inst))
            rows["bpq"].append(M.get_fast_pq(gt, inst)["pq"])
            rows["hd95"].append(M.hd95(sembin, gtbin))
            rows["obj_haus"].append(object_hausdorff(gt, inst)
                                    if with_objhaus else float("nan"))
            rows["n_pred"].append(float(len(np.unique(inst)) - 1))
            rows["n_gt"].append(float(len(np.unique(gt)) - 1))
            if keep_maps:
                maps.append((sem.astype(np.float16), bnd.astype(np.float16)))
            if (i + 1) % 20 == 0:
                print(f"    {tag} {i + 1}/{len(ds)} imgs "
                      f"({time.time() - t0:.0f}s)", flush=True)
    agg = {k: float(np.nanmean(v)) if len(v) else float("nan")
           for k, v in rows.items()}
    agg["_per_image"] = rows
    return agg, maps


def score_cached(maps, gts, pp, with_objhaus=False, with_hd95=True):
    """Re-score CACHED probability maps under new post-processing (no GPU).
    ``with_hd95=False`` skips the cdist boundary distance, which is ~1/4 of the
    sweep cost and is not the selection metric."""
    pp = dict(pp)
    fill_hole_max = pp.pop("fill_hole_max", 0)
    speck_min     = pp.pop("speck_min", 0)
    o = {k: [] for k in ("dice", "object_dice", "object_f1", "aji", "bpq",
                         "hd95", "obj_haus")}
    for (sem16, bnd16), gt in zip(maps, gts):
        sem = sem16.astype(np.float32); bnd = bnd16.astype(np.float32)
        inst   = to_instances(sem, bnd, **pp)
        sembin = seg_eval._morph_clean(sem > pp["sem_thr"], fill_hole_max, speck_min)
        gtbin  = gt > 0
        o["dice"].append(M.dice_score(sembin, gtbin))
        o["object_dice"].append(M.object_dice(gt, inst))
        o["object_f1"].append(M.object_f1(gt, inst)["f1"])
        o["aji"].append(M.get_fast_aji(gt, inst))
        o["bpq"].append(M.get_fast_pq(gt, inst)["pq"])
        o["hd95"].append(M.hd95(sembin, gtbin) if with_hd95 else float("nan"))
        o["obj_haus"].append(object_hausdorff(gt, inst) if with_objhaus
                             else float("nan"))
    return {k: float(np.nanmean(v)) for k, v in o.items()}


def save_maps(path, maps):
    d = {}
    for i, (s, b) in enumerate(maps):
        d[f"sem{i}"] = s
        d[f"bnd{i}"] = b
    np.savez_compressed(path, n=np.array([len(maps)]), **d)


def load_maps(path):
    z = np.load(path)
    n = int(z["n"][0])
    return [(z[f"sem{i}"], z[f"bnd{i}"]) for i in range(n)]


def get_maps(path, samples, tag, enh, decoder, method="bjepa_fm"):
    """Cached D4-TTA probability maps; regenerate from the slim checkpoint if the
    .npz is missing (e.g. the results CSV was restored but the cache was not)."""
    path = Path(path)
    if path.exists():
        m = load_maps(path)
        if len(m) == len(samples):
            print(f"[maps] restored {len(m)} cached maps <- {path.name}", flush=True)
            return m
        print(f"[maps] {path.name} has {len(m)} maps, need {len(samples)} "
              f"-> recomputing", flush=True)
    sp = KEEP / f"{tag}.slim.pt"
    assert sp.exists(), (f"cannot rebuild {path.name}: {sp.name} is missing. "
                         f"Re-run CELL 9 (delete the matching row from "
                         f"{RESULTS_CSV.name} first so it does not skip).")
    scfg.use_enhanced_loss = (enh == "on")
    mdl, _ = build(method, decoder)
    r = mdl.load_state_dict(torch.load(sp, map_location="cpu")["slim"], strict=False)
    assert not r.unexpected_keys, r.unexpected_keys[:5]
    _agg, m = predict_and_score(mdl, samples, keep_maps=True, with_objhaus=False,
                               tag=f"maps:{path.stem}")
    save_maps(path, m)
    del mdl
    torch.cuda.empty_cache()
    return m


# %% ==========================================================================
# CELL 8 -- train/eval driver for one (method, seed, decoder, enh) combination
# =============================================================================
SLIM_SKIP_ENC = "encoder."      # the frozen 307M Phikon base reloads from HF


def slim_state(model):
    """Trainable tensors + every non-encoder buffer (decoder norms etc.)."""
    train_keys = {n for n, p in model.named_parameters() if p.requires_grad}
    sd = model.state_dict()
    return {k: v.detach().cpu()
            for k, v in sd.items()
            if (k in train_keys) or (not k.startswith(SLIM_SKIP_ENC))}


def build(method, decoder, adapter=None):
    os.environ["BJEPA_DECODER"] = decoder
    arch = default_arch()
    assert arch["decoder"] == decoder, arch
    fm = {"adapter": adapter} if adapter is not None else None
    m = phase2_bench.build_model(method, "dora", arch, None, None,
                                 fm_adapter=fm, enable_hv=False).to(DEVICE)
    return m, arch


def n_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_adapter():
    p = Path(STATE, "stage1_ssl", "adapted_phikon.pt")
    if not p.exists():
        return None
    return torch.load(p, map_location="cpu", weights_only=False).get("adapter")


def combo_tag(method, decoder, enh, seed):
    """Single source of truth for run identity -- versioned, so artefacts from a
    superseded run can never be mistaken for this one."""
    return f"glas_{method}_{decoder}_enh{enh}_s{seed}_{RUN_VERSION}"


def assert_stain_primed():
    """Stain guard: the Macenko singleton must
    already be fitted (on a TRAIN image, by prime_stain) before any dataset is
    built, otherwise whichever split touches it first silently owns it."""
    assert get_normalizer().fitted, (
        "Macenko normalizer is NOT primed -- call prime_stain() first. "
        "Without it a FullImageDataset(test) can claim the process-wide "
        "singleton and pin the stain reference to a TEST image .")


def run_combo(method, seed, decoder=DECODER, enh="on", est_hours=1.7):
    """Train (or restore) one combination, evaluate it, return the metric row."""
    assert_stain_primed()
    tag = combo_tag(method, decoder, enh, seed)
    slim_path = KEEP / f"{tag}.slim.pt"
    map_path  = CACHE / f"{tag}.test_maps.npz"

    prev = load_rows()
    hit = prev[(prev.tag == tag)] if len(prev) else prev
    if len(hit):
        print(f"[skip] {tag} already in {RESULTS_CSV.name}", flush=True)
        return hit.iloc[0].to_dict()

    scfg.use_enhanced_loss = (enh == "on")
    adapter = load_adapter() if method == "bjepa_fm_ssl" else None
    if method == "bjepa_fm_ssl" and adapter is None:
        print(f"[skip] {tag}: no adapted_phikon.pt -> (c) unavailable", flush=True)
        return None

    seed_everything(seed)
    # build in the SAME order as phase2_bench._run_combo so the global Macenko
    # normalizer is fitted on train (not test) exactly as in the original runs
    tr_s, val_s = phase2_bench._split_train_val(tr_all, seed)
    val_sel = val_s
    if scfg.val_max and len(val_sel) > scfg.val_max:
        ridx = np.random.RandomState(seed + 7).permutation(len(val_sel))[:scfg.val_max]
        val_sel = [val_sel[i] for i in sorted(ridx)]
    train_ds = seg_data.TiledSegDataset(tr_s,   train=True,  label_budget=0, seed=seed)
    val_ds   = seg_data.TiledSegDataset(val_sel, train=False, seed=seed + 100)
    train_ld = phase2_bench._loader(train_ds, scfg.ft_batch, True)
    val_ld   = phase2_bench._loader(val_ds,   scfg.ft_batch, False)

    model, arch = build(method, decoder, adapter)
    print(f"\n[run] {tag}: {len(train_ds)} tiles / {len(tr_s)} train imgs, "
          f"{len(val_s)} val imgs, {FT_EPOCHS} ep, enh_loss={scfg.use_enhanced_loss}, "
          f"select={SELECT_METRIC}, trainable={n_trainable(model) / 1e6:.2f}M",
          flush=True)

    if slim_path.exists():
        res = model.load_state_dict(torch.load(slim_path, map_location="cpu")["slim"],
                                    strict=False)
        assert not res.unexpected_keys, res.unexpected_keys[:5]
        print(f"[run] restored slim weights <- {slim_path.name} (no retrain)",
              flush=True)
    else:
        if not budget_ok(est_hours, tag):
            del model
            torch.cuda.empty_cache()
            return None
        ck  = str(Path(STATE, "stage2_bench", f"{tag}.latest.ckpt"))
        bst = str(Path(STATE, "stage2_bench", f"{tag}.best.ckpt"))
        t0 = time.time()
        best = phase2_bench._train(model, train_ld, val_ld, regime="dora",
                                   kind="gland", dataset="glas", epochs=FT_EPOCHS,
                                   select_metric=SELECT_METRIC, verbose_tag=tag,
                                   ckpt_path=ck, best_path=bst)
        print(f"[run] trained in {(time.time() - t0) / 60:.1f} min, "
              f"best val {SELECT_METRIC}={best:.4f}", flush=True)
        torch.save({"slim": slim_state(model), "tag": tag,
                    "best_val": float(best)}, slim_path)
        for p in (ck, bst):                     # 1.25 GB each -- free the disk
            try:
                os.remove(p)
            except OSError:
                pass

    want_oh = RUN_OBJ_HAUS
    agg, maps = predict_and_score(model, te_all, keep_maps=True,
                                  with_objhaus=want_oh, tag=tag)
    if not map_path.exists():
        save_maps(map_path, maps)

    pi = agg["_per_image"]
    row = {"tag": tag, "method": method, "decoder": decoder, "enh": enh,
           "seed": seed, "n_trainable_M": round(n_trainable(model) / 1e6, 3),
           "semantic_dice": agg["dice"], "iou": agg["iou"],
           "object_dice": agg["object_dice"], "object_f1": agg["object_f1"],
           "aji": agg["aji"], "bpq": agg["bpq"], "hd95": agg["hd95"],
           "obj_haus": agg["obj_haus"],
           "mean_pred": agg["n_pred"], "mean_gt": agg["n_gt"]}
    for name, sel in (("A", TEST_IS_A), ("B", ~TEST_IS_A)):
        for m_ in ("object_dice", "object_f1", "aji", "hd95", "obj_haus"):
            row[f"{m_}_test{name}"] = float(np.nanmean(np.array(pi[m_])[sel]))
    for m_ in ("object_dice", "object_f1", "aji", "bpq", "hd95", "obj_haus"):
        row[f"per_image_{m_}"] = json.dumps([float(x) for x in pi[m_]])

    append_row(row)
    del model
    torch.cuda.empty_cache()
    print(f"[run] {tag}: obj={row['object_dice']:.4f} objF1={row['object_f1']:.4f} "
          f"aji={row['aji']:.4f} bpq={row['bpq']:.4f} hd95={row['hd95']:.2f} "
          f"OBJ-HAUS={row['obj_haus']:.2f}", flush=True)
    return row


def load_rows():
    if RESULTS_CSV.exists():
        return pd.read_csv(RESULTS_CSV)
    return pd.DataFrame(columns=["tag"])


def append_row(row):
    df = load_rows()
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(RESULTS_CSV, index=False)


# %% ==========================================================================
# CELL 8b -- score checkpoints you ALREADY HAVE  (no training, ~8 min each)
#            -> the object-level Hausdorff of your best existing GlaS model,
#               available in the first 15 minutes of the session.
# =============================================================================
#  Everything about the architecture is read back OUT of the tensors -- decoder
#  family, PEFT kind, adapter rank, HV head -- so you do not have to remember how
#  each checkpoint was trained.  Only `alpha` is unrecoverable (it scales the
#  adapter at inference, it is not stored), hence CKPT_ALPHA above.
#
#  These are single-seed models (a cross-check on the metric); the 3-seed mean
#  is produced by CELL 9.
# -----------------------------------------------------------------------------
def sniff_ckpt(sd):
    """Recover the architecture from a state dict (see the key evidence below):
       U-Net      -> head.stem1.* / head.up1.*      (no head.inject.*)
       CellVTA    -> head.inject.*
       SegFormer  -> head.fuse.*
       Phikon     -> encoder.model.*    student -> encoder.blocks.*
       DoRA       -> encoder.*.m  (LoRA has only .A/.B);  rank = A.shape[0]
    """
    ks = list(sd)
    dec = ("cellvta"   if any(k.startswith("head.inject.") for k in ks) else
           "unet"      if any(k.startswith("head.stem1.")  for k in ks) else
           "segformer" if any(k.startswith("head.fuse.")   for k in ks) else None)
    backbone = ("phikon" if any(k.startswith("encoder.model.") for k in ks)
                else "student")
    a_keys = [k for k in ks if k.startswith("encoder.") and k.endswith(".A")
              and getattr(sd[k], "ndim", 0) == 2]
    rank = int(sd[a_keys[0]].shape[0]) if a_keys else None
    peft = ("dora" if any(k.startswith("encoder.") and k.endswith(".m") for k in ks)
            else "lora" if a_keys else None)
    return {"decoder": dec, "backbone": backbone, "rank": rank, "peft": peft,
            "hv": any(k.startswith("hv_head.") for k in ks), "n_keys": len(ks)}


def _state_of(payload):
    """save_ckpt writes {'model': sd, ...}; our slim files {'slim': sd, ...};
    a bare state dict is also accepted."""
    if isinstance(payload, dict):
        for k in ("model", "slim", "state_dict"):
            if k in payload and isinstance(payload[k], dict):
                return payload[k], payload
        if payload and all(hasattr(v, "shape") for v in payload.values()):
            return payload, {}
    raise ValueError("unrecognised checkpoint layout")


def score_checkpoint(path):
    assert_stain_primed()
    name = os.path.basename(str(path))
    done = pd.read_csv(CKPT_SCORES_CSV) if CKPT_SCORES_CSV.exists() else None
    if done is not None and name in set(done["ckpt"].astype(str)):
        print(f"[ckpt] skip {name} (already scored)", flush=True)
        return None

    t0 = time.time()
    sd, payload = _state_of(torch.load(path, map_location="cpu",
                                       weights_only=False))
    info = sniff_ckpt(sd)
    print(f"\n[ckpt] {name}  ({os.path.getsize(path) / 1e9:.2f} GB, "
          f"{time.time() - t0:.0f}s to load)")
    print(f"[ckpt]   detected: backbone={info['backbone']} decoder={info['decoder']} "
          f"peft={info['peft']} rank={info['rank']} hv={info['hv']} "
          f"tensors={info['n_keys']}")
    if payload.get("epoch") is not None or payload.get("extra"):
        print(f"[ckpt]   provenance: epoch={payload.get('epoch')} "
              f"extra={payload.get('extra')}")

    if info["backbone"] != "phikon":
        print(f"[ckpt]   SKIP: '{info['backbone']}' backbone -- this cell scores "
              f"Phikon-backbone models only (a 22M student needs enc_dim/depth/"
              f"heads that are not recoverable unambiguously).", flush=True)
        return None
    if info["decoder"] is None or info["peft"] is None:
        print(f"[ckpt]   SKIP: could not identify decoder/PEFT.", flush=True)
        return None

    alpha = CKPT_DEFAULT_ALPHA
    for frag, a in CKPT_ALPHA.items():
        if frag in name:
            alpha = float(a)
    cfg.lora_rank, cfg.lora_alpha = int(info["rank"]), float(alpha)
    print(f"[ckpt]   using rank={cfg.lora_rank} alpha={cfg.lora_alpha} "
          f"(scale={cfg.lora_alpha / cfg.lora_rank:.2f}) -- alpha is ASSUMED, "
          f"not stored; see CKPT_ALPHA", flush=True)

    os.environ["BJEPA_DECODER"] = info["decoder"]
    arch = default_arch()
    model = phase2_bench.build_model("bjepa_fm", info["peft"], arch, None, None,
                                     enable_hv=info["hv"]).to(DEVICE)
    res = model.load_state_dict(sd, strict=False)
    assert not res.unexpected_keys, \
        f"{name}: {len(res.unexpected_keys)} unexpected keys, e.g. {res.unexpected_keys[:3]}"
    train_keys = {n for n, p in model.named_parameters() if p.requires_grad}
    absent = sorted(train_keys - set(sd))
    assert not absent, (f"{name}: {len(absent)} TRAINABLE tensors missing from the "
                        f"checkpoint, e.g. {absent[:3]} -- architecture mismatch")
    print(f"[ckpt]   loaded OK: all {len(train_keys)} trainable tensors present, "
          f"0 unexpected", flush=True)
    del sd, payload

    agg, maps = predict_and_score(model, te_all, keep_maps=CKPT_SAVE_MAPS,
                                  with_objhaus=True, tag=f"ckpt:{name}")
    if CKPT_SAVE_MAPS:
        save_maps(CACHE / f"ckpt_{name}.test_maps.npz", maps)

    pi = agg["_per_image"]
    row = {"ckpt": name, "path": str(path), "decoder": info["decoder"],
           "peft": info["peft"], "rank": info["rank"], "alpha": alpha,
           "semantic_dice": agg["dice"], "object_dice": agg["object_dice"],
           "object_f1": agg["object_f1"], "aji": agg["aji"], "bpq": agg["bpq"],
           "hd95": agg["hd95"], "obj_haus": agg["obj_haus"],
           "mean_pred": agg["n_pred"], "mean_gt": agg["n_gt"]}
    for nm, sel in (("A", TEST_IS_A), ("B", ~TEST_IS_A)):
        for m_ in ("object_dice", "object_f1", "aji", "hd95", "obj_haus"):
            row[f"{m_}_test{nm}"] = float(np.nanmean(np.array(pi[m_])[sel]))
    row["per_image_obj_haus"] = json.dumps([float(x) for x in pi["obj_haus"]])

    out = pd.concat([done, pd.DataFrame([row])], ignore_index=True) \
        if done is not None else pd.DataFrame([row])
    out.to_csv(CKPT_SCORES_CSV, index=False)

    flag = "" if agg["object_dice"] >= CKPT_MIN_OBJDICE else \
        "   <== SUSPECT: check the assumed alpha / rank"
    print(f"[ckpt] {name}: obj={agg['object_dice']:.4f} objF1={agg['object_f1']:.4f} "
          f"aji={agg['aji']:.4f} bpq={agg['bpq']:.4f} hd95={agg['hd95']:.2f} "
          f"OBJ-HAUS={agg['obj_haus']:.2f}{flag}", flush=True)
    del model
    torch.cuda.empty_cache()
    return row


if RUN_SCORE_CKPTS:
    cands = []
    for pat in ("/kaggle/input/**/*.best.ckpt", "/kaggle/input/**/*.latest.ckpt",
                "/kaggle/input/**/*.slim.pt", str(KEEP / "*.slim.pt")):
        cands += glob.glob(pat, recursive=True)
    for p in CKPT_PATHS:                       # explicit, in case the glob misses
        assert os.path.exists(p), f"CKPT_PATHS entry does not exist: {p}"
        cands.append(p)
    # a *.latest.ckpt is only useful when its *.best.ckpt sibling is absent
    bests = {os.path.basename(c)[:-len(".best.ckpt")] for c in cands
             if c.endswith(".best.ckpt")}
    cands = [c for c in cands if not (c.endswith(".latest.ckpt") and
                                      os.path.basename(c)[:-len(".latest.ckpt")] in bests)]
    # our own CELL-9 slim files are already scored there -- don't pay 8 min twice
    cands = [c for c in cands
             if not re.match(r"^glas_\w+_(unet|segformer|cellvta)_enh(on|off)_s\d+"
                             r"(_v\d+)?\.slim\.pt$", os.path.basename(c))]
    cands = sorted(set(cands))
    print(f"\n[ckpt] {len(cands)} checkpoint(s) found to score:", flush=True)
    for c in cands:
        print("        ", c)
    if not cands:
        print("[ckpt] none attached -- upload e.g. a "
              "b.best.ckpt as a dataset to get an Obj-Haus number without "
              "waiting for CELL 9.", flush=True)
    for c in cands:
        if not budget_ok(0.25, f"scoring {os.path.basename(c)}"):
            break
        try:
            score_checkpoint(c)
        except Exception as ex:
            import traceback
            print(f"[ckpt] FAILED {os.path.basename(c)}: {ex}", flush=True)
            traceback.print_exc()
            torch.cuda.empty_cache()
    # leave cfg back at the engine defaults for the training cell below
    cfg.lora_rank, cfg.lora_alpha = 8, 16.0
    os.environ["BJEPA_DECODER"] = DECODER
    print(f"[ckpt] done, {elapsed():.2f} h elapsed", flush=True)


# %% ==========================================================================
# CELL 9 -- (b) at 3 seeds  == the row every study cell needs
# =============================================================================
if RUN_TRAIN_B:
    for enh in ENH_VARIANTS:
        for s in SEEDS:
            run_combo("bjepa_fm", s, DECODER, enh, est_hours=1.9)
    print(f"\n[stage] (b) done, {elapsed():.2f} h elapsed", flush=True)


# %% ==========================================================================
# CELL 10 -- verification gate: our eval loop == the engine's evaluate_native
#            (proves the reported numbers come from the engine's own scorer)
# =============================================================================
if RUN_ENGINE_GATE and RUN_TRAIN_B and budget_ok(0.3, "engine gate"):
    enh0 = ENH_VARIANTS[0]
    tag0 = combo_tag("bjepa_fm", DECODER, enh0, SEEDS[0])
    sp = KEEP / f"{tag0}.slim.pt"
    if sp.exists():
        scfg.use_enhanced_loss = (enh0 == "on")
        mdl, _ = build("bjepa_fm", DECODER)
        r = mdl.load_state_dict(torch.load(sp, map_location="cpu")["slim"],
                                strict=False)
        assert not r.unexpected_keys, r.unexpected_keys[:5]
        ours = load_rows()
        ours = ours[ours.tag == tag0] if len(ours) else ours
        assert len(ours), f"no result row for {tag0} -- CELL 9 did not complete"
        ours = ours.iloc[0]
        eng = seg_eval.evaluate_native(mdl, phase2_bench._loader(
            seg_data.FullImageDataset(te_all), 1, False), "glas",
            verbose=False, tta=scfg.tta_ops())
        print("\n  metric        engine     ours       |delta|")
        worst = 0.0
        for k_e, k_o in (("object_dice", "object_dice"), ("object_f1", "object_f1"),
                         ("aji", "aji"), ("bpq", "bpq"), ("dice", "semantic_dice"),
                         ("hd95", "hd95")):
            de = abs(float(eng[k_e]) - float(ours[k_o]))
            sc = de / max(1.0, abs(float(eng[k_e])))
            worst = max(worst, sc)
            print(f"  {k_e:12s} {float(eng[k_e]):9.4f} {float(ours[k_o]):9.4f} "
                  f"{de:9.4f}")
        assert worst < 5e-3, ("our eval loop diverged from evaluate_native "
                              f"(worst relative delta {worst:.4f}) -- STOP")
        print(f"[gate] PASS: our loop reproduces evaluate_native "
              f"(worst rel. delta {worst:.2e})", flush=True)
        del mdl
        torch.cuda.empty_cache()


# %% ==========================================================================
# CELL 11 -- H1 post-processing sweep  (T3): tune on VAL, report on TEST
# =============================================================================
if RUN_H1_SWEEP and budget_ok(0.5, "H1 sweep"):
    enh0 = ENH_VARIANTS[0]
    s0   = SEEDS[0]
    tag0 = combo_tag("bjepa_fm", DECODER, enh0, s0)
    sp   = KEEP / f"{tag0}.slim.pt"
    assert sp.exists(), f"H1 needs the seed-{s0} (b) model ({sp.name}) -- run CELL 9"

    # --- the seed-0 validation split, forward-passed once and cached ---------
    seed_everything(s0)
    _tr, val_s = phase2_bench._split_train_val(tr_all, s0)
    val_gts  = [s.load()[1].astype(np.int32) for s in val_s]
    val_maps = get_maps(CACHE / f"{tag0}.val_maps.npz", val_s, tag0, enh0, DECODER)
    assert len(val_maps) == len(val_gts)

    base_pp = dict(scfg.post_params("glas"))
    grid, t0 = [], time.time()
    for st in H1_SEM_THR:
        for bt in H1_BND_THR:
            for ms in H1_MIN_SIZE:
                pp = dict(base_pp)
                pp.update(sem_thr=st, bnd_thr=bt, min_size=ms)
                sc = score_cached(val_maps, val_gts, pp, with_hd95=False)
                grid.append({"split": "val", "sem_thr": st, "bnd_thr": bt,
                             "min_size": ms, **{k: sc[k] for k in
                             ("aji", "bpq", "object_dice", "object_f1", "dice")}})
        print(f"[H1] sem_thr={st} done ({time.time() - t0:.0f}s)", flush=True)
    gdf = pd.DataFrame(grid)

    is_default = ((gdf.sem_thr == base_pp["sem_thr"]) &
                  (gdf.bnd_thr == base_pp["bnd_thr"]) &
                  (gdf.min_size == base_pp["min_size"]))
    assert is_default.any(), "the default config must be inside the H1 grid"
    best = gdf.loc[gdf[H1_SELECT].idxmax()]
    print(f"\n[H1] val default  {H1_SELECT}={float(gdf[is_default][H1_SELECT].iloc[0]):.4f}"
          f"  (sem {base_pp['sem_thr']}, marker {base_pp['bnd_thr']}, "
          f"min-size {base_pp['min_size']})")
    print(f"[H1] val BEST     {H1_SELECT}={best[H1_SELECT]:.4f}"
          f"  (sem {best.sem_thr}, marker {best.bnd_thr}, min-size {best.min_size})",
          flush=True)

    # --- report the two operating points on the held-out TEST set -----------
    test_maps = get_maps(CACHE / f"{tag0}.test_maps.npz", te_all, tag0, enh0, DECODER)
    test_gts  = [s.load()[1].astype(np.int32) for s in te_all]
    rows_t = []
    for name, cfg_pp in (("default", dict(base_pp)),
                         ("H1-tuned", dict(base_pp, sem_thr=float(best.sem_thr),
                                           bnd_thr=float(best.bnd_thr),
                                           min_size=int(best.min_size)))):
        sc = score_cached(test_maps, test_gts, cfg_pp, with_objhaus=RUN_OBJ_HAUS)
        rows_t.append({"split": "test", "config": name,
                       "sem_thr": cfg_pp["sem_thr"], "bnd_thr": cfg_pp["bnd_thr"],
                       "min_size": cfg_pp["min_size"], **sc})
        print(f"[H1] TEST {name:9s} aji={sc['aji']:.4f} bpq={sc['bpq']:.4f} "
              f"obj={sc['object_dice']:.4f} objF1={sc['object_f1']:.4f} "
              f"hd95={sc['hd95']:.2f} objhaus={sc['obj_haus']:.2f}", flush=True)
    tdf = pd.DataFrame(rows_t)
    pd.concat([gdf, tdf], ignore_index=True).to_csv(H1_CSV, index=False)

    d_aji = float(tdf.loc[tdf.config == "H1-tuned", H1_SELECT].iloc[0] -
                  tdf.loc[tdf.config == "default", H1_SELECT].iloc[0])
    print(f"\n[H1] >>> tuning table GlaS row: "
          f"{float(tdf.loc[tdf.config == 'default', H1_SELECT].iloc[0]):.4f} -> "
          f"{float(tdf.loc[tdf.config == 'H1-tuned', H1_SELECT].iloc[0]):.4f} "
          f"Aggr. Jaccard ({d_aji:+.3f}); marker {best.bnd_thr}, "
          f"min-size {int(best.min_size)}", flush=True)
    if d_aji <= 0.0005:
        print("[H1] NOTE: the default is already (near-)optimal on val. That is a "
              "legitimate outcome -- report it as 'no gain; defaults retained'.",
              flush=True)


# %% ==========================================================================
# CELL 12 -- OPTIONAL extras (all OFF by default; see the time table at the top)
# =============================================================================
if RUN_SEGFORMER:                                   # B1
    for s in SEEDS:
        run_combo("bjepa_fm",     s, "segformer", ENH_VARIANTS[0], est_hours=1.2)
        run_combo("bjepa_fm_ssl", s, "segformer", ENH_VARIANTS[0], est_hours=1.2)

if RUN_CELLVTA:                                     # B2
    for s in SEEDS:
        run_combo("bjepa_fm", s, "cellvta", ENH_VARIANTS[0], est_hours=2.2)

if RUN_SEMI_SEEDS:                                  # D5 -- (d') semi + SSL init
    # co-training table's (d) column is ALREADY n=3 on GlaS .  What is single-seed
    # is (d') \methodMi = the same Mean-Teacher co-training started from the
    # B-JEPA-adapted Phikon adapters.  run_semi always builds 'bjepa_fm', so we
    # swap the builder for the duration of the call (no engine edit) and write to
    # a SEPARATE out_dir -- run_semi's resume key has no variant field, so sharing
    # a parquet with (d) would silently skip every row.
    if not os.path.exists(os.path.join(CODE, "semi_cotrain.py")):
        for _p in glob.glob("/kaggle/input/**/semi_cotrain.py", recursive=True):
            shutil.copy(_p, os.path.join(CODE, "semi_cotrain.py"))
            print("pulled semi_cotrain <-", _p)
            break
    assert os.path.exists(os.path.join(CODE, "semi_cotrain.py")), \
        "semi_cotrain.py missing from the code dataset -- D5 cannot run"
    _ad = load_adapter()
    assert _ad is not None, "(d') needs adapted_phikon.pt in the code dataset"
    if budget_ok(2.6, "D5 (d') semi+SSL-init n=3"):
        import semi_cotrain
        semi_cotrain.scfg.use_enhanced_loss = False       # the recipe
        _orig_build = phase2_bench.build_model

        def _build_ssl(method, regime, arch, enc_payload, aux,
                       fm_adapter=None, enable_hv=False):
            return _orig_build("bjepa_fm_ssl", regime, arch, enc_payload, aux,
                               fm_adapter={"adapter": _ad}, enable_hv=enable_hv)

        phase2_bench.build_model = _build_ssl
        try:
            semi_cotrain.run_semi("glas", regimes=("dora",), budgets=(16, 8),
                                  seeds=tuple(SEEDS), epochs=FT_EPOCHS,
                                  lambda_cons=1.0, ema_decay=0.99,
                                  out_dir=str(Path(STATE, "stage2_semi_ssl")))
        finally:
            phase2_bench.build_model = _orig_build
        sp_ = Path(STATE, "stage2_semi_ssl", "results_semi.parquet")
        if sp_.exists():
            sdf = pd.read_parquet(sp_)
            sdf.to_csv(OUT / "glas_semi_ssl_rows.csv", index=False)
            print("\n(d') semi + SSL-init, GlaS -- mean over seeds:")
            print(sdf.groupby("budget")[["aji", "bpq", "object_dice",
                                         "semantic_dice"]].mean().to_string(),
                  flush=True)


# %% ==========================================================================
# CELL 13 -- Fig. 2 panel:  figs/sample_glas.png  (F1, blocks compilation)
# =============================================================================
if RUN_FIGURE:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries as _fb

    pick = 0
    for i, s in enumerate(te_all):                 # a field with several glands
        _r, _i = s.load()
        if 4 <= len(np.unique(_i)) - 1 <= 9:
            pick = i
            break
    rgb, inst = te_all[pick].load()
    ov = rgb.copy()
    ov[_fb(inst > 0, mode="outer")] = [255, 0, 0]
    for lab in np.unique(inst):
        if lab:
            ov[_fb(inst == lab, mode="inner")] = [255, 255, 0]

    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    ax[0].imshow(rgb);  ax[0].set_title("GlaS (H&E)", fontsize=9)
    ax[1].imshow(ov);   ax[1].set_title(
        f"instance contours (n={len(np.unique(inst)) - 1})", fontsize=9)
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(FIGS / "sample_glas.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] wrote {FIGS / 'sample_glas.png'} "
          f"(test image {os.path.basename(te_all[pick].img_path)})", flush=True)


# %% ==========================================================================
# CELL 14 -- SUMMARY
# =============================================================================
df = load_rows()
print("\n" + "=" * 78)
print("  GlaS FINAL SUMMARY   (elapsed %.2f h)" % elapsed())
print("=" * 78)
if not len(df):
    print("  no rows yet -- nothing trained in this session")
else:
    cols = [c for c in ("tag", "seed", "semantic_dice", "object_dice",
                        "object_f1", "aji", "bpq", "hd95", "obj_haus")
            if c in df.columns]
    print(df[cols].to_string(index=False))

    b = df[(df.method == "bjepa_fm") & (df.decoder == DECODER) &
           (df.enh == ENH_VARIANTS[0])]
    if len(b):
        print(f"\n  (b) bjepa_fm / {DECODER} / enh-{ENH_VARIANTS[0]} "
              f"-- mean +- std over n={len(b)} seed(s)")
        stat = {}
        for m_ in ("semantic_dice", "object_dice", "object_f1", "aji", "bpq",
                   "hd95", "obj_haus"):
            v = b[m_].values.astype(float)
            sd = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
            stat[m_] = (float(v.mean()), sd)
            print(f"    {m_:14s} {v.mean():9.4f}  +- {sd:.4f}")

        print("\n  comparison with two earlier GlaS (b) runs and the reference values:")
        hist = {"semantic_dice": (0.9333, 0.9339), "object_dice": (0.8612, 0.8717),
                "object_f1": (float('nan'), 0.8064), "aji": (0.7224, 0.7559),
                "bpq": (0.6720, 0.7150), "hd95": (51.74, 47.01)}
        print(f"    {'metric':14s} {'this run':>10s} {'run 1':>10s} "
              f"{'run 2':>12s} {'reference':>12s}")
        ref_vals = {"semantic_dice": 0.9433, "object_dice": 0.8716,
                 "object_f1": 0.8015, "aji": 0.7224, "bpq": 0.6720,
                 "hd95": 51.74}
        for m_, (e6, ss) in hist.items():
            print(f"    {m_:14s} {stat[m_][0]:10.4f} {e6:10.4f} {ss:12.4f} "
                  f"{ref_vals[m_]:12.4f}")

        oh = stat["obj_haus"][0]
        print("\n  >>> GlaS comparison table, row (b):")
        print(f"        Obj-Dice  {stat['object_dice'][0]:.4f}")
        print(f"        Obj-F1    {stat['object_f1'][0]:.4f}")
        print(f"        Obj-Haus  {oh:.1f}      <-- the REAL object-level "
              f"Hausdorff (drop the 51.74* HD-95 footnote)")
        print(f"        HD-95     {stat['hd95'][0]:.2f}   (report separately, "
              f"not in the Obj-Haus column)")
        print(f"    note: Obj-Haus {oh:.1f} vs HD-95 {stat['hd95'][0]:.1f}. These "
              f"are different metrics AND different aggregations (area-weighted")
        print(f"          mean of per-object MAXIMA vs one percentile over the "
              f"whole boundary), so neither ordering is guaranteed.")
        print(f"    vs the literature: TA-Net 50.8 | DSE 55.9 | DEA-Net 60.8 | "
              f"Micro-Net 70.4 | SegNet 76.6 | DeepLab 80.5 | DCAN 102.9")
        if len(b) and "object_dice_testA" in b.columns:
            print(f"\n    Test A / Test B split (the 0.75A+0.25B convention):")
            for m_ in ("object_dice", "object_f1", "aji", "obj_haus"):
                a_ = float(b[f"{m_}_testA"].mean()); bb_ = float(b[f"{m_}_testB"].mean())
                print(f"      {m_:12s} A={a_:8.4f}  B={bb_:8.4f}  "
                      f"0.75A+0.25B={0.75 * a_ + 0.25 * bb_:8.4f}  "
                      f"pooled={float(b[m_].mean()):8.4f}")

if CKPT_SCORES_CSV.exists():
    cdf = pd.read_csv(CKPT_SCORES_CSV)
    print("\n" + "-" * 78)
    print("  EXISTING CHECKPOINTS scored (single-seed diagnostics, NOT the study row)")
    print("-" * 78)
    cc = [c for c in ("ckpt", "decoder", "rank", "alpha", "semantic_dice",
                      "object_dice", "object_f1", "aji", "bpq", "hd95",
                      "obj_haus") if c in cdf.columns]
    print(cdf[cc].to_string(index=False))
    bestc = cdf.loc[cdf["aji"].idxmax()]
    print(f"\n  best by AJI: {bestc['ckpt']}  ->  Obj-Haus "
          f"{float(bestc['obj_haus']):.1f}  (AJI {float(bestc['aji']):.4f}, "
          f"Obj-Dice {float(bestc['object_dice']):.4f}, "
          f"HD-95 {float(bestc['hd95']):.2f})")
    print("  use this as a provisional Obj-Haus / a cross-check; the value for "
          "GlaS comparison table is the 3-seed mean above.")

print("\n  OUTPUTS in /kaggle/working:")
for f in (RESULTS_CSV, H1_CSV, CKPT_SCORES_CSV, OUT / "glas_semi_ssl_rows.csv",
          FIGS / "sample_glas.png"):
    print(("    OK  " if Path(f).exists() else "    --  ") + str(f))
print(f"    keep_ckpts/  {len(list(KEEP.glob('*.slim.pt')))} slim checkpoint(s)")
print(f"    glas_cache/  {len(list(CACHE.glob('*.npz')))} cached map file(s)")
print("\n  NEXT: 'Save Version' -> output -> 'New Dataset', attach it next time; "
      "training, caches and the sweep all resume automatically.")
print("=" * 78, flush=True)
