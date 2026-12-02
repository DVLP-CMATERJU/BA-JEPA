# -*- coding: utf-8 -*-
# =============================================================================
#  B-JEPA  ---  qualitative figures  (Kaggle, one notebook per dataset)
# =============================================================================
#  Draws two figure sets for GlaS, PanNuke or CoNSeP (set DATASET in CELL 1):
#
#   SET A  panel_<ds>_img<N>.png      2 rows: full field and zoom crop of
#          [ image | ground truth | GT boundary | (a) | (b) | (c) | (d) ]
#          as instance maps (one colour per object).
#   SET B  fullgrad_<ds>_img<N>.png   1 row on one 224 x 224 tile:
#          [ image | ground truth | (a) | (b) | (c) | (d) ], FullGrad attribution
#          for (b)-(d) and Grad-CAM for the probe (a).
#
#  Checkpoints that are not attached are trained in CELL 7 (the probe (a): 60
#  epochs; the co-training model (d): the stored configuration) and saved to
#  /kaggle/working/keep_ckpts/, so a later run can attach them.
#
#  KAGGLE SETUP
#   1. Accelerator: GPU T4 or P100.   Internet: ON (Phikon-v2 and grad-cam).
#   2. Secrets: HF_TOKEN (optional; Phikon-v2 is not gated).
#   3. Inputs: (a) the engine folder (engine/ of this repository); (b) the dataset;
#      (c) the model checkpoints, named qa_phikon.ckpt, qb_bjepa_fm.ckpt,
#      qc_bjepa_fm_ssl.ckpt and qd_bjepa_fm_mix.ckpt.
# =============================================================================


# %% ==========================================================================
# CELL 0 -- environment, GPU, wall-clock budget
# =============================================================================
import os, sys, time, subprocess, json, glob, shutil
from pathlib import Path

SESSION_T0 = time.time()
MAX_HOURS = 11.0                 # Kaggle kills at 12 h; stop early so it commits


def hours_left():
    return MAX_HOURS - (time.time() - SESSION_T0) / 3600.0


def elapsed():
    return (time.time() - SESSION_T0) / 3600.0


def budget_ok(need_hours, what=""):
    if hours_left() >= need_hours:
        return True
    print(f"[budget] SKIP {what}: needs ~{need_hours:.1f} h, only "
          f"{hours_left():.1f} h left. Commit, save the output as a dataset, "
          f"attach it and re-run.", flush=True)
    return False


print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers",
                "timm", "huggingface_hub", "torchstain", "monai", "einops",
                "grad-cam"], check=False)
import torch
assert torch.cuda.is_available(), "GPU required -- Settings > Accelerator > GPU"
torch.backends.cudnn.benchmark = True
print("torch", torch.__version__, "| cuda", torch.cuda.get_device_name(0), flush=True)


# %% ==========================================================================
# CELL 1 -- run configuration  (the ONLY block you normally edit)
# =============================================================================
DATASET = "consep"              # "glas" | "pannuke" | "consep"   <-- CHANGE ME

MAKE_SET_A = True               # instance / boundary panels, 7 columns
MAKE_SET_B = True               # FullGrad-CAM strips, 6 columns
TRAIN_MISSING = True            # train the one model that has no checkpoint

N_PANELS = 6                    # how many test images to render per set
PANEL_TTA = True                # D4 TTA on the non-HV (watershed) path, as the
                                # reference eval does.  HV models are single-pass
                                # by construction -- seg_eval does the same.

CAM_TARGET = "gt"               # "gt"   -> every model is asked to explain the
                                #           SAME (true) foreground: the only
                                #           comparison that isolates the model.
                                # "pred" -> each model explains its own mask.
CAM_UPSCALE = 3                 # display magnification of the 224 px CAM tile
CAM_IMAGE_WEIGHT = 0.45         # how much H&E shows through the heatmap

# Per-dataset recipe.  These reproduce the runs the checkpoints came from --
# changing them means the figure no longer matches the reported numbers.
RECIPE = {
    "glas":    dict(decoder="unet", select="object_dice", epochs=50,
                    enh="on", use_hv=False, zoom=256, probe_epochs=60),
    "pannuke": dict(decoder="unet", select="dice", epochs=50,
                    enh="on", use_hv=True, zoom=128, probe_epochs=60),
    "consep":  dict(decoder="unet", select="dice", epochs=50,
                    enh="on", use_hv=True, zoom=256, probe_epochs=60),
}[DATASET]

# CoNSeP (d): the configuration `run_semi` scored but did not save.
# budget 0 = the full-label control, so (d) is compared with (a)/(b)/(c) at
# EQUAL supervision -- the only fair reading of a four-way qualitative panel.
# Set 8 or 16 to render the low-label regime the reference co-training table reports.
SEMI_BUDGET = 0
SEMI_SEED = 1                   # seed 1 is the best of the three at budget 0
SEMI_LAMBDA = 1.0
SEMI_EMA = 0.99
SEMI_NOISE = 0.1

# HV post-processing operating point: the engine defaults, which is what
# instance-head table were produced with.
HV_MARKER_THR = 0.40
HV_MIN_SIZE = 10

# PanNuke: the caps the a/b/c checkpoints were trained under.
PANNUKE_MAX_TRAIN = 500
PANNUKE_MAX_TEST = 400

# LoRA/DoRA alpha cannot be recovered from weights; every checkpoint here was
# trained at the engine default.
CKPT_DEFAULT_ALPHA = 16.0
CKPT_RANK_FALLBACK = 8

# Checkpoint discovery.  First pattern that yields EXACTLY ONE file wins; two
# matches is a hard error, never a guess (a "b.best.ckpt" exists for both GlaS
# and PanNuke, and picking the wrong one is invisible in the output).
CKPT_PATTERNS = {
    "a": ["qa_phikon.*", "*phikon_probe*.slim.pt", "a.best.ckpt"],
    "b": ["qb_bjepa_fm.*", "*_bjepa_fm_dora.slim.pt", "b.best.ckpt"],
    "c": ["qc_bjepa_fm_ssl.*", "*_bjepa_fm_ssl_dora.slim.pt", "c.best.ckpt"],
    "d": ["qd_bjepa_fm_mix.*", "*semi*.ckpt", "dsemi.best.ckpt"],
}
CKPT_OVERRIDE = {}              # e.g. {"b": "/kaggle/input/.../qb_bjepa_fm.ckpt"}

DATA_OVERRIDE = ""              # pin the dataset root if auto-detection misfires

LABELS = {"a": "Phikon", "b": "BJEPA-FM", "c": "BJEPA-FM-SSL",
          "d": "BJEPA-FM-MIX"}
METHOD_OF = {"a": "phikon", "b": "bjepa_fm", "c": "bjepa_fm_ssl",
             "d": "bjepa_fm"}   # (d) is (b)'s architecture, trained differently

print(f"DATASET={DATASET}  recipe={RECIPE}", flush=True)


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
if tok:
    os.environ["HF_TOKEN"] = os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
    try:
        from huggingface_hub import login
        login(tok)
        print("HF login ok", flush=True)
    except Exception as e:
        print("HF login failed (continuing -- phikon-v2 is not gated):", e)
else:
    print("no HF_TOKEN -- fine: owkin/phikon-v2 is NOT gated (verified against "
          "the HF API, gated=false). Internet must still be ON.", flush=True)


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

# Auto-copy auxiliary scripts if they are in parent / sibling input directories
for extra_file in ("semi_cotrain.py", "selftest_semi.py"):
    if not os.path.exists(os.path.join(CODE, extra_file)):
        matches = glob.glob(f"/kaggle/input/**/{extra_file}", recursive=True)
        if matches:
            shutil.copy(matches[0], os.path.join(CODE, extra_file))
            print(f"copied {extra_file} <- {matches[0]}", flush=True)

os.environ["BJEPA_REPO"] = os.path.join(CODE, "B-JEPA")
sys.path.insert(0, CODE)
os.chdir(CODE)
assert os.path.exists(os.path.join(CODE, "B-JEPA", "bjepa", "config.py")), \
    "bundled B-JEPA package missing from the code dataset"
if DATASET == "consep" and SEMI_BUDGET is not None:
    assert os.path.exists(os.path.join(CODE, "semi_cotrain.py")), (
        "semi_cotrain.py missing from the code dataset -- CoNSeP (d) cannot be "
        "trained. Re-upload B-JEPA_ENGINE_PANNUKE including semi_cotrain.py. "
        "(This is exactly why the PanNuke (d) panel was never produced.)")
print("code copy   :", CODE, flush=True)

ADAPTER_SRC = next(iter(glob.glob(os.path.join(SRC, "**", "adapted_phikon.pt"),
                                  recursive=True)), None)
print("adapter     :", ADAPTER_SRC or "NOT FOUND -> (c) built without its "
                                      "SSL init (harmless: the trained adapter "
                                      "is inside the checkpoint)", flush=True)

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
# CELL 4 -- locate the dataset, output dirs, restore a previous run
# =============================================================================
# Every dataset is located by CONTENT, never by folder name.  Name matching is
# unsafe here: the checkpoint dataset "bjepa-qual-ckpts-glas" also contains the
# substring "glas" and sorts before "glasmiccai2015-...", so a name test would
# pick it as the GlaS root and the notebook would train on nothing.
_ANNO_EXT = (".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg")

if DATASET == "glas":
    ROOT = DATA_OVERRIDE or os.environ.get("BJEPA_GLAS_ROOT", "")
    if ROOT and not os.path.isdir(ROOT):
        print(f"[data] {ROOT!r} is not a directory -> auto-detecting")
        ROOT = ""
    if not ROOT:
        subtree = {}
        for a in glob.glob("/kaggle/input/**/*_anno.*", recursive=True):
            if os.path.splitext(a)[1].lower() not in _ANNO_EXT:
                continue
            d = os.path.dirname(a)
            while len(d) > len("/kaggle/input"):
                subtree[d] = subtree.get(d, 0) + 1
                d = os.path.dirname(d)
        if subtree:
            print("[data] directories holding GlaS-style annotations:")
            for d, c in sorted(subtree.items(), key=lambda kv: -kv[1])[:8]:
                print(f"         {c:4d}  {d}")
        ok = [d for d, c in subtree.items() if c >= 160]
        assert ok, ("GlaS not found. Attach the Warwick-QU / GlaS MICCAI 2015 "
                    "dataset (165 *_anno.bmp files), or set DATA_OVERRIDE.")
        ROOT = max(ok, key=lambda d: d.count(os.sep))
    os.environ["BJEPA_GLAS_ROOT"] = ROOT
    n_anno = len([a for a in glob.glob(ROOT + "/**/*_anno.*", recursive=True)
                  if os.path.splitext(a)[1].lower() in _ANNO_EXT])
    print(f"GlaS root   : {ROOT}  ({n_anno} annotation files)", flush=True)
    assert n_anno >= 160, f"expected >=165 GlaS annotations, found {n_anno}"

elif DATASET == "pannuke":
    ROOT = DATA_OVERRIDE
    if ROOT:
        os.environ["PANNUKE_ROOT"] = ROOT
        print("PanNuke root: (pinned)", ROOT, flush=True)
    else:
        dirs = []
        for img in sorted(glob.glob("/kaggle/input/**/images.npy", recursive=True)):
            d = os.path.dirname(img)
            parent = os.path.dirname(d)
            if any(os.path.exists(os.path.join(d, m)) for m in ("masks.npy", "Masks.npy")):
                dirs.append(d)
            elif any(os.path.exists(os.path.join(parent, m, "masks.npy")) for m in ("Masks", "masks")):
                dirs.append(parent)
            elif any(os.path.exists(os.path.join(parent, m)) for m in ("masks.npy", "Masks.npy")):
                dirs.append(parent)
        dirs = sorted(list(set(dirs)))
        print(f"PanNuke     : {len(dirs)} candidate fold dir(s)")
        for d in dirs:
            print("             ", d)
        assert len(dirs) >= 3, (
            f"PanNuke needs all THREE folds (found {len(dirs)}). With fewer, "
            "get_eval_splits falls back to a streamed pool and the test set is "
            "NOT the fold-3 the checkpoints were evaluated on.")
        ROOT = "/kaggle/input" if any("Part " in d or "part" in d.lower() for d in dirs) else os.path.commonpath(dirs)

else:  # consep
    ROOT = DATA_OVERRIDE
    if ROOT and not os.path.isdir(ROOT):
        ROOT = ""
    if not ROOT:
        cands = []
        for d in glob.glob("/kaggle/input/**/Train/Images", recursive=True):
            r = os.path.dirname(os.path.dirname(d))
            if os.path.isdir(os.path.join(r, "Test", "Images")):
                cands.append((r,
                              len(glob.glob(os.path.join(r, "Train", "Images", "*"))),
                              len(glob.glob(os.path.join(r, "Test", "Images", "*")))))
        if cands:
            print("[data] CoNSeP-shaped directories found:")
            for r, a, b in cands:
                print(f"         train={a:3d} test={b:3d}  {r}")
        assert cands, ("CoNSeP not attached. Need <root>/Train/Images + "
                       "<root>/Test/Images (+ Labels/*.mat), or set DATA_OVERRIDE.")
        exact = [c for c in cands if c[1] == 27 and c[2] == 14]
        ROOT = (exact or cands)[0][0]
    os.environ["BJEPA_CONSEP_ROOT"] = ROOT
    print(f"CoNSeP root : {ROOT}", flush=True)

OUT = Path(f"/kaggle/working/qual_{DATASET}"); OUT.mkdir(parents=True, exist_ok=True)
FIGA = OUT / "setA_panels";  FIGA.mkdir(exist_ok=True)
FIGB = OUT / "setB_fullgrad"; FIGB.mkdir(exist_ok=True)
ARR = OUT / "arrays";        ARR.mkdir(exist_ok=True)
KEEP = Path("/kaggle/working/keep_ckpts"); KEEP.mkdir(parents=True, exist_ok=True)
STATE = "/kaggle/working/bjepa_state"
os.environ["BJEPA_STATE_ROOT"] = STATE
os.environ["BJEPA_RESTORE_CACHE"] = "0"
Path(STATE, "stage1_ssl").mkdir(parents=True, exist_ok=True)
Path(STATE, "stage2_bench").mkdir(parents=True, exist_ok=True)
if ADAPTER_SRC:
    shutil.copy(ADAPTER_SRC, Path(STATE, "stage1_ssl", "adapted_phikon.pt"))

# resume: pull back anything a previous run of THIS notebook produced
restored = 0
for f in glob.glob(f"/kaggle/input/**/qual_{DATASET}/**/*.png", recursive=True):
    dst = OUT / Path(f).parent.name / Path(f).name
    if dst.parent.exists() and not dst.exists():
        shutil.copy(f, dst); restored += 1
for pat in ("qa_phikon.ckpt", "qd_bjepa_fm_mix.ckpt"):
    for f in glob.glob(f"/kaggle/input/**/keep_ckpts/{pat}", recursive=True):
        dst = KEEP / os.path.basename(f)
        if not dst.exists():
            shutil.copy(f, dst); restored += 1; print("resumed <-", f)
print(f"restored {restored} artefact(s)", flush=True)


# %% ==========================================================================
# CELL 5 -- locked env, imports, registration, stain priming, split sanity
# =============================================================================
BASE_ENV = {
    "BJEPA_DATASETS":        DATASET,
    "BJEPA_METHODS":         "bjepa_fm",
    "BJEPA_REGIMES":         "dora",
    "BJEPA_DECODER":         RECIPE["decoder"],
    "BJEPA_SELECT_METRIC":   RECIPE["select"],
    "BJEPA_FT_EPOCHS":       str(RECIPE["epochs"]),
    "BJEPA_PROBE_EPOCHS":    str(RECIPE["probe_epochs"]),
    "BJEPA_FT_BATCH":        "8",
    "BJEPA_BUDGETS":         "0",
    "BJEPA_SEEDS":           "0",
    "BJEPA_TTA":             "full" if PANEL_TTA else "none",
    "BJEPA_STAIN_AUG":       "randstainna",
    "BJEPA_ENHANCED_LOSS":   "1" if RECIPE["enh"] == "on" else "0",
    "BJEPA_TVERSKY_PPO":     "0",
    "BJEPA_USE_HV":          "1" if RECIPE["use_hv"] else "0",
    "BJEPA_HV_MARKER_THR":   str(HV_MARKER_THR),
    "BJEPA_HV_MIN":          str(HV_MIN_SIZE),
    "BJEPA_MU_SWEEP":        "0.3",
    "BJEPA_MASK_SCHEDULE":   "cosine",
    "BJEPA_REGISTER_TOKENS": "4",
    "BJEPA_RESTORE_CACHE":   "0",
    "GLAS_MAX_TEST":         "0",
    "PANNUKE_MAX_TRAIN":     str(PANNUKE_MAX_TRAIN),
    "PANNUKE_MAX_TEST":      str(PANNUKE_MAX_TEST),
}
for k, v in BASE_ENV.items():
    os.environ[k] = v

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
from matplotlib.patches import Rectangle
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

import config_seg, seg_data, seg_eval, phase2_bench
from config_seg import scfg
from bjepa.config import cfg
from bjepa.data import to_student_tensor
from bjepa.hv import hv_to_instances
from bjepa.models.segmodel import default_arch
from bjepa.postprocess import to_instances
from bjepa.runtime import DEVICE
from bjepa.seeding import seed_everything
from bjepa import metrics as M

if DATASET == "consep":
    import consep_support
    # the fast metrics are MANDATORY at CoNSeP density (~627 nuclei/image);
    # the stock O(n^2) pairwise is unusable there.
    consep_support.install()

config_seg.apply_ssl_overrides(cfg)
cfg.save_every_sec = 900

fold, TR_ALL, VAL_ALL, TE_ALL = seg_data.get_eval_splits(DATASET, seed=0)[0]
_rgb0, _inst0 = TE_ALL[0].load()
print(f"split: train={len(TR_ALL)} val={'carved' if VAL_ALL is None else len(VAL_ALL)} "
      f"test={len(TE_ALL)}  img0={_rgb0.shape}  objects={len(np.unique(_inst0)) - 1}",
      flush=True)
if DATASET == "consep":
    assert len(TR_ALL) == 27 and len(TE_ALL) == 14, \
        f"unexpected CoNSeP split {len(TR_ALL)}/{len(TE_ALL)} (expected 27/14)"
print(f"kind={scfg.kind(DATASET)}  post={scfg.post_params(DATASET)}  "
      f"tile={scfg.tile}", flush=True)

# ---- Macenko stain reference: fitted on a TRAIN image, as the engine does ---
# get_normalizer is a fit-once process-wide singleton, so
# whichever image touches it first owns the reference for the whole session.
# Priming it from test data leaks test colour statistics and silently changes
# every prediction below.  The engine's ordering differs by dataset: PanNuke
# supplies an explicit val fold so phase2 trains on train_samples[0]; GlaS and
# CoNSeP carve val out of train, so the reference is the CARVED train's first.
from bjepa.stain import reset_normalizer, get_normalizer      # noqa: E402


def prime_stain():
    reset_normalizer()
    if VAL_ALL is None:
        tr_s, _ = phase2_bench._split_train_val(TR_ALL, 0)
    else:
        tr_s = TR_ALL
    ref, _ = tr_s[0].load()
    get_normalizer(reference_uint8=ref)
    idx = next((i for i, s in enumerate(TR_ALL) if s is tr_s[0]), "?")
    print(f"[stain] Macenko reference = TR_ALL[{idx}] "
          f"({'carved-train' if VAL_ALL is None else 'train'} first image)",
          flush=True)


def assert_stain_primed():
    assert get_normalizer().fitted, \
        "Macenko normalizer is NOT primed -- call prime_stain first ."


prime_stain()
print("SANITY OK", flush=True)


# %% ==========================================================================
# CELL 6 -- checkpoint discovery, architecture sniffing, model build
# =============================================================================
def sniff_ckpt(sd):
    """Recover the architecture from the tensors.
       U-Net -> head.stem1.* ; CellVTA -> head.inject.* ; SegFormer -> head.fuse.*
       Phikon FM -> encoder.model.* ; DoRA -> encoder.*.m ; rank = A.shape[0]
       HV head -> hv_head.*
       (a) PhikonProbe -> top-level sem./bnd. convs and NO head.* ."""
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
        for k in ("model", "slim", "state_dict"):
            if k in payload and isinstance(payload[k], dict):
                return payload[k]
        if payload and all(hasattr(v, "shape") for v in payload.values()):
            return payload
    raise ValueError("unrecognised checkpoint layout")


def build(method, decoder, adapter=None, hv=False, regime="dora"):
    os.environ["BJEPA_DECODER"] = decoder or RECIPE["decoder"]
    arch = default_arch()
    fm = {"adapter": adapter} if adapter is not None else None
    if method in ("phikon", "scratch", "bjepa"):
        hv = False
    return phase2_bench.build_model(method, regime, arch, None, None,
                                    fm_adapter=fm, enable_hv=bool(hv)).to(DEVICE)


def load_adapter():
    p = Path(STATE, "stage1_ssl", "adapted_phikon.pt")
    if not p.exists():
        return None
    return torch.load(p, map_location="cpu", weights_only=False).get("adapter")


def find_ckpt(letter):
    """Exactly one match, or a hard error.  Never a guess."""
    if CKPT_OVERRIDE.get(letter):
        p = CKPT_OVERRIDE[letter]
        assert os.path.exists(p), f"CKPT_OVERRIDE[{letter!r}] does not exist: {p}"
        return p
    for pat in CKPT_PATTERNS[letter]:
        hits = sorted(set(glob.glob(f"/kaggle/input/**/{pat}", recursive=True)
                          + glob.glob(str(KEEP / pat))))
        # de-duplicate identical basenames (KEEP mirrors /kaggle/input)
        seen, uniq = set(), []
        for h in hits:
            b = os.path.basename(h)
            if b not in seen:
                seen.add(b); uniq.append(h)
        if len(uniq) == 1:
            return uniq[0]
        if len(uniq) > 1:
            raise RuntimeError(
                f"({letter}) pattern {pat!r} matched {len(uniq)} files -- "
                f"ambiguous, refusing to guess:\n  " + "\n  ".join(uniq) +
                f"\nSet CKPT_OVERRIDE[{letter!r}] to the one you mean.")
    return None


def load_model(letter, path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    sd = _state_of(payload)
    info = sniff_ckpt(sd)
    print(f"\n[ckpt] ({letter}) {os.path.basename(path)}  "
          f"({os.path.getsize(path) / 1e6:.0f} MB)")
    print(f"[ckpt]   detected: backbone={info['backbone']} decoder={info['decoder']} "
          f"peft={info['peft']} rank={info['rank']} hv={info['hv']} "
          f"probe={info['probe']} tensors={info['n_keys']}")
    assert info["backbone"] == "phikon", \
        f"({letter}) is not a Phikon-backbone checkpoint -- wrong file attached?"

    if info["probe"]:
        assert letter == "a", (f"{os.path.basename(path)} is a frozen PROBE but "
                               f"was matched as ({letter}) -- check CKPT_PATTERNS")
        model = build("phikon", None, regime="probe")
    else:
        assert letter != "a", (f"{os.path.basename(path)} is an ADAPTED model but "
                               f"was matched as (a) phikon -- check CKPT_PATTERNS")
        cfg.lora_rank = int(info["rank"] or CKPT_RANK_FALLBACK)
        cfg.lora_alpha = float(CKPT_DEFAULT_ALPHA)
        method = METHOD_OF[letter]
        adapter = load_adapter() if method == "bjepa_fm_ssl" else None
        model = build(method, info["decoder"], adapter, hv=info["hv"],
                      regime=info["peft"] or "dora")

    res = model.load_state_dict(sd, strict=False)
    assert not res.unexpected_keys, (
        f"({letter}) {len(res.unexpected_keys)} unexpected keys, e.g. "
        f"{res.unexpected_keys[:3]} -- architecture mismatch")
    train_keys = {n for n, p in model.named_parameters() if p.requires_grad}
    absent = sorted(k for k in (train_keys - set(sd)) if not k.startswith("teacher."))
    assert not absent, (f"({letter}) {len(absent)} trainable tensors missing "
                        f"(e.g. {absent[:3]}) -- architecture mismatch")
    print(f"[ckpt]   loaded OK: {len(train_keys)} trainable tensors, 0 unexpected",
          flush=True)
    model.eval()
    cfg.lora_rank, cfg.lora_alpha = 8, 16.0
    os.environ["BJEPA_DECODER"] = RECIPE["decoder"]
    del payload, sd
    return model


CKPTS = {k: find_ckpt(k) for k in "abcd"}
print("\n[ckpt] resolved:")
for k in "abcd":
    print(f"        ({k}) {LABELS[k]:14s} {CKPTS[k] or '--- MISSING ---'}")
MISSING = [k for k in "abcd" if CKPTS[k] is None]
print(f"[ckpt] missing: {MISSING or 'none'}", flush=True)


# %% ==========================================================================
# CELL 7 -- train the ONE model that has no checkpoint
# =============================================================================
# GlaS   -> (a) the frozen Phikon probe.  No probe checkpoint survived any run.
# CoNSeP -> (d) the Mean-Teacher model.  run_semi() scores it and then deletes
#           the weights, which is why no CoNSeP semi checkpoint exists.
# Everything else is already on disk; this cell is a no-op on later runs.
def train_probe(dst):
    from phase2_bench import _train
    seed_everything(0)
    if VAL_ALL is None:
        tr_s, val_s = phase2_bench._split_train_val(TR_ALL, 0)
    else:
        tr_s, val_s = TR_ALL, VAL_ALL
    if scfg.val_max and len(val_s) > scfg.val_max:
        ridx = np.random.RandomState(7).permutation(len(val_s))[:scfg.val_max]
        val_s = [val_s[i] for i in sorted(ridx)]
    tr_ds = seg_data.TiledSegDataset(tr_s, train=True, label_budget=0, seed=0)
    val_ds = seg_data.TiledSegDataset(val_s, train=False, seed=100)
    tr_loader = phase2_bench._loader(tr_ds, scfg.ft_batch, True)
    val_loader = phase2_bench._loader(val_ds, scfg.ft_batch, False)
    model = build("phikon", None, regime="probe")
    print(f"[train-a] {len(tr_ds)} tiles / {len(tr_s)} imgs, "
          f"{scfg.probe_epochs} epochs, select={RECIPE['select']}", flush=True)
    best = _train(model, tr_loader, val_loader, regime="probe",
                  kind=scfg.kind(DATASET), dataset=DATASET,
                  epochs=scfg.probe_epochs, select_metric=RECIPE["select"],
                  verbose_tag=f"qa_probe_{DATASET}", best_path=str(dst))
    print(f"[train-a] done, best val {RECIPE['select']}={best:.4f} -> {dst}",
          flush=True)
    del model
    torch.cuda.empty_cache()
    return best


def train_semi_model(dst):
    from semi_cotrain import train_semi
    from bjepa.runtime import save_ckpt
    kind = scfg.kind(DATASET)
    use_hv = bool(scfg.use_hv and kind == "nuclei")
    if VAL_ALL is None:
        tr_pool, val_s = phase2_bench._split_train_val(TR_ALL, 0)
    else:
        tr_pool, val_s = TR_ALL, VAL_ALL
    if scfg.val_max and len(val_s) > scfg.val_max:
        ridx = np.random.RandomState(7).permutation(len(val_s))[:scfg.val_max]
        val_s = [val_s[i] for i in sorted(ridx)]
    seed_everything(SEMI_SEED)
    perm = np.random.RandomState(SEMI_SEED).permutation(len(tr_pool))
    b = SEMI_BUDGET if SEMI_BUDGET and SEMI_BUDGET > 0 else len(tr_pool)
    lab = [tr_pool[i] for i in perm[:b]]
    unlab = [tr_pool[i] for i in perm[b:]]
    print(f"[train-d] budget={SEMI_BUDGET} seed={SEMI_SEED}: {len(lab)} labeled / "
          f"{len(unlab)} unlabeled / {len(val_s)} val", flush=True)
    lab_ds = seg_data.TiledSegDataset(lab, train=True, seed=SEMI_SEED, with_hv=use_hv)
    val_ds = seg_data.TiledSegDataset(val_s, train=False, seed=100)
    lab_loader = phase2_bench._loader(lab_ds, scfg.ft_batch, True)
    val_loader = phase2_bench._loader(val_ds, scfg.ft_batch, False)
    ul_loader = None
    if unlab:
        ul_ds = seg_data.TiledSegDataset(unlab, train=True, seed=SEMI_SEED + 1,
                                         with_hv=False)
        ul_loader = phase2_bench._loader(ul_ds, scfg.ft_batch, True)
    model = build("bjepa_fm", RECIPE["decoder"], hv=use_hv, regime="dora")
    model, bestv = train_semi(model, lab_loader, ul_loader, val_loader,
                              regime="dora", kind=kind, epochs=RECIPE["epochs"],
                              lambda_cons=SEMI_LAMBDA, ema_decay=SEMI_EMA,
                              noise_std=SEMI_NOISE, select_metric=RECIPE["select"],
                              verbose_tag=f"qd_semi_{DATASET}_b{SEMI_BUDGET}"
                                          f"_s{SEMI_SEED}")
    save_ckpt(str(dst), model=model, epoch=RECIPE["epochs"],
              extra={"best_val": float(bestv), "budget": int(SEMI_BUDGET),
                     "seed": int(SEMI_SEED)})
    print(f"[train-d] done, best val {RECIPE['select']}={bestv:.4f} -> {dst}",
          flush=True)
    del model
    torch.cuda.empty_cache()
    return bestv


if TRAIN_MISSING and MISSING:
    assert set(MISSING) <= {"a", "d"}, (
        f"missing {MISSING} -- only (a) and (d) can be re-trained here. "
        f"(b) and (c) must be attached; re-training them would not reproduce "
        f"the reference numbers from this notebook.")
    if "a" in MISSING:
        need = 1.2 if DATASET != "pannuke" else 2.0
        if budget_ok(need, "training the (a) probe"):
            train_probe(KEEP / "qa_phikon.ckpt")
            CKPTS["a"] = str(KEEP / "qa_phikon.ckpt")
    if "d" in MISSING:
        if budget_ok(1.8, "training the (d) Mean-Teacher model"):
            train_semi_model(KEEP / "qd_bjepa_fm_mix.ckpt")
            CKPTS["d"] = str(KEEP / "qd_bjepa_fm_mix.ckpt")
    MISSING = [k for k in "abcd" if CKPTS[k] is None]

USABLE = [k for k in "abcd" if CKPTS[k]]
assert USABLE, "no checkpoints at all -- nothing to render"
if MISSING:
    print(f"\n!! rendering WITHOUT {MISSING} -- those columns will be omitted, "
          f"and the figure is NOT the four-model panel the study asks for.",
          flush=True)
print(f"[ckpt] rendering columns: {USABLE}", flush=True)


# %% ==========================================================================
# CELL 8 -- prediction + drawing helpers
# =============================================================================
_PP = dict(scfg.post_params(DATASET))
_FILL = _PP.pop("fill_hole_max", 0)
_SPECK = _PP.pop("speck_min", 0)
_WIN = seg_eval._make_window(scfg.tile)


@torch.no_grad()
def predict(model, norm_u8):
    """(sem, inst).  HV models take the single-pass distance path, everything
    else the D4-TTA watershed path -- exactly as seg_eval.evaluate_native does,
    so these masks are the ones the reported metrics were computed from."""
    assert_stain_primed()
    if getattr(model, "hv_head", None) is not None:
        sem, _bnd, hv = seg_eval._predict_single(model, norm_u8, _WIN, want_hv=True)
        inst = hv_to_instances(sem, np.transpose(hv, (2, 0, 1)),
                               sem_thr=_PP["sem_thr"], min_size=HV_MIN_SIZE,
                               grad_ksize=scfg.hv_grad_ksize,
                               marker_thr=HV_MARKER_THR)
    else:
        ops = scfg.tta_ops() if PANEL_TTA else ["id"]
        sem, bnd = seg_eval._predict_full(model, norm_u8, ops, _WIN)
        inst = to_instances(sem, bnd, **_PP)
    return sem, inst.astype(np.int32)


def color_instances(inst, seed=0):
    """Vivid per-object colours on black, with a 1 px black rim so touching
    objects stay visually separate -- which is the entire point of the figure."""
    rng = np.random.RandomState(seed)
    n = int(inst.max())
    lut = np.zeros((n + 1, 3), np.uint8)
    if n:
        hsv = np.stack([rng.uniform(0, 1, n),
                        rng.uniform(0.55, 1.0, n),
                        rng.uniform(0.75, 1.0, n)], 1)
        lut[1:] = (hsv_to_rgb(hsv) * 255).astype(np.uint8)
    out = lut[np.clip(inst, 0, n)]
    if n:
        rim = find_boundaries(inst, mode="inner") & (inst > 0)
        out[rim] = 0
    return out


def boundary_overlay(rgb, inst, colour=(255, 255, 0)):
    ov = rgb.copy()
    if int(inst.max()):
        ov[find_boundaries(inst, mode="inner") & (inst > 0)] = colour
    return ov


def densest_window(inst, size):
    """Top-left corner of the size x size window containing the most foreground.
    Deterministic, so the zoom crop is reproducible."""
    H, W = inst.shape
    size = int(min(size, H, W))
    fg = (inst > 0).astype(np.float32)
    dens = ndi.uniform_filter(fg, size=size, mode="constant")
    dens[:size // 2, :] = -1; dens[-(size // 2 + 1):, :] = -1
    dens[:, :size // 2] = -1; dens[:, -(size // 2 + 1):] = -1
    cy, cx = np.unravel_index(int(np.argmax(dens)), dens.shape)
    y = int(np.clip(cy - size // 2, 0, H - size))
    x = int(np.clip(cx - size // 2, 0, W - size))
    return y, x, size


def pick_images(n):
    """The n test images with the most annotated objects.  PanNuke tiles are
    mostly sparse, so 'first n' would render near-empty panels."""
    counts = []
    for i, s in enumerate(TE_ALL):
        _, inst = s.load()
        counts.append((len(np.unique(inst)) - 1, i))
    counts.sort(key=lambda t: (-t[0], t[1]))
    idx = sorted(i for _, i in counts[:n])
    print(f"[pick] test images {idx} "
          f"(objects: {[c for c, i in counts[:n]]})", flush=True)
    return idx


IDX = pick_images(N_PANELS)
FULL = seg_data.FullImageDataset(TE_ALL)


def load_case(i):
    """raw RGB (for display), Macenko-normalised RGB (what the model sees),
    and the padded GT -- all on the SAME padded grid."""
    item = FULL[i]
    norm_u8 = item["img_u8"].numpy().astype(np.uint8)
    gt = item["inst"].numpy().astype(np.int32)
    raw, _ = TE_ALL[i].load()
    raw = seg_data._pad_to_min(raw, scfg.tile)
    return raw, norm_u8, gt


# %% ==========================================================================
# CELL 9 -- SET A: the 7-column instance / boundary panels
# =============================================================================
COLS_A = ["image", "gt", "bnd"] + list(USABLE)
TITLE_A = {"image": "Original Image", "gt": "Ground Truth",
           "bnd": "GT Boundary"}


def panel_setA(i, cache):
    raw, norm_u8, gt = cache["raw"], cache["norm"], cache["gt"]
    zy, zx, zs = densest_window(gt, RECIPE["zoom"])
    sl = (slice(zy, zy + zs), slice(zx, zx + zs))

    # the count / AJI goes on a SECOND TITLE LINE, not an xlabel: an xlabel sits
    # below the axes and is overrun by the zoom row underneath it.
    # Only columns that were actually computed are drawn -- if the wall-clock
    # budget cut the model loop short, the panel says so by omission rather than
    # crashing halfway through a session.
    cols = [c for c in COLS_A if c in ("image", "gt", "bnd") or c in cache["inst"]]
    tiles, titles = [], []
    for c in cols:
        if c == "image":
            tiles.append(raw)
            titles.append(f"{TITLE_A[c]}\ntest #{i}")
        elif c == "gt":
            tiles.append(color_instances(gt, seed=0))
            titles.append(f"{TITLE_A[c]}\nn={int(gt.max())}")
        elif c == "bnd":
            tiles.append(boundary_overlay(raw, gt))
            titles.append(f"{TITLE_A[c]}\nannotated contours")
        else:
            inst = cache["inst"][c]
            tiles.append(color_instances(inst, seed=0))
            titles.append(f"({c}) {LABELS[c]}\n"
                          f"AJI={cache['aji'][c]:.3f}   n={int(inst.max())}")

    ncol = len(tiles)
    fig, ax = plt.subplots(2, ncol, figsize=(2.9 * ncol, 6.4))
    for j, (im, t) in enumerate(zip(tiles, titles)):
        ax[0, j].imshow(im)
        ax[0, j].set_title(t, fontsize=10.5, fontweight="bold", pad=6,
                           linespacing=1.35)
        ax[1, j].imshow(im[sl])
        for r in (0, 1):
            ax[r, j].set_xticks([]); ax[r, j].set_yticks([])
            for sp in ax[r, j].spines.values():
                sp.set_linewidth(0.8); sp.set_color("0.25")
    ax[0, 0].add_patch(Rectangle((zx, zy), zs, zs, fill=False,
                                 edgecolor="yellow", linewidth=2.0))
    ax[1, 0].set_ylabel("zoom", fontsize=10, fontweight="bold")
    fig.suptitle(f"{DATASET.upper()}  test #{i}  --  instance segmentation, "
                 f"native resolution", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    out = FIGA / f"panel_{DATASET}_img{i}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


MANIFEST = {"dataset": DATASET, "columns_A": COLS_A, "images": IDX,
            "recipe": RECIPE, "checkpoints": {k: CKPTS[k] for k in "abcd"},
            "semi": {"budget": SEMI_BUDGET, "seed": SEMI_SEED},
            "tta": bool(PANEL_TTA), "cam_target": CAM_TARGET, "per_image": {}}


# %% ==========================================================================
# CELL 10 -- SET B: the 6-column FullGrad (Seg-Grad-CAM) strips
# =============================================================================
# FullGrad = |input-gradient x input| + the bias-gradient map of every Conv2d /
# BatchNorm2d in the network, all rescaled to the input and summed.  It needs no
# choice of target layer, which is what makes it comparable across four models
# whose decoders differ -- a layer-specific CAM would not be.
#
# The tile is 224 x 224 because that is the ONLY size these models accept:
# PhikonProbe reshapes its tokens with a hard-coded cfg.grid (14) and
# cfg.img_size (224).  Displaying it at CAM_UPSCALE keeps the figure readable.
import contextlib
import torch.nn as nn


class SemLogits(nn.Module):
    """FullGrad wants one tensor; the models return (sem, bnd[, hv])."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        out = self.m(x)
        return out[0] if isinstance(out, (tuple, list)) else out


# --------------------------------------------------------------------------- #
# FullGrad hooks EVERY Conv2d / BatchNorm2d that has a bias, then asserts it
# collected exactly one gradient per hooked layer.  These models have heads that
# do NOT feed the semantic logits -- the boundary head always, the HV head on
# nuclei, `bnd` on the frozen probe -- so those layers never fire their backward
# hook and the assertion blows up.  Temporarily removing their bias takes them
# out of FullGrad's own layer predicate, which is the smallest change that keeps
# the attribution exactly the published FullGrad over the semantic path.  Their
# weights are untouched and the bias objects are restored on the way out; only
# the sem logits are ever read, so the heads' own outputs do not matter.
# --------------------------------------------------------------------------- #
OFFPATH_ATTRS = ("bnd", "boundary", "hv_head")


@contextlib.contextmanager
def hide_offpath_biases(model):
    saved = []
    for attr in OFFPATH_ATTRS:
        root = getattr(model, attr, None)
        if not isinstance(root, nn.Module):
            continue
        for m in root.modules():
            if isinstance(m, (nn.Conv2d, nn.BatchNorm2d)) and m.bias is not None:
                saved.append((m, m.bias))
                m.bias = None
    try:
        yield len(saved)
    finally:
        for m, b in saved:
            m.bias = b


def cam_candidates(model):
    """Conv layers that plausibly feed the semantic logits, best first.
    Each is tried in turn and the first one that actually receives a gradient
    wins -- guessing wrong is otherwise silent (Grad-CAM just sees None)."""
    out = []
    head = getattr(model, "head", None)
    if isinstance(head, nn.Module):           # SegModel: head.sem is the last conv
        out += [c for n, c in head.named_modules()
                if isinstance(c, nn.Conv2d) and not n.endswith("sem")][::-1]
        out += [c for n, c in head.named_modules()
                if isinstance(c, nn.Conv2d) and n.endswith("sem")]
    for name in ("teacher", "encoder"):       # PhikonProbe: the patch embedding
        sub = getattr(model, name, None)
        if isinstance(sub, nn.Module):
            out += [c for c in sub.modules() if isinstance(c, nn.Conv2d)][::-1]
    out += [c for c in model.modules() if isinstance(c, nn.Conv2d)]
    seen, uniq = set(), []
    for c in out:
        if id(c) not in seen:
            seen.add(id(c)); uniq.append(c)
    return uniq


def cam_window(gt, size=None):
    size = int(size or scfg.tile)
    return densest_window(gt, size)


def run_fullgrad(model, tile_u8, target_mask):
    """One 224 x 224 attribution map in [0, 1], plus the method that produced it."""
    from pytorch_grad_cam import FullGrad, GradCAM
    from pytorch_grad_cam.utils.model_targets import SemanticSegmentationTarget

    x = to_student_tensor(tile_u8).unsqueeze(0).to(DEVICE)
    wrapped = SemLogits(model).eval()
    tgt = [SemanticSegmentationTarget(0, target_mask.astype(np.float32))]

    g, method = None, None
    try:
        with hide_offpath_biases(model) as n_hidden:
            with FullGrad(model=wrapped, target_layers=[]) as cam:
                g = cam(input_tensor=x, targets=tgt)[0]
        method = f"fullgrad(-{n_hidden} off-path bias layers)"
    except Exception as ex:
        print(f"    FullGrad failed ({type(ex).__name__}: {ex}); "
              f"falling back to Grad-CAM", flush=True)
        last = ex
        for layer in cam_candidates(model):
            try:
                with GradCAM(model=wrapped, target_layers=[layer]) as cam:
                    g = cam(input_tensor=x, targets=tgt)[0]
                method = f"gradcam:{type(layer).__name__}"
                break
            except Exception as e2:
                last = e2
        if g is None:
            raise RuntimeError(f"no usable CAM layer on the semantic path: {last}")

    g = np.nan_to_num(np.asarray(g, np.float32))
    rng = float(g.max() - g.min())
    return ((g - g.min()) / rng if rng > 1e-12 else np.zeros_like(g)), method


def strip_setB(i, cache):
    if not cache.get("cam"):
        return None
    from pytorch_grad_cam.utils.image import show_cam_on_image
    raw_t, gt_t = cache["cam_raw"], cache["cam_gt"]
    zs = raw_t.shape[0]
    base01 = raw_t.astype(np.float32) / 255.0
    tiles = [raw_t, color_instances(gt_t, seed=0)]
    titles = ["Original Image", "Ground Truth"]
    for k in USABLE:
        if k not in cache["cam"]:
            continue
        tiles.append(show_cam_on_image(base01, cache["cam"][k], use_rgb=True,
                                       image_weight=CAM_IMAGE_WEIGHT))
        titles.append(LABELS[k])

    ncol = len(tiles)
    fig, ax = plt.subplots(1, ncol, figsize=(2.8 * ncol, 3.3))
    for j, (im, t) in enumerate(zip(tiles, titles)):
        ax[j].imshow(np.kron(im, np.ones((CAM_UPSCALE, CAM_UPSCALE, 1), im.dtype))
                     if CAM_UPSCALE > 1 else im)
        ax[j].set_title(t, fontsize=11, fontweight="bold", pad=7)
        ax[j].set_xticks([]); ax[j].set_yticks([])
        for sp in ax[j].spines.values():
            sp.set_linewidth(0.8); sp.set_color("0.25")
    fig.suptitle(f"FullGrad (Seg-Grad-CAM) -- {DATASET} img{i}   "
                 f"[target = {'ground-truth' if CAM_TARGET == 'gt' else 'own'} "
                 f"foreground, {zs} px tile]", fontsize=11, y=1.02)
    fig.tight_layout()
    out = FIGB / f"fullgrad_{DATASET}_img{i}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- #
# MODEL-MAJOR compute pass.  Each checkpoint is loaded ONCE and used for every
# image and both figure sets.  Image-major would reload four 1.2 GB Phikon
# models per image -- 24 loads instead of 4, roughly 40 wasted minutes on GlaS
# and PanNuke.  They cannot simply stay resident: four ViT-L models do not fit
# in 16 GB of VRAM together.
# --------------------------------------------------------------------------- #
print("\n" + "=" * 68 + "\nCOMPUTE -- predictions and attributions, one model at "
      "a time\n" + "=" * 68, flush=True)
CACHE = {}
for i in IDX:
    raw, norm_u8, gt = load_case(i)
    zy, zx, zs = cam_window(gt)
    sl = (slice(zy, zy + zs), slice(zx, zx + zs))
    CACHE[i] = {"raw": raw, "norm": norm_u8, "gt": gt, "inst": {}, "aji": {},
                "cam": {}, "cam_raw": raw[sl],
                "cam_norm": np.ascontiguousarray(norm_u8[sl]),
                "cam_gt": gt[sl], "cam_box": (zy, zx, zs)}
    np.save(ARR / f"img{i}_gt.npy", gt.astype(np.int32))
    if int(gt[sl].max()) == 0:
        print(f"  test#{i}: no annotated object in any {zs} px window -> no "
              f"Set B strip for this image", flush=True)

for k in USABLE:
    if not budget_ok(0.1, f"model ({k})"):
        break
    t0 = time.time()
    model = load_model(k, CKPTS[k])
    for i in IDX:
        c = CACHE[i]
        if MAKE_SET_A:
            _sem, inst = predict(model, c["norm"])
            c["inst"][k] = inst
            c["aji"][k] = float(M.get_fast_aji(c["gt"], inst))
            np.save(ARR / f"img{i}_{k}_inst.npy", inst.astype(np.int32))
            print(f"  test#{i} ({k}) AJI={c['aji'][k]:.4f} "
                  f"n_pred={int(inst.max())} n_gt={int(c['gt'].max())}", flush=True)
        if MAKE_SET_B and int(c["cam_gt"].max()) > 0:
            if CAM_TARGET == "gt":
                mask = c["cam_gt"] > 0
            else:
                sem_t, _ = predict(model, c["cam_norm"])
                mask = sem_t > _PP["sem_thr"]
                if mask.sum() == 0:
                    mask = np.ones_like(c["cam_gt"], bool)
            g, used = run_fullgrad(model, c["cam_norm"], mask)
            c["cam"][k] = g
            print(f"  test#{i} ({k}) CAM via {used}", flush=True)
    del model
    torch.cuda.empty_cache()
    print(f"[model] ({k}) {LABELS[k]} finished in {time.time() - t0:.0f}s "
          f"[{elapsed():.2f} h]", flush=True)

if MAKE_SET_A:
    print("\n" + "=" * 68 + "\nSET A -- instance / boundary panels\n" + "=" * 68,
          flush=True)
    for i in IDX:
        if not CACHE[i]["inst"]:
            continue
        p = panel_setA(i, CACHE[i])
        MANIFEST["per_image"].setdefault(str(i), {}).update(
            {"aji": CACHE[i]["aji"], "n_gt": int(CACHE[i]["gt"].max()),
             "panel": p.name})
        print(f"  wrote {p}", flush=True)

if MAKE_SET_B:
    print("\n" + "=" * 68 + "\nSET B -- FullGrad (Seg-Grad-CAM) strips\n" + "=" * 68,
          flush=True)
    for i in IDX:
        p = strip_setB(i, CACHE[i])
        if p:
            MANIFEST["per_image"].setdefault(str(i), {})["fullgrad"] = p.name
            print(f"  wrote {p}", flush=True)


# %% ==========================================================================
# CELL 11 -- manifest + summary
# =============================================================================
(OUT / f"manifest_{DATASET}.json").write_text(json.dumps(MANIFEST, indent=2),
                                              encoding="utf-8")

print("\n" + "=" * 68)
print(f"QUALITATIVE FIGURES -- {DATASET.upper()}")
print("=" * 68)
print(f"Set A (instance/boundary, {len(COLS_A)} columns): "
      f"{len(list(FIGA.glob('*.png')))} panel(s) in {FIGA}")
print(f"Set B (FullGrad, {2 + len(USABLE)} columns):        "
      f"{len(list(FIGB.glob('*.png')))} strip(s) in {FIGB}")
print(f"instance arrays: {len(list(ARR.glob('*.npy')))} .npy in {ARR}")
if MISSING:
    print(f"\nMISSING MODELS: {MISSING} -- those columns are absent.")
print("\nper-image AJI:")
hdr = "  img  " + "".join(f"{LABELS[k]:>15s}" for k in USABLE)
print(hdr)
for i in IDX:
    if str(i) in MANIFEST["per_image"] and "aji" in MANIFEST["per_image"][str(i)]:
        row = MANIFEST["per_image"][str(i)]["aji"]
        print(f"  {i:<5d}" + "".join(f"{row.get(k, float('nan')):>15.4f}"
                                     for k in USABLE))
for k in ("qa_phikon.ckpt", "qd_bjepa_fm_mix.ckpt"):
    if (KEEP / k).exists():
        print(f"\nTRAINED THIS SESSION: {KEEP / k} "
              f"({(KEEP / k).stat().st_size / 1e6:.0f} MB)")
        print("  -> save this output as a Kaggle dataset and attach it next "
              "time; CELL 7 will then skip the training entirely.")
print(f"\nelapsed {elapsed():.2f} h")
print("=" * 68, flush=True)
