# -*- coding: utf-8 -*-
# =============================================================================
#  B-JEPA  ---  FINAL RUNS OF THE THREE JEPA ARCHITECTURES  (Kaggle, resumable)
# =============================================================================
#  Backbone of all three: frozen Phikon-v2 (ViT-L/16) + DoRA adapters on the
#  attention projections + U-Net decoder (+ HoVer HV head on nuclei data).
#  The JEPA context encoder DROPS the masked patches after the positional
#  embedding (I-JEPA), so masked content cannot leak into the context; the JEPA
#  target encoder is the frozen Phikon-v2 (adapters bypassed); the predictor
#  regresses the target-token embeddings and the label-free H-edge boundary
#  occupancy B_H of the masked blocks:
#      L_adapt = SALT(pred, LN(frozen tokens)) + mu * BCE(pred_bnd, B_H)
#
#   FM      (bjepa_fm)       ONE stage, in-domain JEPA:
#                            L = L_seg + lambda * L_adapt on the tiles it segments
#   FM-SSL  (bjepa_fm_ssl)   TWO stages, out-of-domain JEPA (kept as before):
#                            Stage 1 = L_adapt alone on 25k TCGA tiles (tau_e 1.20),
#                            Stage 2 = supervised fine-tuning from those adapters
#   FM-MIX  (bjepa_fm_semi)  in-domain JEPA + Mean-Teacher co-training at K labels:
#                            L = L_seg(lab) + w(t) L_cons(unlab) + lambda L_adapt(lab+unlab)
#
#  JOBS (pick a PLAN with JEPA_ACCOUNT, or set JOB_ORDER in CELL 1)
#   S    GPU preflight (~5 min): leak check on the real Phikon, cost ratio, memory
#   G N P      FM      on GlaS (3 seeds) / CoNSeP (3 seeds) / PanNuke (3 folds)
#   T          FM-SSL stage 1 (TCGA, leak-free encoder, resumable across sessions)
#   CG CN CP   FM-SSL stage 2 on GlaS / CoNSeP / PanNuke          (needs T)
#   MN MG      FM-MIX on CoNSeP / GlaS at MT_BUDGETS (K labelled images)
#   KN KG      FM at the same K without co-training (the FM-MIX control)
#   U          FM with mu = 0 on CoNSeP (is the boundary term needed?)
#   BG         FM with lambda = 0 on GlaS, same code (control for the GlaS rows)
#   A job may take a subset: "P:1" (fold 1), "MN:16" (K=16), "G:0+2" (seeds 0,2).
#
#  lambda = 0 rows (plain supervised FM, co-training) and the full-context FM-SSL
#  rows are NOT re-trained: they ship with the engine in
#  reference_rows_lambda0.csv and are compared, paired per image, in CELL 10.
#
#  KAGGLE: GPU T4, Internet ON, Secret HF_TOKEN (phikon-v2; TCGA-UT for job T).
#  Resume: attach this notebook's previous output (jepa_out/, jepa_state/).
# =============================================================================


# %% ==========================================================================
# CELL 0 -- environment, wall-clock budget
# =============================================================================
import os, sys, time, subprocess, json, glob, shutil, traceback, hashlib
from pathlib import Path

SESSION_T0 = time.time()
MAX_HOURS = float(os.environ.get("JEPA_MAX_HOURS", "11.3"))
def elapsed():     return (time.time() - SESSION_T0) / 3600.0
def hours_left():  return MAX_HOURS - elapsed()
DEFERRED = []
def budget_ok(need, what=""):
    if hours_left() >= need:
        return True
    DEFERRED.append((what, need))
    print(f"[budget] SKIP {what}: needs ~{need:.1f} h, {hours_left():.1f} h left "
          "-> commit, attach the output, re-run (it resumes).", flush=True)
    return False

INPUT_ROOT = os.environ.get("JEPA_INPUT_ROOT", "/kaggle/input")
WORK = Path(os.environ.get("JEPA_WORK", "/kaggle/working"))
ON_KAGGLE = os.path.isdir("/kaggle/input")

if ON_KAGGLE:
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers",
                    "timm", "huggingface_hub", "datasets", "torchstain", "monai", "einops"],
                   check=False)
import numpy as np
import torch
HAVE_GPU = torch.cuda.is_available()
RUN_JOBS = HAVE_GPU or os.environ.get("JEPA_ALLOW_CPU") == "1"     # CPU = local smoke test
if HAVE_GPU:
    torch.backends.cudnn.benchmark = True
print("torch", torch.__version__, "| GPU:",
      torch.cuda.get_device_name(0) if HAVE_GPU else "NONE", flush=True)


# %% ==========================================================================
# CELL 1 -- configuration  (the ONLY block you normally edit)
# =============================================================================
RUN_VERSION = "j1"
ACCOUNT = os.environ.get("JEPA_ACCOUNT", "A")
PLAN = {
    # account A: holds the TCGA stage-0 cache -> FM-SSL stage 1 runs here
    "A": ["S", "G", "N", "T", "CG", "CN"],          # ~31 GPU-h, 3 sessions
    "B": ["S", "P", "MN:16", "MN:4"],               # ~31 GPU-h, 3 sessions
    # next weekly quota (either account; attach A's jepa_out for the FM-SSL adapter)
    "C": ["S", "CP", "KN:16", "KN:4", "U", "BG"],   # ~33 GPU-h
    "SUMMARY": [],                                  # attach every output -> merged tables
}
JOB_ORDER = PLAN[ACCOUNT]
if os.environ.get("JEPA_JOBS") is not None:
    JOB_ORDER = [j.strip() for j in os.environ["JEPA_JOBS"].split(",") if j.strip()]

SEEDS          = (0, 1, 2)
PANNUKE_FOLDS  = (0, 1, 2)
GLAS_EPOCHS    = 50            # = the recipes of every stored reference row
CONSEP_EPOCHS  = 50
PANNUKE_EPOCHS = 15
if os.environ.get("JEPA_EPOCHS"):                  # local smoke test only
    GLAS_EPOCHS = CONSEP_EPOCHS = PANNUKE_EPOCHS = int(os.environ["JEPA_EPOCHS"])

# in-domain JEPA (FM, FM-MIX)
JEPA_LAMBDA     = 0.5          # L = L_seg + JEPA_LAMBDA * L_adapt
JEPA_MU         = 0.3          # L_adapt = SALT + JEPA_MU * boundary BCE (Stage-1 value)
JEPA_TARGET_POS = 0.25         # tau_e calibrated in-domain: 25% of tissue tokens positive
JEPA_TAU        = 0.0          # >0 pins tau_e instead of calibrating

# FM-SSL stage 1 (T) -- the recipe of the existing FM-SSL adapter, leak fixed
SSL_EPOCHS   = int(os.environ.get("JEPA_SSL_EPOCHS", "30"))
SSL_BATCH    = 32
SSL_TAU      = 1.20            # calibrated on TCGA (25.3% positive)
SSL_OCC      = 0.10
TILE_FETCH   = os.environ.get("JEPA_TILE_FETCH", "stream")   # stream | full | synthetic
SSL_STOP_MARGIN_H = 0.35

# FM-MIX.  Protocol "t5" = the recipe of the stored co-training rows (enh OFF,
# tile-level HV path, tile-dice / object-dice selection) so only the JEPA term differs.
MT_BUDGETS     = {"consep": (4, 16), "glas": (8, 16)}
MT_LAMBDA_CONS = 1.0
MT_PROTOCOL    = "t5"

# plain-model hours per run on a T4 (measured in the recheck runs, incl. test
# scoring); FM/FM-MIX runs are multiplied by the JEPA cost ratio job S measures.
EST_PLAIN = {"glas": 1.6, "consep": 1.4, "pannuke": 4.3, "mt_glas": 0.8, "mt_consep": 0.8}
JEPA_COST_RATIO = 1.7          # prior; replaced by the S measurement

GLAS_OVERRIDE = ""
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
if tok:
    os.environ["HF_TOKEN"] = os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
    from huggingface_hub import login
    login(tok)
    print("HF ok", flush=True)
else:
    assert not (JOB_ORDER and HAVE_GPU), (
        "HF_TOKEN required (owkin/phikon-v2).  Add-ons > Secrets > HF_TOKEN, Internet ON.")


# %% ==========================================================================
# CELL 3 -- engine dataset -> working copy
# =============================================================================
def iglob(pattern):
    return sorted(glob.glob(os.path.join(INPUT_ROOT, "**", pattern), recursive=True))

def _is_prev_output(path):
    d = Path(path if os.path.isdir(path) else os.path.dirname(path))
    for up in (d, *d.parents):
        if (up / "jepa_out").exists() or (up / "jepa_state").exists() \
                or (up / "recheck_out").exists():
            return True
        if up.parent == up or str(up) == INPUT_ROOT:
            break
    return False

SRC = os.environ.get("JEPA_LOCAL_CODE") or None
if not SRC:
    cands = []
    for p in iglob("kaggle_jepa_final.py"):
        d = os.path.dirname(p)
        if _is_prev_output(d):
            continue
        ok = all(os.path.exists(os.path.join(d, m)) for m in (
            "phase2_bench.py", "phase1_ssl.py", "seg_data.py", "seg_eval.py",
            "semi_cotrain.py", "consep_support.py", "bjepa_locator.py",
            "reference_rows_lambda0.csv", "B-JEPA/bjepa/config.py"))
        if ok and "calibrate_h_edge_tau" in Path(d, "seg_data.py").read_text(
                encoding="utf-8", errors="ignore"):
            cands.append((-len(d), d))
    SRC = sorted(cands)[-1][1] if cands else None
assert SRC, ("engine not attached: need the B-JEPA_ENGINE_PANNUKE folder (engine/ of "
             "this repository, with reference_rows_lambda0.csv)")
CODE = str(WORK / "code")
if os.path.exists(CODE):
    shutil.rmtree(CODE)
shutil.copytree(SRC, CODE, ignore=shutil.ignore_patterns(
    "bjepa_state", "__pycache__", ".git", "notebooks", "*.ipynb"))
os.environ["BJEPA_REPO"] = os.path.join(CODE, "B-JEPA")
sys.path.insert(0, CODE)
os.chdir(CODE)
print("code:", SRC, "->", CODE, flush=True)


# %% ==========================================================================
# CELL 4 -- locate inputs, output dirs, stage-1 isolation, restore
# =============================================================================
_OURS = {"jepa_state", "jepa_out", "recheck_state", "recheck_out", "code", "_shim"}
def _not_ours(p):
    """False for files inside a previous output of this (or the recheck) notebook.
    Whole folder names only: the engine's own 'bjepa_state' must NOT match."""
    return not (set(Path(p).parts) & _OURS)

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

# the TCGA stage-0 cache (FM-SSL stage 1 only), read-only
_cm = [p for p in iglob("stage0_cache/cache_meta.json") if _not_ours(p)]
_cm.sort(key=lambda p: not os.path.exists(os.path.join(os.path.dirname(p),
                                                      "phikon_emb.fp16.memmap")))
OLD_CACHE = Path(_cm[0]).parent if _cm else None
HAVE_EMB = bool(OLD_CACHE and (OLD_CACHE / "phikon_emb.fp16.memmap").exists())
print(f"GlaS   : {GLAS or 'NOT ATTACHED'}\nCoNSeP : {CONSEP or 'NOT ATTACHED'}\n"
      f"PanNuke: {len(_pn)} images.npy {'(OK)' if HAVE_PANNUKE else '(need 3 folds)'}\n"
      f"TCGA stage-0 cache: {OLD_CACHE or 'NOT ATTACHED'} "
      f"({'with' if HAVE_EMB else 'WITHOUT'} phikon_emb; only job T needs it)", flush=True)

OUT = WORK / "jepa_out";      OUT.mkdir(parents=True, exist_ok=True)
SLIMS = OUT / "slims";        SLIMS.mkdir(parents=True, exist_ok=True)
ADAPTER_DIR = OUT / "fmssl_adapter"; ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
STATE = WORK / "jepa_state"
for d in ("stage1_ssl", "stage2", "tcga_tiles"):
    (STATE / d).mkdir(parents=True, exist_ok=True)

# Stage-1 isolation: a fresh state root + an input "shim" exposing ONLY the stage-0
# cache, so phase1_ssl can never resume from a full-context stage1_ssl checkpoint.
SHIM = WORK / "_shim"
if SHIM.exists():
    shutil.rmtree(SHIM)
SHIM.mkdir(parents=True)
_input_state = SHIM
if OLD_CACHE:
    try:
        os.symlink(str(OLD_CACHE), str(SHIM / "stage0_cache"), target_is_directory=True)
    except OSError:
        if not (OLD_CACHE.parent / "stage1_ssl").exists():
            _input_state = OLD_CACHE.parent          # no stage1 next to it -> safe
os.environ["BJEPA_STATE_ROOT"] = str(STATE)
os.environ["BJEPA_INPUT_STATE"] = str(_input_state)
os.environ["BJEPA_RESTORE_CACHE"] = "0"

def _newest_first(name):
    ds = glob.glob(os.path.join(INPUT_ROOT, "**", name), recursive=True)
    def _mt(d):
        return max([f.stat().st_mtime for f in Path(d).rglob("*") if f.is_file()], default=0)
    return sorted(ds, key=_mt, reverse=True)

def _adapter_done(root):
    m = Path(root, "fmssl_adapter", "fmssl_meta.json")
    try:
        return bool(json.loads(m.read_text()).get("done"))
    except Exception:
        return False

restored = 0
_prev_outs = _newest_first("jepa_out")
for prev in _prev_outs:
    for f in Path(prev).rglob("*"):
        if f.is_file():
            dst = OUT / f.relative_to(prev)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, dst); restored += 1
T_DONE = _adapter_done(OUT)
for prev in _newest_first("jepa_state"):
    for sub_ in ("stage2", "stage1_ssl", "tcga_tiles"):
        if T_DONE and sub_ != "stage2":
            continue                  # stage 1 finished: its 6 GB of leftovers stay behind
        for f in Path(prev, sub_).glob("*"):
            dst = STATE / sub_ / f.name
            if f.is_file() and not dst.exists():
                shutil.copy(f, dst); restored += 1
print(f"[resume] restored {restored} file(s) from {len(_prev_outs)} previous output(s); "
      f"FM-SSL stage 1 {'DONE' if T_DONE else 'not done'}", flush=True)

TRAIN_CSV = OUT / f"train_rows_{RUN_VERSION}_{ACCOUNT}.csv"
TAU_JSON = OUT / "jepa_tau.json"
S_JSON = OUT / "S_preflight.json"
SSL_META = STATE / "stage1_ssl" / "fmssl_meta.json"
REF_CSV = Path(CODE) / "reference_rows_lambda0.csv"
if S_JSON.exists():
    try:
        JEPA_COST_RATIO = float(json.loads(S_JSON.read_text())["cost_ratio"])
        print(f"[resume] measured JEPA cost ratio {JEPA_COST_RATIO:.2f} (from S)")
    except Exception:
        pass


# %% ==========================================================================
# CELL 5 -- locked env, imports, fast-metric self-test
# =============================================================================
BASE_ENV = {
    "BJEPA_METHODS": "bjepa_fm", "BJEPA_REGIMES": "dora", "BJEPA_DECODER": "unet",
    "BJEPA_FT_BATCH": "8", "BJEPA_TTA": "full", "BJEPA_STAIN_AUG": "randstainna",
    "BJEPA_ENHANCED_LOSS": "1", "BJEPA_TVERSKY_PPO": "0", "BJEPA_USE_HV": "1",
    "BJEPA_HV_MARKER_THR": "0.40", "BJEPA_HV_MIN": "10", "BJEPA_MU_SWEEP": "0.3",
    "BJEPA_MASK_SCHEDULE": "cosine", "BJEPA_REGISTER_TOKENS": "4",
    "PANNUKE_MAX_TRAIN": "0", "PANNUKE_MAX_TEST": "0",
    "BJEPA_CONTEXT_MODE": "drop",                       # I-JEPA token dropping
    "BJEPA_JEPA_LAMBDA": str(JEPA_LAMBDA), "BJEPA_JEPA_MU": str(JEPA_MU),
    "BJEPA_JEPA_TARGET_POS": str(JEPA_TARGET_POS), "BJEPA_JEPA_TAU": str(JEPA_TAU),
    "BJEPA_SOBEL_FIX": "1", "BJEPA_HV_FULLIMG": "1",
    # FM-SSL stage 1 (read by phase1_ssl at call time)
    "BJEPA_SSL_BACKBONE": "phikon", "BJEPA_FORCE_SSL": "1", "BJEPA_MU": "0.3",
    "BJEPA_FM_SSL_EPOCHS": str(SSL_EPOCHS), "BJEPA_FM_SSL_BATCH": str(SSL_BATCH),
}
if os.environ.get("JEPA_EPOCHS"):                  # local smoke test only: no TTA
    BASE_ENV["BJEPA_TTA"] = "none"
for k, v in BASE_ENV.items():
    os.environ[k] = v

import pandas as pd
import config_seg, seg_data, seg_eval, phase2_bench, consep_support, semi_cotrain
from config_seg import scfg
from bjepa.config import cfg, N_TOKENS
from bjepa.models.segmodel import default_arch
from bjepa.runtime import DEVICE
from bjepa.seeding import seed_everything
from bjepa.stain import reset_normalizer, get_normalizer
from bjepa.boundary_gt import h_edge_target
from bjepa.trc import trc_mask, tissue_fraction
from bjepa import metrics as M
import bjepa.data as BD

assert str(cfg.state_root) == str(STATE), (cfg.state_root, STATE)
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
scfg.jepa_mu = JEPA_MU
scfg.jepa_target_pos = JEPA_TARGET_POS


# %% ==========================================================================
# CELL 6 -- shared helpers
# =============================================================================
def load_rows(p):
    return pd.read_csv(p) if Path(p).exists() else pd.DataFrame()

def all_rows():
    fs = sorted(OUT.glob(f"train_rows_{RUN_VERSION}_*.csv"))
    return pd.concat([load_rows(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()

def append_row(p, row):
    pd.concat([load_rows(p), pd.DataFrame([row])], ignore_index=True).to_csv(p, index=False)

def done_tags():
    d = all_rows()
    return set(d["tag"].astype(str)) if len(d) and "tag" in d.columns else set()

_DATA = {}
def data(dataset):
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
    """Macenko reference = first image of the seed-0 carved TRAIN split (PanNuke:
    the fold's first train image), exactly as for the reference rows."""
    reset_normalizer()
    if dataset == "pannuke":
        first = rotation(fold)[0][0]
    else:
        first = phase2_bench._split_train_val(data(dataset)[0], 0)[0][0]
    ref, _ = first.load()
    get_normalizer(reference_uint8=ref)
    assert get_normalizer().fitted, "Macenko normalizer failed to fit"

def set_protocol(fixed):
    """fixed -> image-level recipe: full-image HV targets + Sobel axes; False gives
    the tile-level recipe of the stored co-training rows."""
    os.environ["BJEPA_SOBEL_FIX"] = "1" if fixed else "0"
    scfg.hv_full_image = bool(fixed)

def build(method, hv, jepa, adapter=None, decoder="unet"):
    os.environ["BJEPA_DECODER"] = decoder
    fm = {"adapter": adapter} if adapter is not None else None
    return phase2_bench.build_model(method, "dora", default_arch(), None, None,
                                    fm_adapter=fm, enable_hv=bool(hv),
                                    enable_jepa=bool(jepa)).to(DEVICE)

def slim_state(model):
    tk = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items()
            if (k in tk) or (not k.startswith("encoder."))}

def load_slim(model, path):
    pay = torch.load(path, map_location="cpu", weights_only=False)
    sd = pay.get("slim", pay)
    r = model.load_state_dict(sd, strict=False)
    assert not r.unexpected_keys, r.unexpected_keys[:5]
    miss = sorted({n for n, p in model.named_parameters() if p.requires_grad} - set(sd))
    assert not miss, f"{os.path.basename(str(path))}: missing trainable {miss[:3]}"
    return pay

def full_list(samples):
    ds = seg_data.FullImageDataset(samples)
    return [(ds[i]["img_u8"].numpy().astype(np.uint8),
             ds[i]["inst"].numpy().astype(np.int32)) for i in range(len(ds))]

def score_test(model, dataset, test_samples):
    ld = phase2_bench._loader(seg_data.FullImageDataset(test_samples), 1, False)
    return seg_eval.evaluate_native(model, ld, dataset, verbose=False, tta=scfg.tta_ops())

def metric_row(tm, extra):
    row = dict(extra)
    for k in ("dice", "object_dice", "object_f1", "aji", "bpq", "dq", "sq", "hd95",
              "n_pred", "n_gt"):
        row[k] = float(tm[k])
    for k in ("aji", "bpq"):
        row[f"per_image_{k}"] = json.dumps([float(x) for x in tm["_per_image"][k]])
    return row

def free():
    import gc
    gc.collect()
    if HAVE_GPU:
        torch.cuda.empty_cache()

def jepa_tau(dataset, fold, pool):
    """In-domain tau_e, calibrated once per (dataset, fold) on the TRAIN pool
    (pixels only, no labels) and shared by every seed / architecture."""
    if JEPA_TAU > 0:
        return float(JEPA_TAU)
    key = f"{dataset}_f{fold}"
    cache = json.loads(TAU_JSON.read_text()) if TAU_JSON.exists() else {}
    if key not in cache:
        cache[key] = seg_data.calibrate_h_edge_tau(pool, target_pos=JEPA_TARGET_POS)
        TAU_JSON.write_text(json.dumps(cache, indent=1))
    return float(cache[key])

def fmssl_adapter():
    """The FM-SSL stage-1 adapter produced by job T (this or an attached run)."""
    p = ADAPTER_DIR / "adapted_phikon.pt"
    if not (_adapter_done(OUT) and p.exists()):
        return None
    return torch.load(p, map_location="cpu", weights_only=False)

def est(key, jepa=True):
    return EST_PLAIN[key] * (JEPA_COST_RATIO if jepa else 1.0)

# the three architectures (+ the FM control at K labels)
ARCH = {
    "fm":     dict(method="bjepa_fm",     jepa=True,  label="FM (in-domain JEPA)"),
    "fm_ssl": dict(method="bjepa_fm_ssl", jepa=False, label="FM-SSL (TCGA JEPA -> FT)"),
    "fm_mix": dict(method="bjepa_fm_semi", jepa=True, label="FM-MIX (JEPA + co-training)"),
    "fm_k":   dict(method="bjepa_fm",     jepa=True,  label="FM at K labels (control)"),
    "fm0":    dict(method="bjepa_fm",     jepa=False, label="FM lambda=0 (no JEPA, control)"),
}


# %% ==========================================================================
# CELL 7 -- the generic train-and-score job
# =============================================================================
def train_job(tag, dataset, arm, seed, epochs, select, enh, fixed, split,
              trainer="phase2", lam_cons=0.0, est_h=2.0, jepa_mu=None):
    """arm in ARCH.  split: ('carve',) | ('fold', k) | ('semi', K).
    select: 'object_dice' | 'dice' | 'aji_full' (full-image HV-watershed AJI)."""
    tag = f"{tag}_{RUN_VERSION}"
    if tag in done_tags():
        print(f"[job] skip {tag} (done)", flush=True)
        return None
    A = ARCH[arm]
    adapter = None
    if arm == "fm_ssl":
        pay = fmssl_adapter()
        if pay is None:
            print(f"[job] SKIP {tag}: FM-SSL needs the stage-1 adapter (run job T, or "
                  "attach the output that holds jepa_out/fmssl_adapter)", flush=True)
            return None
        adapter = pay["adapter"]
    kind = scfg.kind(dataset)
    use_hv = bool(scfg.use_hv and kind == "nuclei")
    jepa = A["jepa"]
    scfg.jepa_lambda = JEPA_LAMBDA if jepa else 0.0
    scfg.jepa_mu = JEPA_MU if jepa_mu is None else float(jepa_mu)
    scfg.use_enhanced_loss = bool(enh)
    set_protocol(fixed)
    try:
        fold = 0
        if split[0] == "fold":
            fold = int(split[1])
            prime_stain("pannuke", fold)
            tr_s, val_s, te_s = rotation(fold)
            pool = tr_s
            seed_everything(seed)
            if scfg.val_max and len(val_s) > scfg.val_max:
                ridx = np.random.RandomState(7).permutation(len(val_s))[:scfg.val_max]
                val_s = [val_s[i] for i in sorted(ridx)]
            val_seed, unlab = seed + 100, []
        elif split[0] == "carve":
            prime_stain(dataset)
            tr_all, _, te_s = data(dataset)
            pool = tr_all
            seed_everything(seed)
            tr_s, val_s = phase2_bench._split_train_val(tr_all, seed)
            if scfg.val_max and len(val_s) > scfg.val_max:
                ridx = np.random.RandomState(seed + 7).permutation(len(val_s))[:scfg.val_max]
                val_s = [val_s[i] for i in sorted(ridx)]
            val_seed, unlab = seed + 100, []
        else:                                         # ('semi', K)
            prime_stain(dataset)
            tr_all, _, te_s = data(dataset)
            pool = tr_all
            sem_pool, val_s = phase2_bench._split_train_val(tr_all, 0)
            if scfg.val_max and len(val_s) > scfg.val_max:
                ridx = np.random.RandomState(7).permutation(len(val_s))[:scfg.val_max]
                val_s = [val_s[i] for i in sorted(ridx)]
            val_seed = 100
            seed_everything(seed)
            perm = np.random.RandomState(seed).permutation(len(sem_pool))
            K = int(split[1]) if split[1] and split[1] > 0 else len(sem_pool)
            tr_s = [sem_pool[i] for i in perm[:K]]
            unlab = [sem_pool[i] for i in perm[K:]] if arm == "fm_mix" else []
        tau = jepa_tau(dataset, fold, pool) if jepa else None
        scfg.jepa_tau = tau or 0.0
        val_ds = seg_data.TiledSegDataset(val_s, train=False, seed=val_seed)
        train_ds = seg_data.TiledSegDataset(tr_s, train=True, label_budget=0, seed=seed,
                                            with_hv=use_hv, with_jepa=jepa, jepa_tau=tau)
        val_ld = phase2_bench._loader(val_ds, scfg.ft_batch, False)
        ul_ld = None
        if unlab:
            ul_ld = phase2_bench._loader(seg_data.TiledSegDataset(
                unlab, train=True, seed=seed + 1, with_hv=False, with_jepa=jepa,
                jepa_tau=tau), scfg.ft_batch, True)
        train_ld = phase2_bench._loader(train_ds, scfg.ft_batch, True)
        sel = select
        if select == "aji_full":
            val_ld._full_val = full_list(val_s)
            val_ld._full_dataset = dataset
            sel = "aji"
        model = build(A["method"] if A["method"] != "bjepa_fm_semi" else "bjepa_fm",
                      use_hv, jepa, adapter)
        slim = SLIMS / f"{tag}.slim.pt"
        print(f"\n[job] {tag}: {A['label']} | {dataset} seed={seed} split={split} "
              f"lab={len(tr_s)} val={len(val_s)} unlab={len(unlab)} test={len(te_s)} "
              f"ep={epochs} select={select} enh={enh} fixed={fixed} hv={use_hv} "
              f"lambda={scfg.jepa_lambda} mu={scfg.jepa_mu} tau_e={tau} "
              f"trainer={trainer} lam_cons={lam_cons}", flush=True)
        best, t_train = float("nan"), float("nan")
        if slim.exists():
            best = float(load_slim(model, slim).get("best_val", float("nan")))
            print(f"[job]   restored {slim.name} (no retrain)", flush=True)
        else:
            if not budget_ok(est_h, tag):
                del model
                free()
                return None
            t0 = time.time()
            if trainer == "semi":
                model, best = semi_cotrain.train_semi(
                    model, train_ld, ul_ld, val_ld, regime="dora", kind=kind,
                    epochs=epochs, lambda_cons=lam_cons, ema_decay=0.99, noise_std=0.1,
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
            t_train = (time.time() - t0) / 3600.0
            torch.save({"slim": slim_state(model), "tag": tag, "best_val": float(best),
                        "method": A["method"], "arm": arm, "dataset": dataset,
                        "seed": seed, "split": list(split), "jepa": jepa,
                        "jepa_lambda": scfg.jepa_lambda, "jepa_mu": scfg.jepa_mu,
                        "jepa_tau": tau, "select": select, "enh": enh, "fixed": fixed,
                        "train_hours": t_train}, slim)
            print(f"[job]   trained {60 * t_train:.1f} min, best val {sel}={best:.4f}",
                  flush=True)
        tm = score_test(model, dataset, te_s)
        row = metric_row(tm, {
            "tag": tag, "method": A["method"], "arm": arm, "dataset": dataset,
            "seed": seed, "fold": fold, "split": "/".join(map(str, split)),
            "trainer": trainer, "lambda_cons": lam_cons, "jepa": jepa,
            "jepa_lambda": scfg.jepa_lambda, "jepa_mu": scfg.jepa_mu, "jepa_tau": tau,
            "select": select, "enh": enh, "fixed": fixed, "hv": use_hv, "epochs": epochs,
            "decoder": "unet", "n_lab_train": len(tr_s), "n_val": len(val_s),
            "n_unlab": len(unlab), "n_test": len(te_s), "best_val": best,
            "train_hours": t_train, "account": ACCOUNT})
        append_row(TRAIN_CSV, row)
        print(f"[job]   {tag}: aji={row['aji']:.4f} bpq={row['bpq']:.4f} "
              f"obj={row['object_dice']:.4f} dice={row['dice']:.4f}", flush=True)
        del model
        free()
        return row
    finally:
        set_protocol(True)
        scfg.jepa_lambda = JEPA_LAMBDA
        scfg.jepa_mu = JEPA_MU


# %% ==========================================================================
# CELL 8 -- FM-SSL stage 1 (job T): TCGA JEPA with the leak-free context encoder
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
    """Stream ONLY the first n_need rows of dakomura/tcga-ut (TileSource order)."""
    meta_p = STATE / "tcga_tiles" / "tiles.json"
    data_p = STATE / "tcga_tiles" / "tiles.u8"
    if meta_p.exists() and data_p.exists():
        m = json.loads(meta_p.read_text())
        if m.get("complete") and m.get("n") == n_need:
            return LocalTiles(data_p, n_need)
    from datasets import load_dataset
    print(f"[T] streaming the first {n_need} TCGA-UT tiles ...", flush=True)
    dsd = load_dataset(cfg.hf_dataset, cfg.hf_config, streaming=True)
    mm = np.memmap(data_p, np.uint8, "w+", shape=(n_need, 224, 224, 3))
    i, t0, key = 0, time.time(), None
    for split in ("train", "valid", "validation", "test"):
        if split not in dsd or i >= n_need:
            continue
        for rec in dsd[split]:
            if key is None:
                key = next(k for k, v in rec.items() if hasattr(v, "convert"))
            mm[i] = BD._resize_uint8(np.array(rec[key].convert("RGB")))
            i += 1
            if i % 2500 == 0:
                print(f"[T]   {i}/{n_need} tiles ({time.time() - t0:.0f}s)", flush=True)
            if i >= n_need:
                break
    mm.flush(); del mm
    assert i == n_need, f"only {i} tiles streamed (need {n_need})"
    meta_p.write_text(json.dumps({"n": n_need, "complete": True, "key": key}))
    return LocalTiles(data_p, n_need)

def check_alignment(src, index, n_cached, n_rows=64):
    """The cached SALT targets are only valid if tile src_index i is the SAME
    image Stage 0 cached: tile 0 == macenko_reference, TRC masks agree."""
    ref = np.load(OLD_CACHE / "macenko_reference.npy")
    ref_ok = bool(np.array_equal(src.get(0), ref))
    trc_mm = np.memmap(OLD_CACHE / "trc_mask.u8.memmap", np.uint8, "r",
                       shape=(n_cached, N_TOKENS))
    reset_normalizer()
    norm = get_normalizer(reference_uint8=ref)
    rows = index.sample(n=min(n_rows, len(index)), random_state=0)
    a_trc, d_tf = [], []
    for _, r in rows.iterrows():
        nu8, _H = norm.normalize(src.get(int(r.src_index)))
        tm = trc_mask(nu8)
        a_trc.append(float((tm.reshape(-1).astype(np.uint8) == trc_mm[int(r.cache_row)]).mean()))
        d_tf.append(abs(tissue_fraction(tm) - float(r.tissue_fraction)))
    res = {"tile0_equals_macenko_reference": ref_ok,
           "trc_token_agreement": float(np.mean(a_trc)),
           "median_tissue_fraction_abs_diff": float(np.median(d_tf))}
    res["passed"] = (ref_ok and res["trc_token_agreement"] > 0.98
                     and res["median_tissue_fraction_abs_diff"] < 1e-3)
    return res

class _StopForTime(Exception):
    pass

def job_T(_sub=None):
    if _adapter_done(OUT):
        print("[T] FM-SSL stage-1 adapter already done -> skip"); return
    if not (OLD_CACHE and HAVE_EMB):
        print("[T] needs the TCGA stage-0 cache WITH phikon_emb.fp16.memmap "
              "(bjepa_state/stage0_cache) attached -> skip"); return
    if not budget_ok(1.0, "T FM-SSL stage 1"):
        return
    n_cached = json.loads((OLD_CACHE / "cache_meta.json").read_text())["n_cached"]
    index = pd.read_parquet(OLD_CACHE / "tile_index.parquet")
    n_need = int(index.src_index.max()) + 1
    if TILE_FETCH == "stream":
        src = ensure_tcga_tiles(n_need)
    elif TILE_FETCH == "synthetic":                    # local smoke test only
        src = BD.TileSource(mode="synthetic")
    else:
        src = BD.TileSource(mode="hf")
    al = check_alignment(src, index, n_cached)
    (OUT / "T_alignment.json").write_text(json.dumps(al, indent=1))
    print(f"[T] alignment: {al}", flush=True)
    assert al["passed"], "TCGA tiles do not line up with the cached rows (set TILE_FETCH='full')"
    meta = json.loads(SSL_META.read_text()) if SSL_META.exists() else {}
    meta.update({"tau": SSL_TAU, "occ": SSL_OCC, "epochs": SSL_EPOCHS, "batch": SSL_BATCH,
                 "context_mode": "drop", "mu": 0.3, "done": False})
    SSL_META.write_text(json.dumps(meta, indent=1))

    import phase1_ssl
    orig_ts, orig_save = phase1_ssl.TileSource, phase1_ssl.save_ckpt
    phase1_ssl.TileSource = lambda *a, **k: src

    def _guarded_save(path, **kw):
        orig_save(path, **kw)
        if str(path).endswith("latest_fm.ckpt") and hours_left() < SSL_STOP_MARGIN_H:
            raise _StopForTime()
    phase1_ssl.save_ckpt = _guarded_save
    cfg.h_edge_tau, cfg.h_edge_occupancy = SSL_TAU, SSL_OCC   # fix #10: B_H recomputed
    reset_normalizer()
    finished = False
    try:
        phase1_ssl.run()
        finished = True
    except _StopForTime:
        print("[T] time budget reached -> checkpoint saved; attach this output and "
              "re-run to continue stage 1", flush=True)
    finally:
        phase1_ssl.TileSource, phase1_ssl.save_ckpt = orig_ts, orig_save
        cfg.h_edge_tau, cfg.h_edge_occupancy = 0.10, 0.10
        reset_normalizer()
        free()
    adp = STATE / "stage1_ssl" / "adapted_phikon.pt"
    if finished and adp.exists():
        pay = torch.load(adp, map_location="cpu", weights_only=False)
        shutil.copy(adp, ADAPTER_DIR / "adapted_phikon.pt")
        meta.update({"done": True, "sig": pay.get("sig"),
                     "n_adapter_tensors": len(pay.get("adapter", {})),
                     "sha1": hashlib.sha1(adp.read_bytes()).hexdigest()[:12]})
        SSL_META.write_text(json.dumps(meta, indent=1))
        (ADAPTER_DIR / "fmssl_meta.json").write_text(json.dumps(meta, indent=1))
        for f in list((STATE / "stage1_ssl").glob("*.ckpt")) + \
                list((STATE / "tcga_tiles").glob("*")):
            f.unlink()                       # keep the committed output small
        print(f"[T] DONE: FM-SSL adapter ({meta['n_adapter_tensors']} tensors, "
              f"sha1 {meta['sha1']}) -> {ADAPTER_DIR}", flush=True)


# %% ==========================================================================
# CELL 9 -- the other jobs
# =============================================================================
def job_S(_sub=None):
    """GPU preflight: leak check on the REAL Phikon, JEPA cost ratio, memory."""
    ds_ = "glas" if HAVE_GLAS else ("consep" if HAVE_CONSEP else "pannuke")
    hv = ds_ != "glas"
    prime_stain(ds_)
    pool = data(ds_)[0] if ds_ != "pannuke" else rotation(0)[0]
    samples = pool[:3] if ds_ != "pannuke" else pool[:24]
    res = {"dataset": ds_}
    model = build("bjepa_fm", hv, True)
    enc = model.encoder
    lab = seg_data.TiledSegDataset(samples, train=True, seed=0, with_hv=hv,
                                   with_jepa=True, jepa_tau=1.2)
    x = torch.stack([lab[i]["img"] for i in range(2)]).to(DEVICE)
    model.eval()
    with torch.no_grad():
        a = enc.forward_tokens(x).float()
        b = enc.forward_context(x, torch.arange(196)).float()
        res["context_vs_full_maxrel"] = float((a - b).abs().max() / a.abs().max())
        keep = torch.arange(98)
        x2 = x.clone()
        x2[:, :, 112:, :] = torch.randn_like(x2[:, :, 112:, :])
        c1 = enc.forward_context(x, keep).float()
        c2 = enc.forward_context(x2, keep).float()
        res["leak_maxabs"] = float((c1 - c2).abs().max())
    assert res["context_vs_full_maxrel"] < 1e-3, res
    assert res["leak_maxabs"] < 1e-4, res
    print(f"[S] real FM: token-dropping context == full forward (max rel "
          f"{res['context_vs_full_maxrel']:.1e}); masked pixels move the context by "
          f"{res['leak_maxabs']:.1e} (no leak)", flush=True)
    ld = phase2_bench._loader(lab, scfg.ft_batch, True)
    val = phase2_bench._loader(seg_data.TiledSegDataset(samples[:1], train=False), 8, False)
    times = {}
    for name, lam in (("warm", 0.0), ("plain", 0.0), ("jepa", JEPA_LAMBDA)):
        scfg.jepa_lambda = lam
        if HAVE_GPU:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        phase2_bench._train(model, ld, val, regime="dora", kind=scfg.kind(ds_),
                            dataset=ds_, epochs=1, select_metric="dice",
                            verbose_tag=f"S_{name}")
        if HAVE_GPU:
            torch.cuda.synchronize()
            res[f"peak_gb_{name}"] = torch.cuda.max_memory_allocated() / 2 ** 30
        times[name] = time.time() - t0
    scfg.jepa_lambda = JEPA_LAMBDA
    res["sec_plain"], res["sec_jepa"] = times["plain"], times["jepa"]
    res["cost_ratio"] = max(1.0, times["jepa"] / max(1e-6, times["plain"]))
    ul = phase2_bench._loader(seg_data.TiledSegDataset(samples, train=True, seed=1,
                                                       with_jepa=True, jepa_tau=1.2),
                              scfg.ft_batch, True)
    if HAVE_GPU:
        torch.cuda.reset_peak_memory_stats()
    semi_cotrain.train_semi(model, ld, ul, None, regime="dora", kind=scfg.kind(ds_),
                            epochs=1, lambda_cons=1.0, select_metric="dice",
                            verbose_tag="S_mix")
    if HAVE_GPU:
        res["peak_gb_mix"] = torch.cuda.max_memory_allocated() / 2 ** 30
    global JEPA_COST_RATIO
    JEPA_COST_RATIO = res["cost_ratio"]
    S_JSON.write_text(json.dumps(res, indent=1))
    print(f"[S] {json.dumps(res, indent=1)}", flush=True)
    print("[S] projected hours per run: " + ", ".join(
        f"{k} {est(k):.1f}" for k in EST_PLAIN), flush=True)
    del model
    free()

def _subset(sub, default):
    return tuple(int(s) for s in sub.split("+")) if sub else tuple(default)

def _need(flag, name):
    if not flag:
        print(f"[run] {name} not attached -> skip", flush=True)
    return flag

def _supervised(arm, prefix, sub, jepa_mu=None):
    """FM / FM-SSL on one dataset: the fixed-pipeline recipes of the reference rows."""
    ds_, tagp = prefix
    j = ARCH[arm]["jepa"]
    if ds_ == "glas" and _need(HAVE_GLAS, "GlaS"):
        for s in _subset(sub, SEEDS):
            train_job(f"{tagp}_glas_s{s}", "glas", arm, s, GLAS_EPOCHS, "object_dice",
                      enh=True, fixed=True, split=("carve",), est_h=est("glas", j),
                      jepa_mu=jepa_mu)
    if ds_ == "consep" and _need(HAVE_CONSEP, "CoNSeP"):
        for s in _subset(sub, SEEDS):
            train_job(f"{tagp}_consep_s{s}", "consep", arm, s, CONSEP_EPOCHS, "aji_full",
                      enh=True, fixed=True, split=("carve",), est_h=est("consep", j),
                      jepa_mu=jepa_mu)
    if ds_ == "pannuke" and _need(HAVE_PANNUKE, "PanNuke (3 folds)"):
        for k in _subset(sub, PANNUKE_FOLDS):
            train_job(f"{tagp}_pannuke_f{k}", "pannuke", arm, 0, PANNUKE_EPOCHS,
                      "aji_full", enh=True, fixed=True, split=("fold", k),
                      est_h=est("pannuke", j), jepa_mu=jepa_mu)

def _lowlabel(arm, ds_, sub):
    """FM-MIX (co-training + JEPA) or its FM control at K labels (t5 protocol)."""
    if not _need(HAVE_GLAS if ds_ == "glas" else HAVE_CONSEP, ds_):
        return
    t5 = MT_PROTOCOL == "t5"
    ep = GLAS_EPOCHS if ds_ == "glas" else CONSEP_EPOCHS
    sel = "object_dice" if ds_ == "glas" else ("dice" if t5 else "aji_full")
    tagp = "FMMIX" if arm == "fm_mix" else "FMK"
    for K in _subset(sub, MT_BUDGETS[ds_]):
        for s in SEEDS:
            train_job(f"{tagp}_{ds_}_K{K}_s{s}", ds_, arm, s, ep, sel,
                      enh=not t5, fixed=not t5, split=("semi", K), trainer="semi",
                      lam_cons=MT_LAMBDA_CONS if arm == "fm_mix" else 0.0,
                      est_h=est(f"mt_{ds_}") * (1.0 if arm == "fm_mix" else 0.6))

JOBS = {
    "S": job_S, "T": job_T,
    "G": lambda s: _supervised("fm", ("glas", "FM"), s),
    "N": lambda s: _supervised("fm", ("consep", "FM"), s),
    "P": lambda s: _supervised("fm", ("pannuke", "FM"), s),
    "CG": lambda s: _supervised("fm_ssl", ("glas", "FMSSL"), s),
    "CN": lambda s: _supervised("fm_ssl", ("consep", "FMSSL"), s),
    "CP": lambda s: _supervised("fm_ssl", ("pannuke", "FMSSL"), s),
    "MN": lambda s: _lowlabel("fm_mix", "consep", s),
    "MG": lambda s: _lowlabel("fm_mix", "glas", s),
    "KN": lambda s: _lowlabel("fm_k", "consep", s),
    "KG": lambda s: _lowlabel("fm_k", "glas", s),
    "U": lambda s: _supervised("fm", ("consep", "FMmu0"), s, jepa_mu=0.0),
    # same-code lambda = 0 control for GlaS (its stored reference rows are the 
    # slims, trained by an older code path than the CoNSeP / PanNuke references)
    "BG": lambda s: _supervised("fm0", ("glas", "FM0"), s),
}


# %% ==========================================================================
# CELL 10 -- run the jobs
# =============================================================================
for j in JOB_ORDER:
    name, _, sub = j.partition(":")
    if not RUN_JOBS:
        print(f"[run] {j}: no GPU -> skipped"); continue
    if name == "S" and S_JSON.exists() and not sub:
        print("[run] S: preflight already done -> skip"); continue
    print(f"\n{'=' * 78}\n[run] JOB {j}   (elapsed {elapsed():.2f} h, "
          f"{hours_left():.2f} h left)\n{'=' * 78}", flush=True)
    try:
        JOBS[name](sub or None)
    except Exception as ex:
        print(f"[run] JOB {j} FAILED: {ex}", flush=True)
        traceback.print_exc()
        set_protocol(True)
        scfg.jepa_lambda, scfg.jepa_mu = JEPA_LAMBDA, JEPA_MU
        cfg.h_edge_tau, cfg.h_edge_occupancy = 0.10, 0.10
        if HAVE_GPU:
            torch.cuda.empty_cache()


# %% ==========================================================================
# CELL 11 -- summary: paired per-image comparisons
# =============================================================================
from scipy.stats import wilcoxon

def _per_image(rows, col="per_image_aji"):
    """Seed-averaged per-image vector (PanNuke: folds concatenated in fold order)."""
    if not len(rows):
        return None
    if rows["dataset"].iloc[0] == "pannuke":
        return np.concatenate([np.array(json.loads(r[col]))
                               for _, r in rows.sort_values("fold").iterrows()])
    vecs = [np.array(json.loads(v)) for v in rows[col]]
    if len({len(v) for v in vecs}) != 1:
        return None
    return np.mean(vecs, axis=0)

def _holm(ps):
    ps = np.where(np.isnan(ps), 1.0, ps)
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for i, k in enumerate(order):
        run = max(run, (m - i) * ps[k]); adj[k] = min(1.0, run)
    return adj

def _match(a, b):
    """Restrict b to the seeds (GlaS/CoNSeP) or folds (PanNuke) present in a."""
    if not len(b):
        return b
    key = "fold" if a["dataset"].iloc[0] == "pannuke" else "seed"
    return b[b[key].isin(a[key])]

def _desc(name, r):
    return (f"{name:34s} n={len(r)}  AJI {r.aji.mean():.4f} +- "
            f"{r.aji.std(ddof=1) if len(r) > 1 else float('nan'):.4f}  "
            f"bPQ {r.bpq.mean():.4f}  obj {r.object_dice.mean():.4f}  "
            f"dice {r.dice.mean():.4f}  HD95 {r.hd95.mean():.2f}")

tr = all_rows()
ref = load_rows(REF_CSV)
lines = [f"# B-JEPA final runs ({RUN_VERSION}), {time.strftime('%Y-%m-%d %H:%M')}",
         f"lambda={JEPA_LAMBDA} mu={JEPA_MU} tau_e target={JEPA_TARGET_POS} "
         f"cost ratio={JEPA_COST_RATIO:.2f}", ""]
for p, t in ((S_JSON, "S preflight"), (TAU_JSON, "in-domain tau_e"),
             (ADAPTER_DIR / "fmssl_meta.json", "FM-SSL stage 1"),
             (OUT / "T_alignment.json", "TCGA alignment")):
    if p.exists():
        lines += [f"## {t}", "```", p.read_text(), "```"]
if len(tr):
    show = [c for c in ("tag", "method", "seed", "fold", "split", "jepa_tau", "aji", "bpq",
                        "object_dice", "dice", "hd95", "best_val", "train_hours")
            if c in tr.columns]
    lines += ["## all rows of this run", "```", tr[show].to_string(index=False), "```"]
    comps, stat = [], []
    for ds_ in ("glas", "consep", "pannuke"):
        pre = {"glas": ("T2_glas_b_v2slim", "T2_glas_c_new"),
               "consep": ("T3_consep_b_fixed", "T3_consep_c_new_fixed"),
               "pannuke": ("T4_pannuke_b_fixed", "T4_pannuke_c_new_fixed")}[ds_]
        fm = tr[tr.tag.str.startswith(f"FM_{ds_}")]
        ssl = tr[tr.tag.str.startswith(f"FMSSL_{ds_}")]
        mu0 = tr[tr.tag.str.startswith(f"FMmu0_{ds_}")]
        b0 = ref[ref.tag.str.startswith(pre[0])] if len(ref) else ref
        c0 = ref[ref.tag.str.startswith(pre[1])] if len(ref) else ref
        block = []
        for nm, r in (("FM (in-domain JEPA)", fm), ("FM-SSL (TCGA JEPA, leak-free)", ssl),
                      ("FM, mu=0 (no boundary term)", mu0),
                      ("stored: FM lambda=0 (no JEPA)", _match(fm, b0) if len(fm) else b0),
                      ("stored: FM-SSL, full-context stage 1", _match(ssl, c0) if len(ssl) else c0)):
            if len(r):
                block.append(_desc(nm, r))
        if block:
            lines += [f"## {ds_}", "```"] + block + ["```"]
        for nm, a, b in (("FM vs lambda=0", fm, b0), ("FM-SSL vs lambda=0", ssl, b0),
                         ("FM vs FM-SSL", fm, ssl), ("FM-SSL drop-context vs full-context", ssl, c0),
                         ("FM vs FM mu=0", fm, mu0)):
            if not (len(a) and len(b)):
                continue
            b = _match(a, b)
            if not len(b):
                continue
            a = _match(b, a)
            va, vb = _per_image(a), _per_image(b)
            if va is None or vb is None or len(va) != len(vb) or not len(va):
                continue
            p = float(wilcoxon(va, vb).pvalue) if np.any(va != vb) else float("nan")
            stat.append((ds_, nm, float(np.mean(va - vb)), p, len(va)))
    if stat:
        lines += ["", "## paired per-image AJI (seed-averaged), Wilcoxon; Holm over the "
                  "3 datasets within each comparison", "```"]
        for nm in dict.fromkeys(s[1] for s in stat):
            grp = [s for s in stat if s[1] == nm]
            adj = _holm(np.array([s[3] for s in grp]))
            for (ds_, _, d, p, n), pa in zip(grp, adj):
                lines.append(f"{nm:26s} {ds_:8s} n={n:5d}  delta AJI {d:+.4f}  "
                             f"p={p:.2e}  p_Holm={pa:.2e}")
        lines.append("```")
    low = tr[tr.tag.str.startswith(("FMMIX_", "FMK_"))]
    if len(low):
        lines += ["## low-label regime (per seed AJI; stored rows = lambda 0)", "```"]
        for (ds_, K), g in low.groupby([low.dataset, low.split.str.split("/").str[1]]):
            K = int(K)
            mix = g[g.tag.str.startswith("FMMIX_")]
            fmk = g[g.tag.str.startswith("FMK_")]
            out = f"{ds_} K={K}:"
            if len(mix):
                out += f" FM-MIX {mix.aji.mean():.4f} (n={len(mix)})"
            if len(fmk):
                out += f" | FM@K {fmk.aji.mean():.4f} (n={len(fmk)})"
            refs = [("stored co-training", f"T5_{ds_}_dsemi_K{K}_s"),
                    ("stored FM@K lambda=0", f"T5_{ds_}_bmatched_K{K}_s")]
            for lab, pre in refs:
                r = ref[ref.tag.str.startswith(pre)] if len(ref) else ref
                if ds_ == "consep" and K == 16 and "co-training" in lab and len(ref):
                    r = pd.concat([r, ref[ref.tag.str.startswith("T7_consep_dsemi_K16_s0")]])
                r = r.drop_duplicates("seed") if len(r) else r
                if len(r) and len(mix):
                    dd = [float(mix[mix.seed == s].aji.iloc[0]) - float(r[r.seed == s].aji.iloc[0])
                          for s in mix.seed if (r.seed == s).any()]
                    out += (f" | FM-MIX vs {lab} {r.aji.mean():.4f}: {np.mean(dd):+.4f} "
                            f"({sum(x > 0 for x in dd)}/{len(dd)} seeds)")
            if len(mix) and len(fmk):
                dd = [float(mix[mix.seed == s].aji.iloc[0]) - float(fmk[fmk.seed == s].aji.iloc[0])
                      for s in mix.seed if (fmk.seed == s).any()]
                if dd:
                    out += (f" | FM-MIX vs FM@K: {np.mean(dd):+.4f} "
                            f"({sum(x > 0 for x in dd)}/{len(dd)} seeds)")
            lines.append(out)
        lines.append("```")
if DEFERRED:
    lines += ["## DEFERRED to the next session", "```"]
    lines += [f"{w:42s} needs ~{h:.1f} h" for w, h in DEFERRED]
    lines += [f"(session used {elapsed():.2f} h of {MAX_HOURS} h)", "```"]
(OUT / f"SUMMARY_{ACCOUNT}.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
os.chdir(str(WORK))
shutil.rmtree(CODE, ignore_errors=True)       # no second copy of the engine in the output
shutil.rmtree(SHIM, ignore_errors=True)
print(f"\n[done] outputs in {OUT} and {STATE}.  Save Version -> attach it next session.",
      flush=True)
