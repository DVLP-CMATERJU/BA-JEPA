# -*- coding: utf-8 -*-
# =============================================================================
#  BA-JEPA  ---  TIER __TIER__ RUNS  (Kaggle, self-contained, resumable)
# =============================================================================
#  Paste this WHOLE file into ONE code cell of a Kaggle notebook and press
#  "Save Version -> Save & Run All (Commit)".  It needs the engine dataset
#  B-JEPA_ENGINE_PANNUKE (the engine/ folder of this repository): this file
#  carries every job itself and only imports the engine's library code.
#
#  Models: code arm -> model letter (code arm names as used in the runs)
#    A  phikon frozen probe                       (not trained here)
#    B  fm0     bjepa_fm, lambda=0                BA-JEPA
#    C  fm/fm_k bjepa_fm, lambda=0.5              BA-JEPA-J  (in-domain JEPA)
#    D  fm_ssl  bjepa_fm_ssl (TCGA stage 1)       BA-JEPA-PT
#    E  mix0    bjepa_fm_semi, lambda=0           BA-JEPA-MT (Mean-Teacher co-training)
#    F  fm_mix  bjepa_fm_semi, lambda=0.5         BA-JEPA-MT-J
#
#  Tiers are INDEPENDENT: each writes only tier<N>_out/ + tier<N>_state/ and
#  restores only those.  Attaching another tier's output does nothing.
#
#  RESUME (same or another account): attach the previous output of THIS tier
#  (Add Input -> Your Work / Notebook Output), OR download that output as a zip,
#  upload it as a Kaggle dataset (zip or unzipped, any folder depth), attach it.
#  Finished jobs are skipped, a half-trained job continues from its checkpoint.
#
#  Set JEPA_MAX_HOURS below to (hours of GPU quota left this week - 0.5) if
#  that is less than 11.3, so the run always stops cleanly and saves.
#
#  Tier 5 (one session, ~9-11 h): qualitative figures with all six models
#  A-F, per-object McNemar tests and TOST equivalence tests.  No new results
#  except (A) on PanNuke, which is trained in this tier.
#
#  Tier 6 (several sessions / accounts, split with the JEPA_JOBS secret): every
#  run still needed to make the tables uniform across GlaS, PanNuke and CoNSeP.
#  GlaS and CoNSeP list their files in folder order, so the split, the K-label
#  subset, the stain reference and tau_e all follow the ATTACHED COPY.  Job GORD
#  checks the copy against the order of tiers 1-3 (the reference order) and every GlaS /
#  CoNSeP job of tier 6 is skipped unless it matches.
# =============================================================================
TIER = "__TIER__"
PART = "__PART__"          # optional split of a tier into parts (empty = one file)

# %% ==========================================================================
# CELL 0 -- environment, wall-clock budget
# =============================================================================
import os, sys, time, subprocess, json, glob, shutil, traceback, hashlib, zipfile, signal
import re, contextlib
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
          "-> it runs in the next session (attach this output).", flush=True)
    return False

class _StopForTime(Exception):
    pass

INPUT_ROOT = os.path.abspath(os.environ.get("JEPA_INPUT_ROOT", "/kaggle/input"))
WORK = Path(os.environ.get("JEPA_WORK", "/kaggle/working")).resolve()
ON_KAGGLE = os.path.isdir("/kaggle/input") and INPUT_ROOT == "/kaggle/input"
_PSUF = f"_part{PART.rstrip('b')}" if PART else ""     # part 1b continues the folders of part 1
OUT_NAME, STATE_NAME = f"tier{TIER}{_PSUF}_out", f"tier{TIER}{_PSUF}_state"
_LEGACY = ({"A": ["1", "4", "5", "6"], "B": ["2", "7", "8", "11"], "C": ["3", "9", "10"]}
           .get(PART, []) if TIER == "7" else [])
LEGACY_OUT = [f"tier7_part{p}_out" for p in _LEGACY]
LEGACY_STATE = [f"tier7_part{p}_state" for p in _LEGACY]
if TIER == "7":
    # tier 7: a fixed 11.3 h per session, no secrets or add-ons.  When the session ends
    # (or Kaggle's 12 h limit), start a new notebook with this output attached.
    MAX_HOURS = 11.3
elif ON_KAGGLE and not os.environ.get("JEPA_MAX_HOURS"):
    # no-edit override: Add-ons > Secrets > JEPA_MAX_HOURS = (weekly GPU hours left - 0.5)
    try:
        from kaggle_secrets import UserSecretsClient
        MAX_HOURS = min(11.3, float(UserSecretsClient().get_secret("JEPA_MAX_HOURS")))
    except Exception:
        pass
print(f"[budget] this session stops cleanly at {MAX_HOURS:.2f} h", flush=True)

if ON_KAGGLE:
    print(subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout)
    # transformers is PINNED: newer releases rename the Dinov2 attention Linears, the
    # engine's DoRA matcher then wraps 0 layers (DoRA silently off) and every stored
    # checkpoint (keys ...attention.attention.query.A) fails to load.
    pkgs = ["transformers==4.57.3", "timm", "huggingface_hub", "datasets", "torchstain",
            "monai", "einops"] + (["optuna"] if TIER == "3" else []) \
           + (["grad-cam"] if TIER == "5" else [])
    subprocess.run([sys.executable, "-m", "pip", "install", "-q"] + pkgs, check=False)
import numpy as np
import torch
def _dora_layout_check():
    """Hard stop BEFORE any training if this transformers build names the Dinov2
    attention Linears differently from the stored checkpoints / the engine's DoRA matcher."""
    import transformers
    from transformers import Dinov2Config, Dinov2Model
    m = Dinov2Model(Dinov2Config(hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                                 intermediate_size=64, image_size=28, patch_size=14))
    names = [n for n, mod in m.named_modules() if isinstance(mod, torch.nn.Linear)
             and ".attention." in n and n.rsplit(".", 1)[-1] in ("query", "key", "value", "dense")]
    want = {"encoder.layer.0.attention.attention.query", "encoder.layer.0.attention.attention.key",
            "encoder.layer.0.attention.attention.value", "encoder.layer.0.attention.output.dense"}
    if set(names) != want:
        raise SystemExit("!" * 78 + f"\ntransformers {transformers.__version__} names the attention "
                         f"Linears {sorted(names)} instead of {sorted(want)}: DoRA would be OFF and the "
                         "stored checkpoints would not load.  Pin transformers==4.57.3 "
                         "(pip install transformers==4.57.3, then restart the kernel).")
    print(f"[env] transformers {transformers.__version__}: DoRA attention layout OK", flush=True)
_dora_layout_check()
HAVE_GPU = torch.cuda.is_available()
RUN_JOBS = HAVE_GPU or os.environ.get("JEPA_ALLOW_CPU") == "1"     # CPU = local smoke test
if ON_KAGGLE and not HAVE_GPU:
    raise SystemExit(
        "\n" + "!" * 78 + "\nNO GPU IN THIS SESSION -> nothing would train.\n"
        "Fix: right panel > Session options > ACCELERATOR = 'GPU T4 x2' (or 'GPU P100'),\n"
        "then Save Version > Save & Run All (Commit).  If the GPU option is greyed out,\n"
        "phone-verify the Kaggle account or wait for the weekly GPU quota to reset.\n"
        + "!" * 78)
if HAVE_GPU:
    torch.backends.cudnn.benchmark = True
print(f"TIER {TIER} | torch", torch.__version__, "| GPU:",
      torch.cuda.get_device_name(0) if HAVE_GPU else "NONE", flush=True)


# %% ==========================================================================
# CELL 1 -- configuration
# =============================================================================
RUN_VERSION = "j1"
PLAN = {
    # Tier 1: full-label runs.  Session 1 runs S, T, N:2, BG, MN:4; this list is the
    # second session.  C needs the stage-1 adapter of job T -> attach the tier-1 output.
    # Full list: ["S", "T", "N:2", "BG", "MN:4", "CG", "CN", "CP", "MG:0", "MN:0"]
    "1": ["BG:2", "CG", "CN", "CP", "MN:4", "MG:0", "MN:0"],
    # Tier 2: (C) and (F) in the low-label tables + lambda sensitivity + efficiency.
    # order = priority: the whole (F) column of the co-training table first,
    # then its same-code PanNuke controls, (C) at K (low-label table), then lambda.
    "2": ["S", "EFF", "MG:8", "MG:16", "MN:8", "PM:16", "PM:64", "PM:0",
          "PD:16", "PB:16", "PD:64", "PB:64", "KG:4", "KG:8", "KG:16", "BKG:4",
          "LG1", "LN1", "LG2", "LN2"],
    # Tier 3: decoder, tuning and scale runs (+ (D) at K on GlaS last).  Session 1 runs
    # S, HD, HDP, SW, DP:b; this list is the second session (a half-trained job resumes
    # from tier3_state/stage2 of the attached output).
    # Full list: ["S", "HD", "HDP", "SW", "DP:b", "DN:b", "T", "DP:c", "DN:c", "TPE", "CKG", "DG"]
    "3": ["DN:b", "DP:b", "T", "DP:c", "DN:c", "TPE", "CKG", "DG"],
    # Tier 4: the remaining runs after tiers 1-3 (model letters):
    #   EFFMT  efficiency table rows (E), (F) in training        ~0.1 h
    #   EFFFT  efficiency table full fine-tuning training memory  ~0.2 h
    #   EG:4   (E) GlaS K=4              MG:4  (F) GlaS K=4     ~1.5 h + ~2.0 h
    #   KN:8   (C) CoNSeP K=8            PK    (C) PanNuke K=16/64   ~2.4 h + ~0.9 h
    #   PC     (D) PanNuke K=16/64       CKN   (D) CoNSeP K=4/8/16   ~0.7 h + ~5.3 h
    #   DF1    SOTA table: Det-F1 of (B) on PanNuke, re-scored from the recheck's
    #          three fold models (no training; attach them)    ~1.0 h
    #   DG     decoder table (D) GlaS SegFormer / CellVTA                     ~3.0 h
    #   DJ     decoder table (C) SegFormer / CellVTA on GlaS, CoNSeP, PanNuke   ~18 h
    # Order = priority; DJ (most expensive, least important) runs last.
    # ATTACH THE FINISHED TIER-1 OUTPUT: (D) jobs then reuse its stage-1 adapter
    # and T is skipped (otherwise T runs here and needs HF_TOKEN + stage-0 cache).
    "4": ["S", "T", "EFFMT", "EFFFT", "EG:4", "MG:4", "KN:8", "PK", "PC", "CKN",
          "DF1", "DG", "DJ"],
    # Tier 5 = figures + statistics, NO new training except (A) on PanNuke.
    #   A:<ds>     train the frozen-Phikon probe (A) ONLY if its slim is not attached
    #   QUAL:<ds>  figure set 1 (9 columns x 2 rows) and set 2 (FullGrad, 8 columns)
    #   MCN:<ds>_<full|k16>  re-score every seed / fold of the cell with per-object
    #              detection flags (+ per-image AJI / bPQ), then McNemar + TOST
    #   ST         McNemar + TOST tables from every re-scored cell (STATS_T5.md)
    # ONE session does everything (about 9 to 11 h): figures first, the slowest
    # job (PanNuke full folds) last, so a time stop only defers that one.
    "5": ["A:glas", "A:consep", "A:pannuke", "QUAL:glas", "QUAL:consep", "QUAL:pannuke",
          "MCN:glas_full", "MCN:glas_k16", "MCN:consep_full", "MCN:consep_k16",
          "MCN:pannuke_k16", "ST", "MCN:pannuke_full", "ST"],
    # Tier 6 = uniform tables.  Order = priority; est. GPU hours in brackets.
    #   GORD        GlaS / CoNSeP folder-order check (gates their jobs)       [0.1]
    #   MCN:*_k16   re-score B..F at K=16 incl. (C), (D) -> McNemar gaps        [1.8]
    #   MCN:glas_full  GlaS A-D in the reference order and stain reference     [0.8]
    #   TT          TTA ablation with the matched (B), GlaS 3 seeds          [0.3]
    #   EG:4 MG:4   (E), (F) GlaS K=4 in the reference order            [2.5]
    #   DG DJG DCB  decoder cells: GlaS (D), (C) in the reference order;
    #               CoNSeP (B) SegFormer on the image-level nuclei pipeline    [9]
    #   BKA CKA PB:0 PC:0   'All' row of the low-label table: (B), (D) on all 3   [28]
    #   ABL         rank 4 / 16, stain jitter off, enhanced loss off; (B) on all 3 [29]
    #   MU0 LP1 LP2 mu=0 for (C) on GlaS + PanNuke; lambda=1, 2 on PanNuke      [51]
    #   P?:4+8      PanNuke K=4 and K=8 for B, C, D, E, F                       [3]
    "6": ["GORD", "MCN:glas_k16", "MCN:consep_k16", "MCN:pannuke_k16", "MCN:glas_full",
          "ST", "TT", "EG:4", "MG:4", "DG", "DJG", "DCB", "BKA", "CKA", "PB:0", "PC:0",
          "ABL", "MU0", "LP1", "LP2", "PB:4+8", "PK:4+8", "PC:4+8", "PD:4+8", "PM:4+8"],
    # Tier 7 = additional runs.  Order = priority.
    #   GORD7     record the GlaS / CoNSeP folder order of THIS session (never blocks)
    #   GABL      ablation table GlaS rank 4 / 16, stain off, enhanced loss off + a matched
    #             (B) baseline, all seed 0 and in the SAME folder order (paired deltas)
    #   GMU0      ablation table GlaS mu = 0: (C) and (C, mu = 0) per seed, same order
    #   EFF7      efficiency table, every row measured by ONE procedure
    #   SWF       scale-study table: 22M scratch / 22M student, encoder UNFROZEN ('full'),
    #             same recipe as (A) (60 epochs, Dice selection, no distance head)
    #   AX        (A) probe again: GlaS / CoNSeP seeds 0-2, PanNuke folds 1-2
    #   H1X       tuning table H1 on the stored (B) slims, two-fold cross-fitting (no training)
    #   PEFTG     adaptation-strategy table GlaS LoRA + full fine-tuning (reference GlaS order only)
    #   SNS       sensitivity table rho+, tau_o, final masking ratio on (C)
    #   ETA       sensitivity table teacher decay eta on (E) at K = 16
    "7": ["GORD7", "GABL", "GMU0", "EFF7", "SWF", "AX", "H1X", "PEFTG", "SNS:glas",
          "SNS:consep", "SNS:pannuke", "ETA"],
}
# Tier 6 is also published in three self-contained parts (kaggle_tier6_part1..3.py): same
# code, each with its own plan and its own tier6_partN_out / tier6_partN_state, so the
# parts never read each other's output.  Together the parts = the plan of kaggle_tier6.py.
PLAN_PARTS = {
    "1": ["GORD", "MCN:glas_k16", "MCN:consep_k16", "MCN:pannuke_k16", "MCN:glas_full",
          "ST", "TT", "EG:4", "MG:4", "DG", "DJG", "DCB",
          "PB:4+8", "PK:4+8", "PC:4+8", "PD:4+8", "PM:4+8",
          "BKA", "CKA", "PB:0", "PC:0"],                                  # ~45 h
    "2": ["GORD", "ABL", "LP1"],                                          # ~42 h
    "3": ["GORD", "MU0", "LP2"],                                          # ~40 h
    # 1b = the GlaS runs of part 1 in a separate file.  Same output / state folders as
    # part 1: attach the part 1 output.                                             ~13 h
    "1b": ["GORD", "DJG", "BKA:glas", "CKA:glas"],
}
# Tier 7 = THREE files, one per Kaggle account (kaggle_tier7_A.py, _B.py, _C.py).  Each
# file holds that account's whole job list and runs it over several sessions: every
# session restores the account's previous output, skips finished jobs, continues a
# half-trained job from its checkpoint and stops cleanly before the weekly quota.
#   A = H1X:glas and PEFTG run in o1 or o2 (tags carry the order); H1X:consep needs o1
#       (it pairs with stored o1 runs and skips in any other order).
PLAN_PARTS_7 = {
    "A": ["GORD7", "H1X:glas", "PEFTG", "H1X:consep", "GABL", "EFF7", "SWF:glas",
          "SWF:consep", "SNS:glas", "ETA:consep"],                                # ~42 h
    "B": ["GORD7", "GMU0:0+1", "AX:glas", "ETA:glas", "ETA:pannuke", "H1X:pannuke",
          "SNS:consep", "SNS:pannuke/rp10+rp40"],                                 # ~42 h
    "C": ["GORD7", "GMU0:2", "SWF:pannuke", "AX:consep", "AX:pannuke",
          "SNS:pannuke/occ05+occ20", "SNS:pannuke/mh60+mh90"],                     # ~38 h
}
JOB_ORDER = (PLAN_PARTS[PART] if (TIER == "6" and PART) else
             PLAN_PARTS_7[PART] if (TIER == "7" and PART) else PLAN[TIER])
if ON_KAGGLE and os.environ.get("JEPA_JOBS") is None:
    # no-edit override: Add-ons > Secrets > JEPA_JOBS = e.g. "S,DJ" (a second account
    # can then run part of the plan in parallel; attach both outputs afterwards)
    try:
        from kaggle_secrets import UserSecretsClient
        os.environ["JEPA_JOBS"] = UserSecretsClient().get_secret("JEPA_JOBS")
    except Exception:
        pass
if ON_KAGGLE and TIER == "6" and os.environ.get("JEPA_ORDER_ANY") is None:
    try:                                  # tier 6 folder-order override (see order_ok)
        from kaggle_secrets import UserSecretsClient
        os.environ["JEPA_ORDER_ANY"] = UserSecretsClient().get_secret("JEPA_ORDER_ANY")
    except Exception:
        pass
if os.environ.get("JEPA_JOBS") is not None and PART not in ("1b", "A", "B", "C"):  # fixed in the code
    JOB_ORDER = [j.strip() for j in os.environ["JEPA_JOBS"].split(",") if j.strip()]

SEEDS          = (0, 1, 2)
if os.environ.get("JEPA_SEEDS"):                   # local smoke test only
    SEEDS = tuple(int(x) for x in os.environ["JEPA_SEEDS"].split(","))
PANNUKE_FOLDS  = (0, 1, 2)
GLAS_EPOCHS    = 50
CONSEP_EPOCHS  = 50
PANNUKE_EPOCHS = 15
STUDENT_EPOCHS = 80            # recipe of the scale-wall rows
TPE_EPOCHS     = 5
TPE_TRIALS     = 24
if os.environ.get("JEPA_EPOCHS"):                  # local smoke test only
    GLAS_EPOCHS = CONSEP_EPOCHS = PANNUKE_EPOCHS = STUDENT_EPOCHS = TPE_EPOCHS = \
        int(os.environ["JEPA_EPOCHS"])
if os.environ.get("JEPA_TPE_TRIALS"):
    TPE_TRIALS = int(os.environ["JEPA_TPE_TRIALS"])

JEPA_LAMBDA     = 0.5
JEPA_MU         = 0.3
JEPA_TARGET_POS = 0.25
JEPA_TAU        = 0.0

SSL_EPOCHS   = int(os.environ.get("JEPA_SSL_EPOCHS", "30"))
SSL_BATCH    = 32
SSL_TAU      = 1.20
SSL_OCC      = 0.10
TILE_FETCH   = os.environ.get("JEPA_TILE_FETCH", "stream")   # stream | full | synthetic
SSL_STOP_MARGIN_H = 0.45
TRAIN_STOP_MARGIN_H = float(os.environ.get("JEPA_STOP_MARGIN_H", "0.45"))  # stop after a checkpoint save inside this margin

MT_LAMBDA_CONS = 1.0
PN_SEMI_POOL, PN_SEMI_TEST = 800, 400      # the PanNuke co-training split

EST_PLAIN = {"glas": 1.6, "consep": 1.4, "pannuke": 4.3, "mt_glas": 0.8,
             "mt_consep": 0.8, "pn_semi": 1.3, "pn_sup": 0.5, "student": 0.4,
             "tpe": 0.5, "T": 6.5}
JEPA_COST_RATIO = 1.45          # measured 1.38 (GlaS) / 1.44 (CoNSeP); S re-measures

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
    try:
        from huggingface_hub import login
        login(tok)
        print("HF ok", flush=True)
    except Exception as e:
        print("HF login failed:", e)
else:
    print("!" * 78)
    print("no HF_TOKEN: fine for every job EXCEPT T (gated TCGA-UT tiles).")
    print("If this tier has job T, add Add-ons > Secrets > HF_TOKEN and attach it.")
    print("!" * 78, flush=True)


# %% ==========================================================================
# CELL 3 -- engine dataset -> working copy
# =============================================================================
def iglob(pattern, root=None):
    return sorted(glob.glob(os.path.join(root or INPUT_ROOT, "**", pattern), recursive=True))

_OURS = {"jepa_state", "jepa_out", "recheck_state", "recheck_out", "code", "_shim",
         "tier1_out", "tier2_out", "tier3_out", "tier4_out",
         "tier1_state", "tier2_state", "tier3_state", "tier4_state"}
def _not_ours(p):
    """False for files inside any previous output (whole folder names only)."""
    return not any(x in _OURS or re.fullmatch(r"tier\d+(_part\d+)?_(out|state)", x)
                   for x in Path(p).parts)

_NEED = ("phase2_bench.py", "phase1_ssl.py", "seg_data.py", "seg_eval.py",
         "semi_cotrain.py", "consep_support.py", "bjepa_locator.py",
         "reference_rows_lambda0.csv", "B-JEPA/bjepa/config.py",
         "B-JEPA/stage3_benchmark.py")
SRC = os.environ.get("JEPA_LOCAL_CODE") or None
if not SRC:
    cands = []
    for p in iglob("seg_data.py"):
        d = os.path.dirname(p)
        if not _not_ours(d):
            continue
        if all(os.path.exists(os.path.join(d, m)) for m in _NEED) and \
                "calibrate_h_edge_tau" in Path(p).read_text(encoding="utf-8", errors="ignore"):
            cands.append((-len(d), d))
    SRC = sorted(cands)[-1][1] if cands else None
assert SRC, ("engine not attached: need the B-JEPA_ENGINE_PANNUKE dataset (engine/) "
             "(seg_data.py with calibrate_h_edge_tau + reference_rows_lambda0.csv)")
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
# CELL 4 -- locate inputs, output dirs, restore THIS tier's previous outputs
# =============================================================================
_ANNO_EXT = (".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg")
GLAS = GLAS_OVERRIDE
if not GLAS:
    sub = {}
    for a in iglob("*_anno.*"):
        if os.path.splitext(a)[1].lower() not in _ANNO_EXT or not _not_ours(a):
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
        if not _not_ours(d):
            continue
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

_cm = [p for p in iglob("stage0_cache/cache_meta.json") if _not_ours(p)]
_cm.sort(key=lambda p: not os.path.exists(os.path.join(os.path.dirname(p),
                                                      "phikon_emb.fp16.memmap")))
OLD_CACHE = Path(_cm[0]).parent if _cm else None
HAVE_EMB = bool(OLD_CACHE and (OLD_CACHE / "phikon_emb.fp16.memmap").exists())

STUDENT_PT = None                   # the 22M student encoder (scale-wall rows)
for p in iglob("encoder_final.pt"):
    if not _not_ours(p):
        continue
    try:
        a = torch.load(p, map_location="cpu", weights_only=False).get("arch", {})
        if int(a.get("enc_dim", 0)) == 384:
            STUDENT_PT = p
            break
    except Exception:
        pass

print(f"GlaS   : {GLAS or 'NOT ATTACHED'}\nCoNSeP : {CONSEP or 'NOT ATTACHED'}\n"
      f"PanNuke: {len(_pn)} images.npy {'(OK)' if HAVE_PANNUKE else '(need 3 folds)'}\n"
      f"TCGA stage-0 cache: {OLD_CACHE or 'NOT ATTACHED'} "
      f"({'with' if HAVE_EMB else 'WITHOUT'} phikon_emb; only job T needs it)\n"
      f"22M student encoder: {STUDENT_PT or 'NOT ATTACHED'} (only job SW needs it)",
      flush=True)

OUT = WORK / OUT_NAME;        OUT.mkdir(parents=True, exist_ok=True)
SLIMS = OUT / "slims";        SLIMS.mkdir(parents=True, exist_ok=True)
ADAPTER_DIR = OUT / "fmssl_adapter"; ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
STATE = WORK / STATE_NAME
for d in ("stage1_ssl", "stage2", "tcga_tiles"):
    (STATE / d).mkdir(parents=True, exist_ok=True)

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
            _input_state = OLD_CACHE.parent
os.environ["BJEPA_STATE_ROOT"] = str(STATE)
os.environ["BJEPA_INPUT_STATE"] = str(_input_state)
os.environ["BJEPA_RESTORE_CACHE"] = "0"

# ---- previous outputs of THIS tier: attached folders and/or uploaded zips ----
ZIP_ROOT = Path("/tmp/jepa_zip_restore") if ON_KAGGLE else WORK / "_zip_restore"
def _unzip_sources():
    roots = []
    for z in iglob("*.zip"):
        try:
            zf = zipfile.ZipFile(z)
            names = zf.namelist()
        except Exception:
            continue
        mine = [n for n in names if any((k + "/") in ("/" + n) for k in
                [OUT_NAME, STATE_NAME] + LEGACY_OUT + LEGACY_STATE)]
        if not mine:
            continue
        dst = ZIP_ROOT / hashlib.sha1(z.encode()).hexdigest()[:10]
        if not dst.exists():
            for n in mine:
                zf.extract(n, dst)
        roots.append(str(dst))
        print(f"[resume] unzipped {len(mine)} file(s) of {os.path.basename(z)}", flush=True)
    return roots
_ZIPS = _unzip_sources()

def _session_no(out_dir):
    try:
        return int(json.loads(Path(out_dir, "_session.json").read_text())["n"])
    except Exception:
        return 0

def _sources(name):
    """Every attached copy of folder `name`, newest session first."""
    ds = []
    for root in [INPUT_ROOT] + _ZIPS:
        ds += [d for d in glob.glob(os.path.join(root, "**", name), recursive=True)
               if os.path.isdir(d)]
    return sorted(set(ds), key=lambda d: -_session_no(
        d if name.endswith("_out") else
        os.path.join(os.path.dirname(d), name[:-len("_state")] + "_out")))

def _adapter_done(root):
    try:
        return bool(json.loads(Path(root, "fmssl_adapter", "fmssl_meta.json").read_text())
                    .get("done"))
    except Exception:
        return False

restored, _row_frames, _taus = 0, [], {}
_prev_outs = _sources(OUT_NAME) + [d for n in LEGACY_OUT for d in _sources(n)]
import pandas as pd
for prev in _prev_outs:
    for f in Path(prev).rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(prev)
        if f.name.startswith("train_rows_") and f.suffix == ".csv":
            try:
                _row_frames.append(pd.read_csv(f))
            except Exception:
                pass
            continue
        if f.name == "jepa_tau.json":
            try:
                for k, v in json.loads(f.read_text()).items():
                    _taus.setdefault(k, v)
            except Exception:
                pass
            continue
        dst = OUT / rel
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dst); restored += 1
TRAIN_CSV = OUT / f"train_rows_{RUN_VERSION}_T{TIER}.csv"
TAU_JSON = OUT / "jepa_tau.json"
if _row_frames:
    _rows = pd.concat(_row_frames, ignore_index=True)
    if "tag" in _rows.columns:
        _rows = _rows.drop_duplicates("tag", keep="first")
    _rows.to_csv(TRAIN_CSV, index=False)
    restored += 1
if _taus:
    TAU_JSON.write_text(json.dumps(_taus, indent=1))
# Tier 3 reuses the finished leak-free TCGA stage-1 adapter of Tier 1 when that
# output is attached, so every (D) cell of the study comes from ONE stage-1 adapter
# and job T (~6.5 h) is skipped.  Without it Tier 3 runs its own T, as before.
def _verified_adapter_dir(d):
    """True if d holds a finished LEAK-FREE stage-1 adapter: fmssl_meta.json with
    done, context_mode 'drop', and the sha1 of adapted_phikon.pt equal to the meta's.
    An adapter without this meta file is never accepted."""
    try:
        m = json.loads(Path(d, "fmssl_meta.json").read_text())
        a = Path(d, "adapted_phikon.pt")
        return bool(m.get("done") and m.get("context_mode") == "drop" and a.exists()
                    and hashlib.sha1(a.read_bytes()).hexdigest()[:12] == m.get("sha1"))
    except Exception:
        return False

if TIER in ("3", "4", "6") and not _adapter_done(OUT):
    # (1) a whole attached tier1_out, or (2) the two files uploaded loose in any dataset
    _cands = [str(Path(t, "fmssl_adapter")) for t in
              sorted(glob.glob(os.path.join(INPUT_ROOT, "**", "tier1_out"), recursive=True))]
    _cands += sorted({os.path.dirname(p) for p in iglob("fmssl_meta.json")} - set(_cands))
    for _a1 in _cands:
        if _verified_adapter_dir(_a1):
            for _f in ("adapted_phikon.pt", "fmssl_meta.json"):
                shutil.copy(Path(_a1, _f), ADAPTER_DIR / _f)
            print(f"[resume] tier {TIER} uses the TCGA stage-1 adapter of tier 1 ({_a1}, "
                  f"sha1 {json.loads(Path(_a1, 'fmssl_meta.json').read_text())['sha1']})",
                  flush=True)
            break
T_DONE = _adapter_done(OUT)
for prev in _sources(STATE_NAME) + [d for n in LEGACY_STATE for d in _sources(n)]:
    for sub_ in ("stage2", "stage1_ssl", "tcga_tiles"):
        if T_DONE and sub_ != "stage2":
            continue
        for f in Path(prev, sub_).glob("*"):
            dst = STATE / sub_ / f.name
            if f.is_file() and not dst.exists():
                shutil.copy(f, dst); restored += 1
SESSION_NO = max([_session_no(p) for p in _prev_outs] + [0]) + 1
# ---- per-account weekly GPU quota, counted automatically (no edits needed) ----
# Sessions numbered >= QUOTA_FROM_SESSION run on the CURRENT account; their hours
# (last 7 days) are subtracted from WEEKLY_QUOTA_H so the last session of the week
# is capped below the quota instead of being killed by Kaggle (lost output).
WEEKLY_QUOTA_H = 30.0
QUOTA_FROM_SESSION = {"1": 3}.get(TIER)      # tier 1: sessions 3, 4, 5 = new account (tier 7: no quota counting, 11.3 h per session)
_HIST = []
for _p in _prev_outs:
    try:
        _HIST = json.loads(Path(_p, "_session.json").read_text()).get("history", [])
        break
    except Exception:
        pass
_HIST = [h for h in _HIST if h.get("n") != SESSION_NO]
if QUOTA_FROM_SESSION and SESSION_NO >= QUOTA_FROM_SESSION:
    _used = sum(float(h.get("hours") or 11.3) for h in _HIST
                if h.get("n", 0) >= QUOTA_FROM_SESSION
                and time.time() - float(h.get("t0", 0)) < 7 * 86400)
    _cap = WEEKLY_QUOTA_H - _used - 0.6
    if _cap < MAX_HOURS:
        MAX_HOURS = max(0.0, _cap)
    print(f"[budget] this account used {_used:.1f} h of {WEEKLY_QUOTA_H:.0f} h this "
          f"week -> this session stops cleanly at {MAX_HOURS:.2f} h", flush=True)
    if MAX_HOURS < 0.8:
        RUN_JOBS = False
        print("[budget] weekly GPU quota of this account is used up -> no jobs this "
              "session; run again after the weekly reset (or on another account).",
              flush=True)

def _write_session(hours=None):
    hist = _HIST + [{"n": SESSION_NO, "t0": SESSION_T0, "hours": hours}]
    (OUT / "_session.json").write_text(json.dumps({"n": SESSION_NO, "tier": TIER,
                                                   "started": time.ctime(SESSION_T0),
                                                   "history": hist}, indent=1))
_write_session()
print(f"[resume] tier {TIER} session {SESSION_NO}: restored {restored} file(s) from "
      f"{len(_prev_outs)} previous output(s); TCGA stage 1 "
      f"{'DONE' if T_DONE else 'not done'}", flush=True)

S_JSON = OUT / "S_preflight.json"
SSL_META = STATE / "stage1_ssl" / "fmssl_meta.json"
REF_CSV = Path(CODE) / "reference_rows_lambda0.csv"
if S_JSON.exists():
    try:
        JEPA_COST_RATIO = max(1.3, float(json.loads(S_JSON.read_text())["cost_ratio"]))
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
    "BJEPA_CONTEXT_MODE": "drop",
    "BJEPA_JEPA_LAMBDA": str(JEPA_LAMBDA), "BJEPA_JEPA_MU": str(JEPA_MU),
    "BJEPA_JEPA_TARGET_POS": str(JEPA_TARGET_POS), "BJEPA_JEPA_TAU": str(JEPA_TAU),
    "BJEPA_SOBEL_FIX": "1", "BJEPA_HV_FULLIMG": "1",
    "BJEPA_SSL_BACKBONE": "phikon", "BJEPA_FORCE_SSL": "1", "BJEPA_MU": "0.3",
    "BJEPA_FM_SSL_EPOCHS": str(SSL_EPOCHS), "BJEPA_FM_SSL_BATCH": str(SSL_BATCH),
}
if os.environ.get("JEPA_EPOCHS"):
    BASE_ENV["BJEPA_TTA"] = "none"
for k, v in BASE_ENV.items():
    os.environ[k] = v

import config_seg, seg_data, seg_eval, phase2_bench, consep_support, semi_cotrain
from config_seg import scfg
from bjepa.config import cfg, N_TOKENS
from bjepa.models.segmodel import default_arch
from bjepa.runtime import DEVICE
from bjepa.seeding import seed_everything
from bjepa.stain import reset_normalizer, get_normalizer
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
cfg.save_every_sec = int(os.environ.get("JEPA_SAVE_EVERY_SEC", "900"))
cfg.lora_rank, cfg.lora_alpha = 8, 16.0
scfg.jepa_mu = JEPA_MU
scfg.jepa_target_pos = JEPA_TARGET_POS
_DEFAULTS = {"scfg": {k: getattr(scfg, k) for k in (
                 "boundary_dou_weight", "cldice_weight", "tversky_alpha_nuclei",
                 "tversky_alpha_gland", "use_enhanced_loss", "tta_mode",
                 # tier 7 sensitivity / PEFT / post-processing knobs: always restored
                 "jepa_target_pos", "jepa_occupancy", "jepa_mask_hi", "full_enc_lr",
                 "hv_marker_thr", "hv_min_size")},
             "cfg": {k: getattr(cfg, k) for k in (
                 "ft_base_lr", "ft_dec_lr", "lora_rank", "lora_alpha")}}

def reset_defaults():
    for k, v in _DEFAULTS["scfg"].items():
        setattr(scfg, k, v)
    for k, v in _DEFAULTS["cfg"].items():
        setattr(cfg, k, v)
    scfg.jepa_lambda, scfg.jepa_mu = JEPA_LAMBDA, JEPA_MU
    os.environ["BJEPA_SOBEL_FIX"] = "1"
    scfg.hv_full_image = True
    os.environ["BJEPA_DECODER"] = "unet"

# clean stop: a phase-2 job that crosses the time margin stops right AFTER its
# periodic checkpoint is written, so the next session continues it.
_orig_p2_save = phase2_bench.save_ckpt
def _guarded_p2_save(path, *a, **kw):
    _orig_p2_save(path, *a, **kw)
    if str(path).endswith(".latest.ckpt") and hours_left() < TRAIN_STOP_MARGIN_H:
        raise _StopForTime()
phase2_bench.save_ckpt = _guarded_p2_save


# %% ==========================================================================
# CELL 6 -- shared helpers
# =============================================================================
def load_rows(p):
    return pd.read_csv(p) if Path(p).exists() else pd.DataFrame()

def append_row(p, row):
    pd.concat([load_rows(p), pd.DataFrame([row])], ignore_index=True).to_csv(p, index=False)

def done_tags():
    d = load_rows(TRAIN_CSV)
    return set(d["tag"].astype(str)) if len(d) and "tag" in d.columns else set()

_DATA = {}
def data(dataset):
    if dataset not in _DATA:
        if dataset == "pannuke":
            # the engine silently falls back to streaming a DIFFERENT PanNuke
            # (HF patches) when it cannot see the 3 official .npy folds -> forbid it
            npy = seg_data._find_pannuke_npy()
            assert len(npy) >= 3, ("PanNuke fold1/2/3 images.npy + masks.npy not "
                                   f"found (found {len(npy)}); attach the PanNuke dataset")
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

def _cap(lst, cap, seed):
    if not cap or len(lst) <= cap:
        return list(lst)
    idx = np.sort(np.random.RandomState(seed).permutation(len(lst))[:cap])
    return [lst[i] for i in idx]

def pannuke_semi_split():
    """Exactly the co-training split: each raw fold capped to 800 (seed 0),
    train = fold0 (800), val = fold1 -> 400 (seed 1), test = fold2 -> 400 (seed 2)."""
    f = data("pannuke")
    cap = max(PN_SEMI_POOL, PN_SEMI_TEST)
    raw = [_cap(f[k], cap, 0) for k in range(3)]
    return (_cap(raw[0], PN_SEMI_POOL, 0), _cap(raw[1], PN_SEMI_TEST, 1),
            _cap(raw[2], PN_SEMI_TEST, 2))

def prime_stain(dataset, fold=0):
    reset_normalizer()
    if dataset == "pannuke":
        first = rotation(fold)[0][0]
    else:
        first = phase2_bench._split_train_val(data(dataset)[0], 0)[0][0]
    ref, _ = first.load()
    get_normalizer(reference_uint8=ref)
    assert get_normalizer().fitted, "Macenko normalizer failed to fit"

def set_protocol(fixed):
    os.environ["BJEPA_SOBEL_FIX"] = "1" if fixed else "0"
    scfg.hv_full_image = bool(fixed)

_STUDENT = {}
def student_payload():
    if "p" not in _STUDENT:
        _STUDENT["p"] = torch.load(STUDENT_PT, map_location="cpu", weights_only=False) \
            if STUDENT_PT else None
    return _STUDENT["p"]

def build(method, hv, jepa, adapter=None, decoder="unet", regime="dora"):
    os.environ["BJEPA_DECODER"] = decoder
    if method == "phikon":
        return phase2_bench.build_model("phikon", "probe", default_arch(), None, None)
    if method in ("scratch", "bjepa"):
        pay = student_payload()
        arch = phase2_bench._arch_from_payload(pay)
        return phase2_bench.build_model(method, regime, arch, pay,
                                        phase2_bench.make_aux(pay)).to(DEVICE)
    fm = {"adapter": adapter} if adapter is not None else None
    return phase2_bench.build_model(method, regime, default_arch(), None, None,
                                    fm_adapter=fm, enable_hv=bool(hv),
                                    enable_jepa=bool(jepa)).to(DEVICE)

def slim_state(model):
    # "teacher." = the frozen Phikon inside the (A) probe (1.2 GB, rebuilt from HF)
    tk = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items()
            if (k in tk) or not (k.startswith("encoder.") or k.startswith("teacher."))}

def _load_sd(model, sd, name):
    r = model.load_state_dict(sd, strict=False)
    assert not r.unexpected_keys, r.unexpected_keys[:5]
    miss = sorted({n for n, p in model.named_parameters() if p.requires_grad} - set(sd))
    assert not miss, f"{os.path.basename(str(name))}: missing trainable {miss[:3]}"

def load_slim(model, path):
    pay = torch.load(path, map_location="cpu", weights_only=False)
    _load_sd(model, pay.get("slim", pay), path)
    return pay

def full_list(samples):
    ds = seg_data.FullImageDataset(samples)
    return [(ds[i]["img_u8"].numpy().astype(np.uint8),
             ds[i]["inst"].numpy().astype(np.int32)) for i in range(len(ds))]

def score_test(model, dataset, test_samples, tta=None):
    old = scfg.tta_mode
    if tta is not None:
        scfg.tta_mode = tta
    try:
        ld = phase2_bench._loader(seg_data.FullImageDataset(test_samples), 1, False)
        return seg_eval.evaluate_native(model, ld, dataset, verbose=False, tta=scfg.tta_ops())
    finally:
        scfg.tta_mode = old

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

def jepa_tau(dataset, fold, pool, key=None, target_pos=None):
    """tau_e for a positive rate (default 25 %) at the CURRENT scfg.jepa_occupancy.
    A non-default rate or occupancy must come with its own cache key (tier 7 SNS)."""
    if JEPA_TAU > 0:
        return float(JEPA_TAU)
    tp = JEPA_TARGET_POS if target_pos is None else float(target_pos)
    nondefault = (tp != JEPA_TARGET_POS or
                  float(scfg.jepa_occupancy) != float(_DEFAULTS["scfg"]["jepa_occupancy"]))
    assert key or not nondefault, "a non-default rate / occupancy needs its own tau_e key"
    key = key or f"{dataset}_f{fold}"
    cache = json.loads(TAU_JSON.read_text()) if TAU_JSON.exists() else {}
    if key not in cache:
        cache[key] = seg_data.calibrate_h_edge_tau(pool, target_pos=tp)
        TAU_JSON.write_text(json.dumps(cache, indent=1))
    return float(cache[key])

def fmssl_adapter():
    p = ADAPTER_DIR / "adapted_phikon.pt"
    if not (_adapter_done(OUT) and p.exists()):
        return None
    return torch.load(p, map_location="cpu", weights_only=False)

def est(key, jepa=True):
    return EST_PLAIN[key] * (JEPA_COST_RATIO if jepa else 1.0)

ARCH = {
    "fm":      dict(method="bjepa_fm",      jepa=True,  label="C  BA-JEPA-J (in-domain JEPA)"),
    "fm0":     dict(method="bjepa_fm",      jepa=False, label="B  BA-JEPA (lambda=0)"),
    "fm_ssl":  dict(method="bjepa_fm_ssl",  jepa=False, label="D  BA-JEPA-PT (TCGA stage 1)"),
    "fm_mix":  dict(method="bjepa_fm_semi", jepa=True,  label="F  BA-JEPA-MT-J (co-training + in-domain JEPA)"),
    "mix0":    dict(method="bjepa_fm_semi", jepa=False, label="E  BA-JEPA-MT (co-training only)"),
    "fm_k":    dict(method="bjepa_fm",      jepa=True,  label="C at K labels"),
    "scratch": dict(method="scratch",       jepa=False, label="22M scratch"),
    "student": dict(method="bjepa",         jepa=False, label="22M BA-JEPA student"),
    "probe":   dict(method="phikon",        jepa=False, label="A  Phikon (frozen, linear probe)"),
}
_MIX_ARMS = ("fm_mix", "mix0")


# %% ==========================================================================
# CELL 7 -- the generic train-and-score job
# =============================================================================
def train_job(tag, dataset, arm, seed, epochs, select, enh, fixed, split,
              trainer="phase2", lam_cons=0.0, est_h=2.0, jepa_mu=None, jepa_lambda=None,
              decoder="unet", hv=None, tta=None, regime="dora", ema_decay=0.99,
              target_pos=None, tau_key=None):
    """split: ('carve',) | ('fold', k) | ('semi', K) | ('psemi', K)  (PanNuke co-training split).
    select: 'object_dice' | 'dice' | 'aji_full'.  ema_decay = Mean-Teacher eta;
    target_pos / tau_key = tau_e positive rate and its cache key (tier 7 SNS)."""
    tag = f"{tag}_{RUN_VERSION}"
    if tag in done_tags():
        print(f"[job] skip {tag} (done)", flush=True)
        return None
    if not order_ok(dataset):
        return None
    A = ARCH[arm]
    adapter = None
    if arm == "fm_ssl":
        pay = fmssl_adapter()
        if pay is None:
            print(f"[job] SKIP {tag}: (D) needs the stage-1 adapter of job T "
                  "(it runs once T has finished in this tier)", flush=True)
            return None
        adapter = pay["adapter"]
    if A["method"] in ("scratch", "bjepa") and student_payload() is None:
        print(f"[job] SKIP {tag}: attach the 22M student encoder_final.pt", flush=True)
        return None
    kind = scfg.kind(dataset)
    use_hv = bool(scfg.use_hv and kind == "nuclei") if hv is None else \
        bool(hv and kind == "nuclei")
    if A["method"] in ("scratch", "bjepa", "phikon"):
        use_hv = False
    jepa = A["jepa"]
    lam = (JEPA_LAMBDA if jepa_lambda is None else float(jepa_lambda)) if jepa else 0.0
    scfg.jepa_lambda = lam
    scfg.jepa_mu = JEPA_MU if jepa_mu is None else float(jepa_mu)
    scfg.use_enhanced_loss = bool(enh)
    set_protocol(fixed)
    try:
        fold, unlab = 0, []
        if split[0] == "fold":
            fold = int(split[1])
            prime_stain("pannuke", fold)
            tr_s, val_s, te_s = rotation(fold)
            pool = tr_s
            seed_everything(seed)
            if scfg.val_max and len(val_s) > scfg.val_max:
                ridx = np.random.RandomState(7).permutation(len(val_s))[:scfg.val_max]
                val_s = [val_s[i] for i in sorted(ridx)]
            val_seed = seed + 100
        elif split[0] == "carve":
            prime_stain(dataset)
            tr_all, _, te_s = data(dataset)
            pool = tr_all
            seed_everything(seed)
            tr_s, val_s = phase2_bench._split_train_val(tr_all, seed)
            if scfg.val_max and len(val_s) > scfg.val_max:
                ridx = np.random.RandomState(seed + 7).permutation(len(val_s))[:scfg.val_max]
                val_s = [val_s[i] for i in sorted(ridx)]
            val_seed = seed + 100
        elif split[0] == "psemi":                     # PanNuke co-training split
            prime_stain("pannuke", 0)
            sem_pool, val_s, te_s = pannuke_semi_split()
            pool = sem_pool
            if scfg.val_max and len(val_s) > scfg.val_max:
                ridx = np.random.RandomState(7).permutation(len(val_s))[:scfg.val_max]
                val_s = [val_s[i] for i in sorted(ridx)]
            val_seed = 100
            seed_everything(seed)
            perm = np.random.RandomState(seed).permutation(len(sem_pool))
            K = int(split[1]) if split[1] and split[1] > 0 else len(sem_pool)
            tr_s = [sem_pool[i] for i in perm[:K]]
            unlab = [sem_pool[i] for i in perm[K:]] if arm in _MIX_ARMS else []
        else:                                         # ('semi', K)  GlaS / CoNSeP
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
            unlab = [sem_pool[i] for i in perm[K:]] if arm in _MIX_ARMS else []
        tau = jepa_tau(dataset, fold, pool, tau_key or ("pannuke_psemi" if split[0] == "psemi"
                       else None), target_pos=target_pos) if jepa else None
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
        method = "bjepa_fm" if A["method"] == "bjepa_fm_semi" else A["method"]
        model = build(method, use_hv, jepa, adapter, decoder=decoder, regime=regime)
        slim = SLIMS / f"{tag}.slim.pt"
        print(f"\n[job] {tag}: {A['label']} | {dataset} seed={seed} split={split} "
              f"lab={len(tr_s)} val={len(val_s)} unlab={len(unlab)} test={len(te_s)} "
              f"ep={epochs} select={select} enh={enh} fixed={fixed} hv={use_hv} "
              f"decoder={decoder} regime={regime} lambda={lam} mu={scfg.jepa_mu} "
              f"tau_e={tau} trainer={trainer} lam_cons={lam_cons} eta={ema_decay} "
              f"rho+={target_pos or JEPA_TARGET_POS} occ={scfg.jepa_occupancy} "
              f"mask_hi={scfg.jepa_mask_hi} enc_lr={scfg.full_enc_lr}", flush=True)
        best, t_train = float("nan"), float("nan")
        if slim.exists():
            best = float(load_slim(model, slim).get("best_val", float("nan")))
            print(f"[job]   restored {slim.name} (no retrain)", flush=True)
        else:
            # phase-2 jobs checkpoint every 15 min and resume -> may start late
            if not budget_ok(min(est_h, 1.0) if trainer == "phase2" else est_h, tag):
                del model
                free()
                return None
            t0 = time.time()
            if trainer == "semi":
                model, best = semi_cotrain.train_semi(
                    model, train_ld, ul_ld, val_ld, regime=regime, kind=kind,
                    epochs=epochs, lambda_cons=lam_cons, ema_decay=float(ema_decay), noise_std=0.1,
                    select_metric=sel, verbose_tag=tag)
            else:
                ck = str(STATE / "stage2" / f"{tag}.latest.ckpt")
                bst = str(STATE / "stage2" / f"{tag}.best.ckpt")
                best = phase2_bench._train(
                    model, train_ld, val_ld, regime=regime, kind=kind, dataset=dataset,
                    epochs=epochs, select_metric=sel, verbose_tag=tag,
                    ckpt_path=ck, best_path=bst)
                for p in (ck, bst):
                    if os.path.exists(p):
                        os.remove(p)
            t_train = (time.time() - t0) / 3600.0
            torch.save({"slim": slim_state(model), "tag": tag, "best_val": float(best),
                        "method": A["method"], "arm": arm, "dataset": dataset,
                        "seed": seed, "split": list(split), "jepa": jepa,
                        "jepa_lambda": lam, "jepa_mu": scfg.jepa_mu, "jepa_tau": tau,
                        "select": select, "enh": enh, "fixed": fixed, "decoder": decoder,
                        "regime": regime, "hv": use_hv, "train_hours": t_train,
                        "ema_decay": float(ema_decay),
                        "jepa_target_pos": float(target_pos or JEPA_TARGET_POS),
                        "jepa_occupancy": float(scfg.jepa_occupancy),
                        "jepa_mask_hi": float(scfg.jepa_mask_hi)}, slim)
            print(f"[job]   trained {60 * t_train:.1f} min, best val {sel}={best:.4f}",
                  flush=True)
        tm = score_test(model, dataset, te_s, tta=tta)
        row = metric_row(tm, {
            "tag": tag, "method": A["method"], "arm": arm, "dataset": dataset,
            "seed": seed, "fold": fold, "split": "/".join(map(str, split)),
            "trainer": trainer, "lambda_cons": lam_cons, "jepa": jepa,
            "jepa_lambda": lam, "jepa_mu": scfg.jepa_mu, "jepa_tau": tau,
            "select": select, "enh": enh, "fixed": fixed, "hv": use_hv, "epochs": epochs,
            "decoder": decoder, "regime": regime, "tta": tta or scfg.tta_mode,
            "n_lab_train": len(tr_s), "n_val": len(val_s), "n_unlab": len(unlab),
            "n_test": len(te_s), "best_val": best, "train_hours": t_train,
            "ema_decay": float(ema_decay) if trainer == "semi" else float("nan"),
            "jepa_target_pos": float(target_pos or JEPA_TARGET_POS),
            "jepa_occupancy": float(scfg.jepa_occupancy),
            "jepa_mask_hi": float(scfg.jepa_mask_hi), "full_enc_lr": float(scfg.full_enc_lr),
            "tier": TIER, "session": SESSION_NO,
            "glas_order": (globals().get("_ORDER", {}).get(dataset, {}).get("order", "")
                           if TIER in ("6", "7") and dataset in ("glas", "consep") else "")})
        append_row(TRAIN_CSV, row)
        print(f"[job]   {tag}: aji={row['aji']:.4f} bpq={row['bpq']:.4f} "
              f"obj={row['object_dice']:.4f} dice={row['dice']:.4f}", flush=True)
        del model
        free()
        return row
    finally:
        reset_defaults()


# %% ==========================================================================
# CELL 8 -- job T: TCGA stage 1 of C with the leak-free context encoder
# =============================================================================
class LocalTiles:
    def __init__(self, path, n):
        self.path, self.n, self._mm = str(path), int(n), None
    def __len__(self):
        return self.n
    def get(self, i):
        if self._mm is None:
            self._mm = np.memmap(self.path, np.uint8, "r", shape=(self.n, 224, 224, 3))
        return np.array(self._mm[int(i)])

def ensure_tcga_tiles(n_need):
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

def job_T(_sub=None):
    if _adapter_done(OUT):
        print("[T] stage-1 adapter already done -> skip"); return
    if TILE_FETCH == "stream" and not os.environ.get("HF_TOKEN"):
        raise RuntimeError("job T needs HF_TOKEN (Kaggle Secrets) for the gated TCGA-UT tiles")
    if not (OLD_CACHE and HAVE_EMB):
        print("[T] needs the TCGA stage-0 cache WITH phikon_emb.fp16.memmap "
              "(bjepa_state/stage0_cache) attached -> skip"); return
    if not budget_ok(1.0, "T TCGA stage 1"):
        return
    # leak-free guard: the full-context stage-1 checkpoints that ship
    # inside the engine dataset must never be visible to this re-run.
    _inp = Path(os.environ["BJEPA_INPUT_STATE"])
    assert not (_inp / "stage1_ssl").exists(), (
        f"{_inp}/stage1_ssl is visible: a full-context stage 1 could be resumed. Abort.")
    n_cached = json.loads((OLD_CACHE / "cache_meta.json").read_text())["n_cached"]
    index = pd.read_parquet(OLD_CACHE / "tile_index.parquet")
    n_need = int(index.src_index.max()) + 1
    if TILE_FETCH == "stream":
        src = ensure_tcga_tiles(n_need)
    elif TILE_FETCH == "synthetic":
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
    cfg.h_edge_tau, cfg.h_edge_occupancy = SSL_TAU, SSL_OCC
    reset_normalizer()
    finished = False
    try:
        phase1_ssl.run()
        finished = True
    except _StopForTime:
        print("[T] time budget reached -> checkpoint saved; the next session continues "
              "stage 1", flush=True)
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
            f.unlink()
        print(f"[T] DONE: stage-1 adapter ({meta['n_adapter_tensors']} tensors, "
              f"sha1 {meta['sha1']})", flush=True)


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
    print(f"[S] token-dropping context == full forward (max rel "
          f"{res['context_vs_full_maxrel']:.1e}); leak {res['leak_maxabs']:.1e}", flush=True)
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
    reset_defaults()
    res["sec_plain"], res["sec_jepa"] = times["plain"], times["jepa"]
    res["cost_ratio"] = max(1.3, times["jepa"] / max(1e-6, times["plain"]))   # T4: 1.38-1.44
    global JEPA_COST_RATIO
    JEPA_COST_RATIO = res["cost_ratio"]
    S_JSON.write_text(json.dumps(res, indent=1))
    print(f"[S] {json.dumps(res)}", flush=True)
    del model
    free()

def _subset(sub, default):
    return tuple(int(s) for s in sub.split("+")) if sub else tuple(default)

def _need(flag, name):
    if not flag:
        print(f"[run] {name} not attached -> skip", flush=True)
    return flag

def _supervised(arm, ds_, tagp, sub, jepa_mu=None, jepa_lambda=None, default_seeds=SEEDS):
    j = ARCH[arm]["jepa"]
    if ds_ == "glas" and _need(HAVE_GLAS, "GlaS"):
        for s in _subset(sub, default_seeds):
            train_job(f"{tagp}_glas_s{s}", "glas", arm, s, GLAS_EPOCHS, "object_dice",
                      enh=True, fixed=True, split=("carve",), est_h=est("glas", j),
                      jepa_mu=jepa_mu, jepa_lambda=jepa_lambda)
    if ds_ == "consep" and _need(HAVE_CONSEP, "CoNSeP"):
        for s in _subset(sub, default_seeds):
            train_job(f"{tagp}_consep_s{s}", "consep", arm, s, CONSEP_EPOCHS, "aji_full",
                      enh=True, fixed=True, split=("carve",), est_h=est("consep", j),
                      jepa_mu=jepa_mu, jepa_lambda=jepa_lambda)
    if ds_ == "pannuke" and _need(HAVE_PANNUKE, "PanNuke (3 folds)"):
        for k in _subset(sub, PANNUKE_FOLDS):
            train_job(f"{tagp}_pannuke_f{k}", "pannuke", arm, 0, PANNUKE_EPOCHS,
                      "aji_full", enh=True, fixed=True, split=("fold", k),
                      est_h=est("pannuke", j), jepa_mu=jepa_mu, jepa_lambda=jepa_lambda)

_LL_TAG = {"fm_mix": "FMMIX", "fm_k": "FMK", "fm0": "FM0K", "mix0": "MIX0", "fm_ssl": "FMSSLK"}
def _lowlabel(arm, ds_, sub):
    """GlaS / CoNSeP at K labels, 't5' protocol = the recipe of the stored T5 rows
    (enh OFF, tile-level HV path, object-dice / tile-dice selection)."""
    if not _need(HAVE_GLAS if ds_ == "glas" else HAVE_CONSEP, ds_):
        return
    if not sub:
        print("[run] low-label job needs a budget, e.g. MG:16"); return
    ep = GLAS_EPOCHS if ds_ == "glas" else CONSEP_EPOCHS
    sel = "object_dice" if ds_ == "glas" else "dice"
    j = ARCH[arm]["jepa"]
    for K in _subset(sub, ()):                       # K = 0 means ALL labels
        e_h = est(ds_, j) if K == 0 else             est(f"mt_{ds_}", j) * (1.0 if arm in _MIX_ARMS else 0.6)
        for s in SEEDS:
            train_job(f"{_LL_TAG[arm]}_{ds_}_K{K or 'all'}_s{s}", ds_, arm, s, ep, sel,
                      enh=False, fixed=False, split=("semi", K), trainer="semi",
                      lam_cons=MT_LAMBDA_CONS if arm in _MIX_ARMS else 0.0, est_h=e_h)

def _pn_lowlabel(arm, sub):
    """PanNuke co-training block on the co-training split, all three arms run fresh."""
    if not _need(HAVE_PANNUKE, "PanNuke (3 folds)"):
        return
    j = ARCH[arm]["jepa"]
    tagp = {"fm_mix": "PNMIX", "mix0": "PNMIX0", "fm0": "PNSUP", "fm_k": "PNK",
            "fm_ssl": "PNSSL"}[arm]
    for K in _subset(sub, (16, 64)):                 # K = 0 means ALL 800 labels
        e_h = est("pannuke", j) * 0.4 if K == 0 else             est("pn_semi" if arm in _MIX_ARMS else "pn_sup", j)
        for s in SEEDS:
            train_job(f"{tagp}_pannuke_K{K or 'all'}_s{s}", "pannuke", arm, s,
                      PANNUKE_EPOCHS, "aji_full", enh=True, fixed=True,
                      split=("psemi", K), trainer="semi",
                      lam_cons=MT_LAMBDA_CONS if arm in _MIX_ARMS else 0.0, est_h=e_h)

def job_EFF(_sub=None):
    """efficiency table rows for B and E, measured by ONE procedure (relative use)."""
    p = OUT / "efficiency.json"
    if p.exists():
        print("[EFF] done -> skip"); return
    from torch.utils.flop_counter import FlopCounterMode
    from bjepa.runtime import amp_autocast
    ds_ = "glas" if HAVE_GLAS else "consep"
    prime_stain(ds_)
    samples = data(ds_)[0][:3]
    res = {}
    for name, jepa, hv in (("B", False, False), ("E", True, False),
                           ("B+distance head", False, True), ("E+distance head", True, True)):
        scfg.jepa_lambda = JEPA_LAMBDA if jepa else 0.0
        m = build("bjepa_fm", hv, jepa)
        allp = sum(p_.numel() for p_ in m.parameters())
        trn = sum(p_.numel() for p_ in m.parameters() if p_.requires_grad)
        pred = sum(p_.numel() for n_, p_ in m.named_parameters() if n_.startswith("jepa."))
        r = {"total_params_M_training": allp / 1e6, "trainable_M_training": trn / 1e6,
             "predictor_M": pred / 1e6, "total_params_M_inference": (allp - pred) / 1e6,
             "trainable_M_deployed": (trn - pred) / 1e6,
             "trainable_pct_deployed": 100.0 * (trn - pred) / max(1, allp - pred)}
        m.eval()
        x = torch.randn(1, 3, 224, 224, device=DEVICE)
        fwd = (lambda t, _m=m: _m(t, return_hv=True)) if hv else m   # count the HV branch too
        with torch.no_grad():
            fc = FlopCounterMode(display=False)
            with fc:
                fwd(x)
            r["GFLOPs_fwd"] = fc.get_total_flops() / 1e9
            r["GMACs_fwd"] = r["GFLOPs_fwd"] / 2
            if HAVE_GPU:
                for _ in range(10):
                    with amp_autocast():
                        fwd(x)
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                for _ in range(50):
                    with amp_autocast():
                        fwd(x)
                torch.cuda.synchronize()
                r["latency_ms_bs1"] = 1000 * (time.time() - t0) / 50
                r["peak_gb_inference_bs1"] = torch.cuda.max_memory_allocated() / 2 ** 30
        lab = seg_data.TiledSegDataset(samples, train=True, seed=0, with_hv=hv,
                                       with_jepa=jepa, jepa_tau=1.2 if jepa else None)
        ld = phase2_bench._loader(lab, scfg.ft_batch, True)
        val = phase2_bench._loader(seg_data.TiledSegDataset(samples[:1], train=False), 8, False)
        if HAVE_GPU:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        phase2_bench._train(m, ld, val, regime="dora", kind=scfg.kind(ds_), dataset=ds_,
                            epochs=1, select_metric="dice", verbose_tag=f"EFF_{name}")
        r["sec_one_epoch_3imgs"] = time.time() - t0
        if HAVE_GPU:
            r["peak_gb_training_bs8"] = torch.cuda.max_memory_allocated() / 2 ** 30
        res[name] = r
        reset_defaults()
        del m, fwd
        free()
    p.write_text(json.dumps(res, indent=1))
    print(f"[EFF] {json.dumps(res, indent=1)}", flush=True)

def job_EFFMT(_sub=None):
    """efficiency table rows for (E) and (F) during training: one Mean-Teacher epoch on
    3 labelled + 3 unlabelled images, with B under the same trainer as reference."""
    p = OUT / "efficiency_mt.json"
    if p.exists():
        print("[EFFMT] done -> skip"); return
    ds_ = "glas" if HAVE_GLAS else "consep"
    prime_stain(ds_)
    pool = data(ds_)[0]
    lab_s, ul_s = pool[:3], pool[3:6]
    res = {}
    for name, jepa, lam_c, use_ul in (("B same trainer", False, 0.0, False),
                                      ("E", False, MT_LAMBDA_CONS, True),
                                      ("F", True, MT_LAMBDA_CONS, True)):
        scfg.jepa_lambda = JEPA_LAMBDA if jepa else 0.0
        tau = 1.2 if jepa else None
        m = build("bjepa_fm", False, jepa)
        allp = sum(p_.numel() for p_ in m.parameters())
        trn = sum(p_.numel() for p_ in m.parameters() if p_.requires_grad)
        pred = sum(p_.numel() for n_, p_ in m.named_parameters() if n_.startswith("jepa."))
        r = {"student_params_M": allp / 1e6, "trainable_M_training": trn / 1e6,
             "predictor_M": pred / 1e6,
             "ema_teacher_params_M": (allp / 1e6) if use_ul else 0.0,
             "total_params_M_training": (2 * allp if use_ul else allp) / 1e6,
             "trainable_M_deployed": (trn - pred) / 1e6}
        ld = phase2_bench._loader(seg_data.TiledSegDataset(
            lab_s, train=True, seed=0, with_hv=False, with_jepa=jepa, jepa_tau=tau),
            scfg.ft_batch, True)
        uld = phase2_bench._loader(seg_data.TiledSegDataset(
            ul_s, train=True, seed=1, with_hv=False, with_jepa=jepa, jepa_tau=tau),
            scfg.ft_batch, True) if use_ul else None
        val = phase2_bench._loader(seg_data.TiledSegDataset(lab_s[:1], train=False), 8, False)
        if HAVE_GPU:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        semi_cotrain.train_semi(m, ld, uld, val, regime="dora", kind=scfg.kind(ds_),
                                epochs=1, lambda_cons=lam_c, ema_decay=0.99,
                                noise_std=0.1, select_metric="dice",
                                verbose_tag=f"EFFMT_{name}")
        if HAVE_GPU:
            torch.cuda.synchronize()
            r["peak_gb_training_bs8"] = torch.cuda.max_memory_allocated() / 2 ** 30
        r["sec_one_epoch_3lab"] = time.time() - t0
        res[name] = r
        reset_defaults()
        del m
        free()
    for k in ("E", "F"):
        res[k]["time_ratio_vs_B_same_trainer"] = (res[k]["sec_one_epoch_3lab"]
                                                  / max(1e-6, res["B same trainer"]["sec_one_epoch_3lab"]))
    p.write_text(json.dumps(res, indent=1))
    print(f"[EFFMT] {json.dumps(res, indent=1)}", flush=True)

def job_EFFFT(_sub=None):
    """efficiency table full fine-tuning row: training peak memory and epoch time of the
    'full' regime (encoder unfrozen) next to (B), by the procedure of job EFF.
    If batch 8 does not fit on the T4, the largest batch that fits is recorded."""
    p = OUT / "efficiency_ft.json"
    if p.exists():
        print("[EFFFT] done -> skip"); return
    from bjepa.runtime import amp_autocast
    ds_ = "glas" if HAVE_GLAS else "consep"
    prime_stain(ds_)
    samples = data(ds_)[0][:3]
    res = {}
    for name, regime in (("B (DoRA)", "dora"), ("Full fine-tuning", "full")):
        r = {"regime": regime}
        for bs in (scfg.ft_batch, 4, 2):
            scfg.jepa_lambda = 0.0
            m = build("bjepa_fm", False, False, regime=regime)
            lab = seg_data.TiledSegDataset(samples, train=True, seed=0, with_hv=False)
            ld = phase2_bench._loader(lab, bs, True)
            val = phase2_bench._loader(seg_data.TiledSegDataset(samples[:1], train=False),
                                       8, False)
            try:
                if HAVE_GPU:
                    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                t0 = time.time()
                phase2_bench._train(m, ld, val, regime=regime, kind=scfg.kind(ds_),
                                    dataset=ds_, epochs=1, select_metric="dice",
                                    verbose_tag=f"EFFFT_{regime}_bs{bs}")
                r["sec_one_epoch_3imgs"] = time.time() - t0
                r["train_batch"] = bs
                if HAVE_GPU:
                    r[f"peak_gb_training_bs{bs}"] = torch.cuda.max_memory_allocated() / 2 ** 30
                r["total_params_M"] = sum(p_.numel() for p_ in m.parameters()) / 1e6
                r["trainable_M"] = sum(p_.numel() for p_ in m.parameters()
                                       if p_.requires_grad) / 1e6
                m.eval()
                x = torch.randn(1, 3, 224, 224, device=DEVICE)
                with torch.no_grad():
                    if HAVE_GPU:
                        torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                    with amp_autocast():
                        m(x)
                    if HAVE_GPU:
                        r["peak_gb_inference_bs1"] = torch.cuda.max_memory_allocated() / 2 ** 30
                break
            except torch.cuda.OutOfMemoryError:
                r[f"oom_bs{bs}"] = True
                print(f"[EFFFT] {name}: out of memory at batch {bs}", flush=True)
            finally:
                reset_defaults()
                del m
                free()
        res[name] = r
    p.write_text(json.dumps(res, indent=1))
    print(f"[EFFFT] {json.dumps(res, indent=1)}", flush=True)

# --- job DF1: centroid detection F1 (Det-F1) of (B) on PanNuke --------------------
DET_RADIUS = 12          # px at 40x, the radius used by HoVer-Net / CellViT for Det-F1
_DF1_REF = {0: (0.676606, 0.656049), 1: (0.683281, 0.660070), 2: (0.671168, 0.645945)}
_DET = []

def _centroids(inst):
    from scipy import ndimage
    ids = np.unique(inst)
    ids = ids[ids > 0]
    if not len(ids):
        return np.zeros((0, 2))
    return np.asarray(ndimage.center_of_mass(np.ones_like(inst), inst, ids), float)

def det_counts(gt, pred, radius=DET_RADIUS):
    """TP / FP / FN of nuclear centroids, one-to-one (Hungarian) within `radius`."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist
    g, q = _centroids(gt), _centroids(pred)
    if not len(g) or not len(q):
        return 0, len(q), len(g)
    d = cdist(g, q)
    r, c = linear_sum_assignment(d)
    tp = int((d[r, c] <= radius).sum())
    return tp, len(q) - tp, len(g) - tp

def job_DF1(_sub=None):
    """SOTA table, PanNuke: Det-F1 of (B), the model behind its AJI 0.677 / bPQ 0.654.
    No training: re-scores the recheck's fold models T4_pannuke_b_fixed_f{k}_r1.slim.pt
    (attach the recheck output recheck_out, or just those 3 files as a dataset) and
    checks that AJI / bPQ reproduce the stored rows."""
    if not _need(HAVE_PANNUKE, "PanNuke (3 folds)"):
        return
    p = OUT / "detf1_pannuke.json"
    res = json.loads(p.read_text()) if p.exists() else {}
    for k in _subset(_sub, PANNUKE_FOLDS):
        if f"f{k}" in res:
            continue
        hits = iglob(f"T4_pannuke_b_fixed_f{k}_r1.slim.pt")
        if not hits:
            print(f"[DF1] T4_pannuke_b_fixed_f{k}_r1.slim.pt not attached -> skip", flush=True)
            continue
        if not budget_ok(0.6, f"DF1 fold {k}"):
            break
        set_protocol(True)
        prime_stain("pannuke", k)
        te_s = rotation(k)[2]
        m = build("bjepa_fm", True, False)
        load_slim(m, hits[0])
        _DET.clear()
        orig = M.object_f1
        def _obj_f1_with_det(gt, pred, *a, **kw):
            _DET.append(det_counts(gt, pred))
            return orig(gt, pred, *a, **kw)
        M.object_f1 = _obj_f1_with_det
        try:
            tm = score_test(m, "pannuke", te_s)
        finally:
            M.object_f1 = orig
            reset_defaults()
        tp, fp, fn = (int(sum(t[i] for t in _DET)) for i in range(3))
        per = [2 * a / (2 * a + b + c) if (2 * a + b + c) else float("nan") for a, b, c in _DET]
        ra, rb = _DF1_REF[k]
        res[f"f{k}"] = {"det_f1": 2 * tp / max(1, 2 * tp + fp + fn),
                        "det_precision": tp / max(1, tp + fp), "det_recall": tp / max(1, tp + fn),
                        "det_f1_mean_per_image": float(np.nanmean(per)),
                        "tp": tp, "fp": fp, "fn": fn, "n_test": len(te_s),
                        "aji": float(tm["aji"]), "bpq": float(tm["bpq"]),
                        "aji_stored": ra, "bpq_stored": rb,
                        "reproduces_stored": bool(abs(tm["aji"] - ra) < 5e-3
                                                  and abs(tm["bpq"] - rb) < 5e-3),
                        "radius_px": DET_RADIUS}
        print(f"[DF1] fold {k}: {json.dumps(res[f'f{k}'])}", flush=True)
        p.write_text(json.dumps(res, indent=1))
        del m
        free()
    folds = [res[f"f{k}"] for k in PANNUKE_FOLDS if f"f{k}" in res]
    if len(folds) == len(PANNUKE_FOLDS):
        res["mean"] = {key: float(np.mean([f[key] for f in folds]))
                       for key in ("det_f1", "det_precision", "det_recall", "aji", "bpq")}
        p.write_text(json.dumps(res, indent=1))
        print(f"[DF1] 3-fold mean: {json.dumps(res['mean'])}", flush=True)

def job_SW(_sub=None):
    """scale-study table CoNSeP row: 22M scratch and 22M BA-JEPA student (recipe:
    DoRA regime, SegFormer head, no HV, dice selection, full TTA)."""
    if not _need(HAVE_CONSEP, "CoNSeP"):
        return
    for arm in ("scratch", "student"):
        for s in _subset(_sub, SEEDS):
            train_job(f"SW_{arm}_consep_s{s}", "consep", arm, s, STUDENT_EPOCHS, "dice",
                      enh=False, fixed=False, split=("carve",), decoder="segformer",
                      hv=False, est_h=EST_PLAIN["student"])

def job_HD(_sub=None):
    """instance-head table CoNSeP row: B, SegFormer, semantic + boundary watershed, no
    distance head, original nuclei pipeline, scored WITHOUT test-time augmentation."""
    if not _need(HAVE_CONSEP, "CoNSeP"):
        return
    for s in _subset(_sub, (0,)):
        train_job(f"HD_consep_segformer_nohv_s{s}", "consep", "fm0", s, CONSEP_EPOCHS,
                  "dice", enh=True, fixed=False, split=("carve",), decoder="segformer",
                  hv=False, tta="none", est_h=est("consep", False))

def job_HDP(_sub=None):
    """instance-head table PanNuke row 1: same recipe as HD (B, SegFormer, semantic + boundary
    watershed, no distance head, no TTA) on PanNuke fold 0, so it reports AJI too."""
    if not _need(HAVE_PANNUKE, "PanNuke (3 folds)"):
        return
    train_job("HD_pannuke_segformer_nohv_f0", "pannuke", "fm0", 0, PANNUKE_EPOCHS,
              "dice", enh=True, fixed=False, split=("fold", 0), decoder="segformer",
              hv=False, tta="none", est_h=est("pannuke", False))

_DEC_ARMS = {"b": "fm0", "c": "fm_ssl", "j": "fm"}
def _dec(ds_, sub, cells):
    arms = sub.split("+") if sub else ["b", "c"]
    for letter in arms:
        for dec in cells.get(letter, ()):
            arm = _DEC_ARMS[letter]
            jj = ARCH[arm]["jepa"]
            if ds_ == "pannuke" and _need(HAVE_PANNUKE, "PanNuke"):
                train_job(f"DEC_pannuke_{letter}_{dec}_f0", "pannuke", arm, 0,
                          PANNUKE_EPOCHS, "aji_full", enh=True, fixed=True,
                          split=("fold", 0), decoder=dec, est_h=est("pannuke", jj))
            if ds_ == "consep" and _need(HAVE_CONSEP, "CoNSeP"):
                train_job(f"DEC_consep_{letter}_{dec}_s0", "consep", arm, 0,
                          CONSEP_EPOCHS, "aji_full", enh=True, fixed=True,
                          split=("carve",), decoder=dec, est_h=est("consep", jj))
            if ds_ == "glas" and _need(HAVE_GLAS, "GlaS"):
                train_job(f"DEC_glas_{letter}_{dec}_s0", "glas", arm, 0, GLAS_EPOCHS,
                          "object_dice", enh=True, fixed=True, split=("carve",),
                          decoder=dec, est_h=est("glas", jj))

def job_TPE(_sub=None):
    """tuning table H2 for PanNuke: Optuna TPE over the B training config on a
    reduced proxy (fold-0 train capped 600 tiles, 64 val images of fold 1,
    TPE_EPOCHS epochs, objective = full-image val AJI).  Resumable (SQLite)."""
    if not _need(HAVE_PANNUKE, "PanNuke"):
        return
    import optuna
    db = OUT / "tpe_pannuke.db"
    study = optuna.create_study(study_name="h2_pannuke", direction="maximize",
                                storage=f"sqlite:///{db}", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=0))
    prime_stain("pannuke", 0)
    tr_all, val_all, _ = rotation(0)
    tr_s = _cap(tr_all, 600, 0)
    val_s = _cap(val_all, 64, 7)
    val_full = full_list(val_s)
    def objective(trial):
        rank = trial.suggest_categorical("rank", [4, 8, 16])
        base_lr = trial.suggest_float("ft_base_lr", 2e-5, 3e-4, log=True)
        dec_lr = trial.suggest_float("ft_dec_lr", 2e-4, 3e-3, log=True)
        bdou = trial.suggest_float("boundary_dou_weight", 0.1, 0.8)
        cld = trial.suggest_float("cldice_weight", 0.0, 0.3)
        tva = trial.suggest_float("tversky_alpha_nuclei", 0.2, 0.5)
        try:
            cfg.lora_rank, cfg.lora_alpha = rank, 2.0 * rank
            cfg.ft_base_lr, cfg.ft_dec_lr = base_lr, dec_lr
            scfg.boundary_dou_weight, scfg.cldice_weight = bdou, cld
            scfg.tversky_alpha_nuclei = tva
            scfg.use_enhanced_loss = True
            scfg.jepa_lambda = 0.0
            seed_everything(0)
            tds = seg_data.TiledSegDataset(tr_s, train=True, label_budget=0, seed=0,
                                           with_hv=True)
            vld = phase2_bench._loader(seg_data.TiledSegDataset(val_s, train=False,
                                                                seed=100), scfg.ft_batch, False)
            vld._full_val, vld._full_dataset = val_full, "pannuke"
            m = build("bjepa_fm", True, False)
            v = phase2_bench._train(m, phase2_bench._loader(tds, scfg.ft_batch, True), vld,
                                    regime="dora", kind="nuclei", dataset="pannuke",
                                    epochs=TPE_EPOCHS, select_metric="aji",
                                    verbose_tag=f"TPE{trial.number}")
            del m
            return float(v)
        finally:
            reset_defaults()
            free()
    while True:
        n_done = len([t for t in study.trials
                      if t.state == optuna.trial.TrialState.COMPLETE])
        if n_done >= TPE_TRIALS:
            break
        if not budget_ok(est("tpe", False), f"TPE trial {n_done + 1}/{TPE_TRIALS}"):
            break
        study.optimize(objective, n_trials=1, catch=(RuntimeError, ValueError))
    df = study.trials_dataframe()
    df.to_csv(OUT / "tpe_pannuke_trials.csv", index=False)
    done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if done:
        b = study.best_trial
        out = {"n_complete": len(done), "best_value_val_aji": b.value,
               "best_params": b.params, "proxy": {"train_tiles": len(tr_s),
               "val_images": len(val_s), "epochs": TPE_EPOCHS}}
        (OUT / "tpe_pannuke.json").write_text(json.dumps(out, indent=1))
        print(f"[TPE] {json.dumps(out)}", flush=True)

# %% ==========================================================================
# CELL 9b -- tier 5: qualitative figures (A-F), McNemar and TOST
# =============================================================================
# --- T5 HELPERS BEGIN (numpy / scipy / PIL only; unit-tested off Kaggle) ------
T5_LETTERS = ("A", "B", "C", "D", "E", "F")
T5_NAMES = {"A": "Phikon", "B": "BA-JEPA", "C": "BA-JEPA-J", "D": "BA-JEPA-PT",
            "E": "BA-JEPA-MT", "F": "BA-JEPA-MT-J", "B16": "BA-JEPA"}
T5_S, T5_GAP = 768, 16          # every cell is T5_S x T5_S px, white gap T5_GAP px
T5_ZOOM = {"glas": 256, "pannuke": 128, "consep": 256}   # zoom side, native px
T5_CAM_TILE, T5_CAM_WEIGHT = 224, 0.45
T5_IOU = 0.5                    # a GT object is detected if a prediction has IoU > 0.5
T5_DELTAS = (0.01, 0.02)        # TOST equivalence margins (AJI / bPQ units)

def t5_match(gt, pred):
    """(gt id, pred id, IoU) of every overlapping pair."""
    gt = np.asarray(gt, np.int64)
    pred = np.asarray(pred, np.int64)
    P = int(pred.max()) + 1
    ag = np.bincount(gt.ravel(), minlength=int(gt.max()) + 1)
    ap = np.bincount(pred.ravel(), minlength=P)
    m = (gt > 0) & (pred > 0)
    if not m.any():
        e = np.zeros(0, np.int64)
        return e, e, np.zeros(0)
    keys, inter = np.unique(gt[m] * P + pred[m], return_counts=True)
    g, p = keys // P, keys % P
    return g, p, inter / (ag[g] + ap[p] - inter)

def t5_det_flags(gt, pred, thr=T5_IOU):
    """One 0/1 flag per GT object (sorted GT ids): detected at IoU > thr."""
    ids = np.unique(gt)
    ids = ids[ids > 0]
    best = np.zeros(int(np.max(gt)) + 1)
    g, _p, iou = t5_match(gt, pred)
    np.maximum.at(best, g, iou)
    return (best[ids] > thr).astype(np.uint8)

def t5_lut(n, seed):
    from matplotlib.colors import hsv_to_rgb
    rng = np.random.RandomState(seed)
    lut = np.zeros((n + 1, 3), np.uint8)
    if n:
        hsv = np.stack([rng.uniform(0, 1, n), rng.uniform(0.55, 1.0, n),
                        rng.uniform(0.75, 1.0, n)], 1)
        lut[1:] = (hsv_to_rgb(hsv) * 255).astype(np.uint8)
    return lut

def t5_pred_lut(gt, pred, gt_lut, seed=1):
    """A predicted object that matches a GT object (IoU > 0.5) takes that object's
    colour, so the same nucleus / gland has the same colour in every column;
    unmatched predictions keep a random colour of their own."""
    lut = t5_lut(int(np.max(pred)), seed)
    g, p, iou = t5_match(gt, pred)
    k = iou > T5_IOU
    lut[p[k]] = gt_lut[g[k]]
    return lut

def t5_resize_lab(lab, S=T5_S):
    from PIL import Image
    return np.asarray(Image.fromarray(np.ascontiguousarray(lab, np.int32))
                      .resize((S, S), Image.NEAREST)).astype(np.int32)

def t5_resize_rgb(rgb, S=T5_S):
    from PIL import Image
    return np.asarray(Image.fromarray(np.ascontiguousarray(rgb, np.uint8))
                      .resize((S, S), Image.LANCZOS)).copy()

def t5_paint(lab, lut):
    from skimage.segmentation import find_boundaries
    out = lut[np.clip(lab, 0, len(lut) - 1)].copy()
    out[find_boundaries(lab, mode="inner") & (lab > 0)] = 0      # touching objects
    return out

def t5_contour(rgb, lab, colour=(255, 255, 0), width=2):
    from scipy import ndimage as _ndi
    from skimage.segmentation import find_boundaries
    b = find_boundaries(lab, mode="inner") & (lab > 0)
    if width > 1:
        b = _ndi.binary_dilation(b, iterations=width - 1)
    out = rgb.copy()
    out[b] = colour
    return out

def t5_box(img, y, x, s, colour=(255, 255, 0), w=6):
    y, x, s = int(round(y)), int(round(x)), int(round(s))
    H, W = img.shape[:2]
    y0, x0, y1, x1 = max(0, y), max(0, x), min(H, y + s), min(W, x + s)
    img[y0:min(H, y0 + w), x0:x1] = colour
    img[max(0, y1 - w):y1, x0:x1] = colour
    img[y0:y1, x0:min(W, x0 + w)] = colour
    img[y0:y1, max(0, x1 - w):x1] = colour

def t5_densest(inst, size):
    """Top-left corner of the size x size window with the most foreground."""
    from scipy import ndimage as _ndi
    H, W = inst.shape
    size = int(min(size, H, W))
    dens = _ndi.uniform_filter((inst > 0).astype(np.float32), size=size, mode="constant")
    # only centres whose window lies fully inside the image (window = c - size//2 ...)
    h = size // 2
    sub = dens[h:H - size + h + 1, h:W - size + h + 1]
    y, x = np.unravel_index(int(np.argmax(sub)), sub.shape)
    return int(y), int(x), size

def t5_views(gt, ds):
    """Top row = the largest SQUARE window of the image (densest one);
    bottom row = a square zoom window inside it.  Both are shown at T5_S."""
    T = int(min(gt.shape))
    ty, tx, _ = t5_densest(gt, T)
    Z = int(min(T5_ZOOM.get(ds, T // 2), T))
    zy, zx, _ = t5_densest(gt[ty:ty + T, tx:tx + T], Z)
    return (ty, tx, T), (ty + zy, tx + zx, Z)

def t5_panel_cells(raw, gt, insts, ds):
    """cells[(row, col)] -> uint8 RGB T5_S x T5_S; rows 'top' / 'zoom'."""
    (ty, tx, T), (zy, zx, Z) = t5_views(gt, ds)
    gl = t5_lut(int(gt.max()), 0)
    luts = {k: t5_pred_lut(gt, v, gl) for k, v in insts.items()}
    cells = {}
    for row, (y, x, s) in (("top", (ty, tx, T)), ("zoom", (zy, zx, Z))):
        sl = (slice(y, y + s), slice(x, x + s))
        rgb, g = t5_resize_rgb(raw[sl]), t5_resize_lab(gt[sl])
        cells[(row, "image")] = rgb.copy()
        cells[(row, "gt")] = t5_paint(g, gl)
        cells[(row, "bnd")] = t5_contour(rgb, g)
        for k, inst in insts.items():
            cells[(row, k)] = t5_paint(t5_resize_lab(inst[sl]), luts[k])
    sc = T5_S / T
    t5_box(cells[("top", "image")], (zy - ty) * sc, (zx - tx) * sc, Z * sc)
    return cells, {"top": [ty, tx, T], "zoom": [zy, zx, Z]}

def t5_cam_overlay(rgb, cam, w=T5_CAM_WEIGHT):
    """Same blend as pytorch-grad-cam's show_cam_on_image (jet, image_weight w)."""
    from matplotlib import cm
    heat = cm.jet(np.clip(np.asarray(cam, np.float32), 0, 1))[..., :3]
    out = (1 - w) * heat + w * (rgb.astype(np.float32) / 255.0)
    return (255 * out / max(float(out.max()), 1e-8)).astype(np.uint8)

def t5_cam_cells(raw_t, gt_t, cams):
    """FullGrad cells: rows 'top' = the whole 224 px tile, 'zoom' = its densest half."""
    t = raw_t.shape[0]
    zy, zx, Z = t5_densest(gt_t, t // 2)
    gl = t5_lut(int(gt_t.max()), 0)
    over = {k: t5_cam_overlay(raw_t, c) for k, c in cams.items()}
    cells = {}
    for row, (y, x, s) in (("top", (0, 0, t)), ("zoom", (zy, zx, Z))):
        sl = (slice(y, y + s), slice(x, x + s))
        cells[(row, "image")] = t5_resize_rgb(raw_t[sl])
        cells[(row, "gt")] = t5_paint(t5_resize_lab(gt_t[sl]), gl)
        for k, o in over.items():
            cells[(row, k)] = t5_resize_rgb(o[sl])
    t5_box(cells[("top", "image")], zy * T5_S / t, zx * T5_S / t, Z * T5_S / t)
    return cells, {"zoom": [zy, zx, Z]}

def t5_font(px):
    from PIL import ImageFont
    try:
        from matplotlib import font_manager
        return ImageFont.truetype(font_manager.findfont(
            font_manager.FontProperties(family="DejaVu Sans", weight="bold")), px)
    except Exception:
        try:
            return ImageFont.load_default(size=px)
        except TypeError:
            return ImageFont.load_default()

def t5_grid(rows, cols, cells, titles=None, S=T5_S, gap=T5_GAP):
    """Equal square cells, a white gap of `gap` px between every pair of cells
    (columns AND rows).  titles: {col: (line1, line2)} -> a header band on top."""
    from PIL import Image, ImageDraw
    n = len(cols)
    head = int(0.17 * S) if titles else 0
    canvas = Image.new("RGB", (n * S + (n - 1) * gap,
                               head + len(rows) * S + (len(rows) - 1) * gap), "white")
    dr = ImageDraw.Draw(canvas)
    f1, f2 = t5_font(int(0.055 * S)), t5_font(int(0.045 * S))
    for j, c in enumerate(cols):
        x = j * (S + gap)
        if titles:
            for (txt, f, yy) in ((titles[c][0], f1, int(0.02 * S)),
                                 (titles[c][1], f2, int(0.095 * S))):
                if txt:
                    w = dr.textbbox((0, 0), txt, font=f)[2]
                    dr.text((x + (S - w) // 2, yy), txt, fill="black", font=f)
        for i, r in enumerate(rows):
            canvas.paste(Image.fromarray(cells[(r, c)]), (x, head + i * (S + gap)))
    return canvas

def t5_unit_rep(tag):
    """unit = PanNuke fold of a full-label model ('f0'..'f2'), else 'all';
    rep = seed (the repeats that share one test set)."""
    f = re.search(r"_f(\d)_", tag + "_")
    if f and "_K" not in tag:
        return f"f{f.group(1)}", 0
    s = re.search(r"_s(\d)_", tag + "_")
    return "all", int(s.group(1)) if s else 0

def t5_collect(spec, recs):
    """letter -> unit -> {aji, bpq: per-image mean over seeds; flags: majority
    over seeds; reps: {seed: (aji, bpq, flags)}}.  Units must align across seeds."""
    G = {}
    for L, tags in spec.items():
        for t in tags:
            if t not in recs:
                continue
            u, r = t5_unit_rep(t)
            G.setdefault(L, {}).setdefault(u, {"reps": {}})["reps"][r] = recs[t]
    for L in G:
        for u, d in G[L].items():
            reps = list(d["reps"].values())
            for k in ("aji", "bpq", "flags", "n_gt"):
                assert len({len(x[k]) for x in reps}) == 1, (L, u, k, "seeds differ")
            d["aji"] = np.nanmean(np.stack([x["aji"] for x in reps]), 0)
            d["bpq"] = np.nanmean(np.stack([x["bpq"] for x in reps]), 0)
            d["flags"] = (2 * np.stack([x["flags"] for x in reps]).sum(0) > len(reps)
                          ).astype(np.uint8)
            d["n_gt"] = reps[0]["n_gt"]
    return G

def t5_mcnemar(x, b):
    """x, b: 0/1 detection flags of the SAME GT objects under models X and B."""
    from scipy.stats import binomtest, chi2
    x, b = np.asarray(x).astype(bool), np.asarray(b).astype(bool)
    n10, n01 = int((x & ~b).sum()), int((~x & b).sum())
    n = n10 + n01
    r = {"n_objects": int(len(x)), "n11": int((x & b).sum()), "n00": int((~x & ~b).sum()),
         "n10_x_only": n10, "n01_b_only": n01,
         "det_rate_x": float(x.mean()) if len(x) else float("nan"),
         "det_rate_b": float(b.mean()) if len(b) else float("nan"),
         "odds_ratio": (n10 / n01) if n01 else (float("inf") if n10 else float("nan"))}
    if n == 0:
        r.update(chi2=0.0, p_chi2=1.0, chi2_cc=0.0, p_chi2_cc=1.0, p_exact=1.0)
    else:
        c = (n10 - n01) ** 2 / n
        cc = max(abs(n10 - n01) - 1, 0) ** 2 / n
        r.update(chi2=float(c), p_chi2=float(chi2.sf(c, 1)), chi2_cc=float(cc),
                 p_chi2_cc=float(chi2.sf(cc, 1)),
                 p_exact=float(binomtest(min(n10, n01), n, 0.5).pvalue))
    return r

def _t5_wilcoxon(d, alternative):
    from scipy.stats import wilcoxon
    d = d[d != 0]
    if len(d) == 0:
        return 1.0
    return float(wilcoxon(d, alternative=alternative).pvalue)

def t5_tost(x, b, deltas=T5_DELTAS, alpha=0.05):
    """Paired TOST of mean(X - B) inside (-delta, +delta), per image.  t-based (the
    90% CI must lie inside the margin) and a Wilcoxon-shift version."""
    from scipy import stats
    x, b = np.asarray(x, float), np.asarray(b, float)
    ok = np.isfinite(x) & np.isfinite(b)
    x, b = x[ok], b[ok]
    d = x - b
    n = int(len(d))
    m = float(d.mean()) if n else float("nan")
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n else float("nan")
    r = {"n_images": n, "mean_x": float(x.mean()) if n else float("nan"),
         "mean_b": float(b.mean()) if n else float("nan"), "mean_diff": m, "sd_diff": sd}
    if n < 2:
        return r
    tq = float(stats.t.ppf(1 - alpha, n - 1))
    r["ci90"] = [m - tq * se, m + tq * se]
    r["p_t_two_sided"] = float(stats.ttest_1samp(d, 0.0).pvalue) if se > 0 else 1.0
    r["p_wilcoxon_two_sided"] = _t5_wilcoxon(d, "two-sided")
    for dl in deltas:
        if se > 0:
            p_lo = float(stats.t.sf((m + dl) / se, n - 1))
            p_hi = float(stats.t.cdf((m - dl) / se, n - 1))
        else:
            p_lo, p_hi = float(m <= -dl), float(m >= dl)
        pw = max(_t5_wilcoxon(d + dl, "greater"), _t5_wilcoxon(d - dl, "less"))
        r[f"delta_{dl:g}"] = {"p_tost_t": max(p_lo, p_hi),
                              "equivalent_t": bool(max(p_lo, p_hi) < alpha),
                              "p_tost_wilcoxon": pw, "equivalent_wilcoxon": bool(pw < alpha)}
    return r

def t5_holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    adj, run = np.empty_like(ps), 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[k]))
        adj[k] = run
    return adj.tolist()

def t5_contrast(G, X, B):
    units = sorted(set(G.get(X, {})) & set(G.get(B, {})))
    if not units:
        return None
    for u in units:
        assert np.array_equal(G[X][u]["n_gt"], G[B][u]["n_gt"]), (X, B, u, "test sets differ")
    cat = lambda L, k: np.concatenate([G[L][u][k] for u in units])
    r = {"units": units,
         "seeds_x": {u: sorted(G[X][u]["reps"]) for u in units},
         "seeds_b": {u: sorted(G[B][u]["reps"]) for u in units},
         "mcnemar": t5_mcnemar(cat(X, "flags"), cat(B, "flags")),
         "tost": {"aji": t5_tost(cat(X, "aji"), cat(B, "aji")),
                  "bpq": t5_tost(cat(X, "bpq"), cat(B, "bpq"))}}
    common = set.intersection(*[set(G[X][u]["reps"]) & set(G[B][u]["reps"]) for u in units])
    if len(common) > 1:                       # seed-matched pairs (seed s vs seed s)
        r["mcnemar_per_seed"] = {
            str(s): t5_mcnemar(np.concatenate([G[X][u]["reps"][s]["flags"] for u in units]),
                               np.concatenate([G[B][u]["reps"][s]["flags"] for u in units]))
            for s in sorted(common)}
    if len(units) > 1:                        # PanNuke: one test per fold
        r["mcnemar_per_unit"] = {u: t5_mcnemar(G[X][u]["flags"], G[B][u]["flags"])
                                 for u in units}
    return r

def t5_stats(spec, contrasts, recs):
    G = t5_collect(spec, recs)
    out = {"members": {L: [t for t in tags if t in recs] for L, tags in spec.items()},
           "missing": {L: [t for t in tags if t not in recs] for L, tags in spec.items()},
           "contrasts": {}}
    for X, B in contrasts:
        c = t5_contrast(G, X, B)
        if c:
            out["contrasts"][f"{X}-{B}"] = c
    keys = list(out["contrasts"])
    if keys:
        for name, get in (("p_exact", lambda c: c["mcnemar"]["p_exact"]),
                          ("p_chi2_cc", lambda c: c["mcnemar"]["p_chi2_cc"])):
            for k, a in zip(keys, t5_holm([get(out["contrasts"][k]) for k in keys])):
                out["contrasts"][k]["mcnemar"][name + "_holm"] = a
    return out

def t5_markdown(title, st):
    L = [f"### {title}", "", "McNemar, per GT object (detected = a prediction with IoU > 0.5; "
         "majority over seeds; X = first model of the contrast)", "",
         "| contrast | objects | X det | B det | X only | B only | chi2 | p | chi2 (cc) | p (cc) "
         "| exact p | exact p (Holm) |", "|" + "---|" * 12]
    for k, c in st["contrasts"].items():
        m = c["mcnemar"]
        L.append(f"| {k} | {m['n_objects']} | {m['det_rate_x']:.4f} | {m['det_rate_b']:.4f} | "
                 f"{m['n10_x_only']} | {m['n01_b_only']} | {m['chi2']:.3f} | {m['p_chi2']:.3g} | "
                 f"{m['chi2_cc']:.3f} | {m['p_chi2_cc']:.3g} | {m['p_exact']:.3g} | "
                 f"{m.get('p_exact_holm', float('nan')):.3g} |")
    L += ["", "TOST, paired per image (per-image values averaged over seeds; "
          "equivalent = both one-sided p < 0.05)", "",
          "| contrast | metric | images | mean X | mean B | diff | 90% CI | p diff (Wilcoxon) | "
          + " | ".join(f"TOST p (d={d:g}) | equiv (d={d:g})" for d in T5_DELTAS) + " |",
          "|" + "---|" * (8 + 2 * len(T5_DELTAS))]
    for k, c in st["contrasts"].items():
        for met in ("aji", "bpq"):
            t = c["tost"][met]
            if "ci90" not in t:
                continue
            cells = " | ".join(f"{t[f'delta_{d:g}']['p_tost_t']:.3g} | "
                               f"{'yes' if t[f'delta_{d:g}']['equivalent_t'] else 'no'}"
                               for d in T5_DELTAS)
            L.append(f"| {k} | {met.upper()} | {t['n_images']} | {t['mean_x']:.4f} | "
                     f"{t['mean_b']:.4f} | {t['mean_diff']:+.4f} | [{t['ci90'][0]:+.4f}, "
                     f"{t['ci90'][1]:+.4f}] | {t['p_wilcoxon_two_sided']:.3g} | {cells} |")
    miss = {k: v for k, v in st["missing"].items() if v}
    if miss:
        L += ["", f"NOT re-scored (missing slims): {json.dumps(miss)}"]
    return "\n".join(L)
# --- T5 HELPERS END ----------------------------------------------------------

# the six models of every cell (code tags unchanged; see the header for letters)
_S3 = (0, 1, 2)
T5_SPEC = {
    ("glas", "full"): {"A": ["A_glas_s0_j1"],
                       "B": [f"FM0_glas_s{s}_j1" for s in _S3],
                       "C": [f"FM_glas_s{s}_j1" for s in _S3],
                       "D": [f"FMSSL_glas_s{s}_j1" for s in _S3]},
    ("glas", "k16"): {"B": [f"T5_glas_bmatched_K16_s{s}_r1" for s in _S3],
                      "E": [f"T5_glas_dsemi_K16_s{s}_r1" for s in _S3],
                      "F": [f"FMMIX_glas_K16_s{s}_j1" for s in _S3]},
    ("consep", "full"): {"A": ["A_consep_s0_j1"],
                         "B": [f"T3_consep_b_fixed_s{s}_r1" for s in _S3],
                         "C": [f"FM_consep_s{s}_j1" for s in _S3],
                         "D": [f"FMSSL_consep_s{s}_j1" for s in _S3]},
    ("consep", "k16"): {"B": [f"T5_consep_bmatched_K16_s{s}_r1" for s in _S3],
                        "E": ["T7_consep_dsemi_K16_s0_r1", "T5_consep_dsemi_K16_s1_r1",
                              "T5_consep_dsemi_K16_s2_r1"],
                        "F": [f"FMMIX_consep_K16_s{s}_j1" for s in _S3]},
    ("pannuke", "full"): {"A": ["A_pannuke_f0_j1"],
                          "B": [f"T4_pannuke_b_fixed_f{k}_r1" for k in _S3],
                          "C": [f"FM_pannuke_f{k}_j1" for k in _S3],
                          "D": [f"FMSSL_pannuke_f{k}_j1" for k in _S3]},
    ("pannuke", "k16"): {"B": [f"PNSUP_pannuke_K16_s{s}_j1" for s in _S3],
                         "E": [f"PNMIX0_pannuke_K16_s{s}_j1" for s in _S3],
                         "F": [f"PNMIX_pannuke_K16_s{s}_j1" for s in _S3]},
}
T5_CONTRASTS = {"full": [("A", "B"), ("C", "B"), ("D", "B"), ("C", "D")],
                "k16": [("E", "B"), ("F", "B"), ("F", "E")]}
# stored test AJI / bPQ of every slim (row CSVs); the re-score must reproduce them.
# (A) reference values; A_pannuke is retrained here.
T5_REF = {
    "FM0_glas_s0_j1": (0.731631, 0.680396), "FM0_glas_s1_j1": (0.699012, 0.651890),
    "FM0_glas_s2_j1": (0.685331, 0.641324), "FM_glas_s0_j1": (0.717692, 0.664883),
    "FM_glas_s1_j1": (0.726095, 0.675847), "FM_glas_s2_j1": (0.681022, 0.638913),
    "FMSSL_glas_s0_j1": (0.711388, 0.661429), "FMSSL_glas_s1_j1": (0.723318, 0.679489),
    "FMSSL_glas_s2_j1": (0.683888, 0.643858),
    "T5_glas_bmatched_K16_s0_r1": (0.740768, 0.693122),
    "T5_glas_bmatched_K16_s1_r1": (0.732862, 0.679056),
    "T5_glas_bmatched_K16_s2_r1": (0.733353, 0.694878),
    "T5_glas_dsemi_K16_s0_r1": (0.746443, 0.698463),
    "T5_glas_dsemi_K16_s1_r1": (0.725444, 0.679938),
    "T5_glas_dsemi_K16_s2_r1": (0.693066, 0.656783),
    "FMMIX_glas_K16_s0_j1": (0.748316, 0.703355), "FMMIX_glas_K16_s1_j1": (0.694859, 0.667397),
    "FMMIX_glas_K16_s2_j1": (0.701724, 0.662968),
    "T3_consep_b_fixed_s0_r1": (0.529307, 0.488158), "T3_consep_b_fixed_s1_r1": (0.539392, 0.504125),
    "T3_consep_b_fixed_s2_r1": (0.532786, 0.492914),
    "FM_consep_s0_j1": (0.529982, 0.490401), "FM_consep_s1_j1": (0.539908, 0.496611),
    "FM_consep_s2_j1": (0.529614, 0.486175),
    "FMSSL_consep_s0_j1": (0.529426, 0.486213), "FMSSL_consep_s1_j1": (0.538775, 0.500981),
    "FMSSL_consep_s2_j1": (0.532643, 0.492495),
    "T5_consep_bmatched_K16_s0_r1": (0.490311, 0.448977),
    "T5_consep_bmatched_K16_s1_r1": (0.476525, 0.429294),
    "T5_consep_bmatched_K16_s2_r1": (0.499380, 0.453575),
    "T7_consep_dsemi_K16_s0_r1": (0.501595, 0.463497),
    "T5_consep_dsemi_K16_s1_r1": (0.477345, 0.425561),
    "T5_consep_dsemi_K16_s2_r1": (0.520411, 0.483096),
    "FMMIX_consep_K16_s0_j1": (0.500721, 0.457525), "FMMIX_consep_K16_s1_j1": (0.489691, 0.449057),
    "FMMIX_consep_K16_s2_j1": (0.500464, 0.444344),
    "T4_pannuke_b_fixed_f0_r1": (0.676606, 0.656049), "T4_pannuke_b_fixed_f1_r1": (0.683281, 0.660070),
    "T4_pannuke_b_fixed_f2_r1": (0.671168, 0.645945),
    "FM_pannuke_f0_j1": (0.677633, 0.655768), "FM_pannuke_f1_j1": (0.680867, 0.656392),
    "FM_pannuke_f2_j1": (0.670707, 0.645653),
    "FMSSL_pannuke_f0_j1": (0.676187, 0.656292), "FMSSL_pannuke_f1_j1": (0.682932, 0.661384),
    "FMSSL_pannuke_f2_j1": (0.670693, 0.645584),
    "PNSUP_pannuke_K16_s0_j1": (0.500162, 0.440968), "PNSUP_pannuke_K16_s1_j1": (0.533167, 0.470765),
    "PNSUP_pannuke_K16_s2_j1": (0.538847, 0.479410),
    "PNMIX0_pannuke_K16_s0_j1": (0.482367, 0.408423), "PNMIX0_pannuke_K16_s1_j1": (0.528010, 0.459438),
    "PNMIX0_pannuke_K16_s2_j1": (0.543845, 0.476257),
    "PNMIX_pannuke_K16_s0_j1": (0.475451, 0.414988), "PNMIX_pannuke_K16_s1_j1": (0.528783, 0.459459),
    "PNMIX_pannuke_K16_s2_j1": (0.541295, 0.474398),
    "A_glas_s0_j1": (0.6552, 0.6156), "A_consep_s0_j1": (0.0501, 0.0215),
    "A_pannuke_f0_j1": (0.2831, 0.1876),
}
# the figure images: (test index, number of GT objects)
T5_FIG = {"glas": (72, 32), "consep": (4, 1359), "pannuke": (120, 99)}
if TIER == "6":
    # (C) and (D) at K = 16 join every K = 16 cell, so the McNemar column is complete
    for _ds, _c, _d in (("glas", "FMK_glas_K16_s{}_j1", "FMSSLK_glas_K16_s{}_j1"),
                        ("consep", "FMK_consep_K16_s{}_j1", "FMSSLK_consep_K16_s{}_j1"),
                        ("pannuke", "PNK_pannuke_K16_s{}_j1", "PNSSL_pannuke_K16_s{}_j1")):
        _k = T5_SPEC[(_ds, "k16")]
        T5_SPEC[(_ds, "k16")] = {"B": _k["B"], "C": [_c.format(s) for s in _S3],
                                 "D": [_d.format(s) for s in _S3], "E": _k["E"], "F": _k["F"]}
    T5_CONTRASTS = {"full": T5_CONTRASTS["full"],
                    "k16": [("C", "B"), ("D", "B"), ("E", "B"), ("F", "B"), ("C", "D"),
                            ("F", "E"), ("F", "C")]}
    T5_REF.update({
        "FMK_glas_K16_s0_j1": (0.754624, 0.707049), "FMK_glas_K16_s1_j1": (0.725936, 0.669626),
        "FMK_glas_K16_s2_j1": (0.675986, 0.650253),
        "FMSSLK_glas_K16_s0_j1": (0.723773, 0.696365), "FMSSLK_glas_K16_s1_j1": (0.727448, 0.686690),
        "FMSSLK_glas_K16_s2_j1": (0.720957, 0.694302),
        "PNK_pannuke_K16_s0_j1": (0.499072, 0.438443), "PNK_pannuke_K16_s1_j1": (0.547547, 0.486954),
        "PNK_pannuke_K16_s2_j1": (0.539903, 0.481096),
        "PNSSL_pannuke_K16_s0_j1": (0.499462, 0.435853), "PNSSL_pannuke_K16_s1_j1": (0.533260, 0.469826),
        "PNSSL_pannuke_K16_s2_j1": (0.533805, 0.476113),
        "FMK_consep_K16_s0_j1": (0.501580, 0.467610), "FMK_consep_K16_s1_j1": (0.473051, 0.427229),
        "FMK_consep_K16_s2_j1": (0.500409, 0.461342),
        "FMSSLK_consep_K16_s0_j1": (0.493517, 0.449775), "FMSSLK_consep_K16_s1_j1": (0.485537, 0.429529),
        "FMSSLK_consep_K16_s2_j1": (0.514048, 0.469099)})
PROBE_EPOCHS = int(os.environ.get("JEPA_PROBE_EPOCHS", "60"))    # the (A) recipe
T5_DIR = OUT / ("t6" if TIER == "6" else "t5")
T5_RESC = T5_DIR / "rescore"
T5_CSV = T5_DIR / "rescore_rows.csv"
T5_MISSING = set()

def t5_find(tag):
    own = SLIMS / f"{tag}.slim.pt"
    if own.exists():
        return str(own)
    hits = iglob(f"{tag}.slim.pt")
    return hits[0] if hits else None

def t5_build(path):
    """Rebuild a model from its slim alone: probe / HV head / JEPA predictor /
    decoder are read off the saved keys, so the slims of every runner load."""
    pay = torch.load(path, map_location="cpu", weights_only=False)
    sd = pay
    for k in ("slim", "model", "state_dict"):
        if isinstance(pay, dict) and isinstance(pay.get(k), dict):
            sd = pay[k]
            break
    sd = {k: v for k, v in sd.items() if not k.startswith("teacher.")}
    keys = list(sd)
    has = lambda pre: any(k.startswith(pre) for k in keys)
    if "sem.weight" in sd and not has("head."):
        m, kind = build("phikon", False, False), "probe"
    else:
        dec = ("cellvta" if has("head.inject") else "unet" if has("head.stem1")
               else "segformer" if has("head.fuse") else "unet")
        m, kind = build("bjepa_fm", has("hv_head."), has("jepa."), decoder=dec), dec
    _load_sd(m, sd, path)
    meta = pay if isinstance(pay, dict) else {}
    return m, {"fixed": bool(meta.get("fixed", True)), "kind": kind,
               "hv": has("hv_head."), "jepa": has("jepa.")}

@contextlib.contextmanager
def t5_capture(keep_pred=False):
    """seg_eval.evaluate_native calls M.object_f1(gt, pred_inst) once per image:
    record the detection flags (and the instance map) of exactly the scored maps."""
    rec, orig = [], M.object_f1
    def _hook(gt, pred, *a, **kw):
        rec.append((t5_det_flags(gt, pred), int(len(np.unique(gt)) - 1),
                    np.asarray(pred, np.int32).copy() if keep_pred else None))
        return orig(gt, pred, *a, **kw)
    M.object_f1 = _hook
    try:
        yield rec
    finally:
        M.object_f1 = orig

def t5_test_set(ds, tag):
    """Test images of the slim's own run (and the matching stain reference)."""
    if ds == "pannuke":
        if "_K16_" in tag:                       # co-training split
            prime_stain("pannuke", 0)
            return pannuke_semi_split()[2]
        k = int(t5_unit_rep(tag)[0][1:])
        prime_stain("pannuke", k)
        return rotation(k)[2]
    prime_stain(ds)
    return data(ds)[2]

def t5_rescore(tag, ds, setting):
    f = T5_RESC / f"{tag}.npz"
    if f.exists():
        return True
    if not order_ok(ds):
        T5_MISSING.add(f"{tag} (folder order differs from tiers 1-3)")
        return False
    path = t5_find(tag)
    if not path:
        print(f"[MCN] {tag}.slim.pt NOT ATTACHED -> left out", flush=True)
        T5_MISSING.add(tag)
        return False
    if not budget_ok(0.4 if (ds == "pannuke" and setting == "full") else 0.1, f"MCN {tag}"):
        return False
    t0 = time.time()
    m, info = t5_build(path)
    try:
        set_protocol(info["fixed"])
        te = t5_test_set(ds, tag)
        with t5_capture() as rec:
            tm = score_test(m, ds, te)
    finally:
        reset_defaults()
    assert len(rec) == len(te), (tag, len(rec), len(te))
    flags = [r[0] for r in rec]
    T5_RESC.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, aji=np.asarray(tm["_per_image"]["aji"], float),
                        bpq=np.asarray(tm["_per_image"]["bpq"], float),
                        flags=np.concatenate(flags).astype(np.uint8) if flags else np.zeros(0, np.uint8),
                        n_gt=np.asarray([r[1] for r in rec], np.int32))
    ra, rb = T5_REF.get(tag, (float("nan"), float("nan")))
    row = {"tag": tag, "dataset": ds, "setting": setting, "slim": path, **info,
           "n_test": len(te), "aji": float(tm["aji"]), "bpq": float(tm["bpq"]),
           "object_dice": float(tm["object_dice"]), "dice": float(tm["dice"]),
           "det_rate": float(np.concatenate(flags).mean()) if flags else float("nan"),
           "aji_stored": ra, "bpq_stored": rb,
           "reproduces_stored": bool(abs(tm["aji"] - ra) < 5e-3 and abs(tm["bpq"] - rb) < 5e-3),
           "minutes": (time.time() - t0) / 60}
    append_row(T5_CSV, row)
    print(f"[MCN] {tag}: aji={row['aji']:.4f} (stored {ra:.4f}) bpq={row['bpq']:.4f} "
          f"(stored {rb:.4f}) det={row['det_rate']:.4f} reproduces={row['reproduces_stored']}",
          flush=True)
    del m
    free()
    return True

def t5_load_recs():
    recs = {}
    for f in sorted(T5_RESC.glob("*.npz")) if T5_RESC.exists() else []:
        z = np.load(f)
        recs[f.stem] = {k: z[k] for k in ("aji", "bpq", "flags", "n_gt")}
    return recs

def t5_write_stats(ds, setting):
    recs = t5_load_recs()
    spec = T5_SPEC[(ds, setting)]
    if not any(t in recs for tags in spec.values() for t in tags):
        return None
    st = t5_stats(spec, T5_CONTRASTS[setting], recs)
    (T5_DIR / f"stats_{ds}_{setting}.json").write_text(json.dumps(st, indent=1, default=float))
    md = t5_markdown(f"{ds} / {'full labels' if setting == 'full' else 'K = 16 labels'}", st)
    (T5_DIR / f"stats_{ds}_{setting}.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return md

def job_MCN(sub=None):
    ds, setting = (sub or "").split("_")
    if not _need({"glas": HAVE_GLAS, "consep": HAVE_CONSEP, "pannuke": HAVE_PANNUKE}[ds], ds):
        return
    for L, tags in T5_SPEC[(ds, setting)].items():
        for t in tags:
            try:
                t5_rescore(t, ds, setting)
            except _StopForTime:
                raise
            except Exception as ex:              # one bad slim must not stop the rest
                print(f"[MCN] {t} FAILED: {ex}", flush=True)
                traceback.print_exc()
                T5_MISSING.add(f"{t} (failed: {ex})")
                reset_defaults()
                free()
    t5_write_stats(ds, setting)

def job_ST(_sub=None):
    mds = [md for (ds, st) in T5_SPEC if (md := t5_write_stats(ds, st))]
    if mds:
        (T5_DIR / f"STATS_T{TIER}.md").write_text("\n\n".join(mds), encoding="utf-8")

def job_A(sub=None):
    """(A) = frozen Phikon + 1x1-conv probe (60 epochs).  Trained
    only if its slim is not attached (GlaS / CoNSeP ship as tiny slims)."""
    ds = sub or "pannuke"
    tag = {"pannuke": "A_pannuke_f0", "glas": "A_glas_s0", "consep": "A_consep_s0"}[ds]
    hit = t5_find(f"{tag}_{RUN_VERSION}")
    if hit:
        print(f"[A] {ds}: attached {hit} -> no training", flush=True)
        return
    if not _need({"glas": HAVE_GLAS, "consep": HAVE_CONSEP, "pannuke": HAVE_PANNUKE}[ds], ds):
        return
    train_job(tag, ds, "probe", 0, PROBE_EPOCHS, "dice", enh=True, fixed=True,
              split=("fold", 0) if ds == "pannuke" else ("carve",), regime="probe",
              hv=False, est_h={"pannuke": 1.5, "glas": 0.6, "consep": 0.6}[ds])

# ---- tier 6: folder-order check -------------------------------------------------
# GlaS and CoNSeP samples come in FOLDER order (an unsorted rglob in seg_data), so a
# different copy of the same files changes the train / val split, the K-label subset,
# the Macenko reference (first training image) and tau_e.  Tiers 1-3 (every number
# in the main results) used one order; tier 4 and tier 5 used another for GlaS.  Reference:
# GT objects per test image in the reference order, and the tau_e those tiers found.
ORDER_REF = {
    "glas": {"tau": 1.2, "n_gt": [
        13, 1, 6, 8, 5, 12, 5, 6, 8, 17, 1, 9, 31, 3, 1, 1, 14, 11, 8, 19, 9, 20, 3, 22, 10,
        7, 7, 6, 10, 6, 8, 6, 6, 3, 5, 7, 9, 31, 9, 25, 19, 5, 4, 8, 5, 8, 8, 12, 4, 24, 7,
        5, 8, 2, 6, 14, 14, 22, 3, 28, 2, 3, 3, 18, 7, 3, 17, 7, 7, 9, 7, 5, 32, 11, 12, 9,
        3, 6, 5, 1],
        "n_gt_tier45": [
        9, 31, 4, 8, 8, 5, 6, 5, 7, 20, 32, 2, 5, 14, 7, 8, 11, 19, 3, 31, 28, 7, 3, 10, 5,
        9, 12, 8, 17, 18, 7, 1, 3, 5, 25, 6, 3, 22, 8, 6, 17, 7, 10, 8, 22, 12, 3, 12, 5,
        24, 14, 9, 8, 19, 9, 6, 13, 5, 11, 14, 3, 9, 1, 6, 8, 2, 7, 7, 3, 1, 1, 7, 6, 1, 4,
        6, 3, 5, 6, 9]},
    "consep": {"tau": 1.275, "n_gt": [865, 845, 1077, 428, 1359, 556, 245, 394, 418, 910,
                                      300, 241, 626, 513]},
}
_ORDER = {}
ORDER_BLOCKED = [0]      # jobs skipped because the GlaS / CoNSeP order is not the reference

def order_check(ds):
    """Compare the attached copy with the reference order (test GT counts + tau_e)."""
    tr, _, te = data(ds)
    n_gt = [int(len(np.unique(s.load()[1])) - 1) for s in te]
    ref = ORDER_REF[ds]
    order = ("reference (tiers 1-3)" if n_gt == ref["n_gt"] else
             "tier 4/5 copy" if n_gt == ref.get("n_gt_tier45") else "unknown")
    prime_stain(ds)                       # tau_e is calibrated after the stain prime
    tau = float(seg_data.calibrate_h_edge_tau(tr, target_pos=JEPA_TARGET_POS))
    ok = order.startswith("reference") and abs(tau - ref["tau"]) < 1e-6
    res = {"dataset": ds, "root": GLAS if ds == "glas" else CONSEP, "order": order,
           "tau_e": tau, "tau_e_ref": ref["tau"], "ok": ok,
           "n_gt_sha1": hashlib.sha1(json.dumps(n_gt).encode()).hexdigest()[:8],
           "first_train": Path(getattr(tr[0], "img_path", "?")).name,
           "first_test": Path(getattr(te[0], "img_path", "?")).name}
    if ok:                                # training jobs then reuse this tau_e
        cache = json.loads(TAU_JSON.read_text()) if TAU_JSON.exists() else {}
        if cache.get(f"{ds}_f0") != tau:
            cache[f"{ds}_f0"] = tau
            TAU_JSON.write_text(json.dumps(cache, indent=1))
    p = OUT / "order_check.json"
    allr = json.loads(p.read_text()) if p.exists() else {}
    allr[ds] = res
    p.write_text(json.dumps(allr, indent=1))
    return res

def order_ok(ds):
    """Tier 6 only: GlaS / CoNSeP jobs run only on a copy in the reference order."""
    if TIER != "6" or ds not in ORDER_REF:
        return True
    if ds not in _ORDER:
        try:
            _ORDER[ds] = order_check(ds)
        except Exception as ex:
            traceback.print_exc()
            _ORDER[ds] = {"ok": False, "order": f"check failed: {ex}"}
        r = _ORDER[ds]
        print(f"[order] {ds}: {json.dumps(r)}", flush=True)
        if not r["ok"] and PART == "1b" and str(r.get("order", "")).startswith("tier 4/5"):
            print("!" * 78 + f"\n[order] {ds.upper()} is in the tier 4/5 order (tau_e "
                  f"{r.get('tau_e')}), not the order of tiers 1-3.\nPart 1B RUNS ANYWAY on "
                  "this order (the GlaS order cannot be chosen on Kaggle).  The rows are "
                  "marked glas_order = 'tier 4/5 copy';\ntheir per-image arrays are in that "
                  "order and need the permutation file to be paired with the reference rows.\n"
                  "tau_e is the cached study value (1.2).\n" + "!" * 78, flush=True)
            # a half-trained GlaS checkpoint of an earlier session was trained on the reference
            # order (other train / val split): never resume it on this order, retrain it
            try:
                for _f in (STATE / "stage2").glob("*_glas_*.ckpt"):
                    _f.unlink()
                    print(f"[order] removed {_f.name} (trained on another GlaS order)", flush=True)
            except Exception:
                pass
        elif not r["ok"]:
            print("!" * 78 + f"\n[order] {ds.upper()} IS NOT IN THE ORDER OF TIERS 1-3 "
                  f"({r['order']}, tau_e {r.get('tau_e')}).\nEvery {ds} job of tier 6 is "
                  "SKIPPED.  The order comes from the Kaggle machine, not from the dataset: "
                  "start a new session\nand run again.  Override (not recommended): "
                  "secret JEPA_ORDER_ANY = 1.\n" + "!" * 78, flush=True)
    if os.environ.get("JEPA_ORDER_ANY") == "1":
        return True
    if PART == "1b" and str(_ORDER[ds].get("order", "")).startswith("tier 4/5"):
        return True
    if not _ORDER[ds]["ok"]:
        ORDER_BLOCKED[0] += 1
    return bool(_ORDER[ds]["ok"])

def job_GORD(_sub=None):
    _b = ORDER_BLOCKED[0]
    for ds, have in (("glas", HAVE_GLAS), ("consep", HAVE_CONSEP)):
        if _need(have, ds):
            order_ok(ds)
    ORDER_BLOCKED[0] = _b          # the check itself is not a skipped job

def job_TT(_sub=None):
    """TTA ablation with the matched (B): GlaS, 3 seeds, the same slims scored with
    D4 TTA and without (the nuclei distance-map read-out never uses TTA)."""
    if not (_need(HAVE_GLAS, "GlaS") and order_ok("glas")):
        return
    p = T5_DIR / "tta_off_rows.csv"
    T5_DIR.mkdir(parents=True, exist_ok=True)
    done = set(load_rows(p)["tag"]) if p.exists() else set()
    for s in SEEDS:
        tag = f"FM0_glas_s{s}_j1"
        path = t5_find(tag)
        if tag in done or not path or not budget_ok(0.2, f"TT {tag}"):
            if not path:
                print(f"[TT] {tag}.slim.pt NOT ATTACHED", flush=True)
            continue
        m, info = t5_build(path)
        try:
            set_protocol(info["fixed"])
            prime_stain("glas")
            te = data("glas")[2]
            on = score_test(m, "glas", te, tta="full")
            off = score_test(m, "glas", te, tta="none")
        finally:
            reset_defaults()
        append_row(p, {"tag": tag, "seed": s, "aji_tta": on["aji"], "bpq_tta": on["bpq"],
                       "aji_no_tta": off["aji"], "bpq_no_tta": off["bpq"],
                       "aji_stored": T5_REF[tag][0], "bpq_stored": T5_REF[tag][1],
                       "per_image_aji_tta": json.dumps([float(x) for x in on["_per_image"]["aji"]]),
                       "per_image_aji_no_tta": json.dumps([float(x) for x in off["_per_image"]["aji"]]),
                       "per_image_bpq_tta": json.dumps([float(x) for x in on["_per_image"]["bpq"]]),
                       "per_image_bpq_no_tta": json.dumps([float(x) for x in off["_per_image"]["bpq"]])})
        print(f"[TT] {tag}: TTA {on['aji']:.4f}/{on['bpq']:.4f} (stored {T5_REF[tag][0]:.4f}) "
              f"no TTA {off['aji']:.4f}/{off['bpq']:.4f}", flush=True)
        del m
        free()

_ABL_KINDS = ("r4", "r16", "nostain", "enhoff")
def _slim_rank(path):
    """Adapter rank read back from a slim (smallest side of the first 2-D adapter matrix)."""
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd.get("slim", sd)
    for k, v in sd.items():
        if k.startswith("encoder.") and ("lora" in k.lower() or "dora" in k.lower()) \
                and getattr(v, "ndim", 0) == 2:
            return int(min(v.shape))
    return None

def _abl(ds_, kind, tag=None):
    """One-factor ablations of (B), seed 0 / fold 0, the full-label recipe of
    the full-label table (image-level nuclei pipeline, enhanced loss and TTA where they apply).
    The matched baseline (rank 8, stain jitter on, enhanced loss on) is the stored
    FM0_glas_s0 / T3_consep_b_fixed_s0 / T4_pannuke_b_fixed_f0 row."""
    if not _need({"glas": HAVE_GLAS, "consep": HAVE_CONSEP, "pannuke": HAVE_PANNUKE}[ds_], ds_):
        return
    unit = "f0" if ds_ == "pannuke" else "s0"
    tag = tag or f"ABL_{ds_}_{kind}_{unit}"
    old_stain = scfg.stain_aug_mode
    try:
        if kind in ("r4", "r16"):
            cfg.lora_rank = int(kind[1:])           # alpha stays 16, as in the CoNSeP sweep
        if kind == "nostain":
            scfg.stain_aug_mode = "none"            # Macenko normalisation only
        kw = dict(enh=(kind != "enhoff"), fixed=True)
        if ds_ == "pannuke":
            row = train_job(tag, "pannuke", "fm0", 0, PANNUKE_EPOCHS, "aji_full",
                            split=("fold", 0), est_h=est("pannuke", False), **kw)
        elif ds_ == "consep":
            row = train_job(tag, "consep", "fm0", 0, CONSEP_EPOCHS, "aji_full",
                            split=("carve",), est_h=est("consep", False), **kw)
        else:
            row = train_job(tag, "glas", "fm0", 0, GLAS_EPOCHS, "object_dice",
                            split=("carve",), est_h=est("glas", False), **kw)
    finally:
        scfg.stain_aug_mode = old_stain
        reset_defaults()
    slim = SLIMS / f"{tag}_{RUN_VERSION}.slim.pt"
    if row is not None and slim.exists():
        p = OUT / "abl_meta.json"
        meta = json.loads(p.read_text()) if p.exists() else {}
        meta[tag] = {"adapter_rank": _slim_rank(slim), "stain_aug": "none" if kind == "nostain"
                     else old_stain, "enhanced_loss": kind != "enhoff"}
        p.write_text(json.dumps(meta, indent=1))
        print(f"[ABL] {tag}: {json.dumps(meta[tag])}", flush=True)

def job_ABL(sub=None):
    for ds_ in (sub.split("+") if sub else ("glas", "consep", "pannuke")):
        for kind in _ABL_KINDS:
            _abl(ds_, kind)

# ---- FullGrad (ported unchanged from kaggle_qual_figures.py) -------------------
def _t5_semlogits(m):
    import torch.nn as nn
    class SemLogits(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, x):
            out = self.m(x)
            return out[0] if isinstance(out, (tuple, list)) else out
    return SemLogits(m)

@contextlib.contextmanager
def _t5_hide_offpath_biases(model):
    """FullGrad asserts one gradient per biased Conv/BN layer; the boundary, HV and
    probe-bnd heads are off the semantic path -> their biases are hidden."""
    import torch.nn as nn
    saved = []
    for attr in ("bnd", "boundary", "hv_head"):
        root = getattr(model, attr, None)
        if not isinstance(root, nn.Module):
            continue
        for mm in root.modules():
            if isinstance(mm, (nn.Conv2d, nn.BatchNorm2d)) and mm.bias is not None:
                saved.append((mm, mm.bias))
                mm.bias = None
    try:
        yield len(saved)
    finally:
        for mm, b in saved:
            mm.bias = b

def _t5_cam_candidates(model):
    import torch.nn as nn
    out = []
    head = getattr(model, "head", None)
    if isinstance(head, nn.Module):
        out += [c for n, c in head.named_modules()
                if isinstance(c, nn.Conv2d) and not n.endswith("sem")][::-1]
        out += [c for n, c in head.named_modules()
                if isinstance(c, nn.Conv2d) and n.endswith("sem")]
    for name in ("teacher", "encoder"):
        sub = getattr(model, name, None)
        if isinstance(sub, nn.Module):
            out += [c for c in sub.modules() if isinstance(c, nn.Conv2d)][::-1]
    out += [c for c in model.modules() if isinstance(c, nn.Conv2d)]
    seen, uniq = set(), []
    for c in out:
        if id(c) not in seen:
            seen.add(id(c)); uniq.append(c)
    return uniq

def t5_fullgrad(model, tile_u8, target_mask):
    """One 224 x 224 attribution map in [0, 1] and the method that produced it.
    (A)'s frozen Phikon runs under no_grad, so (A) falls back to Grad-CAM on its
    probe conv, exactly as in the previous figures."""
    from pytorch_grad_cam import FullGrad, GradCAM
    from pytorch_grad_cam.utils.model_targets import SemanticSegmentationTarget
    x = BD.to_student_tensor(tile_u8).unsqueeze(0).to(DEVICE)
    wrapped = _t5_semlogits(model).eval()
    tgt = [SemanticSegmentationTarget(0, target_mask.astype(np.float32))]
    g, method = None, None
    try:
        with _t5_hide_offpath_biases(model) as n_hidden:
            with FullGrad(model=wrapped, target_layers=[]) as cam:
                g = cam(input_tensor=x, targets=tgt)[0]
        method = f"fullgrad(-{n_hidden} off-path bias layers)"
    except Exception as ex:
        print(f"    FullGrad failed ({type(ex).__name__}: {ex}); Grad-CAM fallback", flush=True)
        last = ex
        for layer in _t5_cam_candidates(model):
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

def t5_fig_models(ds):
    """A-D at full labels (seed 0 / fold 0); E, F at K = 16 (seed 0), where they
    exist; 'B16' = (B) at K = 16 (extra cells only, for a matched comparison)."""
    def first(tags):
        return next((t for t in tags if t5_unit_rep(t) in (("f0", 0), ("all", 0))), tags[0])
    full, k16 = T5_SPEC[(ds, "full")], T5_SPEC[(ds, "k16")]
    out = {L: first(full[L]) for L in "ABCD"}
    out.update({L: first(k16[L]) for L in "EF"})
    out["B16"] = first(k16["B"])
    return out

def job_QUAL(sub=None):
    from PIL import Image
    ds = sub
    if not _need({"glas": HAVE_GLAS, "consep": HAVE_CONSEP, "pannuke": HAVE_PANNUKE}[ds], ds):
        return
    qd = T5_DIR / "qual" / ds
    man_p = qd / f"manifest_{ds}.json"
    if man_p.exists() and json.loads(man_p.read_text()).get("complete"):
        print(f"[QUAL] {ds} done -> skip", flush=True)
        return
    if not budget_ok(0.4, f"QUAL {ds}"):
        return
    (qd / "cells").mkdir(parents=True, exist_ok=True)
    # the figure runs PanNuke with PANNUKE_MAX_TRAIN=500 / MAX_TEST=400: fold 3
    # capped to 500 (seed 0) at load, then to 400 (seed 2) -> the same test list
    te = _cap(_cap(rotation(0)[2], 500, 0), 400, 2) if ds == "pannuke" else data(ds)[2]
    idx, n_exp = T5_FIG[ds]
    n_of = lambda s: int(len(np.unique(s.load()[1])) - 1)
    if not (idx < len(te) and n_of(te[idx]) == n_exp):
        hits = [i for i, s in enumerate(te) if n_of(s) == n_exp]
        print(f"[QUAL] {ds}: test #{idx} does not have {n_exp} objects -> using "
              f"#{hits[0] if hits else idx}", flush=True)
        idx = hits[0] if hits else min(idx, len(te) - 1)
    sample = te[idx]
    prime_stain(ds, 0)                # every figure model of ds shares this reference
    item = seg_data.FullImageDataset([sample])[0]
    norm = item["img_u8"].numpy().astype(np.uint8)
    gt = item["inst"].numpy().astype(np.int32)
    raw = seg_data._pad_to_min(sample.load()[0], scfg.tile)
    assert raw.shape[:2] == gt.shape, (raw.shape, gt.shape)
    cy, cx, cs = t5_densest(gt, T5_CAM_TILE)
    csl = (slice(cy, cy + cs), slice(cx, cx + cs))
    insts, ajis, cams, how, tags, missing = {}, {}, {}, {}, t5_fig_models(ds), []
    for L, tag in tags.items():
        path = t5_find(tag)
        if not path:
            print(f"[QUAL] {ds} ({L}) {tag}.slim.pt NOT ATTACHED -> column left out", flush=True)
            missing.append(tag)
            continue
        m, info = t5_build(path)
        try:
            set_protocol(info["fixed"])
            with t5_capture(keep_pred=True) as rec:
                tm = score_test(m, ds, [sample])
            insts[L], ajis[L] = rec[0][2], float(tm["aji"])
            if int(gt[csl].max()) > 0:
                try:
                    cams[L], how[L] = t5_fullgrad(m, np.ascontiguousarray(norm[csl]),
                                                  gt[csl] > 0)
                except Exception as ex:          # the panel must not be lost to one CAM
                    print(f"[QUAL] {ds} ({L}) CAM FAILED: {ex}", flush=True)
                    traceback.print_exc()
            print(f"[QUAL] {ds} ({L}) {tag}: AJI={ajis[L]:.4f} n_pred={len(np.unique(insts[L])) - 1} "
                  f"cam={how.get(L)}", flush=True)
        finally:
            reset_defaults()
        del m
        free()
    letters = [L for L in T5_LETTERS if L in insts]
    sub_t = lambda L: f"AJI {ajis[L]:.3f}" + (" | K=16" if L in ("E", "F", "B16") else "")
    titles = {"image": ("Original Image", f"test #{idx}"),
              "gt": ("Ground Truth", f"n = {int(len(np.unique(gt)) - 1)}"),
              "bnd": ("GT Boundary", "annotated contours")}
    titles.update({L: (f"({L[0]}) {T5_NAMES[L]}", sub_t(L)) for L in insts})
    cells, views = t5_panel_cells(raw, gt, insts, ds)
    cols = ["image", "gt", "bnd"] + letters
    t5_grid(["top", "zoom"], cols, cells).save(qd / f"panel_{ds}.png")
    t5_grid(["top", "zoom"], cols, cells, titles).save(qd / f"panel_{ds}_titled.png")
    for (r, c), a in cells.items():
        Image.fromarray(a).save(qd / "cells" / f"panel_{r}_{c}.png")
    if cams:
        cl = [L for L in letters if L in cams]
        ccells, cviews = t5_cam_cells(raw[csl], gt[csl], cams)
        ct = {"image": ("Original Image", f"{cs} px tile"), "gt": ("Ground Truth", ""),
              **{L: (f"({L[0]}) {T5_NAMES[L]}", "K=16" if L in ("E", "F", "B16") else "")
                 for L in cams}}
        for rows, nm in ((["top"], "1row"), (["top", "zoom"], "2row")):
            t5_grid(rows, ["image", "gt"] + cl, ccells).save(qd / f"fullgrad_{ds}_{nm}.png")
            t5_grid(rows, ["image", "gt"] + cl, ccells, ct).save(
                qd / f"fullgrad_{ds}_{nm}_titled.png")
        for (r, c), a in ccells.items():
            Image.fromarray(a).save(qd / "cells" / f"fullgrad_{r}_{c}.png")
    np.savez_compressed(qd / f"arrays_{ds}.npz", raw=raw, norm=norm, gt=gt,
                        **{f"inst_{L}": v for L, v in insts.items()},
                        **{f"cam_{L}": v for L, v in cams.items()})
    man = {"dataset": ds, "test_index": idx, "n_gt": int(len(np.unique(gt)) - 1),
           "tags": tags, "aji": ajis, "cam_method": how, "views": views,
           "cam_tile": [cy, cx, cs], "cell_px": T5_S, "gap_px": T5_GAP,
           "missing": missing, "complete": all(L in insts for L in T5_LETTERS),
           "note": "A-D full labels (seed 0 / fold 0); E, F and B16 at K=16 (seed 0)"}
    man_p.write_text(json.dumps(man, indent=1))
    print(f"[QUAL] {ds}: wrote {qd}", flush=True)

# ---- tier 7: additional runs --------------------------
# The GlaS folder order cannot be chosen on Kaggle (unsorted rglob).  Tier 7 therefore
# never blocks on it: every GlaS job that is PAIRED (ablation vs its baseline, mu = 0
# vs mu = 0.3) carries the order of its session in the tag, so a pair is always trained
# on one order, one train / val split, one stain reference and one tau_e.  A later
# session on another order trains the missing partner again instead of mixing orders.
def _ocode(ds):
    """Short code of this session's folder order: o1 = reference order (tiers 1-3), o2 = tier 4/5
    copy, x<sha> = another order.  Also refreshes the tau_e cache for that order."""
    if ds not in ORDER_REF:
        return "o0"
    if ds not in _ORDER:
        try:
            _ORDER[ds] = order_check(ds)
        except Exception as ex:
            traceback.print_exc()
            _ORDER[ds] = {"ok": False, "order": f"check failed: {ex}"}
        print(f"[order] {ds}: {json.dumps(_ORDER[ds])}", flush=True)
        r = _ORDER[ds]
        if "tau_e" in r:                  # tau_e of THIS order (training reads the cache)
            cache = json.loads(TAU_JSON.read_text()) if TAU_JSON.exists() else {}
            cache[f"{ds}_f0"] = float(r["tau_e"])
            TAU_JSON.write_text(json.dumps(cache, indent=1))
    o = str(_ORDER[ds].get("order", ""))
    if o.startswith("reference"):
        return "o1"
    if o.startswith("tier 4/5"):
        return "o2"
    return "x" + str(_ORDER[ds].get("n_gt_sha1", "unknown"))

def job_GORD7(_sub=None):
    for ds, have in (("glas", HAVE_GLAS), ("consep", HAVE_CONSEP)):
        if _need(have, ds):
            print(f"[GORD7] {ds}: order code {_ocode(ds)}", flush=True)

def job_GABL(sub=None):
    """ablation table, GlaS column: (B) seed 0 baseline + rank 4 / 16, stain jitter off,
    enhanced loss off, all in this session's folder order (tag ..._<order>_s0)."""
    if not _need(HAVE_GLAS, "GlaS"):
        return
    oc = _ocode("glas")
    for kind in (sub.split("+") if sub else ("base",) + _ABL_KINDS):
        _abl("glas", kind, tag=f"T7ABL_glas_{kind}_{oc}_s0")

def job_GMU0(sub=None):
    """ablation table, GlaS mu = 0: per seed, (C) with mu = 0.3 and (C) with mu = 0, both in
    this session's folder order.  The cell is the mean of the per-seed differences."""
    if not _need(HAVE_GLAS, "GlaS"):
        return
    oc = _ocode("glas")
    for s in _subset(sub, SEEDS):
        for tagp, mu in (("T7C", None), ("T7MU0", 0.0)):
            train_job(f"{tagp}_glas_{oc}_s{s}", "glas", "fm", s, GLAS_EPOCHS, "object_dice",
                      enh=True, fixed=True, split=("carve",), est_h=est("glas", True),
                      jepa_mu=mu)

_SWF_EST = {"glas": 0.5, "consep": 0.5, "pannuke": 1.8}
SWF_ENC_LR = float(os.environ.get("JEPA_SWF_ENC_LR", "1e-4"))   # encoder lr, both 22M arms
def job_SWF(sub=None):
    """scale-study table with the encoder really trained: 22M ViT from random weights
    ('scratch') and from the BA-JEPA student weights ('student'), regime 'full' (encoder
    UNFROZEN, SegFormer head).  Everything else is the recipe of (A): 60 epochs, Dice
    selection, enhanced loss, image-level pipeline, no distance head, seed 0 / fold 0."""
    for ds in (sub.split("+") if sub else ("glas", "consep", "pannuke")):
        if not _need({"glas": HAVE_GLAS, "consep": HAVE_CONSEP, "pannuke": HAVE_PANNUKE}[ds], ds):
            continue
        if ds in ORDER_REF:
            _ocode(ds)                    # records glas_order in the rows
        unit = "f0" if ds == "pannuke" else "s0"
        for arm in ("scratch", "student"):
            # the engine's 2e-5 is meant for fine-tuning a pretrained encoder; a random
            # 22M ViT needs more.  The SAME rate for both arms keeps the pair fair.  Set
            # before EVERY call: train_job ends with reset_defaults() (back to 2e-5).
            scfg.full_enc_lr = SWF_ENC_LR
            train_job(f"T7SWF_{arm}_{ds}_{unit}", ds, arm, 0, PROBE_EPOCHS, "dice",
                      enh=True, fixed=True,
                      split=("fold", 0) if ds == "pannuke" else ("carve",),
                      decoder="segformer", hv=False, regime="full", est_h=_SWF_EST[ds])
        reset_defaults()

def job_AX(sub=None):
    """(A) frozen-Phikon probe on the protocol of the full-label runs: GlaS / CoNSeP seeds 0-2,
    PanNuke folds 1-2 (fold 0 = the tier 5 retrain A_pannuke_f0)."""
    for ds in (sub.split("+") if sub else ("glas", "consep", "pannuke")):
        if not _need({"glas": HAVE_GLAS, "consep": HAVE_CONSEP, "pannuke": HAVE_PANNUKE}[ds], ds):
            continue
        if ds in ORDER_REF:
            _ocode(ds)
        units = [("f", k, ("fold", k)) for k in (1, 2)] if ds == "pannuke" else \
                [("s", s, ("carve",)) for s in SEEDS]
        for u, n, split in units:
            train_job(f"T7A_{ds}_{u}{n}", ds, "probe", 0 if u == "f" else n, PROBE_EPOCHS,
                      "dice", enh=True, fixed=True, split=split, regime="probe", hv=False,
                      est_h={"pannuke": 1.5, "glas": 0.6, "consep": 0.6}[ds])

# efficiency table rows: (name, method, regime, hv, jepa, mean-teacher)
_EFF7_ROWS = (("A", "phikon", "probe", False, False, False),
              ("B", "bjepa_fm", "dora", False, False, False),
              ("B + distance head", "bjepa_fm", "dora", True, False, False),
              ("C, in training", "bjepa_fm", "dora", False, True, False),
              ("E, in training", "bjepa_fm", "dora", False, False, True),
              ("F, in training", "bjepa_fm", "dora", False, True, True),
              ("LoRA", "bjepa_fm", "lora", False, False, False),
              ("Full fine-tuning", "bjepa_fm", "full", False, False, False))

def job_EFF7(_sub=None):
    """efficiency table, every row by ONE procedure on one GPU: parameters, forward MACs
    (224 x 224), latency and peak memory at batch 1 (deployed model, eval, AMP), and the
    peak memory of one training epoch on 3 images at batch 8 (E, F: + 3 unlabelled
    images through the Mean-Teacher trainer).  (D) is the network of (B) with other
    adapter weights and is not measured separately.  Resumes row by row."""
    if not _need(HAVE_GLAS or HAVE_CONSEP, "GlaS or CoNSeP"):
        return
    p = OUT / "efficiency_t7.json"
    res = json.loads(p.read_text()) if p.exists() else {}
    from torch.utils.flop_counter import FlopCounterMode
    from bjepa.runtime import amp_autocast
    ds_ = "glas" if HAVE_GLAS else "consep"
    prime_stain(ds_)
    pool = data(ds_)[0]
    lab_s, ul_s = pool[:3], pool[3:6]
    for name, method, regime, hv, jepa, mt in _EFF7_ROWS:
        if name in res and "error" not in res[name]:
            continue
        if not budget_ok(0.15, f"EFF7 {name}"):
            break
        r = {"method": method, "regime": regime, "distance_head": hv, "jepa": jepa,
             "mean_teacher": mt, "dataset": ds_,
             "gpu": torch.cuda.get_device_name(0) if HAVE_GPU else None}
        m = None
        try:
            scfg.jepa_lambda = JEPA_LAMBDA if jepa else 0.0
            m = build(method, hv, jepa, regime=regime)
            allp = sum(q.numel() for q in m.parameters())
            trn = sum(q.numel() for q in m.parameters() if q.requires_grad)
            pred = sum(q.numel() for n_, q in m.named_parameters() if n_.startswith("jepa."))
            r.update({"total_M_deployed": (allp - pred) / 1e6,
                      "trainable_M_deployed": (trn - pred) / 1e6,
                      "trainable_pct_deployed": 100.0 * (trn - pred) / max(1, allp - pred),
                      "predictor_M": pred / 1e6,
                      "total_M_training": (allp * (2 if mt else 1)) / 1e6,
                      "trainable_M_training": trn / 1e6})
            # -- training: one epoch, 3 labelled images (+3 unlabelled), batch 8
            tau = 1.2 if jepa else None
            ld = phase2_bench._loader(seg_data.TiledSegDataset(
                lab_s, train=True, seed=0, with_hv=hv, with_jepa=jepa, jepa_tau=tau),
                scfg.ft_batch, True)
            val = phase2_bench._loader(seg_data.TiledSegDataset(lab_s[:1], train=False), 8, False)
            if HAVE_GPU:
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            if mt:
                uld = phase2_bench._loader(seg_data.TiledSegDataset(
                    ul_s, train=True, seed=1, with_hv=False, with_jepa=jepa, jepa_tau=tau),
                    scfg.ft_batch, True)
                semi_cotrain.train_semi(m, ld, uld, val, regime=regime, kind=scfg.kind(ds_),
                                        epochs=1, lambda_cons=MT_LAMBDA_CONS, ema_decay=0.99,
                                        noise_std=0.1, select_metric="dice",
                                        verbose_tag=f"EFF7_{name}")
            else:
                phase2_bench._train(m, ld, val, regime=regime, kind=scfg.kind(ds_),
                                    dataset=ds_, epochs=1, select_metric="dice",
                                    verbose_tag=f"EFF7_{name}")
            if HAVE_GPU:
                torch.cuda.synchronize()
                r["peak_gb_training_bs8"] = torch.cuda.max_memory_allocated() / 2 ** 30
            r["sec_one_epoch_3imgs"] = time.time() - t0
            r["train_batch"] = scfg.ft_batch
            # -- inference: deployed model, batch 1 (the predictor is never called)
            m.eval()
            x = torch.randn(1, 3, 224, 224, device=DEVICE)
            fwd = (lambda t, _m=m: _m(t, return_hv=True)) if hv else m
            with torch.no_grad():
                fc = FlopCounterMode(display=False)
                with fc:
                    fwd(x)
                r["GMACs_fwd"] = fc.get_total_flops() / 2e9
                if HAVE_GPU:
                    for _ in range(10):
                        with amp_autocast():
                            fwd(x)
                    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
                    t0 = time.time()
                    for _ in range(50):
                        with amp_autocast():
                            fwd(x)
                    torch.cuda.synchronize()
                    r["latency_ms_bs1"] = 1000 * (time.time() - t0) / 50
                    r["peak_gb_inference_bs1"] = torch.cuda.max_memory_allocated() / 2 ** 30
        except torch.cuda.OutOfMemoryError as ex:
            r["error"] = f"out of memory at batch {scfg.ft_batch}: {ex}"
        except Exception as ex:
            traceback.print_exc()
            r["error"] = str(ex)
        finally:
            reset_defaults()
            m = fwd = None
            free()
        res[name] = r
        p.write_text(json.dumps(res, indent=1))
        print(f"[EFF7] {name}: {json.dumps(r)}", flush=True)

# ---- tier 7: remaining cells ---------------------------
# H1X   tuning table H1: post-processing grid on the STORED (B) slims of the full-label runs (no
#       training), two-fold cross-fitting on the test images: the setting is chosen on
#       one half and scored on the other.  The default setting must reproduce the full-label table.
# PEFTG adaptation-strategy table GlaS row: LoRA and full fine-tuning of (B), seeds 0-2.  DoRA = the
#       stored FM0_glas runs of the full-label runs, so the job is gated on the reference GlaS order.
# SNS   sensitivity table: (C) seed 0 / fold 0 with rho+ 10 / 40 %, tau_o 0.05 / 0.20 and
#       final masking ratio 0.6 / 0.9, each against (C) at its defaults.
# ETA   sensitivity table: (E) at K = 16, seed 0, teacher decay eta 0.95 / 0.999 against
#       eta = 0.99, every arm trained in the same session.
H1X_GRID = {"gland": {"bnd_thr": (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65),
                      "min_size": (50, 100, 150, 200, 300)},
            "nuclei": {"marker_thr": (0.35, 0.40, 0.45, 0.48, 0.50, 0.55),
                       "min_size": (5, 10, 15, 20, 30)}}
H1X_SLIMS = {"glas": [f"FM0_glas_s{s}_j1" for s in range(3)],
             "consep": [f"T3_consep_b_fixed_s{s}_r1" for s in range(3)],
             "pannuke": [f"T4_pannuke_b_fixed_f{k}_r1" for k in range(3)]}
H1X_DIR = OUT / "h1x"

def h1x_combos(kind):
    g = H1X_GRID[kind]
    a, b = list(g)
    return [(x, y) for x in g[a] for y in g[b]]

def h1x_default(kind, pp):
    return ((float(pp["bnd_thr"]), int(pp["min_size"])) if kind == "gland" else
            (float(_DEFAULTS["scfg"]["hv_marker_thr"]), int(_DEFAULTS["scfg"]["hv_min_size"])))

def h1x_crossfit(units, combos, d, crit="mean", seed=0):
    """units: list of {'aji': (n_img, n_combo), 'bpq': (n_img, n_combo)} arrays, one per
    seed / fold.  Each unit gets a random half split of its test images from the same
    RandomState(seed), so GlaS / CoNSeP seeds (same test images) share one split.  The
    setting used on one half is the best mean, over units and the OTHER half's images,
    of the criterion 'aji', 'bpq' or 'mean' = (AJI + bPQ) / 2.  Returns the per-unit
    means before (default combo d) and after cross-fitting, and the chosen settings."""
    score = lambda u: (u["aji"] + u["bpq"]) / 2 if crit == "mean" else u[crit]
    halves = []
    for u in units:
        n = u["aji"].shape[0]
        h = np.zeros(n, int)
        h[np.random.RandomState(seed).permutation(n)[n // 2:]] = 1
        halves.append(h)
    pick = {}
    for h_eval in (0, 1):
        sel = np.mean([score(u)[hv != h_eval].mean(0) for u, hv in zip(units, halves)], 0)
        pick[h_eval] = int(np.argmax(sel))
    out = {"before": {}, "after": {}, "oracle": {}}
    best = int(np.argmax(np.mean([score(u).mean(0) for u in units], 0)))
    for m in ("aji", "bpq"):
        out["before"][m] = float(np.mean([u[m][:, d].mean() for u in units]))
        out["after"][m] = float(np.mean([u[m][np.arange(len(hv)), [pick[h] for h in hv]].mean()
                                         for u, hv in zip(units, halves)]))
        out["oracle"][m] = float(np.mean([u[m][:, best].mean() for u in units]))
    out["setting_half0"], out["setting_half1"] = combos[pick[0]], combos[pick[1]]
    out["setting_oracle"] = combos[best]
    out["crit"] = crit
    return out

def _h1x_slim(ds, tag):
    """Per-image AJI / bPQ of one stored slim for every grid setting (resumable)."""
    oc = _ocode(ds) if ds in ORDER_REF else "o1"
    f = H1X_DIR / (f"{tag}.npz" if oc == "o1" else f"{tag}_{oc}.npz")   # never mix orders
    if f.exists():
        z = np.load(f)
        return {"aji": z["aji"], "bpq": z["bpq"]}
    path = t5_find(tag)
    if not path:
        print(f"[H1X] {tag}.slim.pt NOT ATTACHED (dataset tier5-upload)", flush=True)
        return None
    if not budget_ok(1.2 if ds == "pannuke" else 0.4, f"H1X {tag}"):
        return None
    from bjepa.hv import hv_to_instances
    from bjepa.postprocess import to_instances
    t0 = time.time()
    m, info = t5_build(path)
    try:
        set_protocol(info["fixed"])
        te = t5_test_set(ds, tag)
        kind = scfg.kind(ds)
        pp = scfg.post_params(ds)
        pp.pop("fill_hole_max", 0)
        pp.pop("speck_min", 0)
        combos = h1x_combos(kind)
        use_hv = getattr(m, "hv_head", None) is not None
        assert use_hv == (kind == "nuclei"), (tag, use_hv, kind)
        window = seg_eval._make_window(scfg.tile)
        ops = scfg.tta_ops()
        ld = phase2_bench._loader(seg_data.FullImageDataset(te), 1, False)
        A = np.zeros((len(te), len(combos)))
        B = np.zeros_like(A)
        m.eval()
        with torch.no_grad():
            for i, batch in enumerate(ld):
                u8 = batch["img_u8"][0].numpy().astype(np.uint8)
                gt = batch["inst"][0].numpy().astype(np.int32)
                if use_hv:          # exactly the read-out of seg_eval.evaluate_native
                    sem, _b, hv = seg_eval._predict_single(m, u8, window, want_hv=True)
                    hv = np.transpose(hv, (2, 0, 1))
                else:
                    sem, bnd = seg_eval._predict_full(m, u8, ops, window)
                for j, (x, y) in enumerate(combos):
                    if use_hv:
                        inst = hv_to_instances(sem, hv, sem_thr=pp["sem_thr"], min_size=int(y),
                                               grad_ksize=scfg.hv_grad_ksize, marker_thr=float(x))
                    else:
                        q = dict(pp)
                        q["bnd_thr"], q["min_size"] = float(x), int(y)
                        inst = to_instances(sem, bnd, **q)
                    A[i, j] = M.get_fast_aji(gt, inst)
                    B[i, j] = M.get_fast_pq(gt, inst)["pq"]
    finally:
        reset_defaults()
    d = combos.index(h1x_default(kind, scfg.post_params(ds)))
    ra, rb = T5_REF.get(tag, (float("nan"), float("nan")))
    print(f"[H1X] {tag}: default AJI {A[:, d].mean():.4f} (stored {ra:.4f}) bPQ "
          f"{B[:, d].mean():.4f} (stored {rb:.4f}), {(time.time() - t0) / 60:.1f} min", flush=True)
    H1X_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, aji=A, bpq=B)
    del m
    free()
    return {"aji": A, "bpq": B}

def job_H1X(sub=None):
    for ds in (sub.split("+") if sub else ("glas", "consep", "pannuke")):
        if not _need({"glas": HAVE_GLAS, "consep": HAVE_CONSEP, "pannuke": HAVE_PANNUKE}[ds], ds):
            continue
        oc = _ocode(ds) if ds in ORDER_REF else "o1"
        if ds == "consep" and oc != "o1":
            print("!" * 78 + f"\n[H1X] {ds}: folder order is not the reference ({oc}); "
                  "skipped.  Run this part again in a new session.\n" + "!" * 78, flush=True)
            ORDER_BLOCKED[0] += 1
            continue
        if ds == "glas" and oc != "o1":
            # GlaS is scored in whatever order this session has; the result is stored under
            # its own name (h1x_glas_<order>.json) and the 'stored' check below shows how
            # far the default setting is from the full-label table
            print(f"[H1X] glas: order {oc} (not the reference); scoring anyway, "
                  f"saved as h1x_glas_{oc}.json", flush=True)
        units = []
        for tag in H1X_SLIMS[ds]:
            u = _h1x_slim(ds, tag)
            if u is not None:
                units.append((tag, u))
        if len(units) < len(H1X_SLIMS[ds]):
            continue
        kind = scfg.kind(ds)
        combos = h1x_combos(kind)
        d = combos.index(h1x_default(kind, scfg.post_params(ds)))
        res = {"dataset": ds, "order": oc, "grid": H1X_GRID[kind], "default": combos[d],
               "slims": [t for t, _ in units],
               "stored": {t: T5_REF.get(t) for t, _ in units},
               "default_per_slim": {t: (float(u["aji"][:, d].mean()), float(u["bpq"][:, d].mean()))
                                    for t, u in units}}
        for crit in ("mean", "aji", "bpq"):
            res[crit] = h1x_crossfit([u for _, u in units], combos, d, crit=crit)
        (OUT / (f"h1x_{ds}.json" if oc == "o1" else f"h1x_{ds}_{oc}.json")).write_text(json.dumps(res, indent=1, default=float))
        r = res["mean"]
        print(f"[H1X] {ds}: AJI {r['before']['aji']:.4f} -> {r['after']['aji']:.4f}, bPQ "
              f"{r['before']['bpq']:.4f} -> {r['after']['bpq']:.4f}; settings "
              f"{r['setting_half0']} / {r['setting_half1']}", flush=True)

def job_PEFTG(sub=None):
    """adaptation-strategy table, GlaS row: LoRA and full fine-tuning of (B) with the recipe of the stored
    FM0_glas runs (full-label runs), seeds 0-2, in this session's GlaS order (o1 or o2).  In o1
    the DoRA reference is the stored the full-label table run; in any other order a DoRA reference is
    trained in the same order (tag T7PEFT_glas_dora_<order>_s<seed>) so LoRA / full are
    always compared with DoRA on one split."""
    if not _need(HAVE_GLAS, "GlaS"):
        return
    oc = _ocode("glas")
    if oc != "o1":
        print(f"[PEFTG] glas: order {oc} (not the reference); training LoRA / full and a DoRA "
              f"reference in this order, tags T7PEFT_glas_*_{oc}_s*", flush=True)
    regimes = sub.split("+") if sub else (["lora", "full"] + ([] if oc == "o1" else ["dora"]))
    for regime in regimes:
        for s in SEEDS:
            # encoder rate 2e-5 (the engine default) set explicitly before every call,
            # because train_job ends with reset_defaults()
            scfg.full_enc_lr = 2e-5
            train_job(f"T7PEFT_glas_{regime}_{oc}_s{s}", "glas", "fm0", s, GLAS_EPOCHS,
                      "object_dice", enh=True, fixed=True, split=("carve",), regime=regime,
                      est_h=est("glas", False) * (1.4 if regime == "full" else 1.0))
    reset_defaults()

# (kind, scfg attribute, value); tau_e is re-calibrated for rho+ and tau_o
_SNS_C = (("rp10", "jepa_target_pos", 0.10), ("rp40", "jepa_target_pos", 0.40),
          ("occ05", "jepa_occupancy", 0.05), ("occ20", "jepa_occupancy", 0.20),
          ("mh60", "jepa_mask_hi", 0.60), ("mh90", "jepa_mask_hi", 0.90))
# stored (C) runs of the full-label runs = the baseline where no in-session base is trained
SNS_BASE_STORED = {"consep": "FM_consep_s0_j1", "pannuke": "FM_pannuke_f0_j1"}

def _sns_c_run(ds, tag, **kw):
    if ds == "glas":
        return train_job(tag, "glas", "fm", 0, GLAS_EPOCHS, "object_dice", enh=True, fixed=True,
                         split=("carve",), est_h=est("glas", True), **kw)
    if ds == "consep":
        return train_job(tag, "consep", "fm", 0, CONSEP_EPOCHS, "aji_full", enh=True,
                         fixed=True, split=("carve",), est_h=est("consep", True), **kw)
    return train_job(tag, "pannuke", "fm", 0, PANNUKE_EPOCHS, "aji_full", enh=True, fixed=True,
                     split=("fold", 0), est_h=est("pannuke", True), **kw)

def job_SNS(sub=None):
    """sub = 'ds' or 'ds/kind+kind' (kinds: base, rp10, rp40, occ05, occ20, mh60, mh90).
    GlaS: the base is (C) seed 0 in THIS session's order, tag T7C_glas_<order>_s0 (the
    same run as GMU0).  CoNSeP / PanNuke: the base is the stored the full-label table run."""
    ds, _, kinds = (sub or "").partition("/")
    if ds not in ("glas", "consep", "pannuke"):
        print(f"[SNS] needs a dataset, e.g. SNS:glas or SNS:pannuke/rp10+rp40 (got {sub!r})")
        return
    if not _need({"glas": HAVE_GLAS, "consep": HAVE_CONSEP, "pannuke": HAVE_PANNUKE}[ds], ds):
        return
    kinds = kinds.split("+") if kinds else ["base"] + [k for k, _, _ in _SNS_C]
    oc = _ocode(ds) if ds in ORDER_REF else "o0"
    if ds == "consep" and oc != "o1":
        print(f"[SNS] CoNSeP order {oc} is not the reference: its base is the stored "
              "FM_consep_s0 run, so CoNSeP is skipped this session", flush=True)
        ORDER_BLOCKED[0] += 1
        return
    unit = "f0" if ds == "pannuke" else "s0"
    if "base" in kinds and ds == "glas":
        _sns_c_run("glas", f"T7C_glas_{oc}_s0")
    for kind, attr, val in _SNS_C:
        if kind not in kinds:
            continue
        setattr(scfg, attr, val)          # train_job ends with reset_defaults()
        kw = {}
        if attr == "jepa_target_pos":
            kw = dict(target_pos=val, tau_key=f"{ds}_f0_{oc}_rp{val}")
        elif attr == "jepa_occupancy":
            kw = dict(tau_key=f"{ds}_f0_{oc}_occ{val}")
        _sns_c_run(ds, f"T7SNS_{ds}_{kind}_{oc}_{unit}", **kw)
        reset_defaults()

def job_ETA(sub=None):
    """(E) at K = 16 labels, seed 0: eta 0.99 (base), 0.95, 0.999, all in this session.
    GlaS / CoNSeP: the recipe of _lowlabel('mix0'); PanNuke: of _pn_lowlabel('mix0')."""
    for ds in (sub.split("+") if sub else ("glas", "consep", "pannuke")):
        if not _need({"glas": HAVE_GLAS, "consep": HAVE_CONSEP, "pannuke": HAVE_PANNUKE}[ds], ds):
            continue
        oc = _ocode(ds) if ds in ORDER_REF else "o0"
        for kind, eta in (("base", 0.99), ("e95", 0.95), ("e999", 0.999)):
            tag = f"T7ETA_{ds}_{kind}_{oc}_s0"
            if ds == "pannuke":
                train_job(tag, "pannuke", "mix0", 0, PANNUKE_EPOCHS, "aji_full", enh=True,
                          fixed=True, split=("psemi", 16), trainer="semi",
                          lam_cons=MT_LAMBDA_CONS, est_h=est("pn_semi", False), ema_decay=eta)
            else:
                train_job(tag, ds, "mix0", 0, GLAS_EPOCHS if ds == "glas" else CONSEP_EPOCHS,
                          "object_dice" if ds == "glas" else "dice", enh=False, fixed=False,
                          split=("semi", 16), trainer="semi", lam_cons=MT_LAMBDA_CONS,
                          est_h=est(f"mt_{ds}", False), ema_decay=eta)

JOBS = {
    "S": job_S, "T": job_T, "EFF": job_EFF, "SW": job_SW, "HD": job_HD, "HDP": job_HDP,
    "TPE": job_TPE, "EFFMT": job_EFFMT, "EFFFT": job_EFFFT, "DF1": job_DF1,
    # Tier 5: figures + McNemar + TOST
    "A": job_A, "QUAL": job_QUAL, "MCN": job_MCN, "ST": job_ST,
    # (C) in-domain JEPA and its controls
    "G": lambda s: _supervised("fm", "glas", "FM", s),
    "N": lambda s: _supervised("fm", "consep", "FM", s),
    "P": lambda s: _supervised("fm", "pannuke", "FM", s),
    "BG": lambda s: _supervised("fm0", "glas", "FM0", s),
    # (D) (TCGA stage 1 -> fine-tuning)
    "CG": lambda s: _supervised("fm_ssl", "glas", "FMSSL", s),
    "CN": lambda s: _supervised("fm_ssl", "consep", "FMSSL", s),
    "CP": lambda s: _supervised("fm_ssl", "pannuke", "FMSSL", s),
    # lambda sensitivity of (C) (seeds 0, 1)
    "LG1": lambda s: _supervised("fm", "glas", "FMlam1", s, jepa_lambda=1.0, default_seeds=(0, 1)),
    "LN1": lambda s: _supervised("fm", "consep", "FMlam1", s, jepa_lambda=1.0, default_seeds=(0, 1)),
    "LG2": lambda s: _supervised("fm", "glas", "FMlam2", s, jepa_lambda=2.0, default_seeds=(0, 1)),
    "LN2": lambda s: _supervised("fm", "consep", "FMlam2", s, jepa_lambda=2.0, default_seeds=(0, 1)),
    # low labels, GlaS / CoNSeP ('t5' protocol of the stored B@K and D rows)
    "MG": lambda s: _lowlabel("fm_mix", "glas", s),       # (F)
    "MN": lambda s: _lowlabel("fm_mix", "consep", s),     # (F)
    "KG": lambda s: _lowlabel("fm_k", "glas", s),         # (C) at K
    "KN": lambda s: _lowlabel("fm_k", "consep", s),       # (C) at K
    "BKG": lambda s: _lowlabel("fm0", "glas", s),         # (B) at K
    "CKG": lambda s: _lowlabel("fm_ssl", "glas", s or "4+8+16"),   # (D) at K
    # PanNuke co-training block (split), every arm fresh
    "PM": lambda s: _pn_lowlabel("fm_mix", s),            # (F)
    "PD": lambda s: _pn_lowlabel("mix0", s),              # (E)
    "PB": lambda s: _pn_lowlabel("fm0", s),               # (B) at K
    # decoder table gaps (single seed / fold 0)
    "DP": lambda s: _dec("pannuke", s, {"b": ("segformer", "cellvta"),
                                         "c": ("segformer", "cellvta")}),
    "DN": lambda s: _dec("consep", s, {"b": ("cellvta",), "c": ("segformer", "cellvta")}),
    "DG": lambda s: _dec("glas", s or "c", {"c": ("segformer", "cellvta")}),
    # Tier 4 (model letters in brackets)
    "EG": lambda s: _lowlabel("mix0", "glas", s),         # (E) GlaS at K
    "EN": lambda s: _lowlabel("mix0", "consep", s),       # (E) CoNSeP at K
    "CKN": lambda s: _lowlabel("fm_ssl", "consep", s or "4+8+16"),  # (D) CoNSeP at K
    "PK": lambda s: _pn_lowlabel("fm_k", s),              # (C) PanNuke at K
    "PC": lambda s: _pn_lowlabel("fm_ssl", s),            # (D) PanNuke at K
    "DJ": lambda s: [_dec(d, s or "j", {"j": ("segformer", "cellvta")})
                     for d in ("glas", "consep", "pannuke")],   # (C) decoder cells
    # Tier 6 (uniform tables; GlaS / CoNSeP jobs need the reference folder order)
    "GORD": job_GORD, "TT": job_TT, "ABL": job_ABL,
    "DJG": lambda s: _dec("glas", s or "j", {"j": ("segformer", "cellvta")}),   # (C) GlaS
    "DCB": lambda s: _dec("consep", s or "b", {"b": ("segformer",)}),   # (B) image-level pipeline
    "BKA": lambda s: [_lowlabel("fm0", d, "0")                  # (B) 'All' row, budget recipe
                      for d in (s.split("+") if s else ("glas", "consep"))],
    "CKA": lambda s: [_lowlabel("fm_ssl", d, "0")               # (D) 'All' row, budget recipe
                      for d in (s.split("+") if s else ("glas", "consep"))],
    "MU0": lambda s: [_supervised("fm", d, "FMmu0", None, jepa_mu=0.0)   # (C) mu = 0
                      for d in (s.split("+") if s else ("glas", "pannuke"))],
    "LP1": lambda s: _supervised("fm", "pannuke", "FMlam1", s or "0+1", jepa_lambda=1.0),
    "LP2": lambda s: _supervised("fm", "pannuke", "FMlam2", s or "0+1", jepa_lambda=2.0),
    # Tier 7 (additional runs; GlaS pairs are matched by folder order, never blocked)
    "GORD7": job_GORD7, "GABL": job_GABL, "GMU0": job_GMU0, "EFF7": job_EFF7,
    "SWF": job_SWF, "AX": job_AX,
    # Tier 7: remaining cells (see the block above JOBS)
    "H1X": job_H1X, "PEFTG": job_PEFTG, "SNS": job_SNS, "ETA": job_ETA,
}


# %% ==========================================================================
# CELL 10 -- run the jobs
# =============================================================================
# what is already finished (shown FIRST, so it is visible even if the session is cut short)
_dt = sorted(done_tags())
print(f"[status] {len(_dt)} run(s) already finished and restored; jobs of this file: "
      f"{', '.join(JOB_ORDER)}", flush=True)
if _dt:
    _grp = {}
    for _t in _dt:
        _grp.setdefault(re.sub(r"_(o\d|x[0-9a-f]+)_.*$|_s\d.*$|_f\d.*$", "", _t), []).append(_t)
    for _g, _v in sorted(_grp.items()):
        print(f"[status]   {_g}: {len(_v)} done", flush=True)
def _alarm(signum, frame):
    raise _StopForTime()
if hasattr(signal, "SIGALRM") and RUN_JOBS:
    signal.signal(signal.SIGALRM, _alarm)       # last resort, 11.3 + 0.25 h
    signal.alarm(max(60, int((MAX_HOURS + 0.25 - elapsed()) * 3600)))

STATUS = {}
for j in JOB_ORDER:
    name, _, sub = j.partition(":")
    if not RUN_JOBS:
        print(f"[run] {j}: no GPU -> skipped"); continue
    if name not in JOBS:
        print(f"[run] unknown job {j!r} -> skip"); continue
    if name == "S" and S_JSON.exists() and not sub:
        print("[run] S: preflight already done -> skip"); STATUS[j] = "done"; continue
    if hours_left() < 0.2:
        STATUS[j] = "deferred (time)"; continue
    print(f"\n{'=' * 78}\n[run] TIER {TIER} JOB {j}   (elapsed {elapsed():.2f} h, "
          f"{hours_left():.2f} h left)\n{'=' * 78}", flush=True)
    try:
        _nd, _nb = len(DEFERRED), ORDER_BLOCKED[0]
        JOBS[name](sub or None)
        STATUS[j] = ("ran" if len(DEFERRED) == _nd else
                     "partly done: some runs deferred (time), resumes next session")
        if ORDER_BLOCKED[0] != _nb:
            STATUS[j] = ("NOT DONE: GlaS / CoNSeP folder order is not the reference (see order_check.json); "
                         "start a new session")
    except _StopForTime:
        print(f"[run] time margin reached inside {j}: checkpoint saved, stopping cleanly",
              flush=True)
        STATUS[j] = "stopped (time), resumes next session"
        reset_defaults()
        break
    except Exception as ex:
        print(f"[run] JOB {j} FAILED: {ex}", flush=True)
        traceback.print_exc()
        STATUS[j] = f"FAILED: {ex}"
        reset_defaults()
        cfg.h_edge_tau, cfg.h_edge_occupancy = 0.10, 0.10
        if HAVE_GPU:
            torch.cuda.empty_cache()
if hasattr(signal, "SIGALRM"):
    signal.alarm(0)


# %% ==========================================================================
# CELL 11 -- summary of this tier
# =============================================================================
rows = load_rows(TRAIN_CSV)
_versions = {"python": sys.version.split()[0], "torch": torch.__version__,
             "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
             "gpu": torch.cuda.get_device_name(0) if HAVE_GPU else None}
(OUT / "versions.json").write_text(json.dumps(_versions, indent=1))
lines = [f"# BA-JEPA tier {TIER}, session {SESSION_NO}, {time.strftime('%Y-%m-%d %H:%M')}",
         f"lambda={JEPA_LAMBDA} mu={JEPA_MU} cost ratio={JEPA_COST_RATIO:.2f}",
         f"versions: {json.dumps(_versions)}", "",
         "## job status this session", "```"]
lines += [f"{k:10s} {v}" for k, v in STATUS.items()] + ["```"]
for p, t in ((S_JSON, "S preflight"), (TAU_JSON, "in-domain tau_e"),
             (ADAPTER_DIR / "fmssl_meta.json", "TCGA stage 1"),
             (OUT / "efficiency.json", "efficiency"), (OUT / "tpe_pannuke.json", "TPE"),
             (OUT / "efficiency_mt.json", "efficiency (E), (F) in training"),
             (OUT / "efficiency_ft.json", "efficiency, full fine-tuning"),
             (OUT / "detf1_pannuke.json", "PanNuke Det-F1 of (B)"),
             (T5_DIR / f"STATS_T{TIER}.md", f"tier {TIER}: McNemar + TOST"),
             (OUT / "efficiency_t7.json", "tier 7: efficiency, one procedure"),
             (OUT / "order_check.json", "GlaS / CoNSeP folder order")):
    if p.exists():
        lines += [f"## {t}", "```", p.read_text(), "```"]
try:
    if len(rows):
        g = rows.assign(group=rows.tag.str.replace(r"_(s|f)\d+_" + RUN_VERSION + "$", "",
                                                   regex=True))
        _spec = dict(n=("aji", "size"), aji=("aji", "mean"), aji_sd=("aji", "std"),
                     bpq=("bpq", "mean"), obj=("object_dice", "mean"), dice=("dice", "mean"),
                     hd95=("hd95", "mean"), hours=("train_hours", "sum"))
        agg = g.groupby("group").agg(**{k: v for k, v in _spec.items() if v[0] in g.columns})
        lines += ["## all rows", "```",
                  rows[[c for c in ("tag", "aji", "bpq", "object_dice", "dice", "hd95",
                                    "best_val", "train_hours") if c in rows]].to_string(index=False),
                  "```", "## group means", "```", agg.round(4).to_string(), "```"]
except Exception as _e:                      # never lose the summary file
    lines += [f"(results table skipped: {_e})"]
if T5_CSV.exists():
    _r5 = pd.read_csv(T5_CSV)
    lines += [f"## tier {TIER} re-scores (must reproduce the stored rows)", "```",
              _r5[[c for c in ("tag", "aji", "aji_stored", "bpq", "bpq_stored", "det_rate",
                               "reproduces_stored") if c in _r5]].to_string(index=False), "```"]
if TIER in ("5", "6") and T5_MISSING:
    lines += [f"## tier {TIER}: slims NOT re-scored (left out)", "```"] + sorted(T5_MISSING) + ["```"]
if (T5_DIR / "tta_off_rows.csv").exists():
    lines += ["## tier 6: TTA ablation of (B), GlaS", "```",
              pd.read_csv(T5_DIR / "tta_off_rows.csv").to_string(index=False), "```"]
pending = [j for j in JOB_ORDER if STATUS.get(j) not in ("ran", "done")]
lines += ["## still to do (re-run this notebook with this output attached)", "```"]
lines += [f"{w:42s} needs ~{h:.1f} h" for w, h in DEFERRED]
lines += [f"job {j}: {STATUS.get(j, 'not reached')}" for j in pending]
if not (pending or DEFERRED):
    lines += ["nothing"]
lines += [f"(session used {elapsed():.2f} h of {MAX_HOURS} h)", "```"]
(OUT / f"SUMMARY_T{TIER}{_PSUF}.md").write_text("\n".join(lines), encoding="utf-8")
_write_session(round(elapsed() + 0.1, 2))      # hours of this session
print("\n".join(lines), flush=True)

os.chdir(str(WORK))
for d in (CODE, str(SHIM)):
    shutil.rmtree(d, ignore_errors=True)
print(f"\n[done] tier {TIER}: outputs in {OUT} and {STATE}.  To continue: Save Version, "
      "then attach this notebook's output (or its zip) to the next run.", flush=True)
