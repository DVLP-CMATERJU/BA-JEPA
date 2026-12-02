"""B-JEPA_ENGINE — config for the FULL GlaS + PanNuke engine run (Phase 0 -> 1 -> 2).

It keeps the exact
same import contract as the earlier wrapper (``apply_ssl_overrides``, ``scfg``,
``SELECT_METRIC``, ``D4_OPS``, ``DATASET_KIND``) so the proven wrapper code keeps
working, and adds:

  * distinct **probe / lora / dora** regimes, each reported as its own row.
  * **full PanNuke** (``PANNUKE_MAX_TRAIN=0`` -> all) + **3-fold CV**.
  * **RandStainNA** as the fine-tune stain augmentation (the proven
    ``bjepa.stain.rand_stain_na``).
  * **mu-sweep** orchestration knob (``BJEPA_MU_SWEEP``) for the B-JEPA boundary
    weight, multi-seed, and a stronger/longer encoder (resume 60 -> 100 epochs).

Everything is env-overridable so you can tune on Kaggle without editing code, and
every default is chosen so that *attaching a committed ``bjepa_state`` output
resumes seamlessly* (same 25k cache, same encoder, append-only Phase-2 grid).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


# --------------------------------------------------------------------------- #
# small env helpers                                                            #
# --------------------------------------------------------------------------- #
def _envi(key: str, default: int) -> int:
    try:
        return int(os.environ.get(key, default))
    except (TypeError, ValueError):
        return int(default)


def _envf(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except (TypeError, ValueError):
        return float(default)


def _envb(key: str, default: bool) -> bool:
    v = os.environ.get(key)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def _envs(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _envlist_s(key: str, default: str) -> List[str]:
    raw = os.environ.get(key, default)
    return [x.strip() for x in raw.split(",") if x.strip() != ""]


def _envlist_i(key: str, default: str) -> List[int]:
    return [int(x) for x in _envlist_s(key, default)]


def _envlist_f(key: str, default: str) -> List[float]:
    return [float(x) for x in _envlist_s(key, default)]


# --------------------------------------------------------------------------- #
# D4 dihedral group (test-time augmentation) — histology is rotation-agnostic  #
# --------------------------------------------------------------------------- #
D4_OPS = {
    "id":   [],
    "r90":  ["rot90"],
    "r180": ["rot90", "rot90"],
    "r270": ["rot90", "rot90", "rot90"],
    "h":    ["hflip"],
    "v":    ["vflip"],
    "hr90": ["hflip", "rot90"],
    "vr90": ["vflip", "rot90"],
}


# --------------------------------------------------------------------------- #
# mu-sweep helpers (B-JEPA boundary-objective weight; Architecture 7.3)         #
# --------------------------------------------------------------------------- #
# The CANONICAL mu reuses an existing stage1_ssl/encoder_final.pt verbatim
# (that run was mu=0.3).  Any OTHER mu in the sweep trains its own encoder under
# stage1_ssl/mu{mu}/ so the canonical reuse is never disturbed.
CANONICAL_MU = 0.3


def mu_list() -> List[float]:
    """The mu values to pretrain+benchmark.  Default: just the canonical 0.3
    (so a default run reuses the committed encoder and never re-pretrains)."""
    raw = os.environ.get("BJEPA_MU_SWEEP", "").strip()
    if raw:
        return _envlist_f("BJEPA_MU_SWEEP", str(CANONICAL_MU))
    return [_envf("BJEPA_MU", CANONICAL_MU)]


def is_canonical_mu(mu: float) -> bool:
    return abs(float(mu) - CANONICAL_MU) < 1e-9


def mu_tag(mu: float) -> str:
    return f"mu{float(mu):g}"


# --------------------------------------------------------------------------- #
# 1. Phase-1 SSL scale-up — the actual fix for "the pretraining was shit"      #
# --------------------------------------------------------------------------- #
def ssl_backbone() -> str:
    """Which encoder Phase-1 SSL trains: 'student' (22M from scratch, default) or
    'phikon' (Step 2 — B-JEPA boundary-aware DoRA adaptation of the frozen FM)."""
    b = os.environ.get("BJEPA_SSL_BACKBONE", "student").strip().lower()
    return "phikon" if b in ("phikon", "fm", "phikon_fm") else "student"


def apply_ssl_overrides(cfg, *, smoke: bool = False, mu: float = None,
                        backbone: str = "student") -> dict:
    """Mutate the shared ``bjepa.config.cfg`` in place for a STRONG pretraining.

    Call once at the top of Phase 0 and Phase 1 (before building anything) so
    Stage-0 caching and Stage-1 training agree on tile count, image size, and
    register-token count.  ``mu`` overrides the B-JEPA weight for the mu-sweep.

    Defaults:
      * ``cache_max_tiles`` 25k : reuses an existing 25k Phikon cache as-is.
        Raise ``BJEPA_MAX_TILES`` (<=~50k on Kaggle's 20GB working) for a STRONGER
        encoder; Phase 0 extends the cache in place (keeps the 25k already done).
      * ``ssl_epochs`` 100      : a stored run that stopped at epoch 60 (converged on
        25k).  Resuming continues 60 -> 100; on more tiles it trains the full 100.
      * ``register_tokens`` 4   : clean frozen-probe features (the frozen-probe regime).
      * ``mu_bjepa``            : the boundary objective weight (mu-sweep value).
    """
    if smoke:
        # ~10-minute plumbing check (CPU/GPU): proves Phase 0->1->2 wiring works.
        cfg.cache_max_tiles = _envi("BJEPA_MAX_TILES", 600)
        cfg.ssl_epochs = _envi("BJEPA_SSL_EPOCHS", 3)
        cfg.ssl_batch = _envi("BJEPA_SSL_BATCH", 32)
    else:
        # strong, Kaggle-feasible (resumable across commits) defaults.
        # 25k tiles * 196 * 1024 * 2 B (fp16) ~= 9.6 GB phikon cache (< 20 GB working).
        cfg.cache_max_tiles = _envi("BJEPA_MAX_TILES", 25000)
        # 60, not 100: the encoder plateaus by ~epoch 55 (SSL loss flat 60->100), so
        # 60 is the honest stopping point.  When the committed epoch-100 encoder is
        # attached, Phase 1 sees epoch>=60 and skips entirely (no wasted retrain).
        cfg.ssl_epochs = _envi("BJEPA_SSL_EPOCHS", 60)
        # SSL runs TWO forward passes/step (SALT + stain) and keeps both graphs for
        # backward, so batch 128 (the spec's TPU sizing) OOMs a 16 GB T4 (~13.4 GB).
        # 64 needs ~7 GB -> safe headroom on T4; drop to 32 on smaller GPUs.
        cfg.ssl_batch = _envi("BJEPA_SSL_BATCH", 64)

    # Step-2 FM adaptation (backbone='phikon'): a 307M ViT-L is far heavier than
    # the 22M student, so use a smaller batch, fewer epochs (Phikon is already
    # trained — we only *nudge* it), and stain OFF by default (it would double the
    # per-step FM forward).  All env-overridable.  These OVERRIDE the values set
    # just above, and must be applied BEFORE the loader/total_steps are built.
    if backbone == "phikon" and not smoke:
        cfg.ssl_epochs = _envi("BJEPA_FM_SSL_EPOCHS", 30)
        cfg.ssl_batch = _envi("BJEPA_FM_SSL_BATCH", 32)
        cfg.cache_max_tiles = _envi("BJEPA_FM_SSL_TILES",
                                    _envi("BJEPA_MAX_TILES", 25000))

    cfg.register_tokens = _envi("BJEPA_REGISTER_TOKENS", 4)
    cfg.mu_bjepa = _envf("BJEPA_MU", CANONICAL_MU) if mu is None else float(mu)
    _stain_default = 0.0 if backbone == "phikon" else 0.5
    cfg.lambda_stain = _envf("BJEPA_LAMBDA", _stain_default)
    # FM adaptation: default to the 'cosine' mask curriculum (the Dynamic-Mask PPO
    # is fragile over a short 30-epoch adapt and adds a fp16-nan failure mode for
    # no measured gain here).  Student SSL keeps 'ppo' as before.  Env overrides.
    _mask_default = "cosine" if backbone == "phikon" else "ppo"
    cfg.mask_schedule = _envs("BJEPA_MASK_SCHEDULE", _mask_default)
    cfg.ssl_lr = _envf("BJEPA_SSL_LR", cfg.ssl_lr)
    cfg.ssl_warmup_epochs = _envi("BJEPA_SSL_WARMUP", min(10, max(1, cfg.ssl_epochs // 10)))
    # checkpoint cadence: every 10 min (was 30) so a 6 h Kaggle cutoff costs <=10 min.
    cfg.save_every_sec = _envi("BJEPA_SAVE_EVERY_SEC", 600)
    cfg.tile_source_mode = _envs("BJEPA_TILE_MODE", cfg.tile_source_mode)  # hf | folder | synthetic
    # Kaggle GPU VMs have 4 vCPUs -> 4 dataloader workers ~halves the Macenko wall time.
    cfg.num_workers = _envi("BJEPA_NUM_WORKERS", 4)

    return {
        "tile_mode": cfg.tile_source_mode,
        "cache_max_tiles": cfg.cache_max_tiles,
        "ssl_epochs": cfg.ssl_epochs,
        "ssl_batch": cfg.ssl_batch,
        "register_tokens": cfg.register_tokens,
        "mu_bjepa": cfg.mu_bjepa,
        "lambda_stain": cfg.lambda_stain,
        "mask_schedule": cfg.mask_schedule,
        "save_every_sec": cfg.save_every_sec,
    }


# --------------------------------------------------------------------------- #
# 2. Phase-2 segmentation config (GlaS + PanNuke, native-resolution)          #
# --------------------------------------------------------------------------- #
# Per-dataset kind + the metric used for best-val model selection.  Best-val is
# selected on semantic "dice" by default (GlaS overrides it with object_dice), while
# object_dice / aji / pq / hd95 are REPORTED alongside it.
DATASET_KIND: Dict[str, str] = {"glas": "gland", "pannuke": "nuclei"}
SELECT_METRIC: str = _envs("BJEPA_SELECT_METRIC", "dice")   # best-val selection metric


@dataclass
class SegConfig:
    # ---- which datasets this run benchmarks ------------------------------ #
    datasets: Tuple[str, ...] = field(
        default_factory=lambda: tuple(_envlist_s("BJEPA_DATASETS", "glas,pannuke")))

    # ---- benchmark grid (bucket B: distinct regimes, multi-seed) --------- #
    # regimes: full (DEPLOYMENT — encoder UNFROZEN, low LR; the lever past the
    # frozen ~0.85 Dice ceiling) | probe (frozen 1-conv) | lora | dora (the two
    # frozen-base PEFT families, separate rows).  Default is the best-Dice grid;
    # add "probe" back for the reference frozen-representation PRIMARY metric.
    # regimes: dora (PRIMARY for the FM backbone — frozen Phikon + DoRA adapters,
    # T4-safe) | lora | full (UNFREEZE the whole FM, feasible on T4 with grad
    # checkpointing but slow) | probe (frozen + 1-conv).  Default is the reference
    # primary: dora.  Add full/lora/probe via BJEPA_REGIMES for the regime ablation.
    regimes: Tuple[str, ...] = field(
        default_factory=lambda: tuple(_envlist_s("BJEPA_REGIMES", "dora")))
    # methods — the FM grid (Phikon is the BACKBONE the B-JEPA boundary
    # objective adapts):
    #   phikon       (a) frozen Phikon-v2 + 1-conv probe REFERENCE
    #   bjepa_fm     (b) Phikon + DoRA + boundary head, supervised seg (Step 1)
    #   bjepa_fm_ssl (c) (b) + B-JEPA boundary-aware SSL adaptation of Phikon (Step 2)
    # Add the compute-lean ablation with BJEPA_METHODS=...,bjepa,scratch (the 22M
    # student).  All Phikon methods need the FM + internet (Kaggle: enable it).
    methods: Tuple[str, ...] = field(
        default_factory=lambda: tuple(_envlist_s("BJEPA_METHODS",
                                                 "phikon,bjepa_fm,bjepa_fm_ssl")))
    seeds: Tuple[int, ...] = field(
        default_factory=lambda: tuple(_envlist_i("BJEPA_SEEDS", "0,1")))
    budgets: Tuple[int, ...] = field(
        default_factory=lambda: tuple(_envlist_i("BJEPA_BUDGETS", "0")))   # 0 = all labels

    # ---- 3-fold cross-validation (PanNuke has 3 folds) ------------------- #
    # n folds per dataset; glas keeps its official testA/testB single split.
    cv_folds: Dict[str, int] = field(default_factory=lambda: {
        "pannuke": _envi("BJEPA_PANNUKE_FOLDS", 3),
        "glas": _envi("BJEPA_GLAS_FOLDS", 1),
    })

    # ---- tiling geometry (encoder grid is fixed at 224/16 = 14) ---------- #
    tile: int = 224                                  # MUST stay 224
    stride: int = _envi("BJEPA_STRIDE", 168)         # 56-px overlap
    eval_tile_batch: int = _envi("BJEPA_EVAL_TILE_BATCH", 16)

    # ---- TTA + windowed stitching + morphology (HD-95 / Dice levers) ----- #
    tta_mode: str = _envs("BJEPA_TTA", "full")       # full | flips | none
    stitch_window: str = _envs("BJEPA_STITCH", "gaussian")  # gaussian | uniform
    stitch_sigma: float = _envf("BJEPA_STITCH_SIGMA", 0.30)
    morph_cleanup: bool = _envb("BJEPA_MORPH", True)

    # ---- train-time augmentation (on native tiles) ----------------------- #
    augment: bool = _envb("BJEPA_AUGMENT", True)
    aug_d4: bool = _envb("BJEPA_AUG_D4", True)
    # stain augmentation family: "randstainna" (bucket-C C1, the validated one) or
    # "jitter" (Macenko stain-space jitter) or "none".
    stain_aug_mode: str = _envs("BJEPA_STAIN_AUG", "randstainna")
    stain_aug_p: float = _envf("BJEPA_STAIN_AUG_P", 0.5)
    stain_aug_sigma: float = _envf("BJEPA_STAIN_AUG_SIGMA", 0.20)  # RandStainNA scale

    # ---- loss (Boundary-DoU + soft-clDice => HD-95 down, topology kept) --- #
    use_enhanced_loss: bool = _envb("BJEPA_ENHANCED_LOSS", True)
    boundary_dou_weight: float = _envf("BJEPA_BDOU_W", 0.5)
    cldice_weight: float = _envf("BJEPA_CLDICE_W", 0.2)
    cldice_iters: int = _envi("BJEPA_CLDICE_ITERS", 3)
    tversky_alpha: float = _envf("BJEPA_TVERSKY_ALPHA", 0.3)   # beta = 1 - alpha
    # Per-kind FIXED Tversky alpha, used when the PPO scheduler is OFF (now the
    # default).  Nuclei lean to recall (alpha<0.5 penalises false-negatives harder
    # -> fewer missed nuclei); glands stay balanced.  beta = 1 - alpha.
    tversky_alpha_nuclei: float = _envf("BJEPA_TVERSKY_ALPHA_NUCLEI", 0.3)
    tversky_alpha_gland: float = _envf("BJEPA_TVERSKY_ALPHA_GLAND", 0.5)

    # ---- dynamic Tversky (PPO-scheduled FP/FN balance, per-epoch) --------- #
    # OFF by default.  A from-scratch actor-critic gets only ~60-80 updates/combo
    # from a noisy per-epoch reward, so it never converges -> it just makes the
    # loss non-stationary (alpha oscillating 0.3<->0.7) and adds a seed-fragile
    # confound with no measured gain.  Fixed per-kind alpha (above) is the stable
    # default; set BJEPA_TVERSKY_PPO=1 only for an explicit ablation.
    tversky_ppo: bool = _envb("BJEPA_TVERSKY_PPO", False)
    tversky_ppo_actions: Tuple[float, ...] = field(
        default_factory=lambda: tuple(_envlist_f("BJEPA_TVERSKY_ACTIONS",
                                                  "0.3,0.4,0.5,0.6,0.7")))

    # ---- training length (per regime) ------------------------------------ #
    ft_epochs: int = _envi("BJEPA_FT_EPOCHS", 80)
    probe_epochs: int = _envi("BJEPA_PROBE_EPOCHS", 60)
    ft_batch: int = _envi("BJEPA_FT_BATCH", 8)
    # full-FT (regime="full") encoder LR — low, so the SSL-pretrained encoder is
    # nudged, not wrecked; the decoder/heads use cfg.ft_dec_lr.  This regime
    # UNFREEZES the encoder and is the path past the frozen-probe/PEFT ceiling.
    full_enc_lr: float = _envf("BJEPA_FULL_ENC_LR", 2e-5)
    # per-epoch validation subset cap (model selection only; the full test fold is
    # always scored at the end).  Without this, PanNuke's 1250-image val fold makes
    # every epoch run the full watershed/AJI/PQ pipeline 1250x -> ~14 min/epoch.
    val_max: int = _envi("BJEPA_VAL_MAX", 64)

    # ---- PanNuke caps.  0 = use ALL images. ------------------------------ #
    # Defaults are Kaggle-session-safe (full-length & finishes inside one 9-12h
    # commit): ~500 train / ~400 test is plenty for a stable PanNuke number.  Set
    # PANNUKE_MAX_TRAIN=0 / PANNUKE_MAX_TEST=0 for the FULL fold across >1 commit.
    pannuke_max_train: int = _envi("PANNUKE_MAX_TRAIN", 500)
    pannuke_max_test: int = _envi("PANNUKE_MAX_TEST", 400)
    glas_max_test: int = _envi("GLAS_MAX_TEST", 0)             # 0 = use all

    # ---- instance post-processing (watershed markers) -------------------- #
    # "peaks": split touching nuclei via distance-transform local maxima (better
    # AJI/PQ/bPQ when the GT has true per-nucleus instances).  "interior":
    # connected-component markers (the original behaviour; used for glands).
    nuclei_markers: str = _envs("BJEPA_NUCLEI_MARKERS", "peaks")
    nuclei_peak_min_dist: int = _envi("BJEPA_NUCLEI_PEAK_DIST", 5)

    # ---- HoVer-style HV-map instance decoding (nuclei + FM methods) ------- #
    # The semantic+boundary->watershed readout fuses touching nuclei (bPQ ceiling
    # ~0.33).  An HV (horizontal/vertical distance-map) head + distance-map
    # watershed splits clustered nuclei the way HoVer-Net/CellViT do, lifting bPQ
    # toward ~0.55-0.64 WITHOUT touching the encoder/SSL adaptation.  Auto-gated to
    # nuclei datasets + {bjepa_fm, bjepa_fm_ssl}; glas/student keep the watershed.
    use_hv: bool = _envb("BJEPA_USE_HV", True)
    hv_weight: float = _envf("BJEPA_HV_WEIGHT", 1.0)        # overall HV-loss weight
    hv_msge_weight: float = _envf("BJEPA_HV_MSGE_W", 1.0)   # gradient-loss weight
    hv_loss_ksize: int = _envi("BJEPA_HV_LOSS_KSIZE", 5)    # Sobel size in MSGE
    hv_grad_ksize: int = _envi("BJEPA_HV_GRAD_KSIZE", 21)   # cv2.Sobel in post-proc
    hv_marker_thr: float = _envf("BJEPA_HV_MARKER_THR", 0.4)
    hv_min_size: int = _envi("BJEPA_HV_MIN", 10)
    # HV targets computed on the FULL image, then cropped + D4-transformed 
    # 0 = per-crop targets (the tile-level recipe).
    hv_full_image: bool = _envb("BJEPA_HV_FULLIMG", True)

    # ---- in-domain JEPA objective (bjepa_fm / bjepa_fm_semi): L = L_seg + lambda*L_adapt #
    # L_adapt = SALT(pred, LN(frozen-FM tokens)) + mu * BCE(pred_bnd, B_H), with the
    # masked patches DROPPED from the context encoder (I-JEPA).  Computed on the
    # same target-domain tiles that are segmented (and on the unlabelled ones in
    # co-training).  Active when the model has the predictor (enable_jepa) and
    # jepa_lambda > 0; jepa_lambda = 0 is the plain supervised model.
    jepa_lambda: float = _envf("BJEPA_JEPA_LAMBDA", 0.5)
    jepa_mu: float = _envf("BJEPA_JEPA_MU", 0.3)             # boundary weight in L_adapt
    jepa_mask_lo: float = _envf("BJEPA_JEPA_MASK_LO", 0.25)  # cosine mask-ratio schedule
    jepa_mask_hi: float = _envf("BJEPA_JEPA_MASK_HI", 0.80)
    jepa_tau: float = _envf("BJEPA_JEPA_TAU", 0.0)           # 0 = calibrate in-domain
    jepa_target_pos: float = _envf("BJEPA_JEPA_TARGET_POS", 0.25)
    jepa_occupancy: float = _envf("BJEPA_JEPA_OCC", 0.10)
    # which co-training batches get L_adapt: "both" (labelled + unlabelled) | "unlab"
    jepa_semi_on: str = _envs("BJEPA_JEPA_SEMI_ON", "both")

    # ---- stain normalization scope --------------------------------------- #
    # Re-fit the Macenko reference per dataset (GlaS uses GlaS staining, PanNuke
    # uses PanNuke staining) instead of a single process-wide reference.  This
    # removes a latent cross-dataset / run-order dependence and helps PanNuke.
    stain_per_dataset: bool = _envb("BJEPA_STAIN_PER_DATASET", True)

    # ---- smoke caps (used by run_all.py --smoke) ------------------------- #
    smoke_epochs: int = 4
    smoke_max_test: int = 4
    smoke_pannuke: int = 24

    def kind(self, dataset: str) -> str:
        return DATASET_KIND.get(dataset, "nuclei")

    def n_folds(self, dataset: str) -> int:
        return max(1, int(self.cv_folds.get(dataset, 1)))

    def post_params(self, dataset: str) -> dict:
        """Watershed + threshold params at NATIVE resolution, per object kind."""
        if self.kind(dataset) == "gland":
            # glands are large; lumens are real holes -> do NOT fill them.
            # markers="interior" keeps the original (known-good) gland behaviour.
            return dict(sem_thr=0.5, bnd_thr=0.6, min_size=_envi("BJEPA_GLAND_MIN", 200),
                        fill_hole_max=0, speck_min=_envi("BJEPA_GLAND_SPECK", 200),
                        markers="interior")
        # nuclei at native ~20-40 px -> peak markers split touching nuclei.
        return dict(sem_thr=0.5, bnd_thr=0.5, min_size=_envi("BJEPA_NUCLEI_MIN", 30),
                    fill_hole_max=_envi("BJEPA_NUCLEI_FILL", 64),
                    speck_min=_envi("BJEPA_NUCLEI_SPECK", 20),
                    markers=self.nuclei_markers,
                    peak_min_distance=self.nuclei_peak_min_dist)

    def tta_ops(self) -> List[str]:
        if self.tta_mode == "none":
            return ["id"]
        if self.tta_mode == "flips":
            return ["id", "h", "v", "r180"]
        return list(D4_OPS.keys())


scfg = SegConfig()
