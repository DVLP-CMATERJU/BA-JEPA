"""Global configuration for B-JEPA-SALT-TRC-Optuna v3.1.

Everything that is device-/Kaggle-environment dependent is resolved here so the
rest of the package stays portable.  Paths follow the persistent-state layout
described in the Kaggle Execution Plan (§3): one rolling Kaggle Dataset holds all
state, mounted read-only; ``/kaggle/working`` is the scratch mirror that gets
committed at session end.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# --------------------------------------------------------------------------- #
# Fixed architectural constants (these are NOT searched by Optuna).            #
# Image / patch geometry is locked so the student token grid (14x14 = 196)     #
# matches Phikon-v2 (ViT-L/16 @ 224 -> 196 patch tokens) for the SALT target.  #
# --------------------------------------------------------------------------- #
IMG_SIZE = 224
PATCH_SIZE = 16
GRID = IMG_SIZE // PATCH_SIZE          # 14
N_TOKENS = GRID * GRID                 # 196
TEACHER_DIM = 1024                     # Phikon-v2 hidden size
TEACHER_NAME = "owkin/phikon-v2"

# ImageNet stats used to normalise the *student* input (teacher uses its own
# HF AutoImageProcessor stats, handled inside teacher.py).
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _detect_state_root() -> Path:
    """Return the directory that holds persistent state.

    On Kaggle we prefer a mounted input Dataset (read-only) for *reading* the
    latest committed state, but always *write* to /kaggle/working.  The two are
    reconciled by the stage scripts (copy input->working on start, commit
    working at end).  Locally we just use ./bjepa_state.
    """
    # Allow an explicit override.
    env = os.environ.get("BJEPA_STATE_ROOT")
    if env:
        return Path(env)
    if Path("/kaggle/working").exists():
        return Path("/kaggle/working/bjepa_state")
    return Path.cwd() / "bjepa_state"


def _detect_input_state() -> Path | None:
    """Latest committed state mounted read-only (Kaggle Dataset), if present."""
    env = os.environ.get("BJEPA_INPUT_STATE")
    if env:
        return Path(env)
    cand = Path("/kaggle/input/bjepa-v31-state")
    return cand if cand.exists() else None


@dataclass
class Config:
    # ---- paths ----------------------------------------------------------- #
    state_root: Path = field(default_factory=_detect_state_root)
    input_state: Path | None = field(default_factory=_detect_input_state)

    # ---- geometry (mirror of module-level constants for convenience) ----- #
    img_size: int = IMG_SIZE
    patch_size: int = PATCH_SIZE
    grid: int = GRID
    n_tokens: int = N_TOKENS
    teacher_dim: int = TEACHER_DIM
    teacher_name: str = TEACHER_NAME

    # ---- Stage 0 (prep / caching) ---------------------------------------- #
    # TCGA-UT tile source.  mode in {"hf", "folder", "synthetic"}.
    tile_source_mode: str = os.environ.get("BJEPA_TILE_MODE", "hf")
    hf_dataset: str = "dakomura/tcga-ut"
    hf_config: str = "internal"            # cosmetic for SSL (labels unused)
    tile_folder: str = os.environ.get("BJEPA_TILE_FOLDER", "")
    # Cap the number of tiles cached.  Full corpus is ~1.6M but the per-tile
    # 196x1024 fp16 teacher cache is ~0.4MB -> ~640GB at full scale, so a subset
    # is used for development; raise on a machine with the disk for the final
    # encoder (Architecture Part 4: do NOT shrink for the *final* encoder).
    cache_max_tiles: int = int(os.environ.get("BJEPA_MAX_TILES", "20000"))
    shard_size: int = 2000                 # tiles per cache shard
    teacher_batch: int = 64
    h_edge_tau: float = 0.10               # gradient threshold on H channel (normalised)
    h_edge_occupancy: float = 0.10         # patch is "boundary" if >=10% edge pixels
    trc_tissue_threshold: float = 0.10     # drop tiles with <10% tissue
    macenko_disable_brightness: bool = True  # ~50% speedup (Architecture Module 1)

    # ---- Stage 1 (SSL) --------------------------------------------------- #
    ssl_epochs: int = 100
    ssl_batch: int = 128                   # per-device; scale on TPU v3-8 (x8)
    ssl_lr: float = 1.5e-4
    ssl_weight_decay: float = 0.05
    ssl_warmup_epochs: int = 10
    # student (default; overridden by Optuna-chosen arch in Stage 3)
    enc_dim: int = 384
    enc_depth: int = 12
    enc_heads: int = 6
    enc_mlp_ratio: float = 4.0
    # predictor (I-JEPA defaults)
    pred_dim: int = 384
    pred_depth: int = 6
    pred_heads: int = 6
    # loss weights
    lambda_stain: float = 0.5
    mu_bjepa: float = 0.3                  # swept in {0, 0.3, 0.75} (v3.1.1; Ellis et al.)
    stain_jitter_sigma: float = 0.05
    bjepa_pos_weight: float = 10.0
    # masking (I-JEPA)
    n_target_blocks: int = 4
    context_scale: tuple = (0.85, 1.0)
    target_scale: tuple = (0.15, 0.20)
    target_aspect: tuple = (0.75, 1.5)
    trc_block_threshold: float = 0.5       # tissue coverage to keep a target token
    # Dynamic-Mask PPO
    ppo_actions: tuple = (0.25, 0.40, 0.50, 0.65, 0.80)
    ppo_enabled: bool = True
    ppo_lr: float = 3e-4

    # ---- Stage 2 (Optuna) ------------------------------------------------ #
    optuna_study_name: str = "bjepa_v31"
    optuna_n_trials: int = 25
    optuna_population: int = 12
    optuna_proxy_epochs: int = 6           # short training per trial (ASHA-style budget)
    optuna_proxy_img: int = 224

    # ---- Stage 3 (benchmark) --------------------------------------------- #
    bench_datasets: tuple = ("monuseg", "consep", "glas", "crag")
    label_budgets: tuple = (4, 8, 16, 0)   # 0 == "all"
    seeds: tuple = (0, 1, 2)
    ft_epochs: int = 80
    ft_batch: int = 8
    ft_base_lr: float = 1e-4               # PEFT-adapter lr (secondary regime)
    ft_dec_lr: float = 1e-3               # decoder/heads lr
    # v3.1.1/v3.1.2: PEFT secondary regime (replaces LLRD + freeze->unfreeze)
    peft_kind: str = os.environ.get("BJEPA_PEFT", "dora")  # v3.1.2 default DoRA; "lora" fallback
    lora_rank: int = int(os.environ.get("BJEPA_LORA_RANK", "8"))   # adapter rank (Module 10; bump for capacity)
    lora_alpha: float = 16.0               # adapter scaling
    probe_lr: float = 1e-3                 # frozen-probe decoder lr
    probe_epochs: int = 60
    # ---- v3.1.2 metric-sharpening knobs --------------------------------- #
    # Register tokens (Architecture Module 5, Darcet et al. 2024): remove
    # high-norm dense-feature artifacts.  DEFAULT 0 so existing pre-v3.1.2 SSL
    # checkpoints load without degradation; the spec default for FRESH training
    # is 4 (set via cfg.register_tokens=4 or the Optuna search {0,4,8}).  When >0
    # the SSL encoder must be (re)trained with the same count for the seg encoder
    # to inherit useful — not random — registers.
    register_tokens: int = int(os.environ.get("BJEPA_REGISTER_TOKENS", "0"))
    # Fine-tune boundary/topology loss terms (Architecture Module 9/10).
    boundary_dou_weight: float = 0.5       # Boundary-DoU weight (x gamma) -> HD-95
    cldice_weight: float = 0.2             # soft-clDice weight (epsilon) -> topology
    cldice_iters: int = 3
    # Test-time augmentation at the FINAL test eval only (Part 6.5 Step 4).
    eval_tta: bool = True
    # Stage-3 train augmentation: RandStainNA + D4 dihedral (Architecture Module 1).
    rand_stain_na: bool = True
    # SSL mask-ratio schedule (Architecture 7.4): {"ppo","cosine","fixed"}.
    # "cosine" is the non-RL baseline schedule for Dynamic-Mask (SimMIM caution).
    mask_schedule: str = os.environ.get("BJEPA_MASK_SCHEDULE", "ppo")

    # ---- runtime --------------------------------------------------------- #
    save_every_sec: int = 1800             # 30-min checkpointing mandate
    num_workers: int = 2
    seed: int = 0

    # ---- derived path helpers ------------------------------------------- #
    @property
    def stage0_cache(self) -> Path:
        return self.state_root / "stage0_cache"

    @property
    def stage1_dir(self) -> Path:
        return self.state_root / "stage1_ssl"

    @property
    def stage2_dir(self) -> Path:
        return self.state_root / "stage2_optuna"

    @property
    def stage3_dir(self) -> Path:
        return self.state_root / "stage3_bench"

    @property
    def encoder_final(self) -> Path:
        return self.stage1_dir / "encoder_final.pt"

    @property
    def pareto_arch(self) -> Path:
        return self.stage2_dir / "pareto_arch.json"

    @property
    def optuna_db(self) -> Path:
        return self.stage2_dir / "optuna.db"

    def ensure_dirs(self) -> None:
        for d in (self.stage0_cache, self.stage1_dir, self.stage2_dir, self.stage3_dir):
            d.mkdir(parents=True, exist_ok=True)

    def resolve_read(self, rel: str) -> Path:
        """Prefer the committed input Dataset for reading; fall back to working.

        ``rel`` is relative to ``state_root`` (e.g. "stage0_cache/tile_index.parquet").
        """
        working = self.state_root / rel
        if working.exists():
            return working
        if self.input_state is not None:
            cand = self.input_state / rel
            if cand.exists():
                return cand
        return working  # may not exist; caller handles


# A single shared instance used across the package.  Mutate fields before the
# stage scripts run (e.g. cfg.mu_bjepa = 0.75 for the mu-sweep).
cfg = Config()
