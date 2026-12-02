"""Every hyperparameter of the study (Table `hyperparameter table`), environment-overridable."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Tuple

import torch


def _f(key: str, default: float) -> float:
    return float(os.environ.get(key, default))


def _i(key: str, default: int) -> int:
    return int(os.environ.get(key, default))


def _s(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _b(key: str, default: bool) -> bool:
    return os.environ.get(key, "1" if default else "0").strip().lower() in (
        "1", "true", "yes", "on")


def _ls(key: str, default: str) -> Tuple[str, ...]:
    return tuple(x.strip() for x in os.environ.get(key, default).split(",") if x.strip())


def _li(key: str, default: str) -> Tuple[int, ...]:
    return tuple(int(x) for x in _ls(key, default))


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

METHODS = ("phikon", "bjepa_fm", "bjepa_fm_ssl", "bjepa_fm_semi", "bjepa_fm_semi_ssl")
SCALE_METHODS = ("scratch", "bjepa")
PROBE_METHODS = ("phikon",)
STUDENT_METHODS = ("scratch", "bjepa")
SSL_INIT_METHODS = ("bjepa_fm_ssl", "bjepa_fm_semi_ssl")

METHOD_LABEL: Dict[str, str] = {
    "phikon": "(a) frozen probe",
    "bjepa_fm": "(b) supervised adaptation",
    "bjepa_fm_ssl": "(c) B-JEPA pre-adapted",
    "bjepa_fm_semi": "(d) semi-supervised co-training",
    "bjepa_fm_semi_ssl": "(d') semi-supervised from B-JEPA init",
    "scratch": "22M encoder, random init",
    "bjepa": "22M encoder, B-JEPA pretrained",
}

GLAND_DATASETS = ("glas",)
NUCLEI_DATASETS = ("pannuke", "consep")


@dataclass
class Config:
    # ---- backbone -------------------------------------------------------- #
    backbone: str = _s("BJEPA_BACKBONE", "owkin/phikon-v2")
    tile: int = 224
    patch: int = 16
    embed_dim: int = 1024
    n_layers: int = 24
    tap_layers: Tuple[int, ...] = (6, 12, 18, 24)

    # ---- 22M student (scale-study table) ------------------------------------- #
    student_dim: int = 384
    student_depth: int = 12
    student_heads: int = 6
    student_mlp_ratio: float = 4.0
    student_registers: int = _i("BJEPA_REGISTER_TOKENS", 4)
    scale_regime: str = _s("BJEPA_SCALE_REGIME", "dora")
    scale_decoder: str = _s("BJEPA_SCALE_DECODER", "segformer")
    scale_epochs: int = _i("BJEPA_SCALE_EPOCHS", 80)

    # ---- adapters -------------------------------------------------------- #
    peft: str = _s("BJEPA_PEFT", "dora")            # dora | lora
    regime: str = _s("BJEPA_REGIME", "dora")        # dora | lora | full
    rank: int = _i("BJEPA_RANK", 8)
    alpha: float = _f("BJEPA_ALPHA", 16.0)

    # ---- stage 0: unlabelled TCGA-UT tiles ------------------------------- #
    tcga_source: str = _s("BJEPA_TCGA_SOURCE", "hf")        # hf | folder
    tcga_repo: str = _s("BJEPA_TCGA_REPO", "dakomura/tcga-ut")
    tcga_config: str = _s("BJEPA_TCGA_CONFIG", "internal")
    tcga_folder: str = _s("BJEPA_TCGA_FOLDER", "")
    ssl_tiles: int = _i("BJEPA_SSL_TILES", 25000)
    min_tissue: float = _f("BJEPA_MIN_TISSUE", 0.10)
    cache_batch: int = _i("BJEPA_CACHE_BATCH", 64)

    # ---- stage 1: B-JEPA ------------------------------------------------- #
    mu: float = _f("BJEPA_MU", 0.3)
    n_target_blocks: int = 4
    context_scale: Tuple[float, float] = (0.85, 1.0)
    target_aspect: Tuple[float, float] = (0.75, 1.5)
    mask_ratio_lo: float = 0.25
    mask_ratio_hi: float = 0.80
    tau_e: float = _f("BJEPA_TAU_E", 0.10)
    tau_o: float = _f("BJEPA_TAU_O", 0.10)
    ssl_pos_weight: float = 10.0
    pred_dim: int = 384
    pred_depth: int = 6
    pred_heads: int = 6
    ssl_lr: float = _f("BJEPA_SSL_LR", 1.5e-4)
    ssl_weight_decay: float = 0.05
    ssl_epochs: int = _i("BJEPA_SSL_EPOCHS", 30)            # FM adapter
    ssl_batch: int = _i("BJEPA_SSL_BATCH", 32)
    student_ssl_epochs: int = _i("BJEPA_STUDENT_SSL_EPOCHS", 60)
    student_ssl_batch: int = _i("BJEPA_STUDENT_SSL_BATCH", 64)
    lambda_stain: float = 0.5                                # student only
    stain_jitter_sigma: float = 0.05
    ppo_actions: Tuple[float, ...] = (0.25, 0.40, 0.50, 0.65, 0.80)
    ppo_lr: float = 3e-4

    # ---- stage 2: supervised read-out ------------------------------------ #
    decoder: str = _s("BJEPA_DECODER", "unet")      # segformer | unet | cellvta
    dec_hidden: int = 256
    dec_channels: int = 128
    use_hv: bool = _b("BJEPA_USE_HV", True)
    ft_epochs: Dict[str, int] = field(default_factory=lambda: {
        "glas": _i("BJEPA_EPOCHS_GLAS", 50),
        "pannuke": _i("BJEPA_EPOCHS_PANNUKE", 15),
        "consep": _i("BJEPA_EPOCHS_CONSEP", 50)})
    probe_epochs: int = _i("BJEPA_PROBE_EPOCHS", 60)
    batch: int = _i("BJEPA_BATCH", 8)
    adapter_lr: float = _f("BJEPA_ADAPTER_LR", 1e-4)
    decoder_lr: float = _f("BJEPA_DECODER_LR", 1e-3)
    probe_lr: float = _f("BJEPA_PROBE_LR", 1e-3)
    full_ft_lr: float = _f("BJEPA_FULL_FT_LR", 2e-5)
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    val_max: int = _i("BJEPA_VAL_MAX", 64)
    select_metric_gland: str = _s("BJEPA_SELECT_GLAND", "object_dice")
    select_metric_nuclei: str = _s("BJEPA_SELECT_NUCLEI", "dice")

    # ---- supervised loss (Eq. sup) --------------------------------------- #
    lambda_D: float = 1.0
    lambda_T: float = 0.5
    lambda_E: float = 0.3
    lambda_B: float = 0.5
    lambda_C: float = 0.2
    lambda_R_nuclei: float = 0.1
    cldice_iters: int = 3
    contour_pos_weight: float = 10.0
    enhanced_loss: bool = _b("BJEPA_ENHANCED_LOSS", True)
    tversky_alpha_gland: float = 0.5
    tversky_alpha_nuclei: float = 0.3

    # ---- distance-map head (Eq. hv) -------------------------------------- #
    lambda_g: float = 1.0
    hv_weight: float = 1.0
    hv_sobel: int = 5
    hv_grad_ksize: int = 21

    # ---- semi-supervised ------------------------------------------------- #
    lambda_max: float = 1.0
    ema_decay: float = 0.99
    noise_std: float = 0.1
    rampup_fraction: float = 0.5

    # ---- augmentation ---------------------------------------------------- #
    stain_aug: str = _s("BJEPA_STAIN_AUG", "randstainna")   # randstainna | none
    stain_aug_p: float = 0.5
    stain_aug_sigma: float = 0.20
    tta: str = _s("BJEPA_TTA", "full")                      # full | flips | none

    # ---- inference ------------------------------------------------------- #
    stride: int = 168
    stitch: str = _s("BJEPA_STITCH", "gaussian")            # gaussian | uniform
    stitch_sigma: float = 0.30
    eval_batch: int = 16

    # ---- post-processing ------------------------------------------------- #
    morph_cleanup: bool = True
    hv_marker_thr: float = _f("BJEPA_HV_MARKER_THR", 0.40)
    hv_min_size: int = _i("BJEPA_HV_MIN", 10)

    # ---- evaluation ------------------------------------------------------ #
    match_iou: float = 0.5
    det_radius: float = 12.0
    bootstrap_iters: int = 1000

    # ---- grid ------------------------------------------------------------ #
    datasets: Tuple[str, ...] = field(default_factory=lambda: _ls("BJEPA_DATASETS", "glas"))
    seeds: Tuple[int, ...] = field(default_factory=lambda: _li("BJEPA_SEEDS", "0,1,2"))
    pannuke_folds: int = 3
    val_fraction: float = 0.2
    num_workers: int = _i("BJEPA_NUM_WORKERS", 0)

    # ---- paths ----------------------------------------------------------- #
    state_root: str = _s("BJEPA_STATE_ROOT", "./bjepa_state")
    glas_root: str = _s("BJEPA_GLAS_ROOT", "")
    pannuke_root: str = _s("BJEPA_PANNUKE_ROOT", "")
    consep_root: str = _s("BJEPA_CONSEP_ROOT", "")

    @property
    def grid(self) -> int:
        return self.tile // self.patch

    @property
    def n_tokens(self) -> int:
        return self.grid * self.grid

    @property
    def n_projections(self) -> int:
        return self.n_layers * 4

    def kind(self, dataset: str) -> str:
        return "gland" if dataset.lower() in GLAND_DATASETS else "nuclei"

    def epochs(self, dataset: str, method: str = "") -> int:
        if method in PROBE_METHODS:
            return self.probe_epochs
        if method in STUDENT_METHODS:
            return self.scale_epochs
        return self.ft_epochs[dataset.lower()]

    def tversky_alpha(self, dataset: str) -> float:
        return (self.tversky_alpha_gland if self.kind(dataset) == "gland"
                else self.tversky_alpha_nuclei)

    def select_metric(self, dataset: str) -> str:
        return (self.select_metric_gland if self.kind(dataset) == "gland"
                else self.select_metric_nuclei)

    def lambda_R(self, dataset: str) -> float:
        return self.lambda_R_nuclei if self.kind(dataset) == "nuclei" else 0.0

    def hv_enabled(self, dataset: str, method: str) -> bool:
        return (self.use_hv and self.kind(dataset) == "nuclei"
                and method not in PROBE_METHODS + STUDENT_METHODS)

    def postproc(self, dataset: str) -> Dict[str, object]:
        """Watershed and morphology operating points at native resolution."""
        if self.kind(dataset) == "gland":
            return dict(sem_thr=0.5, bnd_thr=0.6, min_size=200, fill_hole_max=0,
                        speck_min=200, markers="interior")
        return dict(sem_thr=0.5, bnd_thr=0.5, min_size=30, fill_hole_max=64,
                    speck_min=20, markers="peaks", peak_min_distance=5)

    @property
    def cache_dir(self) -> str:
        return os.path.join(self.state_root, "stage0_cache")

    @property
    def ssl_dir(self) -> str:
        return os.path.join(self.state_root, "stage1_ssl")

    @property
    def bench_dir(self) -> str:
        return os.path.join(self.state_root, "stage2_bench")

    @property
    def adapter_path(self) -> str:
        return os.path.join(self.ssl_dir, "adapted_phikon.pt")

    @property
    def student_path(self) -> str:
        return os.path.join(self.ssl_dir, "encoder_final.pt")

    def summary(self) -> str:
        return (f"backbone={self.backbone} device={DEVICE} peft={self.peft} "
                f"rank={self.rank} decoder={self.decoder} hv={self.use_hv} "
                f"datasets={self.datasets} seeds={self.seeds}")


cfg = Config()


def set_seed(seed: int) -> None:
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

