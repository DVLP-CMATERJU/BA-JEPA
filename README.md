# BA-JEPA

Boundary-aware JEPA adaptation of a frozen pathology foundation model for gland and nucleus
instance segmentation.

The encoder is Phikon-v2 (ViT-L/16, 307M parameters). It stays frozen, and DoRA adapters on the
attention projections are trained with a U-Net decoder, a boundary head and, on nuclei data, a
horizontal/vertical distance-map head. The adapters can additionally be trained with a JEPA
objective. Its predictor regresses the frozen encoder's tokens of masked blocks together with a
label-free boundary target (H-channel edge occupancy). This objective is used in-domain, during
fine-tuning, or out-of-domain, as a stage-1 adaptation on unlabelled TCGA tiles.

Datasets: GlaS (glands), PanNuke (nuclei, 3 folds) and CoNSeP (nuclei).

## Model configurations

| Letter | Name          | Code arm  | Method (`--method` / engine name) | What is trained |
|--------|---------------|-----------|-----------------------------------|-----------------|
| A      | Phikon probe  | `phikon`  | `phikon`                          | frozen Phikon-v2 + 1-conv probe |
| B      | BA-JEPA       | `fm0`     | `bjepa_fm`, lambda = 0            | DoRA + decoder + boundary head, supervised |
| C      | BA-JEPA-J     | `fm`, `fm_k` | `bjepa_fm`, lambda = 0.5       | B + in-domain JEPA objective |
| D      | BA-JEPA-PT    | `fm_ssl`  | `bjepa_fm_ssl`                    | stage 1 on TCGA tiles, then B from those adapters |
| E      | BA-JEPA-MT    | `mix0`    | `bjepa_fm_semi`, lambda = 0       | B + Mean-Teacher co-training on unlabelled images |
| F      | BA-JEPA-MT-J  | `fm_mix`  | `bjepa_fm_semi`, lambda = 0.5     | E + in-domain JEPA objective |

`lambda` is the weight of the JEPA term and `mu` (default 0.3) is the weight of its boundary part.
The output files (CSV rows, checkpoints) use the code arm names, for example `FM0_glas_s0_j1`.

## Repository layout

```
engine/          Training and evaluation engine used for every run (Kaggle and local)
  B-JEPA/        core library of the engine (encoder, adapters, losses, metrics, stages 0-3)
kaggle_tiers/    self-contained, resumable Kaggle runners that produced the results (tiers 1-7)
kaggle_eras/     single-dataset Kaggle runners (GlaS, PanNuke, CoNSeP, figures, pipeline checks)
bjepa/           standalone, documented re-implementation of the pipeline (A, B, D, E)
scripts/         command-line entry points for bjepa/
tests/           CPU tests for bjepa/
analysis/        statistics computed from the stored results
results/         stored outputs of every run (CSV, JSON, parquet, npz)
```

Each of `engine/`, `kaggle_tiers/`, `kaggle_eras/` and `results/` has its own README.

## Installation

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch torchvision                         # pick the build for your CUDA version
pip install -r requirements.txt
```

`transformers` is pinned to 4.57.3. The DoRA layer matcher and the stored checkpoints rely on the
Dinov2 module names of that release.

## Data and models

| Item | Source | Notes |
|------|--------|-------|
| Phikon-v2 | Hugging Face `owkin/phikon-v2` | public, downloaded on first use |
| TCGA-UT tiles | Hugging Face `dakomura/tcga-ut` | gated: accept the terms and set `HF_TOKEN`; only needed for stage 1 (D) |
| GlaS | Warwick-QU gland segmentation (GlaS@MICCAI 2015), e.g. Kaggle `sani84/glasmiccai2015-gland-segmentation` | 85 train / 80 test images, `*_anno.bmp` instance masks |
| PanNuke | Warwick TIA, https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke | three folds, each with `images.npy` and `masks.npy` |
| CoNSeP | Warwick TIA, https://warwick.ac.uk/fac/cross_fac/tia/data/hovernet/ | `Train/Images`, `Train/Labels`, `Test/Images`, `Test/Labels` (`.mat`) |

Locally, point the code at the data with environment variables:

```bash
export BJEPA_GLAS_ROOT=/path/to/Warwick_QU_Dataset
export BJEPA_PANNUKE_ROOT=/path/to/pannuke        # holds Fold 1/2/3 (bjepa/ and scripts/)
export PANNUKE_ROOT=/path/to/pannuke              # the same folder, for engine/
export BJEPA_CONSEP_ROOT=/path/to/CoNSeP          # holds Train/ and Test/
export HF_TOKEN=...                               # only for TCGA-UT
```

On Kaggle the runners find attached datasets automatically.

## Quick checks (CPU, no data, no download)

```bash
python scripts/smoke_test.py                 # every stage of bjepa/ on synthetic data
python tests/test_all.py                     # metrics, losses, post-processing, statistics, models
cd engine && python selftest.py && python selftest_fm.py && python selftest_hv.py \
          && python selftest_jepa.py && python selftest_semi.py && python selftest_unet.py \
          && python selftest_cellvta.py && cd ..
python kaggle_eras/selftest_qual.py          # figure code
python kaggle_tiers/test_tier7_files.py      # dry run of the tier-7 jobs against stubs
python analysis/test_tier6_files.py          # dry run of the tier-6 jobs against stubs
```

Set `HF_HUB_OFFLINE=1` to skip the sections that need Phikon-v2. Without it they download the
model and also run.

## Reproducing the runs

The results were produced on Kaggle (one T4 or P100 GPU, 12 h sessions) with the tier runners in
`kaggle_tiers/`. Each tier is one Python file that is pasted into a single notebook cell. It
restores its own previous output, skips finished runs and resumes a half-trained run from its
checkpoint. `kaggle_tiers/README.md` lists the inputs, the secrets and the jobs of every tier.

The `bjepa/` package and `scripts/` run the same pipeline locally from the command line:

```bash
python scripts/run_pretrain.py --stage cache                 # stage 0: TCGA tiles -> Phikon features
python scripts/run_pretrain.py --stage ssl --target fm       # stage 1: adapters for D
python scripts/run_ladder.py --dataset glas                  # A, B, D at full labels
python scripts/run_label_efficiency.py --dataset glas --arms sup,semi
python scripts/run_ablations.py --study decoder --dataset glas
python scripts/run_tuning.py --study h2 --dataset consep --trials 24
python scripts/run_efficiency.py
python scripts/run_stats.py --dataset consep
python scripts/run_qualitative.py --dataset glas --ckpt b=... --train-missing
```

Every script prints its options with `--help`. In `bjepa/` and `scripts/` the configurations are
written (a) = A, (b) = B, (c) = D and (d) = E. The in-domain JEPA configurations C and F are
implemented in the engine (`engine/phase2_bench.py`, `engine/semi_cotrain.py`) and run through
the tier runners.

## Statistics from the stored results

```bash
python analysis/glas_order_permutation.py    # GlaS image correspondence between the two file orders
python analysis/master_statistics.py         # Friedman, Wilcoxon + Holm, bootstrap CI, TOST, McNemar
python analysis/paired_cells.py              # paired low-label / co-training cells
python kaggle_tiers/tier7_tables.py results/tiers/tier7_partA results/tiers/tier7_partB \
       results/tiers/tier7_partC results/tiers/tier5
```

These scripts read only `results/` and need no GPU.

## Checkpoints

The trained checkpoints are distributed separately from the code (for example as release assets):

| File | Contents |
|------|----------|
| `A_pannuke_*`, `T7A_*`, `FM_*`, `FMSSL_*`, `FMMIX_*`, `PNMIX_*` (`.slim.pt`) | trainable weights (adapters, decoder, heads) of one run each |
| `adapted_phikon.pt`, `fmssl_meta.json` | stage-1 TCGA adapters used by D |

A slim checkpoint holds only the trainable tensors. The frozen Phikon-v2 weights are downloaded
from Hugging Face and the slim is loaded on top. For the tier runners, put `adapted_phikon.pt`
next to `fmssl_meta.json` in `kaggle_tiers/tier6_upload/fmssl_adapter/`.
