# Stored results

Every file here was written by a run. The files are kept unchanged, apart from the Kaggle input
paths in the `slim` column of the re-score CSVs, which are shortened to `/kaggle/input/...`. A file
that a session restored from an earlier output is stored once, in the folder of the session that
wrote it (for example the package versions of tiers 4-6 are in `tiers/tier4_partA/versions.json`).
The scripts in `analysis/` and `kaggle_tiers/tier7_tables.py` read only this folder.

## Layout

| Folder | Written by | Contents |
|--------|-----------|----------|
| `tiers/tier1` ... `tiers/tier4_partB` | `kaggle_tiers/kaggle_tier1.py` ... `kaggle_tier4.py` | `train_rows_j1_T<N>.csv` (one row per trained run), preflight, `jepa_tau.json`, stage-1 adapter metadata |
| `tiers/tier3/tpe_pannuke.*` | `kaggle_tier3.py`, job TPE | Optuna study (SQLite), trials and best configuration |
| `tiers/tier5` | `kaggle_tier5.py` | `t5/rescore/*.npz` per-image AJI / bPQ and per-object detection flags, `t5/qual/*` figure arrays, `t5/rescore_rows.csv`, McNemar / TOST pickle |
| `tiers/tier6_part1` ... `part3` | `kaggle_tier6_part1.py` ... `part3.py` (+ `part1b`) | training rows, re-score arrays (`t6/rescore`), `order_check.json` |
| `tiers/tier7_partA` ... `partC` | `kaggle_tier7_A.py` ... `C.py` | training rows, `efficiency_t7.json`, `h1x/*.npz` post-processing cross-fitting arrays |
| `engine_runs/jepa_A` ... `jepa_C` | `engine/kaggle_jepa_final.py` (`JEPA_ACCOUNT` = A, B, C) | training rows of the JEPA configurations (C, D, F) |
| `engine_runs/recheck` | `kaggle_eras/kaggle_recheck.py` | pipeline checks C1-C8, CoNSeP post-processing grid, image-level nuclei runs (`train_rows_r1.csv`) |
| `development/*` | engine and `kaggle_eras/` runners during development | GlaS, PanNuke and CoNSeP studies: tuning grids, per-image scores, co-training sweeps, re-scored checkpoints |

Top-level files:

| File | Written by |
|------|-----------|
| `glas_perm_o1_from_o2.json` | `analysis/glas_order_permutation.py` (it recomputes the permutation and checks it against this file) |
| `master_stats.csv` | `analysis/master_statistics.py` (it also writes `master_stats.md`) |
| `low_label_means.csv`, `low_label_paired_tests.csv` | `analysis/paired_cells.py` |

## Row format

Each `train_rows_*.csv` row is one trained model, scored on the test images at native resolution.

- **Keys:** `tag`, `method`, `arm`, `dataset`, `seed`, `fold`, and `split` (the label budget).
- **Configuration:**
  - JEPA weights: `jepa_lambda`, `jepa_mu`, `jepa_tau`;
  - co-training weight: `lambda_cons`;
  - `decoder`, `regime`, `tta`;
  - sample counts and training hours.
- **Metrics:**
  - `dice` (semantic);
  - `object_dice`, `object_f1`;
  - `aji`, `bpq`, `dq`, `sq`;
  - `hd95`;
  - the per-image `per_image_aji` / `per_image_bpq` lists.

A tag such as `FMK_glas_K16_s0_j1` reads arm `fm_k` (C), GlaS, K = 16, seed 0, run version `j1`.

- **Folder-order code:** tags that end in `_o1` or `_o2` record which of the two GlaS / CoNSeP file
  orders the session read.
- **Linking the orders:** `glas_perm_o1_from_o2.json` maps the image order of one to the other.
