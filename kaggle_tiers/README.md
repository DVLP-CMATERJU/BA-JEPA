# Kaggle tier runners

Each `kaggle_tier*.py` file is a complete Kaggle job. Paste the whole file into one code cell of
a notebook and run "Save Version -> Save & Run All (Commit)". The files are generated from
`_tier_template.py` and differ only in `TIER` and `PART`:

```bash
python kaggle_tiers/make_tiers.py      # after editing _tier_template.py
```

## Notebook settings

| Setting | Value |
|---------|-------|
| Accelerator | GPU T4 or P100 (one GPU is used) |
| Internet | on (pip packages, Phikon-v2) |
| Secret `HF_TOKEN` | needed only by job T (gated TCGA-UT tiles); every other job runs without it |
| Secret `JEPA_MAX_HOURS` | optional: stop cleanly after this many hours (default 11.3) |
| Secret `JEPA_JOBS` | optional: run only these jobs, e.g. `MCN:glas_k16,TT` (tiers 1-6) |

The runner installs `transformers==4.57.3` and stops before training if the Dinov2 layer names do
not match what DoRA and the stored checkpoints expect.

## Inputs

| Input | Needed by | Found by |
|-------|-----------|----------|
| Engine (`engine/` of this repository, Kaggle dataset `B-JEPA_ENGINE_PANNUKE`) | every tier | `seg_data.py` together with the other engine files |
| GlaS | GlaS jobs | a folder with at least 160 `*_anno.*` masks |
| CoNSeP | CoNSeP jobs | `Train/Images` and `Test/Images` (27 / 14 images) |
| PanNuke | PanNuke jobs | three `images.npy` (+ `masks.npy`) |
| TCGA stage-0 cache (`bjepa_state/stage0_cache`) | job T, optional | `cache_meta.json`; without it T streams the tiles with `HF_TOKEN` |
| 22M student `encoder_final.pt` | job SW | `arch.enc_dim == 384` |
| Stage-1 adapter (`adapted_phikon.pt` with `tier6_upload/fmssl_adapter/fmssl_meta.json`, or a tier-1 output) | D jobs of tiers 3, 4 and 6 | `adapted_phikon.pt` + `fmssl_meta.json` |
| Stored slim checkpoints (dataset `tier5-upload`, `tier6_upload/sources.json`) | re-scoring jobs (MCN, QUAL, TT, H1X, DF1) | file name `<tag>.slim.pt` |
| Previous output of the same tier | resuming | folders `tier<N>[_partX]_out` and `tier<N>[_partX]_state` |

`tier5_upload/sources.json` and `tier6_upload/sources.json` list the slim checkpoints that make up
those two datasets. The checkpoints themselves are distributed separately from the code.

## Resume

Every tier writes only `tier<N>_out/` and `tier<N>_state/` (tier 6 and 7 parts use
`tier<N>_part<X>_*`). To continue in a new session, use either of these:

- attach the previous output of the same file (Add Input -> Your Work -> Notebook Output);
- download it and upload it as a dataset (zipped or unzipped, any folder depth).

Finished runs are skipped. A half-trained run continues from its last checkpoint. When the time
budget is close, the runner saves and stops. `SUMMARY_T<N>.md` in the output lists what is done
and what is left.

## Jobs

The model letters follow the root README: A probe, B BA-JEPA, C BA-JEPA-J, D BA-JEPA-PT,
E BA-JEPA-MT, F BA-JEPA-MT-J. A job can take a subset after a colon:

- `MN:4`: K = 4;
- `BG:2`: seed 2;
- `PB:4+8`: K = 4 and 8;
- `BKA:glas`: one dataset.

| File | Jobs (in run order) | Content |
|------|---------------------|---------|
| `kaggle_tier1.py` | S, T, N, BG, MN, CG, CN, CP, MG, ... | full-label runs: (C) on GlaS / CoNSeP / PanNuke, (B) GlaS, stage 1 on TCGA (T), (D) on all three datasets, (F) at K = 0 |
| `kaggle_tier2.py` | S, EFF, MG, MN, PM, PD, PB, KG, BKG, LG/LN | low-label (F), (C), (B) at K; PanNuke co-training split; lambda = 1, 2 sensitivity; efficiency |
| `kaggle_tier3.py` | HD, HDP, SW, DP, DN, T, TPE, CKG, DG | instance-head and decoder ablations, scale study, PanNuke TPE search, (D) at K on GlaS |
| `kaggle_tier4.py` | EFFMT, EFFFT, EG, MG, KN, PK, PC, CKN, DF1, DG, DJ | (E), (F) GlaS K = 4; (C), (D) at K on CoNSeP / PanNuke; PanNuke detection F1; decoder cells of (C), (D) |
| `kaggle_tier5.py` | A:<ds>, QUAL:<ds>, MCN:<cell>, ST | (A) on PanNuke; qualitative figure arrays; per-image / per-object re-scoring; McNemar and TOST |
| `kaggle_tier6.py`, `_part1`, `_part1b`, `_part2`, `_part3` | GORD, MCN, TT, EG, MG, DG, DJG, DCB, BKA, CKA, PB/PC:0, ABL, MU0, LP1, LP2, P?:4+8 | remaining cells for all three datasets: TTA ablation, decoder cells, K = all rows, ablations (rank, stain, enhanced loss), mu = 0, lambda on PanNuke, PanNuke K = 4 / 8; the parts split the plan over accounts |
| `kaggle_tier7_A.py`, `_B.py`, `_C.py` | GORD7, GABL, GMU0, EFF7, SWF, AX, H1X, PEFTG, SNS, ETA | GlaS ablations with a matched (B) baseline, mu = 0 pairs, efficiency under one procedure, unfrozen scale study, (A) seeds / folds, post-processing cross-fitting, LoRA / full fine-tuning on GlaS, sensitivity of rho+, tau_o, masking ratio and teacher decay |

The exact job list of each file is `PLAN`, `PLAN_PARTS` or `PLAN_PARTS_7` in CELL 1. Job S is a
GPU preflight. It checks that the masked context cannot leak through the encoder, measures the
JEPA cost ratio and records memory.

The GlaS / CoNSeP split, K-image subsets, stain reference and `tau_e` follow the file order of
the attached dataset copy. Jobs GORD and GORD7 record that order in `order_check.json`, and paired
GlaS runs carry it in their tag (`o1`, `o2`), so both members of a pair use the same split.

## Outputs

`tier<N>_out/` contains the following files:

- `train_rows_j1_T<N>.csv`: one row per run, all metrics;
- `slims/<tag>.slim.pt`: the trainable weights of each run;
- job-specific JSON / CSV / npz files (`efficiency*.json`, `t5/`, `t6/`, `h1x/`, `order_check.json`);
- `SUMMARY_T<N>.md`: status of every job and what is left.

The stored outputs of every tier are in `results/tiers/`.

## Tests (CPU, no data)

```bash
python kaggle_tiers/test_tier7_files.py     # every tier-7 job against stubs
python analysis/test_tier6_files.py          # every tier-6 job against stubs
python kaggle_tiers/tier7_tables.py results/tiers/tier7_partA results/tiers/tier7_partB \
       results/tiers/tier7_partC results/tiers/tier5
```
