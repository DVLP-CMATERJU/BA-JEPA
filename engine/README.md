# Engine

This folder holds the training and evaluation code that every Kaggle runner imports. On Kaggle it
is attached as one dataset, named `B-JEPA_ENGINE_PANNUKE` in the runners. The runners copy it to
`/kaggle/working/code` and import from there, so the attached copy is never modified.

## Files

| File | Role |
|------|------|
| `B-JEPA/` | core library: Phikon-v2 encoder wrapper, LoRA / DoRA, decoders (SegFormer, U-Net, CellVTA), boundary and distance-map heads, losses, masking, predictor, metrics, post-processing, stain tools, TCGA tile caching, stage scripts 0-3 |
| `bjepa_locator.py` | finds and imports `B-JEPA/bjepa` (env `BJEPA_REPO`, sibling folder, bundled copy or any attached dataset) |
| `config_seg.py` | segmentation settings: dataset kinds, model-selection metric, regimes, PanNuke folds, stain augmentation, mu sweep, HV head gate; every value can be overridden with a `BJEPA_*` environment variable |
| `seg_data.py` | GlaS / PanNuke data at native resolution: overlapping 224 px training tiles, full images for testing; stage-1 boundary target calibration (`calibrate_h_edge_tau`) |
| `seg_eval.py` | sliding-window inference with Gaussian blending, D4 test-time augmentation, watershed or distance-map read-out at full resolution, all metrics |
| `consep_support.py` | registers CoNSeP (27 train / 14 test) and provides O(H x W) instance metrics that match the reference implementation |
| `phase0_prep.py` | stage 0: TCGA-UT tiles -> Macenko normalisation -> tissue mask -> cached Phikon-v2 features and H-edge boundary targets |
| `phase1_ssl.py` | stage 1: JEPA adaptation on the cached TCGA tiles (I-JEPA masking, frozen-teacher latent prediction, boundary objective); writes `stage1_ssl/adapted_phikon.pt` (adapters) or `encoder_final.pt` (22M student) |
| `phase2_bench.py` | stage 2: fine-tuning and benchmark of every method / regime / seed / fold, appended to a results parquet |
| `semi_cotrain.py` | Mean-Teacher co-training with K labelled images and the rest of the training pool unlabelled (`bjepa_fm_semi`) |
| `run_all.py` | runs stages 0 -> 1 -> 2 in one call (`--smoke`, `--mini`, `--full`, `--phases`) |
| `kaggle_jepa_final.py` | Kaggle runner for the JEPA configurations; its outputs are in `results/engine_runs/jepa_A..C` |
| `state_sync.py` | restores the state of a previous Kaggle session from an attached output |
| `progress.py` | progress, throughput and ETA prints |
| `reference_rows_lambda0.csv` | stored rows of the lambda = 0 runs, used for paired comparisons |
| `notebooks/` | Kaggle notebooks for stage 0+1 (`01_pretrain`), stage 2 (`02_benchmark`) and both (`B_JEPA_ENGINE`) |
| `selftest*.py` | CPU tests with a tiny ViT in place of Phikon-v2 (no download) |
| `bjepa_state/` | runtime state written by the stages (not stored in the repository) |

## Methods

| Name in the engine | Configuration |
|--------------------|---------------|
| `phikon` | A, frozen Phikon-v2 + 1-conv probe |
| `bjepa_fm` | B (lambda = 0) or C (lambda = 0.5, in-domain JEPA) |
| `bjepa_fm_ssl` | D, fine-tuning from the stage-1 TCGA adapters |
| `bjepa_fm_semi` | E (lambda = 0) or F (lambda = 0.5) with Mean-Teacher co-training |
| `scratch`, `bjepa` | 22M ViT student, from scratch or after stage 1 (scale study) |

Regimes: `probe` (frozen encoder), `lora`, `dora` and `full` (unfrozen encoder).

## Running

Run the CPU tests:

```bash
cd engine
python selftest.py && python selftest_fm.py && python selftest_hv.py && python selftest_jepa.py \
  && python selftest_semi.py && python selftest_unet.py && python selftest_cellvta.py
```

Run the stages directly (GPU):

```bash
python run_all.py --smoke                            # about 10 min, checks every stage end to end
BJEPA_SSL_BACKBONE=phikon python phase1_ssl.py       # stage-1 adapters for bjepa_fm_ssl
BJEPA_DATASETS=glas BJEPA_METHODS=phikon,bjepa_fm,bjepa_fm_ssl python phase2_bench.py
```

The main environment variables are listed below. Defaults are in `config_seg.py` and
`B-JEPA/bjepa/config.py`.

| Variable | Meaning |
|----------|---------|
| `BJEPA_DATASETS` | `glas`, `pannuke`, `consep` |
| `BJEPA_METHODS` | see the table above |
| `BJEPA_REGIMES` | `probe`, `lora`, `dora`, `full` |
| `BJEPA_SEEDS` | e.g. `0,1,2` |
| `BJEPA_BUDGETS` | label budgets K, `0` = all |
| `BJEPA_MU_SWEEP` | boundary weight(s) of stage 1 |
| `BJEPA_MAX_TILES` | TCGA cache size |
| `BJEPA_SSL_EPOCHS` | stage-1 epochs |
| `BJEPA_DECODER` | `unet`, `segformer`, `cellvta` |
| `BJEPA_GLAS_ROOT`, `PANNUKE_ROOT`, `BJEPA_CONSEP_ROOT` | dataset folders (otherwise `/kaggle/input` and the working directory are searched) |
| `HF_TOKEN` | Hugging Face token (needed for the gated TCGA-UT dataset) |

`B-JEPA/requirements.txt` lists the library's own dependencies. The repository-level
`requirements.txt` covers them too.
