# Single-dataset Kaggle runners

These files cover one dataset or one task each. Each one is a Kaggle notebook written as a Python
file, with cells marked `# %%`. Paste it into a notebook (or import it as a script), attach the
inputs and run "Save & Run All (Commit)". The header of each file lists its jobs, inputs and
running time. Every runner resumes from its own attached output.

| File | Content | Outputs in `results/` |
|------|---------|-----------------------|
| `kaggle_glas_final.py` | GlaS: configuration (b) at three seeds with every gland metric (including the GlaS object-level Hausdorff distance), H1 post-processing sweep, scoring of attached checkpoints, optional decoder and co-training extras | `development/glas_*` |
| `kaggle_pannuke_final.py` | PanNuke: (b) and (c) on the three-fold rotation, H2 TPE search, centroid-matched detection F1, object-level Hausdorff distance, training curve, McNemar test | `development/pannuke_*` |
| `kaggle_consep_final.py` | CoNSeP: re-scoring of attached checkpoints with every nuclei metric, SegFormer decoder with the watershed read-out, 22M scale study, H1 confirmation | `development/consep_*` |
| `kaggle_qual_figures.py` | qualitative figures for one dataset: instance panels and FullGrad / Grad-CAM strips; trains a missing probe or co-training model | figure files (not stored) |
| `kaggle_recheck.py` | pipeline checks C1-C8 on CPU, CoNSeP post-processing on validation images, image-level nuclei runs of (b), (c), (d), calibrated stage-1 pretraining | `engine_runs/recheck`, `development/recheck_stage1` |
| `selftest_qual.py` | CPU test of the figure code on synthetic tissue | |

All runners need the engine (`engine/`, Kaggle dataset `B-JEPA_ENGINE_PANNUKE`) and the
dataset(s) they use. A Hugging Face token (`HF_TOKEN` secret) is needed only for the TCGA-UT
tiles.

In these files the configurations are written as lower-case letters:

| Letter here | Configuration |
|-------------|---------------|
| (a) | A, probe |
| (b) | B, BA-JEPA |
| (c) | D, fine-tuning from the stage-1 TCGA adapters |
| (d) | E, Mean-Teacher co-training |
