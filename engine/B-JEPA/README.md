# B-JEPA core library

This is the core package of the engine. The engine files one level up import it through
`bjepa_locator.py`. It also contains four stand-alone stage scripts.

```
B-JEPA/
├── common/kaggle_runtime.py   device shim (GPU / TPU / CPU) and device-independent checkpoint I/O
├── bjepa/
│   ├── config.py              every setting, overridable with BJEPA_* environment variables; state paths
│   ├── stain.py               Macenko normalisation, stain jitter, RandStainNA
│   ├── trc.py                 tissue mask
│   ├── boundary_gt.py         H-channel edge boundary target and ground-truth boundary maps
│   ├── teacher.py             frozen Phikon-v2 wrapper
│   ├── caching.py             stage 0: tiles -> stain norm -> tissue mask -> cached features and targets
│   ├── data.py                tile source, SSL dataset, segmentation dataset
│   ├── masking.py             I-JEPA context / target blocks
│   ├── models/                encoder, predictor, LoRA / DoRA, decoders (SegFormer, U-Net,
│   │                          CellVTA), boundary head, segmentation model
│   ├── hv.py                  horizontal / vertical distance-map targets, loss and read-out
│   ├── losses.py              latent prediction (SALT), boundary objective, stain term, fine-tuning loss
│   ├── ppo.py                 Dynamic-Mask PPO masking schedule
│   ├── ssl_engine.py          stage-1 model and training step
│   ├── arch.py                architecture search space, FLOPs and parameters
│   ├── bench.py               fine-tuning / evaluation recipe with best-validation restore
│   ├── metrics.py             Dice, IoU, AJI, PQ, object Dice / F1, HD-95
│   ├── postprocess.py         marker-controlled watershed -> instances
│   ├── runtime.py, seeding.py device and seed helpers
├── stage0_prep.py             cache TCGA tiles (resumable in shards)
├── stage1_ssl.py              JEPA pretraining (resumable)
├── stage2_optuna.py           multi-objective architecture search (SQLite study)
├── stage3_benchmark.py        fine-tuning and benchmark per dataset / budget / seed
└── requirements.txt
```

## Settings

All settings live in `bjepa/config.py` and can be overridden with environment variables. The
main ones are:

| Variable | Meaning |
|----------|---------|
| `BJEPA_TILE_MODE` | `hf` (TCGA-UT from Hugging Face, needs `HF_TOKEN`), `folder` or `synthetic` |
| `BJEPA_MAX_TILES` | size of the tile cache |
| `BJEPA_MU` | weight of the boundary objective (read by `stage1_ssl.py`) |
| `BJEPA_LAMBDA` | weight of the stain-jitter term (read by `stage1_ssl.py`) |
| `BJEPA_DECODER` | `unet`, `segformer` or `cellvta` |
| `BJEPA_STATE_ROOT` | where state is written (default `./bjepa_state`, `/kaggle/working/bjepa_state` on Kaggle) |
| `BJEPA_INPUT_STATE` | an attached read-only state to resume from |

Checkpoints are saved as CPU fp32 and loaded with `map_location="cpu"`, so a run can move
between devices.
