"""Tuning studies.

H1: post-processing grid on cached predictions of a trained (b) checkpoint,
selected on validation and reported on test. Glands sweep the watershed
(semantic threshold, contour marker threshold, minimum size); nuclei sweep the
distance-map read-out (marker threshold, minimum size).

H2: TPE search over rank, learning rates and loss weights on a short proxy,
objective = validation AJI. GlaS 20 trials, CoNSeP 24, PanNuke 20
(300 training tiles, 8 epochs).

    python scripts/run_tuning.py --study h1 --dataset glas --ckpt qb.ckpt
    python scripts/run_tuning.py --study h2 --dataset consep --trials 24
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import torch

from _common import cfg, replicates, results_path
from bjepa.config import DEVICE, set_seed
from bjepa.datasets import FullImageDataset, TiledSegDataset, split_train_val
from bjepa.inference import evaluate_tiles, has_hv, predict_full, predict_single, tta_ops
from bjepa.metrics import aggregate, score_image
from bjepa.models import build_model, model_from_checkpoint
from bjepa.postprocess import hv_to_instances, morph_clean, to_instances
from bjepa.train import carve, make_loader, train_model

H1_GLAND = dict(sem_thr=(0.40, 0.45, 0.50, 0.55, 0.60),
                bnd_thr=(0.40, 0.50, 0.60, 0.70, 0.80),
                min_size=(100, 200, 400, 800))
H1_NUCLEI = dict(sem_thr=(0.50,),
                 marker_thr=(0.35, 0.40, 0.45, 0.48, 0.50),
                 min_size=(5, 10, 15, 20))
H1_SELECT = {"glas": "aji", "pannuke": "pq", "consep": "aji"}
H2_PROXY = {"glas": (0, 15, 20), "consep": (0, 15, 24), "pannuke": (300, 8, 20)}


def cache_maps(model, items):
    out = []
    with torch.no_grad():
        for norm, gt, _ in items:
            if has_hv(model):
                sem, _, hv = predict_single(model, norm, want_hv=True)
                out.append((gt, sem, np.transpose(hv, (2, 0, 1))))
            else:
                out.append((gt, *predict_full(model, norm, tta_ops())))
    return out


def score_maps(maps, ds, point):
    pp = dict(cfg.postproc(ds))
    fill, speck = pp.pop("fill_hole_max"), pp.pop("speck_min")
    pp.update({k: v for k, v in point.items() if k in pp})
    rows = []
    for gt, sem, aux in maps:
        if aux.ndim == 3:
            inst = hv_to_instances(sem, aux, sem_thr=point["sem_thr"],
                                   min_size=point["min_size"],
                                   marker_thr=point["marker_thr"])
        else:
            inst = to_instances(sem, aux, **pp)
        rows.append(score_image(gt, inst, morph_clean(sem > pp["sem_thr"], fill, speck)))
    return aggregate(rows)


def run_h1(ds: str, ckpt: str, max_test: int) -> dict:
    _, _, split = next(replicates(ds, [0], [0], max_test, max_test))
    pool, val, test = split
    _, val = carve(pool, val, 0)
    model = model_from_checkpoint(ckpt, "bjepa_fm", ds).to(DEVICE).eval()
    nuclei = has_hv(model)
    grid = H1_NUCLEI if nuclei else H1_GLAND
    default = ({"sem_thr": 0.5, "marker_thr": cfg.hv_marker_thr, "min_size": cfg.hv_min_size}
               if nuclei else {k: cfg.postproc(ds)[k] for k in grid})
    val_maps = cache_maps(model, FullImageDataset(val))
    test_maps = cache_maps(model, FullImageDataset(test))
    del model

    key = H1_SELECT[ds]
    points = [dict(zip(grid, v)) for v in itertools.product(*grid.values())]
    scored = [(score_maps(val_maps, ds, p)[key], p) for p in points]
    best_val, best = max(scored, key=lambda t: t[0])
    result = {"study": "h1", "dataset": ds, "select": key, "val_best": best_val,
              "default": default, "tuned": best,
              "test_default": score_maps(test_maps, ds, default),
              "test_tuned": score_maps(test_maps, ds, best),
              "grid": [{"val": s, **p} for s, p in scored]}
    d, t = result["test_default"], result["test_tuned"]
    print(f"[h1] {ds} default {default}: aji={d['aji']:.4f} pq={d['pq']:.4f}")
    print(f"[h1] {ds} tuned   {best}: aji={t['aji']:.4f} pq={t['pq']:.4f} "
          f"(d{key}={t[key] - d[key]:+.4f})")
    return result


def run_h2(ds: str, trials: int) -> dict:
    import optuna
    max_train, epochs, default_trials = H2_PROXY[ds]
    trials = trials or default_trials
    _, _, split = next(replicates(ds, [0], [0]))
    pool, val, _ = split
    if val is None:
        pool, val = split_train_val(pool, 0)
    pool = pool[:max_train] if max_train else pool
    val = val[:cfg.val_max]
    nuclei = cfg.kind(ds) == "nuclei"
    train_loader = make_loader(TiledSegDataset(pool, train=True,
                                               use_hv=nuclei and cfg.use_hv), True)
    val_loader = make_loader(TiledSegDataset(val, train=False), False)
    alpha_field = "tversky_alpha_nuclei" if nuclei else "tversky_alpha_gland"
    fields = ("rank", "alpha", "adapter_lr", "decoder_lr", "lambda_B", "lambda_C",
              alpha_field)
    saved = {f: getattr(cfg, f) for f in fields}

    def objective(trial) -> float:
        cfg.rank = trial.suggest_categorical("rank", [4, 8, 16])
        cfg.alpha = 2.0 * cfg.rank
        cfg.adapter_lr = trial.suggest_float("adapter_lr", 2e-5, 3e-4, log=True)
        cfg.decoder_lr = trial.suggest_float("decoder_lr", 1e-4, 2e-3, log=True)
        cfg.lambda_B = trial.suggest_float("lambda_B", 0.0, 0.6)
        cfg.lambda_C = trial.suggest_float("lambda_C", 0.0, 0.3)
        setattr(cfg, alpha_field, trial.suggest_float("tversky_alpha", 0.2, 0.6))
        set_seed(0)
        model = build_model("bjepa_fm", ds)
        try:
            train_model(model, train_loader, val_loader, ds, epochs,
                        tag=f"h2/t{trial.number}")
            return float(evaluate_tiles(model, val_loader, ds)["aji"])
        finally:
            del model
            torch.cuda.empty_cache()
            for f, v in saved.items():
                setattr(cfg, f, v)

    study = optuna.create_study(direction="maximize", study_name=f"{ds}_h2",
                                sampler=optuna.samplers.TPESampler(seed=0),
                                storage=f"sqlite:///{results_path(f'{ds}_h2.db')}",
                                load_if_exists=True)
    study.optimize(objective, n_trials=trials, catch=(Exception,))
    print(f"[h2] {ds} best val AJI {study.best_value:.4f}: {study.best_params}")
    return {"study": "h2", "dataset": ds, "trials": trials, "proxy_epochs": epochs,
            "best_value": study.best_value, "best_params": study.best_params}


def main() -> None:
    ap = argparse.ArgumentParser(description="Tuning studies")
    ap.add_argument("--study", required=True, choices=("h1", "h2"))
    ap.add_argument("--dataset", required=True, choices=("glas", "pannuke", "consep"))
    ap.add_argument("--ckpt", default="", help="trained (b) checkpoint for H1")
    ap.add_argument("--max-test", type=int, default=0)
    ap.add_argument("--trials", type=int, default=0)
    args = ap.parse_args()

    if args.study == "h1":
        if not args.ckpt:
            raise SystemExit("H1 needs --ckpt")
        result = run_h1(args.dataset, args.ckpt, args.max_test)
    else:
        result = run_h2(args.dataset, args.trials)
    path = results_path(f"{args.study}_{args.dataset}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, default=float)
    print(f"written to {path}")


if __name__ == "__main__":
    main()
