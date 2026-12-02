"""Paired per-image statistics.

Per-image scores come from a result store (one seed / fold of the ladder) or
from checkpoints scored here. PanNuke is scored on 400 test tiles of fold 0.

    python scripts/run_stats.py --dataset consep
    python scripts/run_stats.py --dataset pannuke --ckpt a=qa.ckpt --ckpt b=qb.ckpt \
        --ckpt c=qc.ckpt --max-test 400
"""
from __future__ import annotations

import argparse
import json
import os

import torch

from _common import cfg, csv_list, load_results, replicates, results_path
from bjepa.config import DEVICE
from bjepa.datasets import FullImageDataset
from bjepa.inference import evaluate_native
from bjepa.models import model_from_checkpoint
from bjepa.stats import compare, format_comparison, mcnemar

METHOD_OF = {"a": "phikon", "b": "bjepa_fm", "c": "bjepa_fm_ssl"}
MCNEMAR_METRIC = {"glas": "aji", "pannuke": "pq", "consep": "aji"}


def from_store(ds: str, store: str, fold: int, seed: int, methods):
    rows = load_results(results_path(store))
    out = {}
    for m in methods:
        hit = [r for r in rows if r["dataset"] == ds and r["method"] == m
               and r.get("fold", 0) == fold and r.get("seed", 0) == seed
               and not r.get("budget")]
        if hit:
            out[m] = hit[-1]["per_image"]
    return out


def from_checkpoints(ds: str, ckpts: dict, max_test: int):
    _, _, split = next(replicates(ds, [0], [0], max_test, max_test))
    items = FullImageDataset(split[2])
    out = {}
    for k, path in sorted(ckpts.items()):
        model = model_from_checkpoint(path, METHOD_OF[k], ds).to(DEVICE)
        out[METHOD_OF[k]] = evaluate_native(model, items, ds)["_per_image"]
        del model
        torch.cuda.empty_cache()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Paired statistics")
    ap.add_argument("--dataset", required=True, choices=("glas", "pannuke", "consep"))
    ap.add_argument("--methods", default="phikon,bjepa_fm,bjepa_fm_ssl")
    ap.add_argument("--metrics", default="dice,aji,pq,object_dice")
    ap.add_argument("--store", default="ladder.jsonl")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", action="append", default=[], help="letter=path")
    ap.add_argument("--max-test", type=int, default=0)
    ap.add_argument("--thresholds", default="0.4,0.5,0.6")
    args = ap.parse_args()

    ds = args.dataset
    methods = csv_list(args.methods)
    scores = (from_checkpoints(ds, dict(kv.split("=", 1) for kv in args.ckpt), args.max_test)
              if args.ckpt else from_store(ds, args.store, args.fold, args.seed, methods))
    methods = [m for m in methods if m in scores]
    if len(methods) < 2:
        raise SystemExit(f"need at least two configurations, found {methods}")
    n = len(scores[methods[0]]["aji"])
    print(f"PAIRED STATISTICS -- {ds}, n={n}  (bootstrap {cfg.bootstrap_iters})")

    report = {"dataset": ds, "n": n, "metrics": {}, "mcnemar": {}}
    for metric in csv_list(args.metrics):
        res = compare({m: scores[m][metric] for m in methods}, metric)
        report["metrics"][metric] = res
        print("\n" + format_comparison(res))

    key = MCNEMAR_METRIC[ds]
    print(f"\nMcNemar on {key}")
    for i, a in enumerate(methods):
        for b in methods[i + 1:]:
            for t in csv_list(args.thresholds, float):
                r = mcnemar(scores[b][key], scores[a][key], t)
                report["mcnemar"][f"{b}_vs_{a}@{t}"] = r
                print(f"  {b} vs {a} tau={t}: {r['n01']}/{r['n10']} p={r['p']:.4f}")

    path = results_path(f"stats_{ds}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=float)
    print(f"\nwritten to {os.path.abspath(path)}")


if __name__ == "__main__":
    main()
