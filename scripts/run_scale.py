"""Scale threshold.

The 22M student, from scratch and after B-JEPA pre-training
(``scripts/run_pretrain.py --target student``), fine-tuned with DoRA and a
SegFormer head for 80 epochs. The 307M column is ladder configuration (a).

    python scripts/run_scale.py --dataset glas
"""
from __future__ import annotations

import argparse
import os

from _common import (cfg, csv_list, done, load_results, record, replicates,
                     results_path, table)
from bjepa.train import run_cell


def main() -> None:
    ap = argparse.ArgumentParser(description="Scale threshold")
    ap.add_argument("--dataset", required=True, choices=("glas", "pannuke", "consep"))
    ap.add_argument("--methods", default="scratch,bjepa")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--folds", default="0")
    args = ap.parse_args()

    ds = args.dataset
    store = results_path("scale.jsonl")
    rows = load_results(store)
    methods = csv_list(args.methods)
    if "bjepa" in methods and not os.path.exists(cfg.student_path):
        raise SystemExit(f"no pre-trained student at {cfg.student_path}")

    for fold, seed, split in replicates(ds, csv_list(args.seeds, int),
                                        csv_list(args.folds, int)):
        for method in methods:
            if done(rows, dataset=ds, method=method, fold=fold, seed=seed):
                continue
            rows.append(record(store, run_cell(ds, method, split, seed=seed, fold=fold)))

    ladder = [r for r in load_results(results_path("ladder.jsonl"))
              if r["dataset"] == ds and r["method"] == "phikon"]
    print(f"\nSCALE THRESHOLD -- {ds}")
    table([r for r in load_results(store) if r["dataset"] == ds] + ladder,
          ("method",), ("dice", "aji", "pq"))


if __name__ == "__main__":
    main()
