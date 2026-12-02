"""Full-label ladder.

(a) probe, (b) supervised DoRA, (c) B-JEPA-initialised DoRA under one fixed
setting. GlaS and CoNSeP: seeds 0, 1, 2. PanNuke: folds 0, 1, 2 at seed 0.

    python scripts/run_ladder.py --dataset glas
    python scripts/run_ladder.py --dataset pannuke --folds 0,1,2
"""
from __future__ import annotations

import argparse

from _common import (cfg, csv_list, done, eval_kwargs, load_results, record,
                     replicates, results_path, table)
from bjepa.train import run_cell


def main() -> None:
    ap = argparse.ArgumentParser(description="Full-label ladder")
    ap.add_argument("--dataset", required=True, choices=("glas", "pannuke", "consep"))
    ap.add_argument("--methods", default="phikon,bjepa_fm,bjepa_fm_ssl")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--folds", default="0,1,2")
    ap.add_argument("--save-ckpts", action="store_true")
    args = ap.parse_args()

    ds = args.dataset
    store = results_path("ladder.jsonl")
    rows = load_results(store)
    print(cfg.summary(), flush=True)
    for fold, seed, split in replicates(ds, csv_list(args.seeds, int),
                                        csv_list(args.folds, int)):
        for method in csv_list(args.methods):
            key = dict(dataset=ds, method=method, fold=fold, seed=seed)
            if done(rows, **key):
                continue
            ckpt = (results_path(f"ckpts/{ds}_{method}_f{fold}_s{seed}.ckpt")
                    if args.save_ckpts else None)
            out = run_cell(ds, method, split, seed=seed, fold=fold, save_to=ckpt,
                           **eval_kwargs(ds))
            rows.append(record(store, out))

    print(f"\nFULL-LABEL LADDER -- {ds}")
    table([r for r in load_results(store) if r["dataset"] == ds], ("method",))
    print(f"rows in {store}")


if __name__ == "__main__":
    main()
