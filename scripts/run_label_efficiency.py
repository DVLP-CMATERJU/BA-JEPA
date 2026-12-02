"""Label efficiency.

At each budget K the labelled images are the first K of a seed permutation of
the training pool; the rest is the unlabelled pool. Supervised arms on GlaS and
CoNSeP keep the subset in dataset order with a per-seed validation carve; the
PanNuke matched arm keeps the co-training permutation order.

    arms   sup   (b) supervised on the same K images
           ssl   (c) B-JEPA-initialised, K images            low-label table
           semi  (d) Mean-Teacher co-training                co-training table
           semi_ssl (d') co-training from the B-JEPA adapter, enhanced loss off on GlaS

Grids:
    glas     --budgets 8,16,0  (low_label: 4,8,16,0)  --seeds 0,1,2
    consep   --budgets 4,8,16,0                         --seeds 0,1,2
    pannuke  --budgets 16,64,0 (pool capped at 800/400, fold 0)

    python scripts/run_label_efficiency.py --dataset glas --arms sup,semi
"""
from __future__ import annotations

import argparse

from _common import (cfg, csv_list, done, load_results, record, replicates,
                     results_path, table)
from bjepa.train import run_cell, run_semi_cell

PANNUKE_CAPS = (800, 400)
SEMI_METHOD = {"semi": "bjepa_fm_semi", "semi_ssl": "bjepa_fm_semi_ssl"}
SUP_METHOD = {"sup": "bjepa_fm", "ssl": "bjepa_fm_ssl"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Label-efficiency studies")
    ap.add_argument("--dataset", required=True, choices=("glas", "pannuke", "consep"))
    ap.add_argument("--budgets", default="8,16,0", help="0 = the whole pool")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--arms", default="sup,semi")
    args = ap.parse_args()

    ds = args.dataset
    store = results_path("label_efficiency.jsonl")
    rows = load_results(store)
    caps = PANNUKE_CAPS if ds == "pannuke" else (0, 0)
    arms = csv_list(args.arms)
    print(cfg.summary(), flush=True)

    for fold, _, split in replicates(ds, [0], [0], *caps):
        for budget in csv_list(args.budgets, int):
            for seed in csv_list(args.seeds, int):
                for arm in arms:
                    method = SUP_METHOD.get(arm) or SEMI_METHOD[arm]
                    key = dict(dataset=ds, method=method, budget=budget, seed=seed)
                    if done(rows, **key):
                        continue
                    if arm in SUP_METHOD:
                        out = run_cell(ds, method, split, seed=seed, fold=fold,
                                       budget=budget,
                                       keep_order=ds != "pannuke")
                    else:
                        enhanced = False if arm == "semi_ssl" and ds == "glas" else None
                        out = run_semi_cell(ds, split, budget, seed, method=method,
                                            enhanced=enhanced)
                    rows.append(record(store, out, fold=fold))

    print(f"\nLABEL EFFICIENCY -- {ds}")
    table([r for r in load_results(store) if r["dataset"] == ds],
          ("budget", "method"), ("object_dice", "aji", "pq"))


if __name__ == "__main__":
    main()
