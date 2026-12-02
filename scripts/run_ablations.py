"""Ablations (decoder, instance head, adaptation strategy, one-factor ablations).

Each study changes one factor of configuration (b) and keeps everything else.

    decoder  segformer | unet | cellvta     (b) and (c)       decoder table
    hv       on | off                       nuclei            instance-head table
    peft     dora | lora | full             enhanced loss off on PanNuke   adaptation-strategy table
    rank     4 | 8 | 16, alpha = 2r         CoNSeP            ablation table
    stain    randstainna | none             CoNSeP            ablation table
    loss     enhanced on | off                                ablation table
    tta      full | none                    GlaS              ablation table

    python scripts/run_ablations.py --study decoder --dataset glas
"""
from __future__ import annotations

import argparse

from _common import (cfg, csv_list, done, eval_kwargs, load_results, record,
                     replicates, results_path, table)
from bjepa.train import run_cell

STUDIES = {
    "decoder": [dict(decoder=d) for d in ("segformer", "unet", "cellvta")],
    "hv": [dict(use_hv=True), dict(use_hv=False)],
    "peft": [dict(regime=r) for r in ("dora", "lora", "full")],
    "rank": [dict(rank=r, alpha=2.0 * r) for r in (4, 8, 16)],
    "stain": [dict(stain="randstainna"), dict(stain="none")],
    "loss": [dict(enhanced=True), dict(enhanced=False)],
    "tta": [dict(tta="full"), dict(tta="none")],
}
METHODS = {"decoder": ("bjepa_fm", "bjepa_fm_ssl")}


def label(setting: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in setting.items() if k != "alpha")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ablation studies")
    ap.add_argument("--study", required=True, choices=sorted(STUDIES))
    ap.add_argument("--dataset", required=True, choices=("glas", "pannuke", "consep"))
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--folds", default="0")
    args = ap.parse_args()

    ds = args.dataset
    if args.study == "hv" and cfg.kind(ds) != "nuclei":
        raise SystemExit("the distance head applies to nuclei only")
    store = results_path("ablations.jsonl")
    rows = load_results(store)
    fixed = dict(enhanced=False) if args.study == "peft" and ds == "pannuke" else {}

    for fold, seed, split in replicates(ds, csv_list(args.seeds, int),
                                        csv_list(args.folds, int)):
        for method in METHODS.get(args.study, ("bjepa_fm",)):
            for setting in STUDIES[args.study]:
                tag = label(setting)
                key = dict(dataset=ds, study=args.study, setting=tag, method=method,
                           fold=fold, seed=seed)
                if done(rows, **key):
                    continue
                kw = {**fixed, **setting}
                stain = kw.pop("stain", None)
                tta = kw.pop("tta", None)
                previous = cfg.stain_aug
                cfg.stain_aug = stain or previous
                try:
                    out = run_cell(ds, method, split, seed=seed, fold=fold,
                                   ops=["id"] if tta == "none" else None,
                                   **kw, **eval_kwargs(ds))
                finally:
                    cfg.stain_aug = previous
                rows.append(record(store, out, study=args.study, setting=tag))

    print(f"\nABLATION {args.study} -- {ds}")
    table([r for r in load_results(store)
           if r["dataset"] == ds and r["study"] == args.study],
          ("method", "setting"), ("dice", "object_dice", "aji", "pq"))


if __name__ == "__main__":
    main()
