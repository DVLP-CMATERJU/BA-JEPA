"""Shared plumbing for the experiment scripts."""
from __future__ import annotations

import os
import sys
from typing import Dict, Iterator, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bjepa.config import cfg  # noqa: E402
from bjepa.train import (already_done, append_result, load_results,  # noqa: E402
                         load_split, prime_stain, results_path)
from bjepa.train.stage2_supervised import Split  # noqa: E402

DET_RADII = (6, 12, 15, 20)


def csv_list(text: str, cast=str) -> List:
    return [cast(x.strip()) for x in text.split(",") if x.strip()]


def replicates(dataset: str, seeds: Sequence[int], folds: Sequence[int],
               max_train: int = 0, max_test: int = 0) -> Iterator[Tuple[int, int, Split]]:
    """(fold, seed, split) with the stain reference primed for each split.

    GlaS and CoNSeP repeat over seeds on one split; PanNuke repeats over the
    fold rotation at seed 0.
    """
    if dataset == "pannuke":
        for k in folds:
            split = load_split(dataset, k, max_train, max_test)
            prime_stain(split)
            yield k, 0, split
        return
    split = load_split(dataset)
    prime_stain(split)
    for s in seeds:
        yield 0, s, split


def eval_kwargs(dataset: str) -> Dict:
    nuclei = cfg.kind(dataset) == "nuclei"
    return dict(object_hausdorff=True, det_radii=DET_RADII if nuclei else None)


def record(store: str, out: Dict, **extra) -> Dict:
    row = {**out["row"], **extra}
    append_result(store, row, out["per_image"])
    return row


def done(rows: Sequence[Dict], **key) -> bool:
    if already_done(rows, **key):
        print(f"[skip] {key}", flush=True)
        return True
    return False


def table(rows: Sequence[Dict], group: Sequence[str],
          metrics: Sequence[str] = ("dice", "object_dice", "aji", "pq", "hd95")) -> None:
    keys = sorted({tuple(r.get(g) for g in group) for r in rows}, key=str)
    print("  " + "".join(f"{g:<16}" for g in group) + "".join(f"{m:>18}" for m in metrics))
    for key in keys:
        sel = [r for r in rows if tuple(r.get(g) for g in group) == key]
        cells = ""
        for m in metrics:
            v = np.array([r.get(m, np.nan) for r in sel], float)
            sd = f"±{np.nanstd(v, ddof=1):.4f}" if np.sum(~np.isnan(v)) > 1 else ""
            cells += f"{np.nanmean(v):>11.4f}{sd:<7}"
        print("  " + "".join(f"{str(k):<16}" for k in key) + cells + f"  n={len(sel)}")


__all__ = ["cfg", "csv_list", "replicates", "eval_kwargs", "record", "done", "table",
           "load_results", "results_path", "DET_RADII"]
