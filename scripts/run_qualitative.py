"""Qualitative figures (Figs. qual and cam).

Set A: instance panels for (a)-(d) with per-image AJI, full field and zoom.
Set B: FullGrad strips on the densest 224 px tile, target = GT foreground.

Missing (a) or (d) checkpoints can be trained here with the reference recipe:
(a) a 60-epoch probe at seed 0; (d) Mean-Teacher at K=all, seed 1.

    python scripts/run_qualitative.py --dataset glas \
        --ckpt b=ckpts/qb_bjepa_fm.ckpt --ckpt c=ckpts/qc_bjepa_fm_ssl.ckpt \
        --ckpt d=ckpts/qd_bjepa_fm_mix.ckpt --train-missing
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bjepa.config import DEVICE, cfg  # noqa: E402
from bjepa.datasets import FullImageDataset, pad_to_tile  # noqa: E402
from bjepa.inference import predict_instances  # noqa: E402
from bjepa.metrics import aggregated_jaccard  # noqa: E402
from bjepa.models import model_from_checkpoint  # noqa: E402
from bjepa.train import load_split, prime_stain, run_cell, run_semi_cell  # noqa: E402
from bjepa.viz import (LABELS, attribution, densest_window, panel_set_a,  # noqa: E402
                       pick_images, strip_set_b)

METHOD_OF = {"a": "phikon", "b": "bjepa_fm", "c": "bjepa_fm_ssl", "d": "bjepa_fm"}
PANNUKE_CAPS = (500, 400)
SEMI_BUDGET, SEMI_SEED = 0, 1


def resolve(args, split, out_dir):
    ckpts = dict(kv.split("=", 1) for kv in args.ckpt)
    for k in list(ckpts):
        if k not in LABELS or not os.path.exists(ckpts[k]):
            raise SystemExit(f"bad checkpoint entry {k}={ckpts[k]}")
    missing = [k for k in LABELS if k not in ckpts]
    if args.train_missing:
        if set(missing) - {"a", "d"}:
            raise SystemExit(f"only (a) and (d) can be trained here; missing {missing}")
        keep = os.path.join(out_dir, "keep_ckpts")
        if "a" in missing:
            ckpts["a"] = os.path.join(keep, "qa_phikon.ckpt")
            run_cell(args.dataset, "phikon", split, seed=0, save_to=ckpts["a"])
        if "d" in missing:
            ckpts["d"] = os.path.join(keep, "qd_bjepa_fm_mix.ckpt")
            run_semi_cell(args.dataset, split, SEMI_BUDGET, SEMI_SEED,
                          save_to=ckpts["d"])
        torch.cuda.empty_cache()
    elif missing:
        print(f"[qual] rendering without {missing}", flush=True)
    return {k: ckpts[k] for k in sorted(ckpts)}


def main() -> None:
    ap = argparse.ArgumentParser(description="Qualitative panels and FullGrad strips")
    ap.add_argument("--dataset", required=True, choices=("glas", "pannuke", "consep"))
    ap.add_argument("--ckpt", action="append", default=[], help="letter=path")
    ap.add_argument("--images", type=int, default=6)
    ap.add_argument("--train-missing", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    ds = args.dataset
    out_dir = args.out or os.path.join(cfg.state_root, f"qual_{ds}")
    dirs = {n: os.path.join(out_dir, n) for n in ("setA_panels", "setB_fullgrad", "arrays")}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)

    split = load_split(ds, 0, *PANNUKE_CAPS) if ds == "pannuke" else load_split(ds)
    prime_stain(split)
    test = split[2]
    ckpts = resolve(args, split, out_dir)
    if not ckpts:
        raise SystemExit("no checkpoints to render")

    full = FullImageDataset(test)
    chosen = pick_images([s.load()[1] for s in test], args.images)
    print(f"[qual] test images {chosen}", flush=True)
    cases = {}
    for i in chosen:
        norm, gt, _ = full[i]
        zy, zx, zs = densest_window(gt, cfg.tile)
        sl = (slice(zy, zy + zs), slice(zx, zx + zs))
        raw = pad_to_tile(test[i].load()[0], cfg.tile)
        cases[i] = dict(norm=norm, gt=gt, raw=raw, raw_t=raw[sl], gt_t=gt[sl],
                        norm_t=np.ascontiguousarray(norm[sl]),
                        inst={}, aji={}, cam={}, cam_method={})
        np.save(os.path.join(dirs["arrays"], f"img{i}_gt.npy"), gt.astype(np.int32))

    for k, path in ckpts.items():
        model = model_from_checkpoint(path, METHOD_OF[k], ds).to(DEVICE).eval()
        for i, c in cases.items():
            with torch.no_grad():
                inst = predict_instances(model, c["norm"], ds)["inst"]
            c["inst"][k] = inst
            c["aji"][k] = float(aggregated_jaccard(c["gt"], inst))
            np.save(os.path.join(dirs["arrays"], f"img{i}_{k}_inst.npy"),
                    inst.astype(np.int32))
            if c["gt_t"].max() > 0:
                c["cam"][k], c["cam_method"][k] = attribution(model, c["norm_t"],
                                                              c["gt_t"] > 0)
            print(f"[qual] img{i} ({k}) AJI={c['aji'][k]:.4f} n={int(inst.max())} "
                  f"cam={c['cam_method'].get(k, '-')}", flush=True)
        del model
        torch.cuda.empty_cache()

    manifest = {"dataset": ds, "columns_A": ["image", "gt", "bnd"] + list(ckpts),
                "images": chosen, "checkpoints": ckpts,
                "semi": {"budget": SEMI_BUDGET, "seed": SEMI_SEED},
                "tta": cfg.tta, "cam_target": "gt", "per_image": {}}
    for i, c in cases.items():
        entry = {"aji": c["aji"], "n_gt": int(c["gt"].max()),
                 "cam_method": c["cam_method"],
                 "panel": os.path.basename(panel_set_a(
                     ds, i, c["raw"], c["gt"], c["inst"], c["aji"],
                     os.path.join(dirs["setA_panels"], f"panel_{ds}_img{i}.png")))}
        if c["cam"]:
            entry["fullgrad"] = os.path.basename(strip_set_b(
                ds, i, c["raw_t"], c["gt_t"], c["cam"],
                os.path.join(dirs["setB_fullgrad"], f"fullgrad_{ds}_img{i}.png")))
        manifest["per_image"][str(i)] = entry
    path = os.path.join(out_dir, f"manifest_{ds}.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"[qual] wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
