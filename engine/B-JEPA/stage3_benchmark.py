#!/usr/bin/env python
"""Stage 3 — FINE-TUNE + BENCHMARK (per dataset, GPU).

For each {MoNuSeg, CoNSeP, GlaS, CRAG} x label-budget {4,8,16,all} x >=3 seeds:
  * build TCGA-pretrained encoder + decoder + boundary head warm-started from the
    SSL B-JEPA head;
  * train BOTH regimes — frozen probe (PRIMARY) and LoRA-PEFT secondary (low-rank
    adapters in attention; encoder base frozen — replaces LLRD + freeze->unfreeze);
  * restore the best-val checkpoint, evaluate on the TEST split;
  * reference rows: scratch (random encoder) and Phikon teacher linear-probe.
Results accumulate in results.parquet (resumable: done combos are skipped).
Verdict: seed-averaged primary-metric gain (B-JEPA vs scratch) + paired Wilcoxon.

Env knobs (all optional; default = synthetic smoke run):
    BJEPA_DATASETS=monuseg,glas        BJEPA_BUDGETS=8,0
    BJEPA_SEEDS=0,1,2                   BJEPA_REGIMES=probe,lora
    BJEPA_METHODS=scratch,bjepa,phikon
    BJEPA_<DS>_TRAIN_IMG / _TRAIN_MASK / _TEST_IMG / _TEST_MASK  (real data dirs)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bjepa.bench import (BENCH_KIND, BENCH_PRIMARY, evaluate, make_loader, train_seg)
from bjepa.config import cfg
from bjepa.data import (IMAGENET_MEAN, IMAGENET_STD, SegDataset, discover_pairs)
from bjepa.models.boundary import BoundaryAuxHead
from bjepa.models.segmodel import build_segmodel, default_arch
from bjepa.runtime import DEVICE, device_info
from bjepa.seeding import seed_everything


# --------------------------------------------------------------------------- #
# config resolution                                                            #
# --------------------------------------------------------------------------- #
def _envlist(key, default):
    v = os.environ.get(key, "")
    return v.split(",") if v else default


def load_arch_and_encoder():
    p = Path(cfg.resolve_read("stage2_optuna/pareto_arch.json"))
    if p.exists():
        arch = json.loads(p.read_text())["arch"]
        print(f"[stage3] using Optuna arch from {p}")
    else:
        arch = default_arch()
        print("[stage3] no pareto_arch.json -> default arch")
    enc_payload = None
    ep = Path(cfg.resolve_read("stage1_ssl/encoder_final.pt"))
    if ep.exists():
        enc_payload = torch.load(ep, map_location="cpu", weights_only=False)
        print(f"[stage3] loaded SSL encoder from {ep}")
        # v3.1.2 — make the seg encoder's register count match the pretrained
        # encoder so trained registers transfer (and scratch matches bjepa for a
        # fair comparison).  Falls back to the arch/Optuna value if absent.
        ssl_reg = enc_payload.get("arch", {}).get("register_tokens")
        if ssl_reg is not None:
            arch["register_tokens"] = int(ssl_reg)
    else:
        print("[stage3] WARNING: no SSL encoder -> 'bjepa' rows will use random init")
    return arch, enc_payload


def make_aux(enc_payload):
    if enc_payload is None:
        return None
    pred_dim = enc_payload.get("arch", {}).get("pred_dim", cfg.pred_dim)
    aux = BoundaryAuxHead(pred_dim)
    try:
        aux.load_state_dict(enc_payload["bjepa_aux"])
    except Exception:
        return None
    return aux


# --------------------------------------------------------------------------- #
# data                                                                         #
# --------------------------------------------------------------------------- #
def get_bench_data(dataset: str, budget: int, seed: int):
    ds = dataset.upper()
    timg = os.environ.get(f"BJEPA_{ds}_TRAIN_IMG", "")
    tmask = os.environ.get(f"BJEPA_{ds}_TRAIN_MASK", "")
    teimg = os.environ.get(f"BJEPA_{ds}_TEST_IMG", "")
    temask = os.environ.get(f"BJEPA_{ds}_TEST_MASK", "")

    if timg and tmask and teimg and temask:
        train_pairs = discover_pairs(timg, tmask)
        test_pairs = discover_pairs(teimg, temask)
        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(train_pairs))
        n_val = max(1, len(train_pairs) // 5)
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
        val_pairs = [train_pairs[i] for i in val_idx]
        tr_pairs = [train_pairs[i] for i in tr_idx]
        if budget and budget > 0:
            tr_pairs = [tr_pairs[i] for i in
                        sorted(np.random.RandomState(seed).permutation(len(tr_pairs))[:budget])]
        train = SegDataset(pairs=tr_pairs, train=True)
        val = SegDataset(pairs=val_pairs, train=False)
        test = SegDataset(pairs=test_pairs, train=False)
    else:
        n = budget if (budget and budget > 0) else 24
        train = SegDataset(mode="synthetic", n_synth=n, train=True, seed=seed)
        val = SegDataset(mode="synthetic", n_synth=8, train=False, seed=seed + 100)
        test = SegDataset(mode="synthetic", n_synth=12, train=False, seed=seed + 200)
    return (make_loader(train, cfg.ft_batch, True),
            make_loader(val, cfg.ft_batch, False),
            make_loader(test, cfg.ft_batch, False))


# --------------------------------------------------------------------------- #
# Phikon teacher linear-probe reference (Part 6.5 Step 6)                      #
# --------------------------------------------------------------------------- #
class PhikonProbe(nn.Module):
    def __init__(self):
        super().__init__()
        from bjepa.teacher import PhikonTeacher
        self.teacher = PhikonTeacher()
        self.sem = nn.Conv2d(cfg.teacher_dim, 1, 1)
        self.bnd = nn.Conv2d(cfg.teacher_dim, 1, 1)
        # buffers -> move with .to(DEVICE) (so does the teacher submodule's): the
        # whole probe is single-device after one .to(), no cuda/cpu mismatch.
        self.register_buffer("_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer("_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1),
                             persistent=False)

    def set_encoder_trainable(self, flag):  # teacher always frozen
        return

    def dec_and_heads_params(self):
        return list(self.sem.parameters()) + list(self.bnd.parameters())

    def forward(self, x):
        # SegDataset gives ImageNet-normalised input; undo it to [0,1] for teacher
        x01 = (x * self._std.to(x.device) + self._mean.to(x.device)).clamp(0, 1)
        tok = self.teacher.get_targets(x01)                 # B×196×1024
        g = cfg.grid
        feat = tok.transpose(1, 2).reshape(x.size(0), cfg.teacher_dim, g, g)
        sem = F.interpolate(self.sem(feat), size=(cfg.img_size, cfg.img_size),
                            mode="bilinear", align_corners=False)
        bnd = F.interpolate(self.bnd(feat), size=(cfg.img_size, cfg.img_size),
                            mode="bilinear", align_corners=False)
        return sem, bnd


# --------------------------------------------------------------------------- #
# run a single (dataset, budget, seed, method, regime)                         #
# --------------------------------------------------------------------------- #
def build_model(method, regime, arch, enc_payload, aux):
    if method == "phikon":
        return PhikonProbe()
    enc_state = enc_payload["encoder"] if (method == "bjepa" and enc_payload) else None
    warm = method == "bjepa"
    return build_segmodel(arch, regime=regime, encoder_state=enc_state,
                          bjepa_aux=aux if warm else None, warm_start=warm)


def run_combo(dataset, budget, seed, method, regime, arch, enc_payload, aux):
    seed_everything(seed)
    epochs = cfg.probe_epochs if regime == "probe" else cfg.ft_epochs
    train_loader, val_loader, test_loader = get_bench_data(dataset, budget, seed)
    model = build_model(method, regime, arch, enc_payload, aux).to(DEVICE)

    tag = f"{dataset}_{budget}_{seed}_{method}_{regime}"
    ckpt = str(cfg.stage3_dir / f"{tag}.latest.ckpt")
    best = str(cfg.stage3_dir / f"{tag}.best.ckpt")
    delta = 0.1 if BENCH_KIND[dataset] == "nuclei" else 0.0
    train_seg(model, train_loader, val_loader, regime=regime, dataset=dataset,
              arch=arch, epochs=epochs, ckpt_path=ckpt, best_path=best,
              delta_bending=delta)

    kind = BENCH_KIND[dataset]
    test_metrics = evaluate(model, test_loader, kind, tta=cfg.eval_tta)   # v3.1.2 TTA (test only)
    primary = BENCH_PRIMARY[dataset]
    per_img = test_metrics["_per_image"][primary]
    row = {"dataset": dataset, "budget": budget, "seed": seed, "method": method,
           "regime": regime, "primary_metric": primary,
           "primary": test_metrics[primary],
           "dice": test_metrics["dice"], "iou": test_metrics["iou"],
           "aji": test_metrics["aji"], "pq": test_metrics["pq"],
           "object_dice": test_metrics["object_dice"],
           "object_f1": test_metrics["object_f1"], "hd95": test_metrics["hd95"],
           "per_image_primary": json.dumps([float(x) for x in per_img])}
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return row


# --------------------------------------------------------------------------- #
# verdict                                                                      #
# --------------------------------------------------------------------------- #
def verdict(df: pd.DataFrame):
    from scipy.stats import wilcoxon
    print("\n==================== VERDICT (B-JEPA vs scratch) ====================")
    for (dataset, regime, budget), g in df.groupby(["dataset", "regime", "budget"]):
        b = g[g.method == "bjepa"]; s = g[g.method == "scratch"]
        if b.empty or s.empty:
            continue
        gain = b["primary"].mean() - s["primary"].mean()
        # paired Wilcoxon on pooled per-image primary scores (seed 0 pairing)
        try:
            bp = np.array(json.loads(b.iloc[0]["per_image_primary"]))
            sp = np.array(json.loads(s.iloc[0]["per_image_primary"]))
            n = min(len(bp), len(sp))
            p = wilcoxon(bp[:n], sp[:n]).pvalue if n > 1 and np.any(bp[:n] != sp[:n]) else 1.0
        except Exception:
            p = float("nan")
        win = "WIN" if (gain > 0 and p < 0.05) else "-"
        print(f"  {dataset:8s} {regime:5s} budget={budget:>3}  "
              f"d_{b.iloc[0]['primary_metric']}={gain:+.4f}  p={p:.4f}  {win}")
    print("=====================================================================\n")


def main():
    cfg.ensure_dirs()
    print(f"[stage3] device: {device_info()}")
    arch, enc_payload = load_arch_and_encoder()
    aux = make_aux(enc_payload)

    datasets = _envlist("BJEPA_DATASETS", list(cfg.bench_datasets))
    budgets = [int(x) for x in _envlist("BJEPA_BUDGETS", [str(b) for b in cfg.label_budgets])]
    seeds = [int(x) for x in _envlist("BJEPA_SEEDS", [str(s) for s in cfg.seeds])]
    regimes = _envlist("BJEPA_REGIMES", ["probe", "lora"])
    methods = _envlist("BJEPA_METHODS", ["scratch", "bjepa"])

    results_path = cfg.stage3_dir / "results.parquet"
    if results_path.exists():
        df = pd.read_parquet(results_path)
        rows = df.to_dict("records")
    else:
        rows = []
    done = {(r["dataset"], r["budget"], r["seed"], r["method"], r["regime"]) for r in rows}

    for dataset in datasets:
        for budget in budgets:
            for seed in seeds:
                for method in methods:
                    for regime in regimes:
                        if method == "phikon" and regime != "probe":
                            continue            # teacher probe is frozen-only
                        key = (dataset, budget, seed, method, regime)
                        if key in done:
                            print(f"[stage3] skip done {key}")
                            continue
                        print(f"[stage3] RUN {key}")
                        try:
                            row = run_combo(dataset, budget, seed, method, regime,
                                            arch, enc_payload, aux)
                        except Exception as e:
                            print(f"[stage3] FAILED {key}: {e}")
                            continue
                        rows.append(row)
                        pd.DataFrame(rows).to_parquet(results_path, index=False)
                        print(f"[stage3]   primary={row['primary']:.4f} "
                              f"dice={row['dice']:.4f} hd95={row['hd95']:.3f}")

    df = pd.DataFrame(rows)
    if not df.empty:
        verdict(df)
    print(f"[stage3] DONE. results -> {results_path}")


if __name__ == "__main__":
    main()
