#!/usr/bin/env python
"""Orchestrate Phase 0 -> 1 -> 2 in one go (the single command for Kaggle).

Modes:
  --smoke   ~10-min end-to-end plumbing check (tiny cache + few SSL epochs + 1 combo)
  --mini    DEFAULT: reuse a stored encoder/cache + the FULL Phase-2 grid
            (probe+lora+dora x scratch+bjepa x multi-seed x PanNuke 3-fold CV)
  --full    same grid but heavier (more seeds/budgets via BJEPA_* env)

Phase selection:
  --phases 0,1,2   (default)   run any subset, e.g. --phases 2 to only benchmark

FM grid (DEFAULT methods = phikon,bjepa_fm,bjepa_fm_ssl; regimes = dora):
  Phikon-v2 is the BACKBONE the B-JEPA boundary objective adapts .
    phikon       (a) frozen Phikon + 1-conv probe — the reference
    bjepa_fm     (b) Phikon + DoRA + boundary head, supervised seg (Step 1; no SSL)
    bjepa_fm_ssl (c) (b) + B-JEPA boundary-aware SSL adaptation of Phikon (Step 2)
  Step 2 needs a one-time SSL adaptation run first:
    BJEPA_SSL_BACKBONE=phikon python phase1_ssl.py     # -> stage1_ssl/adapted_phikon.pt
  The mu-sweep (BJEPA_MU_SWEEP=0,0.3) gives the boundary-objective ablation for (c).

Scale / sweep (env, all optional):
  BJEPA_MAX_TILES=40000      grow the encoder cache (Phase 0 extends in place)
  BJEPA_SSL_EPOCHS=100       resume a stored epoch-60 student encoder -> 100
  BJEPA_FM_SSL_EPOCHS=30     Step-2 Phikon-adaptation epochs (lighter; FM is pre-trained)
  BJEPA_MU_SWEEP=0,0.3       adapt+benchmark Phikon per mu (the (c) boundary ablation)
  BJEPA_METHODS=...,bjepa,scratch      add the 22M-student compute-lean ablation
  BJEPA_REGIMES=dora,full              add full-FM fine-tune (T4-feasible w/ grad-ckpt)

Everything is resumable: re-running continues where the last session stopped
(Phase 0 by shard, Phase 1 by epoch checkpoint per mu, Phase 2 by combo AND
mid-combo by checkpoint), and on a fresh Kaggle session the committed state
Dataset is restored first.

RECOMMENDED Kaggle usage: 'Save & Run All (Commit)' so it runs headless for the
full 9 h budget and survives a closed laptop — do NOT babysit it interactively.
"""
from __future__ import annotations

import argparse
import time

from bjepa_locator import ensure_importable

ensure_importable()

from config_seg import mu_list, scfg            # noqa: E402
from progress import banner, fmt_dur            # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--smoke", action="store_true")
    g.add_argument("--mini", action="store_true")
    g.add_argument("--full", action="store_true")
    ap.add_argument("--phases", default="0,1,2",
                    help="comma list of phases to run (default 0,1,2)")
    args = ap.parse_args()

    smoke = args.smoke
    mode = "smoke" if smoke else "full" if args.full else "mini"
    phases = [p.strip() for p in args.phases.split(",") if p.strip()]

    banner("B-JEPA_ENGINE — run_all", mode=mode, phases=",".join(phases),
           mu_sweep=[f"{m:g}" for m in mu_list()],
           datasets=",".join(scfg.datasets), regimes=",".join(scfg.regimes),
           methods=",".join(scfg.methods))
    t0 = time.time()

    if "0" in phases:
        import phase0_prep
        phase0_prep.run(smoke=smoke)

    if "1" in phases:
        import phase1_ssl
        phase1_ssl.run(smoke=smoke)

    if "2" in phases:
        import phase2_bench
        phase2_bench.run(mode=mode)

    print(f"\n[run_all] ALL DONE in {fmt_dur(time.time() - t0)}.", flush=True)


if __name__ == "__main__":
    main()
