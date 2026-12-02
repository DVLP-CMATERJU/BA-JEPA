"""Stages 0 and 1 on unlabelled TCGA-UT tiles.

    python scripts/run_pretrain.py --stage cache                   # stage 0
    python scripts/run_pretrain.py --stage ssl --target fm         # adapted_phikon.pt
    python scripts/run_pretrain.py --stage ssl --target student    # encoder_final.pt

The gated TCGA-UT dataset reads its token from HF_TOKEN in the environment.
"""
from __future__ import annotations

import argparse

from _common import cfg
from bjepa.datasets import TileSource
from bjepa.train import build_cache, train_stage1


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 0 cache and stage 1 B-JEPA")
    ap.add_argument("--stage", required=True, choices=("cache", "ssl"))
    ap.add_argument("--target", default="fm", choices=("fm", "student"))
    ap.add_argument("--source", default=cfg.tcga_source, choices=("hf", "folder"))
    ap.add_argument("--tiles", type=int, default=cfg.ssl_tiles)
    ap.add_argument("--mu", type=float, default=cfg.mu)
    args = ap.parse_args()

    source = TileSource(args.source)
    if args.stage == "cache":
        print(build_cache(source, args.tiles))
    else:
        print(train_stage1(args.target, source, mu=args.mu))


if __name__ == "__main__":
    main()
