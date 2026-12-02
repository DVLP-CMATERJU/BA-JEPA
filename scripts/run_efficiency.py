"""Measured footprint.

Parameters, GFLOPs, batch-1 latency per 224 px tile and peak memory
(training step / inference) for each configuration.

    python scripts/run_efficiency.py
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from _common import cfg
from bjepa.config import DEVICE
from bjepa.models import build_model
from bjepa.models.peft import theoretical_adapter_size

CONFIGS = [
    ("(a) frozen probe", dict(method="phikon", dataset="glas")),
    ("(b) DoRA + U-Net", dict(method="bjepa_fm", dataset="glas", use_hv=False)),
    ("(b) + distance head", dict(method="bjepa_fm", dataset="consep", use_hv=True)),
    ("(c) pre-adapted adapter", dict(method="bjepa_fm_ssl", dataset="glas", use_hv=False)),
    ("Low-rank adaptation", dict(method="bjepa_fm", dataset="glas", use_hv=False,
                                 regime="lora")),
    ("Full fine-tuning", dict(method="bjepa_fm", dataset="glas", use_hv=False,
                              regime="full")),
]


def gflops(model, x) -> float:
    from torch.utils.flop_counter import FlopCounterMode
    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad():
        model(x)
    return counter.get_total_flops() / 1e9


@torch.no_grad()
def latency_ms(model, x, warmup: int = 3, runs: int = 20) -> float:
    for _ in range(warmup):
        model(x)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(runs):
        model(x)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return 1000.0 * (time.perf_counter() - t0) / runs


def memory_gb(model, x):
    if DEVICE.type != "cuda":
        return float("nan"), float("nan")
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sem, bnd, hv = model(x)
    (sem.mean() + bnd.mean() + (hv.mean() if hv is not None else 0)).backward()
    train = torch.cuda.max_memory_allocated() / 1e9
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        model(x)
    return train, torch.cuda.max_memory_allocated() / 1e9


def profile(name: str, kw: dict) -> dict:
    model = build_model(**kw).to(DEVICE)
    info = model.report()
    x = torch.randn(1, 3, cfg.tile, cfg.tile, device=DEVICE)
    model.train()
    train_gb, infer_gb = memory_gb(model, x)
    model.eval()
    row = {"config": name, "total_M": round(info["total_M"], 1),
           "trainable_M": round(info["trainable_M"], 3),
           "trainable_pct": round(info["trainable_pct"], 4),
           "gflops": round(gflops(model, x), 1), "latency_ms": round(latency_ms(model, x)),
           "train_gb": round(train_gb, 2), "infer_gb": round(infer_gb, 2)}
    del model
    torch.cuda.empty_cache()
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description="Efficiency profile")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rows = []
    for name, kw in CONFIGS:
        rows.append(profile(name, kw))
        print(rows[-1], flush=True)

    adapter = theoretical_adapter_size(cfg.n_projections, cfg.embed_dim, cfg.embed_dim,
                                       cfg.rank, "dora")
    print(f"\nEq. (params): {cfg.n_projections} x [{cfg.rank}({cfg.embed_dim}+"
          f"{cfg.embed_dim}) + {cfg.embed_dim}] = {adapter / 1e6:.2f} M "
          f"({adapter * 4 / 1e6:.1f} MB)")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(rows, fh, indent=2)


if __name__ == "__main__":
    main()
