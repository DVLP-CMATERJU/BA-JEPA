#!/usr/bin/env python
"""Stage 0 — PREP (run once, GPU).

Tile -> Macenko stain-norm -> TRC tissue mask -> cache (Phikon-v2 embeddings +
H-edge boundary target).  Resumable in shards; the caches are device-independent
and mounted read-only by every later stage.

Kaggle:
    Accelerator = GPU.  Attach the repo (as a Utility Script / Dataset) and the
    (initially empty) state Dataset.  Then in a cell:
        !python stage0_prep.py
    Save Version (Commit) at session end; update the `bjepa-v31-state` Dataset.

Env knobs (optional):
    BJEPA_TILE_MODE = hf | folder | synthetic     (default hf)
    BJEPA_MAX_TILES = 20000                        (cache size cap)
    BJEPA_TILE_FOLDER = /kaggle/input/...          (for folder mode)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bjepa.caching import run_stage0
from bjepa.config import cfg
from bjepa.data import TileSource
from bjepa.runtime import device_info


def main():
    print(f"[stage0] device: {device_info()}")
    print(f"[stage0] state_root: {cfg.state_root}")
    print(f"[stage0] tile mode: {cfg.tile_source_mode}  cap: {cfg.cache_max_tiles}")
    src = TileSource()
    print(f"[stage0] tile source size: {len(src)}")
    res = run_stage0(src)
    print(f"[stage0] DONE: {res}")
    print(f"[stage0] caches at: {cfg.stage0_cache}")


if __name__ == "__main__":
    main()
