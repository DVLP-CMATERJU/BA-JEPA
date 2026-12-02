#!/usr/bin/env python
"""Phase 0 — PREP: cache TCGA tiles -> Phikon-v2 features + H-edge boundary targets.

Uses the SAME proven Stage-0 caching from ``bjepa.caching.run_stage0`` (shard-
resumable, device-independent memmaps).  This wrapper adds the scale-up overrides,
cross-session restore, a clear banner, a disk-size estimate (so you don't blow the
20 GB /kaggle/working budget), the commit hint, and — new in B-JEPA_ENGINE —
**safe in-place cache EXTENSION**: if you raise ``BJEPA_MAX_TILES`` above what is
already cached (e.g. reuse a stored 25k cache and grow to 40k), the existing
memmaps are extended in place so the 25k Phikon forward passes are NOT recomputed.

Run standalone:   python phase0_prep.py [--smoke]
Or via:           python run_all.py --phases 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from bjepa_locator import ensure_importable

ensure_importable()

from bjepa.caching import run_stage0          # noqa: E402
from bjepa.config import N_TOKENS, TEACHER_DIM, cfg  # noqa: E402
from bjepa.data import TileSource              # noqa: E402
from bjepa.runtime import device_info          # noqa: E402

from config_seg import apply_ssl_overrides     # noqa: E402
from progress import banner                    # noqa: E402
from state_sync import commit_hint, restore_state  # noqa: E402

# bytes-per-tile-row for each cache memmap (must match bjepa.caching layout)
_ROW_BYTES = {
    "phikon_emb.fp16.memmap": N_TOKENS * TEACHER_DIM * 2,   # float16
    "h_edge.u8.memmap": N_TOKENS * 1,                       # uint8
    "trc_mask.u8.memmap": N_TOKENS * 1,                     # uint8
}


def _est_cache_gb(n_tiles: int) -> float:
    per_tile = sum(_ROW_BYTES.values())
    return n_tiles * per_tile / 1e9


def _ensure_cache_capacity(target: int) -> None:
    """If a cache exists but is smaller than ``target``, extend the memmap files
    in place (truncate UP, zero-filling the new region) and bump the recorded
    capacity, so ``run_stage0`` resumes from ``counter`` and caches only the NEW
    tiles.  No-op for a fresh cache (run_stage0 creates it) or when target <=
    existing capacity (the existing cache is reused as-is)."""
    out = Path(cfg.stage0_cache)
    meta_p = out / "cache_meta.json"
    if not meta_p.exists():
        return                                  # fresh -> run_stage0 will create
    try:
        meta = json.loads(meta_p.read_text())
    except Exception:
        return
    old_cap = int(meta.get("capacity", meta.get("n_cached", 0)))
    n_cached = int(meta.get("n_cached", 0))
    if target <= old_cap:
        if n_cached < old_cap:
            print(f"[phase0] reusing existing cache ({n_cached}/{old_cap} cached); "
                  "will continue filling it.", flush=True)
        else:
            print(f"[phase0] reusing existing FULL cache ({n_cached} tiles).",
                  flush=True)
        return
    # extend each memmap file up to the new capacity (preserve existing rows)
    extended = []
    for name, row_bytes in _ROW_BYTES.items():
        p = out / name
        if not p.exists():
            continue
        want = target * row_bytes
        cur = p.stat().st_size
        if cur < want:
            with open(p, "r+b") as f:
                f.truncate(want)               # extend; new bytes are zero
            extended.append(name)
    meta["capacity"] = target
    meta_p.write_text(json.dumps(meta))
    # done_shards keeps counter (=n_cached) + scanned; run_stage0 continues there.
    print(f"[phase0] EXTENDED cache capacity {old_cap} -> {target} "
          f"(kept {n_cached} cached rows; extended {extended}).", flush=True)


def _stage_cache_into_working(meta_read: Path) -> None:
    """Copy a committed (input-dataset) cache into working when we are about to
    BUILD/EXTEND, so existing tiles are preserved (run_stage0 resumes from the
    counter rather than recomputing).  No-op if the cache is already in working,
    or nothing is committed."""
    working_meta = Path(cfg.stage0_cache) / "cache_meta.json"
    if working_meta.exists():
        return                                  # already staged in working
    src_dir = meta_read.parent
    if not meta_read.exists() or src_dir == Path(cfg.stage0_cache):
        return                                  # nothing committed / already working
    import shutil
    dst_dir = Path(cfg.stage0_cache)
    dst_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in src_dir.iterdir():
        if f.is_file() and not (dst_dir / f.name).exists():
            shutil.copy2(f, dst_dir / f.name)
            n += 1
    print(f"[phase0] staged committed cache into working ({n} file(s)) so it is "
          "extended, not rebuilt.", flush=True)


def run(smoke: bool = False) -> dict:
    apply_ssl_overrides(cfg, smoke=smoke)
    restore_state(cfg)
    cfg.ensure_dirs()
    banner("PHASE 0 — TCGA prep / teacher cache",
           device=device_info(), state_root=cfg.state_root,
           tile_mode=cfg.tile_source_mode, target_tiles=cfg.cache_max_tiles,
           est_cache_size=f"~{_est_cache_gb(cfg.cache_max_tiles):.1f} GB",
           register_tokens=cfg.register_tokens)
    if _est_cache_gb(cfg.cache_max_tiles) > 18 and not smoke:
        print(f"[phase0] WARNING: target cache ~{_est_cache_gb(cfg.cache_max_tiles):.1f} GB "
              "may exceed the 20 GB /kaggle/working budget. Lower BJEPA_MAX_TILES "
              "if the commit fails (Kaggle precache ceiling ~50k tiles).", flush=True)

    # Decide via resolve_read so the committed cache is seen even when it was NOT
    # copied into working (BJEPA_RESTORE_CACHE=0).  A full cache -> skip the tile
    # source entirely: for tile_source_mode='hf' constructing it would load the
    # GATED dakomura/tcga-ut dataset (needs HF token + terms), which a pure RESUME
    # must never need.  (Fix for "resume crashed in Phase 0 even though the cache
    # exists" — the skip now also works without copying the 10 GB cache.)
    meta_read = Path(cfg.resolve_read("stage0_cache/cache_meta.json"))
    n_cached_in = 0
    if meta_read.exists():
        try:
            n_cached_in = int(json.loads(meta_read.read_text()).get("n_cached", 0))
        except Exception:
            n_cached_in = 0
    if n_cached_in >= cfg.cache_max_tiles:
        print(f"[phase0] cache already full ({n_cached_in}/{cfg.cache_max_tiles}) "
              f"at {meta_read.parent} -> skipping tile source + teacher "
              "(no TCGA/HF access needed).", flush=True)
        commit_hint(cfg)
        return {"n_cached": n_cached_in, "capacity": n_cached_in}

    # Need to BUILD or EXTEND -> stage the (partial) committed cache into working
    # first so run_stage0 resumes from the counter instead of rebuilding (which
    # would hit TCGA again).  No-op if already in working / nothing committed.
    _stage_cache_into_working(meta_read)
    _ensure_cache_capacity(cfg.cache_max_tiles)

    src = TileSource()
    print(f"[phase0] tile source size: {len(src)}  (caching up to "
          f"{cfg.cache_max_tiles})", flush=True)
    res = run_stage0(src)
    print(f"[phase0] DONE: cached {res['n_cached']}/{res['capacity']} tiles "
          f"-> {cfg.stage0_cache}", flush=True)
    commit_hint(cfg)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="tiny cache (~600 tiles) to validate plumbing fast")
    run(smoke=ap.parse_args().smoke)
