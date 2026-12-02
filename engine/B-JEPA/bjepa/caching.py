"""Stage 0 — tile -> Macenko -> TRC -> cache (Phikon emb + H-edge + TRC mask).

Writes device-independent files (Execution Plan §6, Stage 0): the expensive
Phikon forward pass is computed ONCE and frozen.  Resumable in shards via a
``done_shards.json`` marker so a killed session never recomputes a finished shard.

Cache layout (under cfg.stage0_cache):
    phikon_emb.fp16.memmap   (N, 196, 1024)  float16   SALT targets
    h_edge.u8.memmap         (N, 196)         uint8     B-JEPA targets (0/1)
    trc_mask.u8.memmap       (N, 196)         uint8     tissue masks (0/1)
    tile_index.parquet       cache_row, src_index, tissue_fraction
    macenko_reference.npy    the reference tile the normalizer was fit on
    cache_meta.json          {"n_cached": N, "capacity": C}
    done_shards.json         {"counter": k, "done": [...], "scanned": s}
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .boundary_gt import h_edge_target
from .config import N_TOKENS, TEACHER_DIM, cfg
from .data import TileSource, _resize_uint8
from .stain import get_normalizer
from .teacher import PhikonTeacher, teacher_from_uint8
from .trc import tissue_fraction, trc_mask


def _open_memmap(path: Path, shape, dtype):
    mode = "r+" if path.exists() else "w+"
    return np.memmap(path, dtype=dtype, mode=mode, shape=shape)


def run_stage0(tile_source: TileSource | None = None, device=None) -> dict:
    from .runtime import DEVICE
    device = device or DEVICE
    cfg.ensure_dirs()
    out = cfg.stage0_cache
    src = tile_source or TileSource()

    capacity = min(len(src), cfg.cache_max_tiles)
    if capacity <= 0:
        raise RuntimeError("tile source is empty")

    emb = _open_memmap(out / "phikon_emb.fp16.memmap", (capacity, N_TOKENS, TEACHER_DIM), np.float16)
    bh_mm = _open_memmap(out / "h_edge.u8.memmap", (capacity, N_TOKENS), np.uint8)
    trc_mm = _open_memmap(out / "trc_mask.u8.memmap", (capacity, N_TOKENS), np.uint8)

    # --- resume bookkeeping ------------------------------------------------ #
    state_path = out / "done_shards.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
    else:
        state = {"counter": 0, "done": [], "scanned": 0}
    counter = state["counter"]
    scanned = state["scanned"]

    index_path = out / "tile_index.parquet"
    if index_path.exists():
        rows = pd.read_parquet(index_path).to_dict("records")
    else:
        rows = []

    # --- fit + persist the Macenko reference (once) ------------------------ #
    ref_path = out / "macenko_reference.npy"
    if ref_path.exists():
        ref = np.load(ref_path)
    else:
        ref = src.get(0)
        np.save(ref_path, _resize_uint8(ref))
    normalizer = get_normalizer(device="cpu", reference_uint8=ref)

    if counter >= capacity:
        print(f"[stage0] cache already full ({counter}/{capacity}); nothing to do.")
        _write_meta(out, counter, capacity)
        return {"n_cached": counter, "capacity": capacity}

    teacher = PhikonTeacher(device=device)

    pbar = tqdm(total=capacity, initial=counter, desc="stage0 cache")
    shard = cfg.shard_size
    # Scan src indices until the cache is full or src is exhausted.
    while counter < capacity and scanned < len(src):
        buf_imgs, buf_bh, buf_trc, buf_src, buf_tf = [], [], [], [], []
        shard_end = min(scanned + shard, len(src))
        for s in range(scanned, shard_end):
            raw = src.get(s)
            norm_u8, H = normalizer.normalize(raw)
            tmask = trc_mask(norm_u8)
            tf = tissue_fraction(tmask)
            if tf < cfg.trc_tissue_threshold:
                continue                              # drop near-empty tiles
            be = h_edge_target(H, tau=cfg.h_edge_tau, occupancy=cfg.h_edge_occupancy)
            buf_imgs.append(norm_u8)
            buf_bh.append(be.reshape(-1))
            buf_trc.append(tmask.reshape(-1).astype(np.uint8))
            buf_src.append(s)
            buf_tf.append(tf)
            if counter + len(buf_imgs) >= capacity:
                break
        scanned = shard_end if counter + len(buf_imgs) < capacity else s + 1

        # --- run the (expensive) teacher in mini-batches ------------------ #
        if buf_imgs:
            arr = np.stack(buf_imgs, 0)
            tb = cfg.teacher_batch
            embs = []
            for b in range(0, len(arr), tb):
                x = teacher_from_uint8(arr[b:b + tb]).to(device)
                with torch.no_grad():
                    t = teacher.get_targets(x)        # B×196×1024
                embs.append(t.float().cpu().numpy().astype(np.float16))
            embs = np.concatenate(embs, 0)

            n = len(buf_imgs)
            emb[counter:counter + n] = embs
            bh_mm[counter:counter + n] = (np.stack(buf_bh, 0) >= 0.5).astype(np.uint8)
            trc_mm[counter:counter + n] = np.stack(buf_trc, 0)
            for j in range(n):
                rows.append({"cache_row": counter + j,
                             "src_index": int(buf_src[j]),
                             "tissue_fraction": float(buf_tf[j])})
            counter += n
            pbar.update(n)

        # --- flush + checkpoint after every shard ------------------------- #
        emb.flush(); bh_mm.flush(); trc_mm.flush()
        pd.DataFrame(rows).to_parquet(index_path, index=False)
        state.update({"counter": counter, "scanned": scanned})
        state_path.write_text(json.dumps(state))
        _write_meta(out, counter, capacity)

    pbar.close()
    _write_meta(out, counter, capacity)
    print(f"[stage0] done: cached {counter} tiles (scanned {scanned} src tiles).")
    return {"n_cached": counter, "capacity": capacity}


def _write_meta(out: Path, n_cached: int, capacity: int):
    (out / "cache_meta.json").write_text(json.dumps({"n_cached": n_cached, "capacity": capacity}))


def load_cache_meta() -> dict:
    p = cfg.resolve_read("stage0_cache/cache_meta.json")
    return json.loads(Path(p).read_text())
