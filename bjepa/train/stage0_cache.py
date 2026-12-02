"""Stage 0: scan unlabelled tiles once and cache every stage-1 target.

Each TCGA-UT tile is Macenko-normalised; tiles under 10% tissue are dropped;
the rest store the frozen backbone's 196 output tokens, the boundary target of
Eq. (bh) and the tissue mask of Eq. (trc). Resumable shard by shard.

Layout (``cfg.cache_dir``), identical to the runs:
    phikon_emb.fp16.memmap   (N, 196, 1024)
    h_edge.u8.memmap         (N, 196)
    trc_mask.u8.memmap       (N, 196)
    tile_index.parquet       cache_row, src_index, tissue_fraction
    macenko_reference.npy    the reference tile
    cache_meta.json          {"n_cached", "capacity"}
    done_shards.json         {"counter", "scanned"}
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch

from ..config import DEVICE, cfg
from ..datasets.loaders import TileSource
from ..datasets.tiles import to_tensor
from ..models.encoder import FoundationEncoder
from ..stain import boundary_target, prime_normalizer, resize_tile, tissue_mask

SHARD = 2000


def _memmap(path: Path, shape, dtype) -> np.memmap:
    return np.memmap(path, dtype=dtype, mode="r+" if path.exists() else "w+", shape=shape)


def read_meta(root: Optional[str] = None) -> Dict:
    p = Path(root or cfg.cache_dir) / "cache_meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def build_cache(source: Optional[TileSource] = None, capacity: Optional[int] = None,
                root: Optional[str] = None) -> Dict[str, int]:
    out = Path(root or cfg.cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    src = source or TileSource()
    capacity = min(len(src), capacity or cfg.ssl_tiles)
    n, d = cfg.n_tokens, cfg.embed_dim
    emb = _memmap(out / "phikon_emb.fp16.memmap", (capacity, n, d), np.float16)
    bh = _memmap(out / "h_edge.u8.memmap", (capacity, n), np.uint8)
    trc = _memmap(out / "trc_mask.u8.memmap", (capacity, n), np.uint8)

    state_path = out / "done_shards.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"counter": 0, "scanned": 0}
    counter, scanned = state["counter"], state["scanned"]
    index_path = out / "tile_index.parquet"
    rows = pd.read_parquet(index_path).to_dict("records") if index_path.exists() else []

    ref_path = out / "macenko_reference.npy"
    if ref_path.exists():
        ref = np.load(ref_path)
    else:
        ref = resize_tile(src.get(0))
        np.save(ref_path, ref)
    norm = prime_normalizer(ref)

    if counter >= capacity:
        _write_meta(out, counter, capacity)
        return {"n_cached": counter, "capacity": capacity}

    teacher = FoundationEncoder().to(DEVICE).eval()
    while counter < capacity and scanned < len(src):
        imgs, bhs, trcs, srcs, fracs = [], [], [], [], []
        end = min(scanned + SHARD, len(src))
        for s in range(scanned, end):
            norm_u8, hema = norm.normalize(src.get(s))
            mask = tissue_mask(norm_u8)
            frac = float(mask.mean())
            if frac < cfg.min_tissue:
                continue
            imgs.append(norm_u8)
            bhs.append(boundary_target(hema).reshape(-1))
            trcs.append(mask.reshape(-1).astype(np.uint8))
            srcs.append(s)
            fracs.append(frac)
            if counter + len(imgs) >= capacity:
                break
        scanned = end if counter + len(imgs) < capacity else s + 1

        if imgs:
            tokens = []
            for b in range(0, len(imgs), cfg.cache_batch):
                x = torch.stack([to_tensor(t) for t in imgs[b:b + cfg.cache_batch]]).to(DEVICE)
                with torch.no_grad():
                    tokens.append(teacher.tokens(x).float().cpu().numpy().astype(np.float16))
            k = len(imgs)
            emb[counter:counter + k] = np.concatenate(tokens)
            bh[counter:counter + k] = (np.stack(bhs) >= 0.5).astype(np.uint8)
            trc[counter:counter + k] = np.stack(trcs)
            rows += [{"cache_row": counter + j, "src_index": int(srcs[j]),
                      "tissue_fraction": float(fracs[j])} for j in range(k)]
            counter += k

        emb.flush()
        bh.flush()
        trc.flush()
        pd.DataFrame(rows).to_parquet(index_path, index=False)
        state_path.write_text(json.dumps({"counter": counter, "scanned": scanned}))
        _write_meta(out, counter, capacity)
        print(f"[stage0] cached {counter}/{capacity} (scanned {scanned}/{len(src)})", flush=True)

    _write_meta(out, counter, capacity)
    return {"n_cached": counter, "capacity": capacity}


def _write_meta(out: Path, n_cached: int, capacity: int) -> None:
    (out / "cache_meta.json").write_text(json.dumps({"n_cached": n_cached, "capacity": capacity}))


class CachedSSLDataset(torch.utils.data.Dataset):
    """Stage-1 items: the normalised tile (and its stain-jittered copy) plus the
    cached latent, boundary and tissue rows."""

    def __init__(self, source: TileSource, root: Optional[str] = None,
                 jitter: bool = False) -> None:
        self.root = Path(root or cfg.cache_dir)
        meta = read_meta(str(self.root))
        if not meta:
            raise FileNotFoundError(f"no stage-0 cache in {self.root}; run build_cache first")
        self.n_cached = int(meta["n_cached"])
        self.index = pd.read_parquet(self.root / "tile_index.parquet").reset_index(drop=True)
        self.src = source
        self.jitter = jitter
        self.norm = prime_normalizer(np.load(self.root / "macenko_reference.npy"))
        self._maps = None

    def _open(self):
        n, d, k = self.n_cached, cfg.n_tokens, cfg.embed_dim
        self._maps = (np.memmap(self.root / "phikon_emb.fp16.memmap", np.float16, "r", shape=(n, d, k)),
                      np.memmap(self.root / "h_edge.u8.memmap", np.uint8, "r", shape=(n, d)),
                      np.memmap(self.root / "trc_mask.u8.memmap", np.uint8, "r", shape=(n, d)))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        if self._maps is None:
            self._open()
        row = self.index.iloc[i]
        r = int(row["cache_row"])
        norm_u8, _ = self.norm.normalize(self.src.get(int(row["src_index"])))
        img = to_tensor(norm_u8)
        img_jit = (to_tensor(self.norm.stain_jitter(norm_u8, cfg.stain_jitter_sigma))
                   if self.jitter else img)
        emb, bh, trc = self._maps
        return {"img": img, "img_jit": img_jit,
                "target": torch.from_numpy(np.asarray(emb[r], np.float32)),
                "bh": torch.from_numpy(np.asarray(bh[r], np.float32)),
                "trc": torch.from_numpy(np.asarray(trc[r], np.float32))}
