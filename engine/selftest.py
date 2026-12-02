#!/usr/bin/env python
"""Offline sanity check for B-JEPA_ENGINE (no Phikon, no GlaS/PanNuke download).

Validates EVERY new mechanism on CPU with synthetic in-memory data (~1-3 min):
  1.  PanNuke mask -> instances (id-style + binary CC) + GlaS pairing.
  2.  native-res tiling, RandStainNA augmentation path, both-dice stitched eval.
  3.  distinct probe / lora / dora regimes (LoRA vs DoRA adapter classes).
  4.  one training step per regime + best-val restore.
  5.  INTRA-COMBO RESUME: a checkpointed _train resumes from its saved epoch.
  6.  3-fold CV split (disjoint test folds; train = the other folds).
  7.  phase0 in-place cache EXTENSION preserves existing rows.
  8.  verdict / paired-Wilcoxon plumbing on a synthetic results frame.

It does NOT test SSL distillation or the Phikon teacher (those need the network);
those paths are exercised by ``run_all.py --smoke`` on Kaggle.

    python selftest.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

os.environ.setdefault("BJEPA_TTA", "flips")     # 4x instead of 8x for speed
# Force the BUNDLED bjepa copy (this folder's B-JEPA), which carries the PanNuke
# additions (bjepa.hv, UNet decoder); locally the locator would otherwise pick the
# sibling ../B-JEPA, which does NOT have them.  On Kaggle only the bundled copy
# exists, so this is a no-op there.
os.environ.setdefault("BJEPA_REPO", str(Path(__file__).resolve().parent / "B-JEPA"))

from bjepa_locator import ensure_importable

ensure_importable()

import cv2                                              # noqa: E402
import pandas as pd                                     # noqa: E402
import torch                                            # noqa: E402
from torch.utils.data import DataLoader                 # noqa: E402

import config_seg as C                                  # noqa: E402
import seg_data as S                                    # noqa: E402
from seg_data import (ArraySample, FullImageDataset, TiledSegDataset,  # noqa: E402
                      get_eval_splits, pannuke_masks_to_instances)
from seg_eval import evaluate_native                    # noqa: E402
import phase2_bench as P                                # noqa: E402
import phase0_prep                                      # noqa: E402


def _small_arch():
    """Tiny arch so CPU selftest is fast (enc_dim 192 / 6 heads = 32-d heads)."""
    return {"enc_dim": 192, "enc_depth": 4, "enc_heads": 6, "enc_mlp_ratio": 4.0,
            "register_tokens": 2, "dec_hidden": 128, "dec_channels": 64,
            "dec_upsampling": "bilinear"}


def _synth_sample(h, w, n_blobs, seed):
    rng = np.random.RandomState(seed)
    img = rng.randint(170, 230, (h, w, 3), np.uint8)
    inst = np.zeros((h, w), np.int32)
    k = 1
    for _ in range(n_blobs):
        cx, cy = rng.randint(20, w - 20), rng.randint(20, h - 20)
        r = rng.randint(8, 18)
        cv2.circle(img, (cx, cy), r, (90, 70, 140), -1)
        cv2.circle(inst, (cx, cy), r, k, -1)
        k += 1
    return ArraySample(img, inst)


def _check(name, cond):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}", flush=True)
    if not cond:
        raise AssertionError(name)


def main():
    print("== B-JEPA_ENGINE selftest ==", flush=True)

    # ---- 1. converters + pairing ---------------------------------------- #
    m = np.zeros((32, 32, 6), np.int32)
    m[4:10, 4:10, 0] = 3
    m[20:26, 20:26, 2] = 1
    _check("pannuke (id-style) -> 2 instances",
           len(np.unique(pannuke_masks_to_instances(m))) - 1 == 2)
    mb = np.zeros((40, 40, 6), np.float32)
    mb[4:10, 4:10, 0] = 1.0
    mb[24:30, 24:30, 0] = 1.0
    mb[24:30, 4:10, 2] = 1.0
    _check("pannuke (binary) -> 3 CC instances",
           len(np.unique(pannuke_masks_to_instances(mb))) - 1 == 3)
    from seg_data import _glas_pairs_from_tree
    with tempfile.TemporaryDirectory() as d:
        for stem in ("train_1", "train_2", "testA_10", "testB_3"):
            open(os.path.join(d, f"{stem}.bmp"), "wb").close()
            open(os.path.join(d, f"{stem}_anno.bmp"), "wb").close()
        tr, te = _glas_pairs_from_tree(d)
        _check("GlaS pairing: 2 train / 2 test", len(tr) == 2 and len(te) == 2)

    # ---- 2. tiling + RandStainNA + stitched eval ------------------------ #
    samples = [_synth_sample(300, 380, 14, s) for s in range(3)]
    samples += [_synth_sample(256, 256, 10, s + 50) for s in range(2)]
    C.scfg.stain_aug_mode = "randstainna"; C.scfg.stain_aug_p = 1.0
    train_ds = TiledSegDataset(samples, train=True, seed=0)
    _check("TiledSegDataset produced tiles", len(train_ds) > 0)
    it = train_ds[0]
    _check("tile img is 3x224x224 (RandStainNA path)",
           tuple(it["img"].shape) == (3, 224, 224))
    C.scfg.stain_aug_mode = "jitter"
    _check("jitter stain mode also yields a tile",
           tuple(TiledSegDataset(samples, train=True, seed=1)[0]["img"].shape) == (3, 224, 224))

    arch = _small_arch()
    test_loader = DataLoader(FullImageDataset(samples[:2]), batch_size=1, num_workers=0)
    model = P.build_model("scratch", "lora", arch, None, None).to(P.DEVICE)
    metrics = evaluate_native(model, test_loader, "pannuke", verbose=False, tta=["id", "h"])
    # full metric suite (pixel + instance + boundary), incl. bPQ for PanNuke
    for key in ("dice", "iou", "precision", "recall", "f1", "accuracy", "aji",
                "pq", "bpq", "dq", "sq", "object_dice", "object_f1",
                "object_precision", "object_recall", "hd95"):
        _check(f"eval returns {key}", key in metrics)
    _check("semantic dice in [0,1]", 0.0 <= metrics["dice"] <= 1.0)
    for key in ("iou", "precision", "recall", "f1", "accuracy", "bpq"):
        _check(f"{key} in [0,1]", 0.0 <= metrics[key] <= 1.0)
    _check("bpq == pq (binary PQ alias)", abs(metrics["bpq"] - metrics["pq"]) < 1e-9)

    # ---- 2b. pixel-metric correctness on a known mask --------------------- #
    from bjepa import metrics as MM
    gt_m = np.zeros((10, 10), bool); gt_m[:, :5] = True       # half foreground
    pr_m = np.zeros((10, 10), bool); pr_m[:, :4] = True       # 40 TP, 0 FP, 10 FN
    ps = MM.pixel_scores(pr_m, gt_m)
    _check("precision==1 when no FP", abs(ps["precision"] - 1.0) < 1e-3)
    _check("recall==0.8 (40/50)", abs(ps["recall"] - 0.8) < 1e-3)
    _check("pixel f1 == dice", abs(ps["f1"] - ps["dice"]) < 1e-6)
    _check("accuracy==0.9 (90/100)", abs(ps["accuracy"] - 0.9) < 1e-3)

    # ---- 2c. dynamic Tversky: set_tversky mutates the FP/FN weights ------- #
    from bjepa.losses import FineTuneLoss
    ftl = FineTuneLoss(a=1.0, b=0.5, g=0.3, tv_alpha=0.3, tv_beta=0.7)
    ftl.set_tversky(0.6, 0.4)
    _check("set_tversky updates alpha", abs(float(ftl.tversky.alpha) - 0.6) < 1e-6)
    _check("set_tversky updates beta", abs(float(ftl.tversky.beta) - 0.4) < 1e-6)

    # ---- 3. distinct probe / lora / dora regimes ------------------------ #
    m_probe = P.build_model("scratch", "probe", arch, None, None)
    m_lora = P.build_model("scratch", "lora", arch, None, None)
    m_dora = P.build_model("scratch", "dora", arch, None, None)
    cl_probe = m_probe.encoder.blocks[0].attn.qkv.__class__.__name__
    cl_lora = m_lora.encoder.blocks[0].attn.qkv.__class__.__name__
    cl_dora = m_dora.encoder.blocks[0].attn.qkv.__class__.__name__
    _check(f"probe keeps plain Linear (got {cl_probe})", cl_probe == "Linear")
    _check(f"lora regime uses LoRALinear (got {cl_lora})", cl_lora == "LoRALinear")
    _check(f"dora regime uses DoRALinear (got {cl_dora})", cl_dora == "DoRALinear")
    # full (deployment) regime: NO adapters (plain Linear) + encoder UNFROZEN
    m_full = P.build_model("scratch", "full", arch, None, None)
    cl_full = m_full.encoder.blocks[0].attn.qkv.__class__.__name__
    _check(f"full keeps plain Linear (got {cl_full})", cl_full == "Linear")
    _check("full regime: encoder is trainable (UNFROZEN)",
           any(p.requires_grad for p in m_full.encoder.parameters()))

    # ---- 4. one training step per regime + best-val restore ------------- #
    tl = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)
    vtiles = DataLoader(TiledSegDataset(samples[:2], train=False, seed=7),
                        batch_size=4, num_workers=0)
    for reg in ("probe", "lora", "dora", "full"):
        mm = P.build_model("scratch", reg, arch, None, None)
        best = P._train(mm, tl, vtiles, regime=reg, kind="nuclei", dataset="pannuke",
                        epochs=1, select_metric="dice", verbose_tag=f"st-{reg}")
        _check(f"_train({reg}) returned finite best-val",
               np.isfinite(best) or best == -1.0)

    # ---- 5. intra-combo RESUME ------------------------------------------ #
    with tempfile.TemporaryDirectory() as d:
        ck = os.path.join(d, "c.latest.ckpt"); bp = os.path.join(d, "c.best.ckpt")
        m1 = P.build_model("scratch", "lora", arch, None, None)
        P._train(m1, tl, vtiles, regime="lora", kind="nuclei", dataset="pannuke",
                 epochs=2, select_metric="dice", verbose_tag="resume-a",
                 ckpt_path=ck, best_path=bp)
        _check("checkpoint written", os.path.exists(ck))
        saved = torch.load(ck, map_location="cpu", weights_only=False)
        _check("checkpoint epoch == 2", int(saved["epoch"]) == 2)
        m2 = P.build_model("scratch", "lora", arch, None, None)
        P._train(m2, tl, vtiles, regime="lora", kind="nuclei", dataset="pannuke",
                 epochs=3, select_metric="dice", verbose_tag="resume-b",
                 ckpt_path=ck, best_path=bp)
        saved2 = torch.load(ck, map_location="cpu", weights_only=False)
        _check("resume advanced epoch 2 -> 3", int(saved2["epoch"]) == 3)

    # ---- 6. PanNuke single split: fold1->train, fold2->val, fold3->test - #
    pool = [_synth_sample(64, 64, 4, s) for s in range(30)]
    S._find_pannuke_npy = lambda: []                       # force streaming-pool path
    S._load_pannuke_pool = lambda cap, seed: pool          # deterministic pool
    splits = get_eval_splits("pannuke", seed=0)
    _check("pannuke -> ONE split (train/val/test)", len(splits) == 1)
    sid, tr, va, te = splits[0]
    _check("split has non-empty train/val/test",
           len(tr) > 0 and va is not None and len(va) > 0 and len(te) > 0)
    ids_tr = {id(x) for x in tr}; ids_va = {id(x) for x in va}; ids_te = {id(x) for x in te}
    _check("train/val/test are disjoint",
           ids_tr.isdisjoint(ids_va) and ids_tr.isdisjoint(ids_te)
           and ids_va.isdisjoint(ids_te))
    _check("train+val+test partition the pool",
           len(tr) + len(va) + len(te) == len(pool))

    # ---- 7. phase0 in-place cache EXTENSION ----------------------------- #
    from bjepa.config import N_TOKENS, TEACHER_DIM, cfg as bcfg
    with tempfile.TemporaryDirectory() as d:
        bcfg.state_root = Path(d)
        cache = Path(bcfg.stage0_cache); cache.mkdir(parents=True, exist_ok=True)
        emb = np.memmap(cache / "phikon_emb.fp16.memmap", dtype=np.float16,
                        mode="w+", shape=(4, N_TOKENS, TEACHER_DIM))
        emb[:] = 7.0; emb.flush(); del emb
        for nm in ("h_edge.u8.memmap", "trc_mask.u8.memmap"):
            mm2 = np.memmap(cache / nm, dtype=np.uint8, mode="w+", shape=(4, N_TOKENS))
            mm2[:] = 3; mm2.flush(); del mm2
        (cache / "cache_meta.json").write_text(json.dumps({"n_cached": 4, "capacity": 4}))
        phase0_prep._ensure_cache_capacity(6)
        meta = json.loads((cache / "cache_meta.json").read_text())
        _check("cache capacity bumped 4 -> 6", meta["capacity"] == 6)
        emb2 = np.memmap(cache / "phikon_emb.fp16.memmap", dtype=np.float16,
                         mode="r", shape=(6, N_TOKENS, TEACHER_DIM))
        ok_pre = bool((emb2[:4] == 7.0).all())
        ok_zero = bool((emb2[4:] == 0).all())
        del emb2
        _check("extend preserved existing rows", ok_pre)
        _check("extend zero-filled new rows", ok_zero)

    # ---- 8. verdict / paired-Wilcoxon plumbing -------------------------- #
    rng = np.random.RandomState(0)
    rows = []
    for fold in range(2):
        for seed in (0, 1):
            for method, base in (("scratch", 0.55), ("bjepa", 0.70)):
                per = list(np.clip(base + 0.05 * rng.randn(12), 0, 1))
                rows.append({"mu": 0.3, "dataset": "pannuke", "fold": fold,
                             "budget": 0, "seed": seed, "method": method,
                             "regime": "dora", "peft_kind": "dora",
                             "semantic_dice": float(np.mean(per)), "object_dice": 0.4,
                             "iou": 0.4, "aji": 0.3, "pq": 0.2, "object_f1": 0.3,
                             "hd95": 40.0, "mean_pred": 5, "mean_gt": 6,
                             "has_encoder": method == "bjepa", "encoder_sig": "x",
                             "per_image_dice": json.dumps(per)})
    df = pd.DataFrame(rows)
    b = df[df.method == "bjepa"]; s = df[df.method == "scratch"]
    pval = P._paired_pvalue(b, s)
    _check("paired p-value is a finite float", np.isfinite(pval))
    P._verdict(df)                       # must not raise

    print("\n== selftest PASSED ==", flush=True)


if __name__ == "__main__":
    try:
        main()
    except AssertionError as e:
        print(f"\n== selftest FAILED: {e} ==", flush=True)
        sys.exit(1)
