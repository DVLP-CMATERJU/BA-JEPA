"""Self-tests: metrics, losses, post-processing, inference, statistics, models.

CPU only. The model section needs Phikon-v2 (downloaded or cached) and is
skipped without it; the checkpoint section needs the run checkpoints
(``BJEPA_CKPT_DIR``, default ``checkpoints/`` in the repository) and is skipped
without them.

    python tests/test_all.py
"""
from __future__ import annotations

import glob
import os
import sys
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bjepa.config import cfg  # noqa: E402
from bjepa.datasets import contour_targets, hv_targets, tile_coords  # noqa: E402
from bjepa.inference import D4_OPS, d4_apply, d4_invert, make_window, tta_ops  # noqa: E402
from bjepa.losses import (SupervisedLoss, boundary_dou, cosine_mask_ratio,  # noqa: E402
                          dice_loss, distance_loss, latent_loss, sample_masks,
                          soft_cldice, tversky_loss)
from bjepa.metrics import (aggregate, aggregated_jaccard, detection_f1, hd95,  # noqa: E402
                           object_dice, object_f1, object_hausdorff, panoptic_quality,
                           pixel_scores, score_image)
from bjepa.models.peft import (DoRALinear, LoRALinear, apply_peft,  # noqa: E402
                               theoretical_adapter_size)
from bjepa.postprocess import hv_to_instances, morph_clean, to_instances  # noqa: E402
from bjepa.stats import bootstrap_ci, holm_correction, mcnemar, wilcoxon  # noqa: E402
from bjepa.train.semi import ema_update, rampup  # noqa: E402

RESULTS = {"pass": 0, "fail": [], "skip": []}
CKPT_DIR = os.environ.get("BJEPA_CKPT_DIR", os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "checkpoints"))


def check(name: str, cond: bool) -> None:
    if cond:
        RESULTS["pass"] += 1
    else:
        RESULTS["fail"].append(name)
        print(f"  FAIL {name}")


def disk(shape, cy, cx, r):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def two_disks(shift=0):
    m = np.zeros((128, 128), np.int32)
    m[disk(m.shape, 40, 40 + shift, 15)] = 1
    m[disk(m.shape, 90, 90 + shift, 15)] = 2
    return m


# --------------------------------------------------------------------------- #
def test_instance_metrics():
    gt = two_disks()
    check("aji identity", abs(aggregated_jaccard(gt, gt) - 1) < 1e-9)
    check("pq identity", abs(panoptic_quality(gt, gt)["pq"] - 1) < 1e-5)
    check("object dice identity", abs(object_dice(gt, gt) - 1) < 1e-9)
    check("object f1 identity", abs(object_f1(gt, gt)["f1"] - 1) < 1e-5)
    perm = np.where(gt == 1, 7, np.where(gt == 2, 3, 0))
    check("aji label-invariant", abs(aggregated_jaccard(gt, perm) - 1) < 1e-9)
    merged = (gt > 0).astype(np.int32)
    check("merge lowers aji", aggregated_jaccard(gt, merged) < 0.6)
    check("merge lowers pq", panoptic_quality(gt, merged)["pq"] < 0.5)
    check("merge keeps pixel dice",
          abs(pixel_scores(merged > 0, gt > 0)["dice"] - 1) < 1e-9)
    empty = np.zeros_like(gt)
    check("aji empty pred", aggregated_jaccard(gt, empty) == 0.0)
    check("pq empty pred", panoptic_quality(gt, empty)["pq"] == 0.0)
    a = np.zeros((10, 10), np.int32)
    a[:, :5] = 1
    b = np.zeros_like(a)
    b[:, :4] = 1
    check("aji hand value 40/50", abs(aggregated_jaccard(a, b) - 0.8) < 1e-6)
    shifted = two_disks(6)
    pq = panoptic_quality(gt, shifted)
    check("pq = dq * sq", abs(pq["pq"] - pq["dq"] * pq["sq"]) < 1e-9)
    row = score_image(gt, shifted, shifted > 0, True, (12,))
    check("score_image keys", {"aji", "pq", "bpq", "hd95", "obj_hausdorff"} <= set(row))
    check("aggregate nanmean", aggregate([{"x": 1.0}, {"x": float("nan")}])["x"] == 1.0)


def test_boundary_metrics():
    gt = np.zeros((128, 128), np.int32)
    gt[disk(gt.shape, 64, 50, 20)] = 1
    sh = np.zeros_like(gt)
    sh[disk(gt.shape, 64, 62, 20)] = 1
    oh = object_hausdorff(gt, sh)
    check("obj-haus shifted disk ~ 12", abs(oh - 12) <= 1.0)
    check("hd95 identity 0", hd95(gt > 0, gt > 0) == 0.0)
    check("one object: obj-haus >= hd95", oh >= hd95(sh > 0, gt > 0) - 1e-9)
    check("obj-haus label-invariant", abs(object_hausdorff(gt * 5, sh * 3) - oh) < 1e-9)
    check("obj-haus empty -> nan", np.isnan(object_hausdorff(gt, np.zeros_like(gt))))
    check("hd95 empty -> nan", np.isnan(hd95(np.zeros_like(gt, bool), gt > 0)))
    big = np.zeros((256, 256), np.int32)
    big[disk(big.shape, 100, 100, 60)] = 1
    big[disk(big.shape, 220, 220, 4)] = 2
    pred = big.copy()
    pred[pred == 2] = 0
    pred[disk(big.shape, 220, 208, 4)] = 2
    check("obj-haus is area-weighted", object_hausdorff(big, pred) < 4)
    check("obj-haus nearest-k fallback", np.isfinite(object_hausdorff(big, pred, 16)))


def test_detection():
    gt = two_disks()
    check("det-f1 identity", detection_f1(gt, gt, 12)["tp"] == 2)
    check("det-f1 radius", detection_f1(gt, two_disks(20), 12)["f1"] == 0.0)


def test_postprocess():
    inst = two_disks()
    touching = np.zeros((128, 128), np.int32)
    touching[disk(inst.shape, 64, 45, 20)] = 1
    touching[disk(inst.shape, 64, 83, 20) & (touching == 0)] = 2
    bnd = contour_targets(touching)
    sem = (touching > 0).astype(np.float32)
    out = to_instances(sem, bnd.astype(np.float32), **{
        k: v for k, v in cfg.postproc("consep").items() if k not in ("fill_hole_max", "speck_min")})
    check("watershed splits touching nuclei", len(np.unique(out)) - 1 == 2)
    hv = hv_targets(touching)
    check("hv in [-1, 1]", hv.min() >= -1 and hv.max() <= 1)
    hv_inst = hv_to_instances(sem, hv)
    check("hv read-out splits touching nuclei", len(np.unique(hv_inst)) - 1 == 2)
    check("hv read-out aji high", aggregated_jaccard(touching, hv_inst) > 0.8)
    speck = inst > 0
    speck[5:7, 5:7] = True
    check("morph clean removes specks", not morph_clean(speck, 0, 20)[5, 5])


def test_inference():
    x = np.arange(12).reshape(3, 4)
    check("d4 has 8 ops", len(D4_OPS) == 8 and len(tta_ops("full")) == 8)
    check("d4 inverts", all(np.array_equal(d4_invert(d4_apply(x, o), o), x) for o in D4_OPS))
    check("tta none", tta_ops("none") == ["id"])
    w = make_window(224)
    check("gaussian window peaks at centre", w[112, 112] == w.max() and w[0, 0] < w.max())
    coords = tile_coords(500, 300, 224, 168)
    cover = np.zeros((500, 300), int)
    for y, xx in coords:
        cover[y:y + 224, xx:xx + 224] += 1
    check("tiles cover the image", cover.min() >= 1)


def test_losses():
    torch.manual_seed(0)
    t = torch.from_numpy((two_disks() > 0).astype(np.float32))[None, None]
    good, bad = (t * 20 - 10), -(t * 20 - 10)
    check("dice loss orders", dice_loss(good, t) < dice_loss(bad, t))
    check("tversky loss orders", tversky_loss(good, t, 0.3) < tversky_loss(bad, t, 0.3))
    check("boundary dou orders", boundary_dou(good, t) < boundary_dou(bad, t))
    check("cldice finite", torch.isfinite(soft_cldice(good, t, 3)))
    for ds in ("glas", "consep"):
        for enh in (True, False):
            v = SupervisedLoss(ds, enh)(good, good, t, t)
            check(f"supervised loss {ds} enh={enh}", torch.isfinite(v) and v >= 0)
    hv = torch.from_numpy(hv_targets(two_disks()))[None]
    check("distance loss zero at target", float(distance_loss(hv, hv, t)) < 1e-6)
    check("distance loss positive", float(distance_loss(hv * 0, hv, t)) > 0)
    p = torch.randn(2, 10, 8)
    check("latent loss zero at target", float(latent_loss(p, p, torch.ones(2, 10))) < 0.2)
    rng = np.random.RandomState(0)
    ctx, tgt = sample_masks(0.5, rng)
    check("context and target disjoint", not set(ctx.tolist()) & set(tgt.tolist()))
    check("masks inside the grid", max(ctx.max(), tgt.max()) < cfg.n_tokens)
    check("mask schedule bounds",
          cfg.mask_ratio_lo - 1e-9 <= cosine_mask_ratio(0, 30) <= cfg.mask_ratio_hi + 1e-9)


def test_semi():
    check("rampup ends at 1", abs(rampup(10, 10) - 1) < 1e-9 and rampup(0, 10) < 0.01)
    s, t = torch.nn.BatchNorm1d(3), torch.nn.BatchNorm1d(3)
    with torch.no_grad():
        s.weight.fill_(2.0)
        s.running_mean.fill_(5.0)
    ema_update(t, s, 0.99)
    check("ema moves parameters", abs(float(t.weight[0]) - 1.01) < 1e-6)
    check("ema copies buffers", float(t.running_mean[0]) == 5.0)


def test_peft():
    torch.manual_seed(0)
    base = torch.nn.Linear(16, 16)
    x = torch.randn(4, 16)
    for cls in (LoRALinear, DoRALinear):
        m = cls(base, 4, 8.0)
        check(f"{cls.__name__} starts at identity", torch.allclose(m(x), base(x), atol=1e-5))
    check("eq. params = 1.67 M",
          round(theoretical_adapter_size(96, 1024, 1024, 8, "dora") / 1e6, 2) == 1.67)
    net = torch.nn.Module()
    net.blk = torch.nn.Module()
    net.blk.attention = torch.nn.Module()
    net.blk.attention.query = torch.nn.Linear(4, 4)
    net.blk.fc = torch.nn.Linear(4, 4)
    check("apply_peft wraps attention only", apply_peft(net, "dora", 2, 4.0) == 1
          and isinstance(net.blk.attention.query, DoRALinear))


def test_stats():
    rng = np.random.RandomState(0)
    a = rng.rand(30)
    check("wilcoxon detects shift", wilcoxon(a + 0.2, a)["p"] < 1e-3)
    lo, hi = bootstrap_ci(a)[1:]
    check("bootstrap ci brackets mean", lo <= a.mean() <= hi)
    adj, reject = holm_correction([0.01, 0.04, 0.03])
    check("holm adjusts", adj == [0.03, 0.06, 0.06] and reject == [True, False, False])
    check("mcnemar no discordance", mcnemar(a, a, 0.5)["p"] == 1.0)


def phikon_available() -> bool:
    try:
        from transformers import AutoConfig
        AutoConfig.from_pretrained(cfg.backbone)
        return True
    except Exception:
        return False


def test_models():
    if not phikon_available():
        RESULTS["skip"].append("models (Phikon-v2 unavailable)")
        return
    from bjepa.models import build_model
    expected = [("phikon", "glas", {}, 303.4, 0.002), ("bjepa_fm", "glas", {}, 310.7, 7.37),
                ("bjepa_fm", "consep", {}, 311.0, 7.67),
                ("bjepa_fm", "glas", {"regime": "lora"}, 310.6, 7.28),
                ("bjepa_fm", "glas", {"regime": "full"}, 309.1, 309.1)]
    for method, ds, kw, total, trainable in expected:
        r = build_model(method, ds, **kw).report()
        check(f"{method}/{ds}/{kw} total {total} M", abs(r["total_M"] - total) < 0.1)
        check(f"{method}/{ds}/{kw} trainable {trainable} M",
              round(r["trainable_M"], 3 if trainable < 1 else 2 if trainable < 100 else 1) == trainable)
        if method == "bjepa_fm" and not kw:
            check("96 adapted projections", r["n_adapted"] == 96)


def test_checkpoints():
    if not (os.path.isdir(CKPT_DIR) and phikon_available()):
        RESULTS["skip"].append(f"checkpoints ({CKPT_DIR} or Phikon-v2 unavailable)")
        return
    from bjepa.models import build_model, model_from_checkpoint
    adapters = glob.glob(os.path.join(CKPT_DIR, "*", "bjepa_state", "stage1_ssl",
                                      "adapted_phikon.pt"))
    if adapters:
        n = build_model("bjepa_fm_ssl", "glas", adapter_path=adapters[0]).encoder
        check("B-JEPA adapter loads", n.n_adapted == 96)
    for pattern, method, ds, want in (("GlaS/keep_ckpts/qa_phikon.ckpt", "phikon", "glas", "probe"),
                                      ("ConSep/keep_ckpts/qd_bjepa_fm_mix.ckpt", "bjepa_fm",
                                       "consep", "dora")):
        path = os.path.join(CKPT_DIR, pattern)
        if not os.path.exists(path):
            RESULTS["skip"].append(pattern)
            continue
        m = model_from_checkpoint(path, method, ds)
        check(f"{pattern} loads as {want}", m.regime == want)
        if want == "dora":
            check(f"{pattern} has distance head", m.hv_head is not None)


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        print(fn.__name__, flush=True)
        try:
            fn()
        except Exception:
            RESULTS["fail"].append(f"{fn.__name__} raised")
            traceback.print_exc()
    print(f"\n{RESULTS['pass']} passed, {len(RESULTS['fail'])} failed, "
          f"{len(RESULTS['skip'])} skipped")
    for s in RESULTS["skip"]:
        print(f"  skipped: {s}")
    return 1 if RESULTS["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
