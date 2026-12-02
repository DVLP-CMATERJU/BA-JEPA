"""End-to-end wiring check on synthetic data, CPU only, no downloads.

A 24-layer, 32-d Dinov2 stands in for Phikon-v2, so every stage runs through
the real code: stage 0 cache, stage 1 (adapter and student), stage 2 for all
ladder rungs, co-training, checkpoint round trip, and both figure sets.
Numbers are meaningless; only the plumbing is checked.

    python scripts/smoke_test.py
"""
from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

from _common import cfg

TMP = tempfile.mkdtemp(prefix="bjepa_smoke_")
cfg.state_root = TMP
cfg.embed_dim = 32
cfg.batch = 2
cfg.eval_batch = 4
cfg.ssl_batch = cfg.student_ssl_batch = 4
cfg.ssl_epochs = cfg.student_ssl_epochs = 1
cfg.student_dim, cfg.student_depth, cfg.student_heads = 32, 4, 2
cfg.dec_hidden, cfg.dec_channels = 16, 16
cfg.pred_dim, cfg.pred_depth, cfg.pred_heads = 16, 1, 2
cfg.stride = 224

from transformers import Dinov2Config, Dinov2Model  # noqa: E402

import bjepa.models.segmodel as segmodel  # noqa: E402
import bjepa.train.stage0_cache as stage0  # noqa: E402
import bjepa.train.stage1_ssl as stage1  # noqa: E402
from bjepa.datasets.loaders import Sample  # noqa: E402
from bjepa.models.encoder import FoundationEncoder  # noqa: E402

TINY = Dinov2Config(hidden_size=32, num_hidden_layers=24, num_attention_heads=2,
                    intermediate_size=64, image_size=224, patch_size=16)


class TinyFM(FoundationEncoder):
    def __init__(self, name=None, grad_checkpointing=False, model=None):
        torch.manual_seed(0)
        super().__init__(name, grad_checkpointing, model or Dinov2Model(TINY))


for mod in (segmodel, stage0, stage1):
    mod.FoundationEncoder = TinyFM


def tissue(seed: int, size: int = 256):
    rng = np.random.RandomState(seed)
    rgb = np.clip(225 + rng.randn(size, size, 3) * 6, 0, 255).astype(np.uint8)
    inst = np.zeros((size, size), np.int32)
    yy, xx = np.mgrid[:size, :size]
    for k in range(1, 15):
        cy, cx = rng.randint(20, size - 20, 2)
        disk = ((yy - cy) ** 2 + (xx - cx) ** 2 <= rng.randint(8, 16) ** 2) & (inst == 0)
        inst[disk] = k
        rgb[disk] = np.clip(np.array([110, 60, 150]) + rng.randn(3) * 10, 0, 255)
    return rgb, inst


class MemSample(Sample):
    def __init__(self, seed: int) -> None:
        self.seed = seed

    @property
    def name(self) -> str:
        return f"syn{self.seed}"

    def load(self):
        return tissue(self.seed)


class MemSource:
    def __len__(self) -> int:
        return 12

    def get(self, i: int) -> np.ndarray:
        return tissue(100 + i, 224)[0]


def check(label: str, cond: bool) -> None:
    print(f"  {'ok ' if cond else 'FAIL'} {label}", flush=True)
    if not cond:
        raise SystemExit(1)


def main() -> int:
    from bjepa.inference import evaluate_native
    from bjepa.models import model_from_checkpoint
    from bjepa.datasets import FullImageDataset
    from bjepa.train import build_cache, prime_stain, run_cell, run_semi_cell, train_stage1
    from bjepa.viz import attribution, densest_window, panel_set_a, strip_set_b

    split = ([MemSample(s) for s in range(6)], None, [MemSample(s) for s in (10, 11)])
    prime_stain(split)
    print(f"workdir {TMP}")

    print("[stage 0]")
    meta = build_cache(MemSource(), 8)
    check("cache filled", meta["n_cached"] > 0)

    print("[stage 1]")
    check("adapter exported", os.path.exists(train_stage1("fm", MemSource())))
    check("student exported", os.path.exists(train_stage1("student", MemSource())))

    print("[stage 2]")
    ckpts = {}
    for ds, methods in (("glas", ("phikon", "bjepa_fm", "bjepa_fm_ssl")),
                        ("consep", ("bjepa_fm",)), ("glas", ("bjepa",))):
        for m in methods:
            path = os.path.join(TMP, f"{ds}_{m}.ckpt")
            out = run_cell(ds, m, split, epochs=1, object_hausdorff=True,
                           det_radii=(12,) if ds == "consep" else None, save_to=path)
            check(f"{ds}/{m} aji={out['row']['aji']:.3f}", np.isfinite(out["row"]["dice"]))
            ckpts[(ds, m)] = (path, out)
    semi = run_semi_cell("consep", split, 2, 0, epochs=1)
    check(f"semi n_unlabelled={semi['row']['n_unlabelled']}",
          semi["row"]["n_unlabelled"] == 3)

    print("[checkpoints]")
    items = FullImageDataset(split[2])
    for key in (("glas", "phikon"), ("consep", "bjepa_fm")):
        path, out = ckpts[key]
        model = model_from_checkpoint(path, key[1], key[0])
        again = evaluate_native(model, items, key[0])["aji"]
        check(f"{key} reload reproduces aji", abs(again - out["row"]["aji"]) < 1e-6)

    print("[figures]")
    norm, gt, _ = items[0]
    zy, zx, zs = densest_window(gt, 224)
    sl = (slice(zy, zy + zs), slice(zx, zx + zs))
    raw = split[2][0].load()[0]
    preds = {k: gt for k in "ab"}
    panel = panel_set_a("glas", 0, raw, gt, preds, {"a": 0.1, "b": 0.2},
                        os.path.join(TMP, "panel.png"))
    check("set A panel written", os.path.exists(panel))
    if importlib.util.find_spec("pytorch_grad_cam") is None:
        print("  skip set B (grad-cam not installed)")
    else:
        cams = {}
        for k, key in (("a", ("glas", "phikon")), ("b", ("glas", "bjepa_fm"))):
            model = model_from_checkpoint(ckpts[key][0], key[1], "glas")
            cams[k], method = attribution(model, np.ascontiguousarray(norm[sl]), gt[sl] > 0)
            check(f"({k}) CAM via {method}", cams[k].shape == (224, 224))
        strip = strip_set_b("glas", 0, raw[sl], gt[sl], cams,
                            os.path.join(TMP, "strip.png"))
        check("set B strip written", os.path.exists(strip))

    shutil.rmtree(TMP, ignore_errors=True)
    print("SMOKE TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
