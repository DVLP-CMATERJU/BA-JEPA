# -*- coding: utf-8 -*-
"""CPU self-test for kaggle_qual_figures.py.

Pulls the drawing / CAM functions OUT OF THE SHIPPED FILE by AST (so it tests
the real source, not a copy), wires them to a stub segmentation model with the
same output contract as SegModel, and renders both figure sets on synthetic
tissue.  No GPU, no engine, no dataset, no Phikon download.

    python selftest_qual.py
"""
from __future__ import annotations

import ast
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "kaggle_qual_figures.py")

WANTED = ["color_instances", "boundary_overlay", "densest_window",
          "SemLogits", "hide_offpath_biases", "cam_candidates", "cam_window",
          "run_fullgrad", "panel_setA", "strip_setB",
          "sniff_ckpt", "_state_of"]
WANTED_CONSTS = ["OFFPATH_ATTRS"]

CHECKS = []


def check(name, cond, detail=""):
    CHECKS.append((name, bool(cond), detail))
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""),
          flush=True)


# --------------------------------------------------------------------------- #
# 1. lift the real functions out of the shipped notebook                        #
# --------------------------------------------------------------------------- #
source = open(SRC, encoding="utf-8").read()
lines = source.splitlines()
tree = ast.parse(source)
blocks = {}
for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in WANTED:
        # ast.get_source_segment() starts at `def`, silently dropping decorators
        # -- which would turn @contextlib.contextmanager into a bare generator.
        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
        blocks[node.name] = "\n".join(lines[start - 1:node.end_lineno])
for node in tree.body:
    if isinstance(node, ast.Assign):
        for t in node.targets:
            if isinstance(t, ast.Name) and t.id in WANTED_CONSTS:
                blocks[t.id] = "\n".join(lines[node.lineno - 1:node.end_lineno])
missing = [w for w in WANTED + WANTED_CONSTS if w not in blocks]
check("all target functions found in kaggle_qual_figures.py", not missing,
      f"missing={missing}" if missing else f"{len(blocks)} lifted")
if missing:
    sys.exit(1)


# --------------------------------------------------------------------------- #
# 2. the namespace the lifted code expects                                      #
# --------------------------------------------------------------------------- #
import contextlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
from matplotlib.patches import Rectangle
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

TMP = tempfile.mkdtemp(prefix="qualtest_")
TILE = 224


class _Scfg:
    tile = TILE
    hv_grad_ksize = 21


def _to_student_tensor(u8):
    t = torch.from_numpy(np.ascontiguousarray(u8)).permute(2, 0, 1).float().div_(255.)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    return (t - mean) / std


class StubSeg(nn.Module):
    """Same contract as SegModel: forward(x) -> (sem_logits, bnd_logits).
    Convs + BatchNorms with bias, so FullGrad has real layers to hook."""

    def __init__(self, hv=False, width=16):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU())
        self.sem = nn.Conv2d(width, 1, 1)
        self.bnd = nn.Conv2d(width, 1, 1)
        self.hv_head = nn.Conv2d(width, 2, 1) if hv else None

    def forward(self, x, return_hv=False):
        f = self.body(x)
        if return_hv:
            return self.sem(f), self.bnd(f), (self.hv_head(f) if self.hv_head else None)
        return self.sem(f), self.bnd(f)


NS = dict(
    np=np, torch=torch, nn=nn, contextlib=contextlib, plt=plt, hsv_to_rgb=hsv_to_rgb, Rectangle=Rectangle,
    ndi=ndi, find_boundaries=find_boundaries, time=__import__("time"),
    scfg=_Scfg(), to_student_tensor=_to_student_tensor, DEVICE="cpu",
    CAM_TARGET="gt", CAM_UPSCALE=2, CAM_IMAGE_WEIGHT=0.45,
    DATASET="consep", RECIPE={"zoom": 128}, USABLE=list("abcd"),
    LABELS={"a": "Phikon", "b": "BJEPA-FM", "c": "BJEPA-FM-SSL",
            "d": "BJEPA-FM-MIX"},
    COLS_A=["image", "gt", "bnd", "a", "b", "c", "d"],
    TITLE_A={"image": "Original Image", "gt": "Ground Truth",
             "bnd": "GT Boundary"},
    FIGA=__import__("pathlib").Path(TMP), FIGB=__import__("pathlib").Path(TMP),
    _PP={"sem_thr": 0.5}, CKPTS={}, MISSING=[],
)
for name in WANTED_CONSTS + WANTED:
    exec(blocks[name], NS)


# --------------------------------------------------------------------------- #
# 3. synthetic tissue with known instances                                      #
# --------------------------------------------------------------------------- #
def synth(seed=0, size=320, n=40):
    rng = np.random.RandomState(seed)
    rgb = np.clip(np.full((size, size, 3), 224.) + rng.randn(size, size, 3) * 6,
                  0, 255).astype(np.uint8)
    inst = np.zeros((size, size), np.int32)
    yy, xx = np.mgrid[0:size, 0:size]
    k = 0
    for _ in range(n):
        cy, cx = rng.randint(20, size - 20, 2)
        r = rng.randint(7, 13)
        disk = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        disk &= inst == 0
        if disk.sum() < 30:
            continue
        k += 1
        inst[disk] = k
        rgb[disk] = np.clip([110, 60, 140] + rng.randn(3) * 10, 0, 255)
    return rgb, inst


RGB, GT = synth(0)
check("synthetic field has objects", int(GT.max()) > 20, f"n={int(GT.max())}")


# --------------------------------------------------------------------------- #
# 4. drawing helpers                                                            #
# --------------------------------------------------------------------------- #
col = NS["color_instances"](GT, seed=0)
check("color_instances shape/dtype", col.shape == RGB.shape and col.dtype == np.uint8,
      f"{col.shape} {col.dtype}")
check("color_instances background is black", col[GT == 0].max() == 0)
n_distinct = len(np.unique(col[GT > 0].reshape(-1, 3), axis=0))
check("color_instances gives distinct colours", n_distinct >= int(GT.max()) * 0.6,
      f"{n_distinct} distinct for {int(GT.max())} objects")

# the rim is what makes touching objects readable -- prove it exists
rim = find_boundaries(GT, mode="inner") & (GT > 0)
check("touching objects get a black separating rim",
      rim.sum() > 0 and (col[rim].sum() == 0), f"{int(rim.sum())} rim px")

ov = NS["boundary_overlay"](RGB, GT)
check("boundary_overlay draws contours and changes nothing else",
      (ov[rim] == [255, 255, 0]).all() and (ov[~rim] == RGB[~rim]).all())

y, x, s = NS["densest_window"](GT, 128)
check("densest_window inside bounds",
      0 <= y <= GT.shape[0] - s and 0 <= x <= GT.shape[1] - s, f"y={y} x={x} s={s}")
win_fg = (GT[y:y + s, x:x + s] > 0).mean()
rng_ = np.random.RandomState(3)
rand_fg = np.mean([(GT[a:a + s, b:b + s] > 0).mean()
                   for a, b in rng_.randint(0, GT.shape[0] - s, (25, 2))])
check("densest_window really is denser than random",
      win_fg >= rand_fg, f"{win_fg:.3f} vs random {rand_fg:.3f}")
y2, x2, _ = NS["densest_window"](GT, 128)
check("densest_window is deterministic", (y, x) == (y2, x2))

empty = np.zeros_like(GT)
try:
    NS["color_instances"](empty)
    NS["boundary_overlay"](RGB, empty)
    NS["densest_window"](empty, 128)
    check("helpers survive an empty annotation", True)
except Exception as e:
    check("helpers survive an empty annotation", False, repr(e))


# --------------------------------------------------------------------------- #
# 5. checkpoint sniffing -- the guard that stops the wrong model being plotted   #
# --------------------------------------------------------------------------- #
probe_sd = {"sem.weight": torch.zeros(1, 1024, 1, 1), "sem.bias": torch.zeros(1),
            "bnd.weight": torch.zeros(1, 1024, 1, 1), "bnd.bias": torch.zeros(1),
            "teacher.model.embeddings.cls_token": torch.zeros(1, 1, 1024)}
info = NS["sniff_ckpt"](probe_sd)
check("sniff: probe detected", info["probe"] and info["backbone"] == "phikon"
      and info["decoder"] is None and not info["hv"], str(info))

dora_sd = {"encoder.model.x.weight": torch.zeros(2, 2),
           "encoder.blocks.0.attention.A": torch.zeros(8, 1024),
           "encoder.blocks.0.attention.B": torch.zeros(1024, 8),
           "encoder.blocks.0.attention.m": torch.zeros(1024),
           "head.stem1.0.weight": torch.zeros(4, 3, 3, 3),
           "hv_head.0.weight": torch.zeros(2, 4, 1, 1)}
info = NS["sniff_ckpt"](dora_sd)
check("sniff: DoRA + U-Net + HV detected",
      info == {"decoder": "unet", "backbone": "phikon", "rank": 8, "peft": "dora",
               "hv": True, "probe": False, "n_keys": 6}, str(info))

lora_sd = {k: v for k, v in dora_sd.items() if not k.endswith(".m")}
check("sniff: LoRA told apart from DoRA", NS["sniff_ckpt"](lora_sd)["peft"] == "lora")

seg_sd = {"encoder.model.x.weight": torch.zeros(2, 2),
          "head.fuse.0.weight": torch.zeros(4, 4, 1, 1)}
check("sniff: SegFormer detected", NS["sniff_ckpt"](seg_sd)["decoder"] == "segformer")

check("_state_of unwraps save_ckpt payloads",
      NS["_state_of"]({"model": dora_sd, "opt": None}) is dora_sd)
check("_state_of unwraps slim payloads",
      NS["_state_of"]({"slim": probe_sd}) is probe_sd)
try:
    NS["_state_of"]({"epoch": 3})
    check("_state_of rejects junk", False, "no exception raised")
except ValueError:
    check("_state_of rejects junk", True)


# --------------------------------------------------------------------------- #
# 6. FullGrad on the stub -- the real run_fullgrad, real pytorch_grad_cam        #
# --------------------------------------------------------------------------- #
torch.manual_seed(0)
tile = RGB[:TILE, :TILE]
gt_tile = GT[:TILE, :TILE]
mask = gt_tile > 0
check("CAM tile carries objects", mask.sum() > 100, f"{int(mask.sum())} fg px")

try:
    m = StubSeg().eval()
    cam, method = NS["run_fullgrad"](m, tile, mask)
    ok_shape = cam.shape == (TILE, TILE)
    ok_range = float(cam.min()) >= -1e-6 and float(cam.max()) <= 1 + 1e-6
    ok_var = float(cam.std()) > 1e-6
    check(f"run_fullgrad returns a normalised map ({method})",
          ok_shape and ok_range and ok_var,
          f"shape={cam.shape} min={cam.min():.3f} max={cam.max():.3f} "
          f"std={cam.std():.4f}")
    check("run_fullgrad used FullGrad, not the fallback",
          method.startswith("fullgrad"), method)
except Exception as e:
    import traceback
    traceback.print_exc()
    check("run_fullgrad runs", False, repr(e))
    cam, method = np.zeros((TILE, TILE), np.float32), "none"

# an HV model returns a 3-tuple; the wrapper must still hand FullGrad one tensor
try:
    mh = StubSeg(hv=True).eval()
    out = NS["SemLogits"](mh)(torch.zeros(1, 3, 64, 64))
    check("SemLogits unwraps the tuple to sem logits",
          torch.is_tensor(out) and out.shape[1] == 1, str(tuple(out.shape)))
    cam2, method2 = NS["run_fullgrad"](mh, tile, mask)
    check("run_fullgrad works on an HV model", cam2.shape == (TILE, TILE), method2)
except Exception as e:
    check("run_fullgrad works on an HV model", False, repr(e))

# different weights must give different attributions, or the figure says nothing
try:
    torch.manual_seed(99)
    cam3, _ = NS["run_fullgrad"](StubSeg().eval(), tile, mask)
    d = float(np.abs(cam - cam3).mean())
    check("two different models give different CAMs", d > 1e-3, f"mean|diff|={d:.4f}")
except Exception as e:
    check("two different models give different CAMs", False, repr(e))


# --------------------------------------------------------------------------- #
# 7. the two figure renderers                                                   #
# --------------------------------------------------------------------------- #
preds = {}
rng = np.random.RandomState(1)
for j, k in enumerate("abcd"):
    if k == "a":                       # (a) fuses neighbours: dilate then relabel
        from scipy.ndimage import binary_dilation, label
        fused, _ = label(binary_dilation(GT > 0, np.ones((7, 7))))
        preds[k] = fused.astype(np.int32)
    else:                              # (b)/(c)/(d): the GT with a little noise
        p = GT.copy()
        drop = rng.choice(np.arange(1, GT.max() + 1), size=3 - j, replace=False)
        for lab_ in drop:
            p[p == lab_] = 0
        preds[k] = p

cache = {"raw": RGB, "norm": RGB, "gt": GT, "inst": preds,
         "aji": {k: 0.5 + 0.1 * i for i, k in enumerate("abcd")}}
try:
    out = NS["panel_setA"](7, cache)
    sz = os.path.getsize(out)
    check("Set A panel rendered", os.path.exists(out) and sz > 20000,
          f"{os.path.basename(str(out))} {sz / 1e3:.0f} kB")
    import matplotlib.image as mpimg
    im = mpimg.imread(str(out))
    check("Set A is landscape (7 columns x 2 rows)", im.shape[1] > 2.2 * im.shape[0],
          f"{im.shape[1]}x{im.shape[0]} px")
except Exception as e:
    import traceback
    traceback.print_exc()
    check("Set A panel rendered", False, repr(e))

# the model-major compute pass fills these; here we build the same cache by hand
zy, zx, zs = NS["cam_window"](GT)
csl = (slice(zy, zy + zs), slice(zx, zx + zs))
cam_cache = {"cam_raw": RGB[csl], "cam_gt": GT[csl], "cam": {}}
torch.manual_seed(5)
for k in "abcd":
    torch.manual_seed(hash(k) % 10000)
    g, _ = NS["run_fullgrad"](StubSeg().eval(), np.ascontiguousarray(RGB[csl]),
                              GT[csl] > 0)
    cam_cache["cam"][k] = g
check("CAM window is the model's native 224 px tile", zs == TILE, f"zs={zs}")
try:
    out = NS["strip_setB"](7, cam_cache)
    sz = os.path.getsize(out)
    check("Set B strip rendered", out is not None and sz > 20000,
          f"{os.path.basename(str(out))} {sz / 1e3:.0f} kB")
    im = mpimg.imread(str(out))
    check("Set B is a 6-column strip", im.shape[1] > 4.0 * im.shape[0],
          f"{im.shape[1]}x{im.shape[0]} px")
except Exception as e:
    import traceback
    traceback.print_exc()
    check("Set B strip rendered", False, repr(e))

# an image whose CAM window held no annotation contributes no CAMs -> no strip,
# rather than a crash or a heatmap of nothing
try:
    res = NS["strip_setB"](8, {"cam": {}, "cam_raw": RGB[csl], "cam_gt": GT[csl]})
    check("Set B skips an image with no CAM", res is None, str(res))
except Exception as e:
    check("Set B skips an image with no CAM", False, repr(e))


# --------------------------------------------------------------------------- #
print("\n" + "=" * 68)
n_pass = sum(1 for _, ok, _ in CHECKS if ok)
print(f"{n_pass}/{len(CHECKS)} checks passed")
for name, ok, detail in CHECKS:
    if not ok:
        print(f"  FAILED: {name}  {detail}")
print(f"figures written to {TMP}")
print("=" * 68)
sys.exit(0 if n_pass == len(CHECKS) else 1)
