"""Set B: FullGrad (Seg-Grad-CAM) strips (Fig. cam).

One row: image | ground truth | (a) | (b) | (c) | (d), on the densest 224 px
tile. Every model explains the same target, the ground-truth foreground.

FullGrad sums |input gradient x input| with the bias-gradient map of every
biased Conv2d / BatchNorm2d. Heads that do not feed the semantic logits (the
contour head, the distance head, the probe's contour conv) never receive a
gradient, so their biases are hidden for the call and restored afterwards. The
probe's backbone runs without gradient, so FullGrad fails there and Grad-CAM on
its semantic convolution is used instead.
"""
from __future__ import annotations

import contextlib
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from ..config import DEVICE  # noqa: E402
from ..datasets.tiles import to_tensor  # noqa: E402
from .panels import LABELS, _frame, color_instances  # noqa: E402

UPSCALE = 3
IMAGE_WEIGHT = 0.45


class SemLogits(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.m = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.m(x)[0]


def offpath_modules(model: nn.Module) -> List[nn.Module]:
    mods = [getattr(model, a, None) for a in ("boundary", "hv_head")]
    if getattr(model, "regime", "") == "probe":
        mods.append(model.head.bnd)
    return [m for m in mods if isinstance(m, nn.Module)]


@contextlib.contextmanager
def hide_offpath_biases(model: nn.Module):
    saved = []
    for root in offpath_modules(model):
        for m in root.modules():
            if isinstance(m, (nn.Conv2d, nn.BatchNorm2d)) and m.bias is not None:
                saved.append((m, m.bias))
                m.bias = None
    try:
        yield len(saved)
    finally:
        for m, b in saved:
            m.bias = b


def cam_candidates(model: nn.Module) -> List[nn.Module]:
    """Convolutions on the semantic path, last decoder layers first."""
    off = {id(c) for root in offpath_modules(model) for c in root.modules()}
    head = [(n, c) for n, c in model.head.named_modules() if isinstance(c, nn.Conv2d)]
    order = ([c for n, c in head if not n.endswith("sem")][::-1]
             + [c for n, c in head if n.endswith("sem")]
             + [c for c in model.encoder.modules() if isinstance(c, nn.Conv2d)][::-1])
    seen, out = set(), []
    for c in order:
        if id(c) not in seen and id(c) not in off:
            seen.add(id(c))
            out.append(c)
    return out


def attribution(model: nn.Module, tile_u8: np.ndarray,
                target: np.ndarray) -> Tuple[np.ndarray, str]:
    """A 224 x 224 map in [0, 1] and the method that produced it."""
    from pytorch_grad_cam import FullGrad, GradCAM
    from pytorch_grad_cam.utils.model_targets import SemanticSegmentationTarget

    x = to_tensor(tile_u8).unsqueeze(0).to(DEVICE)
    wrapped = SemLogits(model).eval()
    targets = [SemanticSegmentationTarget(0, target.astype(np.float32))]
    g, method = None, None
    try:
        with hide_offpath_biases(model) as n_hidden:
            with FullGrad(model=wrapped, target_layers=[]) as cam:
                g = cam(input_tensor=x, targets=targets)[0]
        method = f"fullgrad (-{n_hidden} off-path bias layers)"
    except Exception as exc:
        last = exc
        for layer in cam_candidates(model):
            try:
                with GradCAM(model=wrapped, target_layers=[layer]) as cam:
                    g = cam(input_tensor=x, targets=targets)[0]
                method = f"gradcam:{type(layer).__name__}"
                break
            except Exception as exc2:
                last = exc2
        if g is None:
            raise RuntimeError(f"no usable CAM layer on the semantic path: {last}")
    g = np.nan_to_num(np.asarray(g, np.float32))
    span = float(g.max() - g.min())
    return ((g - g.min()) / span if span > 1e-12 else np.zeros_like(g)), method


def strip_set_b(dataset: str, index: int, raw_tile: np.ndarray, gt_tile: np.ndarray,
                cams: Dict[str, np.ndarray], path: str) -> str:
    from pytorch_grad_cam.utils.image import show_cam_on_image
    base = raw_tile.astype(np.float32) / 255.0
    tiles = [raw_tile, color_instances(gt_tile)]
    titles = ["Original Image", "Ground Truth"]
    for k in sorted(cams):
        tiles.append(show_cam_on_image(base, cams[k], use_rgb=True,
                                       image_weight=IMAGE_WEIGHT))
        titles.append(LABELS[k])

    fig, ax = plt.subplots(1, len(tiles), figsize=(2.8 * len(tiles), 3.3))
    for j, (im, t) in enumerate(zip(tiles, titles)):
        ax[j].imshow(np.kron(im, np.ones((UPSCALE, UPSCALE, 1), im.dtype)))
        ax[j].set_title(t, fontsize=11, fontweight="bold", pad=7)
        _frame(ax[j])
    fig.suptitle(f"FullGrad (Seg-Grad-CAM) -- {dataset} img{index}   "
                 f"[target = ground-truth foreground, {raw_tile.shape[0]} px tile]",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
