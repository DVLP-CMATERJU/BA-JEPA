"""Set A: instance-segmentation panels (Fig. qual).

Two rows by seven columns: image | ground truth | GT boundary | (a) | (b) | (c) | (d);
the top row is the full field with the zoom box drawn, the bottom row the zoom.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import scipy.ndimage as ndi  # noqa: E402
from matplotlib.colors import hsv_to_rgb  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from skimage.segmentation import find_boundaries  # noqa: E402

LABELS = {"a": "Phikon", "b": "BJEPA-FM", "c": "BJEPA-FM-SSL", "d": "BJEPA-FM-MIX"}
ZOOM = {"glas": 256, "pannuke": 128, "consep": 256}


def color_instances(inst: np.ndarray, seed: int = 0) -> np.ndarray:
    """Random vivid colour per object on black, with a 1 px black rim."""
    rng = np.random.RandomState(seed)
    n = int(inst.max())
    lut = np.zeros((n + 1, 3), np.uint8)
    if n:
        hsv = np.stack([rng.uniform(0, 1, n), rng.uniform(0.55, 1.0, n),
                        rng.uniform(0.75, 1.0, n)], 1)
        lut[1:] = (hsv_to_rgb(hsv) * 255).astype(np.uint8)
    out = lut[np.clip(inst, 0, n)]
    if n:
        out[find_boundaries(inst, mode="inner") & (inst > 0)] = 0
    return out


def boundary_overlay(rgb: np.ndarray, inst: np.ndarray,
                     colour: Tuple[int, int, int] = (255, 255, 0)) -> np.ndarray:
    out = rgb.copy()
    if int(inst.max()):
        out[find_boundaries(inst, mode="inner") & (inst > 0)] = colour
    return out


def densest_window(inst: np.ndarray, size: int) -> Tuple[int, int, int]:
    """Top-left corner of the size x size window with the most foreground."""
    h, w = inst.shape
    size = int(min(size, h, w))
    dens = ndi.uniform_filter((inst > 0).astype(np.float32), size=size, mode="constant")
    dens[:size // 2, :] = -1
    dens[-(size // 2 + 1):, :] = -1
    dens[:, :size // 2] = -1
    dens[:, -(size // 2 + 1):] = -1
    cy, cx = np.unravel_index(int(np.argmax(dens)), dens.shape)
    return (int(np.clip(cy - size // 2, 0, h - size)),
            int(np.clip(cx - size // 2, 0, w - size)), size)


def pick_images(instance_maps: Sequence[np.ndarray], n: int) -> List[int]:
    """The n test images with the most annotated objects, in dataset order."""
    counts = sorted(((len(np.unique(m)) - 1, i) for i, m in enumerate(instance_maps)),
                    key=lambda t: (-t[0], t[1]))
    return sorted(i for _, i in counts[:n])


def _frame(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.8)
        sp.set_color("0.25")


def panel_set_a(dataset: str, index: int, raw: np.ndarray, gt: np.ndarray,
                preds: Dict[str, np.ndarray], aji: Dict[str, float], path: str) -> str:
    zy, zx, zs = densest_window(gt, ZOOM[dataset])
    sl = (slice(zy, zy + zs), slice(zx, zx + zs))
    tiles = [raw, color_instances(gt), boundary_overlay(raw, gt)]
    titles = [f"Original Image\ntest #{index}", f"Ground Truth\nn={int(gt.max())}",
              "GT Boundary\nannotated contours"]
    for k in sorted(preds):
        tiles.append(color_instances(preds[k]))
        titles.append(f"({k}) {LABELS[k]}\nAJI={aji[k]:.3f}   n={int(preds[k].max())}")

    fig, ax = plt.subplots(2, len(tiles), figsize=(2.9 * len(tiles), 6.4))
    for j, (im, t) in enumerate(zip(tiles, titles)):
        ax[0, j].imshow(im)
        ax[0, j].set_title(t, fontsize=10.5, fontweight="bold", pad=6, linespacing=1.35)
        ax[1, j].imshow(im[sl])
        _frame(ax[0, j])
        _frame(ax[1, j])
    ax[0, 0].add_patch(Rectangle((zx, zy), zs, zs, fill=False, edgecolor="yellow",
                                 linewidth=2.0))
    ax[1, 0].set_ylabel("zoom", fontsize=10, fontweight="bold")
    fig.suptitle(f"{dataset.upper()}  test #{index}  --  instance segmentation, "
                 f"native resolution", fontsize=12, fontweight="bold", y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
