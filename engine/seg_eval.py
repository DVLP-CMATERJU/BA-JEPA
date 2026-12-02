"""Native-resolution stitched evaluation for GlaS + PanNuke.

For every full image:
  1. (optional) apply each D4 test-time-augmentation transform;
  2. cut into overlapping 224 tiles (same geometry as training);
  3. forward each tile through the unchanged model -> sem/bnd probability;
  4. blend tile probabilities into full-res maps with a GAUSSIAN window (no tile
     seams -> lower HD-95);
  5. invert the TTA transform and average over the D4 set;
  6. conservative morphological cleanup of the semantic foreground;
  7. watershed (bjepa.postprocess.to_instances) at FULL resolution -> instances;
  8. score Dice (SEMANTIC), IoU, AJI, PQ, object-Dice, object-F1, HD-95 against
     the FULL-RES GT (which is never down-sized).

Returns BOTH the semantic Dice (``dice``) and
the instance object-Dice (``object_dice``), plus HD-95.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
from scipy import ndimage as ndi

from bjepa_locator import ensure_importable

ensure_importable()      # make the proven bjepa package importable, any order

from bjepa import metrics as M
from bjepa.data import to_student_tensor
from bjepa.hv import hv_to_instances
from bjepa.postprocess import to_instances
from bjepa.runtime import DEVICE, amp_autocast

from config_seg import D4_OPS, scfg
from seg_data import tile_coords


def _safe_mean(v) -> float:
    """nanmean that returns NaN (not a warning) when every entry is NaN/empty."""
    if not len(v):
        return float("nan")
    arr = np.asarray(v, dtype=np.float64)
    if np.all(np.isnan(arr)):
        return float("nan")
    return float(np.nanmean(arr))


# --------------------------------------------------------------------------- #
# D4 transforms on full numpy images                                          #
# --------------------------------------------------------------------------- #
def _step(arr, name):
    if name == "rot90":
        return np.rot90(arr, 1)
    if name == "hflip":
        return np.fliplr(arr)
    if name == "vflip":
        return np.flipud(arr)
    raise KeyError(name)


def _step_inv(arr, name):
    if name == "rot90":
        return np.rot90(arr, -1)
    return _step(arr, name)


def _d4_apply(arr, op):
    for s in D4_OPS[op]:
        arr = _step(arr, s)
    return np.ascontiguousarray(arr)


def _d4_invert(arr, op):
    for s in reversed(D4_OPS[op]):
        arr = _step_inv(arr, s)
    return np.ascontiguousarray(arr)


# --------------------------------------------------------------------------- #
# blend window + morphology                                                    #
# --------------------------------------------------------------------------- #
def _make_window(t: int) -> np.ndarray:
    if scfg.stitch_window != "gaussian":
        return np.ones((t, t), np.float32)
    ax = np.arange(t, dtype=np.float32) - (t - 1) / 2.0
    sig = max(1.0, scfg.stitch_sigma * t)
    g = np.exp(-(ax ** 2) / (2.0 * sig ** 2))
    return np.maximum(np.outer(g, g).astype(np.float32), 1e-3)


def _morph_clean(sem_bin: np.ndarray, fill_hole_max: int, speck_min: int) -> np.ndarray:
    if not scfg.morph_cleanup or not sem_bin.any():
        return sem_bin
    out = sem_bin.copy()
    if fill_hole_max > 0:
        holes = ndi.binary_fill_holes(out) & (~out)
        if holes.any():
            lab, n = ndi.label(holes)
            for i in range(1, n + 1):
                hk = lab == i
                if hk.sum() <= fill_hole_max:
                    out[hk] = True
    if speck_min > 0:
        lab, n = ndi.label(out)
        if n:
            sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
            keep = np.isin(lab, 1 + np.where(sizes >= speck_min)[0])
            out = out & keep
    return out


# --------------------------------------------------------------------------- #
# tiled forward                                                                #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def _predict_single(model, norm_u8: np.ndarray, window: np.ndarray,
                    want_hv: bool = False):
    """Stitch tile predictions into full-res maps.  With ``want_hv`` also
    accumulates the 2-channel HV map (no sigmoid; already tanh in [-1,1]) and
    returns ``(sem, bnd, hv_HxWx2)``; otherwise the original ``(sem, bnd)``."""
    H, W = norm_u8.shape[:2]
    t = scfg.tile
    coords = tile_coords(H, W, t, scfg.stride)
    sem_acc = np.zeros((H, W), np.float32)
    bnd_acc = np.zeros((H, W), np.float32)
    hv_acc = np.zeros((H, W, 2), np.float32) if want_hv else None
    wsum = np.zeros((H, W), np.float32)
    bs = scfg.eval_tile_batch
    for b in range(0, len(coords), bs):
        chunk = coords[b:b + bs]
        batch = torch.stack([
            to_student_tensor(np.ascontiguousarray(norm_u8[y:y + t, x:x + t]))
            for (y, x) in chunk]).to(DEVICE)
        with amp_autocast():
            if want_hv:
                sem_l, bnd_l, hv_l = model(batch, return_hv=True)
            else:
                sem_l, bnd_l = model(batch)
        sem_p = torch.sigmoid(sem_l).float().cpu().numpy()
        bnd_p = torch.sigmoid(bnd_l).float().cpu().numpy()
        hv_t = hv_l.float().cpu().numpy() if want_hv else None
        for j, (y, x) in enumerate(chunk):
            sem_acc[y:y + t, x:x + t] += sem_p[j, 0] * window
            bnd_acc[y:y + t, x:x + t] += bnd_p[j, 0] * window
            if want_hv:
                hv_acc[y:y + t, x:x + t, 0] += hv_t[j, 0] * window
                hv_acc[y:y + t, x:x + t, 1] += hv_t[j, 1] * window
            wsum[y:y + t, x:x + t] += window
    wsum = np.maximum(wsum, 1e-6)
    if want_hv:
        return sem_acc / wsum, bnd_acc / wsum, hv_acc / wsum[..., None]
    return sem_acc / wsum, bnd_acc / wsum


@torch.no_grad()
def _predict_full(model, norm_u8, ops: List[str], window):
    if ops == ["id"]:
        return _predict_single(model, norm_u8, window)
    H, W = norm_u8.shape[:2]
    sem_sum = np.zeros((H, W), np.float32)
    bnd_sum = np.zeros((H, W), np.float32)
    for op in ops:
        img_t = _d4_apply(norm_u8, op)
        sem_t, bnd_t = _predict_single(model, img_t, window)
        sem_sum += _d4_invert(sem_t, op)
        bnd_sum += _d4_invert(bnd_t, op)
    n = float(len(ops))
    return sem_sum / n, bnd_sum / n


# --------------------------------------------------------------------------- #
# model selection on full validation images                      #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def full_image_validate(model, full, dataset: str) -> Dict:
    """Checkpoint-selection metrics on FULL validation images with the same
    instance read-out as the test (HV watershed for nuclei), no TTA.
    ``full`` = [(norm_u8 HxWx3, inst HxW), ...].  Returns aji / bpq / dice."""
    model.eval()
    win = _make_window(scfg.tile)
    pp = scfg.post_params(dataset)
    use_hv = getattr(model, "hv_head", None) is not None
    r = {"aji": [], "bpq": [], "dice": []}
    for u8, gt in full:
        if use_hv:
            sem, _b, hv = _predict_single(model, u8, win, want_hv=True)
            inst = hv_to_instances(sem, np.transpose(hv, (2, 0, 1)),
                                   sem_thr=pp["sem_thr"], min_size=scfg.hv_min_size,
                                   grad_ksize=scfg.hv_grad_ksize,
                                   marker_thr=scfg.hv_marker_thr)
        else:
            sem, bnd = _predict_single(model, u8, win)
            q = {k: v for k, v in pp.items() if k not in ("fill_hole_max", "speck_min")}
            inst = to_instances(sem, bnd, **q)
        sb = _morph_clean(sem > pp["sem_thr"], pp.get("fill_hole_max", 0),
                          pp.get("speck_min", 0))
        r["aji"].append(M.get_fast_aji(gt, inst))
        r["bpq"].append(M.get_fast_pq(gt, inst)["pq"])
        r["dice"].append(M.pixel_scores(sb, gt > 0)["dice"])
    out = {k: float(np.nanmean(v)) for k, v in r.items()}
    out["object_dice"] = float("nan")
    return out


# --------------------------------------------------------------------------- #
# evaluation                                                                   #
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate_native(model, loader, dataset: str, verbose: bool = False,
                    tta: Optional[List[str]] = None) -> Dict:
    """loader yields batch_size=1 {img_u8 (HxWx3 uint8), inst (HxW)} dicts.

    Scores at native resolution.  ``dataset`` selects gland vs nuclei watershed /
    morphology params (config_seg.SegConfig.post_params)."""
    model.eval()
    ops = tta if tta else ["id"]
    window = _make_window(scfg.tile)
    pp = scfg.post_params(dataset)
    fill_hole_max = pp.pop("fill_hole_max", 0)
    speck_min = pp.pop("speck_min", 0)
    # HoVer HV instance decoding when the model carries an HV head.  HV channels
    # are direction-sensitive, so the D4 TTA stitch (which would need per-op HV
    # remapping) is skipped for the instance map — sem foreground is taken from
    # the same id-only HV pass (HoVer-Net / CellViT do not D4-TTA the HV branch).
    use_hv = getattr(model, "hv_head", None) is not None
    # Full metric suite (pixel + instance + boundary).  ``bpq`` is the binary
    # Panoptic Quality (== pq here, since the instance map is single-class); it is
    # the main PanNuke instance metric and is reported for both datasets.
    rows = {"dice": [], "iou": [], "precision": [], "recall": [], "f1": [],
            "accuracy": [], "aji": [], "pq": [], "bpq": [], "dq": [], "sq": [],
            "object_dice": [], "object_f1": [], "object_precision": [],
            "object_recall": [], "hd95": [], "n_pred": [], "n_gt": []}
    for batch in loader:
        norm_u8 = batch["img_u8"][0].numpy().astype(np.uint8)
        gt = batch["inst"][0].numpy().astype(np.int32)
        if use_hv:
            sem_p, _bnd_p, hv_p = _predict_single(model, norm_u8, window,
                                                  want_hv=True)
            pred_inst = hv_to_instances(
                sem_p, np.transpose(hv_p, (2, 0, 1)),
                sem_thr=pp["sem_thr"], min_size=scfg.hv_min_size,
                grad_ksize=scfg.hv_grad_ksize, marker_thr=scfg.hv_marker_thr)
        else:
            sem_p, bnd_p = _predict_full(model, norm_u8, ops, window)
            pred_inst = to_instances(sem_p, bnd_p, **pp)
        sem_bin = _morph_clean(sem_p > pp["sem_thr"], fill_hole_max, speck_min)
        gt_bin = gt > 0
        px = M.pixel_scores(sem_bin, gt_bin)
        pq = M.get_fast_pq(gt, pred_inst)
        of1 = M.object_f1(gt, pred_inst)
        rows["dice"].append(px["dice"])
        rows["iou"].append(px["iou"])
        rows["precision"].append(px["precision"])
        rows["recall"].append(px["recall"])
        rows["f1"].append(px["f1"])
        rows["accuracy"].append(px["accuracy"])
        rows["aji"].append(M.get_fast_aji(gt, pred_inst))
        rows["pq"].append(pq["pq"])
        rows["bpq"].append(pq["pq"])
        rows["dq"].append(pq["dq"])
        rows["sq"].append(pq["sq"])
        rows["object_dice"].append(M.object_dice(gt, pred_inst))
        rows["object_f1"].append(of1["f1"])
        rows["object_precision"].append(of1["precision"])
        rows["object_recall"].append(of1["recall"])
        rows["hd95"].append(M.hd95(sem_bin, gt_bin))
        rows["n_pred"].append(float(len(np.unique(pred_inst)) - 1))
        rows["n_gt"].append(float(len(np.unique(gt)) - 1))
        if verbose:
            print(f"    img: gt={rows['n_gt'][-1]:.0f} pred={rows['n_pred'][-1]:.0f} "
                  f"dice={rows['dice'][-1]:.4f} obj_dice={rows['object_dice'][-1]:.4f} "
                  f"aji={rows['aji'][-1]:.4f} bpq={rows['bpq'][-1]:.4f} "
                  f"hd95={rows['hd95'][-1]:.2f}", flush=True)
    out = {k: _safe_mean(v) for k, v in rows.items()}
    out["_per_image"] = rows
    return out
