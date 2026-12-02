"""Local wiring test for the HoVer-style HV instance decoder (PanNuke path).

Runs on CPU with no download (tiny random ViT injected into PhikonEncoder, same
trick as selftest_fm.py).  Validates:
  1. hv_targets  — shape/range, centroid≈0, background==0;
  2. HVHead      — fused features -> B×2×H×W in [-1,1];
  3. hv_loss     — finite + a real backward step moves params;
  4. hv_to_instances — splits TWO touching nuclei (one semantic blob) into 2;
  5. SegModel(enable_hv) — forward(return_hv=True) -> (sem,bnd,hv), hv trains.
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("BJEPA_REPO", str(HERE / "B-JEPA"))

from bjepa_locator import ensure_importable
ensure_importable()

import numpy as np
import torch

from bjepa.hv import HVHead, hv_loss, hv_targets, hv_to_instances


def _two_touching_nuclei(h=64, w=64):
    """instance map with two adjacent discs that TOUCH (so semantic foreground is
    a single connected blob) -> the case watershed-on-boundary fuses."""
    yy, xx = np.mgrid[0:h, 0:w]
    inst = np.zeros((h, w), np.int32)
    inst[(yy - 32) ** 2 + (xx - 22) ** 2 <= 13 ** 2] = 1
    inst[(yy - 32) ** 2 + (xx - 42) ** 2 <= 13 ** 2] = 2   # overwrites overlap -> they touch
    return inst


def check_targets():
    print("\n=== 1. hv_targets ===")
    inst = _two_touching_nuclei()
    hv = hv_targets(inst)
    assert hv.shape == (2, 64, 64), hv.shape
    assert hv.dtype == np.float32
    assert -1.0 - 1e-5 <= hv.min() and hv.max() <= 1.0 + 1e-5, (hv.min(), hv.max())
    # background is exactly zero in both channels
    bg = inst == 0
    assert np.allclose(hv[0][bg], 0) and np.allclose(hv[1][bg], 0)
    # within an instance the horizontal map spans negative..positive (centroid 0)
    m1 = inst == 1
    assert hv[0][m1].min() < -0.3 and hv[0][m1].max() > 0.3, "h-map not centred"
    print(f"  shape={hv.shape} range=({hv.min():.3f},{hv.max():.3f}) centred OK")


def check_head_and_loss():
    print("\n=== 2-3. HVHead + hv_loss (forward/backward) ===")
    torch.manual_seed(0)
    hidden = 32
    head = HVHead(hidden)
    fused = torch.randn(2, hidden, 64, 64, requires_grad=True)
    hv = head(fused)
    assert hv.shape == (2, 2, 64, 64), hv.shape
    assert float(hv.min()) >= -1.0 and float(hv.max()) <= 1.0
    # build a target + foreground focus, take a real step
    inst = _two_touching_nuclei()
    tgt = torch.from_numpy(hv_targets(inst))[None].repeat(2, 1, 1, 1).float()
    focus = torch.from_numpy((inst > 0).astype(np.float32))[None, None].repeat(2, 1, 1, 1)
    opt = torch.optim.SGD(head.parameters(), lr=1.0)
    before = [p.detach().clone() for p in head.parameters()]
    loss = hv_loss(hv, tgt, focus)
    assert torch.isfinite(loss), loss
    loss.backward()
    opt.step()
    moved = any((a != b).any() for a, b in zip(before, head.parameters()))
    assert moved, "optimizer step changed nothing"
    print(f"  HVHead out={tuple(hv.shape)} loss={float(loss):.4f} backward+step OK")


def check_postproc():
    print("\n=== 4. hv_to_instances splits touching nuclei ===")
    inst = _two_touching_nuclei()
    sem_prob = (inst > 0).astype(np.float32)          # ONE blob (touching)
    # connected components alone => 1 object; HV decoding should recover 2
    from scipy import ndimage as ndi
    n_cc = ndi.label(sem_prob > 0.5)[1]
    hv = hv_targets(inst)                              # ideal HV for these 2
    pred = hv_to_instances(sem_prob, hv, sem_thr=0.5, min_size=5, grad_ksize=11)
    n_inst = len(np.unique(pred)) - 1                 # minus background
    print(f"  connected-components={n_cc}  HV-watershed instances={n_inst}")
    assert n_cc == 1, f"setup wrong: expected 1 blob, got {n_cc}"
    assert n_inst == 2, f"HV decoding should split into 2, got {n_inst}"
    print("  touching nuclei correctly split into 2 instances OK")


def check_segmodel():
    print("\n=== 5. SegModel(enable_hv) forward(return_hv)+backward ===")
    import bjepa.teacher as T
    from bjepa.models.segmodel import SegModel, default_arch
    from transformers import ViTConfig, ViTModel

    def tiny():
        c = ViTConfig(hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                      intermediate_size=128, image_size=224, patch_size=16)
        return ViTModel(c)

    torch.manual_seed(0)
    sm = SegModel(default_arch(), regime="lora", backbone="phikon",
                  encoder=T.PhikonEncoder(model=tiny()), enable_hv=True)
    sm.enable_lora(kind="dora", r=4, alpha=8.0)
    assert sm.hv_head is not None
    x = torch.randn(2, 3, 224, 224)
    # default forward unchanged (2-tuple)
    out2 = sm(x)
    assert len(out2) == 2, "default forward must stay (sem,bnd)"
    sem, bnd, hv = sm(x, return_hv=True)
    assert sem.shape == (2, 1, 224, 224) and bnd.shape == (2, 1, 224, 224)
    assert hv.shape == (2, 2, 224, 224), hv.shape
    # hv head is in the trainable decoder params, and a step moves it
    params = sm.dec_and_heads_params()
    hv_params = list(sm.hv_head.parameters())
    assert all(any(p is q for q in params) for p in hv_params), "hv head not in param groups"
    opt = torch.optim.SGD(hv_params, lr=1.0)
    before = [p.detach().clone() for p in hv_params]
    loss = hv.mean()
    loss.backward()
    opt.step()
    assert any((a != b).any() for a, b in zip(before, hv_params)), "hv head did not train"
    print("  (sem,bnd) default + (sem,bnd,hv) opt-in, hv head trains OK")


if __name__ == "__main__":
    try:
        check_targets()
        check_head_and_loss()
        check_postproc()
        check_segmodel()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"FAILED: {e}")
        sys.exit(1)
    print("\nALL HV-DECODER TESTS PASSED")
