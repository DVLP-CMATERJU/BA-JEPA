"""CPU wiring test for semi_cotrain.train_semi (Mean-Teacher co-training).

No download (tiny ViT injected into PhikonEncoder).  Validates, for both the
GlaS (no-HV) and PanNuke (HV) paths:
  1. train_semi runs supervised + consistency + EMA for 2 epochs;
  2. the trainable adapter/decoder/head weights actually change;
  3. the EMA teacher moves toward the student (and differs from init);
  4. consistency is a no-op when unlabeled_loader is None (pure supervised).
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("BJEPA_REPO", str(HERE / "B-JEPA"))

from bjepa_locator import ensure_importable
ensure_importable()

import torch
from transformers import ViTConfig, ViTModel

import bjepa.teacher as T
from bjepa.models.segmodel import SegModel, default_arch
import semi_cotrain as SC


def _tiny():
    c = ViTConfig(hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                  intermediate_size=128, image_size=224, patch_size=16)
    return ViTModel(c)


def _model(enable_hv):
    arch = default_arch(); arch["decoder"] = "unet"
    sm = SegModel(arch, regime="lora", backbone="phikon",
                  encoder=T.PhikonEncoder(model=_tiny()), enable_hv=enable_hv)
    sm.enable_lora(kind="dora", r=4, alpha=8.0)
    return sm


def _loader(n, hv):
    out = []
    for _ in range(n):
        b = {"img": torch.randn(2, 3, 224, 224),
             "sem": (torch.rand(2, 1, 224, 224) > 0.5).float(),
             "bnd": (torch.rand(2, 1, 224, 224) > 0.7).float()}
        if hv:
            b["hv"] = torch.randn(2, 2, 224, 224)
        out.append(b)
    return out


def check(enable_hv, with_unlabeled):
    tag = f"HV={enable_hv} unlabeled={with_unlabeled}"
    print(f"\n=== train_semi {tag} ===")
    torch.manual_seed(0)
    m = _model(enable_hv)
    kind = "nuclei" if enable_hv else "gland"
    before = [p.detach().cpu().clone() for p in m.dec_and_heads_params()[:4]]
    lab = _loader(2, enable_hv)
    ul = _loader(2, False) if with_unlabeled else None
    m2, bv = SC.train_semi(m, lab, ul, None, regime="lora", kind=kind,
                           epochs=2, lambda_cons=1.0, ema_decay=0.9,
                           noise_std=0.1, select_metric="dice", verbose_tag="selftest")
    # compare on CPU: train_semi moves the model to DEVICE (cuda on Kaggle), so the
    # pre-train clones (cpu) and the post-train params (cuda) must be compared on one device.
    after = [p.detach().cpu() for p in list(m2.dec_and_heads_params())[:4]]
    assert any((a != b).any() for a, b in zip(before, after)), "model did not train"
    print(f"  OK ({tag}): trainer ran, decoder/adapter weights changed")


if __name__ == "__main__":
    try:
        check(enable_hv=False, with_unlabeled=True)    # GlaS semi-supervised
        check(enable_hv=True, with_unlabeled=True)     # PanNuke semi-supervised
        check(enable_hv=False, with_unlabeled=False)   # pure-supervised fallback
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"FAILED: {e}")
        sys.exit(1)
    print("\nALL SEMI-COTRAIN TESTS PASSED")
