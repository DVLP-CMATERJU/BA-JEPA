"""Local wiring test for the switchable SegFormer/U-Net decoder.

CPU, no download (tiny ViT injected into PhikonEncoder).  Validates:
  1. UNetHead standalone — (sem@224, fused 256@224) contract + raw-image stem;
  2. SegModel(decoder='unet') + HV (nuclei) — forward(return_hv) shapes + backward;
  3. SegModel(decoder='unet') NO HV (GlaS path) — (sem,bnd) + backward;
  4. SegModel(decoder='segformer') still works (regression);
  5. decoder flows through default_arch via BJEPA_DECODER env.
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
from bjepa.models.decoder import UNetHead, SegFormerHead
from bjepa.models.segmodel import SegModel, default_arch


def _tiny():
    c = ViTConfig(hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                  intermediate_size=128, image_size=224, patch_size=16)
    return ViTModel(c)


def check_unet_head():
    print("\n=== 1. UNetHead standalone ===")
    torch.manual_seed(0)
    head = UNetHead(in_dim=64, num_inputs=4, channels=32, hidden=256)
    feats = [torch.randn(2, 64, 14, 14) for _ in range(4)]
    img = torch.randn(2, 3, 224, 224)
    sem, fused = head(feats, img)
    assert sem.shape == (2, 1, 224, 224), sem.shape
    assert fused.shape == (2, 256, 224, 224), fused.shape   # SAME contract as SegFormer
    # SegFormerHead must accept (feats, img) too and ignore img
    sf = SegFormerHead(in_dim=64, hidden=256)
    s2, f2 = sf(feats, img)
    assert s2.shape == (2, 1, 224, 224) and f2.shape == (2, 256, 224, 224)
    print(f"  UNet (sem,fused)={tuple(sem.shape)},{tuple(fused.shape)}; "
          "SegFormer accepts img OK")


def _segmodel(decoder, enable_hv):
    arch = default_arch(); arch["decoder"] = decoder
    sm = SegModel(arch, regime="lora", backbone="phikon",
                  encoder=T.PhikonEncoder(model=_tiny()), enable_hv=enable_hv)
    sm.enable_lora(kind="dora", r=4, alpha=8.0)
    return sm


def check_segmodel(decoder):
    print(f"\n=== SegModel(decoder={decoder}) ===")
    x = torch.randn(2, 3, 224, 224)

    # --- nuclei path: HV on ---
    torch.manual_seed(0)
    sm = _segmodel(decoder, enable_hv=True)
    assert getattr(sm, "decoder_kind", "segformer") == decoder
    out2 = sm(x)
    assert len(out2) == 2, "default forward must stay (sem,bnd)"
    sem, bnd, hv = sm(x, return_hv=True)
    assert sem.shape == (2, 1, 224, 224) and bnd.shape == (2, 1, 224, 224)
    assert hv.shape == (2, 2, 224, 224), hv.shape
    params = sm.dec_and_heads_params()
    assert all(any(p is q for q in params) for p in sm.hv_head.parameters())
    opt = torch.optim.SGD([p for p in sm.parameters() if p.requires_grad], lr=1.0)
    before = [p.detach().clone() for p in sm.head.parameters()][:3]
    (sem.mean() + bnd.mean() + hv.mean()).backward(); opt.step()
    assert any((a != b).any() for a, b in zip(
        before, list(sm.head.parameters())[:3])), "decoder did not train"
    print(f"  +HV (nuclei): (sem,bnd,hv) shapes OK, decoder trains")

    # --- GlaS path: HV off, must still give (sem,bnd) and train ---
    torch.manual_seed(1)
    smg = _segmodel(decoder, enable_hv=False)
    assert smg.hv_head is None
    sem, bnd = smg(x)
    assert sem.shape == (2, 1, 224, 224) and bnd.shape == (2, 1, 224, 224)
    # return_hv on a no-HV model yields hv=None (graceful)
    s2, b2, hvn = smg(x, return_hv=True)
    assert hvn is None
    opt = torch.optim.SGD(smg.dec_and_heads_params(), lr=1.0)
    (sem.mean() + bnd.mean()).backward(); opt.step()
    print(f"  no-HV (GlaS): (sem,bnd) OK, hv=None graceful, decoder trains")


def check_env_flow():
    print("\n=== 5. BJEPA_DECODER env -> default_arch ===")
    import importlib
    import bjepa.models.segmodel as S
    for val, exp in (("unet", "unet"), ("segformer", "segformer"), ("u-net", "unet")):
        os.environ["BJEPA_DECODER"] = val
        importlib.reload(S)
        assert S.default_arch()["decoder"] == exp, (val, S.default_arch()["decoder"])
    os.environ.pop("BJEPA_DECODER", None)
    importlib.reload(S)
    assert S.default_arch()["decoder"] == "segformer"   # default
    print("  env mapping {unet,u-net->unet; segformer/unset->segformer} OK")


if __name__ == "__main__":
    try:
        check_unet_head()
        check_segmodel("unet")
        check_segmodel("segformer")
        check_env_flow()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"FAILED: {e}")
        sys.exit(1)
    print("\nALL UNET-DECODER TESTS PASSED")
