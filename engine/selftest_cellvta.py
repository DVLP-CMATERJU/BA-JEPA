"""Local wiring test for the CellVTA cross-attention decoder.

CPU, no download (tiny ViT injected into PhikonEncoder).  Validates:
  1. CellVTAHead standalone — (sem@224, fused 256@224) contract + raw-image stem
     + cross-attention spatial injection;
  2. SegModel(decoder='cellvta') + HV (nuclei) — forward(return_hv) shapes + backward;
  3. SegModel(decoder='cellvta') NO HV (GlaS path) — (sem,bnd) + backward;
  4. the cross-attn injector actually has trainable params that update;
  5. decoder flows through default_arch via BJEPA_DECODER=cellvta.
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
from bjepa.models.decoder import CellVTAHead, SegFormerHead
from bjepa.models.segmodel import SegModel, default_arch


def _tiny():
    c = ViTConfig(hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                  intermediate_size=128, image_size=224, patch_size=16)
    return ViTModel(c)


def check_cellvta_head():
    print("\n=== 1. CellVTAHead standalone ===")
    torch.manual_seed(0)
    head = CellVTAHead(in_dim=64, num_inputs=4, channels=32, hidden=256, attn_heads=8)
    feats = [torch.randn(2, 64, 14, 14) for _ in range(4)]
    img = torch.randn(2, 3, 224, 224)
    sem, fused = head(feats, img)
    assert sem.shape == (2, 1, 224, 224), sem.shape
    assert fused.shape == (2, 256, 224, 224), fused.shape   # SAME contract
    # the injector must contribute trainable params
    inj = sum(p.numel() for p in head.inject.parameters())
    assert inj > 0, "cross-attn injector has no params"
    # backward updates the injector
    opt = torch.optim.SGD(head.parameters(), lr=1.0)
    before = [p.detach().clone() for p in head.inject.parameters()][:3]
    (sem.mean() + fused.mean()).backward(); opt.step()
    assert any((a != b).any() for a, b in zip(
        before, list(head.inject.parameters())[:3])), "injector did not train"
    print(f"  CellVTA (sem,fused)={tuple(sem.shape)},{tuple(fused.shape)}; "
          f"injector params={inj} train OK")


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
    s2, b2, hvn = smg(x, return_hv=True)
    assert hvn is None
    opt = torch.optim.SGD(smg.dec_and_heads_params(), lr=1.0)
    (sem.mean() + bnd.mean()).backward(); opt.step()
    print(f"  no-HV (GlaS): (sem,bnd) OK, hv=None graceful, decoder trains")


def check_env_flow():
    print("\n=== 5. BJEPA_DECODER=cellvta -> default_arch ===")
    import importlib
    import bjepa.models.segmodel as S
    for val, exp in (("cellvta", "cellvta"), ("cell-vta", "cellvta"),
                     ("unet", "unet"), ("segformer", "segformer")):
        os.environ["BJEPA_DECODER"] = val
        importlib.reload(S)
        assert S.default_arch()["decoder"] == exp, (val, S.default_arch()["decoder"])
    os.environ.pop("BJEPA_DECODER", None)
    importlib.reload(S)
    assert S.default_arch()["decoder"] == "segformer"   # default
    print("  env mapping {cellvta,cell-vta->cellvta; unet->unet; default->segformer} OK")


if __name__ == "__main__":
    try:
        check_cellvta_head()
        check_segmodel("cellvta")
        check_env_flow()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"FAILED: {e}")
        sys.exit(1)
    print("\nALL CELLVTA-DECODER TESTS PASSED")
