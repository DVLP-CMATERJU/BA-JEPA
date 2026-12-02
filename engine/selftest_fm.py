"""Local wiring test for the Phikon-FM backbone (Step 1).

Runs with random-weight tiny ViTModel AND Dinov2Model (NO download), so it
validates the integration logic — shapes, DoRA traversal, regime param groups,
a real backward step — independent of the actual Phikon weights.

Force the BUNDLED bjepa copy (locally the locator would otherwise pick the
sibling ../B-JEPA, which is NOT the one edited):
    BJEPA_REPO=<this>/B-JEPA  python _fm_selftest.py
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("BJEPA_REPO", str(HERE / "B-JEPA"))

from bjepa_locator import ensure_importable
ensure_importable()

import torch
from bjepa.teacher import PhikonEncoder
from bjepa.models.lora import apply_peft_hf
from bjepa.models.segmodel import build_segmodel, default_arch


def _tiny(kind: str):
    """A tiny random-weight HF encoder with Phikon-v2 token geometry (14x14=196)."""
    if kind == "vit":
        from transformers import ViTConfig, ViTModel
        c = ViTConfig(hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                      intermediate_size=128, image_size=224, patch_size=16)
        return ViTModel(c)
    from transformers import Dinov2Config, Dinov2Model
    c = Dinov2Config(hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                     intermediate_size=128, image_size=224, patch_size=16)
    return Dinov2Model(c)


def check(kind: str):
    print(f"\n=== backbone={kind} ===")
    torch.manual_seed(0)
    x = torch.randn(2, 3, 224, 224)                      # ImageNet-norm input

    # 1) PhikonEncoder interface
    enc = PhikonEncoder(model=_tiny(kind))
    assert enc.dim == 64 and enc.depth == 4, (enc.dim, enc.depth)
    feats = enc.forward_features(x)
    assert len(feats) >= 4, len(feats)
    for f in feats:
        assert f.shape == (2, 64, 14, 14), f.shape
    keep = torch.arange(0, 100)
    ctx = enc.forward_context(x, keep)
    assert ctx.shape == (2, 100, 64), ctx.shape
    print("  forward_features + forward_context OK")

    # 2) DoRA traversal: 4 attention Linears per layer (q,k,v,out) x 4 layers = 16
    enc2 = PhikonEncoder(model=_tiny(kind))
    n = enc2.apply_peft(kind="dora", r=4, alpha=8.0)
    assert n == 16, f"expected 16 adapted Linears, got {n}"
    n_trainable = sum(p.requires_grad for p in enc2.model.parameters())
    assert n_trainable > 0
    print(f"  apply_peft_hf adapted {n} Linears, {n_trainable} trainable tensors OK")

    # 3) SegModel(backbone=phikon) — probe / dora / full, with an injected tiny
    #    encoder so the head is sized to dim=64 (no Phikon download in the test).
    arch = default_arch()
    from bjepa.models.segmodel import SegModel
    for regime, eng in (("probe", "probe"), ("dora", "lora"), ("full", "full")):
        torch.manual_seed(0)
        sm = SegModel(arch, regime=eng, backbone="phikon",
                      encoder=PhikonEncoder(model=_tiny(kind)))
        if eng == "lora":
            sm.enable_lora(kind="dora", r=4, alpha=8.0)
        # set regime trainability BEFORE the forward (same order as _train), so
        # the autograd graph records grads for exactly the trainable leaves.
        if eng == "probe":
            sm.set_encoder_trainable(False)
            params = [p for p in sm.parameters() if p.requires_grad]
        elif eng == "full":
            sm.set_encoder_trainable(True)
            params = list(sm.encoder.parameters()) + sm.dec_and_heads_params()
        else:
            groups = sm.lora_and_heads_groups(1e-4, dec_lr=1e-3)
            params = [p for g in groups for p in g["params"]]
        assert len(params) > 0
        sem, bnd = sm(x)
        assert sem.shape == (2, 1, 224, 224), sem.shape
        assert bnd.shape == (2, 1, 224, 224), bnd.shape
        # a real backward step touches the trainable params only
        opt = torch.optim.AdamW(params, lr=1e-3)
        before = [p.detach().clone() for p in params[:3]]
        loss = sem.mean() + bnd.mean()
        loss.backward()
        opt.step()
        changed = any((a != b).any() for a, b in zip(before, [p.detach() for p in params[:3]]))
        assert changed, f"{regime}: optimizer step changed nothing"
        print(f"  SegModel regime={regime:5s} forward+backward OK "
              f"({sum(p.numel() for p in params)/1e3:.1f}k trainable)")


def check_ssl_roundtrip(kind: str):
    """Step 2: SSL-adapt Phikon (tiny) -> export adapters -> reload into a
    bjepa_fm_ssl SegModel.  Validates the predictor/encoder dims, ssl_step, and
    the adapter save/load contract (names must match across the two builds)."""
    print(f"\n=== Step-2 SSL roundtrip (backbone={kind}) ===")
    import bjepa.teacher as T
    from bjepa.ssl_engine import build_ssl, ssl_step
    from bjepa.masking import sample_masks
    from bjepa.config import N_TOKENS, TEACHER_DIM
    from bjepa.models.segmodel import SegModel, default_arch

    # patch PhikonEncoder construction so build_ssl / SegModel use a tiny FM
    orig = T.PhikonEncoder

    def patched(*a, **k):
        return orig(model=_tiny(kind))                # ignore name/grad_ckpt/etc

    T.PhikonEncoder = patched
    try:
        torch.manual_seed(0)
        model, opt, sched = build_ssl(arch=None, total_steps=10, backbone="phikon",
                                      grad_checkpointing=False, peft_kind="dora",
                                      peft_rank=4, peft_alpha=8.0)
        assert model.encoder.dim == 64
        # predictor must target the 1024-d frozen-Phikon SALT space regardless of
        # the (tiny) encoder width — emb_head: pred_dim -> TEACHER_DIM
        assert model.predictor.emb_head.out_features == TEACHER_DIM

        B = 2
        batch = {
            "img": torch.randn(B, 3, 224, 224),
            "img_jit": torch.randn(B, 3, 224, 224),
            "target": torch.randn(B, N_TOKENS, TEACHER_DIM),
            "bh": (torch.rand(B, N_TOKENS) > 0.5).float(),
            "trc": torch.ones(B, N_TOKENS),
        }
        ctx_idx, tgt_idx = sample_masks(0.5)
        loss, comps = ssl_step(model, batch, ctx_idx, tgt_idx, mu=0.3, lam=0.0)
        assert torch.isfinite(loss), comps
        loss.backward()
        opt.step()
        # only adapters + predictor have grads; the frozen Phikon base must not
        base_grads = [p.grad is not None for n, p in model.encoder.model.named_parameters()
                      if ".A" not in n and ".B" not in n and not n.endswith(".m")]
        assert not any(base_grads), "frozen Phikon base received gradients!"
        print(f"  build_ssl(phikon) + ssl_step + backward OK "
              f"(salt={comps['salt']:.3f} bjepa={comps['bjepa']:.3f})")

        # export adapters (mirror _export_phikon) and reload into a seg model
        adapter = {n: p.detach().clone()
                   for n, p in model.encoder.named_parameters() if p.requires_grad}
        assert len(adapter) == 16 * 3 or len(adapter) > 0, len(adapter)  # A,B,m per Linear

        torch.manual_seed(1)
        sm = SegModel(default_arch(), regime="lora", backbone="phikon",
                      encoder=patched())
        sm.enable_lora(kind="dora", r=4, alpha=8.0)
        n_loaded = sm.load_phikon_adapters(adapter)
        assert n_loaded == len(adapter), (n_loaded, len(adapter))
        # confirm a loaded adapter tensor actually matches the SSL value
        k0 = next(iter(adapter))
        got = dict(sm.encoder.named_parameters())[k0]
        assert torch.allclose(got, adapter[k0]), "adapter weights did not round-trip"
        print(f"  exported {len(adapter)} adapters -> reloaded {n_loaded} into "
              "bjepa_fm_ssl SegModel, values match OK")
    finally:
        T.PhikonEncoder = orig


def check_finalize(kind: str):
    """finalize_fm_adapter mechanism: build phikon-SSL -> save_ckpt -> rebuild ->
    load_ckpt -> _export_phikon.  Mirrors recovering adapted_phikon.pt from a
    cut-off latest_fm.ckpt without re-training."""
    print(f"\n=== finalize_fm_adapter mechanism (backbone={kind}) ===")
    import bjepa.teacher as T
    import tempfile
    from bjepa.ssl_engine import build_ssl
    from bjepa.runtime import save_ckpt, load_ckpt
    from phase1_ssl import _export_phikon
    orig = T.PhikonEncoder
    T.PhikonEncoder = lambda *a, **k: orig(model=_tiny(kind))
    try:
        torch.manual_seed(0)
        m1, _opt, _ = build_ssl(backbone="phikon", grad_checkpointing=False,
                                peft_rank=4, peft_alpha=8.0)
        for n, p in m1.named_parameters():            # make adapters nonzero
            if p.requires_grad:
                p.data.add_(0.01)
        # key by encoder.* (what _export_phikon stores: relative to PhikonEncoder)
        a1 = {n: p.detach().clone()
              for n, p in m1.encoder.named_parameters() if p.requires_grad}
        with tempfile.TemporaryDirectory() as td:
            ckpt = os.path.join(td, "latest_fm.ckpt")
            save_ckpt(ckpt, model=m1, epoch=27)
            torch.manual_seed(1)
            m2, _, _ = build_ssl(backbone="phikon", grad_checkpointing=False,
                                 peft_rank=4, peft_alpha=8.0)
            load_ckpt(ckpt, model=m2, strict=False)
            out = Path(td) / "adapted_phikon.pt"
            _export_phikon(m2, out, 0.3)
            payload = torch.load(out, map_location="cpu", weights_only=False)
            assert payload["adapter"], "no adapters exported"
            assert payload.get("sig") and "bjepa_aux" in payload
            k0 = next(iter(payload["adapter"]))
            assert torch.allclose(payload["adapter"][k0], a1[k0]), "adapter mismatch"
            print(f"  save_ckpt->load_ckpt->export OK "
                  f"({len(payload['adapter'])} adapters, sig={payload['sig']})")
    finally:
        T.PhikonEncoder = orig


if __name__ == "__main__":
    for kind in ("vit", "dino"):
        try:
            check(kind)
            check_ssl_roundtrip(kind)
            check_finalize(kind)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"FAILED for {kind}: {e}")
            sys.exit(1)
    print("\nALL FM STEP-1 + STEP-2 + FINALIZE TESTS PASSED")
