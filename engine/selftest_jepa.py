"""CPU self-test for the in-domain JEPA objective (bjepa_fm / bjepa_fm_semi, Option B).

No download: tiny random ViTModel / Dinov2Model injected into PhikonEncoder.
Checks, in order:
  1. token-dropping context encoder == the full forward when nothing is masked;
  2. NO LEAK: changing only the masked patches leaves the context tokens
     unchanged (and the old full-context mode demonstrably leaked);
  3. peft_bypass() gives exactly the frozen FM, even with trained adapters;
  4. L_adapt back-propagates into the DoRA adapters AND the predictor, and the
     predictor has its own optimiser group;
  5. TiledSegDataset emits bh / trc / full-image HV; the D4 transform is applied
     consistently to H (so B_H), and the HV algebra matches recomputed targets;
  6. the in-domain tau_e calibration matches h_edge_target;
  7. Sobel fix #9: the MSGE x-kernel differentiates along x;
  8. phase2_bench._train and semi_cotrain.train_semi run with the JEPA term
     (labelled and unlabelled batches) and the weights change.
Run:  python selftest_jepa.py
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("BJEPA_REPO", str(HERE / "B-JEPA"))
import tempfile
os.environ.setdefault("BJEPA_STATE_ROOT", tempfile.mkdtemp(prefix="bjepa_selftest_"))

from bjepa_locator import ensure_importable
ensure_importable()

import numpy as np
import torch

import bjepa.teacher as T
from bjepa.boundary_gt import h_edge_target
from bjepa.hv import (_grad_hv, _sobel_kernels, hv_fliplr, hv_rot90, hv_targets)
from bjepa.models.lora import peft_bypass
from bjepa.models.segmodel import SegModel, default_arch
from bjepa.stain import get_normalizer, reset_normalizer
from config_seg import scfg
import phase2_bench
import seg_data
import semi_cotrain as SC


def _tiny(kind="vit"):
    if kind == "vit":
        from transformers import ViTConfig, ViTModel
        c = ViTConfig(hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                      intermediate_size=128, image_size=224, patch_size=16)
        return ViTModel(c)
    from transformers import Dinov2Config, Dinov2Model
    c = Dinov2Config(hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                     mlp_ratio=2, image_size=224, patch_size=16)
    return Dinov2Model(c)


def _ok(msg):
    print(f"  OK  {msg}", flush=True)


# --------------------------------------------------------------------------- #
def check_context(kind):
    torch.manual_seed(0)
    enc = T.PhikonEncoder(model=_tiny(kind)).eval()
    x = torch.randn(2, 3, 224, 224)
    allidx = torch.arange(196)
    with torch.no_grad():
        full = enc.forward_tokens(x)
        ctx = enc.forward_context(x, allidx)
    assert torch.allclose(full, ctx, atol=1e-5), (full - ctx).abs().max()
    _ok(f"[{kind}] context encoder with no mask == full forward")

    keep = torch.arange(0, 98)                   # top half of the grid visible
    x2 = x.clone()
    x2[:, :, 112:, :] = torch.randn_like(x2[:, :, 112:, :])   # change ONLY masked rows
    with torch.no_grad():
        a = enc.forward_context(x, keep)
        b = enc.forward_context(x2, keep)
    assert torch.allclose(a, b, atol=1e-6), "masked patches leak into the context"
    _ok(f"[{kind}] no leak: masked pixels do not change the context tokens")
    os.environ["BJEPA_CONTEXT_MODE"] = "full"
    try:
        with torch.no_grad():
            a0 = enc.forward_context(x, keep)
            b0 = enc.forward_context(x2, keep)
    finally:
        os.environ.pop("BJEPA_CONTEXT_MODE")
    assert not torch.allclose(a0, b0, atol=1e-4), "old mode should leak"
    _ok(f"[{kind}] old full-context mode leaked (max diff {(a0 - b0).abs().max():.3f})")


def check_bypass():
    torch.manual_seed(0)
    enc = T.PhikonEncoder(model=_tiny()).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        ref = enc.forward_tokens(x)
    enc.apply_peft(kind="dora", r=4, alpha=8.0)
    with torch.no_grad():
        for n, p in enc.named_parameters():
            if p.requires_grad:
                p.add_(0.05 * torch.randn_like(p))      # pretend the adapters trained
        adapted = enc.forward_tokens(x)
        with peft_bypass():
            frozen = enc.forward_tokens(x)
    assert not torch.allclose(adapted, ref, atol=1e-4)
    assert torch.allclose(frozen, ref, atol=1e-5), (frozen - ref).abs().max()
    _ok("peft_bypass() == the frozen FM (adapted encoder differs)")


def _model(enable_hv=False):
    arch = default_arch(); arch["decoder"] = "unet"
    sm = SegModel(arch, regime="lora", backbone="phikon",
                  encoder=T.PhikonEncoder(model=_tiny()), enable_hv=enable_hv)
    sm.enable_lora(kind="dora", r=4, alpha=8.0)
    sm.enable_jepa(pred_dim=32, depth=2, heads=2)
    return sm


def check_grads():
    torch.manual_seed(0)
    m = _model().train()
    groups = m.lora_and_heads_groups(1e-4, 1e-3)
    assert len(groups) == 3 and groups[2]["params"], "predictor param group missing"
    img = torch.randn(2, 3, 224, 224)
    bh = (torch.rand(2, 196) > 0.7).float()
    trc = torch.ones(2, 196)
    from bjepa.masking import sample_masks
    ctx, tgt = sample_masks(0.5, rng=np.random.RandomState(0))
    assert len(set(ctx.tolist()) & set(tgt.tolist())) == 0
    loss, comps = m.jepa_loss(img, bh, trc, ctx, tgt, mu=0.3)
    loss.backward()
    ad = [p for n, p in m.encoder.named_parameters() if p.requires_grad]
    assert ad and all(p.grad is not None for p in ad), "adapters got no gradient"
    assert sum(float(p.grad.abs().sum()) for p in ad) > 0
    assert all(p.grad is not None for p in m.jepa.parameters() if p.requires_grad)
    base = [p for n, p in m.encoder.named_parameters() if not p.requires_grad]
    assert all(p.grad is None for p in base), "frozen FM weights got a gradient"
    _ok(f"L_adapt={float(loss):.3f} (salt {comps['salt']:.3f}, bnd {comps['bnd']:.3f}) "
        f"-> grads reach {len(ad)} adapter tensors + predictor; base stays frozen")


# --------------------------------------------------------------------------- #
def _blobs(h, w, n, seed):
    rng = np.random.RandomState(seed)
    inst = np.zeros((h, w), np.int32)
    yy, xx = np.mgrid[0:h, 0:w]
    rgb = np.full((h, w, 3), 235, np.uint8)
    for i in range(1, n + 1):
        cy, cx = rng.randint(8, h - 8), rng.randint(8, w - 8)
        r = rng.randint(5, 11)
        m = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
        inst[m] = i
        rgb[m] = (90 + rng.randint(0, 40), 40 + rng.randint(0, 30), 140 + rng.randint(0, 40))
    return rgb, inst


def _samples(n=4, size=300):
    return [seg_data.ArraySample(*_blobs(size, size, 25, s)) for s in range(n)]


def check_dataset():
    reset_normalizer()
    samples = _samples()
    get_normalizer(reference_uint8=samples[0].load()[0])
    scfg.jepa_tau = 0.0
    tau = seg_data.calibrate_h_edge_tau(samples, seed=0)
    assert tau in seg_data.TAU_GRID
    # calibration maths == h_edge_target
    _, H = seg_data._fit_normalizer(samples).normalize(samples[1].load()[0])
    Hc = H[:224, :224]
    g = seg_data._h_grad(Hc)
    import cv2
    pooled = cv2.resize((g >= tau).astype(np.float32), (14, 14),
                        interpolation=cv2.INTER_AREA) >= scfg.jepa_occupancy
    assert np.array_equal(pooled.astype(np.float32),
                          h_edge_target(Hc, tau=tau, occupancy=scfg.jepa_occupancy))
    _ok(f"in-domain tau_e calibration ({tau}) uses the h_edge_target maths")

    ds = seg_data.TiledSegDataset(samples, train=True, with_hv=True, with_jepa=True,
                                  jepa_tau=tau)
    assert ds._hvs is not None
    for k in range(len(ds)):
        np.random.seed(1000 + k)
        it = ds[k]
        assert it["bh"].shape == (196,) and it["trc"].shape == (196,)
        assert it["hv"].shape == (2, 224, 224)
        # replay the same RNG draws to rebuild the expected maps
        np.random.seed(1000 + k)
        ii, y, x = ds._index[k]
        Hk = ds._Hs[ii][y:y + 224, x:x + 224].astype(np.float32)
        hv = ds._hvs[ii][:, y:y + 224, x:x + 224]
        kk = np.random.randint(0, 4)
        if kk:
            Hk, hv = np.rot90(Hk, kk), hv_rot90(hv, kk)
        if np.random.rand() < 0.5:
            Hk, hv = np.fliplr(Hk), hv_fliplr(hv)
        exp_bh = h_edge_target(np.ascontiguousarray(Hk), tau=tau,
                               occupancy=scfg.jepa_occupancy).reshape(-1)
        assert np.array_equal(it["bh"].numpy(), exp_bh), f"B_H not D4-consistent @ {k}"
        assert np.allclose(it["hv"].numpy(), hv, atol=1e-6), f"HV not consistent @ {k}"
    _ok(f"dataset: {len(ds)} tiles carry bh/trc/hv, D4 applied consistently to H and HV")

    # HV algebra == recomputing the targets on the transformed full image
    _, inst = samples[0].load()
    for kk in range(4):
        for fl in (False, True):
            a = hv_rot90(hv_targets(inst), kk)
            ref = np.rot90(inst, kk)
            if fl:
                a, ref = hv_fliplr(a), np.fliplr(ref)
            assert np.allclose(a, hv_targets(np.ascontiguousarray(ref)), atol=1e-5)
    _ok("HV D4 algebra == targets recomputed on the transformed image (8 ops)")
    return samples, tau


def check_sobel():
    ramp = torch.arange(32, dtype=torch.float32)
    xmap = ramp.view(1, 32).expand(32, 32)                # varies along x (columns)
    ymap = ramp.view(32, 1).expand(32, 32)                # varies along y (rows)
    hv = torch.stack([xmap, ymap])[None]
    kh, kv = _sobel_kernels(5, hv.device, hv.dtype)
    g = _grad_hv(hv, kh, kv)[0, :, 8:24, 8:24]
    assert g[0].abs().mean() > 0.5 and g[1].abs().mean() > 0.5, "fix #9 not active"
    os.environ["BJEPA_SOBEL_FIX"] = "0"
    try:
        kh0, kv0 = _sobel_kernels(5, hv.device, hv.dtype)
    finally:
        os.environ.pop("BJEPA_SOBEL_FIX")
    g0 = _grad_hv(hv, kh0, kv0)[0, :, 8:24, 8:24]
    assert g0[0].abs().mean() < 1e-4, "old kernels should miss the x-ramp"
    _ok("MSGE Sobel: x-map differentiated along x (old kernels gave 0 on an x-ramp)")


def check_trainers(samples, tau):
    torch.manual_seed(0)
    scfg.use_enhanced_loss = False
    lab = seg_data.TiledSegDataset(samples[:2], train=True, with_hv=True,
                                   with_jepa=True, jepa_tau=tau)
    ul = seg_data.TiledSegDataset(samples[2:], train=True, with_jepa=True, jepa_tau=tau)
    val = seg_data.TiledSegDataset(samples[3:], train=False)
    L = lambda d, s: phase2_bench._loader(d, 2, s)
    m = _model(enable_hv=True)
    snap = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
    phase2_bench._train(m, L(lab, True), L(val, False), regime="lora", kind="nuclei",
                        dataset="pannuke", epochs=1, select_metric="dice",
                        verbose_tag="selftest")
    moved = [n for n, p in m.named_parameters()
             if p.requires_grad and not torch.equal(p.detach().cpu(), snap[n].cpu())]
    assert any(n.startswith("jepa.") for n in moved), "predictor did not train"
    assert any(n.startswith("encoder.") for n in moved), "adapters did not train"
    _ok(f"phase2_bench._train with L_seg + lambda*L_adapt ({len(moved)} tensors moved)")

    m = _model(enable_hv=False)
    snap = {n: p.detach().clone() for n, p in m.jepa.named_parameters()}
    lab_g = seg_data.TiledSegDataset(samples[:2], train=True, with_jepa=True, jepa_tau=tau)
    m2, _ = SC.train_semi(m, L(lab_g, True), L(ul, True), None, regime="lora",
                          kind="gland", epochs=1, lambda_cons=1.0, ema_decay=0.9,
                          select_metric="dice", verbose_tag="selftest")
    assert any(not torch.equal(p.detach().cpu(), snap[n].cpu())
               for n, p in m2.jepa.named_parameters())
    _ok("semi_cotrain.train_semi with L_adapt on labelled + unlabelled tiles")


if __name__ == "__main__":
    try:
        for kind in ("vit", "dinov2"):
            check_context(kind)
        check_bypass()
        check_grads()
        samples, tau = check_dataset()
        check_sobel()
        check_trainers(samples, tau)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"FAILED: {e}")
        sys.exit(1)
    print("\nALL IN-DOMAIN JEPA TESTS PASSED")
