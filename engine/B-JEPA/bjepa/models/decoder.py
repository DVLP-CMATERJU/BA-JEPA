"""Segmentation decoders — Architecture Module 8.

  * ``SegFormerHead``   — All-MLP head over the four ViT feature maps (fuse at the
                          ViT grid, then bilinear-upsample).  Cheap; the default.
  * ``UNetHead``        — CellViT/HoVer-style U-Net: fuse the four ViT maps as the
                          bottleneck, then PROGRESSIVELY deconv to image
                          resolution with skip connections from a CNN stem run on
                          the RAW image.  Restores the high-res spatial detail ViT
                          tokenization (224->14x14) discards — the key lever for
                          dense, touching nuclei (PanNuke bPQ).  Same
                          ``(sem, fused@img)`` contract as SegFormerHead, so the
                          Boundary/HV heads are unchanged.  Helps GlaS too.
  * ``LinearProbeHead`` — minimal 1x1-conv head on the final frozen feature map
                          (the PRIMARY frozen-probe regime; deliberately
                          low-capacity so random features are genuinely useless).

Pick the decoder with ``arch["decoder"] in {"segformer","unet"}`` (env
``BJEPA_DECODER``).  The decoder is a READOUT — switching it does not touch the
B-JEPA encoder adaptation; it only reads those features at higher
spatial fidelity.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import IMG_SIZE


class _Upsample(nn.Module):
    """grid-resolution feature map -> img_size, with a configurable operator."""

    def __init__(self, ch: int, kind: str = "bilinear"):
        super().__init__()
        self.kind = kind
        if kind == "transposed":
            self.op = nn.ConvTranspose2d(ch, ch, 4, stride=2, padding=1)
        elif kind == "pixel-shuffle":
            self.op = nn.Sequential(nn.Conv2d(ch, ch * 4, 1), nn.PixelShuffle(2))
        else:
            self.op = None

    def forward(self, x):
        if self.op is not None:
            x = self.op(x)                       # 2x learned upsample
        return F.interpolate(x, size=(IMG_SIZE, IMG_SIZE), mode="bilinear",
                             align_corners=False)


class SegFormerHead(nn.Module):
    def __init__(self, in_dim: int, num_inputs: int = 4, channels: int = 128,
                 hidden: int = 256, upsampling: str = "bilinear"):
        super().__init__()
        self.num_inputs = num_inputs
        self.proj = nn.ModuleList([nn.Conv2d(in_dim, channels, 1) for _ in range(num_inputs)])
        self.fuse = nn.Sequential(
            nn.Conv2d(channels * num_inputs, hidden, 1),
            nn.BatchNorm2d(hidden),
            nn.GELU(),
        )
        self.up = _Upsample(hidden, upsampling)
        self.sem = nn.Conv2d(hidden, 1, 1)
        self.hidden = hidden

    def forward(self, feats: List[torch.Tensor], img: torch.Tensor = None):
        """feats: list of B×in_dim×g×g (all same g for a ViT).  ``img`` is
        accepted for a uniform decoder interface and ignored here.  Returns
        (sem_logits B×1×H×W, fused_feat_at_img B×hidden×H×W)."""
        feats = feats[-self.num_inputs:]
        ref = feats[0].shape[-2:]
        outs = []
        for p, f in zip(self.proj, feats):
            if f.shape[-2:] != ref:
                f = F.interpolate(f, size=ref, mode="bilinear", align_corners=False)
            outs.append(p(f))
        x = self.fuse(torch.cat(outs, dim=1))     # B×hidden×g×g
        fused = self.up(x)                        # B×hidden×H×W
        sem = self.sem(fused)
        return sem, fused


# --------------------------------------------------------------------------- #
# U-Net decoder (CellViT/HoVer-style) — high-resolution skip connections        #
# --------------------------------------------------------------------------- #
class _ConvBNAct(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1):
        super().__init__(
            nn.Conv2d(cin, cout, k, stride=s, padding=k // 2, bias=False),
            nn.BatchNorm2d(cout), nn.GELU())


class _UpBlock(nn.Module):
    """2x transposed-conv upsample -> concat the (resolution-matched) skip ->
    two ConvBNAct refinements."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1)
        self.fuse = nn.Sequential(_ConvBNAct(out_ch + skip_ch, out_ch),
                                  _ConvBNAct(out_ch, out_ch))

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if skip.shape[-2:] != x.shape[-2:]:       # robust to off-by-one grids
            skip = F.interpolate(skip, size=x.shape[-2:], mode="bilinear",
                                 align_corners=False)
        return self.fuse(torch.cat([x, skip], dim=1))


class UNetHead(nn.Module):
    """U-Net decoder: ViT maps -> bottleneck @ grid; CNN stem on the raw image ->
    high-res skip pyramid; progressive deconv (g -> g*2 -> ... -> img) with skip
    fusion.  Returns ``(sem, fused@img)`` exactly like SegFormerHead."""

    def __init__(self, in_dim: int, num_inputs: int = 4, channels: int = 128,
                 hidden: int = 256, **_ignore):
        super().__init__()
        self.num_inputs = num_inputs
        # ViT feature maps -> fused bottleneck at the (coarse) ViT grid
        self.proj = nn.ModuleList([nn.Conv2d(in_dim, channels, 1)
                                   for _ in range(num_inputs)])
        self.bottleneck = _ConvBNAct(channels * num_inputs, hidden)   # B×hidden×g×g
        # CNN stem on the RAW image -> skip pyramid at img, /2, /4, /8
        self.stem1 = _ConvBNAct(3, 32)            # img
        self.stem2 = _ConvBNAct(32, 64, s=2)      # /2
        self.stem3 = _ConvBNAct(64, 128, s=2)     # /4
        self.stem4 = _ConvBNAct(128, 256, s=2)    # /8
        # decoder: bottleneck(g) -> g*2 -> g*4 -> g*8 -> g*16 (= img for 224/16)
        self.up1 = _UpBlock(hidden, 256, 128)     # skip stem4 (/8)
        self.up2 = _UpBlock(128, 128, 96)         # skip stem3 (/4)
        self.up3 = _UpBlock(96, 64, 64)           # skip stem2 (/2)
        self.up4 = _UpBlock(64, 32, hidden)       # skip stem1 (img)
        self.sem = nn.Conv2d(hidden, 1, 1)
        self.hidden = hidden

    def forward(self, feats: List[torch.Tensor], img: torch.Tensor):
        feats = feats[-self.num_inputs:]
        ref = feats[0].shape[-2:]
        outs = []
        for p, f in zip(self.proj, feats):
            if f.shape[-2:] != ref:
                f = F.interpolate(f, size=ref, mode="bilinear", align_corners=False)
            outs.append(p(f))
        b = self.bottleneck(torch.cat(outs, dim=1))           # B×hidden×g×g
        e1 = self.stem1(img); e2 = self.stem2(e1)
        e3 = self.stem3(e2); e4 = self.stem4(e3)
        d = self.up1(b, e4)
        d = self.up2(d, e3)
        d = self.up3(d, e2)
        d = self.up4(d, e1)                                   # B×hidden×~img×~img
        if d.shape[-2:] != (IMG_SIZE, IMG_SIZE):
            d = F.interpolate(d, size=(IMG_SIZE, IMG_SIZE), mode="bilinear",
                              align_corners=False)
        return self.sem(d), d


# --------------------------------------------------------------------------- #
# CellVTA decoder — cross-attention spatial-prior injection into the ViT grid    #
# --------------------------------------------------------------------------- #
class _CrossAttnInject(nn.Module):
    """Inject high-resolution spatial-prior detail into the (coarse) ViT
    bottleneck via cross-attention — the CellVTA / ViT-Adapter idea, implemented
    DECODER-side so the frozen Phikon forward is never touched.

    Queries  = ViT bottleneck tokens (B×g*g×dim).
    Keys/Val = CNN spatial-prior tokens at a finer stride (B×s*s×dim).
    A pre-norm cross-attention block + FFN with residual connections; reshapes
    back to the bottleneck grid.  Cheap (g*g≈196 queries, s*s≈784 keys)."""

    def __init__(self, dim: int, kv_ch: int, heads: int = 8):
        super().__init__()
        self.q_norm = nn.LayerNorm(dim)
        self.kv_proj = nn.Conv2d(kv_ch, dim, 1)
        self.kv_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2),
                                 nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, bottleneck: torch.Tensor, spatial: torch.Tensor) -> torch.Tensor:
        B, C, g, gg = bottleneck.shape
        q = bottleneck.flatten(2).transpose(1, 2)               # B×(g*g)×C
        kv = self.kv_proj(spatial).flatten(2).transpose(1, 2)   # B×(s*s)×C
        kvn = self.kv_norm(kv)
        a, _ = self.attn(self.q_norm(q), kvn, kvn, need_weights=False)
        q = q + a
        q = q + self.ffn(q)
        return q.transpose(1, 2).reshape(B, C, g, gg)


class CellVTAHead(nn.Module):
    """CellVTA-style U-Net decoder: the four ViT maps form the bottleneck; a CNN
    spatial-prior stem on the RAW image is injected into that bottleneck via
    cross-attention (recovering high-res detail the 224->14x14 ViT tokenization
    discards), then a progressive deconv with skip fusion restores image
    resolution.  Same ``(sem, fused@img)`` contract as SegFormerHead/UNetHead, so
    the Boundary/HV heads are unchanged.  Pure readout — the frozen Phikon encoder
    and the B-JEPA adaptation are untouched.

    Ref: CellVTA (Zhang et al., arXiv 2504.00784, 2025) — CNN adapter injects
    spatial detail into a frozen ViT FM for cell instance segmentation; lineage
    ViT-Adapter (Chen et al., ICLR 2023)."""

    def __init__(self, in_dim: int, num_inputs: int = 4, channels: int = 128,
                 hidden: int = 256, attn_heads: int = 8, **_ignore):
        super().__init__()
        self.num_inputs = num_inputs
        # ViT feature maps -> fused bottleneck at the (coarse) ViT grid
        self.proj = nn.ModuleList([nn.Conv2d(in_dim, channels, 1)
                                   for _ in range(num_inputs)])
        self.bottleneck = _ConvBNAct(channels * num_inputs, hidden)   # B×hidden×g×g
        # CNN spatial-prior stem on the RAW image -> skip pyramid at img, /2, /4, /8
        self.stem1 = _ConvBNAct(3, 32)            # img
        self.stem2 = _ConvBNAct(32, 64, s=2)      # /2
        self.stem3 = _ConvBNAct(64, 128, s=2)     # /4
        self.stem4 = _ConvBNAct(128, 256, s=2)    # /8  (finer than the /16 ViT grid)
        # cross-attention injector: bottleneck queries attend to stem4 (/8) detail
        self.inject = _CrossAttnInject(hidden, kv_ch=256, heads=attn_heads)
        # decoder: bottleneck(g) -> g*2 -> g*4 -> g*8 -> g*16 (= img for 224/16)
        self.up1 = _UpBlock(hidden, 256, 128)     # skip stem4 (/8)
        self.up2 = _UpBlock(128, 128, 96)         # skip stem3 (/4)
        self.up3 = _UpBlock(96, 64, 64)           # skip stem2 (/2)
        self.up4 = _UpBlock(64, 32, hidden)       # skip stem1 (img)
        self.sem = nn.Conv2d(hidden, 1, 1)
        self.hidden = hidden

    def forward(self, feats: List[torch.Tensor], img: torch.Tensor):
        feats = feats[-self.num_inputs:]
        ref = feats[0].shape[-2:]
        outs = []
        for p, f in zip(self.proj, feats):
            if f.shape[-2:] != ref:
                f = F.interpolate(f, size=ref, mode="bilinear", align_corners=False)
            outs.append(p(f))
        b = self.bottleneck(torch.cat(outs, dim=1))           # B×hidden×g×g
        e1 = self.stem1(img); e2 = self.stem2(e1)
        e3 = self.stem3(e2); e4 = self.stem4(e3)
        b = self.inject(b, e4)                                # cross-attn injection
        d = self.up1(b, e4)
        d = self.up2(d, e3)
        d = self.up3(d, e2)
        d = self.up4(d, e1)                                   # B×hidden×~img×~img
        if d.shape[-2:] != (IMG_SIZE, IMG_SIZE):
            d = F.interpolate(d, size=(IMG_SIZE, IMG_SIZE), mode="bilinear",
                              align_corners=False)
        return self.sem(d), d


class LinearProbeHead(nn.Module):
    """1x1-conv linear probe on the final feature map (frozen-probe primary)."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.sem = nn.Conv2d(in_dim, 1, 1)
        self.bnd = nn.Conv2d(in_dim, 1, 1)

    def forward(self, feats: List[torch.Tensor]):
        f = feats[-1]
        sem = F.interpolate(self.sem(f), size=(IMG_SIZE, IMG_SIZE),
                            mode="bilinear", align_corners=False)
        bnd = F.interpolate(self.bnd(f), size=(IMG_SIZE, IMG_SIZE),
                            mode="bilinear", align_corners=False)
        return sem, bnd
