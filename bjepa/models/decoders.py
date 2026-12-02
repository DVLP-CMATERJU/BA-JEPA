"""Read-outs over the four tapped token maps (Section sec:decoder).

Each dense head returns ``(semantic logits, fused features)`` at 224 px; the
boundary and distance heads both read the fused features.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import cfg


def _to_tile(x: torch.Tensor) -> torch.Tensor:
    if x.shape[-2:] == (cfg.tile, cfg.tile):
        return x
    return F.interpolate(x, size=(cfg.tile, cfg.tile), mode="bilinear", align_corners=False)


def _project(proj: nn.ModuleList, feats: List[torch.Tensor]) -> torch.Tensor:
    feats = feats[-len(proj):]
    ref = feats[0].shape[-2:]
    outs = []
    for p, f in zip(proj, feats):
        if f.shape[-2:] != ref:
            f = F.interpolate(f, size=ref, mode="bilinear", align_corners=False)
        outs.append(p(f))
    return torch.cat(outs, dim=1)


class SegFormerHead(nn.Module):
    """All-MLP head: fuse at the token grid, then upsample bilinearly."""

    def __init__(self, in_dim: int, num_inputs: int = 4, channels: int = 128,
                 hidden: int = 256) -> None:
        super().__init__()
        self.proj = nn.ModuleList([nn.Conv2d(in_dim, channels, 1) for _ in range(num_inputs)])
        self.fuse = nn.Sequential(nn.Conv2d(channels * num_inputs, hidden, 1),
                                  nn.BatchNorm2d(hidden), nn.GELU())
        self.sem = nn.Conv2d(hidden, 1, 1)

    def forward(self, feats: List[torch.Tensor], img: torch.Tensor = None):
        fused = _to_tile(self.fuse(_project(self.proj, feats)))
        return self.sem(fused), fused


class _ConvBNAct(nn.Sequential):
    def __init__(self, cin: int, cout: int, k: int = 3, s: int = 1) -> None:
        super().__init__(nn.Conv2d(cin, cout, k, stride=s, padding=k // 2, bias=False),
                         nn.BatchNorm2d(cout), nn.GELU())


class _UpBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1)
        self.fuse = nn.Sequential(_ConvBNAct(out_ch + skip_ch, out_ch),
                                  _ConvBNAct(out_ch, out_ch))

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if skip.shape[-2:] != x.shape[-2:]:
            skip = F.interpolate(skip, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([x, skip], dim=1))


class _CrossAttnInject(nn.Module):
    """Bottleneck tokens attend to the 1/8-resolution stem features."""

    def __init__(self, dim: int, kv_ch: int, heads: int = 8) -> None:
        super().__init__()
        self.q_norm = nn.LayerNorm(dim)
        self.kv_proj = nn.Conv2d(kv_ch, dim, 1)
        self.kv_norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2),
                                 nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, bottleneck: torch.Tensor, spatial: torch.Tensor) -> torch.Tensor:
        b, c, h, w = bottleneck.shape
        q = bottleneck.flatten(2).transpose(1, 2)
        kv = self.kv_norm(self.kv_proj(spatial).flatten(2).transpose(1, 2))
        q = q + self.attn(self.q_norm(q), kv, kv, need_weights=False)[0]
        q = q + self.ffn(q)
        return q.transpose(1, 2).reshape(b, c, h, w)


class UNetHead(nn.Module):
    """Tapped maps form the bottleneck; a CNN stem on the raw tile supplies skips
    at 1, 1/2, 1/4 and 1/8 resolution (14 -> 28 -> 56 -> 112 -> 224)."""

    def __init__(self, in_dim: int, num_inputs: int = 4, channels: int = 128,
                 hidden: int = 256, inject: bool = False) -> None:
        super().__init__()
        self.proj = nn.ModuleList([nn.Conv2d(in_dim, channels, 1) for _ in range(num_inputs)])
        self.bottleneck = _ConvBNAct(channels * num_inputs, hidden)
        self.stem1 = _ConvBNAct(3, 32)
        self.stem2 = _ConvBNAct(32, 64, s=2)
        self.stem3 = _ConvBNAct(64, 128, s=2)
        self.stem4 = _ConvBNAct(128, 256, s=2)
        self.inject = _CrossAttnInject(hidden, kv_ch=256) if inject else None
        self.up1 = _UpBlock(hidden, 256, 128)
        self.up2 = _UpBlock(128, 128, 96)
        self.up3 = _UpBlock(96, 64, 64)
        self.up4 = _UpBlock(64, 32, hidden)
        self.sem = nn.Conv2d(hidden, 1, 1)

    def forward(self, feats: List[torch.Tensor], img: torch.Tensor):
        d = self.bottleneck(_project(self.proj, feats))
        e1 = self.stem1(img)
        e2 = self.stem2(e1)
        e3 = self.stem3(e2)
        e4 = self.stem4(e3)
        if self.inject is not None:
            d = self.inject(d, e4)
        d = self.up1(d, e4)
        d = self.up2(d, e3)
        d = self.up3(d, e2)
        d = _to_tile(self.up4(d, e1))
        return self.sem(d), d


class CellVTAHead(UNetHead):
    """U-Net plus a cross-attention spatial-prior injector at the bottleneck."""

    def __init__(self, in_dim: int, num_inputs: int = 4, channels: int = 128,
                 hidden: int = 256) -> None:
        super().__init__(in_dim, num_inputs, channels, hidden, inject=True)


class LinearProbeHead(nn.Module):
    """Two 1x1 convolutions on the final token map: configuration (a)."""

    def __init__(self, in_dim: int) -> None:
        super().__init__()
        self.sem = nn.Conv2d(in_dim, 1, 1)
        self.bnd = nn.Conv2d(in_dim, 1, 1)

    def forward(self, feat: torch.Tensor):
        return _to_tile(self.sem(feat)), _to_tile(self.bnd(feat))


class BoundaryHead(nn.Module):
    def __init__(self, in_ch: int) -> None:
        super().__init__()
        self.head = nn.Sequential(nn.Conv2d(in_ch, in_ch // 2, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(in_ch // 2, 1, 1))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.head(feat)

    @torch.no_grad()
    def warm_start_from(self, aux: nn.Module) -> bool:
        """Copy the stage-1 boundary head (Linear-GELU-Linear) into the two convs
        when widths match; the 3x3 conv receives it as its centre tap."""
        lin1, lin2 = aux.fc[0], aux.fc[2]
        conv1, conv2 = self.head[0], self.head[2]
        if lin1.weight.shape != (conv1.out_channels, conv1.in_channels):
            return False
        if lin2.weight.shape != (conv2.out_channels, conv2.in_channels):
            return False
        conv1.weight.zero_()
        conv1.weight[:, :, 1, 1] = lin1.weight
        conv1.bias.copy_(lin1.bias)
        conv2.weight.copy_(lin2.weight[:, :, None, None])
        conv2.bias.copy_(lin2.bias)
        return True


class HVHead(nn.Module):
    """Horizontal and vertical distance maps in [-1, 1] (Eq. hv)."""

    def __init__(self, in_ch: int) -> None:
        super().__init__()
        self.head = nn.Sequential(nn.Conv2d(in_ch, in_ch // 2, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(in_ch // 2, 2, 1))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.head(feat))


DECODERS = {"segformer": SegFormerHead, "unet": UNetHead, "cellvta": CellVTAHead}
