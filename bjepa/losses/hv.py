"""The distance-map objective, Eq. (hv):

    L_dist = ||H_hat - H||^2 + lambda_g ||F * (grad H_hat - grad H)||^2

The gradient of the horizontal map is taken along x and of the vertical map
along y, with HoVer-Net's normalised 5x5 Sobel kernels; F is the nuclear
foreground, so the gradient term is charged only inside objects.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..config import cfg


def _sobel(size: int, device, dtype):
    r = torch.arange(-(size // 2), size // 2 + 1, dtype=dtype, device=device)
    hh, vv = torch.meshgrid(r, r, indexing="ij")
    denom = hh * hh + vv * vv + 1e-15
    return (hh / denom).view(1, 1, size, size), (vv / denom).view(1, 1, size, size)


def hv_gradients(hv: torch.Tensor, size: int) -> torch.Tensor:
    kh, kv = _sobel(size, hv.device, hv.dtype)
    return torch.cat([F.conv2d(hv[:, 0:1], kh, padding=size // 2),
                      F.conv2d(hv[:, 1:2], kv, padding=size // 2)], dim=1)


def distance_loss(pred: torch.Tensor, target: torch.Tensor,
                  foreground: torch.Tensor) -> torch.Tensor:
    """``pred``/``target``: B x 2 x H x W; ``foreground``: B x 1 x H x W. Call in fp32."""
    mse = ((pred - target) ** 2).mean()
    f = foreground.expand(-1, 2, -1, -1).to(pred.dtype)
    diff = hv_gradients(pred, cfg.hv_sobel) - hv_gradients(target, cfg.hv_sobel)
    msge = (f * diff ** 2).sum() / (f.sum() + 1e-8)
    return mse + cfg.lambda_g * msge
