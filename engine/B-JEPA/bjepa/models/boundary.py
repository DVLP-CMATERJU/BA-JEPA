"""Boundary heads.

  * ``BoundaryAuxHead`` — SSL B-JEPA head over predictor tokens (Architecture
    7.3).  Exported from Stage 1 and warm-started into the decoder head.
  * ``BoundaryHead``    — decoder boundary-refinement head over spatial features
    (Architecture Module 9), warm-started from the SSL head's MLP weights.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class BoundaryAuxHead(nn.Module):
    """Per-token boundary-occupancy predictor (B×N -> logits)."""

    def __init__(self, dim: int):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, 1)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.fc(z).squeeze(-1)             # B×N logits


class BoundaryHead(nn.Module):
    """Decoder boundary head: learned 2-conv head over spatial features.

    Can be warm-started from a trained ``BoundaryAuxHead`` via
    ``warm_start_from`` — the SSL head's first/last Linear weights are reshaped
    into 1x1 convs (Architecture Module 9 warm-start mechanics).
    """

    def __init__(self, in_ch: int):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, in_ch // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(in_ch // 2, 1, 1),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.head(feat)

    @torch.no_grad()
    def warm_start_from(self, aux: BoundaryAuxHead) -> bool:
        """Initialise from an SSL BoundaryAuxHead when channel dims line up.

        aux.fc = [Linear(dim, dim/2), GELU, Linear(dim/2, 1)]
        head    = [Conv3x3(in, in/2),  GELU, Conv1x1(in/2, 1)]
        We map the two Linear layers to the two convs (the 3x3 conv uses the
        Linear weight as its centre tap).  Returns True on success.
        """
        lin1 = aux.fc[0]
        lin2 = aux.fc[2]
        conv1, conv2 = self.head[0], self.head[2]
        if lin1.weight.shape != (conv1.out_channels, conv1.in_channels):
            return False
        if lin2.weight.shape != (conv2.out_channels, conv2.in_channels):
            return False
        conv1.weight.zero_()
        conv1.weight[:, :, 1, 1] = lin1.weight       # centre tap of the 3x3 kernel
        if conv1.bias is not None and lin1.bias is not None:
            conv1.bias.copy_(lin1.bias)
        conv2.weight.copy_(lin2.weight[:, :, None, None])
        if conv2.bias is not None and lin2.bias is not None:
            conv2.bias.copy_(lin2.bias)
        return True
