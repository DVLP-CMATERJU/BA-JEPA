"""The frozen pathology foundation model (Phikon-v2).

A ViT-L/16: 24 layers, 1024-d tokens, never updated except through adapters or
in the full fine-tuning ablation. Inputs arrive ImageNet-normalised and are
re-normalised with the backbone's own processor statistics.
"""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn

from ..config import IMAGENET_MEAN, IMAGENET_STD, cfg
from .peft import apply_peft


class FoundationEncoder(nn.Module):
    def __init__(self, name: Optional[str] = None, grad_checkpointing: bool = False,
                 model: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.name = name or cfg.backbone
        mean, std = IMAGENET_MEAN, IMAGENET_STD
        if model is None:
            from transformers import AutoImageProcessor, AutoModel
            model = AutoModel.from_pretrained(self.name)
            try:
                proc = AutoImageProcessor.from_pretrained(self.name)
                mean, std = proc.image_mean, proc.image_std
            except Exception:
                pass
        self.model = model
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.dim = int(getattr(self.model.config, "hidden_size", cfg.embed_dim))
        self.grid = cfg.grid
        self.n_adapted = 0
        self.register_buffer("_in_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), False)
        self.register_buffer("_in_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), False)
        self.register_buffer("_fm_mean", torch.tensor(list(mean)).view(1, 3, 1, 1), False)
        self.register_buffer("_fm_std", torch.tensor(list(std)).view(1, 3, 1, 1), False)
        if grad_checkpointing:
            try:
                self.model.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
            except Exception:
                pass

    def _prep(self, x: torch.Tensor) -> torch.Tensor:
        x01 = (x * self._in_std + self._in_mean).clamp(0, 1)
        return (x01 - self._fm_mean) / self._fm_std

    def _grid(self, tokens: torch.Tensor) -> torch.Tensor:
        tokens = tokens[:, -cfg.n_tokens:, :]
        return tokens.transpose(1, 2).reshape(tokens.size(0), self.dim, self.grid, self.grid)

    def forward_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Hidden states of layers 6, 12, 18 and 24 as 1024 x 14 x 14 maps."""
        hs = self.model(pixel_values=self._prep(x), output_hidden_states=True).hidden_states
        return [self._grid(hs[i]) for i in cfg.tap_layers]

    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        """The 196 output patch tokens: the frozen latent target h_psi(x)."""
        return self.model(pixel_values=self._prep(x)).last_hidden_state[:, -cfg.n_tokens:, :]

    def forward_context(self, x: torch.Tensor, ctx_idx: torch.Tensor) -> torch.Tensor:
        """Full-image forward, then the visible positions (limitation iv)."""
        return self.tokens(x)[:, ctx_idx, :]

    def probe_features(self, x: torch.Tensor) -> torch.Tensor:
        """Output tokens as one map, computed without gradient: configuration (a)."""
        with torch.no_grad():
            return self._grid(self.tokens(x))

    def apply_peft(self, kind: str = "dora", r: int = 8, alpha: float = 16.0) -> int:
        self.n_adapted = apply_peft(self.model, kind=kind, r=r, alpha=alpha)
        return self.n_adapted
