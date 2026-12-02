"""Frozen pathology teacher (SALT) — Architecture Module 3.

Phikon-v2 (owkin/phikon-v2, ViT-L/16, 1024-d, CC-BY 4.0).  Returns patch tokens
(CLS stripped) as SALT targets.  Frozen, no grad, eval mode.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn

from .config import GRID, IMAGENET_MEAN, IMAGENET_STD, N_TOKENS, TEACHER_NAME


class PhikonTeacher(nn.Module):
    """Wraps a HuggingFace pathology foundation model as a frozen SALT target."""

    def __init__(self, name: str = TEACHER_NAME, device=None):
        super().__init__()
        from transformers import AutoImageProcessor, AutoModel
        self.model = AutoModel.from_pretrained(name)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        try:
            proc = AutoImageProcessor.from_pretrained(name)
            self.mean = list(getattr(proc, "image_mean", IMAGENET_MEAN))
            self.std = list(getattr(proc, "image_std", IMAGENET_STD))
        except Exception:
            self.mean, self.std = list(IMAGENET_MEAN), list(IMAGENET_STD)
        # Registered buffers move with ``.to(DEVICE)`` automatically, so _mean/_std
        # are ALWAYS on the model's device -> the cuda/cpu mismatch in get_targets
        # is impossible (bulletproof fix; no fragile custom .to() override needed).
        self.register_buffer("_mean", torch.tensor(self.mean).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer("_std", torch.tensor(self.std).view(1, 3, 1, 1),
                             persistent=False)
        if device is not None:
            self.to(device)

    @torch.no_grad()
    def get_targets(self, x01: torch.Tensor) -> torch.Tensor:
        """x01: B×3×224×224 in [0,1].  Returns B×196×1024 patch tokens (no CLS)."""
        # _mean/_std are buffers (same device as the model); also guard against a
        # caller passing x01 on another device, so this can never raise.
        x = (x01 - self._mean.to(x01.device)) / self._std.to(x01.device)
        out = self.model(pixel_values=x)
        hs = out.last_hidden_state            # B×(1+196)×1024
        return hs[:, 1:, :]                   # strip CLS


def teacher_from_uint8(imgs_uint8: np.ndarray) -> torch.Tensor:
    """Helper for Stage 0 caching: list/array of HxWx3 uint8 -> [0,1] B×3×H×W."""
    if imgs_uint8.ndim == 3:
        imgs_uint8 = imgs_uint8[None]
    t = torch.from_numpy(np.ascontiguousarray(imgs_uint8)).float().div_(255.0)
    return t.permute(0, 3, 1, 2).contiguous()


# --------------------------------------------------------------------------- #
# PhikonEncoder — the FM used as a *trainable backbone* (Step-1 'bjepa_fm').    #
#                                                                              #
# This is the substrate the B-JEPA adaptation acts on:  the same frozen Phikon #
# as the teacher, but exposed with the JEPAEncoder interface so SegModel / the #
# SSL engine can use it as a drop-in encoder.  Adaptation is via DoRA/LoRA      #
# adapters on its attention projections (apply_peft) — Phikon's base weights    #
# stay frozen; only the adapters (+ heads/predictor) learn.                     #
# --------------------------------------------------------------------------- #
class PhikonEncoder(nn.Module):
    """Frozen pathology FM (Phikon-v2) as a dense ViT encoder, JEPAEncoder-compatible.

    Interface mirrored from ``models.encoder.JEPAEncoder`` so it is a drop-in:
      * ``dim`` / ``feature_dim`` / ``depth`` / ``n_register`` attributes
      * ``forward_features(x, out_indices=None) -> List[B×dim×g×g]`` (4 maps)
      * ``forward_context(x, keep_indices)      -> B×len(keep)×dim``
      * ``apply_peft(kind, r, alpha)`` (DoRA/LoRA on attention projections)

    Input contract is identical to JEPAEncoder: ``x`` is an ImageNet-normalised
    B×3×224×224 tensor (what ``to_student_tensor`` produces).  We un-normalise to
    [0,1] then re-normalise with Phikon's own processor stats — exactly the
    round-trip ``PhikonProbe`` already uses, so a SegModel built on this encoder
    sees the same pixels Phikon was trained on.

    Architecture-agnostic: only the universal HF forward API
    (``model(pixel_values=..., output_hidden_states=...)``) and ``get_submodule``
    traversal are used, so it works whether ``owkin/phikon-v2`` resolves to a
    ``ViTModel`` or a ``Dinov2Model`` (or any HF ViT-like encoder).
    """

    def __init__(self, name: str = TEACHER_NAME, grad_checkpointing: bool = False,
                 model=None):
        super().__init__()
        if model is not None:
            # injected backbone (tests / custom FM): no network fetch — the
            # caller's pixels are already in the FM's expected space, so use a
            # passthrough (ImageNet) normalisation.
            self.model = model
            mean, std = list(IMAGENET_MEAN), list(IMAGENET_STD)
        else:
            from transformers import AutoImageProcessor, AutoModel
            self.model = AutoModel.from_pretrained(name)
            try:
                proc = AutoImageProcessor.from_pretrained(name)
                mean = list(getattr(proc, "image_mean", IMAGENET_MEAN))
                std = list(getattr(proc, "image_std", IMAGENET_STD))
            except Exception:
                mean, std = list(IMAGENET_MEAN), list(IMAGENET_STD)
        self.model.eval()                           # base frozen by default
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.dim = int(getattr(self.model.config, "hidden_size", 1024))
        self.depth = int(getattr(self.model.config, "num_hidden_layers", 24))
        self.grid = GRID
        self.n_tokens = N_TOKENS
        self.n_register = 0                          # prefix tokens auto-detected
        self._peft_enabled = False

        # ImageNet stats (undo the student normalisation) + Phikon processor stats.
        # Registered buffers move with ``.to(DEVICE)`` -> never a device mismatch.
        self.register_buffer("_in_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer("_in_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer("_ph_mean", torch.tensor(mean).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer("_ph_std", torch.tensor(std).view(1, 3, 1, 1),
                             persistent=False)
        if grad_checkpointing:
            self.enable_grad_checkpointing()

    # -- properties / bookkeeping ------------------------------------------ #
    @property
    def feature_dim(self) -> int:
        return self.dim

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def enable_grad_checkpointing(self) -> None:
        """Trade compute for memory so ViT-L backprop fits a 16 GB T4."""
        try:
            self.model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:                           # older transformers
            try:
                self.model.gradient_checkpointing_enable()
            except Exception:
                pass
        except Exception:
            pass

    # -- normalisation round-trip (ImageNet-norm input -> Phikon-norm) ------ #
    def _prep(self, x: torch.Tensor) -> torch.Tensor:
        x01 = (x * self._in_std.to(x.device) + self._in_mean.to(x.device)).clamp(0, 1)
        return (x01 - self._ph_mean.to(x.device)) / self._ph_std.to(x.device)

    def _strip_prefix(self, tok: torch.Tensor) -> torch.Tensor:
        """Drop CLS/register prefix tokens, keep the 196 patch tokens."""
        n_prefix = tok.size(1) - self.n_tokens
        if n_prefix > 0:
            tok = tok[:, n_prefix:, :]
        return tok

    def _grid_map(self, tok: torch.Tensor, B: int) -> torch.Tensor:
        return self._strip_prefix(tok).transpose(1, 2).reshape(B, self.dim,
                                                               self.grid, self.grid)

    # -- JEPAEncoder-compatible forwards ----------------------------------- #
    def forward_features(self, x: torch.Tensor, out_indices=None):
        """Full-image forward -> four B×dim×g×g maps from evenly-spaced layers
        (the SegFormer head reads the last `num_inputs` of these)."""
        out = self.model(pixel_values=self._prep(x), output_hidden_states=True)
        hs = out.hidden_states                      # tuple length depth+1
        n = len(hs)
        if out_indices is None:
            # four roughly-even depths; dedup+sort guards tiny test backbones.
            out_indices = sorted({max(1, n // 4), max(1, n // 2),
                                  max(1, 3 * n // 4), n - 1})
            while len(out_indices) < 4:             # pad for a shallow FM
                out_indices = sorted(set(out_indices) | {max(1, n - 1 - len(out_indices))})
        B = x.size(0)
        return [self._grid_map(hs[i], B) for i in out_indices]

    def forward_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """Full-image forward -> B×196×dim final (post-LayerNorm) patch tokens.
        Under ``peft_bypass()`` this is exactly the frozen FM, i.e. the SALT target
        ``PhikonTeacher.get_targets`` computes, without a second model copy."""
        out = self.model(pixel_values=self._prep(x), output_hidden_states=False)
        return self._strip_prefix(out.last_hidden_state)

    def forward_context(self, x: torch.Tensor, keep_indices: torch.Tensor):
        """I-JEPA context encoder: ONLY the visible patches enter the transformer.

        The image is patch-embedded and given its positional embedding, then the
        masked patches are DROPPED (only the CLS/register prefix and the context
        patches are kept) and the shortened sequence runs through every encoder
        layer and the final LayerNorm.  Masked content therefore never reaches the
        context tokens through self-attention.  (The earlier implementation ran the
        full grid and gathered the context afterwards, which leaked the targets;
        ``BJEPA_CONTEXT_MODE=full`` restores the full-context mode.)"""
        keep = keep_indices.to(x.device)
        if os.environ.get("BJEPA_CONTEXT_MODE", "drop").strip().lower() == "full":
            return self.forward_tokens(x)[:, keep, :]
        emb = self.model.embeddings(self._prep(x))          # B×(P+196)×dim, pos added
        n_prefix = emb.size(1) - self.n_tokens
        h = torch.cat([emb[:, :n_prefix], emb[:, n_prefix:][:, keep]], dim=1)
        h = self.model.encoder(h)[0]
        ln = getattr(self.model, "layernorm", None)
        if ln is not None:
            h = ln(h)
        return h[:, n_prefix:, :]                           # B×len(keep)×dim

    # -- PEFT (DoRA/LoRA on the FM's attention projections) ---------------- #
    def apply_peft(self, kind: str = "dora", r: int = 8, alpha: float = 16.0) -> int:
        from .models.lora import apply_peft_hf
        n = apply_peft_hf(self.model, kind=kind, r=r, alpha=alpha)
        self._peft_enabled = True
        return n
