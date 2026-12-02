"""Full segmentation model = encoder + decoder + boundary head.

Regimes (Architecture Part 6.5 / Module 10):
  * ``probe`` — encoder frozen, minimal LinearProbeHead (1x1 conv).  PRIMARY eval.
  * ``lora``  — SegFormer All-MLP head + learned BoundaryHead; encoder base frozen
                with LoRA adapters (v3.1.1 SECONDARY regime; replaces LLRD).
  * ``full``  — SegFormer head + BoundaryHead, fully-trainable encoder.  Used by
                the Stage-2 Optuna arch search (plain end-to-end training), NOT as
                a deployment regime.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

import os

from ..config import cfg
from ..hv import HVHead
from ..losses import bjepa_loss, salt_loss
from .boundary import BoundaryAuxHead, BoundaryHead
from .decoder import CellVTAHead, LinearProbeHead, SegFormerHead, UNetHead
from .encoder import JEPAEncoder
from .lora import apply_peft, lora_trainable_params, peft_bypass
from .predictor import JEPAPredictor

NUM_INPUTS = 4

# decoder family for the dense head: "segformer" (cheap all-MLP, default),
# "unet" (CellViT/HoVer-style high-res skip decoder), or "cellvta" (U-Net + a
# cross-attention CNN spatial-prior adapter, CellVTA-style).  Env-overridable so
# it is switchable on Kaggle without code edits.  Pure READOUT — does not affect
# the B-JEPA encoder adaptation (the (c)-(b) comparison uses the same decoder).
def _decoder_default() -> str:
    d = os.environ.get("BJEPA_DECODER", "segformer").strip().lower()
    if d in ("cellvta", "cell-vta", "cellvit-adapter"):
        return "cellvta"
    if d in ("unet", "u-net"):
        return "unet"
    return "segformer"


def default_arch() -> Dict:
    return {
        "enc_dim": cfg.enc_dim,
        "enc_depth": cfg.enc_depth,
        "enc_heads": cfg.enc_heads,
        "enc_mlp_ratio": cfg.enc_mlp_ratio,
        "register_tokens": cfg.register_tokens,
        "dec_hidden": 256,
        "dec_channels": 128,
        "dec_upsampling": "bilinear",
        "decoder": _decoder_default(),
    }


class SegModel(nn.Module):
    def __init__(self, arch: Dict, regime: str = "lora",
                 backbone: str = "student", grad_checkpointing: bool = False,
                 encoder=None, enable_hv: bool = False):
        super().__init__()
        assert regime in ("probe", "full", "lora")
        assert backbone in ("student", "phikon")
        self.regime = regime
        self.backbone = backbone
        self.lora_enabled = False
        self.arch = arch
        if encoder is not None:
            # caller-supplied encoder (tests, or an SSL-adapted backbone reuse);
            # must expose the JEPAEncoder interface (.dim, forward_features, …).
            self.encoder = encoder
        elif backbone == "phikon":
            # Phikon-v2 FM as the encoder (Step-1 'bjepa_fm'): the substrate the
            # B-JEPA boundary objective adapts.  grad-checkpoint when it will be
            # trained (lora/dora/full) so ViT-L backprop fits a 16 GB T4.
            from ..teacher import PhikonEncoder
            self.encoder = PhikonEncoder(grad_checkpointing=grad_checkpointing)
        else:
            self.encoder = JEPAEncoder(
                dim=arch["enc_dim"], depth=arch["enc_depth"],
                heads=arch["enc_heads"], mlp_ratio=arch.get("enc_mlp_ratio", 4.0),
                n_register=arch.get("register_tokens", cfg.register_tokens),
            )
        d = self.encoder.dim
        if regime == "probe":
            self.head = LinearProbeHead(d)
            self.boundary = None
            self.hv_head = None                       # probe has no fused features
        else:
            hidden = arch.get("dec_hidden", 256)
            self.decoder_kind = arch.get("decoder", "segformer")
            HeadCls = {"unet": UNetHead, "cellvta": CellVTAHead}.get(
                self.decoder_kind, SegFormerHead)
            self.head = HeadCls(
                in_dim=d, num_inputs=NUM_INPUTS,
                channels=arch.get("dec_channels", 128),
                hidden=hidden,
                upsampling=arch.get("dec_upsampling", "bilinear"),
            )
            self.boundary = BoundaryHead(hidden)
            # HoVer-style HV instance-decoder head (nuclei).  Off unless requested,
            # so GlaS / student paths are byte-for-byte unchanged.
            self.hv_head = HVHead(hidden) if enable_hv else None
        # In-domain JEPA branch (bjepa_fm, bjepa_fm_semi): created by enable_jepa(); None = plain
        # supervised model, so every existing call site and checkpoint is unchanged.
        self.jepa = None

    # -- forward ----------------------------------------------------------- #
    def forward(self, x, return_hv: bool = False):
        """Returns ``(sem, bnd)`` by default — every existing call site is
        unchanged.  ``return_hv=True`` additionally returns the HV map (or
        ``None`` when no HV head), in ONE encoder pass: ``(sem, bnd, hv)``."""
        feats: List[torch.Tensor] = self.encoder.forward_features(x)
        if self.regime == "probe":
            sem, bnd = self.head(feats)
            return (sem, bnd, None) if return_hv else (sem, bnd)
        # the U-Net decoder consumes the raw image for its high-res skip stem;
        # SegFormerHead accepts and ignores it (uniform interface).
        sem, fused = self.head(feats, x)
        bnd = self.boundary(fused)
        if return_hv:
            hv = self.hv_head(fused) if self.hv_head is not None else None
            return sem, bnd, hv
        return sem, bnd

    # -- in-domain JEPA objective (L_adapt) ---------------------------------- #
    def enable_jepa(self, pred_dim: int = None, depth: int = None,
                    heads: int = None) -> int:
        """Attach the I-JEPA predictor (embedding + boundary heads) so the model is
        trained with  L = L_seg + lambda * L_adapt  on the images it segments.
        Returns the predictor's parameter count."""
        # Initialise the predictor on a forked RNG so the global stream (decoder,
        # adapters, data order, augmentation) is identical to the lambda = 0 run
        # with the same seed: the with/without-JEPA comparison stays paired.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed((torch.initial_seed() + 7) % (2 ** 63))
            self.jepa = JEPAPredictor(
                enc_dim=self.encoder.dim,
                pred_dim=cfg.pred_dim if pred_dim is None else pred_dim,
                depth=cfg.pred_depth if depth is None else depth,
                heads=cfg.pred_heads if heads is None else heads,
                teacher_dim=self.encoder.dim)      # targets = the FM's own tokens
        p = next(self.encoder.parameters(), None)
        if p is not None:
            self.jepa.to(p.device)
        return sum(q.numel() for q in self.jepa.parameters())

    def jepa_loss(self, img, bh, trc, ctx_idx, tgt_idx, mu: float = None):
        """L_adapt = SALT(pred_emb, LN(frozen-FM tokens)) + mu * BCE(pred_bnd, B_H).

        * Teacher: the SAME encoder with its adapters bypassed = the frozen
          pretrained FM (no EMA, no second copy); targets are stop-gradient.
        * Context: only the visible patches enter the encoder (forward_context
          drops the masked ones after the positional embedding).
        * bh / trc: B×196 label-free H-edge occupancy targets and tissue weights.
        Losses are computed in fp32.  Returns (loss, components dict)."""
        assert self.jepa is not None, "call enable_jepa() first"
        if not self.lora_enabled:
            raise RuntimeError("the in-domain JEPA teacher is the adapter-bypassed "
                               "encoder; it needs the lora/dora regime")
        mu = cfg.mu_bjepa if mu is None else mu
        dev = img.device
        ctx_idx, tgt_idx = ctx_idx.to(dev), tgt_idx.to(dev)
        with torch.no_grad(), peft_bypass():
            target = self.encoder.forward_tokens(img)[:, tgt_idx, :].float()
        ctx = self.encoder.forward_context(img, ctx_idx)
        pred_emb, pred_bnd = self.jepa(ctx, ctx_idx, tgt_idx)
        w = trc[:, tgt_idx].float()
        l_salt = salt_loss(pred_emb.float(), target, token_weight=w)
        l_bnd = bjepa_loss(pred_bnd.float(), bh[:, tgt_idx].float(), token_weight=w)
        total = l_salt + mu * l_bnd
        return total, {"salt": float(l_salt.detach()), "bnd": float(l_bnd.detach())}

    # -- encoder freeze control (probe) ------------------------------------ #
    def set_encoder_trainable(self, flag: bool):
        for p in self.encoder.parameters():
            p.requires_grad_(flag)

    # -- PEFT (v3.1.2 secondary regime: DoRA default, LoRA fallback) -------- #
    def enable_lora(self, r: int = None, alpha: float = None,
                    kind: str = None) -> int:
        """Freeze the encoder base and insert PEFT adapters into attention
        qkv/proj.  ``kind`` in {"dora","lora"} (default ``cfg.peft_kind``).  Call
        AFTER ``load_encoder`` (it renames the wrapped Linears).  Name kept as
        ``enable_lora`` for call-site compatibility.
        """
        r = cfg.lora_rank if r is None else r
        alpha = cfg.lora_alpha if alpha is None else alpha
        kind = (cfg.peft_kind if kind is None else kind)
        # Phikon backbone carries its own HF-aware traversal (apply_peft_hf); the
        # student uses the module-level apply_peft over its `.blocks`.
        if hasattr(self.encoder, "apply_peft"):
            n = self.encoder.apply_peft(kind=kind, r=r, alpha=alpha)
        else:
            n = apply_peft(self.encoder, kind=kind, r=r, alpha=alpha)
        self.lora_enabled = True
        self.peft_kind = kind
        return n

    def phikon_adapter_state(self) -> Dict:
        """The trainable (adapter) tensors of the encoder — the *only* thing worth
        persisting for a Phikon backbone (its 307M base reloads from HF)."""
        return {k: v.detach().cpu().float()
                for k, v in self.encoder.named_parameters() if v.requires_grad}

    def load_phikon_adapters(self, state: Dict) -> int:
        """Load SSL-adapted DoRA/LoRA adapters into the encoder (call AFTER
        ``enable_lora`` so the adapter modules exist).  strict=False: the frozen
        Phikon base keys are intentionally absent from ``state``."""
        own = self.encoder.state_dict()
        compat = {k: v for k, v in state.items()
                  if k in own and tuple(own[k].shape) == tuple(v.shape)}
        self.encoder.load_state_dict(compat, strict=False)
        return len(compat)

    def lora_and_heads_groups(self, base_lr: float, dec_lr: float = 1e-3):
        """Two param groups: PEFT adapters (base_lr) + decoder/heads (dec_lr),
        plus a third for the JEPA predictor when it is enabled (its own LR and
        the I-JEPA weight decay).  No per-layer LR decay, no freeze schedule."""
        groups = [{"params": lora_trainable_params(self.encoder), "lr": base_lr},
                  {"params": self.dec_and_heads_params(), "lr": dec_lr}]
        if self.jepa is not None:
            groups.append({"params": list(self.jepa.parameters()),
                           "lr": float(os.environ.get("BJEPA_JEPA_PRED_LR", "5e-4")),
                           "weight_decay": cfg.ssl_weight_decay})
        return groups

    # -- warm-starting + weight loading ------------------------------------ #
    def load_encoder(self, state_dict: Dict, strict: bool = False):
        """Load SSL encoder weights, keeping only shape-compatible tensors so a
        differing Optuna-chosen ``enc_dim``/``enc_depth`` degrades gracefully to
        partial / random init instead of crashing."""
        own = self.encoder.state_dict()
        compat = {k: v for k, v in state_dict.items()
                  if k in own and tuple(own[k].shape) == tuple(v.shape)}
        missing, unexpected = self.encoder.load_state_dict(compat, strict=False)
        n_loaded = len(compat)
        if n_loaded < len(own):
            print(f"[segmodel] loaded {n_loaded}/{len(own)} encoder tensors "
                  f"(arch differs from SSL encoder; rest randomly initialised)")
        return missing, unexpected

    def warm_start_boundary(self, aux: BoundaryAuxHead) -> bool:
        if self.boundary is None:
            return False
        return self.boundary.warm_start_from(aux)

    # -- parameter groups -------------------------------------------------- #
    def dec_and_heads_params(self):
        params = list(self.head.parameters())
        if self.boundary is not None:
            params += list(self.boundary.parameters())
        if getattr(self, "hv_head", None) is not None:
            params += list(self.hv_head.parameters())
        return params

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def build_segmodel(arch: Dict, regime: str = "lora",
                   encoder_state: Optional[Dict] = None,
                   bjepa_aux: Optional[BoundaryAuxHead] = None,
                   warm_start: bool = True,
                   backbone: str = "student",
                   phikon_adapter_state: Optional[Dict] = None,
                   enable_hv: bool = False, enable_jepa: bool = False) -> SegModel:
    # Grad-checkpoint the FM only when its encoder will actually be trained
    # (lora/dora/full) — pointless (and a no-op warning source) for a frozen probe.
    grad_ckpt = backbone == "phikon" and regime in ("full", "lora")
    model = SegModel(arch, regime=regime, backbone=backbone,
                     grad_checkpointing=grad_ckpt, enable_hv=enable_hv)
    if backbone == "student":
        # Order matters: load SSL weights and warm-start BEFORE wrapping with LoRA,
        # because apply_lora renames the attention Linears (qkv -> qkv.base).
        if encoder_state is not None:
            model.load_encoder(encoder_state, strict=False)
        if warm_start and bjepa_aux is not None and regime in ("full", "lora"):
            model.warm_start_boundary(bjepa_aux)
        if regime == "lora":
            model.enable_lora(kind=arch.get("peft_kind", cfg.peft_kind))
    else:                                            # phikon FM backbone
        # Adapters must exist BEFORE loading SSL-adapted weights into them, so the
        # order is: enable_lora -> load adapters -> warm-start the boundary head.
        if regime == "lora":
            model.enable_lora(kind=arch.get("peft_kind", cfg.peft_kind))
            if phikon_adapter_state is not None:
                n = model.load_phikon_adapters(phikon_adapter_state)
                print(f"[segmodel] loaded {n} SSL-adapted Phikon adapter tensors",
                      flush=True)
        if warm_start and bjepa_aux is not None and regime in ("full", "lora"):
            model.warm_start_boundary(bjepa_aux)
    if enable_jepa:
        n = model.enable_jepa()
        print(f"[segmodel] in-domain JEPA branch on (predictor {n / 1e6:.2f}M params)",
              flush=True)
    return model
