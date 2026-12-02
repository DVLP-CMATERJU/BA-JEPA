"""The assembled segmentation model, one class for every rung of the ladder.

State-dict names match the checkpoints the reference runs wrote
(``encoder.model.*``, ``head.*``, ``boundary.head.*``, ``hv_head.head.*``), so
those files load without conversion; the frozen-probe files are remapped.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..config import PROBE_METHODS, SSL_INIT_METHODS, STUDENT_METHODS, cfg
from .decoders import DECODERS, BoundaryHead, HVHead, LinearProbeHead
from .encoder import FoundationEncoder
from .peft import apply_peft, count_parameters, is_student_projection
from .student import StudentEncoder

REGIMES = ("probe", "dora", "lora", "full")


class SegModel(nn.Module):
    """Encoder + read-out + boundary head (+ distance head on nuclei).

    ``forward`` returns (semantic logits, boundary logits, distance maps or None).
    """

    def __init__(self, encoder: nn.Module, regime: str = "dora",
                 decoder: str = "unet", use_hv: bool = False,
                 rank: Optional[int] = None, alpha: Optional[float] = None) -> None:
        super().__init__()
        if regime not in REGIMES:
            raise ValueError(f"regime {regime!r} not in {REGIMES}")
        self.encoder = encoder
        self.regime = regime
        self.decoder = "probe" if regime == "probe" else decoder
        d = encoder.dim
        if regime == "probe":
            self.head = LinearProbeHead(d)
            self.boundary = None
            self.hv_head = None
        else:
            self.head = DECODERS[decoder](d, len(cfg.tap_layers), cfg.dec_channels,
                                          cfg.dec_hidden)
            self.boundary = BoundaryHead(cfg.dec_hidden)
            self.hv_head = HVHead(cfg.dec_hidden) if use_hv else None

        for p in encoder.parameters():
            p.requires_grad_(regime == "full")
        if regime in ("dora", "lora"):
            r = cfg.rank if rank is None else rank
            a = cfg.alpha if alpha is None else alpha
            if isinstance(encoder, FoundationEncoder):
                encoder.apply_peft(kind=regime, r=r, alpha=a)
            else:
                encoder.n_adapted = apply_peft(encoder, kind=regime, r=r, alpha=a,
                                               predicate=is_student_projection)

    def forward(self, x: torch.Tensor
                ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        if self.regime == "probe":
            sem, bnd = self.head(self.encoder.probe_features(x))
            return sem, bnd, None
        sem, fused = self.head(self.encoder.forward_features(x), x)
        hv = self.hv_head(fused) if self.hv_head is not None else None
        return sem, self.boundary(fused), hv

    def head_parameters(self) -> List[nn.Parameter]:
        return [p for n, p in self.named_parameters() if not n.startswith("encoder.")]

    def param_groups(self) -> List[dict]:
        """Adapters at 1e-4 and read-out at 1e-3; the whole encoder at 2e-5 under
        full fine-tuning; the probe's two convolutions at 1e-3."""
        if self.regime == "probe":
            return [{"params": self.head_parameters(), "lr": cfg.probe_lr}]
        if self.regime == "full":
            enc, lr = list(self.encoder.parameters()), cfg.full_ft_lr
        else:
            enc, lr = [p for p in self.encoder.parameters() if p.requires_grad], cfg.adapter_lr
        return [{"params": enc, "lr": lr},
                {"params": self.head_parameters(), "lr": cfg.decoder_lr}]

    def report(self) -> dict:
        total, trainable = count_parameters(self)
        return {"regime": self.regime, "decoder": self.decoder,
                "use_hv": self.hv_head is not None,
                "total_M": total / 1e6, "trainable_M": trainable / 1e6,
                "trainable_pct": 100.0 * trainable / max(1, total),
                "n_adapted": getattr(self.encoder, "n_adapted", 0)}

    # ---- stage-1 artifacts ----------------------------------------------- #
    def load_ssl_adapter(self, path: Optional[str] = None) -> int:
        """Initialise the adapter from the B-JEPA artifact: (c) and (d')."""
        path = path or cfg.adapter_path
        state = torch.load(path, map_location="cpu", weights_only=False)["adapter"]
        own = self.encoder.state_dict()
        compat = {k: v for k, v in state.items() if k in own and own[k].shape == v.shape}
        if not compat:
            raise RuntimeError(f"no adapter tensor of {path} matches this encoder; "
                               f"check the adapter kind and rank")
        self.encoder.load_state_dict(compat, strict=False)
        return len(compat)

    def adapter_state(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu().float()
                for k, v in self.encoder.named_parameters() if v.requires_grad}


def _student_encoder(method: str) -> StudentEncoder:
    if method == "scratch":
        return StudentEncoder()
    payload = torch.load(cfg.student_path, map_location="cpu", weights_only=False)
    arch = payload.get("arch", {})
    enc = StudentEncoder(dim=arch.get("enc_dim"), depth=arch.get("enc_depth"),
                         heads=arch.get("enc_heads"), n_register=arch.get("register_tokens"))
    own = enc.state_dict()
    enc.load_state_dict({k: v for k, v in payload["encoder"].items()
                         if k in own and own[k].shape == v.shape}, strict=False)
    return enc


def build_model(method: str, dataset: str, regime: Optional[str] = None,
                decoder: Optional[str] = None, use_hv: Optional[bool] = None,
                rank: Optional[int] = None, alpha: Optional[float] = None,
                adapter_path: Optional[str] = None) -> SegModel:
    """One configuration of the ladder, or one column of scale-study table."""
    if method in STUDENT_METHODS:
        return SegModel(_student_encoder(method), regime or cfg.scale_regime,
                        decoder or cfg.scale_decoder, False, rank, alpha)
    if method in PROBE_METHODS:
        regime = "probe"
    regime = regime or cfg.regime
    enc = FoundationEncoder(grad_checkpointing=regime != "probe")
    hv = cfg.hv_enabled(dataset, method) if use_hv is None else use_hv
    model = SegModel(enc, regime, decoder or cfg.decoder, hv and regime != "probe",
                     rank, alpha)
    if method in SSL_INIT_METHODS:
        model.load_ssl_adapter(adapter_path)
    return model


# ---- checkpoints --------------------------------------------------------- #
_PROBE_RENAME = (("teacher.model.", "encoder.model."), ("sem.", "head.sem."),
                 ("bnd.", "head.bnd."))


def state_of(payload) -> Dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for k in ("model", "slim", "state_dict"):
            if isinstance(payload.get(k), dict):
                return payload[k]
        if payload and all(hasattr(v, "shape") for v in payload.values()):
            return payload
    raise ValueError("unrecognised checkpoint layout")


def sniff_checkpoint(sd: Dict[str, torch.Tensor]) -> dict:
    """Recover decoder, adapter kind, rank and heads from tensor names."""
    ks = list(sd)
    probe = "sem.weight" in ks and "bnd.weight" in ks and not any(
        k.startswith("head.") for k in ks)
    probe = probe or ("head.sem.weight" in ks and "head.bnd.weight" in ks)
    dec = ("cellvta" if any(k.startswith("head.inject.") for k in ks) else
           "unet" if any(k.startswith("head.stem1.") for k in ks) else
           "segformer" if any(k.startswith("head.fuse.") for k in ks) else None)
    a_keys = [k for k in ks if k.startswith("encoder.") and k.endswith(".A")]
    peft = ("dora" if any(k.startswith("encoder.") and k.endswith(".m") for k in ks)
            else "lora" if a_keys else None)
    student = any(k.startswith("encoder.blocks.") for k in ks)
    return {"probe": probe, "decoder": dec, "peft": peft,
            "rank": int(sd[a_keys[0]].shape[0]) if a_keys else None,
            "hv": any(k.startswith("hv_head.") for k in ks),
            "backbone": "student" if student else "phikon"}


def remap_state(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """The stand-alone probe module of the runs -> SegModel names."""
    if any(k.startswith("head.") for k in sd):
        return sd
    out = {}
    for k, v in sd.items():
        for old, new in _PROBE_RENAME:
            if k.startswith(old):
                k = new + k[len(old):]
                break
        out[k] = v
    return out


def load_checkpoint(model: nn.Module, path: str) -> nn.Module:
    """Load weights and fail on any architecture mismatch."""
    sd = remap_state(state_of(torch.load(path, map_location="cpu", weights_only=False)))
    res = model.load_state_dict(sd, strict=False)
    if res.unexpected_keys:
        raise RuntimeError(f"{os.path.basename(path)}: unexpected keys "
                           f"{res.unexpected_keys[:3]}")
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    missing = sorted(trainable - set(sd))
    if missing:
        raise RuntimeError(f"{os.path.basename(path)}: trainable tensors missing "
                           f"{missing[:3]}")
    return model


def model_from_checkpoint(path: str, method: str, dataset: str,
                          alpha: Optional[float] = None) -> SegModel:
    """Rebuild the exact architecture a checkpoint was trained with and load it.

    The adapter scaling cannot be read from weights; it defaults to 16.
    """
    sd = state_of(torch.load(path, map_location="cpu", weights_only=False))
    info = sniff_checkpoint(sd)
    del sd
    if info["probe"]:
        model = build_model("phikon", dataset)
    else:
        model = build_model(method if method not in SSL_INIT_METHODS else "bjepa_fm",
                            dataset, regime=info["peft"] or "full",
                            decoder=info["decoder"], use_hv=info["hv"],
                            rank=info["rank"], alpha=alpha)
    return load_checkpoint(model, path)


def slim_state(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Trainable tensors and everything outside the encoder; the frozen backbone
    reloads from the hub. Full fine-tuning keeps the whole encoder."""
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu().float() for k, v in model.state_dict().items()
            if k in trainable or not k.startswith("encoder.")}


def save_checkpoint(model: nn.Module, path: str, **extra) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"model": slim_state(model), "extra": extra}, path)
    return path


def adapter_signature(adapter: Dict[str, torch.Tensor]) -> str:
    return hashlib.sha1(json.dumps(sorted(adapter)).encode()).hexdigest()[:8]
