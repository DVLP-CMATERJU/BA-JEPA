"""Optuna architecture search space + cost measurement (Architecture Stage 2)."""
from __future__ import annotations

from typing import Dict

import torch


def sample_arch(trial) -> Dict:
    """Sample one architecture + loss-weight config from the search space
    (Architecture Modules 5/6/8 + fine-tune weights)."""
    enc_dim = trial.suggest_categorical("enc_dim", [192, 384, 576])
    enc_depth = trial.suggest_categorical("enc_depth", [6, 8, 10, 12])
    enc_heads = trial.suggest_categorical("enc_heads", [3, 6, 12])
    dec_hidden = trial.suggest_categorical("dec_hidden", [128, 256, 384])
    dec_channels = trial.suggest_categorical("dec_channels", [64, 128, 256])
    dec_upsampling = trial.suggest_categorical(
        "dec_upsampling", ["bilinear", "transposed", "pixel-shuffle"])
    # fine-tune loss weights (Architecture Module 10 starting points, refined here)
    loss_a = trial.suggest_float("loss_alpha", 0.5, 1.5)
    loss_b = trial.suggest_float("loss_beta", 0.2, 0.8)
    loss_g = trial.suggest_float("loss_gamma", 0.1, 0.5)
    # v3.1.1: Tversky focal asymmetry searched (was hard-coded 0.3/0.7); beta=1-alpha.
    tversky_alpha = trial.suggest_float("tversky_alpha", 0.2, 0.5)
    # v3.1.2 searched dims (Architecture Modules 5/9/10; all reuse this trial):
    register_tokens = trial.suggest_categorical("register_tokens", [0, 4, 8])
    peft_kind = trial.suggest_categorical("peft_kind", ["dora", "lora"])
    loss_cldice = trial.suggest_float("loss_cldice", 0.0, 0.4)          # epsilon (clDice)
    boundary_dou_weight = trial.suggest_float("boundary_dou_weight", 0.0, 1.0)
    return {
        "enc_dim": enc_dim, "enc_depth": enc_depth, "enc_heads": enc_heads,
        "enc_mlp_ratio": 4.0, "register_tokens": register_tokens,
        "dec_hidden": dec_hidden, "dec_channels": dec_channels,
        "dec_upsampling": dec_upsampling,
        "loss_alpha": loss_a, "loss_beta": loss_b, "loss_gamma": loss_g,
        "tversky_alpha": tversky_alpha, "tversky_beta": 1.0 - tversky_alpha,
        "loss_cldice": loss_cldice, "boundary_dou_weight": boundary_dou_weight,
        "peft_kind": peft_kind,
    }


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def count_flops(model, img_size: int = 224, device: str = "cpu") -> float:
    """GFLOPs for a single forward pass.  Uses fvcore if available, else a rough
    transformer-FLOPs estimate so Stage 2 never crashes."""
    model = model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    try:
        from fvcore.nn import FlopCountAnalysis
        flops = FlopCountAnalysis(model, x)
        flops.unsupported_ops_warnings(False)
        flops.uncalled_modules_warnings(False)
        return float(flops.total()) / 1e9
    except Exception:
        # crude proxy: params * tokens * 2 (MACs->FLOPs)
        try:
            n_tokens = getattr(model.encoder, "n_tokens", 196)
            return float(count_params(model) * n_tokens * 2) / 1e9
        except Exception:
            return float(count_params(model) * 2) / 1e9
