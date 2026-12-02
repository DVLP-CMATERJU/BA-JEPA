"""Thin re-export of the shared ``common/kaggle_runtime.py`` device layer.

The Execution Plan keeps the device/checkpoint shim in ``common/`` so it can be
attached as a Kaggle *Utility Script*.  This module makes it importable as
``bjepa.runtime`` regardless of how the package was attached, by adding the
sibling ``common/`` directory to ``sys.path`` if needed.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Make ``common/kaggle_runtime.py`` importable.
_common = Path(__file__).resolve().parent.parent / "common"
if _common.exists() and str(_common) not in sys.path:
    sys.path.insert(0, str(_common))

from kaggle_runtime import (  # noqa: E402,F401
    DEVICE,
    USE_TPU,
    USE_SCALER,
    autocast_dtype,
    amp_autocast,
    make_scaler,
    backward_step,
    save_ckpt,
    load_ckpt,
    wrap_loader,
    is_master,
    mark_step,
    barrier,
    device_info,
)
