"""B-JEPA-SALT-TRC-Optuna v3.1 reference implementation.

A boundary-aware, compute-lean SSL pipeline for histopathology segmentation.
See ``BJEPA-SALT-TRC-Optuna_Architecture_v3.1.md`` for the specification and
``BJEPA-SALT-TRC-Optuna_Kaggle_Execution_Plan.md`` for the run/checkpoint plan.
"""
from .config import cfg, Config  # noqa: F401

__version__ = "3.1.0"
