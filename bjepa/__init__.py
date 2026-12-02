"""B-JEPA: boundary-aware joint-embedding predictive adaptation of frozen
pathology foundation models for instance segmentation.

Ladder: (a) phikon probe, (b) bjepa_fm supervised, (c) bjepa_fm_ssl from the
B-JEPA adapter, (d) bjepa_fm_semi co-training, (d') bjepa_fm_semi_ssl.
"""
__version__ = "1.0.0"

from .config import DEVICE, METHODS, METHOD_LABEL, cfg, set_seed

__all__ = ["cfg", "DEVICE", "METHODS", "METHOD_LABEL", "set_seed", "__version__"]
