"""Qualitative figures: instance panels (Set A) and FullGrad strips (Set B)."""
from .cam import (SemLogits, attribution, cam_candidates, hide_offpath_biases,
                  offpath_modules, strip_set_b)
from .panels import (LABELS, ZOOM, boundary_overlay, color_instances, densest_window,
                     panel_set_a, pick_images)

__all__ = ["LABELS", "ZOOM", "color_instances", "boundary_overlay", "densest_window",
           "pick_images", "panel_set_a", "SemLogits", "offpath_modules",
           "hide_offpath_biases", "cam_candidates", "attribution", "strip_set_b"]
