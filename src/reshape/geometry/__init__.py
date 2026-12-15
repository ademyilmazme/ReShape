"""Geometry in NumPy: B-spline surfaces (VS2). No OpenCascade (02 section 3)."""

from .bspline import (
    Patch,
    basis_ders,
    clamp_and_elevate,
    distinct_spans,
    greville,
    insert_knots,
    is_clamped,
    refine_to_spans,
)

__all__ = [
    "Patch",
    "basis_ders",
    "clamp_and_elevate",
    "distinct_spans",
    "greville",
    "insert_knots",
    "is_clamped",
    "refine_to_spans",
]
