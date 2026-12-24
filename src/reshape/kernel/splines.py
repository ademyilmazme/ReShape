"""Poles, weights and knots of the kernel's B-spline and Bezier curves and surfaces as arrays, each
read in one call. One by one a pole costs 3 us, and the check of a large part's edges reads a
million of them."""

from __future__ import annotations

import math

import numpy as np
from OCC.Core.Geom import Geom_RectangularTrimmedSurface, Geom_TrimmedCurve
from OCC.Core.Geom2d import Geom2d_TrimmedCurve

ROUND_REL = 1e-9  # parameters this close, of the range, are the same
PIECE = 0.125 * math.pi  # largest arc made at once: its weights are positive and nearly even
_TRIMMED = {
    "Geom_TrimmedCurve": (Geom_TrimmedCurve, "BasisCurve"),
    "Geom2d_TrimmedCurve": (Geom2d_TrimmedCurve, "BasisCurve"),
    "Geom_RectangularTrimmedSurface": (Geom_RectangularTrimmedSurface, "BasisSurface"),
}


def untrimmed(s):
    """A curve or a surface without the trimming around it; its parameters are the same. A sixth
    of the faces of the ABC files have a trimmed surface: its kind is that of what is trimmed."""
    while (name := s.DynamicType().Name()) in _TRIMMED:
        cls, inner = _TRIMMED[name]
        s = getattr(cls.DownCast(s), inner)()
    return s


def poles(s) -> np.ndarray:
    """``(n, 2 or 3)`` of a curve, ``(nu, nv, 3)`` of a surface."""
    return np.array(s.Poles().to_numpy_array(), float)


def weights(s) -> np.ndarray:
    """One per pole, all 1 where the curve or surface is polynomial."""
    w = s.Weights()
    if w is not None:
        return np.array(w.to_numpy_array(), float)
    return np.ones((s.NbUPoles(), s.NbVPoles()) if hasattr(s, "NbUPoles") else s.NbPoles())


def knots(s, way: str = "") -> np.ndarray:
    """Of a B-spline curve, or of a surface in ``way`` ``"U"`` or ``"V"``: each as often as it
    counts."""
    often = getattr(s, f"{way}Multiplicities")().to_numpy_array()
    return np.repeat(np.array(getattr(s, f"{way}Knots")().to_numpy_array(), float), often)


def arcs(lo: float, hi: float) -> np.ndarray:
    """The ends of even arcs of at most ``PIECE`` between two angles."""
    return np.linspace(lo, hi, max(1, math.ceil((hi - lo) / PIECE - 1e-9)) + 1)


def over_periods(lo: float, hi: float, s0: float, s1: float, periodic: bool, near=ROUND_REL
                 ) -> list[tuple[float, float, float]]:  # fmt: skip
    """``lo .. hi`` as ranges within ``s0 .. s1``, with the shift of each: a face or an edge may go
    on across the end of a period. An end that rounding keeps from ``s0`` or ``s1`` (``near``, of
    the period) is put there: a sliver of a span has no use, and OpenCascade cuts it from memory
    it never wrote."""
    P = s1 - s0
    near = near * P
    first = math.floor((lo - s0 + near) / P) if periodic else 0
    last = math.ceil((hi - s0 - near) / P) if periodic else 1
    out = []
    for m in range(first, max(last, first + 1)):
        a, b = max(lo - m * P, s0), min(hi - m * P, s1)
        a, b = s0 if a - s0 <= near else a, s1 if s1 - b <= near else b
        if b - a > near:
            out.append((a, b, m * P))
    return out


__all__ = ["ROUND_REL", "arcs", "knots", "over_periods", "poles", "untrimmed", "weights"]
