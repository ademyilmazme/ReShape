"""Does a feature history give its solid? The full comparison decides what is ``verified``
(``judge``: the distance both ways at about 4000 points and the volume); ``deviation`` and
``quick_distance`` are a quick look between the steps of the recognition, where a wrong step costs
time but no truth."""

from __future__ import annotations

import math
from typing import Any

from ..ir.history import FeatureHistory, HistoryFeature
from ..kernel import ShapeHandle
from ..kernel.history_build import compare_solids, replay
from ..kernel.queries import area, volume

QUICK_POINTS = 400  # 0.2 s instead of 1 s for a part of 20 faces


def judge(R: ShapeHandle, S: ShapeHandle, tol: float) -> tuple[bool, dict[str, Any]]:
    """Is ``R`` the solid ``S`` within ``tol`` and within a volume of ``tol`` x its area?"""
    c = compare_solids(R, S)
    dv = abs(c["volume_a_mm3"] - c["volume_b_mm3"])
    lim = tol * c["area_b_mm2"]
    c.update(volume_abs_diff_mm3=dv, volume_limit_mm3=lim)
    return c["distance_mm"] <= tol and dv <= lim, c


def edge_tolerance(tol: float) -> float:
    """How far a fillet's edge may lie from where it was recorded (see ``history_build``)."""
    return max(1e-3, 2 * tol)


def rebuilt(
    features: tuple[HistoryFeature, ...], body: ShapeHandle | None, tol: float
) -> ShapeHandle:
    """The solid of ``features``, on ``body`` where it is given."""
    bodies = {}
    if body is not None:
        features = (HistoryFeature("F0", "imported_body", {}), *features)
        bodies["F0"] = body
    history = FeatureHistory(features, "imported" if bodies else features[0].kind, {})
    return replay(history, bodies, edge_tol_mm=edge_tolerance(tol))


def volume_differs(R: ShapeHandle, S: ShapeHandle, tol: float) -> str:
    """Why the volume of ``R`` is not that of ``S``, or nothing."""
    dv, lim = abs(volume(R) - volume(S)), tol * area(S)
    return f"the volume deviates {dv:.3g} mm3 (limit {lim:.3g})" if dv > lim else ""


def quick_distance(R: ShapeHandle, S: ShapeHandle, tol: float) -> float:
    """How far ``R`` is from ``S`` at a quick look, infinite where the volume differs. That comes
    first: it takes a few milliseconds."""
    if volume_differs(R, S, tol):
        return math.inf
    return float(compare_solids(R, S, max_points=QUICK_POINTS)["distance_mm"])


def deviation(R: ShapeHandle, S: ShapeHandle, tol: float) -> str:
    """Why ``R`` is not ``S`` at a quick look, or nothing."""
    if (distance := quick_distance(R, S, tol)) <= tol:
        return ""
    return volume_differs(R, S, tol) or f"deviates {distance:.3g} mm (limit {tol:.3g})"


__all__ = [
    "deviation",
    "edge_tolerance",
    "judge",
    "quick_distance",
    "rebuilt",
    "volume_differs",
]
