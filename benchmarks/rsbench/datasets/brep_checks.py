"""Exact point-to-B-Rep distance checks used by the correspondence audits."""

from __future__ import annotations

import numpy as np
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.gp import gp_Pnt


def point_to_shape_distance(shape, point) -> float:
    """Exact minimum distance from ``point`` to ``shape`` (OpenCascade extrema, no sampling)."""
    vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(*[float(c) for c in point])).Vertex()
    ext = BRepExtrema_DistShapeShape(vertex, shape)
    if not ext.IsDone():
        return float("nan")
    return float(ext.Value())


def distances(shape, points: np.ndarray, max_points: int = 100) -> np.ndarray:
    """Distances for a deterministic, evenly spaced subset of ``points`` (at most max_points)."""
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) > max_points:
        pts = pts[np.linspace(0, len(pts) - 1, max_points).astype(np.int64)]
    return np.array([point_to_shape_distance(shape, p) for p in pts])


def summarize(d: np.ndarray) -> dict:
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return {"n": 0}
    return {
        "n": int(len(d)),
        "median": float(np.median(d)),
        "p95": float(np.quantile(d, 0.95)),
        "max": float(d.max()),
    }
