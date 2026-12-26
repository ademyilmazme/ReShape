"""Skins: what is left of a wall where a cut stops just before its other side (report 42).

A cooling slot of a turbine blade is cut almost through the wall of the aerofoil. A skin of 5 mm^2
is left over, 0 to 0.014 mm thick. Its front and its back are within the tolerance of one surface,
so they are one region, and the border of that runs round the slot: with the front on one side of it
and the back on the other, the skin encloses nothing. The face on this border is the wall with a
hole, and the solid is open there. Two faces could not hold the skin. Each may lie 0.05 mm from the
mesh, so they would cross each other.

The check of the solid (``accept.examine``) then finds the skin, up to 0.8 mm from it. A mesh that
is not too large becomes a faceted solid instead, which has the skin. Of a larger one there is none
(``facets.MOST_FACETS``): its solid is taken without the skin, if nothing else is missing, and the
report says where that was."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..mesh import TriangleIndex
from .meshgraph import triangle_normals
from .seamhold import surface_frames

FACING = 0.5  # cosine between a triangle and its surface: it shows the front, or the back


def skins(V: np.ndarray, T: np.ndarray, labels: np.ndarray, fits: dict, thick_mm: float,
          X: np.ndarray, of: np.ndarray) -> tuple[np.ndarray, list[dict[str, Any]]]:  # fmt: skip
    """Which of the points ``X`` of the mesh (on its triangles ``of``) lie on a skin: the other
    side of their own region is within ``thick_mm``. And for each region with such points the area
    of its skins (of one side), how thick they are at most, and a point of them."""
    on, told = np.zeros(len(X), bool), []
    for r in np.unique(labels[of]).tolist():
        if r not in fits:
            continue
        mine, asked = np.flatnonzero(labels == r), np.flatnonzero(labels[of] == r)
        n, area = triangle_normals(V, T[mine])
        side = np.einsum("ij,ij->i", n, surface_frames(*fits[r], V[T[mine]].mean(axis=1))[1])
        side *= np.sign(area @ side) or 1.0  # (the front is what most of the region shows)
        front, back = side > FACING, side < -FACING
        if not back.any():
            continue
        before = TriangleIndex(V, T[mine[front]])
        at = np.isin(of[asked], mine[back])
        far = np.full(len(asked), np.inf)
        if at.any():
            far[at] = before.nearest(X[asked[at]]).distance
        if (at := np.isin(of[asked], mine[front])).any():
            far[at] = TriangleIndex(V, T[mine[back]]).nearest(X[asked[at]]).distance
        on[asked] = far <= thick_mm
        t = V[T[mine[back]]]
        C = t.mean(axis=1)
        thin = before.nearest(C).distance <= thick_mm
        if not on[asked].any() or not thin.any():
            continue
        area, C, t = area[back][thin], C[thin], t[thin]
        told.append({"region": r, "area_mm2": float(area.sum()),
                     "thickest_mm": float(before.nearest(t.reshape(-1, 3)).distance.max()),
                     "at": C[np.linalg.norm(C - area @ C / area.sum(), axis=1).argmin()].tolist(),
                     })  # fmt: skip
    return on, told


__all__ = ["skins"]
