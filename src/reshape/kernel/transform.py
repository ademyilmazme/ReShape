"""Similarity transformation of a whole shape (architecture 06 section 3 step 2).

Rigid motions and uniform scaling use ``BRepBuilderAPI_Transform`` with a ``gp_Trsf``: every
analytic surface keeps its type and exact parameters (a plane stays a plane, a cylinder stays a
cylinder with the radius scaled). A general affine map is *not* offered here:
``BRepBuilderAPI_GTransform`` re-represents every face, planes included, as a B-spline, which
contradicts analytic preservation (VS1 deviation, see the implementation log).

The transformation is applied to a deep copy; the input handle is never touched. The matrix
that was *actually applied* (read back from the ``gp_Trsf``, scale included) is returned so that
data misfits are measured against the real transform, not against the fit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.gp import gp_Mat, gp_Quaternion, gp_Trsf, gp_Vec

from .guard import check_done, occ_guard
from .io import flatten_locations
from .shapes import ShapeHandle


@dataclass(frozen=True, slots=True, eq=False)
class TransformResult:
    handle: ShapeHandle
    matrix: np.ndarray  # (3, 3) linear part actually applied (scale included)
    translation: np.ndarray  # (3,)

    def apply(self, points: np.ndarray) -> np.ndarray:
        """The applied map evaluated at ``points`` (n, 3)."""
        return np.asarray(points, dtype=np.float64) @ self.matrix.T + self.translation


def _read_trsf(trsf: gp_Trsf) -> tuple[np.ndarray, np.ndarray]:
    m = np.array([[trsf.Value(r, c) for c in (1, 2, 3)] for r in (1, 2, 3)])
    return m, np.array([trsf.Value(r, 4) for r in (1, 2, 3)])


def _finish(source: ShapeHandle, raw, matrix: np.ndarray, t: np.ndarray) -> TransformResult:
    shape, _ = flatten_locations(raw)
    handle = ShapeHandle.from_shape(shape, f"transform:{source.origin}", prefix="ref")
    if handle.index.counts != source.index.counts:
        raise RuntimeError("Transform changed the topology counts")  # a kernel bug, not input
    return TransformResult(handle, matrix, t)


def similarity_transform(
    handle: ShapeHandle, rotation: np.ndarray, scale: float, translation: np.ndarray
) -> TransformResult:
    """``x -> scale * rotation @ x + translation`` on a deep copy (rotation must be a proper
    rotation matrix; it is converted through a quaternion so that it is exactly orthogonal)."""
    if not (np.isfinite(scale) and scale > 0):
        raise ValueError("scale must be positive and finite")
    work = handle.copy_for_update()
    with occ_guard("shape_transform"):
        q = gp_Quaternion()
        q.SetMatrix(gp_Mat(*np.asarray(rotation, dtype=float).reshape(-1).tolist()))
        trsf = gp_Trsf()
        trsf.SetRotation(q)
        if scale != 1.0:
            trsf.SetScaleFactor(float(scale))
        trsf.SetTranslationPart(gp_Vec(*map(float, translation)))
        matrix, t = _read_trsf(trsf)
        op = BRepBuilderAPI_Transform(work.shape, trsf, True)
        check_done(op, "shape_transform")
        raw = op.Shape()
    return _finish(handle, raw, matrix, t)
