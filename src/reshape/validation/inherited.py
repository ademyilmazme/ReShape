"""Contacts the reference has as well, told cell by cell (report 37, S4-G).

A morph keeps the parametrisation of every face, so a cell of a result face, a (u, v) rectangle,
is the same piece of material on the reference. Two open cells of the result are an **inherited**
near-contact (D2: reported, not held against the result) only when the same two cells of the
reference are as close: smaller than ``REF_CELL_MM``, not separated there by the distance asked
of them, and, for adjacent faces, both beyond the band of the shared boundary there as well
(beside it all faces are close). Every open cell is asked, so a face pair that touches at one place
of the reference and is driven through itself at another stays open there.

Until 1.4 the boxes around *all* open cells were compared, grown by the motion of the faces: one
inherited contact excused every other one of the same two faces.

Where the correspondence is not established (another surface structure, or a re-imported face whose
points moved along the parameters: ``RelativeS4.loose``) nothing is inherited.
"""

from __future__ import annotations

import numpy as np

from ..kernel.bezier import FacePatches
from .facenet import FaceNet
from .hullcells import _Cells, separation
from .meeting import value
from .sharedband import Boundary

REF_CELL_MM = 0.01  # cells compared with the reference are at most this large
SAME = 1e-9  # parameters of the patch borders, over the face's range


def _same(x, y) -> bool:
    if x is None or y is None:
        return x is y
    return len(x) == len(y) and bool(np.abs(x - y).max() <= SAME * max(np.ptp(x), 1e-300))


def same_net(base: FacePatches | None, result: FacePatches | None) -> FaceNet | None:
    """The patches of the reference's face when they have the parameters of the result's."""
    if base is None or result is None or not (base.ctrl[..., 3] > 0).all():
        return None
    a, b = FaceNet.of(base), FaceNet.of(result)
    if a is None or b is None or not (_same(a.ub, b.ub) and _same(a.vb, b.vb)):
        return None
    return a if all(_same(*x) for x in zip(base.arcs, result.arcs, strict=True)) else None


def _grid(net: FaceNet, rect: np.ndarray) -> np.ndarray:
    """(u, v) rectangles, each in one patch, as rectangles of the net's grid."""
    out = np.empty_like(rect)
    for c, b in ((0, net.ub), (2, net.vb)):
        k = np.searchsorted(b, 0.5 * (rect[:, c] + rect[:, c + 1]), side="right") - 1
        k = np.clip(k, 0, len(b) - 2)
        for col in (c, c + 1):
            out[:, col] = k + np.clip((rect[:, col] - b[k]) / (b[k + 1] - b[k]), 0.0, 1.0)
    return out


def cells_of(net: FaceNet, g: np.ndarray) -> _Cells:
    """The grid rectangles ``g``, each in one patch, as cells."""
    return _Cells.of(net.pieces(g)[0], g, np.zeros((len(g), 2)))


def _apart(a: _Cells, b: _Cells, need: np.ndarray) -> np.ndarray:
    out = np.zeros(len(a), bool)
    for cm in np.unique(need):
        k = np.flatnonzero(need == cm)
        out[k] = separation(a, b, k, k, float(cm))[0]
    return out


class SameCells:
    """The cells of a face pair of the result on the reference (module doc)."""

    def __init__(self, a: FaceNet, b: FaceNet, cm: float, boundary: Boundary | None) -> None:
        self.nets, self.cm, self.boundary = (a, b), cm, boundary
        self.count = 0
        self.box: tuple[np.ndarray, np.ndarray] | None = None  # of the inherited cells

    def __call__(self, A: _Cells, B: _Cells, ia: np.ndarray, ib: np.ndarray,
                 need: np.ndarray) -> np.ndarray:  # fmt: skip
        """Per open pair of cells: inherited?"""
        out = np.zeros(len(ia), bool)
        t = np.flatnonzero(np.maximum(A.diag[ia], B.diag[ib]) <= REF_CELL_MM)
        if not len(t):
            return out
        a, b = (cells_of(n, _grid(n, C.rect[k[t]]))
                for n, C, k in zip(self.nets, (A, B), (ia, ib), strict=True))  # fmt: skip
        old = (np.maximum(a.diag, b.diag) <= REF_CELL_MM) & self._beyond(a) & self._beyond(b)
        k = np.flatnonzero(old)
        old[k] = ~_apart(a.take(k), b.take(k), need[t[k]])
        out[t] = old
        if old.any():
            lo = np.minimum(A.lo[ia[t[old]]].min(0), B.lo[ib[t[old]]].min(0))
            hi = np.maximum(A.hi[ia[t[old]]].max(0), B.hi[ib[t[old]]].max(0))
            if self.box is not None:
                lo, hi = np.minimum(lo, self.box[0]), np.maximum(hi, self.box[1])
            self.box, self.count = (lo, hi), self.count + int(old.sum())
        return out

    def _beyond(self, c: _Cells) -> np.ndarray:
        """The whole cell farther from what the faces share than its band."""
        if self.boundary is None:
            return np.ones(len(c), bool)
        r = np.linalg.norm(c.X - c.ctr[:, None], axis=2).max(1)
        return self.boundary.distance(c.ctr) - r > self.boundary.band + self.boundary.sag

    def gap(self, uv) -> float | None:
        """Distance on the reference of the points of the two faces at ``uv`` (two each)."""
        x, y = (value(n.fp, q) for n, q in zip(self.nets, (uv[:2], uv[2:]), strict=True))
        return None if x is None or y is None else float(np.linalg.norm(x - y))

    def close(self, uv: np.ndarray) -> np.ndarray:
        """Per row of ``uv`` ``(M, 4)``: closer than the clear margin on the reference."""
        gaps = [self.gap(q) for q in uv]
        return np.array([g is not None and g < self.cm for g in gaps], bool)


__all__ = ["REF_CELL_MM", "SameCells", "cells_of", "same_net"]
