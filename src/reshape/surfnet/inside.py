"""Points inside a trimmed face, between its edges and its nodes (report 39).

A face that is looked at only along its edges and at its nodes can be anything between them: a plate
with few nodes that follows the edges of its holes turned over between two of them, and no number
showed it."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.spatial import cKDTree

from ..geometry.bspline import Patch
from ..geometry.nets import knot_cells

MEET = 1e-3  # of the parameter range: curves that end this close to each other meet
JUMP = 0.5  # of it, from one point of a curve to the next: over the seam of a closed surface
PLACE = 0.47  # of a cell, where it is looked at: a vertex often lies halfway up a face


def cell_centres(patch: Patch, curves: Sequence[np.ndarray]) -> np.ndarray:
    """``(n, 2)``: near the middle of every knot cell of the patch, if it lies inside the closed
    loops of the ``curves`` (points ``(m, 2)`` along each). None where these do not close, as
    without the seam of a cylinder: what is inside is not known then. Nor in a row of cells that
    runs through the gap between two curves: beyond it inside and outside change places."""
    (u0, u1), (v0, v1) = patch.u_range, patch.v_range
    if not _close(curves, np.array([u1 - u0, v1 - v0])):
        return np.zeros((0, 2))
    _, _, ku, kv = knot_cells(patch, np.zeros((0, 2)))
    a, b = (np.vstack([w[part] for w in curves]) for part in (slice(None, -1), slice(1, None)))
    u, rows = ku[:-1] + PLACE * np.diff(ku), [np.zeros((0, 2))]
    for v in kv[:-1] + PLACE * np.diff(kv):
        k = (a[:, 1] > v) != (b[:, 1] > v)
        p, q = a[k], b[k]
        crossings = np.sort(p[:, 0] + (v - p[:, 1]) * (q[:, 0] - p[:, 0]) / (q[:, 1] - p[:, 1]))
        if len(crossings) % 2 == 0:
            inside = u[np.searchsorted(crossings, u) % 2 == 1]
            rows.append(np.c_[inside, np.full(len(inside), v)])
    return np.vstack(rows)


def _close(curves: Sequence[np.ndarray], size: np.ndarray) -> bool:
    """Whether every curve ends where another one does, or its own beginning. The end of a tube that
    jumps over its seam comes back to its beginning as well, but goes round nothing in the plane."""
    if any(np.any(np.abs(np.diff(w, axis=0)) > JUMP * size) for w in curves):
        return False
    ends = np.vstack([w[[0, -1]] for w in curves]) / size
    return bool(cKDTree(ends).query(ends, k=2, p=np.inf)[0][:, 1].max() <= MEET)


__all__ = ["cell_centres"]
