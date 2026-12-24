"""S4: a corner at which a third face comes to a point between two others (report 39).

Two faces that share a corner part there as fast as the face between them gets wider. One that ends
in a needle, its two sides leaving the corner in one direction, keeps them closer together than
these sides are known: for some hundredths of a millimetre the sides are one line on this B-Rep,
and the two faces may touch there, or cross by less than the tolerances. SimJEB 345: a plane ends
at a cylinder that is tangent to it but for 9e-5 rad; a second common point of the two is 0.002 mm
beside the corner, and between the two points they cross by 3e-8 mm. No finer geometry helps: the
reference is given to 1e-7 mm as well.

So as far as both sides are within ``tol_a + tol_b + TOUCH_MM`` of each other, the tolerances the
B-Rep states for them and the distance that counts as contact, they are taken as an edge that the
two faces share, with the band of one (``sharedband.tight_band``), but not farther from the corner
than the part called near it (``exact.NEAR_MM``): a sliver may be that thin all along (SimJEB 473:
14.7 mm). Beyond that the faces must be apart as anywhere else. Asked for only where a pair is open
without it, and reported with the length of the needle.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping
from typing import NamedTuple

import numpy as np

from ..kernel import ShapeHandle
from ..kernel.checks import corners
from ..kernel.curvehull import edge_polyline
from .sharedband import TOUCH_MM, tight_band

SAG_MM = 1e-6  # of the polylines of the sides
FIRST_MM = 1e-4  # the sides are compared here, then 1.25 times as far from the corner each time
STEP = 1.25
LEAST = 2.0  # a stretch shorter than so many bands is no needle: the third face opens at once


class Needle(NamedTuple):
    """The tip of a face at a ``corner`` that two others share."""

    corner: int  # vertex and
    face: int  # face, both 0-based
    sides: tuple[np.ndarray, np.ndarray]  # the two sides as polylines, from the corner on
    length: float  # up to which they are one line
    band: float  # ... and how far from it the positions of the two faces are undefined

    def report(self) -> dict:
        return {"vertex": self.corner + 1, "face": self.face + 1,
                "length_mm": round(self.length, 6), "band_mm": round(self.band, 6)}  # fmt: skip


def _distance(X: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Of the points ``X`` from the polyline ``Q``."""
    a, d = Q[:-1], np.diff(Q, axis=0)
    r = X[:, None] - a
    t = np.einsum("nkj,kj->nk", r, d) / np.maximum(np.einsum("kj,kj->k", d, d), 1e-300)
    return np.linalg.norm(r - np.clip(t, 0.0, 1.0)[..., None] * d, axis=2).min(1)


def one_line(P: np.ndarray, Q: np.ndarray, apart: float, most: float) -> tuple[np.ndarray, float]:
    """The polyline ``P`` from its beginning to the last place before it is farther than ``apart``
    from ``Q``, ``most`` along it at most, and its length."""
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    end = min(float(s[-1]), most)
    steps = int(np.log(max(end / FIRST_MM, 1.0)) / np.log(STEP)) + 1
    r = np.unique(np.r_[s[s < end], np.minimum(FIRST_MM * STEP ** np.arange(steps), end), end])
    X = np.column_stack([np.interp(r, s, P[:, c]) for c in range(3)])
    far = _distance(X, Q) > apart
    n = int(far.argmax()) if far.any() else len(X)
    return X[:n], float(r[n - 1]) if n else 0.0


class Needles:
    """Those of one ``shape`` with the tolerances ``tol`` of its entities."""

    def __init__(self, shape: ShapeHandle, tol: Mapping[str, float]) -> None:
        self.shape, self.tol, self.corners = shape, tol, corners(shape)
        self._edges: dict[int, list[int]] = defaultdict(list)
        for e, faces in enumerate(shape.index.edge_faces):
            for k in faces if e not in self.corners.points else ():
                self._edges[k].append(e)

    def _ends(self, e: int) -> set[int]:
        """The corners at the ends of edge ``e``."""
        index = self.shape.index
        return set(self.corners.of[list(index.vertices_of(index.edge(index.edges[e])))].tolist())

    def _from(self, e: int, at: np.ndarray) -> Iterator[np.ndarray]:
        """Edge ``e`` as a polyline that begins at the corner ``at``: twice when it also ends
        there (not at all without a Bezier form)."""
        try:
            P = edge_polyline(self.shape, e, SAG_MM).points
        except ValueError:
            return
        first, last = (float(np.linalg.norm(x - at)) for x in (P[0], P[-1]))
        both = len(self._ends(e)) == 1
        if both or first <= last:
            yield P
        if both or first > last:
            yield P[::-1]

    def between(self, i: int, j: int, corners: Mapping[int, np.ndarray],
                near: float) -> list[Needle]:  # fmt: skip
        """The needles of other faces between ``i`` and ``j`` at the ``corners`` they share, up to
        ``near`` from these."""
        index, out = self.shape.index, []
        of, tol = index.edge_faces, [self.tol.get(x, 0.0) for x in index.edges]
        for v, at in corners.items():
            mine, theirs = ([e for e in self._edges[k] if other not in of[e]
                             and v in self._ends(e)] for k, other in ((i, j), (j, i)))  # fmt: skip
            for a, b in ((a, b) for a in mine for b in theirs):
                third = sorted(set(of[a]) & set(of[b]))
                apart = tol[a] + tol[b] + TOUCH_MM
                band = float(tight_band(0.5 * (tol[a] + tol[b]), np.nan))
                for P in self._from(a, at) if third else ():
                    for Q in self._from(b, at):
                        (p, m), (q, n) = (one_line(*x, apart, near) for x in ((P, Q), (Q, P)))
                        if min(m, n) >= LEAST * band:
                            out.append(Needle(v, third[0], (p, q), max(m, n), band))
        return out


__all__ = ["Needle", "Needles", "one_line"]
