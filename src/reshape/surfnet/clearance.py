"""How far the faces of a surface network may stay from their edges (report 39).

Two edges that leave a vertex in one direction bound a cusp: their gap grows with the square of
the distance from the vertex. A constant budget is wider than that gap near the vertex, and two
faces that both meet it may still cross there (SimJEB 280 and 417: gaps of 0.002 mm between edges,
faces 0.0016 to 0.012 mm off). The budget is therefore the smaller of the constant and
``CLEARANCE_SHARE`` of the distance to the nearest other edge.

There are two budgets:

- ``budget`` has to be met. Next to a shared vertex only a cusp counts, and it does not go below
  ``MIN_BUDGET_MM``. With a floor of 1e-6 mm the faces around a cusp would have to agree in value
  and tangent with edges that the prediction does not make tangent to each other: on SimJEB 55, 280
  and 345 that has no solution on any net, and 2 to 18 more analytic faces were lost;
- ``corner_budget`` is asked for as well, and given up where a net cannot do it. Where more than
  three faces meet, two of them share nothing but the vertex, and no edge tells them apart. They
  part with the angle between them, at the tip of a narrow face only with the square of the
  distance, and cross beside the vertex by what they miss it: 0.002 to 0.09 mm away from it on five
  of 32 SimJEB cases, which left their self-intersection check undecided. At such a vertex every
  edge counts, however wide the angle. Of three faces one with a corner of 30 degrees is enough:
  the other two part slowly beside it (SimJEB 518: 0.001 mm off the vertex, a crossing 0.02 mm
  from it), so an edge counts there up to ``CORNER_SLOPE``. The floor is ``MIN_CORNER_MM``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from ..geometry.bcurve import Curve

CLEARANCE_SHARE = 0.2  # of the gap to the nearest other edge: two faces use less than half of it
MIN_BUDGET_MM = 5e-5  # see above
CUSP_SLOPE = 0.17  # edges closer than this times the distance to their vertex form a cusp (10 deg),
CORNER_SLOPE = 0.6  # ... and a narrow corner (37 deg)
CORNER_MM = 0.01  # judged no closer to the vertex than this: there both are zero up to rounding
MIN_CORNER_MM = 1e-6  # the least corner budget ...
AT_CORNER_MM = 0.002  # ... which is judged no closer to the vertex than this
N_POLYLINE = 401  # samples of an edge for distances to it, denser towards its ends


@dataclass(frozen=True, slots=True, eq=False)
class EdgeInput:
    """One edge of the predicted network. ``predicted`` and ``reference`` share the parameter
    range ``[a, b]`` with the trimming curves of the faces."""

    edge: int
    faces: tuple[int, ...]
    a: float
    b: float
    v0: int
    v1: int
    reference: Curve
    predicted: Curve


def graded(a: float, b: float, n: int, length: float, first_mm: float = 0.01) -> np.ndarray:
    """Parameters on ``[a, b]``: ``n`` uniform ones, and geometrically closer ones down to
    ``first_mm`` from each end, where the edges of a corner separate."""
    s = np.linspace(0.0, 1.0, n)
    lo = first_mm / max(length, 1e-9)
    if lo < s[1]:
        g = np.geomspace(lo, s[1], max(2, int(np.ceil(2 * np.log2(s[1] / lo)))))
        s = np.unique(np.r_[s, g, 1.0 - g])
    return a + (b - a) * s


def _to_polyline(P: np.ndarray, tree: cKDTree, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distance of points to the polyline ``Q`` (its two segments at the nearest sample), and where
    on it the nearest point is: segment index and share of it, added."""
    _, i = tree.query(P)
    best, at = np.full(len(P), np.inf), np.zeros(len(P))
    for s in (i - 1, i):
        k = np.flatnonzero((s >= 0) & (s < len(Q) - 1))
        s = s[k]
        D, B = P[k] - Q[s], Q[s + 1] - Q[s]
        w = np.einsum("ij,ij->i", D, B) / np.maximum(np.einsum("ij,ij->i", B, B), 1e-300)
        w = np.minimum(np.maximum(w, 0.0), 1.0)
        D -= w[:, None] * B
        d = np.sqrt((D * D).sum(axis=1))
        less = d < best[k]
        best[k[less]], at[k[less]] = d[less], (s + w)[less]
    return best, at


class Clearance:
    """Distance from an edge to the other edges it could be confused with: those of its faces and
    of its vertices, on the reference geometry."""

    __slots__ = ("_box", "_boxes", "_gaps", "_length", "_param", "_poly", "edges", "of_face",
                 "of_vertex", "points", "vertices")  # fmt: skip

    def __init__(self, edges: Mapping[int, EdgeInput], vertices: np.ndarray) -> None:
        self.edges, self.vertices = edges, vertices
        self.of_face: dict[int, list[int]] = {}
        self.of_vertex: dict[int, list[int]] = {}
        for e, x in edges.items():
            for k in set(x.faces):
                self.of_face.setdefault(k, []).append(e)
            for v in {x.v0, x.v1}:
                self.of_vertex.setdefault(v, []).append(e)
        # the vertices that two faces share without an edge there: more than three meet
        self.points = {v for v, near in self.of_vertex.items()
                       if len({k for e in near for k in edges[e].faces}) > 3}  # fmt: skip
        self._poly: dict[int, tuple[cKDTree, np.ndarray]] = {}
        self._param: dict[int, np.ndarray] = {}
        self._box: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # of the polylines
        self._boxes: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}  # per face
        self._length: dict[int, float] = {}
        self._gaps: dict[tuple, np.ndarray] = {}  # asked for again in every round of a network

    def _polyline(self, e: int) -> tuple[cKDTree, np.ndarray]:
        if e not in self._poly:
            x = self.edges[e]
            Q = x.reference.evaluate(np.linspace(x.a, x.b, 65))
            length = float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum())
            self._param[e] = graded(x.a, x.b, N_POLYLINE, length, 1e-3)
            Q = x.reference.evaluate(self._param[e])
            self._poly[e] = (cKDTree(Q), Q)
            self._box[e] = Q.min(axis=0), Q.max(axis=0)
            self._length[e] = float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum())
        return self._poly[e]

    def box(self, e: int) -> tuple[np.ndarray, np.ndarray]:
        """The box of an edge (reference)."""
        self._polyline(e)
        return self._box[e]

    def _in_reach(self, e: int, lo: np.ndarray, hi: np.ndarray) -> list[int]:
        """The neighbours of ``e`` whose boxes meet the box ``lo``, ``hi``. All edges of a face are
        tested at once: a plate of SimJEB 394 has 1678 of them, each a neighbour of the others."""
        x = self.edges[e]
        near = {q for v in (x.v0, x.v1) for q in self.of_vertex[v]}
        for k in set(x.faces):
            if k not in self._boxes:
                boxes = np.array([self.box(q) for q in self.of_face[k]])
                self._boxes[k] = np.array(self.of_face[k]), boxes[:, 0], boxes[:, 1]
            rows, a, b = self._boxes[k]
            near.update(rows[((a <= hi) & (b >= lo)).all(axis=1)].tolist())
        return sorted(near - {e})

    def length(self, e: int) -> float:
        """Length of an edge (reference)."""
        self._polyline(e)
        return self._length[e]

    def lengths(self) -> dict[int, float]:
        return {e: self.length(e) for e in self.edges}

    def along(self, e: int) -> tuple[np.ndarray, np.ndarray]:
        """Parameters of an edge, closer together towards its ends, and the lengths along the
        reference up to there."""
        Q = self._polyline(e)[1]
        run = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
        return self._param[e], run

    def narrow(self, e: int, limit_mm: float) -> np.ndarray:
        """Parameters of edge ``e`` where an edge it does not meet comes so near that a budget of
        ``limit_mm`` is too much: the nearest point for each, which samples can step over."""
        x, reach = self.edges[e], limit_mm / CLEARANCE_SHARE
        lo, hi = self.box(e)
        out = []
        for q in self._in_reach(e, lo - reach, hi + reach):
            if {x.v0, x.v1} & {self.edges[q].v0, self.edges[q].v1}:
                continue
            Q = self._polyline(q)[1]
            Q = Q[((Q >= lo - reach) & (Q <= hi + reach)).all(axis=1)]
            if not len(Q):
                continue
            d, at = _to_polyline(Q, *self._polyline(e))
            if d.min() < reach:
                s = self._param[e]
                out.append(np.interp(at[int(np.argmin(d))], np.arange(len(s)), s))
        return np.array(out)

    def gap(
        self, e: int, t: np.ndarray, reach_mm: float = np.inf, corners: bool = False
    ) -> np.ndarray:
        """Distances to the nearest such edge; one farther than ``reach_mm`` counts as infinite.
        Next to a shared vertex only a cusp counts, with ``corners`` also a narrow corner and every
        edge at one of ``points``. At the vertex itself the distances are zero, so the last bit of
        an edge is judged by the point at its end."""
        key = e, reach_mm, corners, np.asarray(t, float).tobytes()
        if key not in self._gaps:
            self._gaps[key] = self._gap(e, t, reach_mm, corners)
        return self._gaps[key]

    def _gap(self, e: int, t: np.ndarray, reach_mm: float, corners: bool) -> np.ndarray:
        x = self.edges[e]
        P = x.reference.evaluate(t)
        last = AT_CORNER_MM if corners else CORNER_MM
        inset = (x.b - x.a) * min(last / max(self.length(e), 1e-9), 0.25)
        inner = np.clip(t, x.a + inset, x.b - inset)
        at_corner, moved = P.copy(), np.flatnonzero(inner != t)
        if len(moved):
            at_corner[moved] = x.reference.evaluate(inner[moved])
        out = np.full(len(P), np.inf)
        lo, hi = P.min(axis=0) - reach_mm, P.max(axis=0) + reach_mm
        for q in self._in_reach(e, lo, hi):
            shared = {x.v0, x.v1} & {self.edges[q].v0, self.edges[q].v1}
            X = at_corner if shared else P
            a, b = self.box(q)  # few points of an edge are near a neighbour that leaves its end
            k = np.flatnonzero(((X >= a - reach_mm) & (X <= b + reach_mm)).all(axis=1))
            if not len(k):
                continue
            X, d = X[k], _to_polyline(X[k], *self._polyline(q))[0]
            near = d <= reach_mm
            if wide := shared - self.points if corners else shared:
                r = np.min([np.linalg.norm(X - self.vertices[v], axis=1) for v in wide], axis=0)
                near &= d < (CORNER_SLOPE if corners else CUSP_SLOPE) * r
            out[k[near]] = np.minimum(out[k[near]], d[near])
        return out

    def budget(self, e: int, t: np.ndarray, limit_mm: float) -> np.ndarray:
        """How far a face may stay from edge ``e`` at ``t`` (module docstring)."""
        gap = self.gap(e, t, limit_mm / CLEARANCE_SHARE)
        return np.clip(CLEARANCE_SHARE * gap, MIN_BUDGET_MM, limit_mm)

    def corner_budget(self, e: int, t: np.ndarray, limit_mm: float) -> np.ndarray:
        """How close it should stay to keep clear of the other faces at its corners as well."""
        gap = self.gap(e, t, limit_mm / CLEARANCE_SHARE, corners=True)
        return np.clip(CLEARANCE_SHARE * gap, MIN_CORNER_MM, limit_mm)


__all__ = ["CLEARANCE_SHARE", "Clearance", "EdgeInput", "MIN_BUDGET_MM", "graded"]
