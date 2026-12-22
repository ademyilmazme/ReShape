"""Authoritative vertices and edge curves of a surface network, and how closely each face must
follow them (report 39).

A predicted network (a morph, a set of fitted surfaces) has one position per vertex and one curve
per edge, but its faces are solved on their own. This module fixes the shared entities first:

- **vertices**: the predicted position, moved onto the analytic faces that meet there;
- **edges**: the predicted curve, its ends on the vertices, moved onto its analytic faces and
  interpolated once. Every face, trimming curve and kernel edge follows this curve;
- **budgets**: how far a face may stay from an edge at each parameter.

*Moving a point onto its supports* is the regularised step ``min sum d_i^2 / mu + |x - x0|^2``:
the exact intersection for ``mu -> 0``. Two surfaces of a fillet meet at a shallow angle. Their
intersection moves by ``sqrt(2 R d)`` for a misfit ``d`` (0.7 mm for 0.05 mm at R = 5 mm), and it
has two branches, so the exact point is neither a small correction nor a continuous one along an
edge (SimJEB 345, 55 and 518: jumps of 1 mm). The *largest* ``mu`` that brings the points within
``near`` of all supports is used: the least move that is accurate enough. Without one, the ``mu``
that comes closest within ``cap`` is taken, and the remaining distances are reported
(``SolvedEdge.discrepancy``): the caller decides whether that analytic face can stay.

*Small features.* The two ends of an edge move apart by at most ``FEATURE_SHARE`` of its length: a
move of 0.016 mm is within any tolerance and still distorts an edge of 0.08 mm (SimJEB 345). Where
they would, both ends move by at most that share.

*Budgets.* Two edges of a face that are tangent at their common vertex bound a cusp: their gap
grows with the square of the distance from the vertex. A constant budget is wider than that gap
near the vertex, and two faces that both meet it may still cross there (SimJEB 280 and 417: gaps
of 0.002 mm between edges, faces 0.0016 to 0.012 mm off). The budget is therefore the smaller of
the constant and ``CLEARANCE_SHARE`` of the distance to the nearest other edge of the faces.
It does not go below ``MIN_BUDGET_MM``. With a floor of 1e-6 mm the faces around a cusp would
have to agree in value and tangent with edges that the prediction does not make tangent to each
other: on SimJEB 55, 280 and 345 that has no solution on any net, and 2 to 18 more analytic faces
were lost. Within some 0.05 mm of such a corner two faces may therefore still cross by less than
the floor; the self-intersection check reports it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.spatial import cKDTree

from ..geometry.bcurve import Curve
from ..geometry.primitives import (
    pole_point,
    primitive_distance,
    primitive_normal,
    primitive_project,
)

Support = tuple[str, dict]  # (kind, frame) of an analytic face
DAMPING = (1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)  # tried in this order
TRANSVERSE = 1e-2  # least eigenvalue of N N^T (6 degrees between two): no jumps to fear
PROJECT_ITERS = 25
PROJECT_STOP_MM = 1e-9
CLEARANCE_SHARE = 0.2  # of the gap to the nearest other edge: two faces use less than half of it
NEAR_MM = 2e-5  # how close points are brought to their analytic faces
NEAR_GAIN = 1.2  # a move that comes less than this times closer is not worth more damping removed
MIN_BUDGET_MM = 5e-5  # see above
CUSP_SLOPE = 0.17  # edges closer than this times the distance to their vertex form a cusp (10 deg)
FEATURE_SHARE = 0.02  # of an edge: the largest relative move of its ends onto analytic faces
N_POLYLINE = 401  # samples of an edge for distances to it, denser towards its ends
MAX_CURVE_POINTS = 257  # a smooth edge needs 20 to 110; more means that the function jumps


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


@dataclass(frozen=True, slots=True, eq=False)
class SolvedEdge:
    """The authoritative curve of an edge on ``[a, b]``; ends exactly on its vertices."""

    edge: int
    faces: tuple[int, ...]
    a: float
    b: float
    v0: int
    v1: int
    curve: Curve
    moved_mm: float  # largest distance to the prediction
    interpolation_mm: float  # largest deviation of the interpolant from the projected samples
    discrepancy: Mapping[int, float]  # analytic face -> largest distance of the curve to it


@dataclass(frozen=True, slots=True, eq=False)
class Skeleton:
    """Vertices, edges and budgets every face has to follow."""

    vertices: np.ndarray  # (n, 3)
    vertex_moved_mm: np.ndarray  # (n,) distance to the prediction
    vertex_discrepancy: tuple[Mapping[int, float], ...]  # per vertex: analytic face -> distance
    edges: Mapping[int, SolvedEdge]
    clearance: Clearance
    budget_mm: float

    def points(self, e: int, t: np.ndarray) -> np.ndarray:
        return self.edges[e].curve.evaluate(np.asarray(t, float))

    def budget(self, e: int, t: np.ndarray) -> np.ndarray:
        """Largest distance a face may keep from edge ``e`` at ``t`` (mm)."""
        return self.clearance.budget(e, np.asarray(t, float), self.budget_mm)

    def discrepancy(self) -> dict[int, float]:
        """Per analytic face: the largest distance of its solved edges and vertices to it."""
        out: dict[int, float] = {}
        for d in (*(s.discrepancy for s in self.edges.values()), *self.vertex_discrepancy):
            for k, v in d.items():
                out[k] = max(out.get(k, 0.0), v)
        return out


# -- points on several supports ------------------------------------------------------------------


def _distances(X: np.ndarray, supports: list[Support]) -> tuple[np.ndarray, np.ndarray]:
    """Signed distances ``(n, m)`` and unit normals ``(n, m, 3)`` of ``m`` supports at ``X``."""
    d = np.stack([primitive_distance(k, f, X) for k, f in supports], axis=1)
    return d, np.stack([primitive_normal(k, f, X) for k, f in supports], axis=1)


def _damped(
    X0: np.ndarray, supports: list[Support], mu: float, cap_mm: float = np.inf
) -> np.ndarray:
    """The regularised step (module docstring); given up where it goes far beyond the cap."""
    X = X0.copy()
    for _ in range(PROJECT_ITERS):
        d, N = _distances(X, supports)
        at0 = d + np.einsum("nij,nj->ni", N, X0 - X)  # the linearised distances at X0
        G = np.einsum("nij,nkj->nik", N, N) + mu * np.eye(len(supports))
        new = X0 - np.einsum("nij,ni->nj", N, np.linalg.solve(G, at0[..., None])[..., 0])
        step = float(np.abs(new - X).max())
        X = new
        if step < PROJECT_STOP_MM or np.abs(X - X0).max() > 3.0 * cap_mm:
            break
    return X


def _damping(
    X0: np.ndarray, supports: list[Support], cap_mm: float, near_mm: float
) -> tuple[float, ...]:
    """The damping for these points (module docstring), then every heavier one; empty when no
    damping keeps them within ``cap_mm``."""
    d, N = _distances(X0, supports)
    flat = float(np.linalg.eigvalsh(np.einsum("nij,nkj->nik", N, N))[:, 0].min())
    # mu leaves a misfit of about d mu / (mu + flat): start where that is near enough
    enough = near_mm * flat / max(float(np.abs(d).max()), near_mm)
    i = sum(mu > enough for mu in DAMPING[:-1]) if flat > TRANSVERSE else 0
    far: dict[int, float] = {}
    lighter = True
    while 0 <= i < len(DAMPING):
        X = _damped(X0, supports, DAMPING[i], cap_mm)
        if not np.all(np.isfinite(X)) or np.linalg.norm(X - X0, axis=1).max() > cap_mm:
            if far:
                break
            i, lighter = i - 1, False
            continue
        far[i] = float(np.abs(_distances(X, supports)[0]).max())
        if far[i] <= near_mm or not lighter:
            break
        i += 1
    if not far:
        return ()
    enough = max(near_mm, NEAR_GAIN * min(far.values()))
    return DAMPING[: min(i for i, f in far.items() if f <= enough) + 1][::-1]


def onto_supports(
    X0: np.ndarray, supports: list[Support], cap_mm: float, near_mm: float = NEAR_MM
) -> np.ndarray:
    """``X0`` moved to within ``near_mm`` of all ``supports`` where a move of at most ``cap_mm``
    allows it, else as close as it allows (module docstring). One damping for all points of the
    call."""
    X0 = np.asarray(X0, float).reshape(-1, 3)
    if not supports or not len(X0):
        return X0.copy()
    if len(supports) == 1:
        X = primitive_project(*supports[0], X0)
        if np.linalg.norm(X - X0, axis=1).max() <= cap_mm:
            return X
    mus = _damping(X0, supports, cap_mm, near_mm)
    return _damped(X0, supports, mus[0]) if mus else X0.copy()


def _to_supports(X: np.ndarray, faces: Iterable[int], analytic: Mapping[int, Support]):
    out = {}
    for k in faces:
        if k in analytic:
            Q = primitive_project(*analytic[k], X)
            out[k] = float(np.linalg.norm(X - Q, axis=1).max())
    return out


# -- distances between edges ---------------------------------------------------------------------


def graded(a: float, b: float, n: int, length: float, first_mm: float = 0.01) -> np.ndarray:
    """Parameters on ``[a, b]``: ``n`` uniform ones, and geometrically closer ones down to
    ``first_mm`` from each end, where the edges of a corner separate."""
    s = np.linspace(0.0, 1.0, n)
    lo = first_mm / max(length, 1e-9)
    if lo < s[1]:
        g = np.geomspace(lo, s[1], max(2, int(np.ceil(2 * np.log2(s[1] / lo)))))
        s = np.unique(np.r_[s, g, 1.0 - g])
    return a + (b - a) * s


def _to_polyline(P: np.ndarray, tree: cKDTree, Q: np.ndarray) -> np.ndarray:
    """Distance of points to the polyline ``Q`` (its two segments at the nearest sample)."""
    _, i = tree.query(P)
    best = np.full(len(P), np.inf)
    for s in (i - 1, i):
        ok = (s >= 0) & (s < len(Q) - 1)
        s = np.clip(s, 0, len(Q) - 2)
        A, B = Q[s], Q[s + 1] - Q[s]
        w = np.einsum("ij,ij->i", P - A, B) / np.maximum(np.einsum("ij,ij->i", B, B), 1e-300)
        d = np.linalg.norm(P - A - np.clip(w, 0.0, 1.0)[:, None] * B, axis=1)
        best = np.where(ok, np.minimum(best, d), best)
    return best


class Clearance:
    """Distance from an edge to the other edges it could be confused with: those of its faces and
    of its vertices, on the reference geometry. Next to a shared vertex only a cusp counts: edges
    that part at an angle are told apart by the angle."""

    __slots__ = ("_boxes", "_poly", "edges", "of_face", "of_vertex", "vertices")

    def __init__(self, edges: Mapping[int, EdgeInput], vertices: np.ndarray) -> None:
        self.edges, self.vertices = edges, vertices
        self.of_face: dict[int, list[int]] = {}
        self.of_vertex: dict[int, list[int]] = {}
        for e, x in edges.items():
            for k in set(x.faces):
                self.of_face.setdefault(k, []).append(e)
            for v in {x.v0, x.v1}:
                self.of_vertex.setdefault(v, []).append(e)
        self._poly: dict[int, tuple[cKDTree, np.ndarray]] = {}
        self._boxes: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def _polyline(self, e: int) -> tuple[cKDTree, np.ndarray]:
        if e not in self._poly:
            x = self.edges[e]
            Q = x.reference.evaluate(np.linspace(x.a, x.b, 65))
            length = float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum())
            Q = x.reference.evaluate(graded(x.a, x.b, N_POLYLINE, length, 1e-3))
            self._poly[e] = (cKDTree(Q), Q)
        return self._poly[e]

    def _box(self, e: int) -> tuple[np.ndarray, np.ndarray]:
        if e not in self._boxes:
            Q = self._polyline(e)[1]
            self._boxes[e] = Q.min(axis=0), Q.max(axis=0)
        return self._boxes[e]

    def lengths(self) -> dict[int, float]:
        """Length of every edge (reference)."""
        return {e: float(np.linalg.norm(np.diff(self._polyline(e)[1], axis=0), axis=1).sum())
                for e in self.edges}  # fmt: skip

    def neighbours(self, e: int) -> set[int]:
        x = self.edges[e]
        near = {q for k in set(x.faces) for q in self.of_face[k]}
        return (near | {q for v in (x.v0, x.v1) for q in self.of_vertex[v]}) - {e}

    def gap(self, e: int, t: np.ndarray, reach_mm: float = np.inf) -> np.ndarray:
        """Distances to the nearest such edge; one farther than ``reach_mm`` counts as infinite."""
        x = self.edges[e]
        P = x.reference.evaluate(t)
        out = np.full(len(P), np.inf)
        lo, hi = P.min(axis=0) - reach_mm, P.max(axis=0) + reach_mm
        for q in self.neighbours(e):
            y = self.edges[q]
            a, b = self._box(q)
            if np.any(a > hi) or np.any(b < lo):
                continue
            d = _to_polyline(P, *self._polyline(q))
            d = np.where(d <= reach_mm, d, np.inf)
            shared = {x.v0, x.v1} & {y.v0, y.v1}
            if shared:
                r = np.min([np.linalg.norm(P - self.vertices[v], axis=1) for v in shared], axis=0)
                d = np.where(d < CUSP_SLOPE * r, d, np.inf)
            out = np.minimum(out, d)
        return out

    def budget(self, e: int, t: np.ndarray, limit_mm: float) -> np.ndarray:
        """How far a face may stay from edge ``e`` at ``t`` (module docstring)."""
        return np.clip(
            CLEARANCE_SHARE * self.gap(e, t, limit_mm / CLEARANCE_SHARE), MIN_BUDGET_MM, limit_mm
        )


# -- the solved curves ---------------------------------------------------------------------------


def _linear_ends(X: np.ndarray, s: np.ndarray, p0: np.ndarray, p1: np.ndarray) -> np.ndarray:
    """``X`` plus the linear function of ``s`` in [0, 1] that puts its ends on ``p0``, ``p1``."""
    return X + (1.0 - s)[:, None] * (p0 - X[0]) + s[:, None] * (p1 - X[-1])


def interpolate(fun, a: float, b: float, length: float, tol_mm: float) -> tuple[Curve, float]:
    """Cubic B-spline through ``fun`` on ``[a, b]``, points added where the curve leaves the
    function between them by more than ``tol_mm``. Returns the curve and the largest deviation
    measured. Both ends are interpolated exactly."""
    t = graded(a, b, 17, length)
    Q = fun(t)
    while True:
        spline = make_interp_spline(t, Q, k=3)
        mid = 0.5 * (t[1:] + t[:-1])
        Qm = fun(mid)
        dev = np.linalg.norm(spline(mid) - Qm, axis=1)
        bad = dev > tol_mm
        if not bad.any() or len(t) >= MAX_CURVE_POINTS:
            break
        t = np.r_[t, mid[bad]]
        order = np.argsort(t)
        t, Q = t[order], np.vstack([Q, Qm[bad]])[order]
    poles = np.asarray(spline.c, float).copy()
    poles[0], poles[-1] = Q[0], Q[-1]
    return Curve(poles, np.ones(len(poles)), np.asarray(spline.t, float), 3), float(dev.max())


def _solve_edge(x: EdgeInput, X: np.ndarray, analytic, cap_mm: float, fit_tol_mm: float):
    ends = x.predicted.evaluate(np.array([x.a, x.b]))
    p0, p1 = X[x.v0], X[x.v1]
    supports = [analytic[k] for k in sorted(set(x.faces)) if k in analytic]
    span = x.b - x.a
    shift = max(np.linalg.norm(p0 - ends[0]), np.linalg.norm(p1 - ends[1]))
    if not supports and shift < 1e-12:
        return SolvedEdge(x.edge, x.faces, x.a, x.b, x.v0, x.v1, x.predicted, 0.0, 0.0, {})

    def carried(t: np.ndarray) -> np.ndarray:
        s = ((t - x.a) / span)[:, None]
        return x.predicted.evaluate(t) + (1 - s) * (p0 - ends[0]) + s * (p1 - ends[1])

    def solved(t: np.ndarray, mu: float) -> np.ndarray:
        E = np.r_[x.a, t, x.b]  # with the ends: the damped ends are put back on the vertices
        Y = _damped(carried(E), supports, mu)
        return _linear_ends(Y, (E - x.a) / span, p0, p1)[1:-1]

    T = np.linspace(x.a, x.b, 65)
    P = x.predicted.evaluate(T)
    length = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
    # one damping for the whole edge, from a uniform sampling; a heavier one where it jumps
    start = carried(np.linspace(x.a, x.b, 129))
    for mu in _damping(start, supports, cap_mm, NEAR_MM) if supports else ():
        curve, dev = interpolate(lambda t, mu=mu: solved(t, mu), x.a, x.b, length, fit_tol_mm)
        if dev <= fit_tol_mm:
            break
    else:
        curve, dev = interpolate(carried, x.a, x.b, length, fit_tol_mm)
    fine = curve.evaluate(np.linspace(x.a, x.b, 257))
    moved = np.linalg.norm(fine - x.predicted.evaluate(np.linspace(x.a, x.b, 257)), axis=1).max()
    return SolvedEdge(x.edge, x.faces, x.a, x.b, x.v0, x.v1, curve, float(moved), dev,
                      _to_supports(fine, sorted(set(x.faces)), analytic))  # fmt: skip


def build_skeleton(
    edges: Mapping[int, EdgeInput],
    predicted: np.ndarray,
    vertex_faces: Mapping[int, Iterable[int]],
    analytic: Mapping[int, Support],
    clearance: Clearance,
    *,
    budget_mm: float,
    cap_mm: float,
    fit_tol_mm: float,
    poles: Mapping[int, int] | None = None,
    only: Iterable[int] | None = None,
) -> Skeleton:
    """The authoritative skeleton of a predicted network (module docstring). ``predicted``: the
    predicted vertices; ``poles`` names those that are the pole or apex of an analytic face
    (vertex -> face): they take its exact point. ``only``: solve these edges and no others."""
    X0 = np.array(predicted, float)
    X = X0.copy()
    here = {v: sorted({k for k in faces if k in analytic}) for v, faces in vertex_faces.items()}

    def place(v: int, cap: float) -> np.ndarray:
        exact = pole_point(*analytic[poles[v]], X0[v]) if poles and v in poles else None
        return exact if exact is not None else onto_supports(
            X0[v][None], [analytic[k] for k in here[v]], cap)[0]  # fmt: skip

    for v, faces in here.items():
        if faces:
            X[v] = place(v, cap_mm)
    length = clearance.lengths()
    limit: dict[int, float] = {}
    for e, x in edges.items():
        apart = np.linalg.norm((X[x.v0] - X0[x.v0]) - (X[x.v1] - X0[x.v1]))
        if apart > FEATURE_SHARE * length[e]:
            for v in (x.v0, x.v1):
                limit[v] = min(limit.get(v, cap_mm), FEATURE_SHARE * length[e])
    for v, cap in limit.items():
        if here.get(v):
            X[v] = place(v, cap)
    moved = np.linalg.norm(X - X0, axis=1)
    gaps = [_to_supports(X[v][None], here.get(v, ()), analytic) for v in range(len(X))]
    solved = {e: _solve_edge(edges[e], X, analytic, cap_mm, fit_tol_mm)
              for e in (edges if only is None else only)}  # fmt: skip
    return Skeleton(X, moved, tuple(gaps), solved, clearance, budget_mm)


__all__ = [
    "Clearance",
    "EdgeInput",
    "Skeleton",
    "SolvedEdge",
    "Support",
    "build_skeleton",
    "graded",
    "interpolate",
    "onto_supports",
]
