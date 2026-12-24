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
``near`` of all supports is used: the least move that is accurate enough. That is ``EXACT_MM``
between surfaces that cross at an angle, where the exact intersection costs nothing (at the tip of
a narrow face two others pass within 2e-6 mm of each other, and a corner 5e-6 mm off one of them
lets them cross: SimJEB 192), and ``NEAR_SHARE`` of the budget at the point between those that
hardly do, at a vertex also of its corner budget (two planes that nearly are one missed a corner by
1.6e-5 mm where the edges beside it are 3e-6 mm apart: SimJEB 345). Without one, the ``mu`` that
comes closest within ``cap`` of the prediction is taken. A vertex that every ``mu`` moves farther
goes ``cap`` far on the way of the largest one: left where it is, it is needlessly far from its
faces, and that alone costs one its analytic form (SimJEB 345: eleven). The remaining distances are
reported (``SolvedEdge.discrepancy``): the caller decides whether that analytic face can stay. A
move that grows by more than ``JUMP`` along an edge goes to another branch of the intersection
there, and more damping is used (a rounded box whose edge stepped 0.03 mm sideways within 0.014 mm
of its length, to come from 0.0006 to 0.0003 mm).

*Small features.* The two ends of an edge move apart by at most ``FEATURE_SHARE`` of its length: a
move of 0.016 mm is within any tolerance and still distorts an edge of 0.08 mm (SimJEB 345). Where
they would, both ends move by at most half that share. An end held back for one edge moves against
the far ends of the others at that vertex, so the rule is applied until no edge asks for less.

The budgets are explained in ``surfnet.clearance``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np
from scipy.interpolate import make_interp_spline

from ..geometry.bcurve import Curve
from ..geometry.bspline import Patch, feet
from ..geometry.primitives import (
    pole_point,
    primitive_distance,
    primitive_normal,
    primitive_project,
)
from .clearance import (
    AT_CORNER_MM,
    CLEARANCE_SHARE,
    MIN_CORNER_MM,
    Clearance,
    EdgeInput,
    graded,
)

DAMPING = (1.0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8)  # tried in this order
TRANSVERSE = 1e-2  # least eigenvalue of N N^T (6 degrees between two): no jumps to fear
PROJECT_ITERS = 25
RESTLESS = 6  # steps after which they have to be half as long as the first (99 % rest within 4) ...
REST_MM = 1e-4  # ... unless they are shorter than this
PROJECT_STOP_MM = 1e-9
STOP_SHARE = 1e-3  # of ``near_mm``
BESIDE = 0.5  # of its distance: a point less than this above a spline surface lies past its end
EXACT_MM = 1e-9  # how close points are brought to analytic faces that cross at an angle; ...
NEAR_SHARE = 0.08  # ... to those that are nearly tangent this share of the budget, at least ...
NEAR_MM = 2e-5
NEAR_MAX_MM = 1e-3  # ... and at most this; a vertex the same share of its corner budget ...
NEAR_CORNER_MM = 1e-7  # ... and at least this
JUMP = 0.2  # mm of move per mm of an edge (11 degrees)
SLIGHT_MM = 0.005  # an end this close to its analytic faces: the whole edge may be as far from them
FADE_MM = 12.0  # the miss of an end, at most ``cap_mm``, turns an edge by less than half a degree
# then; within 5 mm it leaves kinks of 1.6 instead of 1.1 degrees beside it (SimJEB 518)
NEAR_GAIN = 1.2  # a move that comes less than this times closer is not worth more damping removed
WITHIN = 1.0 - 1e-9  # of the cap: rounding must not take a point past it
FEATURE_SHARE = 0.02  # of an edge: the largest relative move of its ends onto analytic faces
MAX_CURVE_POINTS = 257  # a smooth edge needs 20 to 110; more means that the function jumps
SHORTEST = 4.0  # tolerances: the shortest interval between two points of an interpolation


ALL, INNER = slice(None), slice(1, -1)


class PatchSupport:
    """A spline surface as a support of given points: their feet are looked for from the
    parameters ``uv``, and the next time from where they were found."""

    __slots__ = ("_first", "_seen", "patch", "uv")

    def __init__(self, patch: Patch, uv: np.ndarray) -> None:
        self.patch, self._first = patch, np.array(uv, float).reshape(-1, 2)
        self.restart()

    def restart(self) -> None:
        """Look from the first parameters again: the points went astray."""
        self.uv = self._first.copy()
        self._seen: tuple[np.ndarray, ...] | None = None  # the surface at the feet

    def _feet(self, X: np.ndarray, who):
        known = None if self._seen is None else tuple(a[who] for a in self._seen)
        uv, d, *seen = feet(self.patch, X, self.uv[who], 12, stop_mm=PROJECT_STOP_MM, known=known)
        self.uv[who] = uv
        if self._seen is None:
            self._seen = tuple(seen) if len(X) == len(self.uv) else None
        else:
            for a, b in zip(self._seen, seen, strict=True):
                a[who] = b
        return d, *seen

    def distance(self, X: np.ndarray, who=ALL) -> np.ndarray:
        """Of the points ``X``, or of those with the numbers ``who`` (in order)."""
        return self._feet(X, who)[0]

    def at(self, X: np.ndarray, who=ALL) -> tuple[np.ndarray, np.ndarray]:
        """Signed distances and normals; beyond the end of the surface the way back to it."""
        d, P, du, dv = self._feet(X, who)
        off = X - P
        n = np.nan_to_num(self.patch.normals_from(du, dv))
        along = np.einsum("ij,ij->i", off, n)
        beside = (d > PROJECT_STOP_MM) & (np.abs(along) < BESIDE * d)
        n[beside] = off[beside] / d[beside, None]
        return np.where(beside, d, along), n


Support = tuple[str, dict] | PatchSupport  # (kind, frame) of an analytic face, or a spline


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
    # per end of an edge (0, 1) at a tip: the edges beside it there, with their distances from it
    # (second array) at distances from the vertex (first)
    tips: Mapping[tuple[int, int], tuple[tuple[int, np.ndarray, np.ndarray], ...]] = field(
        default_factory=dict)  # fmt: skip

    def points(self, e: int, t: np.ndarray) -> np.ndarray:
        return self.edges[e].curve.evaluate(np.asarray(t, float))

    def budget(self, e: int, t: np.ndarray) -> np.ndarray:
        """Largest distance a face may keep from edge ``e`` at ``t`` (mm)."""
        return self.clearance.budget(e, np.asarray(t, float), self.budget_mm)

    def corner_budget(self, e: int, t: np.ndarray) -> np.ndarray:
        """``Clearance.corner_budget``, at a tip for the solved edges: those of the reference can
        lie farther apart there than the faces do (SimJEB 345, V160: edges stored 2e-5 mm beside
        their faces, which touch: 3e-5 mm apart at 0.008 mm from the corner, the faces 2e-6)."""
        t = np.asarray(t, float)
        eps = self.clearance.corner_budget(e, t, self.budget_mm)
        for end in (0, 1):
            for _, s, width in self.tips.get((e, end), ()):
                at, run = self.clearance.along(e)
                r = np.interp(t, at, run)
                r = np.maximum(run[-1] - r if end else r, AT_CORNER_MM)
                w = np.where(r <= s[-1], np.interp(r, s, width), np.inf)
                eps = np.minimum(eps, np.maximum(CLEARANCE_SHARE * w, MIN_CORNER_MM))
        return eps

    def discrepancy(self) -> dict[int, float]:
        """Per analytic face: the largest distance of its solved edges and vertices to it."""
        out: dict[int, float] = {}
        for d in (*(s.discrepancy for s in self.edges.values()), *self.vertex_discrepancy):
            for k, v in d.items():
                out[k] = max(out.get(k, 0.0), v)
        return out


# -- points on several supports ------------------------------------------------------------------


def _distances(X: np.ndarray, supports: list[Support], who=ALL) -> tuple[np.ndarray, np.ndarray]:
    """Signed distances ``(n, m)`` and unit normals ``(n, m, 3)`` of ``m`` supports at ``X``, the
    points with the numbers ``who``."""
    at = [s.at(X, who) if isinstance(s, PatchSupport)
          else (primitive_distance(*s, X), primitive_normal(*s, X)) for s in supports]  # fmt: skip
    return np.stack([d for d, _ in at], axis=1), np.stack([n for _, n in at], axis=1)


class _RestlessError(Exception):
    """A point that goes to and fro."""


def _damped(
    X0: np.ndarray,
    supports: list[Support],
    mu: float,
    cap_mm: float = np.inf,
    stop_mm: float = PROJECT_STOP_MM,
    start: np.ndarray | None = None,
    judged: slice = ALL,
) -> np.ndarray:
    """The regularised step (module docstring) from ``start``, each point until it rests; given up
    where one goes far beyond the cap. A point whose steps have not become half as long in
    ``RESTLESS`` of them, a quarter in twice as many, will not rest: ``_RestlessError`` where it is
    one of those ``judged``."""
    X, live = (X0 if start is None else start).copy(), np.arange(len(X0))
    must = np.zeros(len(X0), bool)
    must[judged] = True
    first = step = np.zeros(len(X0))
    for i in range(PROJECT_ITERS):
        d, N = _distances(X[live], supports, live)
        at0 = d + np.einsum("nij,nj->ni", N, X0[live] - X[live])  # the linearised distances at X0
        G = np.einsum("nij,nkj->nik", N, N) + mu * np.eye(len(supports))
        new = X0[live] - np.einsum("nij,ni->nj", N, np.linalg.solve(G, at0[..., None])[..., 0])
        step = np.abs(new - X[live]).max(axis=1)
        first = first if i else step
        X[live] = new
        on = step >= stop_mm
        if (i + 1) % RESTLESS == 0:
            wild = (step > REST_MM) & (step > 0.5 ** ((i + 1) // RESTLESS) * first[live])
            if (wild & must[live]).any():
                raise _RestlessError
            on &= ~wild
        live, step = live[on], step[on]
        if not len(live) or np.abs(X - X0).max() > 3.0 * cap_mm:
            return X
    if ((step > REST_MM) & must[live]).any():
        raise _RestlessError
    return X


def _look_again(supports: list[Support]) -> None:
    """The points of these supports start from ``X0`` once more."""
    for s in supports:
        if isinstance(s, PatchSupport):
            s.restart()


def _stop(exact_mm: float) -> float:
    """The last step of an iteration that has to come within ``exact_mm``."""
    return max(PROJECT_STOP_MM, STOP_SHARE * exact_mm)


def _damping(
    X0: np.ndarray,
    supports: list[Support],
    cap_mm: float,
    near_mm: np.ndarray,
    exact_mm: float,
    origin: np.ndarray,
    judged: slice = ALL,
) -> tuple[float, ...]:
    """The damping for these points (module docstring), then every heavier one; empty when no
    damping keeps them within ``cap_mm`` of ``origin``. ``near_mm``: how close they have to come
    where supports are nearly tangent, ``exact_mm`` where none are."""
    d, N = _distances(X0, supports)
    flat = float(np.linalg.eigvalsh(np.einsum("nij,nkj->nik", N, N))[:, 0].min())
    if flat > TRANSVERSE:
        near_mm = np.full(len(X0), exact_mm)
    # mu leaves a misfit of about d mu / (mu + flat): start where that is near enough
    enough = flat / max(float((np.abs(d).max(axis=1) / near_mm).max()), 1.0)
    i = sum(mu > enough for mu in DAMPING[:-1]) if flat > TRANSVERSE else 0
    far: dict[int, float] = {}
    lighter, X = True, X0
    while 0 <= i < len(DAMPING):
        try:
            X = _damped(X0, supports, DAMPING[i], cap_mm, _stop(exact_mm), X, judged)
            fine = np.isfinite(X).all() and np.linalg.norm(X - origin, axis=1).max() <= cap_mm
        except _RestlessError:
            fine = False
        if not fine:
            if far:
                break
            i, lighter, X = i - 1, False, X0
            _look_again(supports)
            continue
        far[i] = float((np.abs(_distances(X, supports)[0]).max(axis=1) / near_mm).max())
        if far[i] <= 1.0 or not lighter:
            break
        i += 1
    if not far:
        return ()
    enough = max(1.0, NEAR_GAIN * min(far.values()))
    return DAMPING[: min(i for i, f in far.items() if f <= enough) + 1][::-1]


def _towards(X0: np.ndarray, X: np.ndarray, cap_mm: float) -> np.ndarray:
    """From ``X0`` to ``X``, every point at most ``cap_mm`` far."""
    far = np.linalg.norm(X - X0, axis=1)
    k = far > cap_mm
    X[k] = X0[k] + (X - X0)[k] * (WITHIN * cap_mm / far[k])[:, None]
    return X


def onto_supports(
    X0: np.ndarray,
    supports: list[Support],
    cap_mm: float,
    near_mm: float = NEAR_MM,
    exact_mm: float = EXACT_MM,
) -> np.ndarray:
    """``X0`` moved to within ``exact_mm`` of all ``supports`` (``near_mm`` where these are nearly
    tangent) where a move of at most ``cap_mm`` allows it, else as close as it allows (module
    docstring). One damping for all points of the call."""
    X0 = np.asarray(X0, float).reshape(-1, 3)
    if not supports or not len(X0):
        return X0.copy()
    if len(supports) == 1 and not isinstance(supports[0], PatchSupport):
        return _towards(X0, primitive_project(*supports[0], X0), cap_mm)
    for mu in _damping(X0, supports, cap_mm, np.full(len(X0), near_mm), exact_mm, X0):
        with suppress(_RestlessError):
            return _damped(X0, supports, mu, stop_mm=_stop(exact_mm))
    _look_again(supports)
    with suppress(_RestlessError):
        return _towards(X0, _damped(X0, supports, DAMPING[0]), cap_mm)
    return X0.copy()


def _to_supports(X: np.ndarray, faces: Iterable[int], analytic: Mapping[int, Support]):
    out = {}
    for k in faces:
        if k in analytic:
            Q = primitive_project(*analytic[k], X)
            out[k] = float(np.linalg.norm(X - Q, axis=1).max())
    return out


# -- the solved curves ---------------------------------------------------------------------------


def _faded(miss: np.ndarray, x: np.ndarray, length: float) -> np.ndarray:
    """What an end misses its supports by, at the shares ``x`` of the edge from there: less and
    less over the whole edge, or within ``FADE_MM`` where it is more than ``SLIGHT_MM``."""
    if np.linalg.norm(miss) <= SLIGHT_MM:
        return (1.0 - x)[:, None] * miss
    x = np.minimum(x * max(length / FADE_MM, 1.0), 1.0)
    return ((1.0 - x) ** 2 * (1.0 + 2.0 * x))[:, None] * miss


def _apart(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    return np.linalg.norm(P - Q, axis=1)


def interpolate(
    fun, a: float, b: float, length: float, tol_mm: float, apart=_apart, over_jumps: bool = False
) -> tuple[Curve, float]:
    """Cubic B-spline through ``fun`` on ``[a, b]``, points added where the curve leaves the
    function between them by more than ``tol_mm`` (``apart``: the distance of two values of the
    function). Returns the curve and the largest deviation measured. Both ends are interpolated
    exactly. A function that changes by the tolerance within as short a length jumps: no more
    points are added. With ``over_jumps`` there are none added there, and up to four times as many
    elsewhere: an edge can change its speed at each of its knots."""
    t = graded(a, b, 17, length)
    mid = 0.5 * (t[1:] + t[:-1])
    Q, Qm = fun(t), fun(mid)
    while True:
        spline = make_interp_spline(t, Q, k=3)
        dev = apart(spline(mid), Qm)
        k = np.flatnonzero(~(dev <= tol_mm))
        short = np.diff(t)[k] * length <= SHORTEST * tol_mm * (b - a)
        if over_jumps:
            k = k[~short]
        full = len(t) >= MAX_CURVE_POINTS * (4 if over_jumps else 1)
        if not len(k) or (short.any() and not over_jumps) or full:
            break
        left, right = 0.5 * (t[k] + mid[k]), 0.5 * (mid[k] + t[k + 1])
        new = fun(np.r_[left, right])
        t, Q = np.insert(t, k + 1, mid[k]), np.insert(Q, k + 1, Qm[k], axis=0)
        mid[k], Qm[k] = left, new[: len(k)]
        mid, Qm = np.insert(mid, k + 1, right), np.insert(Qm, k + 1, new[len(k) :], axis=0)
    poles = np.asarray(spline.c, float).copy()
    poles[0], poles[-1] = Q[0], Q[-1]
    return Curve(poles, np.ones(len(poles)), np.asarray(spline.t, float), 3), float(dev.max())


def least_move(
    c: Curve,
    a: float,
    b: float,
    ends: tuple[np.ndarray, np.ndarray],
    supports: Callable[[np.ndarray], list[Support]],
    near_mm: Callable[[np.ndarray], np.ndarray],
    cap_mm: float,
    fit_tol_mm: float,
    exact_mm: float = EXACT_MM,
    n: int = 129,
    limit_mm: float = np.inf,
) -> tuple[Curve, float]:
    """``c`` on ``[a, b]`` with its ends put on ``ends`` and its points moved as little as brings
    them within ``exact_mm`` of the ``supports`` (``near_mm`` where these are nearly tangent; both
    functions of the parameters), and how far the interpolant is from the points. One damping for
    the whole edge, chosen at ``n`` uniform parameters, a heavier one where it jumps (module
    docstring), where the edge with its ends ends up farther than ``limit_mm`` from ``c``, or where
    a point does not come to rest: with too little damping two surfaces that pass each other
    without meeting send it to and fro. A vertex may lie beside the supports; what an end misses it
    by fades out near that end (``_faded``), and the rest of the edge stays on them."""
    (p0, p1), at = ends, c.evaluate(np.array([a, b]))
    span = b - a
    P = c.evaluate(np.linspace(a, b, 65))
    length = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())

    def carried(t: np.ndarray) -> np.ndarray:
        s = ((t - a) / span)[:, None]
        return c.evaluate(t) + (1 - s) * (p0 - at[0]) + s * (p1 - at[1])

    def solved(t: np.ndarray, mu: float) -> np.ndarray:
        E = np.r_[a, t, b]  # with the ends: the damped ends are put back on the vertices
        Y = _damped(carried(E), supports(E), mu, stop_mm=_stop(exact_mm), judged=INNER)
        s = (E - a) / span
        return (Y + _faded(p0 - Y[0], s, length) + _faded(p1 - Y[-1], 1.0 - s, length))[1:-1]

    T = np.linspace(a, b, n)
    on, shift = supports(T), ((p1 - at[1]) - (p0 - at[0])) / span
    for mu in _damping(carried(T), on, cap_mm, near_mm(T), exact_mm, c.evaluate(T),
                       INNER) if on else ():  # fmt: skip
        try:
            curve, dev = interpolate(lambda t, mu=mu: solved(t, mu), a, b, length, fit_tol_mm)
        except _RestlessError:
            continue
        if dev <= fit_tol_mm:
            t = np.unique(curve.knots)
            t = np.r_[t, 0.5 * (t[1:] + t[:-1])]
            along = c.derivative(t) + shift
            grows = np.linalg.norm(curve.derivative(t) - along, axis=1)
            speed = np.maximum(np.linalg.norm(along, axis=1), 0.01 * length / span)
            here = c.evaluate(t)
            limit = np.maximum(limit_mm, _apart(carried(t), here)) / WITHIN
            if np.all(grows <= JUMP * speed) and np.all(_apart(curve.evaluate(t), here) <= limit):
                return curve, dev
    return interpolate(carried, a, b, length, fit_tol_mm)


def _solve_edge(x: EdgeInput, X: np.ndarray, analytic, near, cap_mm: float, fit_tol_mm: float):
    p0, p1 = X[x.v0], X[x.v1]
    supports = [analytic[k] for k in sorted(set(x.faces)) if k in analytic]
    if not supports:
        at = x.predicted.evaluate(np.array([x.a, x.b]))
        if max(np.linalg.norm(p0 - at[0]), np.linalg.norm(p1 - at[1])) < 1e-12:
            return SolvedEdge(x.edge, x.faces, x.a, x.b, x.v0, x.v1, x.predicted, 0.0, 0.0, {})
    curve, dev = least_move(x.predicted, x.a, x.b, (p0, p1), lambda t: supports, near, cap_mm,
                            fit_tol_mm, limit_mm=cap_mm)  # fmt: skip
    fine = curve.evaluate(np.linspace(x.a, x.b, 257))
    moved = np.linalg.norm(fine - x.predicted.evaluate(np.linspace(x.a, x.b, 257)), axis=1).max()
    return SolvedEdge(x.edge, x.faces, x.a, x.b, x.v0, x.v1, curve, float(moved), dev,
                      _to_supports(fine, sorted(set(x.faces)), analytic))  # fmt: skip


def place_vertices(
    X0: np.ndarray,
    place: Callable[[int, float], np.ndarray],
    cap_mm: Mapping[int, float],
    edges: Iterable[tuple[int, int, float]],
) -> np.ndarray:
    """``X0`` with ``place(v, cap)`` for the vertices of ``cap_mm``. The ends of an edge (two
    vertices and a length) move apart by at most ``FEATURE_SHARE`` of its length (module
    docstring)."""
    X, limit, edges = X0.copy(), dict(cap_mm), tuple(edges)
    for v, cap in limit.items():
        X[v] = place(v, cap)
    while True:  # every limit is the share of one of the edges and only gets smaller
        less: dict[int, float] = {}
        for v0, v1, length in edges:
            share = FEATURE_SHARE * length
            if np.linalg.norm((X[v0] - X0[v0]) - (X[v1] - X0[v1])) > share:
                for v in (v0, v1):
                    if share / 2 < min(limit.get(v, 0.0), less.get(v, np.inf)):
                        less[v] = share / 2
        if not less:
            return X
        limit |= less
        for v, cap in less.items():
            X[v] = place(v, cap)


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
    known: dict[tuple, tuple] | None = None,
) -> Skeleton:
    """The authoritative skeleton of a predicted network (module docstring). ``predicted``: the
    predicted vertices; ``poles`` names those that are the pole or apex of an analytic face
    (vertex -> face): they take its exact point. ``only``: solve these edges and no others.
    ``known``: what the last call for the same prediction found. A vertex or an edge whose analytic
    faces and ends are still the same, to the last bit, is not solved again."""
    X0 = np.array(predicted, float)
    here = {v: sorted({k for k in faces if k in analytic}) for v, faces in vertex_faces.items()}
    known = {} if known is None else known
    faces_as = {k: b"".join(np.asarray(f[key], float).tobytes() for key in sorted(f))
                for k, (_, f) in analytic.items()}  # fmt: skip

    def once(what: tuple, given: tuple, faces: Iterable[int], solve: Callable[[], Any]) -> Any:
        key = *given, *((k, faces_as[k]) for k in sorted(set(faces)) if k in analytic)
        if what not in known or known[what][0] != key:
            known[what] = key, solve()
        return known[what][1]

    def near(e: int, t: np.ndarray) -> np.ndarray:
        return np.clip(NEAR_SHARE * clearance.budget(e, t, budget_mm), NEAR_MM, NEAR_MAX_MM)

    near_at: dict[int, float] = {}
    for e, x in edges.items():
        if here.get(x.v0) or here.get(x.v1):
            t = np.array([x.a, x.b])
            corner = NEAR_SHARE * clearance.corner_budget(e, t, budget_mm)
            mm = np.minimum(near(e, t), np.maximum(corner, NEAR_CORNER_MM))
            for v, close in zip((x.v0, x.v1), mm.tolist(), strict=True):
                near_at[v] = min(close, near_at.get(v, NEAR_MAX_MM))

    def placed(v: int, cap: float) -> np.ndarray:
        exact = pole_point(*analytic[poles[v]], X0[v]) if poles and v in poles else None
        return exact if exact is not None else onto_supports(
            X0[v][None], [analytic[k] for k in here[v]], cap, near_at.get(v, NEAR_MM),
            )[0]  # fmt: skip

    def place(v: int, cap: float) -> np.ndarray:
        return once(("vertex", v, cap), (), here[v], lambda: placed(v, cap))

    length = clearance.lengths()
    X = place_vertices(X0, place, {v: cap_mm for v, faces in here.items() if faces},
                       ((x.v0, x.v1, length[e]) for e, x in edges.items()))  # fmt: skip
    moved = np.linalg.norm(X - X0, axis=1)
    gaps = [_to_supports(X[v][None], here.get(v, ()), analytic) for v in range(len(X))]
    solved = {}
    for e in edges if only is None else only:
        x = edges[e]
        solved[e] = once(("edge", e), (X[x.v0].tobytes(), X[x.v1].tobytes()), x.faces,
                         partial(_solve_edge, x, X, analytic, partial(near, e), cap_mm,
                                 fit_tol_mm))  # fmt: skip
    return Skeleton(X, moved, tuple(gaps), solved, clearance, budget_mm)


__all__ = [
    "Clearance",
    "EdgeInput",
    "PatchSupport",
    "Skeleton",
    "SolvedEdge",
    "Support",
    "build_skeleton",
    "graded",
    "interpolate",
    "least_move",
    "onto_supports",
    "place_vertices",
]
