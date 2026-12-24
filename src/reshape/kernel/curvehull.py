"""Edges and pcurves as rational Bezier pieces, and polylines with a proven distance (S4, 1.4).

A rational Bezier piece with positive weights lies in the hull of its control points, so a
statement that holds for the control points holds for the curve; nothing is sampled. The
pieces come from the poles of the B-spline curve by convex combinations (``bezier_pieces``), up to
rounding; what is no B-spline is converted by OpenCascade, exactly.

``chords`` halves the pieces until the control points of each lie within a tolerance of its
chord: the distance from a chord is convex, so the whole piece does. Until 1.4 edges were
sampled by ``GCPnts_QuasiUniformDeflection``, whose deflection is an estimate: of 120 edges of a
morphed bracket, 16 lay farther from the polyline than asked, the worst 16 times (0.08 mm), and
contacts were attributed to a boundary that was not there (report 37).

All curves of a face go through ``chords`` together, and only pieces that are still too far from
their chords go into the next round: a plate of SimJEB 394 has 1678 edges, most of them of one
or two pieces.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.Geom import Geom_BSplineCurve, Geom_TrimmedCurve
from OCC.Core.Geom2d import Geom2d_BSplineCurve, Geom2d_TrimmedCurve
from OCC.Core.Geom2dConvert import geom2dconvert
from OCC.Core.GeomConvert import geomconvert

from ..core.errors import KernelError
from ..geometry.bernstein import restricted
from . import splines
from .guard import occ_guard
from .shapes import ShapeHandle

MAX_CHORDS = 20_000  # per curve: a tolerance that needs more is not reached (the sag tells)
EVEN = ("Line", "BSplineCurve", "BezierCurve", "Parabola")  # the parameter of a piece is linear
ROUND = ("Circle", "Ellipse")  # ... and here an angle, which a rational piece does not halve
HYPERBOLIC = ("Hyperbola",)  # ... nor this one (where a plane cuts a cone)
SLIVER_REL = 1e-13  # a part of a curve shorter than this, of its range, is rounding


class Line(NamedTuple):
    """A polyline along a curve."""

    points: np.ndarray  # (n + 1, dim)
    sag: np.ndarray  # (n,) a bound of the curve's distance from each chord
    place: np.ndarray  # (n + 1,) of the points: the number of the curve's piece and how far in it
    nets: np.ndarray  # (n, degree + 1, dim + 1) the parts of the curve between the points


class EdgeLine(NamedTuple):
    """A polyline along an edge."""

    points: np.ndarray  # (n + 1, 3)
    params: np.ndarray  # (n + 1,) the edge's own parameter there (nan: not known)
    sag: float  # the edge lies within it of the polyline
    legs: np.ndarray  # (n, d, 3) the way from one place of a chord's part of the edge to a later
    # one is a sum of these with weights that are not negative (``edge_polyline``)


def spline(bs, dim: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Homogeneous poles ``(n, dim + 1)`` (``w x, ..., w``), knots (each as often as it counts) and
    degree."""
    P = np.ones((bs.NbPoles(), dim + 1))
    P[:, :dim] = splines.poles(bs)
    if bs.IsRational():
        P *= splines.weights(bs)[:, None]
    return P, splines.knots(bs), bs.Degree()


def bezier_pieces(curves: list[tuple[np.ndarray, np.ndarray, int]]) -> list[np.ndarray | None]:
    """The pieces of B-spline curves (``spline``) between their distinct knots as rational Bezier
    curves: homogeneous control points ``(m, degree + 1, dim + 1)``. Control point ``j`` of the
    piece over ``[a, b]`` is the blossom of the curve at ``degree - j`` times ``a`` and ``j`` times
    ``b``: de Boor's scheme with these arguments, all of it convex combinations. ``None``: a
    periodic curve, or one with a control point whose weight is not positive."""
    out: list = [None] * len(curves)
    for p in {c[2] for c in curves}:  # curves of one degree at once
        group = [i for i, (P, t, q) in enumerate(curves) if q == p and len(t) == len(P) + p + 1]
        if not group:
            continue
        P, t = (np.concatenate([curves[i][c] for i in group]) for c in (0, 1))
        s, at, n_p, n_t = [], [0], 0, 0
        for i in group:  # its knot spans among the knots of all, and its poles among theirs
            n = len(curves[i][0])
            k = p + np.flatnonzero(np.diff(curves[i][1][p : n + 1]) > 0.0)
            s.append(np.stack([k + n_t, k + n_p], 1))
            at.append(at[-1] + len(k))
            n_p, n_t = n_p + n, n_t + n + p + 1
        s, q = np.concatenate(s).T
        a, b, j = t[s, None], t[s + 1, None], np.arange(p + 1)
        D = np.repeat(P[q[:, None] - p + j][:, None], p + 1, axis=1)
        for r in range(1, p + 1):
            i = s[:, None] - p + np.arange(r, p + 1)
            lo, hi = t[i][:, None], t[i + p + 1 - r][:, None]
            f = ((np.where(j <= p - r, a, b)[:, :, None] - lo) / (hi - lo))[..., None]
            D = (1.0 - f) * D[:, :, :-1] + f * D[:, :, 1:]
        for i, x, y in zip(group, at, at[1:], strict=False):
            Q = D[x:y, :, 0].copy()
            Q[1:, 0] = Q[:-1, -1]
            out[i] = Q if len(Q) and (Q[..., -1] > 0.0).all() else None
    return out


def pieces_over(form, f: float, last: float, periodic: bool, near: float = SLIVER_REL, most=np.inf
                ) -> tuple[np.ndarray, np.ndarray] | None:  # fmt: skip
    """The Bezier pieces ``(m, degree + 1, d)`` of a B-spline (poles ``(n, d)`` with positive
    weights in the last column, knots, degree) between two parameters, one after the other, and
    the ``(m, 2)`` ends of each. A range may go on across the end of a period, or past the end of
    a spline that has none (with the polynomials of its last span, as the kernel evaluates it).
    ``None``: it has no pieces, or more than ``most``.

    ``Segment`` of OpenCascade is not asked. Where a range misses the ends of a period by rounding,
    it returns poles that it never wrote: the rims of two holes were up to 45 mm off, and the
    outlines of their faces did not close (ABC 1349, report 39); so were tubes, by 34 mm (1353)."""
    P, t, p = form
    s = np.unique(t[p : len(P) + 1])
    ways = [(f, last, 0.0)]
    if periodic:
        ways = splines.over_periods(f, last, s[0], s[-1], True, near)
    spans = [np.flatnonzero((s[1:] > a) & (s[:-1] < b)) for a, b, _ in ways]
    if not all(len(k) for k in spans) or not ways or not last > f:
        raise ValueError("no part of the spline lies between these parameters")
    if sum(map(len, spans)) > most:
        return None
    (Q,) = bezier_pieces([form])
    if Q is None:
        return None
    parts, ends = [], []
    for k, (a, b, shift) in zip(spans, ways, strict=True):
        lo, hi, w = np.r_[a, s[k[1:]]], np.r_[s[k[1:]], b], s[k + 1] - s[k]
        part = restricted(Q[k][:, :, None], 1, (lo - s[k]) / w, (hi - s[k]) / w)[:, :, 0]
        parts.append(part)
        ends.append(np.stack([lo, hi], axis=1) + shift)
    return np.concatenate(parts), np.concatenate(ends)


def spline_part(bs, dim: int, f: float, last: float) -> tuple[np.ndarray, np.ndarray, int]:
    """A B-spline curve of the kernel between two parameters as one of its own (``spline``): its
    Bezier pieces there (``pieces_over``), one after the other."""
    ends, periodic = (bs.FirstParameter(), bs.LastParameter()), bs.IsPeriodic()
    if periodic:
        bs = type(bs).DownCast(bs.Copy())
        bs.SetNotPeriodic()
    form = spline(bs, dim)
    if ends == (f, last) and not periodic:
        return form
    if (got := pieces_over(form, f, last, periodic)) is None:
        return form  # which has no pieces either
    (Q, ends), p = got, form[2]
    t = np.r_[ends[:, 0], last]
    return np.vstack([Q[0], Q[1:, 1:].reshape(-1, dim + 1)]), np.r_[t[0], np.repeat(t, p), t[-1]], p


def _edge_curve(handle: ShapeHandle, e: int):
    """The 3D curve of edge ``e`` (its location applied) and its form as a B-spline curve."""
    with occ_guard("edge_pieces"):
        c, f, last = BRep_Tool.Curve(handle.index.edge(handle.index.edges[e]))
        own = splines.untrimmed(c)
        if own.IsKind("Geom_BSplineCurve"):
            return c, (f, last), spline_part(Geom_BSplineCurve.DownCast(own), 3, f, last)
        bs = geomconvert.CurveToBSplineCurve(Geom_TrimmedCurve(c, f, last))
        return c, (f, last), spline(bs, 3)


def edge_pieces(handle: ShapeHandle, e: int) -> np.ndarray:
    """The 3D curve of edge ``e``, piece by piece."""
    P = bezier_pieces([_edge_curve(handle, e)[2]])[0]
    if P is None:
        raise ValueError("a curve with a weight that is not positive")
    return P


def parameters(curve, ends: tuple[float, float], form, place: np.ndarray) -> np.ndarray:
    """The own parameters of ``curve`` between ``ends`` at the places (``Line``) on its pieces, of
    its ``form`` as a B-spline curve. Linear in each piece, but for the rational ones of a circle
    or an ellipse: the point of the arc of opening ``2 h`` at ``t`` is at the angle ``2 atan(t sin h
    / (1 - t + t cos h))``; on a hyperbola the same with tanh, sinh and cosh. Not known (nan) for
    other curves."""
    P, t, p = form
    spans = np.unique(t[p : len(P) + 1])
    kind = _kind(curve)
    if kind == "BezierCurve":  # the form of a part of one begins at 0 and ends at 1 again
        spans = ends[0] + (spans - spans[0]) * (ends[1] - ends[0]) / (spans[-1] - spans[0])
    if kind in ROUND:  # the kernel puts the beginning of a trimmed one into the first turn
        spans = spans + 2.0 * np.pi * round((ends[0] - spans[0]) / (2.0 * np.pi))
    near = 1e-9 * max(ends[1] - ends[0], 1e-300)
    known = kind in EVEN + ROUND + HYPERBOLIC
    if not known or max(abs(spans[0] - ends[0]), abs(spans[-1] - ends[1])) > near:
        return np.full(len(place), np.nan)
    k = np.minimum(place.astype(int), len(spans) - 2)
    f, a, w = place - k, spans[k], spans[k + 1] - spans[k]
    if kind in ROUND:
        return a + 2.0 * np.arctan2(f * np.sin(0.5 * w), 1.0 - f + f * np.cos(0.5 * w))
    if kind in HYPERBOLIC:
        return a + 2.0 * np.arctanh(f * np.sinh(0.5 * w) / (1.0 - f + f * np.cosh(0.5 * w)))
    return a + f * w


def _kind(curve) -> str:
    """The name of a curve's type, without the trimming around it."""
    return splines.untrimmed(curve).DynamicType().Name().partition("_")[2]


def pcurve_spline(c2d, f: float, last: float) -> tuple[np.ndarray, np.ndarray, int]:
    """A pcurve between two parameters as a B-spline curve (``spline``)."""
    c2d = splines.untrimmed(c2d)
    if c2d.IsKind("Geom2d_Line"):
        ends = np.array([[*c2d.Value(x).Coord(), 1.0] for x in (f, last)])
        return ends, np.array([f, f, last, last]), 1
    if c2d.IsKind("Geom2d_BSplineCurve"):
        return spline_part(Geom2d_BSplineCurve.DownCast(c2d), 2, f, last)
    return spline(geom2dconvert.CurveToBSplineCurve(Geom2d_TrimmedCurve(c2d, f, last)), 2)


def chords(curves: list[np.ndarray], tol: np.ndarray, opens: float = 0.0,
           least: float = 0.0) -> list[tuple[np.ndarray, np.ndarray]]:  # fmt: skip
    """The points and the ``sag`` of ``lines``."""
    return [line[:2] for line in lines(curves, tol, opens, least)]


def lines(curves: list[np.ndarray], tol: np.ndarray, opens: float = 0.0,
          least: float = 0.0) -> list[Line]:  # fmt: skip
    """Per curve (its Bezier pieces, one after the other) a polyline. ``tol``: the distance asked
    for, per coordinate. With ``opens`` it is less near the ends of the curve: ``opens`` times the
    square of the distance from the nearer one, which counts as ``least`` at least (all in units
    of ``tol``)."""
    out: list = [None] * len(curves)
    for d in {P.shape[1] for P in curves}:  # curves of one degree at once
        group = [i for i, P in enumerate(curves) if P.shape[1] == d]
        P = np.concatenate([curves[i] for i in group])
        count = np.array([len(curves[i]) for i in group])
        of = np.repeat(np.arange(len(group)), count)
        # the place of each piece on its curve: whole numbers, then halves of them
        at, width = np.concatenate([np.arange(float(n)) for n in count]), np.ones(len(P))
        ends = np.array([[curves[i][0, 0], curves[i][-1, -1]] for i in group])
        ends = ends[..., :-1] / ends[..., -1:]
        done: list[tuple] = []
        while len(P):
            X = P[..., :-1] / P[..., -1:]
            Y, most = X / tol, 1.0
            if opens > 0.0:
                r2 = ((Y[:, None] - (ends / tol)[of][:, :, None]) ** 2).sum(3).min((1, 2))
                most = np.minimum(1.0, opens * np.maximum(r2, least**2))
            far = _from_chord(Y) > most
            count = count + (more := np.bincount(of[far], minlength=len(group)))
            far &= (count <= MAX_CHORDS)[of]
            count = np.where(count <= MAX_CHORDS, count, count - more)
            done.append((of[~far], at[~far], X[~far, 0], _from_chord(X[~far]), P[~far]))
            cur, left, right = P[far], [P[far][:, 0]], [P[far][:, -1]]
            while cur.shape[1] > 1:
                cur = 0.5 * (cur[:, :-1] + cur[:, 1:])
                left.append(cur[:, 0])
                right.append(cur[:, -1])
            P = np.concatenate([np.stack(left, 1), np.stack(right[::-1], 1)])
            width = np.tile(0.5 * width[far], 2)
            at = np.tile(at[far], 2)
            at[len(at) // 2 :] += width[len(at) // 2 :]
            of = np.tile(of[far], 2)
        of, at, X, sag, nets = (np.concatenate(x) for x in zip(*done, strict=True))
        order = np.lexsort((at, of))
        cut = np.searchsorted(of[order], np.arange(len(group) + 1))
        for n, i in enumerate(group):
            k = order[cut[n] : cut[n + 1]]
            out[i] = Line(np.vstack([X[k], ends[n, 1:]]), sag[k], np.r_[at[k], len(curves[i])],
                          nets[k])  # fmt: skip
    return out


def _from_chord(X: np.ndarray) -> np.ndarray:
    """Per piece ``(n, d + 1, dim)``: the largest distance of its points from its chord."""
    a, d = X[:, 0], X[:, -1] - X[:, 0]
    L2 = np.einsum("nj,nj->n", d, d)
    r = X - a[:, None]
    s = np.clip(np.einsum("nkj,nj->nk", r, d) / np.where(L2 > 0.0, L2, 1.0)[:, None], 0.0, 1.0)
    return np.linalg.norm(r - s[..., None] * d[:, None], axis=2).max(1)


def edge_polyline(handle: ShapeHandle, e: int, sag: float) -> EdgeLine:
    """A polyline along edge ``e``, off it by ``sag`` at most, or by what ``MAX_CHORDS`` allow.

    ``legs``: those of the control polygons. The derivative of a rational piece with positive
    weights is the sum of ``w_i w_j (b_i b_j' - b_i' b_j) (P_j - P_i)`` for all ``i < j``, over
    the square of its denominator. ``b_j / b_i`` never falls, so none of the factors is
    negative, and ``P_j - P_i`` is the sum of the legs between the two."""
    try:
        curve, ends, form = _edge_curve(handle, e)
        (P,) = bezier_pieces([form])
        (line,) = lines([P], np.full(3, max(sag, 1e-7)))
        at = parameters(curve, ends, form, line.place)
    except (KernelError, ValueError, TypeError, RuntimeError, AttributeError) as exc:
        raise ValueError(f"edge {e} has no Bezier form") from exc
    legs = np.diff(line.nets[..., :3] / line.nets[..., 3:], axis=1)
    return EdgeLine(line.points, at, max(sag, float(line.sag.max())), legs)


__all__ = [
    "EdgeLine",
    "Line",
    "bezier_pieces",
    "chords",
    "edge_pieces",
    "edge_polyline",
    "lines",
    "parameters",
    "pcurve_spline",
    "spline",
    "spline_part",
]
