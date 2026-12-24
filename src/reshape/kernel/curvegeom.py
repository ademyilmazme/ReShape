"""How far curves lie apart: the edges of two shapes (STEP round trip), and the profiles of their
swept faces (``facegeom``).

``curve_bound`` compares two curves of one form by their numbers; it holds over a whole range.
``edge_change`` gives per edge how far its curve leaves that of the same edge of the other shape
sideways: that bound where it is small enough, else the nearest points, one more than the degree
between any two knots of either curve. The ends are measured on their own: a STEP reader puts them
where the vertices are nearest to the curve, up to a vertex's tolerance along it, and leaves the
curve as it is."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.TopExp import topexp

from ..surfnet.span import CurveForm
from .certify import curve_form
from .guard import occ_guard
from .shapes import ShapeHandle

KNOT_REL = 1e-9  # knots and weights equal up to the decimal rounding of a STEP file
SPAN_POINTS = 4  # at least, of every span of two curves that are compared at points
MOST_POINTS = 4001  # ... of one curve
NEAREST_ITERS = 12  # Newton steps to the nearest point of the other curve
SLACK = 0.01  # of an edge's range: so far the other one's ends may lie past its own
SEAM_MM = 1e-5  # so far from the surface may a seam lie that the reader draws (BuildCurve3d)
PERIOD = {"conic": 2.0 * math.pi}


def _close(x: np.ndarray, y: np.ndarray, rel: float) -> bool:
    return x.shape == y.shape and bool(np.all(np.abs(x - y) <= rel * np.maximum(1.0, np.abs(x))))


def curve_bound(a: CurveForm | None, b: CurveForm | None, t0: float, t1: float) -> float | None:
    """Bound of ``|A(t) - B(t)|`` over ``[t0, t1]`` for two curves of one kind, splines of the same
    structure up to the rounding of a STEP file; ``None`` for others."""
    if a is None or b is None or a.kind != b.kind:
        return None
    if a.kind == "bspline":
        return _spline_bound(a, b, t0, t1)
    o, x = a.o - b.o, a.x - b.x
    if a.kind == "line":  # a linear difference is largest at an end
        return float(max(np.linalg.norm(o + t * x) for t in (t0, t1)))
    far = max(abs(t0), abs(t1))
    f, g = {"hyperbola": (math.cosh(min(far, 700.0)), math.sinh(min(far, 700.0))),
            "parabola": (far * far, far)}.get(a.kind, (1.0, 1.0))  # fmt: skip
    dx, dy = f * np.linalg.norm(x), g * np.linalg.norm(a.y - b.y)
    turn = math.hypot(dx, dy) if a.kind == "conic" else dx + dy
    return float(np.linalg.norm(o) + turn)


def weight_term(w: np.ndarray, v: np.ndarray, P: np.ndarray) -> float | None:
    """What it moves a curve or surface with the poles ``P`` at most that its weights are ``v`` and
    not ``w``: a point is a mean of the poles, and its shares change by as much as the weights. A
    STEP file holds 12 digits of them. ``None`` for others than those."""
    if w.shape != v.shape or not (w > 0.0).all():
        return None
    off = float((np.abs(w - v) / w).max())
    size = float(np.linalg.norm(np.ptp(P.reshape(-1, P.shape[-1]), axis=0)))
    return 2.0 * off * size if off <= KNOT_REL else None


def _spline_bound(a: CurveForm, b: CurveForm, t0: float, t1: float) -> float | None:
    """The largest pole difference, and what the rounding of the weights and the knots does: a
    curve is nowhere faster than its degree times the largest pole step over the smallest span,
    times the square of the largest ratio of two weights. The first and the last knot are not
    compared, no point depends on them: they differ where one of the curves is closed and the
    other one periodic."""
    if a.p != b.p or not _close(a.knots[1:-1], b.knots[1:-1], KNOT_REL):
        return None
    if a.period is None or b.period is None:  # they go on differently past their ends
        ends = a.knots[a.p], a.knots[-a.p - 1]
        room = KNOT_REL * (ends[1] - ends[0])
        if (a.period or b.period) and not (ends[0] - room <= t0 and t1 <= ends[1] + room):
            return None
    off = weight_term(a.weights, b.weights, a.poles)
    if off is None:
        return None
    out = off + float(np.linalg.norm(a.poles - b.poles, axis=1).max())
    dk = float(np.abs(a.knots - b.knots)[1:-1].max())
    if dk > 0.0:
        spans = np.diff(a.knots)
        step = float(np.linalg.norm(np.diff(a.poles, axis=0), axis=1).max())
        ratio = float(a.weights.max() / a.weights.min())
        out += dk * a.p * ratio**2 * step / float(spans[spans > 0.0].min())
    return out


class _Other:
    """A curve of a kind without a form, evaluated by the kernel."""

    kind, p, knots, period = "other", SPAN_POINTS, None, None

    def __init__(self, curve: Any) -> None:
        self.curve = curve

    def at(self, t: np.ndarray) -> tuple[np.ndarray, None]:
        return np.array([self.curve.Value(x).Coord() for x in t.tolist()]), None


def compared(*curves) -> np.ndarray:
    """Where curves ``(form, first, last)`` are compared, as parts of their ranges: at one point
    more than the largest degree of every span between the knots of any of them."""
    if all(c.knots is None for c, *_ in curves):
        return np.linspace(0.0, 1.0, 4 * SPAN_POINTS + 1)
    cuts, n = [np.linspace(0.0, 1.0, 5)], SPAN_POINTS
    for c, a, b in curves:
        if c.knots is not None and b > a:
            n = max(n, c.p + 1)
            x = (np.asarray(c.knots, float) - a) / (b - a)
            cuts.append(x[(x > 0.0) & (x < 1.0)])
    x = np.unique(np.concatenate(cuts))
    x = np.r_[x[:-1][np.diff(x) > KNOT_REL], 1.0]
    inside = np.diff(x)[:, None] * np.arange(n) / n
    x = np.r_[(x[:-1, None] + inside).ravel(), 1.0]
    return x if len(x) <= MOST_POINTS else x[np.linspace(0, len(x) - 1, MOST_POINTS).astype(int)]


def nearest(curve, lo: float, hi: float, Q: np.ndarray, s: np.ndarray, size=1.0) -> np.ndarray:
    """Distances of the points ``Q`` from the curve between two parameters, looked for from ``s``;
    ``size``: mm for a unit of each coordinate."""
    d, h = np.full(len(Q), np.inf), 1e-6 * (hi - lo)
    for _ in range(NEAREST_ITERS if h > 0.0 else 0):
        x, y = np.maximum(s - h, lo), np.minimum(s + h, hi)
        T = (curve.at(y)[0] - curve.at(x)[0]) * size / (y - x)[:, None]
        r = (Q - curve.at(s)[0]) * size
        d = np.minimum(d, np.linalg.norm(r, axis=1))
        step = np.einsum("ij,ij->i", r, T) / np.maximum(np.einsum("ij,ij->i", T, T), 1e-300)
        s, last = np.clip(s + step, lo, hi), s
        if np.abs(s - last).max() <= 1e-3 * h:
            break
    return np.minimum(d, np.linalg.norm((Q - curve.at(s)[0]) * size, axis=1))


class EdgeChange(NamedTuple):
    """An edge of one shape against the same one of another."""

    sideways_mm: float  # how far its curve leaves the other one
    ends_mm: float  # how far its ends lie from the other's ends
    basis: str  # ``exact``: a bound; ``points``: the largest distance of points; ``none``: no curve
    anew_mm: float = math.inf  # one that is not in place: ... from where it is drawn ``_anew``


def edge_change(a: ShapeHandle, b: ShapeHandle, edge_map: Sequence[int] | None = None,
                close_mm: float = 0.0) -> list[EdgeChange]:  # fmt: skip
    """Per edge of ``a`` how far edge ``edge_map[e]`` of ``b`` lies from it (-1: there is none). A
    bound of ``close_mm`` or less is not looked at any further."""
    ia, ib, out = a.index, b.index, []
    with occ_guard("edge_change"):
        for e in range(len(ia.edges)):
            k = e if edge_map is None else edge_map[e]
            x = _curve(ia.edge(ia.edges[e]))
            y = _curve(ib.edge(ib.edges[k])) if k >= 0 else None
            if x is None and (y is None and k >= 0 or BRep_Tool.Degenerated(ia.edge(ia.edges[e]))):
                out.append(EdgeChange(0.0, 0.0, "none"))
            elif x is None or y is None:
                out.append(EdgeChange(math.inf, math.inf, "none"))
            else:
                got = _change(x, y, close_mm)
                if got.sideways_mm > close_mm:
                    got = got._replace(anew_mm=_anew(ia, e, ib, k, x, y))
                out.append(got)
    return out


def _seam(index, e: int):
    """The one face that is closed along edge ``e``, or ``None``."""
    faces = [index.face(index.faces[f]) for f in set(index.edge_faces[e])]
    closed = len(faces) == 1 and BRep_Tool.IsClosed(index.edge(index.edges[e]), faces[0])
    return faces[0] if closed else None


def _anew(ia, e: int, ib, k: int, x: tuple, y: tuple) -> float:
    """How far the curve ``y`` of edge ``k`` is from where a STEP reader draws edge ``e`` anew
    (``inf``: it does not): a line that ends beside its vertices through these, and a seam where
    the face that was read has its trimming curve on the surface. The seam and the poles of a
    closed surface can be written without their curves; the reader puts the seam where the surface
    itself begins, which on a morphed ball is not where it was. The face is the same one, it lies
    on both sides of its seam. The kernel draws the curve ``SEAM_MM`` off the surface at most;
    that much is taken off."""
    edge, (cb, b0, b1) = ia.edge(ia.edges[e]), y
    if x[0].kind == cb.kind == "line":
        corners = topexp.FirstVertex(edge), topexp.LastVertex(edge)
        if any(v.IsNull() for v in corners):
            return math.inf
        P = np.array([BRep_Tool.Pnt(v).Coord() for v in corners])
        return float(np.linalg.norm(np.cross(P - cb.o, cb.x), axis=1).max())
    face = _seam(ib, k)
    if face is None or _seam(ia, e) is None:
        return math.inf
    curve, a0, a1 = BRep_Tool.CurveOnSurface(ib.edge(ib.edges[k]), face)
    surface = BRep_Tool.Surface(face)
    at, room = compared(x, y), SLACK * (b1 - b0)
    uv = [curve.Value(t) for t in (a0 + at * (a1 - a0)).tolist()]
    Q = np.array([surface.Value(p.X(), p.Y()).Coord() for p in uv])
    d = float(nearest(cb, b0 - room, b1 + room, Q, b0 + at * (b1 - b0)).max())
    return max(0.0, d - SEAM_MM)


def _curve(edge) -> tuple[Any, float, float] | None:
    """The 3D curve of an edge and its range; ``None`` without one."""
    got = () if BRep_Tool.Degenerated(edge) else BRep_Tool.Curve(edge)
    if len(got) != 3 or got[0] is None:
        return None
    return curve_form(got[0]) or _Other(got[0]), float(got[1]), float(got[2])


def _change(x: tuple, y: tuple, close_mm: float) -> EdgeChange:
    (ca, a0, a1), (cb, b0, b1) = x, y
    P, Q = ca.at(np.array([a0, a1]))[0], cb.at(np.array([b0, b1]))[0]
    ends = float(np.linalg.norm(P - Q, axis=1).max())
    if ca.kind == cb.kind == "line":  # whatever its origin: the farther end of the other one
        return EdgeChange(float(np.linalg.norm(np.cross(Q - ca.o, ca.x), axis=1).max()), ends,
                          "exact")  # fmt: skip
    period = PERIOD.get(ca.kind, ca.period)
    turns = round((a0 - b0) / period) * period if period else 0.0
    room, bound = SLACK * (a1 - a0), None
    if max(abs(b0 + turns - a0), abs(b1 + turns - a1)) <= room:
        bound = None if ca.kind == "other" else curve_bound(ca, cb, min(a0, b0), max(a1, b1))
        if bound is not None and bound <= close_mm:
            return EdgeChange(bound, ends, "exact")
    at = compared(x, y)
    d = max(_apart(x, y, at, close_mm), _apart(y, x, at, close_mm))
    return EdgeChange(*((d, ends, "points") if bound is None or d < bound else
                        (bound, ends, "exact")))  # fmt: skip


def _apart(x: tuple, y: tuple, at: np.ndarray, close_mm: float) -> float:
    """The largest distance of points of the curve ``y`` from the curve ``x``, which goes on past
    its ends by the ``SLACK``."""
    (c, a0, a1), (other, b0, b1) = x, y
    room, Q, s = SLACK * (a1 - a0), other.at(b0 + at * (b1 - b0))[0], a0 + at * (a1 - a0)
    d = nearest(c, a0 - room, a1 + room, Q, s)
    if (far := np.flatnonzero(d > close_mm)).size:  # its parameters may run otherwise
        X = c.at(s)[0]
        near = [int(np.linalg.norm(X - q, axis=1).argmin()) for q in Q[far]]
        d[far] = np.minimum(d[far], nearest(c, a0 - room, a1 + room, Q[far], s[near]))
    return float(d.max())


__all__ = ["KNOT_REL", "EdgeChange", "compared", "curve_bound", "edge_change", "nearest",
           "weight_term"]  # fmt: skip
