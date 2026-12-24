"""Analytic geometry as B-splines, exactly, and what becomes of its parameters (report 39).

The morph moves poles, so a circle, a cylinder or a fillet has to become a rational B-spline
first. That changes nothing about its shape, but its parameter cannot stay an angle: on the
B-spline of an arc from ``m - h`` to ``m + h`` the parameter ``s`` and the angle ``a`` belong
together as ``(s - m) / h = tan((a - m) / 2) / tan(h / 2)``, with ``tanh`` for a hyperbola.
``Scale`` is this map, in closed form both ways. A trimming curve ``q(t)`` of an edge ``C(t)`` on
a face becomes ``(U, V)(q(T^-1(s)))`` with the scales of the edge and the face: the same points
of the face at the same points of the edge (``carried``). It is a straight line in the common
cases and otherwise interpolated far below any tolerance.

Nothing is projected. The conversion of the kernel (``BRepBuilderAPI_NurbsConvert``) re-derives
every trimming curve instead: of 171 CAD files it ended the process on 3 and refused 6, and in 43
of the other 162 an edge was more than 0.0125 mm (up to 53 mm) from its own face, mostly where the
seam of a turned face is not at the angle zero.

An offset surface or curve has no exact form: it is interpolated in its own parameters
(``fitted_patch``, ``fitted_curve``), so its trimming curves stay what they are."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from ..geometry.bcurve import Curve
from ..geometry.bspline import Patch, _collocation_matrix, greville
from ..geometry.unroll import window
from .span import CONICS, CurveForm, SurfaceForm

FINE = 2e-12  # share of a face's parameter range a trimming curve may be off
COLLAPSED = 1e-12  # share of a face's size: a circle as small as this is a point
DEGREE = 5
MAX_CUTS = 64  # cells of a piece on which a curve is analytic
MAX_NODES = 250_000  # of an interpolated surface
FINEST = 2.0**-16  # share of the range of a parameter: no cell of a surface is smaller
SAME_CUT = 1e-9  # share of an edge's range: cuts as near as this are one


@dataclass(frozen=True, slots=True, eq=False)
class Scale:
    """The parameter of a B-spline on ``[lo, hi]`` against that of the form it stands for: the
    same one, or on each piece between ``cuts`` the tangent of half the angle."""

    lo: float
    hi: float
    cuts: np.ndarray | None = None
    hyperbolic: bool = False

    def _piece(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        i = np.clip(np.searchsorted(self.cuts, x, side="right") - 1, 0, len(self.cuts) - 2)
        a, b = self.cuts[i], self.cuts[i + 1]
        return 0.5 * (a + b), 0.5 * (b - a)

    def to(self, a: np.ndarray) -> np.ndarray:
        """The B-spline's parameter at the angle ``a``."""
        if self.cuts is None:
            return a
        m, h = self._piece(a)
        f = np.tanh if self.hyperbolic else np.tan
        return m + h * (f(0.5 * (a - m)) / f(0.5 * h))

    def back(self, s: np.ndarray) -> np.ndarray:
        """The angle at the B-spline's parameter ``s``."""
        if self.cuts is None:
            return s
        m, h = self._piece(s)
        f, g = (np.tanh, np.arctanh) if self.hyperbolic else (np.tan, np.arctan)
        return m + 2.0 * g((s - m) / h * f(0.5 * h))


def _angles(a: float, b: float, hyperbolic: bool = False) -> Scale:
    """The scale of an arc: as many equal pieces as the kernel makes (at most 150 degrees)."""
    n = int((b - a) / 2.0 if hyperbolic else 1.2 * (b - a) / np.pi) + 1
    return Scale(a, b, np.linspace(a, b, n + 1), hyperbolic)


def _arc(scale: Scale) -> tuple[np.ndarray, np.ndarray]:
    """Homogeneous poles ``(w cos, w sin, w)`` and the knots of the unit circle (hyperbola)."""
    f, g = CONICS["hyperbola" if scale.hyperbolic else "conic"]
    t = scale.cuts
    m, h = 0.5 * (t[1:] + t[:-1]), 0.5 * np.diff(t)
    A = np.empty((2 * len(t) - 1, 3))
    A[::2] = np.column_stack([f(t), g(t), np.ones(len(t))])
    A[1::2] = np.column_stack([f(m), g(m), f(h)])
    if not scale.hyperbolic and abs(t[-1] - t[0] - 2 * np.pi) < 1e-12:
        A[-1] = A[0]  # closed to the last digit
    return A, np.r_[t[0], np.repeat(t, 2), t[-1]]


def exact_curve(C: CurveForm, a: float, b: float) -> tuple[Curve, Scale] | None:
    """``C`` on ``[a, b]`` as a B-spline, and its scale; ``None`` where the kernel's continuation
    of a B-spline past its knots is not covered. A curve in the parameter plane gets a third
    coordinate, zero."""

    def flat(P: np.ndarray) -> np.ndarray:
        return P if P.shape[1] == 3 else np.column_stack([P, np.zeros(len(P))])

    if C.kind == "bspline":
        pw = np.column_stack([C.poles * C.weights[:, None], C.weights])
        got = window(pw, C.knots, C.p, a, b, C.period)
        if got is None or not (got[0][:, -1] > 0.0).all():  # (the weights can go through zero)
            return None
        w = got[0][:, -1] if C.rational else np.full(len(got[0]), C.weights[0])
        return Curve(flat(got[0][:, :-1] / w[:, None]), w, got[1], C.p), Scale(a, b)
    if C.kind == "line":
        P = C.at(np.array([a, b]))[0]
        return Curve(flat(P), np.ones(2), np.array([a, a, b, b]), 1), Scale(a, b)
    if C.kind == "parabola":
        s = np.array([[a * a, a], [a * b, 0.5 * (a + b)], [b * b, b]])
        P = C.o + s @ np.array([C.x, C.y])
        return Curve(flat(P), np.ones(3), np.repeat([a, b], 3), 2), Scale(a, b)
    scale = _angles(a, b, C.kind == "hyperbola")
    A, knots = _arc(scale)
    P = C.o + (A[:, :1] * C.x + A[:, 1:2] * C.y) / A[:, 2:]
    return Curve(flat(P), A[:, 2].copy(), knots, 2), scale


def _profile(S: SurfaceForm) -> CurveForm:
    """What is turned about the axis: the curve of a turned face at the angle zero."""
    if S.kind == "revolution":
        return S.curve
    if S.kind == "cylinder":
        return CurveForm("line", S.o + S.r1 * S.x, S.z)
    if S.kind == "cone":
        return CurveForm("line", S.o + S.r1 * S.x, np.sin(S.angle) * S.x + np.cos(S.angle) * S.z)
    if S.kind == "sphere":
        return CurveForm("conic", S.o, S.r1 * S.x, S.r1 * S.z)
    return CurveForm("conic", S.o + S.r1 * S.x, S.r2 * S.x, S.r2 * S.z)


def exact_patch(
    S: SurfaceForm, lo: np.ndarray, hi: np.ndarray
) -> tuple[Patch, tuple[Scale, Scale]] | None:
    """``S``, anything but a B-spline, on the parameter box ``[lo, hi]`` as a patch and the scales
    of its two parameters (``None`` as for ``exact_curve``)."""
    (u0, v0), (u1, v1) = np.asarray(lo, float).tolist(), np.asarray(hi, float).tolist()
    ku, kv = np.array([u0, u0, u1, u1]), np.array([v0, v0, v1, v1])
    if S.kind == "plane":
        P = S.at(np.array([[u0, v0], [u0, v1], [u1, v0], [u1, v1]]))[0].reshape(2, 2, 3)
        return Patch(P, np.ones((2, 2)), ku, kv, 1, 1), (Scale(u0, u1), Scale(v0, v1))
    if S.kind == "extrusion":
        got = exact_curve(S.curve, u0, u1)
        if got is None:
            return None
        c, scale = got
        P = c.poles[:, None] + np.array([v0, v1])[None, :, None] * S.z
        w = np.repeat(c.weights[:, None], 2, axis=1)
        return Patch(P, w, c.knots, kv, c.p, 1), (scale, Scale(v0, v1))
    got = exact_curve(_profile(S), v0, v1)
    if got is None:
        return None
    c, along = got
    d = c.poles - S.o
    height = (d @ S.z)[:, None] * S.z
    out = d - height
    size = float(np.linalg.norm(d, axis=1).max())
    out[np.linalg.norm(out, axis=1) <= COLLAPSED * size] = 0.0  # a pole or an apex is one point
    side = np.cross(S.z, out) if S.kind == "revolution" else (out @ S.x)[:, None] * S.y
    turn = _angles(u0, u1)
    A, ku = _arc(turn)
    P = (
        S.o
        + height
        + (A[:, 0, None, None] * out + A[:, 1, None, None] * side) / A[:, 2, None, None]
    )
    return Patch(P, A[:, 2:] * c.weights, ku, c.knots, 2, c.p), (turn, along)


def _pieces(q: CurveForm, T: Scale, U: Scale, V: Scale) -> tuple[np.ndarray, np.ndarray]:
    """The parameters (of the B-splines) between which a carried trimming curve is analytic, and
    at which of them its direction may jump."""
    a, b = T.lo, T.hi
    cuts = [] if T.cuts is None else T.cuts[1:-1].tolist()
    for c, scale in enumerate((U, V)):
        if scale.cuts is not None:
            at = q.crossings(
                c, scale.cuts[1:-1], T.back(np.array([a]))[0], T.back(np.array([b]))[0]
            )
            cuts += T.to(np.array(at)).tolist() if at else []
    corners = []
    if q.kind == "bspline":
        k, m = np.unique(q.knots, return_counts=True)
        s = T.to(k)
        cuts += s.tolist()
        corners = s[m >= q.p].tolist()
    x = np.array(sorted(s for s in cuts if a < s < b))
    near = SAME_CUT * (b - a)
    keep = [a]
    for s in x.tolist():
        if s - keep[-1] > near and b - s > near:
            keep.append(s)
    x = np.array([*keep, b])
    jump = np.array([any(abs(s - c) <= near for c in corners) for s in x])
    return x, jump


def carried(q: CurveForm, T: Scale, U: Scale, V: Scale) -> Curve | None:
    """The trimming curve ``q`` of an edge with the scale ``T`` on a face with the scales ``U``
    and ``V``; ``None`` when no parameter changes and it stays what it is."""
    if T.cuts is None and U.cuts is None and V.cuts is None:
        return None
    a, b = T.lo, T.hi
    if q.kind in ("conic", "hyperbola") and U.cuts is None and V.cuts is None:
        if T.cuts is not None and T.hyperbolic == (q.kind == "hyperbola"):  # as the edge itself
            A, knots = _arc(T)
            P = q.o + (A[:, :1] * q.x + A[:, 1:2] * q.y) / A[:, 2:]
            return Curve(np.column_stack([P, np.zeros(len(P))]), A[:, 2].copy(), knots, 2)
    lo, hi = np.array([U.lo, V.lo]), np.array([U.hi, V.hi])

    def at(s: np.ndarray) -> np.ndarray:
        uv = q.at(T.back(s))[0]
        return np.clip(np.column_stack([U.to(uv[:, 0]), V.to(uv[:, 1])]), lo, hi)

    tol = FINE * (hi - lo)
    x, jump = _pieces(q, T, U, V)
    s = (x[:-1, None] + np.diff(x)[:, None] * np.linspace(0, 1, 9)).ravel()
    P, ends = at(s), at(np.array([a, b]))
    if (np.abs(P - ends[0] - ((s - a) / (b - a))[:, None] * (ends[1] - ends[0])) <= tol).all():
        return Curve(np.column_stack([ends, np.zeros(2)]), np.ones(2), np.array([a, a, b, b]), 1)
    return fitted_curve(at, x, jump, tol)[0]


# -- without an exact form -------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, eq=False)
class _Cells:
    """The knots of an interpolation as the ends of its cells and how often each of them counts.
    Only the cells that miss the tolerance are halved: an offset surface can turn within a
    hundredth of its range and be flat everywhere else."""

    ends: np.ndarray
    often: np.ndarray

    @classmethod
    def between(cls, x: np.ndarray, corner: np.ndarray) -> _Cells:
        """One cell between each two of the breaks ``x``: continuous there at a ``corner``, with
        one derivative at the others."""
        often = np.where(corner, DEGREE, DEGREE - 1)
        often[[0, -1]] = DEGREE + 1
        return cls(np.asarray(x, float), often)

    def halved(self, bad: np.ndarray) -> _Cells:
        at = np.flatnonzero(bad)
        middle = 0.5 * (self.ends[at] + self.ends[at + 1])
        return _Cells(np.insert(self.ends, at + 1, middle), np.insert(self.often, at + 1, 1))

    def nodes(self) -> tuple[np.ndarray, np.ndarray]:
        """The knots, and the parameters at which the points are taken over."""
        knots = np.repeat(self.ends, self.often)
        g = greville(knots, DEGREE)
        g[0], g[-1] = knots[0], knots[-1]
        return knots, g

    def seen(self) -> tuple[np.ndarray, np.ndarray]:
        """Parameters between the nodes, and the cell each of them is in."""
        s = self.ends[:-1, None] + np.diff(self.ends)[:, None] * ((np.arange(5) + 0.5) / 5)
        return s.ravel(), np.repeat(np.arange(len(s)), 5)

    def missed(self, cell: np.ndarray, over: np.ndarray) -> np.ndarray:
        """Which cells have a parameter that is ``over`` the tolerance."""
        out = np.zeros(len(self.ends) - 1, bool)
        out[cell[over]] = True
        return out


def fitted_curve(
    at: Callable[[np.ndarray], np.ndarray], x: np.ndarray, corner: np.ndarray, tol: np.ndarray
) -> tuple[Curve, float]:
    """The curve ``at(s)`` (two or three coordinates), analytic between the breaks ``x`` and with a
    direction that may jump at a ``corner``, interpolated in its own parameter until it is within
    ``tol`` per coordinate, or a piece has ``MAX_CUTS`` cells and none that misses is wider than so
    many equal ones; and the largest distance seen."""
    cells = _Cells.between(x, corner)
    while True:
        knots, g = cells.nodes()
        F = at(g)
        poles = np.linalg.solve(_collocation_matrix(knots, DEGREE, g), F)
        poles[0], poles[-1] = F[0], F[-1]
        if poles.shape[1] == 2:
            poles = np.column_stack([poles, np.zeros(len(poles))])
        new = Curve(poles, np.ones(len(poles)), knots, DEGREE)
        s, cell = cells.seen()
        off = np.abs(new.evaluate(s)[:, : F.shape[1]] - at(s))
        bad = cells.missed(cell, (off > tol).any(axis=1))
        piece = np.searchsorted(x, cells.ends[:-1], side="right") - 1
        n = np.bincount(piece) + np.bincount(piece, weights=bad)
        wide = MAX_CUTS * np.diff(cells.ends) > 1.5 * np.diff(x)[piece]
        bad &= wide | (n <= MAX_CUTS)[piece]
        if not bad.any():
            return new, float(np.linalg.norm(off, axis=1).max())
        cells = cells.halved(bad)


def fitted_patch(
    at: Callable[[np.ndarray, np.ndarray], np.ndarray],
    u: tuple[np.ndarray, np.ndarray],
    v: tuple[np.ndarray, np.ndarray],
    tol: float,
) -> tuple[Patch, float]:
    """The surface ``at(u, v)`` (the points of a grid) as a patch in its own parameters, and the
    largest distance seen: above ``tol`` where ``MAX_NODES`` or ``FINEST`` ended the search for a
    better one. ``u`` and ``v`` are the breaks and corners as for ``fitted_curve``."""
    cu, cv = _Cells.between(*u), _Cells.between(*v)
    while True:
        (ku, gu), (kv, gv) = cu.nodes(), cv.nodes()
        F = at(gu, gv)
        P = np.linalg.solve(_collocation_matrix(ku, DEGREE, gu), F.reshape(len(gu), -1))
        P = P.reshape(F.shape).transpose(1, 0, 2).reshape(len(gv), -1)
        P = np.linalg.solve(_collocation_matrix(kv, DEGREE, gv), P)
        P = P.reshape(len(gv), len(gu), 3).transpose(1, 0, 2)
        patch = Patch(P, np.ones(P.shape[:2]), ku, kv, DEGREE, DEGREE)

        def off(a: np.ndarray, b: np.ndarray, patch: Patch = patch) -> np.ndarray:
            uu, vv = np.meshgrid(a, b, indexing="ij")
            got = patch.evaluate(uu.ravel(), vv.ravel()).reshape(*uu.shape, 3)
            return np.linalg.norm(got - at(a, b), axis=2)

        (su, iu), (sv, iv) = cu.seen(), cv.seen()
        du, dv = off(su, gv).max(axis=1), off(gu, sv).max(axis=0)  # along one parameter each
        bu, bv = (c.missed(i, d > tol) & (np.diff(c.ends) > 2.0 * FINEST * np.ptp(c.ends))
                  for c, i, d in ((cu, iu, du), (cv, iv, dv)))  # fmt: skip
        full = (len(gu) + bu.sum()) * (len(gv) + bv.sum()) > MAX_NODES
        if full or not (bu.any() or bv.any()):
            return patch, float(max(du.max(), dv.max(), off(su[::3], sv[::3]).max()))
        cu, cv = cu.halved(bu), cv.halved(bv)


__all__ = ["Scale", "carried", "exact_curve", "exact_patch", "fitted_curve", "fitted_patch"]
