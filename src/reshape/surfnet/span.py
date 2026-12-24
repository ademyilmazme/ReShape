"""How far an edge lies from its face along its whole length, proven (report 39, priority 5).

An edge states a curve ``C(t)``, on each face a pcurve ``q(t)``, and a tolerance: everywhere
``|S(q(t)) - C(t)| <= tolerance``. Checks at sample points (OpenCascade: 23) say nothing about
the rest. ``span_bound`` bounds the deviation over the complete span ``[t0, t1]`` from both
sides.

The span is cut at the knots of ``C`` and ``q`` and wherever ``q`` crosses a knot line of ``S``.
On a piece, with the weights multiplied out, ``R = X w - W Y`` and ``D = W w > 0`` (``S = X / W``,
``C = Y / w``) are polynomials of a known degree ``N``: for a surface of degree ``(p, q)``, a
pcurve of degree ``m`` and a curve of degree ``n``, ``N = m (p + q) + n`` (rational). By Ehlich
and Zeller's inequality a polynomial of degree ``N`` is known everywhere from its values at the
``M > N`` zeros ``x_k`` of the Chebyshev polynomial ``T_M``::

    max |f| <= c max |f(x_k)|,        c = 1 / cos(pi N / (2 M)),

and so is a vector's norm (take ``f = d . R`` for every unit vector ``d``): without weights
``|S(q) - C| <= c max |R(x_k)|``. With weights ``|S(q) - C| <= b`` where ``d . R - b D <= 0`` for
every ``d``. This polynomial leaves the middle of the range of its values at the ``x_k`` by at
most ``c`` times half the range, so that::

    b = max_k ((1 + c) |R(x_k)| + (c - 1) max |R|) / ((1 + c) D(x_k) - (c - 1) max D)

is large enough where the denominators are positive (which proves ``D > 0`` as well). Unlike
Bernstein coefficients of a degree-21 composition the values are well conditioned.

Analytic surfaces have trigonometric charts, so ``cos u(t)`` is no polynomial. On a piece where
``u`` stays within ``h <= 1/2`` of its middle, its Taylor polynomial of degree ``K`` in ``u`` is
one of degree ``K m`` in ``t``, wrong by ``h^(K+1) / (K+1)!`` at most; that remainder is added.
The same holds for the hyperbolic functions, times the largest ``cosh`` on the span, on an edge
and on the profile of a swept face. A parabola is a polynomial.

The three are taken as the kernel evaluates them (``over``): a periodic B-spline repeats past
its last knot and an open one goes on with its end polynomials, by up to ``OVERSHOOT`` of its
range; beyond that nothing is claimed. The range of a pcurve is bounded, not sampled (``reach``).

Rounding is covered by an allowance proportional to the coordinates, not by interval
arithmetic: the statement is a proof up to that allowance (``ROUND``). A number that is not
finite proves nothing (``ESTIMATED``)."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import StrEnum

import numpy as np

from ..geometry.bspline import Patch, basis_ders
from ..geometry.unroll import covering, patch_covering

HALF_ANGLE = 0.5  # rad: an angle varies by at most this about its middle on a piece
REMAINDER_MM = 1e-10  # wanted Taylor remainder (the degree K follows)
OVERSAMPLE = (3, 12)  # samples per degree, and when the first leaves the question open
ROUND = 256 * np.finfo(float).eps  # allowance for the rounding of an evaluation, times its size
MAX_PIECES = 4000
PROBE = 4  # samples per degree of the pcurve for the range of its parameters
REACH = 1e-9  # share of a pcurve's range its bounds may be too wide,
REACH_CUTS = 12  # ... after at most this many cuts in four about its extremes
_HALF_RANGE = 0.5 / math.cos(math.pi / (2 * PROBE))


class SpanStatus(StrEnum):
    WITHIN = "within"  # proven: at most the tolerance everywhere
    EXCEEDS = "exceeds"  # proven: more than the tolerance somewhere
    UNRESOLVED = "unresolved"  # the tolerance lies between the two bounds
    ESTIMATED = "estimated"  # not representable here: sampled only


def _roots(f: list[float]) -> np.ndarray:
    z = np.roots(f)
    return z[np.abs(z.imag) <= 1e-9 * np.maximum(1.0, np.abs(z))].real


CONICS = {
    "conic": (np.cos, np.sin),
    "hyperbola": (np.cosh, np.sinh),
    "parabola": (np.square, np.positive),
}


@dataclass(frozen=True, slots=True, eq=False)
class CurveForm:
    """A curve in 2 or 3 dimensions: ``line`` (``o + t x``), ``conic`` (``o + cos t x + sin t y``),
    ``hyperbola`` (``cosh`` and ``sinh`` for these), ``parabola`` (``t^2`` and ``t``), each with
    perpendicular axes, or ``bspline`` (poles, weights, flat knots, degree; of a periodic one the
    knots of one period and its length)."""

    kind: str
    o: np.ndarray | None = None
    x: np.ndarray | None = None
    y: np.ndarray | None = None
    poles: np.ndarray | None = None
    weights: np.ndarray | None = None
    knots: np.ndarray | None = None
    p: int = 0
    period: float | None = None

    @property
    def rational(self) -> bool:
        return self.kind == "bspline" and float(np.ptp(self.weights)) > 0.0

    def over(self, t0: float, t1: float) -> CurveForm | None:
        """The same curve with knots that hold ``[t0, t1]``; ``None`` where the kernel's
        continuation of it is not covered."""
        if self.kind != "bspline" or (
            self.knots[self.p] <= t0 and t1 <= self.knots[-self.p - 1]
        ):  # fmt: skip
            return self
        pw = np.column_stack([self.poles * self.weights[:, None], self.weights])
        got = covering(pw, self.knots, self.p, t0, t1, self.period)
        if got is None or not (got[0][:, -1] > 0.0).all():  # (the weights can go through zero)
            return None
        w = got[0][:, -1] if self.rational else np.full(len(got[0]), self.weights[0])
        return replace(self, poles=got[0][:, :-1] / w[:, None], weights=w, knots=got[1])

    def moved(self, by: np.ndarray) -> CurveForm:
        if self.kind == "bspline":
            return replace(self, poles=self.poles + by)
        return replace(self, o=self.o + by)

    def arc(self, a: float, b: float) -> CurveForm:
        """A parabola on ``[a, b]`` (and a little more) as the B-spline of degree 2 that it is."""
        a, b = a - 0.01 * (b - a) - 1e-3, b + 0.01 * (b - a) + 1e-3
        s = np.array([[a * a, a], [a * b, 0.5 * (a + b)], [b * b, b]])
        return CurveForm("bspline", poles=self.o + s @ np.array([self.x, self.y]),
                         weights=np.ones(3), knots=np.repeat([a, b], 3), p=2)  # fmt: skip

    def reach(self, t0: float, t1: float) -> tuple[np.ndarray, np.ndarray]:
        """Least and largest coordinates on ``[t0, t1]`` (within the knots): bounds, not
        samples. By the module's inequality, on pieces that are cut about the extremes until the
        bounds are as good as sharp; the poles' box where that is closer."""
        if self.kind == "line":
            ends = self.at(np.array([t0, t1]))[0]
            return ends.min(axis=0), ends.max(axis=0)
        if self.kind in CONICS:  # the ends, and where a coordinate turns round
            if self.kind == "conic":
                turns = np.arange(math.floor(t0 / math.pi) - 1, math.ceil(t1 / math.pi) + 2)
                s = (np.arctan2(self.y, self.x)[:, None] + math.pi * turns).ravel()
            else:
                half = 2.0 if self.kind == "parabola" else 1.0
                with np.errstate(divide="ignore", invalid="ignore"):
                    s = -self.y / (half * self.x)
                    s = s if self.kind == "parabola" else np.arctanh(s)
            P = self.at(np.r_[t0, t1, s[(s > t0) & (s < t1)]])[0]  # nan and inf are outside
            return P.min(axis=0), P.max(axis=0)
        cuts = np.unique(np.clip(np.r_[t0, self.breaks(), t1], t0, t1))
        mid, h = 0.5 * (cuts[1:] + cuts[:-1]), 0.5 * np.diff(cuts)
        x = _zeros(PROBE * max(self.p, 1))
        at = np.searchsorted(self.knots, mid, side="right") - 1 - self.p
        at = np.clip(at, 0, len(self.poles) - self.p - 1)  # (an end past the knots by rounding)
        near = self.poles[at[:, None] + np.arange(self.p + 1)]
        below, above = near.min(axis=1), near.max(axis=1)  # the hull of a piece's own poles
        round_off = ROUND * np.abs(self.poles).max(axis=0)
        lo, hi = np.full(2, math.inf), np.full(2, -math.inf)  # of the pieces that are settled
        for k in range(REACH_CUTS + 1):
            P, w = self.at((mid[:, None] + h[:, None] * x).ravel())
            P, w = P.reshape(len(mid), len(x), -1), w.reshape(len(mid), len(x), 1)
            if k == 0:
                least, most = P.min(axis=(0, 1)), P.max(axis=(0, 1))
            least = np.minimum(least, P.min(axis=(0, 1)))
            most = np.maximum(most, P.max(axis=(0, 1)))
            c = 0.5 * (P.min(axis=1) + P.max(axis=1))
            under = 0.5 * (w.min(axis=1) + w.max(axis=1)) - _HALF_RANGE * np.ptp(w, axis=1)
            r = 2 * _HALF_RANGE * (np.abs(P - c[:, None]) * w).max(axis=1)
            r = np.where(under > 0, r / np.where(under > 0, under, 1.0), math.inf)
            below, above = np.maximum(below, c - r), np.minimum(above, c + r)
            slack = REACH * (most - least) + round_off
            open_ = ((above > most + slack) | (below < least - slack)).any(axis=1)
            if k == REACH_CUTS:
                open_[:] = False
            lo = np.minimum(lo, below[~open_].min(axis=0, initial=math.inf))
            hi = np.maximum(hi, above[~open_].max(axis=0, initial=-math.inf))
            if not open_.any():
                break
            below, above = (np.repeat(z[open_], 4, axis=0) for z in (below, above))
            h = np.repeat(h[open_] / 4, 4)
            mid = np.repeat(mid[open_], 4) + h * np.tile([-3.0, -1.0, 1.0, 3.0], int(open_.sum()))
        return lo, hi

    def at(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Points and weights at ``t``: of a periodic B-spline anywhere, of an open one at its
        nearest end where ``t`` lies past it."""
        if self.kind == "line":
            return self.o + t[:, None] * self.x, np.ones(len(t))
        if self.kind in CONICS:
            f, g = CONICS[self.kind]
            return self.o + f(t)[:, None] * self.x + g(t)[:, None] * self.y, np.ones(len(t))
        lo, hi = self.knots[self.p], self.knots[-self.p - 1]
        if self.period:  # an edge may run past the end of the period the knots describe
            t = np.where((t < lo) | (t > hi), lo + np.mod(t - lo, self.period), t)
        t = np.clip(t, lo, hi)
        span, d = basis_ders(t, self.knots, self.p, 0)
        cols = (span - self.p)[:, None] + np.arange(self.p + 1)[None, :]
        b = d[0].T * self.weights[cols]
        w = b.sum(axis=1)
        return np.einsum("mk,mkc->mc", b, self.poles[cols]) / w[:, None], w

    def breaks(self) -> np.ndarray:
        if self.kind != "bspline":
            return np.zeros(0)
        return np.unique(self.knots[self.p : len(self.knots) - self.p])

    def degree(self, half: float, far: float) -> tuple[int, int, float]:
        """Degree of the numerator and of the weight on a piece ``2 half`` long that reaches the
        parameter ``far``, and how far the polynomial of that degree is from the curve."""
        if self.kind == "line":
            return 1, 0, 0.0
        if self.kind == "parabola":
            return 2, 0, 0.0
        if self.kind in CONICS:
            size = float(np.hypot(np.linalg.norm(self.x), np.linalg.norm(self.y)))
            size *= math.cosh(far) if self.kind == "hyperbola" else 1.0
            k, rem = taylor(half, size)
            return k, 0, size * rem
        return self.p, self.p if self.rational else 0, 0.0

    def crossings(self, axis: int, values: np.ndarray, t0: float, t1: float) -> list[float]:
        """The parameters where coordinate ``axis`` takes one of ``values``."""
        if not len(values):
            return []
        if self.kind == "line":
            d = float(self.x[axis])
            return [] if d == 0.0 else ((values - self.o[axis]) / d).tolist()
        if self.kind == "conic":
            a, b = float(self.x[axis]), float(self.y[axis])
            r, phase = math.hypot(a, b), math.atan2(b, a)
            out = []
            for v in values.tolist():
                c = (v - float(self.o[axis])) / r if r > 0 else 2.0
                if abs(c) <= 1.0:
                    for s in (phase + math.acos(c), phase - math.acos(c)):
                        first = math.ceil((t0 - s) / (2 * math.pi))
                        out += [s + 2 * math.pi * k for k in range(first, first + 2)]
            return out
        if self.kind in CONICS:
            a, b = float(self.x[axis]), float(self.y[axis])
            out = []
            for v in (values - float(self.o[axis])).tolist():
                if self.kind == "parabola":
                    out += _roots([a, b, -v]).tolist()
                else:  # a quadratic equation for exp(t)
                    z = _roots([0.5 * (a + b), -v, 0.5 * (a - b)])
                    out += np.log(z[z > 0.0]).tolist()
            return out
        m, cuts = self.p, self.breaks()
        a, b = cuts[:-1], cuts[1:]
        a, b = a[(b > t0) & (a < t1)], b[(b > t0) & (a < t1)]
        mid, h = 0.5 * (a + b), 0.5 * (b - a)
        first = np.searchsorted(self.knots, mid, side="right") - 1 - m
        box = self.poles[first[:, None] + np.arange(m + 1), axis]
        i, j = np.nonzero((values >= box.min(axis=1)[:, None])
                          & (values <= box.max(axis=1)[:, None]))  # fmt: skip
        if not len(i):
            return []
        x = _zeros(m + 1)
        mid, h, v = mid[i], h[i], values[j]
        P, w = self.at((mid[:, None] + h[:, None] * x).ravel())
        g = (P[:, axis] - np.repeat(v, m + 1)) * w  # a polynomial of degree m in x
        f = g.reshape(-1, m + 1) @ np.linalg.inv(np.vander(x, increasing=True)).T
        size = np.abs(f).max(axis=1)
        out = []
        for k in np.flatnonzero(size > 1e-14 * np.maximum(1.0, np.abs(v))):  # else it runs along
            c = np.where(np.abs(f[k]) < 1e-15 * size[k], 0.0, f[k])  # the knot line
            z = np.polynomial.polynomial.polyroots(np.trim_zeros(c, "b"))
            z = z[(np.abs(z.imag) < 1e-6) & (np.abs(z.real) <= 1 + 1e-9)].real
            out += (mid[k] + h[k] * z).tolist()
        return out


@dataclass(frozen=True, slots=True, eq=False)
class SurfaceForm:
    """A surface in its chart: ``plane``, ``cylinder``, ``cone``, ``sphere``, ``torus`` (frame
    ``o, x, y, z``, radii ``r1, r2``, half angle; OpenCascade's parametrisation), ``bspline``
    (``patch``), ``extrusion`` (``curve(u) + v z``) or ``revolution`` (``curve(v)`` turned by
    ``u`` about ``o, z``)."""

    kind: str
    o: np.ndarray | None = None
    x: np.ndarray | None = None
    y: np.ndarray | None = None
    z: np.ndarray | None = None
    r1: float = 0.0
    r2: float = 0.0
    angle: float = 0.0
    patch: Patch | None = None
    curve: CurveForm | None = None
    periods: tuple[float | None, float | None] = (None, None)  # of a periodic ``bspline``

    def over(self, q: CurveForm, t0: float, t1: float) -> SurfaceForm | None:
        """The same surface with knots that hold all of the pcurve ``q``; ``None`` where the
        kernel's continuation of it is not covered."""
        if self.kind == "bspline":
            a, b = np.array([self.patch.u_range, self.patch.v_range]).T
            if q.kind == "bspline" and (q.poles >= a).all() and (q.poles <= b).all():
                return self
            patch = patch_covering(self.patch, *q.reach(t0, t1), self.periods)
            if patch is None or patch is self.patch:
                return patch and self
            return replace(self, patch=patch)
        if self.curve is None or self.curve.kind not in ("bspline", "parabola"):
            return self
        lo, hi = (float(x[1 if self.kind == "revolution" else 0]) for x in q.reach(t0, t1))
        curve = self.curve.over(lo, hi) if self.curve.kind == "bspline" else self.curve.arc(lo, hi)
        return curve and replace(self, curve=curve)

    @property
    def rational(self) -> bool:
        return (self.kind == "bspline" and float(np.ptp(self.patch.weights)) > 0.0) or (
            self.curve is not None and self.curve.rational
        )

    def at(self, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Points and weights at ``uv``."""
        u, v = uv[:, 0], uv[:, 1]
        one = np.ones(len(uv))
        if self.kind == "bspline":
            P, w = self.patch.weighted(u, v)
            return P, w if self.rational else one
        if self.kind == "extrusion":
            P, w = self.curve.at(u)
            return P + v[:, None] * self.z, w
        if self.kind == "revolution":
            P, w = self.curve.at(v)
            d = P - self.o
            along = (d @ self.z)[:, None] * self.z
            rad = d - along
            c, s = np.cos(u)[:, None], np.sin(u)[:, None]
            return self.o + along + c * rad + s * np.cross(self.z, rad), w
        if self.kind == "plane":
            return self.o + u[:, None] * self.x + v[:, None] * self.y, one
        out = np.cos(u)[:, None] * self.x + np.sin(u)[:, None] * self.y
        if self.kind == "cylinder":
            rho, h = self.r1 * one, v
        elif self.kind == "cone":
            rho, h = self.r1 + v * math.sin(self.angle), v * math.cos(self.angle)
        elif self.kind == "sphere":
            rho, h = self.r1 * np.cos(v), self.r1 * np.sin(v)
        else:
            rho, h = self.r1 + self.r2 * np.cos(v), self.r2 * np.sin(v)
        return self.o + rho[:, None] * out + h[:, None] * self.z, one

    def knots(self) -> tuple[np.ndarray, np.ndarray]:
        """The parameters across which the surface is only finitely smooth, in u and in v."""
        none = np.zeros(0)
        if self.kind == "bspline":
            S = self.patch
            return (np.unique(S.uknots[S.p : len(S.uknots) - S.p]),
                    np.unique(S.vknots[S.q : len(S.vknots) - S.q]))  # fmt: skip
        if self.kind == "extrusion":
            return self.curve.breaks(), none
        if self.kind == "revolution":
            return none, self.curve.breaks()
        return none, none

    @property
    def angles(self) -> tuple[bool, bool]:
        """Which of the two parameters enter through sine and cosine, or the hyperbolic ones."""
        on = self.curve is not None and self.curve.kind in ("conic", "hyperbola")
        return {
            "cylinder": (True, False),
            "cone": (True, False),
            "sphere": (True, True),
            "torus": (True, True),
            "extrusion": (on, False),
            "revolution": (True, on),
        }.get(self.kind, (False, False))

    def degree(
        self, m: int, half: np.ndarray, far: np.ndarray, size: float
    ) -> tuple[int, int, float]:
        """Degree of the numerator and of the weight of ``S(q(t))`` for a pcurve of degree ``m``
        whose parameters vary by ``half`` about their middles and reach ``far``, and how far the
        polynomials of that degree are from it (``size``: of the surface's points)."""
        if self.kind == "plane":
            return m, 0, 0.0
        if self.kind == "bspline":
            n = m * (self.patch.p + self.patch.q)
            return n, n if self.rational else 0, 0.0
        n, off = 0, 0.0
        for on, h in zip(self.angles, half, strict=True):
            if on:
                k, rem = taylor(float(h), size)
                n, off = n + k * m, off + math.sqrt(2.0) * rem
        off = size * (off + off * off)
        if self.kind in ("cylinder", "torus", "sphere"):
            return max(n, m), 0, off
        if self.kind == "cone":
            return n + m, 0, off
        c = self.curve.p * m if self.curve.kind == "bspline" else 0
        if self.curve.kind == "line":
            c = m
        w = c if self.rational else 0
        return max(n + c, w + m), w, off


def taylor(half: float, size: float) -> tuple[int, float]:
    """Degree of the Taylor polynomial of a sine whose argument varies by ``half``, and its
    remainder, so that the remainder times ``size`` is at most ``REMAINDER_MM``."""
    k, rem = 1, half * half / 2.0
    while rem * size > REMAINDER_MM and k < 24:
        k += 1
        rem *= half / (k + 1)
    return k, rem


@dataclass(frozen=True, slots=True)
class SpanBound:
    status: SpanStatus
    lower_mm: float  # reached somewhere
    upper_mm: float  # never exceeded (infinite when only estimated)
    pieces: int
    note: str = ""


def _zeros(m: int) -> np.ndarray:
    return np.cos((2 * np.arange(m) + 1) * np.pi / (2 * m))


def _probes(q: CurveForm) -> np.ndarray:
    """Where the parameters of the pcurve ``q`` are looked at on a piece: ``_HALF_RANGE`` times
    the range of these samples is half their range everywhere, for ``PROBE`` samples per degree."""
    return _zeros(PROBE * (2 if q.kind == "parabola" else max(q.p, 1)))


def _pieces(S: SurfaceForm, q: CurveForm, C: CurveForm, t0: float, t1: float) -> np.ndarray | None:
    """The span cut where one of the three changes polynomial, and where an angle turns by more
    than ``2 HALF_ANGLE``. ``None``: too many pieces."""
    ku, kv = S.knots()
    cuts = np.concatenate([C.breaks(), q.breaks(), q.crossings(0, ku, t0, t1),
                           q.crossings(1, kv, t0, t1)])  # fmt: skip
    least = 1e-13 * max(abs(t0), abs(t1), t1 - t0)
    cuts = np.unique(np.r_[t0, cuts[(cuts > t0 + least) & (cuts < t1 - least)], t1])
    cuts = cuts[np.r_[True, np.diff(cuts) > least]]
    cuts[-1] = t1
    if len(cuts) > MAX_PIECES:
        return None
    a, long = cuts[:-1], np.diff(cuts)
    turn = 0.5 * long if {"conic", "hyperbola"} & {C.kind, q.kind} else np.zeros(len(a))
    if any(S.angles):
        x = _probes(q)
        uv, _ = q.at((a[:, None] + 0.5 * long[:, None] * (1.0 + x)).ravel())
        by = _HALF_RANGE * np.ptp(uv.reshape(len(a), len(x), 2), axis=1)[:, list(S.angles)]
        turn = np.maximum(turn, by.max(axis=1))
    n = np.maximum(1, np.ceil(turn / HALF_ANGLE)).astype(int)
    if n.sum() >= MAX_PIECES:
        return None
    if (n == 1).all():
        return cuts
    k = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)  # the parts of each piece
    return np.r_[np.repeat(a, n) + np.repeat(long / n, n) * k, t1]


def _bound(S, q, C, mid: np.ndarray, h: np.ndarray, over: int):
    """Lower and upper bound of the deviation on each of the pieces ``mid +- h``; ``None`` when a
    weight cannot be shown to be positive."""
    probe = (mid[:, None] + h[:, None] * _probes(q)[None, :]).ravel()
    uv, _ = q.at(probe)
    # half the range of the parameters on a piece, from the samples (the same inequality)
    half = _HALF_RANGE * np.ptp(uv.reshape(len(mid), -1, 2), axis=1).max(axis=0)
    P, _ = S.at(uv)
    Y, _ = C.at(probe)
    size = float(max(np.ptp(P, axis=0).max(), np.ptp(Y, axis=0).max(), S.r1 + abs(S.r2), 1e-3))
    if S.kind in ("cone", "revolution", "extrusion"):
        size = max(size, float(np.linalg.norm(P - (P[0] if S.o is None else S.o), axis=1).max()))
    if S.curve is not None and S.curve.kind in ("conic", "hyperbola"):  # its radii scale the
        r = math.hypot(*(float(np.linalg.norm(a)) for a in (S.curve.x, S.curve.y)))  # remainder
        if S.curve.kind == "hyperbola":
            w = uv[:, 1 if S.kind == "revolution" else 0].reshape(len(mid), -1)
            w = np.abs(w).max(axis=1) + 2 * _HALF_RANGE * np.ptp(w, axis=1)
            r *= math.cosh(float(w.max()))
        size = max(size, r)
    long, far = float(h.max()), float((np.abs(mid) + h).max())
    m, mw, q_off = q.degree(long, far)
    if q_off > 0.0 and S.kind != "plane":
        return None
    ns, nw, s_off = S.degree(m, half, np.abs(uv).max(axis=0), size)
    if q.rational:  # the pcurve's weight to the surface's degree
        if S.kind == "plane":
            ns, nw = max(ns, mw), mw
        elif S.kind == "bspline":
            nw = ns
        else:
            return None
    nc, cw, c_off = C.degree(long, far)
    Nd = nw + cw
    N = max(ns + cw, nw + nc, Nd)
    M = over * max(N, 1) + 1
    c = 1.0 / math.cos(math.pi * N / (2 * M))
    x = _zeros(M)
    t = (mid[:, None] + h[:, None] * x[None, :]).ravel()
    uv, wq = q.at(t)
    X, W = S.at(uv)
    Y, w = C.at(t)
    if q.rational:
        W = W * wq ** (1 if S.kind == "plane" else S.patch.p + S.patch.q)
    r = np.linalg.norm(X - Y, axis=1).reshape(len(mid), M)
    lower = r.max(axis=1)
    off = s_off + c_off + (float(np.hypot(*map(np.linalg.norm, (S.x, S.y)))) * q_off
                           if S.kind == "plane" else 0.0)  # fmt: skip
    if Nd == 0:
        up = c * (r.max(axis=1) + off) + off
    else:
        # (dividing c max |A| by the least weight was up to 10 % too much)
        D = (W * w).reshape(len(mid), M)
        top = D.max(axis=1, keepdims=True)
        A = r * D + off * top
        under = (1.0 + c) * D - (c - 1.0) * top
        if (under <= 0.0).any():
            return None
        up = (((1.0 + c) * A + (c - 1.0) * A.max(axis=1, keepdims=True)) / under).max(axis=1)
        up += 2.0 * off * top[:, 0] / under.min(axis=1)
    return lower, up + ROUND * float(np.abs(Y).max() + size)


def _status(lower: float, upper: float, tol_mm: float) -> SpanStatus:
    if not math.isfinite(upper):
        return SpanStatus.ESTIMATED
    return (SpanStatus.WITHIN if upper <= tol_mm else
            SpanStatus.EXCEEDS if lower > tol_mm else SpanStatus.UNRESOLVED)  # fmt: skip


def span_bound(
    S: SurfaceForm, q: CurveForm, C: CurveForm, t0: float, t1: float, tol_mm: float
) -> SpanBound:
    """The largest ``|S(q(t)) - C(t)|`` on ``[t0, t1]`` against ``tol_mm`` (module notes)."""
    if S.kind == "plane" and q.kind == C.kind == "line":  # linear in t: largest at an end
        t = np.array([t0, t1])
        Y = C.at(t)[0]
        lo = float(np.linalg.norm(S.at(q.at(t)[0])[0] - Y, axis=1).max())
        up = lo + ROUND * (float(np.abs(Y).max()) + lo)
        return SpanBound(_status(lo, up, tol_mm), lo, up, 1)
    c, r = C.over(t0, t1), q.over(t0, t1)
    on = None if c is None or r is None else S.over(r, t0, t1)
    if on is None:
        return SpanBound(SpanStatus.ESTIMATED, 0.0, math.inf, 0, "outside the knots")
    S, q, C = on, r, c
    cuts = _pieces(S, q, C, t0, t1)
    if cuts is None:
        return SpanBound(SpanStatus.ESTIMATED, 0.0, math.inf, 0, "too many pieces")
    mid, h = 0.5 * (cuts[1:] + cuts[:-1]), 0.5 * np.diff(cuts)
    lower, upper = np.zeros(len(mid)), np.full(len(mid), math.inf)
    todo = np.arange(len(mid))
    # again the pieces not within, there cut in four when a weight varies: also of an edge that
    # is proven to exceed what it states, whose distance is judged by other limits as well
    parts = 4 if S.rational or q.rational or C.rational else 1
    for over, cut in zip(OVERSAMPLE, (1, parts), strict=True):
        at = (np.arange(cut) + 0.5) * 2.0 / cut - 1.0
        got = _bound(S, q, C, (mid[todo, None] + h[todo, None] * at).ravel(),
                     np.repeat(h[todo] / cut, cut), over)  # fmt: skip
        if got is not None:
            lower[todo] = np.maximum(lower[todo], got[0].reshape(-1, cut).max(axis=1))
            upper[todo] = np.minimum(upper[todo], got[1].reshape(-1, cut).max(axis=1))
        todo = np.flatnonzero(~(upper <= tol_mm))
        if not len(todo):
            break
    lo, up = float(lower.max()), float(upper.max())
    if not (math.isfinite(lo) and math.isfinite(up)):
        return SpanBound(SpanStatus.ESTIMATED, lo if math.isfinite(lo) else 0.0, math.inf,
                         len(mid), "no polynomial form")  # fmt: skip
    return SpanBound(_status(lo, up, tol_mm), lo, up, len(mid))


__all__ = ["CurveForm", "SpanBound", "SpanStatus", "SurfaceForm", "span_bound"]
