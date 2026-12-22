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

and so is a vector's norm (take ``f = d . R`` for every unit vector ``d``). Hence
``|S(q) - C| <= c max |R(x_k)| / min D``, with ``min D`` bounded in the same way about its middle.
Unlike Bernstein coefficients of a degree-21 composition the values are well conditioned.

Analytic surfaces have trigonometric charts, so ``cos u(t)`` is no polynomial. On a piece where
``u`` stays within ``h <= 1/2`` of its middle, its Taylor polynomial of degree ``K`` in ``u`` is
one of degree ``K m`` in ``t``, wrong by ``h^(K+1) / (K+1)!`` at most; that remainder is added.

Rounding is covered by an allowance proportional to the coordinates, not by interval
arithmetic: the statement is a proof up to that allowance (``ROUND``)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from ..geometry.bspline import Patch, basis_ders

HALF_ANGLE = 0.5  # rad: an angle varies by at most this about its middle on a piece
REMAINDER_MM = 1e-10  # wanted Taylor remainder (the degree K follows)
OVERSAMPLE = (3, 12)  # samples per degree, and when the first leaves the question open
ROUND = 256 * np.finfo(float).eps  # allowance for the rounding of an evaluation, times its size
MAX_PIECES = 4000
PROBE = 4  # samples per degree of the pcurve for the range of its parameters
_HALF_RANGE = 0.5 / math.cos(math.pi / (2 * PROBE))


class SpanStatus(StrEnum):
    WITHIN = "within"  # proven: at most the tolerance everywhere
    EXCEEDS = "exceeds"  # proven: more than the tolerance somewhere
    UNRESOLVED = "unresolved"  # the tolerance lies between the two bounds
    ESTIMATED = "estimated"  # not representable here: sampled only


@dataclass(frozen=True, slots=True, eq=False)
class CurveForm:
    """A curve in 2 or 3 dimensions: ``line`` (``o + t x``), ``conic`` (``o + cos t x + sin t y``)
    or ``bspline`` (poles, weights, flat non-periodic knots, degree)."""

    kind: str
    o: np.ndarray | None = None
    x: np.ndarray | None = None
    y: np.ndarray | None = None
    poles: np.ndarray | None = None
    weights: np.ndarray | None = None
    knots: np.ndarray | None = None
    p: int = 0

    @property
    def rational(self) -> bool:
        return self.kind == "bspline" and float(np.ptp(self.weights)) > 0.0

    def at(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Points and weights at ``t``."""
        if self.kind == "line":
            return self.o + t[:, None] * self.x, np.ones(len(t))
        if self.kind == "conic":
            return self.o + np.cos(t)[:, None] * self.x + np.sin(t)[:, None] * self.y, np.ones(
                len(t)
            )
        t = np.clip(t, self.knots[self.p], self.knots[-self.p - 1])
        span, d = basis_ders(t, self.knots, self.p, 0)
        cols = (span - self.p)[:, None] + np.arange(self.p + 1)[None, :]
        b = d[0].T * self.weights[cols]
        w = b.sum(axis=1)
        return np.einsum("mk,mkc->mc", b, self.poles[cols]) / w[:, None], w

    def breaks(self) -> np.ndarray:
        if self.kind != "bspline":
            return np.zeros(0)
        return np.unique(self.knots[self.p : len(self.knots) - self.p])

    def degree(self, half: float) -> tuple[int, int, float]:
        """Degree of the numerator and of the weight on a piece ``2 half`` long, and how far the
        polynomial of that degree is from the curve."""
        if self.kind == "line":
            return 1, 0, 0.0
        if self.kind == "conic":
            size = float(np.hypot(np.linalg.norm(self.x), np.linalg.norm(self.y)))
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
        out, m = [], self.p
        x = np.cos((2 * np.arange(m + 1) + 1) * np.pi / (2 * (m + 1)))
        cuts = self.breaks()
        for a, b in zip(cuts[:-1], cuts[1:], strict=True):
            if b <= t0 or a >= t1:
                continue
            mid, h = 0.5 * (a + b), 0.5 * (b - a)
            P, w = self.at(mid + h * x)
            lo = int(np.searchsorted(self.knots, 0.5 * (a + b), side="right")) - 1 - m
            box = self.poles[lo : lo + m + 1, axis]
            for v in values[(values >= box.min()) & (values <= box.max())].tolist():
                f = np.polynomial.polynomial.polyfit(x, (P[:, axis] - v) * w, m)
                size = float(np.abs(f).max(initial=0.0))
                if size <= 1e-14 * max(1.0, abs(v)):
                    continue  # runs along the knot line
                f[np.abs(f) < 1e-15 * size] = 0.0
                z = np.polynomial.polynomial.polyroots(np.trim_zeros(f, "b"))
                z = z[(np.abs(z.imag) < 1e-6) & (np.abs(z.real) <= 1 + 1e-9)].real
                out += (mid + h * z).tolist()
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
            S = self.patch
            if not self.rational:
                return S.evaluate(u, v), one
            W = Patch(np.repeat(S.weights[:, :, None], 3, axis=2), np.ones_like(S.weights),
                      S.uknots, S.vknots, S.p, S.q)  # fmt: skip
            return S.evaluate(u, v), W.evaluate(u, v)[:, 0]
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
        """Which of the two parameters are angles (enter through sine and cosine)."""
        on = self.curve is not None and self.curve.kind == "conic"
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
    out = [cuts[:1]]
    x = _zeros(PROBE * max(q.p, 1))
    for a, b in zip(cuts[:-1], cuts[1:], strict=True):
        turn = 0.5 * (b - a) if "conic" in (C.kind, q.kind) else 0.0
        if any(S.angles):
            uv, _ = q.at(0.5 * (a + b) + 0.5 * (b - a) * x)
            for i in (0, 1):
                if S.angles[i]:
                    turn = max(turn, _HALF_RANGE * float(np.ptp(uv[:, i])))
        n = max(1, math.ceil(turn / HALF_ANGLE))
        out.append(np.linspace(a, b, n + 1)[1:])
    cuts = np.concatenate(out)
    return None if len(cuts) > MAX_PIECES else cuts


def _bound(S, q, C, mid: np.ndarray, h: np.ndarray, over: int):
    """Lower and upper bound of the deviation on each of the pieces ``mid +- h``; ``None`` when a
    weight cannot be shown to be positive."""
    probe = (mid[:, None] + h[:, None] * _zeros(PROBE * max(q.p, 1))[None, :]).ravel()
    uv, _ = q.at(probe)
    # half the range of the parameters on a piece, from the samples (the same inequality)
    half = _HALF_RANGE * np.ptp(uv.reshape(len(mid), -1, 2), axis=1).max(axis=0)
    P, _ = S.at(uv)
    Y, _ = C.at(probe)
    size = float(max(np.ptp(P, axis=0).max(), np.ptp(Y, axis=0).max(), S.r1 + abs(S.r2), 1e-3))
    if S.kind in ("cone", "revolution", "extrusion"):
        size = max(size, float(np.linalg.norm(P - (P[0] if S.o is None else S.o), axis=1).max()))
    turn = float(h.max()) if q.kind == "conic" else 0.0
    m, mw, q_off = q.degree(turn)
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
    nc, cw, c_off = C.degree(float(h.max()) if C.kind == "conic" else 0.0)
    N, Nd = max(ns + cw, nw + nc), nw + cw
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
        D = (W * w).reshape(len(mid), M)
        top, bottom = D.max(axis=1), D.min(axis=1)
        least = 0.5 * (top + bottom) - c * 0.5 * (top - bottom)
        if (least <= 0.0).any():
            return None
        up = (c * ((r * D).max(axis=1) + off * top) + off * top) / least
    return lower, up + ROUND * float(np.abs(Y).max() + size)


def span_bound(
    S: SurfaceForm, q: CurveForm, C: CurveForm, t0: float, t1: float, tol_mm: float
) -> SpanBound:
    """The largest ``|S(q(t)) - C(t)|`` on ``[t0, t1]`` against ``tol_mm`` (module notes)."""
    cuts = _pieces(S, q, C, t0, t1)
    if cuts is None:
        return SpanBound(SpanStatus.ESTIMATED, 0.0, math.inf, 0, "too many pieces")
    mid, h = 0.5 * (cuts[1:] + cuts[:-1]), 0.5 * np.diff(cuts)
    lower, upper = np.zeros(len(mid)), np.full(len(mid), math.inf)
    todo = np.arange(len(mid))
    # again only the pieces that leave the question open, there cut in four when a weight varies
    parts = 4 if S.rational or q.rational or C.rational else 1
    for over, cut in zip(OVERSAMPLE, (1, parts), strict=True):
        at = (np.arange(cut) + 0.5) * 2.0 / cut - 1.0
        got = _bound(S, q, C, (mid[todo, None] + h[todo, None] * at).ravel(),
                     np.repeat(h[todo] / cut, cut), over)  # fmt: skip
        if got is None:
            return SpanBound(SpanStatus.ESTIMATED, float(lower.max()), math.inf, len(mid),
                             "no polynomial form")  # fmt: skip
        lower[todo] = np.maximum(lower[todo], got[0].reshape(-1, cut).max(axis=1))
        upper[todo] = np.minimum(upper[todo], got[1].reshape(-1, cut).max(axis=1))
        todo = np.flatnonzero(upper > tol_mm)
        if not len(todo) or lower.max() > tol_mm:
            break
    lo, up = float(lower.max()), float(upper.max())
    status = (SpanStatus.WITHIN if up <= tol_mm else
              SpanStatus.EXCEEDS if lo > tol_mm else SpanStatus.UNRESOLVED)  # fmt: skip
    return SpanBound(status, lo, up, len(mid))


__all__ = ["CurveForm", "SpanBound", "SpanStatus", "SurfaceForm", "span_bound"]
