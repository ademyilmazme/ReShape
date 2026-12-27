"""The freedom that the relations and dimensions of a sketch leave (report 43, sections 7 and 14).

NX 2506 does not solve a sketch again when its curves are moved directly, so the places that an
edit gives have to fulfil every relation beforehand. Here the relations are equations of the
curves' own numbers. What they say now stays as it is: a relation keeps the value that NX's own
solution has, which also settles on which side of an axis a point lies. The null space of the
equations gives the free motions, each of one free number and of whatever has to follow it; larger
motions are put back onto the equations by Newton steps. Curves that take part in a relation that
is not known here do not move at all.

A profile often shows more than its relations say: a rim that is upright, a joint that is smooth.
The motions that keep all of that come first, those that give some of it up are motions of their
own. So a search that leaves out what it does not need leaves the rim a cylinder."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from scipy.interpolate import BSpline

from .records import Curve, Sketch

SAME_MM = 1e-6
SOLVED = 1e-10
SMALL = 1e-9  # a pivot of the scaled equations that is less than this is none
STEPS = 12
H = 1e-30  # of the complex step
ENDS = {"StartVertex": "start", "EndVertex": "end", "StartPoint": "start", "EndPoint": "end",
        "ArcCenter": "center", "Center": "center", "MidVertex": "middle"}  # fmt: skip
THROUGH = "SplineDefiningPoint"
IDLE_STATES = ("Reference", "Preview")  # dimensions that follow and hold nothing
HELD = ("Fixed",)
Get = Callable[[int], Any]
Equation = Callable[[Get], Any]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def _minus(a, b):
    return a[0] - b[0], a[1] - b[1]


def _size(a):
    return np.sqrt(a[0] * a[0] + a[1] * a[1])


class UnknownRelation(Exception):
    """A relation, or a use of one, for which there are no equations here."""


@dataclass(frozen=True, slots=True, eq=False)
class _Part:
    """Where the numbers of a curve stand in the vector of all numbers. ``follow``: how the poles
    of a spline follow the points that it runs through."""

    curve: Curve
    first: int
    n: int
    follow: np.ndarray | None = None

    @property
    def closed(self) -> bool:
        s = self.curve.shape
        return self.curve.kind == "arc" and abs(s["last"] - s["first"]) > 2.0 * math.pi - 1e-9


def _following(s: Mapping[str, Any]) -> np.ndarray | None:
    """The change of the poles of a spline with the points that it runs through (poles x points),
    when each point keeps its parameter; ``None`` when they do not lie on it as they should."""
    p, points = int(s["degree"]), np.array(s["points"], float)
    knots, poles = np.array(s.get("knots", ()), float), np.array(s["poles"], float)
    if len(knots) != len(poles) + p + 1 or len(points) > len(poles):
        return None
    curve = BSpline(knots, poles, p)
    spans = np.unique(knots)
    t = np.interp(np.linspace(0, len(spans) - 1, 64 * len(spans)), np.arange(len(spans)), spans)
    t = t[np.argmin(np.linalg.norm(curve(t)[None] - points[:, None], axis=2), axis=1)]
    for _ in range(STEPS):
        d, d1, d2 = curve(t) - points, curve(t, 1), curve(t, 2)
        slope = np.sum(d1 * d1 + d * d2, axis=1)
        t = np.clip(t - np.sum(d * d1, axis=1) / np.maximum(slope, 1e-300), spans[0], spans[-1])
    on = np.linalg.norm(curve(t) - points, axis=1).max() <= SAME_MM and np.all(np.diff(t) > 0.0)
    if not on:
        return None
    basis = BSpline.design_matrix(t, knots, p).toarray()
    return np.linalg.pinv(basis) if np.linalg.matrix_rank(basis, 1e-9) == len(points) else None


def _numbers(c: Curve) -> list[float] | None:
    s = c.shape
    if s is None:
        return None
    if c.kind == "line":
        return [*s["start"], *s["end"]]
    if c.kind == "arc" and "first" in s:
        return [*s["center"], s["radius"], s["first"], s["last"]]
    if c.kind == "spline" and not (s.get("rational") or s.get("periodic")):
        return [v for q in s.get("points") or s["poles"] for v in q]
    if c.kind == "point":
        return [*s["start"]]
    return None


class SketchSpace:
    """``size``: how many free motions there are; ``why``: what is held, and by what."""

    def __init__(self, sketch: Sketch) -> None:
        self.sketch, self.parts, self.why = sketch, {}, {}
        self.axes = dict(sketch.axes)
        start: list[float] = []
        for c in sketch.curves:
            own, runs = _numbers(c), c.kind == "spline" and bool((c.shape or {}).get("points"))
            follow = _following(c.shape) if own is not None and runs else None
            if own is None or (runs and follow is None):
                self.why[c.key] = f"a curve of the kind {c.kind} is left as it is"
                continue
            self.parts[c.key] = _Part(c, len(start), len(own), follow)
            start += own
        self.x0 = np.array(start, float)
        self.held: set[str] = set()
        self.equations: list[Equation] = []
        for r in sketch.relations:
            self._take(r.kind, list(r.of))
        for d in sketch.dimensions:
            if d.state not in IDLE_STATES:
                self._take(d.kind, list(d.of))
        self.shown = self._shown()
        self.motions, self.leads = self._null_space()

    # -- equations --
    def _shown(self) -> list[Equation]:
        """What the curves show although no relation says it: level and upright lines, right angles
        and smooth joints, equal radii and common centres."""
        kinds = {k: p.curve.kind for k, p in self.parts.items()}
        asked: list[tuple[str, tuple[str, ...]]] = []
        ends: dict[tuple[float, float], list[str]] = {}
        for k, part in self.parts.items():
            if kinds[k] == "line":
                asked += [("Horizontal", (k,)), ("Vertical", (k,))]
            if kinds[k] != "point" and not part.closed:
                for w in ("StartVertex", "EndVertex"):
                    u, v = self._point(k, w)(self.x0.__getitem__)
                    ends.setdefault((round(float(u), 5), round(float(v), 5)), []).append(k)
        for its in ends.values():
            asked += [(kind, pair) for pair in pairwise(its) if pair[0] != pair[1]
                      for kind in ("Perpendicular", "Tangent")]  # fmt: skip
        arcs = [k for k in self.parts if kinds[k] == "arc"]
        for kind, size in (("EqualRadius", slice(2, 3)), ("Concentric", slice(0, 2))):
            same: dict[tuple[float, ...], list[str]] = {}
            for k in arcs:
                own = self.x0[self.parts[k].first :][size]
                same.setdefault(tuple(np.round(own, 5).tolist()), []).append(k)
            asked += [(kind, pair) for its in same.values() for pair in pairwise(its)]
        out: list[Equation] = []
        for kind, keys in asked:
            try:
                new = self._relation(kind, [(k, "", 0) for k in keys])
            except (UnknownRelation, KeyError, IndexError):
                continue
            if all(abs(f(self.x0.__getitem__)) <= SAME_MM for f in new):
                out += new
        return out

    def _take(self, kind: str, of: Sequence[tuple[str, str, Any]]) -> None:
        keys = [k for k, *_ in of]
        try:
            if kind in HELD or not of:
                raise UnknownRelation(kind)
            new = self._relation(kind, of)
            for f in new:  # it must be defined where the sketch is now
                if not np.all(np.isfinite(f(lambda i: self.x0[i]))):
                    raise UnknownRelation(kind)
            self.equations += new
        except (UnknownRelation, KeyError, IndexError):
            for k in keys:
                if k in self.parts:
                    self.held.add(k)
                    self.why.setdefault(k, f"held by a relation {kind}")

    def _point(self, key: str, which: str, k: int = 0) -> Callable[[Get], tuple[Any, Any]]:
        """A point of a curve; ``k``: which of those that a spline runs through, from 1."""
        part = self.parts[key]
        i, kind, s = part.first, part.curve.kind, part.curve.shape
        end = ENDS.get(which, "")
        if kind == "point":
            return lambda x: (x(i), x(i + 1))
        if kind == "line" and end in ("start", "end"):
            j = i + 2 * (end == "end")
            return lambda x: (x(j), x(j + 1))
        if kind == "line" and end == "middle":
            return lambda x: (0.5 * (x(i) + x(i + 2)), 0.5 * (x(i + 1) + x(i + 3)))
        if kind == "spline" and which == THROUGH and part.follow is not None and k:
            j = range(i, i + part.n, 2)[int(k) - 1]
            return lambda x: (x(j), x(j + 1))
        if kind == "spline" and end in ("start", "end"):
            j = i if end == "start" else i + part.n - 2
            return lambda x: (x(j), x(j + 1))
        if kind == "arc" and end == "center":
            return lambda x: (x(i), x(i + 1))
        if kind == "arc" and end in ("start", "end"):
            (a, b), (c, d) = s["x_axis"], s["y_axis"]
            t = i + 3 + (end == "end")

            def on(x):
                p, q = x(i + 2) * np.cos(x(t)), x(i + 2) * np.sin(x(t))
                return x(i) + p * a + q * c, x(i + 1) + p * b + q * d

            return on
        raise UnknownRelation(f"{which} of a {kind}")

    def _line(self, key: str) -> tuple[Callable[[Get], tuple], Callable[[Get], tuple]]:
        """(a point of a line, its unit direction); also of the axes of the sketch."""
        if key in self.axes:
            way = (1.0, 0.0) if self.axes[key] == "u" else (0.0, 1.0)
            return (lambda _: (0.0, 0.0)), (lambda _: way)
        if self.parts[key].curve.kind != "line":
            raise UnknownRelation("not a line")
        a, b = self._point(key, "StartVertex"), self._point(key, "EndVertex")

        def way_of(x):
            d = _minus(b(x), a(x))
            n = _size(d)
            return d[0] / n, d[1] / n

        return a, way_of

    def _off(self, key: str, point: Callable[[Get], tuple]) -> Equation:
        """How far a point is from a line, an axis or a circle, with a sign."""
        if key in self.parts and self.parts[key].curve.kind == "arc":
            c, r = self._point(key, "ArcCenter"), self.parts[key].first + 2
            return lambda x: _size(_minus(point(x), c(x))) - x(r)
        a, d = self._line(key)
        return lambda x: _cross(d(x), _minus(point(x), a(x)))

    def _is_point(self, key: str, which: str) -> bool:
        return key in self.parts and (which in ENDS or which == THROUGH
                                      or self.parts[key].curve.kind == "point")  # fmt: skip

    def _relation(self, kind: str, of: Sequence[tuple[str, str, Any]]) -> list[Equation]:
        (a, p, *_), *rest = of
        b, q = (rest[0][0], rest[0][1]) if rest else ("", "")
        points = [self._point(k, w, n) for k, w, n in of if self._is_point(k, w)]
        lines = [k for k, w, *_ in of if not self._is_point(k, w)]
        if kind in ("Horizontal", "Vertical"):
            along = 1 if kind == "Horizontal" else 0
            if len(points) == 2:
                return [lambda x: _minus(points[1](x), points[0](x))[along]]
            at, way = self._point(a, "StartVertex"), self._point(a, "EndVertex")
            return [lambda x: _minus(way(x), at(x))[along]]
        if kind == "Coincident" and len(points) == 2:
            return [lambda x, k=k: points[0](x)[k] - points[1](x)[k] for k in (0, 1)]
        if kind in ("PointOnCurve", "PerpendicularDim") and points and lines:
            return [self._off(lines[0], points[0])]
        if kind in ("HorizontalDim", "VerticalDim", "ParallelDim"):
            if len(points) == 1:
                raise UnknownRelation(kind)
            if not points:
                points = [self._point(a, "StartVertex"), self._point(a, "EndVertex")]
            if kind == "ParallelDim":
                return [lambda x: _size(_minus(points[1](x), points[0](x)))]
            k = 0 if kind == "HorizontalDim" else 1
            return [lambda x: points[1](x)[k] - points[0](x)[k]]
        if kind in ("RadiusDim", "DiameterDim"):
            r = self._arc(a) + 2
            return [lambda x: x(r)]
        if kind == "EqualRadius":
            r, s = self._arc(a) + 2, self._arc(b) + 2
            return [lambda x: x(r) - x(s)]
        if kind == "Concentric":
            c, d = self._point(a, "ArcCenter"), self._point(b, "ArcCenter")
            return [lambda x, k=k: c(x)[k] - d(x)[k] for k in (0, 1)]
        if kind in ("Parallel", "Perpendicular", "Collinear", "AngularDim", "MinorAngularDim"):
            (at, d), (to, e) = self._line(a), self._line(b)
            if kind == "Perpendicular":
                return [lambda x: _dot(d(x), e(x))]
            if kind == "Collinear":
                return [lambda x: _cross(d(x), e(x)), lambda x: _cross(d(x), _minus(to(x), at(x)))]
            if kind == "Parallel":
                return [lambda x: _cross(d(x), e(x))]
            x0 = self.x0.__getitem__
            c, s = _dot(d(x0), e(x0)), _cross(d(x0), e(x0))
            return [lambda x: c * _cross(d(x), e(x)) - s * _dot(d(x), e(x))]
        if kind == "EqualLength":
            ends = [[self._point(k, w) for w in ("StartVertex", "EndVertex")] for k in (a, b)]
            return [lambda x: _size(_minus(ends[0][1](x), ends[0][0](x)))
                    - _size(_minus(ends[1][1](x), ends[1][0](x)))]  # fmt: skip
        if kind == "Midpoint" and points and lines:
            m = self._point(lines[0], "MidVertex")
            return [lambda x, k=k: points[0](x)[k] - m(x)[k] for k in (0, 1)]
        if kind == "Tangent" and len(of) == 2:
            return [self._tangent(a, b)]
        raise UnknownRelation(kind)

    def _arc(self, key: str) -> int:
        if self.parts[key].curve.kind != "arc":
            raise UnknownRelation("not an arc")
        return self.parts[key].first

    def _heading(self, key: str, end: str) -> Callable[[Get], tuple]:
        """The direction of a line or a spline at one of its ends."""
        part = self.parts[key]
        if part.curve.kind == "line":
            return self._line(key)[1]
        if part.curve.kind != "spline":
            raise UnknownRelation("no heading")
        a, b = (self._pole(part, k) for k in ((0, 1) if end == "start" else (-2, -1)))

        def way(x):
            d = _minus(b(x), a(x))
            n = _size(d)
            return d[0] / n, d[1] / n

        return way

    @staticmethod
    def _pole(part: _Part, k: int) -> Callable[[Get], tuple]:
        """A pole of a spline, which its own points may have to carry along."""
        i = part.first
        if part.follow is None:
            j = range(i, i + part.n, 2)[k]
            return lambda x: (x(j), x(j + 1))
        at, was, row = part.curve.shape["poles"][k], part.curve.shape["points"], part.follow[k]
        return lambda x: tuple(at[c] + sum(w * (x(i + 2 * j + c) - was[j][c])
                                           for j, w in enumerate(row)) for c in (0, 1))

    def _tangent(self, a: str, b: str) -> Equation:
        """Curves that touch. Where they meet in a joint, their directions there are the same: that
        the distance from the centre is the radius would leave the joint free to first order."""
        kinds = {k: "line" if k in self.axes else self.parts[k].curve.kind for k in (a, b)}
        if kinds[a] == "arc":
            a, b = b, a
        joint = self._joint(a, b) if {a, b} <= self.parts.keys() else None
        if joint is None:
            return self._touching(a, b, kinds)
        at = self._point(a, joint[0].title() + "Vertex")

        def heading(key, end):
            if kinds[key] != "arc":
                return self._heading(key, end)
            c = self._point(key, "ArcCenter")

            def way(x):  # at right angles to the radius
                d = _minus(at(x), c(x))
                n = _size(d)
                return -d[1] / n, d[0] / n

            return way

        one, two = heading(a, joint[0]), heading(b, joint[1])
        return lambda x: _cross(one(x), two(x))

    def _touching(self, a: str, b: str, kinds: Mapping[str, str]) -> Equation:
        """A circle and a line, or two circles, that touch away from their ends."""
        x0 = self.x0.__getitem__
        d, s = self._point(b, "ArcCenter"), self._arc(b) + 2
        if kinds[a] == "line":
            off = self._off(a, d)
            sign = 1.0 if off(x0) > 0.0 else -1.0
            return lambda x: sign * off(x) - x(s)
        c, r = self._point(a, "ArcCenter"), self._arc(a) + 2
        far, more = _size(_minus(c(x0), d(x0))), 1.0 if x0(r) >= x0(s) else -1.0
        if abs(far - x0(r) - x0(s)) < abs(far - abs(x0(r) - x0(s))):
            return lambda x: _size(_minus(c(x), d(x))) - x(r) - x(s)
        return lambda x: _size(_minus(c(x), d(x))) - more * (x(r) - x(s))

    def _joint(self, a: str, b: str) -> tuple[str, str] | None:
        """The ends in which two curves meet."""
        x0 = self.x0.__getitem__
        for p in ("start", "end"):
            for q in ("start", "end"):
                one, two = (self._point(k, w.title() + "Vertex")(x0) for k, w in ((a, p), (b, q)))
                if _size(_minus(one, two)) <= SAME_MM:
                    return p, q
        return None

    # -- motions --
    def _values(self, x: np.ndarray, equations: Sequence[Equation] | None = None) -> np.ndarray:
        """The equations at ``x`` (..., n)."""
        def get(i):
            return x[..., i]

        rows = [np.broadcast_to(np.asarray(f(get)), x.shape[:-1])
                for f in (self.equations if equations is None else equations)]  # fmt: skip
        return np.stack(rows, -1) if rows else np.zeros((*x.shape[:-1], 0))

    def _slopes(self, x: np.ndarray, equations: Sequence[Equation] | None = None) -> np.ndarray:
        steps = x.astype(complex) + 1j * H * np.eye(len(x))
        return (self._values(steps, equations).imag / H).T

    @property
    def _still(self) -> np.ndarray:
        """Which numbers never move: those of curves that are held, and where a circle begins."""
        still = np.zeros(len(self.x0), bool)
        for key, part in self.parts.items():
            if key in self.held:
                still[part.first : part.first + part.n] = True
            elif part.closed:
                still[part.first + 3 : part.first + 5] = True
        return still

    def _null_space(self) -> tuple[np.ndarray, list[tuple[str, int]]]:
        """(motions as columns, (curve, its number) that leads each): reduced echelon form, in which
        poles inside splines and points lead before the ends of lines do. First the motions that
        keep what the curves show, then one for everything that can be given up of it."""
        n, still = len(self.x0), self._still
        index = np.flatnonzero(~still)
        order = np.array([self._late(i) for i in index], int)
        said, pivots = _echelon(self._rows(self.equations, still), order, [])
        both, more = _echelon(np.vstack([said, self._rows(self.shown, still)]), order, pivots)
        free = [j for j in range(len(index)) if j not in more]
        broken = more[len(pivots) :]
        out = np.zeros((n, len(free) + len(broken)))
        out[~still] = np.hstack([_motions(both, more, free), _motions(said, pivots, broken)])
        leads = [self._owner(int(index[j])) for j in (*free, *broken)]
        far = np.array([self._far(motion) for motion in out.T])
        use = far > SMALL
        return out[:, use] / np.where(use, far, 1.0)[use], [w for w, u in zip(leads, use,
                                                                            strict=True) if u]

    def _rows(self, equations: Sequence[Equation], still: np.ndarray) -> np.ndarray:
        """The slopes of equations, each scaled to a largest entry of one."""
        a = self._slopes(self.x0, equations)[:, ~still] if len(self.x0) else np.zeros((0, 0))
        top = np.abs(a).max(axis=1, initial=0.0)
        return a[top > SMALL] / top[top > SMALL, None]

    def _owner(self, i: int) -> tuple[str, int]:
        return next((k, i - p.first) for k, p in self.parts.items() if p.first <= i < p.first + p.n)

    def _late(self, i: int) -> int:
        key, k = self._owner(i)
        part = self.parts[key]
        return int(part.curve.kind == "point"
                   or (part.curve.kind == "spline" and 2 <= k < part.n - 2))  # fmt: skip

    def _far(self, d: np.ndarray) -> float:
        """How far a small motion moves any point of any curve, about."""
        far = 0.0
        for part in self.parts.values():
            own = np.abs(d[part.first : part.first + part.n])
            if part.curve.kind == "arc":
                turn = own[3:].max() * part.curve.shape["radius"]
                far = max(far, math.hypot(own[0], own[1]) + own[2] + turn)
            elif len(own):
                far = max(far, float(np.hypot(own[::2], own[1::2]).max()))
        return far

    @property
    def size(self) -> int:
        return self.motions.shape[1]

    def solved(self, amounts: np.ndarray) -> np.ndarray | None:
        """The numbers of all curves after the free motions ``amounts`` (mm each), on the equations;
        ``None`` when they cannot be met."""
        x = self.x0 + self.motions @ np.asarray(amounts, float)
        if not self.equations:
            return x
        aim, still = self._values(self.x0), self._still
        for _ in range(STEPS):
            off = self._values(x) - aim
            if not np.all(np.isfinite(off)):
                return None
            if np.abs(off).max(initial=0.0) <= SOLVED:
                return x
            slopes = self._slopes(x)
            slopes[:, still] = 0.0
            x = x - np.linalg.lstsq(slopes, off, rcond=1e-9)[0]
        return None

    def shapes(self, x: np.ndarray, *, every: bool = False) -> list[dict[str, Any]]:
        """The curves whose numbers differ from now, as an edit gives them."""
        out = []
        for key, part in self.parts.items():
            own, was = x[part.first : part.first + part.n], self.x0[part.first :][: part.n]
            if not every and np.abs(own - was).max(initial=0.0) <= 1e-12:
                continue
            out.append({"key": key, "shape": _shape(part, own)})
        return out

    def bends(self) -> np.ndarray:
        """How much further the middle one of three neighbouring poles, or points that a spline runs
        through, moves than the two beside it would take it: rows on the free motions. They hold
        back what bends a curve more than the shape needs."""
        rows = []
        for part in self.parts.values():
            if part.curve.kind == "spline" and part.n >= 6:
                own = self.motions[part.first : part.first + part.n].reshape(-1, 2, self.size)
                at = self.x0[part.first : part.first + part.n].reshape(-1, 2)
                h = np.maximum(np.linalg.norm(np.diff(at, axis=0), axis=1), SAME_MM)[:, None, None]
                beside = (h[1:] * own[:-2] + h[:-1] * own[2:]) / (h[1:] + h[:-1])
                rows.append(2.0 * (own[1:-1] - beside).reshape(-1, self.size))
        return np.vstack(rows) if rows else np.zeros((0, self.size))


def _echelon(a: np.ndarray, order: np.ndarray, done: Sequence[int],
             ) -> tuple[np.ndarray, list[int]]:  # fmt: skip
    """(the rows in reduced echelon form, their pivots); the first rows have the pivots ``done``
    already. What is late in ``order`` becomes a pivot only when nothing else is left."""
    a, pivots = a.copy(), list(done)
    for k, p in enumerate(pivots):  # the new rows without what the first ones settle
        a[len(pivots) :] -= np.outer(a[len(pivots) :, p], a[k])
    row = len(pivots)
    while row < len(a):
        size = np.abs(a[row:]).copy()
        size[:, pivots] = 0.0
        best = size.max(axis=0, initial=0.0)
        for late in (0, 1):
            ok = np.flatnonzero((order == late) & (best > 1e-6))
            if len(ok):
                break
        else:
            break
        j = int(ok[np.argmax(best[ok])])
        k = row + int(np.argmax(size[:, j]))
        a[[row, k]] = a[[k, row]]
        a[row] /= a[row, j]
        others = np.arange(len(a)) != row
        a[others] -= np.outer(a[others, j], a[row])
        pivots.append(j)
        row += 1
    return a[: len(pivots)], pivots


def _motions(a: np.ndarray, pivots: Sequence[int], leads: Sequence[int]) -> np.ndarray:
    """One column for every number that leads: itself, and what follows it by the rows ``a``."""
    out = np.zeros((a.shape[1], len(leads)))
    out[list(leads), range(len(leads))] = 1.0
    if len(pivots):
        out[list(pivots)] = -a[:, list(leads)]
    return out


def _shape(part: _Part, own: np.ndarray) -> Mapping[str, Any]:
    c, x = part.curve, own.tolist()
    if c.kind == "line":
        return {"start": x[:2], "end": x[2:]}
    if c.kind == "arc":
        return {"center": x[:2], "radius": x[2], "first": x[3], "last": x[4]}
    if c.kind == "spline" and part.follow is not None:
        points = own.reshape(-1, 2)
        moved = part.follow @ (points - np.array(c.shape["points"], float))
        return {"points": points.tolist(),
                "poles": (np.array(c.shape["poles"], float) + moved).tolist()}  # fmt: skip
    if c.kind == "spline":
        return {"poles": own.reshape(-1, 2).tolist()}
    return {"start": x}


def reasons(spaces: Iterable[SketchSpace]) -> dict[str, str]:
    """Why curves cannot be moved, by their keys."""
    return {k: why for s in spaces for k, why in s.why.items()}


__all__ = ["SketchSpace", "reasons"]
