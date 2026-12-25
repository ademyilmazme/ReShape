"""The outline of a sketch: where its sides run, how far it reaches, what lies beside it, and the
same outline with one side led outward."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ..geometry.bcurve import Curve
from ..ir.history import HistoryFeature, Segment
from .parametric_frame import plain, unit

Loop = tuple[Segment, ...]

PLACES = (0.05, 0.3, 0.5, 0.7, 0.95)  # of a side, where something is asked beside it
QUARTERS = (0.0, 0.25, 0.5, 0.75)
FLAT = 0.3  # a neighbour that leaves a side at a smaller sine than this is no guide outward
SLIGHT = 0.1  # the sine of a turn that makes no corner
SAME = 1e-9  # two directions
SHORT_MM = 1e-6


def _round(s: Segment) -> tuple[np.ndarray, float, float, float]:
    """The centre of an arc or a circle, its radius, the angle where it begins and the angle that
    it turns through."""
    if s.kind == "circle":
        return np.asarray(s.center, float), float(s.radius), 0.0, 2.0 * math.pi
    a, m, b = (np.asarray(p, float) for p in (s.start, s.mid, s.end))
    u, v = m - a, b - a
    size = 2.0 * (u[0] * v[1] - u[1] * v[0])
    uu, vv = u @ u, v @ v
    c = a + np.array([v[1] * uu - u[1] * vv, u[0] * vv - v[0] * uu]) / size
    first, middle, last = (math.atan2(p[1] - c[1], p[0] - c[0]) for p in (a, m, b))
    turn = (last - first) % (2.0 * math.pi)
    if (middle - first) % (2.0 * math.pi) > turn:
        turn -= 2.0 * math.pi
    return c, float(np.linalg.norm(a - c)), first, turn


def at(s: Segment, share: float) -> tuple[np.ndarray, np.ndarray]:
    """The point at a ``share`` of a side, and the direction in which the side runs there."""
    if s.kind == "line":
        a, b = np.asarray(s.start, float), np.asarray(s.end, float)
        return a + share * (b - a), unit(b - a)
    if s.kind == "spline":
        flat = np.repeat(np.asarray(s.knots, float), s.multiplicities)
        poles = np.asarray(s.poles, float)
        level = np.column_stack([poles, np.zeros(len(poles))])
        c = Curve(level, np.ones(len(poles)), flat, int(s.degree))
        t = flat[0] + share * (flat[-1] - flat[0])
        return c.evaluate(t)[0][:2], unit(c.derivative(t)[0][:2])
    c, r, first, turn = _round(s)
    w = first + share * turn
    out = np.array([math.cos(w), math.sin(w)])
    return c + r * out, math.copysign(1.0, turn) * np.array([-out[1], out[0]])


def box(loop: Loop) -> tuple[np.ndarray, np.ndarray]:
    """The least and the greatest coordinates of an outline."""
    points = []
    for s in loop:
        if s.kind == "line":
            points += [s.start, s.end]
        elif s.kind == "spline":
            points += [at(s, x)[0] for x in np.linspace(0.0, 1.0, 33)]
        else:
            c, r, first, turn = _round(s)
            points += [at(s, 0.0)[0], at(s, 1.0)[0]]
            for k in range(-4, 9):  # where it runs along an axis
                w = 0.5 * math.pi * k
                if min(0.0, turn) <= w - first <= max(0.0, turn):
                    points.append(c + r * np.array([math.cos(w), math.sin(w)]))
    q = np.array(points, float)
    return q.min(0), q.max(0)


def twice_inside(loop: Loop) -> float:
    """Twice the area inside an outline, about, negative where it runs clockwise."""
    p = np.array([at(s, x)[0] for s in loop for x in QUARTERS])
    q = np.roll(p, -1, axis=0)
    return float((p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]).sum())


def beside(loop: Loop, off: float, side: int | None = None) -> np.ndarray:
    """Points outside of an outline, ``off`` from it all around or from one ``side`` of it."""
    way, out = math.copysign(1.0, twice_inside(loop)), []
    for s in loop if side is None else (loop[side],):
        for x in PLACES:
            p, t = at(s, x)
            out.append(p + way * off * np.array([t[1], -t[0]]))
    return np.array(out)


def outward(loop: Loop, k: int) -> np.ndarray:
    """The direction across a side, away from the inside."""
    c = unit(at(loop[k], 1.0)[0] - at(loop[k], 0.0)[0])
    return math.copysign(1.0, twice_inside(loop)) * np.array([c[1], -c[0]])


def side_of(loop: Loop, s: Segment) -> int | None:
    """Which side of an outline is ``s`` by now? A line may have got other ends."""
    if s.kind != "line":
        return next((k for k, other in enumerate(loop) if other is s), None)
    p, t = at(s, 0.5)
    for k, other in enumerate(loop):
        if other.kind == "line" and at(other, 0.0)[1] @ t > 1.0 - SAME:
            u, v = np.asarray(other.start, float) - p, np.asarray(other.end, float) - p
            if abs(u[0] * t[1] - u[1] * t[0]) < SHORT_MM and u @ t < 0.0 < v @ t:
                return k
    return None


def _way_out(
    p: np.ndarray, neighbour, side, way: float, out: np.ndarray, rise: float, by: float
) -> list[np.ndarray]:
    """From the end ``p`` of a side to the line ``rise`` outside of it. ``neighbour``: in which
    direction the one before comes there; ``side``: in which the side goes on, first and as a
    whole. At an inner corner the neighbour gets shorter, elsewhere it goes on, and where it does
    not lead outward the way goes ``by`` farther with it, unless that is along the side, and up."""
    t, (begins, along) = neighbour, side
    lean, turn = float(t @ out), way * float(t[0] * begins[1] - t[1] * begins[0])
    if lean > FLAT or (lean < -FLAT and turn < SLIGHT):
        return [p + t * (rise / lean)]
    q = p if t @ along > 0.0 else p + by * t
    return [q, q + (rise - float((q - p) @ out)) * out]


def _ways_out(loop: Loop, k: int, by: float) -> tuple[list[np.ndarray], list[np.ndarray]] | None:
    """The ways from both ends of a side, which they begin with, to the line ``by`` outside of all
    of it; ``None`` where they meet before."""
    s, n = loop[k], len(loop)
    (a, first), (b, last) = at(s, 0.0), at(s, 1.0)
    if n < 2 or np.linalg.norm(b - a) < SHORT_MM:
        return None
    c, out, way = unit(b - a), outward(loop, k), math.copysign(1.0, twice_inside(loop))
    rise = by + max(0.0, *(float((at(s, x)[0] - a) @ out) for x in QUARTERS))
    t, u = at(loop[k - 1], 1.0)[1], -at(loop[(k + 1) % n], 0.0)[1]
    here = [a, *_way_out(a, t, (first, c), way, out, rise, by)]
    there = [b, *_way_out(b, u, (-last, -c), -way, out, rise, by)]
    return (here, there) if (there[-1] - here[-1]) @ c > SHORT_MM else None


def flanks(loop: Loop, k: int, by: float, off: float) -> np.ndarray:
    """Points ``off`` beside what an outline gets when its side ``k`` is led out, at both ends."""
    ways = _ways_out(loop, k, by)
    if ways is None:
        return np.empty((0, 2))
    c, ends = unit(ways[1][-1] - ways[0][-1]), []
    for (*_, p, q), way in zip(ways, (-off, off), strict=True):
        ends += [p + x * (q - p) + way * c for x in PLACES]
    return np.array(ends)


def led_out(loop: Loop, k: int, by: float) -> Loop | None:
    """The outline with its side ``k`` as a line that lies ``by`` farther outside, between its two
    neighbours, which go on straight; ``None`` where they meet before."""
    ways = _ways_out(loop, k, by)
    if ways is None:
        return None
    (a, *first), (b, *last) = ways
    n, t, u = len(loop), at(loop[k - 1], 1.0)[1], -at(loop[(k + 1) % len(loop)], 0.0)[1]
    path, sides = [*first, *last[::-1]], list(loop)
    before = sides[k - 1]
    if np.linalg.norm(first[0] - a) > SHORT_MM:
        if before.kind == "line":
            if (first[0] - np.asarray(before.start)) @ t < SHORT_MM:
                return None
            sides[k - 1] = replace(before, end=plain(first[0]))
        else:
            path.insert(0, a)
    after = sides[(k + 1) % n]  # with two sides it is the one before as well
    if np.linalg.norm(last[0] - b) > SHORT_MM:
        if after.kind == "line":
            if (last[0] - np.asarray(after.end)) @ u < SHORT_MM:
                return None
            sides[(k + 1) % n] = replace(after, start=plain(last[0]))
        else:
            path.append(b)
    ends = [plain(p) for p in path]
    lines = [Segment("line", p, q) for p, q in zip(ends[:-1], ends[1:], strict=True)
             if math.dist(p, q) > SHORT_MM]  # fmt: skip
    return (*sides[:k], *lines, *sides[k + 1 :])


def in_space(f: HistoryFeature, points: np.ndarray, shares: tuple[float, ...]) -> np.ndarray:
    """Points of a sketch where the feature has them, at ``shares`` of its length or its turn."""
    at_first = np.array([f.sketch.plane.point(tuple(p)) for p in points])
    if f.kind == "extrude":
        way = float(f.params["distance"]) * np.asarray(f.params["direction"], float)
        return np.vstack([at_first + x * way for x in shares])
    foot, z = (np.asarray(f.params[k], float) for k in ("axis_point", "axis_direction"))
    v = at_first - foot
    high = np.outer(v @ z, z)
    turns = [2.0 * math.pi * x for x in shares]
    return np.vstack(
        [foot + high + math.cos(w) * (v - high) + math.sin(w) * np.cross(z, v) for w in turns]
    )


__all__ = [
    "Loop",
    "at",
    "beside",
    "box",
    "flanks",
    "in_space",
    "led_out",
    "outward",
    "side_of",
    "twice_inside",
]
