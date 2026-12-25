"""Sketches with the lines straight that are so but for the noise of the part.

The walls of a reconstructed part lie where they were measured: the sides of a rectangle are off
its axes by a few thousandths of a degree, and a CAD system takes a line for horizontal only when
it is so within 1e-6. ``straightened`` turns the sketches of parallel planes to their common main
direction, which is the global axis where that fits, and puts the lines on it that are off by no
more than noise; lines on one line get one position, through all these sketches, and equal radii
one value.

What is noise is told by the lines that claim to follow an axis (within ``NEAR_DEG`` of it). In an
exact part half of them do so exactly, and what then is off was meant to be. Else nearly all of
them have to be off by less than ``MOVE_SHARE`` of the tolerance at their ends, or nothing is
changed. No vertex moves farther than that either, and none moves whose curves stay where they are.
Whether the history still gives the part is for the caller to check.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..ir.history import HistoryFeature, Segment, Sketch
from .parametric_frame import Frame, plain, unit
from .parametric_profile import Trace, meeting

MOVE_SHARE = 0.3  # of the tolerance: the farthest that a vertex moves
EXACT_MM = 1e-5  # what the rounding of a file leaves
NEAR_DEG = 0.5
EXACT_PART = 0.5  # the share of the lines near an axis that follow it exactly, in an exact part
NOISY_PART = 0.9  # ... and within the noise, in a noisy one
TIMES = 10.0  # two positions or radii closer than so many times the typical error are one
SAME_NORMAL = 1.0 - 1e-12
ROUND_OFF = 1e-12  # mm

Loop = tuple[Segment, ...]


@dataclass(frozen=True, slots=True, eq=False)
class _Drawing:
    """A sketch in the axes that it shares with others: ``point = zero + scale * uv``."""

    at: int  # the number of its feature
    frame: Frame
    zero: np.ndarray
    scale: np.ndarray  # (1, 1), or (1, -1) seen from behind
    loops: tuple[Loop, ...]


@dataclass(frozen=True, slots=True)
class _Noise:
    angle: float  # of the main direction from the x axis, radians
    limit: float  # how far off a line may be at its ends to be on it, mm
    same: float  # positions and radii that are one, mm


def _mapped(s: Segment, how) -> Segment:
    points = {k: getattr(s, k) for k in ("start", "end", "mid", "center")}
    out = {k: None if p is None else plain(how(np.array(p))) for k, p in points.items()}
    poles = None if s.poles is None else tuple(plain(how(np.array(p))) for p in s.poles)
    return replace(s, **out, poles=poles)


def _drawn(f: HistoryFeature, at: int, x: np.ndarray, y: np.ndarray, zero) -> _Drawing:
    """The sketch of ``f`` in the axes ``x`` and ``y`` that begin at ``zero``."""
    pl = f.sketch.plane
    old = Frame.through(np.array(pl.origin), pl.normal, pl.x_dir)
    frame = Frame.through(old.origin, old.normal, x)
    begin = np.array([(old.origin - zero) @ x, (old.origin - zero) @ y])
    scale = np.array([1.0, 1.0 if frame.y @ y > 0 else -1.0])
    turn = np.array([[old.x @ x, old.y @ x], [old.x @ y, old.y @ y]])
    loops = tuple(
        tuple(_mapped(s, lambda p: begin + turn @ p) for s in loop) for loop in f.sketch.loops
    )
    return _Drawing(at, frame, begin, scale, loops)


def _groups(features: tuple[HistoryFeature, ...]) -> list[list[int]]:
    """The features drawn in parallel planes. A turned one only goes with those of its very plane
    that are turned too: its lines on the axis have to stay there."""
    groups: list[list[int]] = []
    for k, f in enumerate(features):
        if f.sketch is None:
            continue
        for g in groups:
            first = features[g[0]]
            a, b = first.sketch.plane, f.sketch.plane
            turned = first.kind == "revolve"
            if turned != (f.kind == "revolve") or (turned and a != b):
                continue
            if abs(np.dot(a.normal, b.normal)) > SAME_NORMAL:
                g.append(k)
                break
        else:
            groups.append([k])
    return groups


# -- the main direction and the noise --------------------------------------------------------
def _off_axis(angle):
    """The angle to the nearer of two axes, within 45 degrees."""
    quarter = 0.5 * math.pi
    return (np.asarray(angle) + 0.5 * quarter) % quarter - 0.5 * quarter


def _lines(loops: Iterable[Loop]) -> tuple[np.ndarray, np.ndarray]:
    """Angles and lengths of the lines."""
    ways = [np.subtract(s.end, s.start) for loop in loops for s in loop if s.kind == "line"]
    d = np.array(ways).reshape(-1, 2)
    return np.arctan2(d[:, 1], d[:, 0]), np.hypot(d[:, 0], d[:, 1])


def _noise(angles: np.ndarray, lengths: np.ndarray, turned: bool, move: float) -> _Noise | None:
    """The main direction of lines and how well they follow it; nothing where they do not."""
    if not len(angles):
        return None

    def follow(angle: float, limit: float) -> tuple[float, float, np.ndarray]:
        """The length of the lines that follow ``angle``, their share of those near it."""
        off = np.abs(_off_axis(angles - angle))
        near = off <= math.radians(NEAR_DEG)
        on = near & (off * lengths <= limit)
        size, claimed = float(lengths[on].sum()), float(lengths[near].sum())
        return size, size / max(claimed, 1e-300), on

    tests = []  # the global axis first, exactly, then within the noise; then the lines' own
    for own in (False, True)[: 1 if turned else 2]:
        for limit, share in ((EXACT_MM, EXACT_PART), (move, NOISY_PART)):
            best = max((float(a) for a in angles), key=lambda a: round(follow(a, limit)[0], 6))
            most, _, on = follow(best, limit)
            if own:
                turns = _off_axis(angles[on] - best)
                best += float(np.average(turns, weights=lengths[on] ** 2))
                tests.append((best, limit, share, 0.0))
            else:
                tests.append((0.0, limit, share, 0.5 * most))
    for angle, limit, share, least in tests:
        size, part, on = follow(angle, limit)
        if part < share or size <= least or (angle and on.sum() < 2 <= len(angles)):
            continue
        error = np.abs(_off_axis(angles[on] - angle)) * lengths[on]
        same = min(max(TIMES * float(np.median(error)), EXACT_MM), move)
        return _Noise(float(_off_axis(angle)), limit, same)
    return None


def _one_value(values: Iterable[tuple[float, float]], same: float) -> dict[float, float]:
    """For each value (with its weight) the mean of those that are within ``same`` of each other;
    a zero stays zero: the axis of a turned part."""
    out: dict[float, float] = {}
    group: list[tuple[float, float]] = []

    def close() -> None:
        size = sum(w for _, w in group)
        mean = sum(v * w for v, w in group) / size if size else 0.0
        mean = 0.0 if any(v == 0.0 for v, _ in group) else mean
        alone = len({v for v, _ in group}) == 1
        out.update((v, v if alone else mean) for v, _ in group)
        group.clear()

    for v, w in sorted(values):
        if group and v - group[0][0] > same:
            close()
        group.append((v, w))
    close()
    return out


# -- loops -----------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class _Places:
    """Where the lines go that follow an axis, by their middle before, and the radii."""

    noise: _Noise
    x: dict[float, float]
    y: dict[float, float]
    radii: dict[float, float]


def _axis_of(s: Segment, noise: _Noise) -> int | None:
    """Which coordinate a line keeps from end to end: 0, 1 or none."""
    if s.kind != "line":
        return None
    d = np.subtract(s.end, s.start)
    k = int(np.argmin(np.abs(d)))
    near = abs(d[k]) <= math.tan(math.radians(NEAR_DEG)) * abs(d[1 - k])
    return k if near and abs(d[k]) <= noise.limit else None


def _middle(s: Segment, k: int) -> float:
    return 0.5 * (s.start[k] + s.end[k])


def _tangent_circle(
    c: np.ndarray, r: float, beside: list[tuple[Trace, Trace]], new_r: float, limit: float
) -> tuple[np.ndarray, float]:
    """The circle of an arc of radius ``new_r`` that touches the lines beside it as it did before,
    within ``limit``: each of them is given as it was and as it is now."""
    rows, sides = [], []
    for was, now in beside:
        n = np.array([-was[2][1], was[2][0]])
        off = float((c - was[1]) @ n)
        if abs(abs(off) - r) <= limit:
            m = np.array([-now[2][1], now[2][0]])
            m = m if m @ n > 0 else -m
            rows.append((m, float(now[1] @ m)))
            sides.append(math.copysign(1.0, off))
    if len(rows) == 2:
        (m, at), (n, to) = rows
        cross = m[0] * n[1] - m[1] * n[0]
        if abs(cross) > 0.05:
            goal = np.array([at + sides[0] * new_r, to + sides[1] * new_r])
            return np.linalg.solve(np.array([m, n]), goal), new_r
        if abs(cross) < 1e-9 and sides[0] * sides[1] * float(m @ n) < 0.0:  # a rounded end
            other = to * math.copysign(1.0, float(m @ n))
            return c + (0.5 * (at + other) - c @ m) * m, 0.5 * abs(at - other)
    if rows:
        m, at = rows[0]
        return c + (at + sides[0] * new_r - c @ m) * m, new_r
    return c, new_r


def _through(
    a: np.ndarray, b: np.ndarray, r: float, c: np.ndarray, move: float
) -> tuple[np.ndarray, float]:
    """The circle of radius ``r`` through two points whose centre is nearest to ``c``. The centre
    of a half circle runs far off for a little more radius: there the ends give the radius."""
    half, m = 0.5 * float(np.linalg.norm(b - a)), 0.5 * (a + b)
    n = np.array([a[1] - b[1], b[0] - a[0]]) / (2.0 * half)
    off = float((c - m) @ n)
    if r >= half:
        new = math.copysign(math.sqrt(r * r - half * half), off)
        if abs(new - off) <= move:
            return m + new * n, r
    return m + off * n, math.hypot(half, off)


def _stays(s: Segment, now: Trace) -> bool:
    """Is a line or an arc still where it was? Another radius alone does not count: the arc goes
    through the same corners then, about a centre a little beside."""
    if s.kind == "line":
        n = np.array([-now[2][1], now[2][0]])
        return max(abs((np.array(p) - now[1]) @ n) for p in (s.start, s.end)) <= ROUND_OFF
    return s.kind == "spline" or math.dist(now[1], s.center) <= ROUND_OFF


def _straight_loop(loop: Loop, places: _Places, move: float, tol: float) -> Loop:
    """The loop with its lines in their places; those at a vertex that would move too far stay as
    they are, and so does the whole loop where nothing else helps."""
    if len(loop) == 1:
        s = loop[0]
        return (replace(s, radius=places.radii[s.radius]),) if s.kind == "circle" else loop
    n = len(loop)
    axes = [_axis_of(s, places.noise) for s in loop]
    old = [np.array(s.start) for s in loop]
    was: list[Trace] = []
    for s in loop:
        if s.kind == "line":
            was.append(("line", np.array(s.start), unit(np.subtract(s.end, s.start))))
        elif s.kind == "arc":
            was.append(("circle", np.array(s.center), s.radius))
        else:
            was.append(("spline", None, None))
    while True:
        now = list(was)
        for j, k in enumerate(axes):
            if k is not None:
                at = np.array(loop[j].start)
                at[k] = (places.x, places.y)[k][_middle(loop[j], k)]
                now[j] = ("line", at, np.eye(2)[1 - k])
        for j, s in enumerate(loop):
            if s.kind == "arc":
                sides = [(was[i], now[i]) for i in (j - 1, (j + 1) % n) if was[i][0] == "line"]
                now[j] = ("circle", *_tangent_circle(
                    was[j][1], s.radius, sides, places.radii[s.radius],
                    places.noise.limit))  # fmt: skip
        stays = [_stays(s, trace) for s, trace in zip(loop, now, strict=True)]
        corners = []
        for j in range(n):
            p = old[j].copy()
            if "spline" not in (now[j - 1][0], now[j][0]) and not (stays[j - 1] and stays[j]):
                p = np.array(meeting(now[j - 1], now[j], old[j], tol))
            for i in (j - 1, j):
                if axes[i] is not None:
                    p[axes[i]] = now[i][1][axes[i]]
            corners.append(p)
        far = [j for j in range(n) if np.linalg.norm(corners[j] - old[j]) > move]
        if not far:
            break
        free = [i for j in far for i in (j - 1, j) if axes[i] is not None]
        if not free:
            return loop
        for i in free:
            axes[i] = None
    out = []
    for j, s in enumerate(loop):
        a, b = corners[j], corners[(j + 1) % n]
        if np.linalg.norm(b - a) <= places.noise.same:
            return loop
        ends = {"start": plain(a), "end": plain(b)}
        if s.kind == "arc":
            c, r = _through(a, b, now[j][2], now[j][1], move)
            middle = c + r * unit(np.subtract(s.mid, s.center))
            ends |= {"mid": plain(middle), "center": plain(c), "radius": r}
        elif s.kind == "spline":
            moved = max(np.linalg.norm(a - old[j]), np.linalg.norm(b - old[(j + 1) % n]))
            ends["poles"] = (ends["start"], *s.poles[1:-1], ends["end"])
            ends["deviation_mm"] = float((s.deviation_mm or 0.0) + moved)
        out.append(replace(s, **ends))
    return tuple(out)


# -- histories -------------------------------------------------------------------------------
def straightened(
    features: tuple[HistoryFeature, ...], tol: float, one_size: float = math.inf
) -> tuple[tuple[HistoryFeature, ...], dict[str, Any]] | None:
    """``features`` with straight sketches, and what was done; nothing where nothing changes.
    ``one_size``: how far apart two radii of the part may be and still be one."""
    move = MOVE_SHARE * tol
    drawings: list[tuple[_Drawing, _Noise | None]] = []
    for group in _groups(features):
        first = features[group[0]]
        turned, pl = first.kind == "revolve", first.sketch.plane
        own = Frame.through(np.array(pl.origin), pl.normal, pl.x_dir)
        x, y, zero = own.x, own.y, own.origin if turned else np.zeros(3)
        rough = [_drawn(features[k], k, x, y, zero) for k in group]
        noise = _noise(*_lines(loop for d in rough for loop in d.loops), turned, move)
        if noise is not None and noise.angle:
            c, s = math.cos(noise.angle), math.sin(noise.angle)
            x, y = c * x + s * y, c * y - s * x
            rough = [_drawn(features[k], k, x, y, zero) for k in group]
        drawings += [(d, noise) for d in rough]
    same = max((n.same for _, n in drawings if n is not None), default=0.0)
    if same == 0.0:
        return None
    segments = [s for d, _ in drawings for loop in d.loops for s in loop]
    radii = [s.radius for s in segments if s.kind in ("arc", "circle")]
    radii += [0.5 * float(f.params["diameter"]) for f in features if f.kind == "hole"]
    one_radius = _one_value(((r, 1.0) for r in radii), min(same, one_size))

    out, lines, farthest = list(features), 0, 0.0
    for f_k, f in enumerate(features):
        if f.kind == "hole":
            size = 2.0 * one_radius[0.5 * float(f.params["diameter"])]
            out[f_k] = replace(f, params=f.params | {"diameter": size})
    for noise in {id(n): n for _, n in drawings if n is not None}.values():
        mine = [d for d, n in drawings if n is noise]
        spots: tuple[list, list] = ([], [])
        for s in (s for d in mine for loop in d.loops for s in loop):
            if (k := _axis_of(s, noise)) is not None:
                spots[k].append((_middle(s, k), float(np.linalg.norm(np.subtract(s.end, s.start)))))
        places = _Places(noise, *(_one_value(v, noise.same) for v in spots), one_radius)
        for d in mine:
            loops = tuple(_straight_loop(loop, places, move, tol) for loop in d.loops)
            for before, after in zip(d.loops, loops, strict=True):
                for a, b in zip(before, after, strict=True):
                    if a.kind == "line":
                        off = [math.dist(a.start, b.start), math.dist(a.end, b.end)]
                        lines += max(off) > 0.0
                        farthest = max(farthest, *off)
            back = tuple(tuple(_mapped(s, lambda p, d=d: (p - d.zero) * d.scale) for s in loop)
                         for loop in loops)  # fmt: skip
            out[d.at] = replace(features[d.at], sketch=Sketch(d.frame.plane(), back))
    changed = sum(abs(r - one_radius[r]) > ROUND_OFF for r in radii)
    done = {"lines": lines, "farthest_mm": farthest, "radii": changed}
    return (tuple(out), done) if _differ(features, out) else None


def _differ(features: Iterable[HistoryFeature], others: Iterable[HistoryFeature]) -> bool:
    """Is there more than round-off between them?"""
    for f, g in zip(features, others, strict=True):
        if f.kind == "hole" and abs(f.params["diameter"] - g.params["diameter"]) > ROUND_OFF:
            return True
        if f.sketch is None:
            continue
        if math.dist(f.sketch.plane.x_dir, g.sketch.plane.x_dir) > 1e-12:
            return True
        for a, b in zip(f.sketch.loops, g.sketch.loops, strict=True):
            for s, t in zip(a, b, strict=True):
                if abs((s.radius or 0.0) - (t.radius or 0.0)) > ROUND_OFF:
                    return True
                if s.start is not None and math.dist(s.start, t.start) > ROUND_OFF:
                    return True
    return False


__all__ = ["straightened"]
