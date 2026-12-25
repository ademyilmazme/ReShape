"""Features that still fit when a number of the part is changed.

They are read from the walls of the solid, so a cut ends where the solid ends and what is added
only touches what it stands on. That builds the solid, but a shaft that gets thicker by a hair
then keeps a skin over every flat, and one that gets thinner loses its ribs. So each profile is
led on where that changes nothing: the open sides of a cut into the open, the sides of what is
added that lie on the body into it. A hole in a profile that another feature makes is left out or
made smaller, what stands on a round wall begins inside of it, at its axis if it can, and what is
turned goes on to the axis.

Nothing is guessed here: a side is led on only as far as the cut then takes no more of the solid,
or the added body has no more beyond it, than before. And it goes no more than half as far as it
could: a lug that ended a hair before the other side of its plate came out of that as soon as the
plate got thinner. What is added goes on into the one body that it stands on, not through a hub
into the rib on its other side, and a cut that would run along a wall goes on by its margin only.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from ..ir.history import HistoryFeature, Sketch
from ..kernel import ShapeHandle
from ..kernel.guard import tried
from ..kernel.leftover import leftover, shared
from ..kernel.queries import area, volume
from ..kernel.soundings import free_along, inside
from .parametric_check import rebuilt
from .parametric_cuts import cut_margin, far_on, profile_size
from .parametric_features import PARALLEL
from .parametric_frame import clean_point, plain, unit
from .parametric_outline import (
    Loop,
    beside,
    box,
    flanks,
    in_space,
    led_out,
    outward,
    side_of,
)
from .parametric_profile import ACROSS
from .parametric_turned import to_the_axis

HALF = 0.49  # of the way to what lies ahead, which itself is not touched
HALVED = 4  # ... or half as far, and so on; less than that is no room, only a nick at a corner
BESIDE = 0.2  # of the tolerance: so near a side it is asked what lies behind it
ALONG = (0.03, 0.5, 0.97)  # of the length of a prism, or of a turn
HARMLESS_MM = 1e-3  # thinner than this is no change
MORE = 1e-6  # ... nor is this share of the volume, if it is no thicker than what was there
THICKER = 1.5  # than before

Features = tuple[HistoryFeature, ...]
Change = tuple[float, float]  # the volume in all, and how thick the thickest piece is


@dataclass(frozen=True, slots=True, eq=False)
class _Room:
    """The solid that the features make, its faces, and what each of them adds, by itself."""

    S: ShapeHandle
    F: list
    tol: float
    bodies: tuple[ShapeHandle, ...]

    def change(self, f: HistoryFeature) -> Change:
        """What a cut takes of the solid, or what an added body has beyond it."""
        params = {k: v for k, v in f.params.items() if k != "operation"}
        body = rebuilt((replace(f, id="B1", params=params),), None, self.tol)
        pieces = (shared if _cuts(f) else leftover)(body, self.S, HARMLESS_MM)
        sizes = [(volume(p), area(p)) for p in pieces]
        return sum(v for v, _ in sizes), max((2.0 * v / a for v, a in sizes), default=0.0)

    def spares(self, f: HistoryFeature, before: Change) -> bool:
        """Does the feature change no more than ``before``? A sliver beside a wall that it almost
        touches is little, but as thick as the wall is far."""
        now, _ = tried("history_room", self.change, f)
        if now is None or now[0] > before[0] + MORE * volume(self.S):
            return False
        return now[1] <= max(HARMLESS_MM, THICKER * before[1])

    def free(self, f: HistoryFeature, points: np.ndarray, ways: np.ndarray, far: float) -> float:
        """How far one can go on from the points of a side, at most twice ``far``: a cut to the
        next wall, what is added to the end of the body that it stands on, or to a hollow."""
        least = free_along(self.S, points, ways, 2.0 * far)
        if _cuts(f):
            return least
        on = [free_along(b, points, ways, least) for b in self.bodies if inside(b, points).all()]
        return max(on, default=least)

    def farthest(
        self, led: Callable[[float], HistoryFeature | None], far: float, before: Change
    ) -> tuple[float, HistoryFeature] | None:
        """How far a feature can be ``led`` on, ``far`` or half of it and so on, so that twice as
        much would do no harm either, and the feature."""
        for halved in range(HALVED):
            by = far * 0.5**halved
            one, more = led(by), led(2.0 * by)
            if one and more and self.spares(more, before) and self.spares(one, before):
                return by, one
        return None


def _cuts(f: HistoryFeature) -> bool:
    return f.params.get("operation") == "cut"


def _added(features: Features, tol: float) -> tuple[ShapeHandle, ...]:
    """The bodies of the features that add something, each by itself."""
    alone = [replace(f, params={k: v for k, v in f.params.items() if k != "operation"})
             for f in features if f.kind in ("extrude", "revolve") and not _cuts(f)]  # fmt: skip
    built = (tried("history_room", rebuilt, (f,), None, tol)[0] for f in alone)
    return tuple(body for body in built if body is not None)


def _outside(f: HistoryFeature, outline: Loop) -> HistoryFeature:
    """The feature with another outline and the same holes in it."""
    return replace(f, sketch=Sketch(f.sketch.plane, (outline, *f.sketch.loops[1:])))


def _is_free(q: _Room, f: HistoryFeature, points: np.ndarray) -> bool:
    """Is a side of the profile, asked at points beside it, only the solid's own surface: nothing
    behind it, seen from a cut, and nothing but the body, seen from what is added?"""
    if f.kind == "revolve" and points[:, 0].min() <= 0.0:
        return False  # the axis
    return bool((inside(q.S, in_space(f, points, ALONG)) != _cuts(f)).all())


def _without_holes(q: _Room, f: HistoryFeature, before: Change) -> HistoryFeature:
    """The profile without the holes that are there anyway: the bore through a flange or a pin in
    the way of a slot are features of their own."""
    outline, *holes = f.sketch.loops
    whole = replace(f, sketch=Sketch(f.sketch.plane, (outline,)))
    if not holes or q.spares(whole, before):
        return whole
    for hole in holes if len(holes) > 1 else ():
        less = tuple(loop for loop in f.sketch.loops if loop is not hole)
        one = replace(f, sketch=Sketch(f.sketch.plane, less))
        if q.spares(one, before):
            f = one
    return f


def _with_circle_led_on(q: _Room, f: HistoryFeature, n: int, before: Change) -> HistoryFeature:
    """The outline of a cut that is one circle, like that around a turned end, gets larger, and a
    circle in what is added, like that of a flange on its hub, smaller."""
    (circle,), plane = f.sketch.loops[n], f.sketch.plane
    way = 1.0 if n == 0 else -1.0
    points = beside((circle,), way * BESIDE * q.tol)
    if not _is_free(q, f, points):
        return f
    axes, r = np.array([plane.x_dir, plane.y_dir]), float(circle.radius)
    ways = way * (points - np.asarray(circle.center, float)) / (r + way * BESIDE * q.tol) @ axes
    far = far_on(q.S, axes[0], f.sketch) if n == 0 else HALF * r
    everywhere = in_space(f, points, ALONG), np.tile(ways, (len(ALONG), 1))
    far = min(far, HALF * q.free(f, *everywhere, far))

    def led(by: float) -> HistoryFeature:
        loops = list(f.sketch.loops)
        loops[n] = (replace(circle, radius=r + way * by),)
        return replace(f, sketch=Sketch(plane, tuple(loops)))

    found = q.farthest(led, far, before)
    return f if found is None else found[1]


def _with_side_led_on(q: _Room, f: HistoryFeature, k: int, before: Change) -> HistoryFeature:
    """The feature with one side of its outline led on, if that is free. An arc that cannot be, like
    that of a bore through which something is cut in two, is at least cut short."""
    outline, plane = f.sketch.loops[0], f.sketch.plane
    points = beside(outline, BESIDE * q.tol, k)
    if not _is_free(q, f, points):
        return f
    out = outward(outline, k) @ np.array([plane.x_dir, plane.y_dir])
    far = far_on(q.S, out, f.sketch)
    along = ALONG if f.kind == "extrude" else (0.0,)
    far = min(far, HALF * q.free(f, in_space(f, points, along), out, far))

    def led(by: float) -> HistoryFeature | None:
        wider = led_out(outline, k, by)
        if wider is None or (f.kind == "revolve" and box(wider)[0][0] < 0.0):
            return None
        return _outside(f, wider)

    found = q.farthest(led, far, before)
    if found is None:
        chord = led(0.0) if outline[k].kind != "line" else None
        return chord if chord and q.spares(chord, before) else f
    by, one = found
    if _cuts(f):
        points = flanks(outline, k, by, BESIDE * q.tol)
        margin = cut_margin(profile_size(f.sketch))
        if margin < by and inside(q.S, in_space(f, points, ALONG)).any():
            return led(margin) or f
    return one


def _with_sides_led_on(
    q: _Room, f: HistoryFeature, before: Change, over: Callable[[], bool]
) -> HistoryFeature:
    """Every side after the other, the arcs first: a line beside one may be free only then."""
    for n, loop in enumerate(f.sketch.loops):
        if len(loop) == 1 and loop[0].kind == "circle" and (n == 0) == _cuts(f):
            f = _with_circle_led_on(q, f, n, before)
    if len(f.sketch.loops[0]) > 1:
        for s in sorted(reversed(f.sketch.loops[0]), key=lambda s: s.kind == "line"):
            k = side_of(f.sketch.loops[0], s)
            if over():
                break
            if k is not None:
                f = _with_side_led_on(q, f, k, before)
    return f


def _begun_inside(q: _Room, f: HistoryFeature, before: Change) -> HistoryFeature:
    """A prism that stands on a wall which is not flat, from the axis of that wall or so far inside
    it as it does no harm; one on a flat face begins there, and follows it, and one that begins at
    the axis is right however thick the wall gets."""
    d, at = np.asarray(f.params["direction"], float), np.asarray(f.sketch.plane.origin, float)
    start, length = float(at @ d), float(f.params["distance"])
    flat = [g for g in q.F if g.kind == "plane" and abs(unit(g.frame["z"]) @ d) > PARALLEL]
    if any(abs(float(g.point @ d) - start) <= q.tol for g in flat):
        return f
    outline = f.sketch.loops[0]
    middle = 0.5 * sum(box(outline))
    points = np.vstack([middle, 0.5 * (middle + beside(outline, 0.0))])
    points = np.array([f.sketch.plane.point(tuple(p)) for p in points]) - BESIDE * q.tol * d
    if not inside(q.S, points[0])[0]:
        return f
    walls = [g for g in q.F if g.kind in ("cylinder", "cone")]
    walls = [g for g in walls if abs(unit(g.frame["z"]) @ d) < ACROSS]
    axes = {round(start - float(np.asarray(g.frame["O"], float) @ d), 6) for g in walls}
    if any(abs(by) <= q.tol for by in axes):
        return f
    far = far_on(q.S, d, f.sketch)

    def begun(by: float) -> HistoryFeature:
        plane = replace(f.sketch.plane, origin=plain(clean_point(at - by * d)))
        one = replace(f, sketch=replace(f.sketch, plane=plane))
        return replace(one, params=f.params | {"distance": length + by})

    for by in sorted(by for by in axes if 0.0 < by < length + 4.0 * far):
        if q.spares(begun(by), before):
            return begun(by)
    found = q.farthest(begun, min(far, HALF * q.free(f, points, -d, far)), before)
    return f if found is None else found[1]


def _with_room(q: _Room, f: HistoryFeature, over: Callable[[], bool]) -> HistoryFeature:
    before = q.change(f)
    f = _without_holes(q, f, before)
    if f.kind == "revolve" and len(f.sketch.loops[0]) > 1:
        whole = _outside(f, to_the_axis(f.sketch.loops[0]))
        if q.spares(whole, before):
            f = whole
    elif f.kind == "extrude" and not _cuts(f):
        f = _begun_inside(q, f, before)
    return _with_sides_led_on(q, f, before, over)


def with_room(
    features: Features, S: ShapeHandle, F: list, tol: float, over: Callable[[], bool]
) -> Features:
    """The ``features`` of ``S`` (``F``: its faces) after the first one, each led on as far as that
    changes nothing."""
    q, out = _Room(S, F, tol, _added(features, tol)), list(features)
    for k, f in enumerate(features):
        if k and f.kind in ("extrude", "revolve") and not over():
            wider, _ = tried("history_room", _with_room, q, f, over)
            out[k] = f if wider is None else wider
    return tuple(out)


__all__ = ["with_room"]
