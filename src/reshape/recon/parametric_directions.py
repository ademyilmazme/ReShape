"""A solid of prisms in several directions, or a turned one with something on it or cut from it.

The base is the blank that the solid was turned from, if it was (``parametric_turned``), or a prism
in one direction: a section of the solid over its own height or over the whole of it. What the
solid has more than the base and what it has less are solids themselves, the former added and the
latter cut. Each is taken as prisms along a direction of its own (``parametric_slabs``), as a body
of revolution, or as the prism or the turned body that holds it, where it ends at a round wall or a
hexagon (``parametric_reach``); a cut that is open somewhere goes before one that is closed all
around. A piece that is none of these is split in the same way, and here it does not matter where a
base goes beyond the piece as long as it does no harm to the whole solid.

The bases are tried in the order of what they leave, each with a share of the time: a good one is
taken with its pieces split before a bad one is taken at all. Once there is a history, built and
compared, only shorter ones are looked for. One that begins with the turned blank may have a feature
more than another: a shaft with four flats is easier to change than a square bar turned at one end.
Not if a good part of the blank is cut away again: half a pipe clamp was never turned. For the same
reason ``turned_instead`` looks for such a blank where prisms along the axis make the solid as well:
the keyway of a hub is one cut then, and not a corner of every step.

Not every solid is made of these: ``no_prism`` names the faces that belong to none, a blend or a
freeform wall that runs along no planar face's normal, before any time is spent on it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from ..ir.history import HistoryFeature
from ..kernel import ShapeHandle
from ..kernel.cut_reach import span_along
from ..kernel.feature_geom import describe_solid
from ..kernel.guard import by_name, tried
from ..kernel.leftover import leftover, parted, shared
from ..kernel.queries import area, quick_size, volume
from ..kernel.sections import PlaneArea, leaning, minus, section
from . import parametric_profile as PP
from .parametric_check import quick_distance, rebuilt, volume_differs
from .parametric_cuts import placed
from .parametric_features import PARALLEL, same_surface
from .parametric_frame import unit
from .parametric_profile import ACROSS
from .parametric_reach import holding_prisms, holding_revolution, off, plainly_wrong
from .parametric_room import with_room
from .parametric_slabs import (
    WIDTH_MM,
    WIDTH_SHARE,
    heights_across,
    layered,
    named,
    normals,
    prism_of,
)
from .parametric_turned import part_of_a_turn, turned_guesses, turning_axis
from .workclock import Deadline

DEPTH = 2  # without a split, and with one
SPLIT = 1.5  # pieces: what a split weighs in the order of what is tried
SECONDS = 40.0  # of the time that is left
INSTEAD_S = 15.0  # ... where there is a history already
MOST = 12  # features: a longer history is no better than the imported body
PIECES = 2 * MOST  # that a base leaves: one turned cut may take several
MAX_FACES = 150  # booleans of larger solids take seconds
MAX_HEIGHTS = 9  # a direction with more steps than this is no base's
GUESSES = 14  # bases whose differences from the solid are computed
FEWER = 8  # ... from a piece of it
FOLLOWED = 8  # ... and of these, how many are followed up, beside those that were turned
LEFT = 4.0  # pieces: what a base weighs that leaves as much as there was
EQUAL = 0.25  # pieces: one as large as another, like the gaps between the teeth of a gear
GONE = 0.4  # of a turned blank: if more is cut away again, it was none
START_SHARE = 0.5  # of the time that is left, for one base
BASES_SHARE = 0.3  # ... for finding out what the bases leave
LEVELS = (0.5, 0.03, 0.97)  # of a slab: a boss in the middle of a side is not near its ends
ROUND_MM = 1e-3  # an edge is an arc
SMALL = 0.2  # of the tolerance: as good as on another surface
ROUGH = 0.5  # ... and good enough: another program that builds it has a deviation of its own
BEND = 0.55  # of a turn: a torus that goes less far around is a bent pipe, and nothing turned

Features = tuple[HistoryFeature, ...]


@dataclass(frozen=True, slots=True, eq=False)
class _Start:
    """A base, and what the solid has more and less than it."""

    base: HistoryFeature
    beyond: bool  # it goes on where the solid has another section
    more: list[ShapeHandle]
    less: list[ShapeHandle]
    moved: float  # their volume by that of the solid
    cost: float  # it is tried in this order
    turned: bool  # a blank from which little is cut

    @classmethod
    def of(cls, base: HistoryFeature, beyond: bool, more: list, less: list, whole: float) -> _Start:
        """The fewest pieces are best, but a small prism inside leaves one large one. ``whole``:
        the volume of what is to be made."""
        sizes = [quick_size(p)[0] for p in (*more, *less)]
        kinds, moved = len({f"{size:.3g}" for size in sizes}), sum(sizes) / whole
        pieces = kinds + EQUAL * (len(sizes) - kinds) + LEFT * moved
        cost = pieces + 0.5 * (base.kind != "revolve") + 0.5 * beyond
        gone = sum(sizes[len(more) :])
        turned = base.kind == "revolve" and gone < GONE * (whole - sum(sizes[: len(more)]) + gone)
        return cls(base, beyond, more, less, moved, cost, turned)

    @property
    def pieces(self) -> int:
        return len(self.more) + len(self.less)


@dataclass(frozen=True, slots=True, eq=False)
class _Search:
    """The solid, until when it is searched, and what is known of its pieces by now: several bases
    leave the same ones."""

    S: ShapeHandle
    tol: float
    stopped: Callable[[], bool]
    clock: Deadline
    only_turned: bool = False  # begins with a turned blank, and only cuts
    ways: dict[tuple, list[Features]] = field(default_factory=dict)
    splits: dict[tuple, tuple[int, list[Features]]] = field(default_factory=dict)

    @property
    def thin(self) -> float:
        return max(WIDTH_SHARE * self.tol, WIDTH_MM)

    def over(self) -> bool:
        return self.clock.over() or self.stopped()

    def for_one(self) -> _Search:
        """The same search with a share of the time that is left."""
        return replace(self, clock=Deadline.after(START_SHARE * self.clock.left()))


@dataclass(frozen=True, slots=True, eq=False)
class _Piece:
    """What is added to give the solid, or ``cut``."""

    solid: ShapeHandle
    cut: bool
    F: list
    E: list
    key: tuple  # the same for the same piece

    @classmethod
    def of(cls, solid: ShapeHandle, cut: bool) -> _Piece:
        F, E = describe_solid(solid)
        ends = {tuple((np.round(p, 5) + 0.0).tolist()) for e in E for p in e.points[[0, -1]]}
        size = tuple(float(f"{x:.7g}") for x in (volume(solid), area(solid)))
        middle = np.round(np.mean([e.points.mean(0) for e in E], axis=0), 3) + 0.0
        return cls(solid, cut, F, E, (cut, size, tuple(middle.tolist()), tuple(sorted(ends))))


# -- which solids ----------------------------------------------------------------------------
def _circle(p: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Centre and radius of the circle through the ends and the middle of a line of points."""
    u, v = p[len(p) // 2] - p[0], p[-1] - p[0]
    w = np.cross(u, v)
    if (size := w @ w) < 1e-12 * (u @ u) * (v @ v):
        return None
    to = np.cross((u @ u) * v - (v @ v) * u, w) / (2.0 * size)
    return p[0] + to, float(np.linalg.norm(to))


def _goes_around(f, E: list) -> bool:
    """Is a face bounded by whole circles (and its seam)? In a solid from a mesh one may consist
    of several edges. Those of a pipe elbow are not about its axis."""
    bounds = [E[e].points for e in f.edges if not (E[e].seam or E[e].degenerate)]
    if f.kind == "torus" and any(np.ptp(p @ unit(f.frame["z"])) > ROUND_MM for p in bounds):
        return False
    open_ = [p for p in bounds if np.linalg.norm(p[0] - p[-1]) >= 1e-6]
    turned: list[list] = []  # centre, radius, and the angle that its arcs cover by now
    for p in sorted(open_, key=lambda p: -np.linalg.norm(p[0] - p[-1])):
        for known in turned:
            if np.ptp([*np.linalg.norm(p - known[0], axis=1), known[1]]) < ROUND_MM:
                break
        else:
            if (circle := _circle(p)) is None:
                return False
            known = [*circle, 0.0]
            turned.append(known)
            if np.ptp(np.linalg.norm(p - known[0], axis=1)) > ROUND_MM:
                return False
        chords = np.linalg.norm(np.diff(p, axis=0), axis=1) / (2.0 * known[1])
        known[2] += float(2.0 * np.arcsin(np.minimum(chords, 1.0)).sum())
    return all(abs(angle - 2.0 * np.pi) < 1e-3 for _, _, angle in turned)


def _runs(f, d: np.ndarray) -> bool:
    """Does a plane or a cylinder run along ``d``?"""
    along = abs(unit(f.frame["z"]) @ d)
    return along < ACROSS if f.kind == "plane" else f.kind == "cylinder" and along > PARALLEL


def _caps(f, d: np.ndarray) -> bool:
    return f.kind == "plane" and abs(unit(f.frame["z"]) @ d) > PARALLEL


def _prism_ways(F: list) -> list[np.ndarray]:
    """The normals of planar faces with walls enough along them for a prism: a cylinder or three
    planes."""
    out = []
    for d in normals(F, len(F)):
        along = [f.kind for f in F if f.kind in ("plane", "cylinder") and _runs(f, d)]
        if len(along) >= 3 or "cylinder" in along:
            out.append(d)
    return out


def no_prism(S: ShapeHandle, F: list, E: list, tol: float) -> list:
    """The faces that belong to no prism, nor to the solid as it was turned or a turned piece of
    it."""
    ways, axis = _prism_ways(F), turning_axis(F, tol)
    out = []
    for f in F:
        if axis is not None and PP.turns_about(f, *axis, tol):
            fine = f.kind != "torus" or part_of_a_turn(f, F, E, *axis, tol) > BEND
        elif f.kind == "other":
            fine = any(leaning(S, f.index, d) < ACROSS for d in ways)
        else:
            fine = any(_caps(f, d) or _runs(f, d) for d in ways) or _goes_around(f, E)
        if f.kind in ("cone", "torus"):  # the chamfer of a nut has six small patches
            fine = fine or any(abs(unit(f.frame["z"]) @ d) > PARALLEL for d in ways)
        if not fine and axis is not None:
            fine = _as_if_turned(f, E, *axis, SMALL * tol)
        if not fine:
            out.append(f)
    return out


def _as_if_turned(f, E: list, foot: np.ndarray, z: np.ndarray, off: float) -> bool:
    """Does a face lie on a cone or a cylinder about the axis but for ``off``? The small patch
    that is left of a chamfer between two flats has got another surface from a mesh."""
    v = np.vstack([f.point, *(E[e].points for e in f.edges)]) - foot
    high = v @ z
    q = np.c_[np.linalg.norm(v - np.outer(high, z), axis=1), high]
    q -= q.mean(axis=0)
    return float(np.abs(q @ np.linalg.svd(q, full_matrices=False)[2][1]).max()) < off


# -- bases -----------------------------------------------------------------------------------
def _sections(T: ShapeHandle, d: np.ndarray, a: float, b: float) -> list[PlaneArea]:
    """The different sections between two heights."""
    out: list[PlaneArea] = []
    for x in LEVELS:
        cut = section(T, d, a + x * (b - a))
        if all(abs(cut.area - known.area) > 1e-6 * known.area for known in out):
            out.append(cut)
    return out


def _guesses(
    T: ShapeHandle, F: list, tol: float, thin: float
) -> list[tuple[bool, Callable[[], HistoryFeature]]]:
    """Prisms from the sections between the planar faces, and whether they go beyond what the
    section is one of; first the best of each direction, then the second of each, and so on, the
    best being that of the solid's volume. A section is tried with and without the holes in it,
    between its own faces, as far as the others hold it, and over the whole height."""
    whole, found = volume(T), {}
    for n, d in enumerate(normals(F)):
        caps = [f for f in F if _caps(f, d)]
        low, high = span_along(T, d)
        inside = [h for h in heights_across(caps, d, tol) if low + 0.5 * tol < h < high - 0.5 * tol]
        heights = [low, *inside, high]
        if len(heights) > MAX_HEIGHTS:
            continue
        slabs = [_sections(T, d, a, b) for a, b in zip(heights[:-1], heights[1:], strict=True)]
        for k, own in enumerate(slabs):
            for cut in (c for c in own if len(c.faces) == 1):
                (piece,) = cut.pieces()
                full, first, last = piece.filled(), k, k + 1
                while first > 0 and all(not minus(piece, c, thin) for c in slabs[first - 1]):
                    first -= 1
                while last < len(slabs) and all(not minus(piece, c, thin) for c in slabs[last]):
                    last += 1
                spans = {(k, k + 1): False, (first, last): False}
                spans.setdefault((0, len(slabs)), True)
                for profile in (piece, full) if full.area > piece.area * (1.0 + 1e-9) else (piece,):
                    for (i, j), beyond in spans.items():
                        differs = abs(profile.area * (heights[j] - heights[i]) - whole)
                        key = (n, i, j, round(profile.area, 4))
                        how = (profile, d, heights[i], heights[j], tol)
                        found.setdefault(key, (differs, len(found), beyond, how))
    turn: dict[int, int] = {}
    order = []
    for (n, *_), (differs, k, beyond, how) in sorted(found.items(), key=lambda c: c[1][:2]):
        turn[n] = turn.get(n, -1) + 1
        order.append((turn[n], differs, k, beyond, how))
    order.sort(key=lambda c: c[:3])
    return [(beyond, lambda how=how: prism_of(*how)) for *_, beyond, how in order]


def _starts(q: _Search, T: ShapeHandle, F: list, E: list, cut: bool) -> list[_Start]:
    """Bases for ``T``, the solid or a piece of it (or of what is ``cut`` from it), those that
    leave the least first. It does not matter where one goes beyond the piece, as long as it adds
    nothing that the solid has not (or takes nothing that it has). Those that do are soon seen,
    and not counted."""
    blanks, whole, out = None, volume(T), []
    most = GUESSES if T is q.S else FEWER
    clock = Deadline.after(BASES_SHARE * q.clock.left())
    if T is q.S:
        blanks, _ = tried("history_directions", turned_guesses, T, F, E, q.tol)
    if T is q.S and q.only_turned:
        prisms = None
    else:
        prisms, _ = tried("history_directions", _guesses, T, F, q.tol, q.thin)
    turned = [(False, lambda blank=b: blank) for b in blanks or ()]
    for n, (beyond, make) in enumerate([*turned, *(prisms or ())[: 3 * most]]):
        if q.over() or (out and clock.over()) or len(out) >= most + len(turned):
            break

        def start(make=make, beyond=beyond) -> _Start | None:
            base = replace(make(), id="B1")
            B = rebuilt((base,), None, q.tol)
            if T is q.S:
                return _Start.of(base, beyond, *parted(T, B, q.thin), whole)
            if cut and plainly_wrong(base, B, q.S, True, q.thin):
                return None  # what a cut takes wrongly nothing brings back
            wrong = shared(B, q.S, q.thin) if cut else leftover(B, q.S, q.thin)
            return None if cut and wrong else _Start.of(
                base, beyond, leftover(T, B, q.thin), wrong, whole
            )

        name = f"base {n} of {len(F)} faces and {whole:.7g} mm3"
        got, _ = tried("history_directions", by_name, name, start)
        if got is not None and got.pieces <= PIECES:
            out.append(got)
    if T is q.S and q.only_turned:
        out = [s for s in out if s.turned and not s.more]
    out.sort(key=lambda s: s.cost)
    others = [s for s in out if not s.turned][:FOLLOWED]
    return [s for s in out if s.turned or any(s is other for other in others)]


def _gives(features: Features, S: ShapeHandle, tol: float) -> bool:
    """Do the features build ``S``, as far as its volume tells?"""
    got, _ = tried("history_directions", rebuilt, named(list(features)), None, tol)
    return got is not None and not volume_differs(got, S, tol)


def _in_touch(features: Features, tol: float) -> Features | None:
    """The same features, what is added in an order in which each touches what is there: the pipe
    before the flange at its end, however large that is. The cuts come last."""
    base, *rest = features
    adds, cuts = [f for f in rest if not _is_cut(f)], [f for f in rest if _is_cut(f)]
    body, out = rebuilt(named([base]), None, tol), [base]
    while adds:
        for f in adds:
            got, _ = tried("history_directions", rebuilt, named([f]), body, tol)
            if got is not None:
                break
        else:
            return None
        body = got
        out.append(f)
        adds.remove(f)
    return (*out, *cuts)


def _fitting(
    q: _Search, features: Features, T: ShapeHandle, F: list
) -> tuple[Features | None, float]:
    """The features as they build the solid, or none, and how far they are from it. A piece of it
    may be made with more than it is; whether that was right the whole tells. What does not fit, or
    only roughly, may do so in another order, or once no side of a cut only touches the solid: where
    one is tangent to a cone, nothing was cut."""
    if T is not q.S:
        return features, 0.0

    def built(make: Callable[[], Features | None]) -> tuple[Features | None, float]:
        if (way := make()) is None:
            return None, math.inf
        return way, quick_distance(rebuilt(named(list(way)), None, q.tol), T, q.tol)

    best: tuple[Features | None, float] = None, math.inf
    for make in (
        lambda: features,
        lambda: _in_touch(features, q.tol),
        lambda: with_room(named(list(features)), T, F, q.tol, q.over),
    ):
        found, _ = tried("history_directions", built, make)
        if found is not None and found[1] < min(best[1], ROUGH * q.tol):
            best = found
        if best[1] <= SMALL * q.tol:
            break
    return best


def _directly(S: ShapeHandle, F: list, E: list, tol: float, over) -> list[Features]:
    """Prisms along one direction, every one that will do, or a revolution."""
    plans, _ = layered(S, F, tol, over, every_way=True)
    if not plans:
        turned, _ = PP.revolution(F, E, tol, same_surface)
        plans = [] if turned is None else [(turned,)]
    fewest = min(map(len, plans), default=0)
    return [p for p in plans if len(p) == fewest and _gives(p, S, tol)]


def _is_cut(f: HistoryFeature) -> bool:
    return f.kind == "hole" or f.params.get("operation") == "cut"


def _sides(*features: HistoryFeature) -> int:
    loops = [loop for f in features if f.sketch for loop in f.sketch.loops]
    return sum(len(loop) for loop in loops if len(loop) > 1)


def _closed(f: HistoryFeature) -> bool:
    return f.params.get("margin") == 0.0


def _all_placed(q: _Search, way: Features, cut: bool) -> Features:
    """Each feature drawn where it stands or where it opens."""
    return tuple(
        f if f.kind == "hole" else placed(f, q.S, cut or _is_cut(f), q.thin) for f in way
    )


def _ways(q: _Search, piece: _Piece) -> list[Features]:
    """What makes a piece without a split, every way."""
    if piece.key not in q.ways:
        name = f"piece {', '.join(map(str, piece.key[:2]))} of {len(piece.F)} faces"
        ways, _ = tried("history_directions", by_name, name, lambda: _made_with(q, piece))
        if q.over():  # there may be more
            return ways or []
        q.ways[piece.key] = ways or []
    return q.ways[piece.key]


def _made_with(q: _Search, piece: _Piece) -> list[Features]:
    how = (piece.solid, q.S, piece.F, piece.E, piece.cut, q.tol, q.thin, q.over)
    ways = _directly(piece.solid, piece.F, piece.E, q.tol, q.over)
    if piece.cut:  # what is cut from a cut would stay
        ways = [w for w in ways if not any(map(_is_cut, w))]
    ways = [_all_placed(q, w, piece.cut) for w in ways]
    if not ways or (piece.cut and all(len(w) > 1 or _closed(w[0]) for w in ways)):
        ways += holding_prisms(*how)
    return ways or holding_revolution(*how)


def _split(q: _Search, piece: _Piece, depth: int, room: int) -> list[Features]:
    """A piece as a base of its own and what that leaves."""
    tried_with, found = q.splits.get((piece.key, depth), (-1, []))
    if not found and room > tried_with:
        ways = _composed(q, piece.solid, piece.F, piece.E, piece.cut, depth, room)
        there = (tried("history_directions", _all_placed, q, w, piece.cut)[0] for w in ways)
        found = [w for w in there if w]
        if not q.over():  # else there may be more
            q.splits[piece.key, depth] = room, found
    return found


def _chosen(ways: list[Features], room: int) -> Features:
    """Of the ways to make a piece that have ``room`` the one with the fewest features, and of
    these the one with the fewest cuts that are open nowhere: a slot is cut from outside."""
    fit = [(len(w), sum(map(_closed, w)), k, w) for k, w in enumerate(ways) if len(w) <= room]
    return min(fit, key=lambda c: c[:3])[3] if fit else ()


def _is_made(q: _Search, piece: _Piece, made: dict[int, Features]) -> bool:
    """Has a feature made a piece with another one? A countersink has six corners of a socket, and
    a slanted boss may end below the plate that it stands on."""
    alike = [f for part in made.values() for f in part if f.sketch and _is_cut(f) == piece.cut]
    how = (piece.solid, piece.E, q.S, piece.cut, q.tol, q.thin)
    return any(tried("history_directions", off, _as_new(f), *how)[0] is not None for f in alike)


def _as_new(f: HistoryFeature) -> HistoryFeature:
    return replace(f, params={k: v for k, v in f.params.items() if k != "operation"})


def _with_pieces(q: _Search, start: _Start, cut: bool, deep: int, most: int) -> Features | None:
    """A base and at most ``most`` features in all that make what it leaves. The piece with the
    most faces comes first: if one cannot be made, it is that."""
    pieces = [_Piece.of(p, cut) for p in start.more] + [_Piece.of(p, True) for p in start.less]
    made: dict[int, Features] = {}
    for k in sorted(range(len(pieces)), key=lambda k: -len(pieces[k].F)):
        room, piece = most - 1 - sum(map(len, made.values())), pieces[k]
        if _is_made(q, piece, made):
            continue
        if room < 1 or q.over():
            return None
        ways = _ways(q, piece)
        if not ways and deep:
            ways = _split(q, piece, deep, room)
        made[k] = _chosen(ways, room)
        if not made[k]:
            return None
    return (start.base, *(f for k in sorted(made) for f in made[k]))


@dataclass(frozen=True, slots=True)
class _Weight:
    """How hard a history is to change, by its features. A shaft with two flats is easier than a
    round bar with a flat one joined to it: a turned blank from which all others are cut counts for
    nothing. Of an eccentric that is not so, where a crescent is added and another one cut. Of two
    turned blanks with as many features the one that is nearer to the solid is better: thin ribs
    are added to it, not the room between them cut. Of a piece there is no blank, and the fewest
    sides are best, where a circle has none: a slot between two flats was a cut of ten sides, with
    the other half of each flat below it."""

    features: int
    turned: bool
    easy: bool
    rest: float

    @classmethod
    def of(cls, start: _Start, features: Features) -> _Weight:
        easy = start.turned and all(map(_is_cut, features[1:]))
        rest = start.moved if start.turned else _sides(*features)
        return cls(len(features), start.turned, easy, rest)

    def beats(self, other: _Weight) -> bool:
        if self.turned == other.turned:
            return (self.features, self.rest) < (other.features, other.rest)
        return self.features - self.easy < other.features - other.easy + self.turned

    def room(self, start: _Start, piece: bool) -> int:
        """How many features a history from another base may have to be better."""
        if start.turned == self.turned:
            own = start.moved if self.turned else _sides(start.base)
            return self.features - (not (own < self.rest and (piece or self.turned)))
        return self.features + (not start.more) if start.turned else self.features - self.easy - 1


def _composed(
    q: _Search, T: ShapeHandle, F: list, E: list, cut: bool, depth: int, most: int
) -> list[Features]:
    """At most ``most`` features that make ``T``, the solid or a piece of it (or of what is
    ``cut`` from it): a base and what is added and cut, with less than ``depth`` splits of a
    piece. Of a piece that one prism makes every way in which it does. What differs from the solid
    by a good part of the tolerance, like a blank with the outline of a rib that a section did not
    go through at its middle, counts only if there is nothing else. Where nothing is found, a base
    whose share of the time was too small gets what is left."""
    best: tuple[_Weight, Features] | None = None
    rough: Features | None = None
    if len(F) > MAX_FACES:
        return []
    starts, made = _starts(q, T, F, E, cut), set()
    if T is not q.S and (alone := [(s.base,) for s in starts if not s.pieces]):
        return alone
    ways = [(s.cost + SPLIT * deep, k, deep) for k, s in enumerate(starts) for deep in range(depth)]
    for share in (q.for_one, lambda: q):
        cut_short = []
        for way in sorted(ways):
            _, k, deep = way
            room = most if best is None else min(best[0].room(starts[k], T is not q.S), most)
            if k in made or (best is not None and starts[k].pieces + (deep > 0) >= room):
                continue  # each piece takes a feature, and one that is split takes two
            own = share()
            found, _ = tried("history_directions", _with_pieces, own, starts[k], cut, deep, room)
            if found is not None:
                made.add(k)
                fits, by = _fitting(q, found, T, F)
                if fits and by <= SMALL * q.tol:
                    weight = _Weight.of(starts[k], fits)
                    best = (weight, fits) if best is None or weight.beats(best[0]) else best
                elif fits and (rough is None or len(fits) < len(rough)):
                    rough = fits
            elif own.over():
                cut_short.append(way)
        if best or rough or q.over():
            break
        ways = cut_short
    return [best[1]] if best else [w for w in (rough,) if w]


def in_directions(
    S: ShapeHandle, F: list, E: list, tol: float, over: Callable[[], bool]
) -> Features:
    """The features of ``S`` as prisms in several directions, or none. That it is no solid of
    prisms along one is known already. Raises ``TimeoutError`` where nothing was found within
    ``SECONDS``."""
    if no_prism(S, F, E, tol):
        return ()
    q = _Search(S, tol, over, Deadline.after(SECONDS))
    found = _composed(q, S, F, E, False, DEPTH, MOST)
    if not found and q.clock.over():
        raise TimeoutError(f"the search was stopped after {SECONDS:.0f} s")
    return named(list(found[0])) if found else ()


def turned_instead(
    S: ShapeHandle, F: list, E: list, tol: float, over: Callable[[], bool], prisms: Features
) -> Features:
    """A turned blank and cuts that make what ``prisms`` make, with fewer features, or with as many
    where a prism has been added: the diameter of a shaft with a flat is there twice."""
    most = len(prisms) - all(map(_is_cut, prisms[1:]))
    if most < 2 or turning_axis(F, tol) is None:
        return ()
    q = _Search(S, tol, over, Deadline.after(INSTEAD_S), only_turned=True)
    found = _composed(q, S, F, E, False, DEPTH, most)
    return named(list(found[0])) if found else ()


__all__ = ["in_directions", "no_prism", "turned_instead"]
