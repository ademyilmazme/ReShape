"""A solid of prisms in several directions, or a turned one with something on it or cut from it.

The base is the blank that the solid was turned from, if it was (``parametric_turned``), or a prism
in one direction: a section of the solid over its own height or over the whole of it. What the
solid has more than the base and what it has less are solids themselves, the former added and the
latter cut. Each is taken as prisms along a direction of its own (``parametric_slabs``), as a body
of revolution, or as the prism that holds it, where it ends at a round wall
(``parametric_reach``). A piece that is none of these is split in the same way, and here it does not
matter where a base goes beyond the piece as long as it does no harm to the whole solid.

All bases are tried without such a split, the turned ones before the others and these by the number
of pieces that they leave, and only where that gives nothing with one, ``DEPTH`` levels in all. Of
the histories that one level gives the one with the fewest features is the result, once it has been
built and compared.

Not every solid is made of these: ``no_prism`` names the faces that belong to none, a blend or a
freeform wall that runs along no planar face's normal, before any time is spent on it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from ..ir.history import HistoryFeature
from ..kernel import ShapeHandle
from ..kernel.cut_reach import span_along
from ..kernel.feature_geom import describe_solid
from ..kernel.guard import tried
from ..kernel.leftover import leftover, shared
from ..kernel.queries import area, volume
from ..kernel.sections import leaning, section
from . import parametric_profile as PP
from .parametric_check import deviation, rebuilt, volume_differs
from .parametric_cuts import placed
from .parametric_features import PARALLEL, same_surface
from .parametric_frame import unit
from .parametric_profile import ACROSS
from .parametric_reach import holding_prisms
from .parametric_slabs import (
    WIDTH_MM,
    WIDTH_SHARE,
    heights_across,
    layered,
    named,
    normals,
    prism_of,
)
from .parametric_turned import turned_guesses, turning_axis
from .workclock import Deadline

DEPTH = 2
SECONDS = 25.0  # of the time that is left
MOST = 12  # features: a longer history is no better than the imported body
MAX_FACES = 150  # booleans of larger solids take seconds
MAX_HEIGHTS = 9  # a direction with more steps than this is no base's
GUESSES = 14  # bases whose differences from the solid are computed
FOLLOWED = 5  # ... and of these, how many are followed up, beside those that were turned

Features = tuple[HistoryFeature, ...]


@dataclass(frozen=True, slots=True, eq=False)
class _Start:
    """A base, and what the solid has more and less than it."""

    base: HistoryFeature
    more: list[ShapeHandle]
    less: list[ShapeHandle]

    def cost(self) -> tuple[int, float]:
        pieces = [*self.more, *self.less]
        return len(pieces), sum(volume(p) for p in pieces)


@dataclass(frozen=True, slots=True, eq=False)
class _Search:
    """The solid, until when it is searched, and what is known of its pieces by now: several bases
    leave the same ones."""

    S: ShapeHandle
    tol: float
    over: Callable[[], bool]
    ways: dict[tuple, list[Features]] = field(default_factory=dict)
    splits: dict[tuple, tuple[int, Features | None]] = field(default_factory=dict)

    @property
    def thin(self) -> float:
        return max(WIDTH_SHARE * self.tol, WIDTH_MM)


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
        return cls(solid, cut, F, E, (cut, size, tuple(sorted(ends))))


# -- which solids ----------------------------------------------------------------------------
def _goes_around(f, E: list) -> bool:
    """Is every edge of a face a whole circle (or its seam)?"""
    return all(
        E[e].seam or E[e].degenerate or np.linalg.norm(E[e].points[0] - E[e].points[-1]) < 1e-6
        for e in f.edges
    )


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
            fine = True
        elif f.kind == "other":
            fine = any(leaning(S, f.index, d) < ACROSS for d in ways)
        else:
            fine = any(_caps(f, d) or _runs(f, d) for d in ways) or _goes_around(f, E)
        if not fine:
            out.append(f)
    return out


# -- bases -----------------------------------------------------------------------------------
def _guesses(S: ShapeHandle, F: list, tol: float) -> list[Callable[[], HistoryFeature]]:
    """Prisms from the sections between the planar faces, those of the solid's volume first. A
    section is tried with and without the holes in it."""
    whole, found = volume(S), []
    for d in normals(F):
        caps = [f for f in F if _caps(f, d)]
        low, high = span_along(S, d)
        inside = [h for h in heights_across(caps, d, tol) if low + 0.5 * tol < h < high - 0.5 * tol]
        heights = [low, *inside, high]
        if len(heights) > MAX_HEIGHTS:
            continue
        for a, b in zip(heights[:-1], heights[1:], strict=True):
            cut = section(S, d, 0.5 * (a + b))
            if len(cut.faces) != 1:
                continue
            (piece,) = cut.pieces()
            full = piece.filled()
            for profile in (piece, full) if full.area > piece.area * (1.0 + 1e-9) else (piece,):
                for start, end in {(a, b), (low, high)}:
                    off = abs(profile.area * (end - start) - whole)
                    found.append((off, len(found), (profile, d, start, end, tol)))
    prisms = [lambda how=how: prism_of(*how) for _, _, how in sorted(found, key=lambda q: q[:2])]
    return prisms[:GUESSES]


def _starts(q: _Search, T: ShapeHandle, F: list, cut: bool) -> list[_Start]:
    """Bases for ``T``, the solid or a piece of it (or of what is ``cut`` from it), those that
    were turned first. It does not matter where one goes beyond the piece, as long as it adds
    nothing that the solid has not (or takes nothing that it has)."""
    blanks, out = None, []
    if T is q.S:
        blanks, _ = tried("history_directions", turned_guesses, T, F, q.tol)
    for make in [*(lambda blank=b: blank for b in blanks or ()), *_guesses(T, F, q.tol)]:
        if q.over():
            break

        def start(make=make) -> _Start:
            base = replace(make(), id="B1")
            B = rebuilt((base,), None, q.tol)
            wrong = shared(B, q.S, q.thin) if cut else leftover(B, q.S, q.thin)
            return _Start(base, leftover(T, B, q.thin), wrong)

        got, _ = tried("history_directions", start)
        if got is not None and got.cost()[0] < MOST and not (cut and got.less):
            out.append(got)  # what a cut takes wrongly nothing brings back
    out.sort(key=_Start.cost)
    kinds = [[s for s in out if (s.base.kind == "revolve") is turned] for turned in (True, False)]
    return [*kinds[0], *kinds[1][:FOLLOWED]]


def _gives(features: Features, S: ShapeHandle, tol: float) -> bool:
    """Do the features build ``S``, as far as its volume tells?"""
    got, _ = tried("history_directions", rebuilt, named(list(features)), None, tol)
    return got is not None and not volume_differs(got, S, tol)


def _fits(q: _Search, features: Features, T: ShapeHandle) -> bool:
    """Do the features build the solid? A piece of it may be made with more than it is; whether
    that was right the whole tells."""
    if T is not q.S:
        return True

    def differs() -> str:
        return deviation(rebuilt(named(list(features)), None, q.tol), T, q.tol)

    return tried("history_directions", differs)[0] == ""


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


def _ways(q: _Search, piece: _Piece) -> list[Features]:
    """What makes a piece without a split, every way."""
    if piece.key not in q.ways:
        ways = _directly(piece.solid, piece.F, piece.E, q.tol, q.over)
        if piece.cut:  # what is cut from a cut would stay
            ways = [w for w in ways if not any(map(_is_cut, w))]
        q.ways[piece.key] = ways or holding_prisms(
            piece.solid, q.S, piece.F, piece.E, piece.cut, q.tol, q.thin, q.over
        )
    return q.ways[piece.key]


def _split(q: _Search, piece: _Piece, depth: int, room: int) -> list[Features]:
    """A piece as a base of its own and what that leaves."""
    tried_with, found = q.splits.get((piece.key, depth), (-1, None))
    if found is None and room > tried_with:
        found = _composed(q, piece.solid, piece.F, piece.cut, depth, room)
        q.splits[piece.key, depth] = room, found
    return [] if found is None else [found]


def _chosen(q: _Search, ways: list[Features], cut: bool, room: int) -> Features:
    """Of the ways to make a piece the one with the fewest cuts that are open nowhere: a slot is
    cut from outside; or none, if there is no ``room`` for its features."""
    found = []
    for way in ways:
        made = [f if f.kind == "hole" else placed(f, q.S, cut or _is_cut(f), q.thin) for f in way]
        closed = sum(f.params.get("margin") == 0.0 for f in made)
        found.append((closed, len(found), tuple(made)))
    if not found or len(found[0][2]) > room:
        return ()
    return min(found, key=lambda c: c[:2])[2]


def _with_pieces(q: _Search, start: _Start, cut: bool, deep: int, most: int) -> Features | None:
    """A base and at most ``most`` features in all that make what it leaves."""
    features: Features = (start.base,)
    pieces = [(p, cut) for p in start.more] + [(p, True) for p in start.less]
    for done, (solid, away) in enumerate(pieces):
        room = most - len(features)
        if room < len(pieces) - done or q.over():
            return None
        piece = _Piece.of(solid, away)
        ways = _ways(q, piece)
        if not ways and deep:
            ways = _split(q, piece, deep, room)
        part = _chosen(q, ways, away, room)
        if not part:
            return None
        features += part
    return features


def _composed(
    q: _Search, T: ShapeHandle, F: list, cut: bool, depth: int, most: int
) -> Features | None:
    """At most ``most`` features that make ``T``, the solid or a piece of it (or of what is
    ``cut`` from it): a base and what is added and cut. Without a split of any piece, or where
    that gives nothing with up to ``depth`` levels of them."""
    best: Features | None = None
    if len(F) > MAX_FACES:
        return None
    starts = _starts(q, T, F, cut)
    for deep in range(depth):
        for start in starts:
            found = _with_pieces(q, start, cut, deep, most if best is None else len(best) - 1)
            if found is not None and _fits(q, found, T):
                best = found
        if best is not None:
            break
    return best


def in_directions(
    S: ShapeHandle, F: list, E: list, tol: float, over: Callable[[], bool]
) -> Features:
    """The features of ``S`` as prisms in several directions, or none. That it is no solid of
    prisms along one is known already."""
    if no_prism(S, F, E, tol):
        return ()
    clock = Deadline.after(SECONDS)
    found = _composed(_Search(S, tol, lambda: clock.over() or over()), S, F, False, DEPTH, MOST)
    return () if found is None else named(list(found))


__all__ = ["in_directions", "no_prism"]
