"""A solid of prisms in several directions.

A prism in one direction is the base: a section of the solid over its own height or over the whole
of it. What the solid has more than the base and what it has less are solids themselves. Each is
taken as prisms along a direction of its own (``parametric_slabs``) or as a body of revolution,
or, where it is neither, split in the same way once more: ``DEPTH`` levels. The former are added,
the latter cut.

Of the bases that fit the volume best those are followed up that leave the fewest pieces; the
history with the fewest features is the result. One base more is the solid as it was turned: its
largest section by a half plane through the axis that most of its surface is about, once around.

Not every solid is made of these: ``no_prism`` names the faces that belong to none, a blend or a
freeform wall that runs along no planar face's normal, or a turned cone that a flat goes through,
before any time is spent on it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from ..ir.history import HistoryFeature, Sketch
from ..kernel import ShapeHandle
from ..kernel.cut_reach import span_along
from ..kernel.feature_geom import describe_solid
from ..kernel.guard import tried
from ..kernel.leftover import leftover
from ..kernel.queries import volume
from ..kernel.sections import half_section, leaning, outlines, section
from . import parametric_profile as PP
from .parametric_check import rebuilt, volume_differs
from .parametric_cuts import placed
from .parametric_features import PARALLEL, same_surface
from .parametric_frame import Frame, across, clean_point, unit
from .parametric_loops import loop_of
from .parametric_profile import ACROSS
from .parametric_slabs import (
    WIDTH_MM,
    WIDTH_SHARE,
    heights_across,
    layered,
    named,
    normals,
    prism_of,
)
from .workclock import Deadline

DEPTH = 2
SECONDS = 25.0  # of the time that is left
MOST = 12  # features: a longer history is no better than the imported body
MAX_FACES = 150  # booleans of larger solids take seconds
MAX_HEIGHTS = 9  # a direction with more steps than this is no base's
GUESSES = 14  # bases whose differences from the solid are computed
FOLLOWED = 5  # ... and of these, how many are followed up
TURNED_SHARE = 0.3  # of the surface about one axis: the solid may have been turned
HALVES = np.radians(np.arange(7.0, 367.0, 30.0))  # where a flat or a slot may be in the way
SMOOTH_DEG = 0.1  # between two faces that go on in each other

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


# -- which solids ----------------------------------------------------------------------------
def _turning_axis(F: list, tol: float) -> tuple[np.ndarray, np.ndarray] | None:
    """A point and the direction of the axis that most of the surface is about, if it is much."""
    best, most = None, TURNED_SHARE * sum(f.area for f in F)
    for o, a in PP.axes_of(F, tol):
        about = sum(f.area for f in F if f.kind != "plane" and PP.turns_about(f, o, a, tol))
        if about > most:
            best, most = (clean_point(o - (o @ a) * a), a), about
    return best


def _goes_around(f, E: list) -> bool:
    """Is every edge of a face a whole circle (or its seam)?"""
    return all(
        E[e].seam or E[e].degenerate or np.linalg.norm(E[e].points[0] - E[e].points[-1]) < 1e-6
        for e in f.edges
    )


def _cut_through(f, E: list, a: np.ndarray, tol: float) -> bool:
    """Is a cone, a ball or a ring about the axis ``a`` cut by something that was not turned? What
    is missing there has the same round face, so that it is neither a prism nor turned itself: in
    a part with 31 faces the search for it took 27 s."""
    if f.kind not in ("cone", "sphere", "torus"):
        return False
    for e in (E[k] for k in f.edges):
        whole = e.seam or e.degenerate or np.linalg.norm(e.points[0] - e.points[-1]) < 1e-6
        if not whole and not e.normal_angle_deg < SMOOTH_DEG and np.ptp(e.points @ a) > tol:
            return True
    return False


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
    ways, axis = _prism_ways(F), _turning_axis(F, tol)
    out = []
    for f in F:
        if axis is not None and PP.turns_about(f, *axis, tol):
            fine = not _cut_through(f, E, axis[1], tol)
        elif f.kind == "other":
            fine = any(leaning(S, f.index, d) < ACROSS for d in ways)
        else:
            fine = any(_caps(f, d) or _runs(f, d) for d in ways) or _goes_around(f, E)
        if not fine:
            out.append(f)
    return out


# -- bases -----------------------------------------------------------------------------------
def _turned_guess(S: ShapeHandle, F: list, tol: float) -> HistoryFeature | None:
    """The solid as it was turned."""
    axis = _turning_axis(F, tol)
    if axis is None:
        return None
    foot, z = axis
    x0, cuts = across(z), []
    for angle in HALVES:
        x = np.cos(angle) * x0 + np.sin(angle) * np.cross(z, x0)
        half = half_section(S, foot, z, x)
        if len(half.faces) == 1:
            cuts.append((round(half.area, 6), -len(cuts), half, x))
    if not cuts:
        return None
    _, _, half, x = max(cuts, key=lambda q: q[:2])
    frame = Frame.through(foot, np.cross(x, z), x)
    loops = tuple(loop_of(run, frame, tol) for run in outlines(half))
    params = {"axis_point": foot.tolist(), "axis_direction": z.tolist(), "angle_deg": 360.0}
    return HistoryFeature("", "revolve", params, Sketch(frame.plane(), loops))


def _guesses(S: ShapeHandle, F: list, tol: float) -> list[Callable[[], HistoryFeature]]:
    """Bases from the sections between the planar faces, those of the solid's volume first. A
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
    return [lambda: _turned_guess(S, F, tol), *prisms[:GUESSES]]


def _starts(S: ShapeHandle, F: list, tol: float, thin: float, over) -> list[_Start]:
    out = []
    for make in _guesses(S, F, tol):
        if over():
            break

        def start(make=make) -> _Start | None:
            guess = make()
            if guess is None:
                return None
            base = replace(guess, id="B1")
            B = rebuilt((base,), None, tol)
            return _Start(base, leftover(S, B, thin), leftover(B, S, thin))

        got, _ = tried("history_directions", start)
        if got is not None and got.cost()[0] < MOST:
            out.append(got)
    return sorted(out, key=_Start.cost)[:FOLLOWED]


def _gives(features: Features, S: ShapeHandle, tol: float) -> bool:
    """Do the features build ``S``, as far as its volume tells?"""
    got, _ = tried("history_directions", rebuilt, named(list(features)), None, tol)
    return got is not None and not volume_differs(got, S, tol)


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


def _part(
    piece: ShapeHandle, S: ShapeHandle, cut: bool, tol: float, depth: int, room: int, over
) -> Features | None:
    """What makes a ``piece`` that is added to give ``S``, or ``cut`` from it. Of several ways
    the one with the fewest cuts that are open nowhere: a slot is cut from outside."""
    F, E = describe_solid(piece)
    ways = _directly(piece, F, E, tol, over)
    if not ways and depth > 0:
        split = _composed(piece, F, tol, depth, room, over)
        ways = [] if split is None else [split]
    if cut:  # what is cut from a cut would stay
        ways = [w for w in ways if not any(map(_is_cut, w))]
    thin, found = _thin(tol), []
    for way in ways:
        made = [f if f.kind == "hole" else placed(f, S, cut or _is_cut(f), thin) for f in way]
        closed = sum(f.params.get("margin") == 0.0 for f in made)
        found.append((closed, len(found), tuple(made)))
    if not found or len(found[0][2]) > room:
        return None
    return min(found, key=lambda q: q[:2])[2]


def _thin(tol: float) -> float:
    return max(WIDTH_SHARE * tol, WIDTH_MM)


def _composed(
    S: ShapeHandle, F: list, tol: float, depth: int, most: int, over: Callable[[], bool]
) -> Features | None:
    """A history of at most ``most`` features for ``S``: a base and what is added and cut."""
    best: Features | None = None
    if len(F) > MAX_FACES:
        return None
    for start in _starts(S, F, tol, _thin(tol), over):
        features: Features | None = (start.base,)
        for piece, cut in [(p, False) for p in start.more] + [(p, True) for p in start.less]:
            room = (most if best is None else len(best) - 1) - len(features)
            part = None
            if room > 0 and not over():
                part = _part(piece, S, cut, tol, depth - 1, room, over)
            if part is None:
                features = None
                break
            features += part
        if features is not None and _gives(features, S, tol):
            best = features
    return best


def in_directions(
    S: ShapeHandle, F: list, E: list, tol: float, over: Callable[[], bool]
) -> Features:
    """The features of ``S`` as prisms in several directions, or none. That it is no solid of
    prisms along one is known already."""
    if no_prism(S, F, E, tol):
        return ()
    clock = Deadline.after(SECONDS)
    found = _composed(S, F, tol, DEPTH, MOST, lambda: clock.over() or over())
    return () if found is None else named(list(found))


__all__ = ["in_directions", "no_prism"]
