"""The blank that a part was turned from: bodies of revolution to begin a history with, or to make
a piece of it with, as the countersink of a socket."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..ir.history import HistoryFeature, Segment, Sketch
from ..kernel import ShapeHandle
from ..kernel.guard import tried
from ..kernel.sections import SectionCurve, half_section, outlines
from . import parametric_profile as PP
from .parametric_features import same_surface
from .parametric_frame import Frame, across, clean_point, unit
from .parametric_loops import loop_of
from .parametric_outline import Loop, at
from .parametric_profile import ACROSS

TURNED_SHARE = 0.2  # of the surface about one axis: the solid may have been turned
HALVES = np.radians(np.arange(7.0, 367.0, 30.0))  # not where a flat or a slot is likely
MOST_WAYS = 12  # ... and as many where faces, corners and walls say
LEVEL_MM = 1e-6  # two points of an outline are as high
SAME_AREA = 1e-4  # two sections show the same
ON_SHARE = 0.2  # of the tolerance: a wall of the section lies on a turned face


def turning_axis(F: list, tol: float) -> tuple[np.ndarray, np.ndarray] | None:
    """A point and the direction of the axis that most of the surface is about, if it is much. A
    sphere has none of its own."""
    best, most = None, TURNED_SHARE * sum(f.area for f in F)
    for o, a in PP.axes_of(F, tol):
        about = [f for f in F if f.kind != "plane" and PP.turns_about(f, o, a, tol)]
        share = sum(f.area for f in about)
        if share > most and any(f.kind != "sphere" for f in about):
            best, most = (clean_point(o - (o @ a) * a), a), share
    return best


def part_of_a_turn(f, F: list, E: list, foot: np.ndarray, z: np.ndarray, tol: float) -> float:
    """How far around an axis a face goes, with those on the same surface: 1.0 is all around."""
    x, total = across(z), 0.0
    for g in (g for g in F if same_surface(f, g, tol)):
        v = np.vstack([E[e].points for e in g.edges] or [g.point]) - foot
        angles = np.sort(np.arctan2(v @ np.cross(z, x), v @ x))
        gaps = np.diff(np.append(angles, angles[0] + 2.0 * np.pi))
        total += 1.0 - float(gaps.max()) / (2.0 * np.pi)
    return total


# -- outlines of a half section (the first coordinate is the radius) -------------------------
def _level(s: Segment) -> bool:
    return s.kind == "line" and abs(s.start[1] - s.end[1]) < LEVEL_MM


def _to_axis(chain: Loop) -> float:
    """Twice the area between the sides of a chain and the axis."""
    p = np.array([at(s, x)[0] for s in chain for x in np.linspace(0.0, 1.0, 9)])
    return abs(float(((p[1:, 0] + p[:-1, 0]) * np.diff(p[:, 1])).sum()))


def _two_sides(loop: Loop) -> tuple[Loop, Loop]:
    """An outline from its highest level to its lowest: the way outside and the way next to the
    axis."""
    corners = [s.start for s in loop]
    ends = []
    for level in (max(v for _, v in corners), min(v for _, v in corners)):
        as_high = [p for p in corners if abs(p[1] - level) < LEVEL_MM]
        ends.append(corners.index(min(as_high, key=lambda p: p[0])))
    a, b = ends
    ways = [(loop[i:j] if i < j else loop[i:] + loop[:j]) for i, j in ((a, b), (b, a))]
    ways.sort(key=_to_axis)
    return ways[1], ways[0]


def to_the_axis(loop: Loop) -> Loop:
    """The outline of a half section with all that lies between it and the axis: a slot through the
    middle took that from the blank, and no section shows it."""
    outside, _ = _two_sides(loop)
    first, last, out = outside[0], outside[-1], list(outside)
    begin, end = ((0.0, p[1]) if p[0] > LEVEL_MM else p for p in (first.start, last.end))
    if _level(last):
        out[-1] = Segment("line", last.start, end)
    elif end != last.end:
        out.append(Segment("line", last.end, end))
    if _level(first):
        out[0] = Segment("line", begin, first.end)
    elif begin != first.start:
        out.insert(0, Segment("line", begin, first.start))
    return (*out, Segment("line", end, begin))


def _lies_on(p: np.ndarray, f, E: list, foot: np.ndarray, z: np.ndarray, off: float) -> bool:
    """Is a point of a half section on a face that turns about the axis?"""
    if (trace := PP._meridian(f, foot, z)) is None:
        return False
    kind, a, b = trace
    if kind == "line":
        away = abs(float((p - a) @ np.array([-b[1], b[0]])))
    else:
        away = abs(math.dist(p, a) - b)
    high = np.concatenate([(E[e].points - foot) @ z for e in f.edges] or [[(f.point - foot) @ z]])
    return away <= off and high.min() - off <= p[1] <= high.max() + off


def _hollow_is_turned(
    loop: Loop, F: list, E: list, foot: np.ndarray, z: np.ndarray, tol: float
) -> bool:
    """Do the walls next to the axis turn about it? A hexagon socket shows a bore of any size
    between its flats and its corners, and that is none."""
    turned = [f for f in F if f.kind != "plane" and PP.turns_about(f, foot, z, tol)]
    for s in _two_sides(loop)[1]:
        p, _ = at(s, 0.5)
        if p[0] > LEVEL_MM and not _level(s):
            if not any(_lies_on(p, f, E, foot, z, ON_SHARE * tol) for f in turned):
                return False
    return True


# -- where to cut ----------------------------------------------------------------------------
def _farthest(E: list, foot: np.ndarray, z: np.ndarray, tol: float) -> list[np.ndarray]:
    """Arms from the axis to the ends of edges, the longest first, one of those that are as long
    and as high."""
    arms: dict[tuple, np.ndarray] = {}
    for p in (p for e in E if not e.degenerate for p in e.points[[0, -1]]):
        v = p - foot
        out = float(np.linalg.norm(v - (v @ z) * z))
        if out > tol:
            arms.setdefault((-round(out / tol), round(v @ z / tol)), v)
    return [arms[k] for k in sorted(arms)]


def _angles(
    F: list, E: list, foot: np.ndarray, z: np.ndarray, x: np.ndarray, tol: float
) -> list[float]:
    """All around; where the largest turned faces are, for between flats little is left of one; at
    the corners that reach the farthest, those of a hexagon; and straight away from the walls of
    flats and slots, where a round end is cut off the farthest from the axis."""
    large = sorted(F, key=lambda f: -f.area)
    faces = [f for f in large if f.kind != "plane" and PP.turns_about(f, foot, z, tol)]
    walls = [unit(f.frame["z"]) for f in large if f.kind == "plane"]
    walls = [n for n in walls if abs(n @ z) < ACROSS]
    arms = [f.point - foot for f in faces[:MOST_WAYS]]
    arms += _farthest(E, foot, z, tol)[:MOST_WAYS]
    arms += [way * n for n in walls[: MOST_WAYS // 2] for way in (1.0, -1.0)]
    out: list[float] = [float(a) for a in HALVES]
    for v in arms:
        angle = math.atan2(v @ np.cross(z, x), v @ x)
        if all(abs(math.remainder(angle - other, 2.0 * math.pi)) > 1e-6 for other in out):
            out.append(angle)
    return out


@dataclass(frozen=True, slots=True, eq=False)
class _Half:
    """A section of one piece from the axis along ``x``."""

    x: np.ndarray
    area: float
    borders: list[list[SectionCurve]]

    def effort(self) -> tuple[int, int, float]:
        curves = [c for run in self.borders for c in run]
        return sum(c.kind == "other" for c in curves), len(curves), -self.area


def _to_try(halves: list[_Half]) -> list[_Half]:
    """The largest of the sections, the one that shows most often, beside what stands on the part,
    and the smallest. Of those that show the same the one with the fewest curves, exact ones
    before others: a patch that a mesh has got another surface for is not in all of them."""
    kinds: list[list[_Half]] = []
    for half in sorted(halves, key=lambda h: -h.area):
        if kinds and kinds[-1][0].area - half.area <= SAME_AREA * half.area:
            kinds[-1].append(half)
        else:
            kinds.append([half])
    often = max(range(len(kinds)), key=lambda k: (len(kinds[k]), -k), default=0)
    wanted = dict.fromkeys((0, often, len(kinds) - 1)) if kinds else ()
    return [min(kinds[k], key=_Half.effort) for k in wanted]


def turned_guesses(S: ShapeHandle, F: list, E: list, tol: float) -> list[HistoryFeature]:
    """The solid as it was turned: sections of one piece through its axis, each without the hollow
    about the axis and, where that was turned as well, as it is."""
    axis = turning_axis(F, tol)
    if axis is None:
        return []
    foot, z = axis
    x0, halves = across(z), []
    for angle in _angles(F, E, foot, z, x0, tol):
        x = math.cos(angle) * x0 + math.sin(angle) * np.cross(z, x0)
        half, _ = tried("half_section", half_section, S, foot, z, x)
        if half is not None and len(half.faces) == 1:
            borders, _ = tried("half_section", outlines, half)
            if borders:
                halves.append(_Half(x, half.area, borders))
    params = {"axis_point": foot.tolist(), "axis_direction": z.tolist(), "angle_deg": 360.0}
    plane = Frame.through(foot, np.cross(x0, z), x0).plane()  # the same for every section

    def drawn(half: _Half) -> list[tuple[Loop, ...]]:
        frame = Frame.through(foot, np.cross(half.x, z), half.x)
        loops = tuple(loop_of(run, frame, tol) for run in half.borders)
        if len(loops[0]) < 2:
            return [loops]
        blank = to_the_axis(loops[0])
        if len(loops) == 1 and {s.start for s in blank} == {s.start for s in loops[0]}:
            return [loops]
        return [loops, (blank,)] if _hollow_is_turned(loops[0], F, E, foot, z, tol) else [(blank,)]

    out = []
    for half in _to_try(halves):
        ways, _ = tried("turned_outline", drawn, half)
        out += [HistoryFeature("", "revolve", params, Sketch(plane, how)) for how in ways or ()]
    return out


__all__ = ["part_of_a_turn", "to_the_axis", "turned_guesses", "turning_axis"]
