"""The blank that a part was turned from: bodies of revolution to begin a history with."""

from __future__ import annotations

import numpy as np

from ..ir.history import HistoryFeature, Segment, Sketch
from ..kernel import ShapeHandle
from ..kernel.sections import half_section, outlines
from . import parametric_profile as PP
from .parametric_frame import Frame, across, clean_point
from .parametric_loops import loop_of

TURNED_SHARE = 0.2  # of the surface about one axis: the solid may have been turned
HALVES = np.radians(np.arange(7.0, 367.0, 30.0))  # not where a flat or a slot is likely
LEVEL_MM = 1e-6  # two points of an outline are as high

Loop = tuple[Segment, ...]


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


def _level(s: Segment) -> bool:
    return s.kind == "line" and abs(s.start[1] - s.end[1]) < LEVEL_MM


def _reach(chain: Loop) -> float:
    return sum((s.end[0] + s.start[0]) * abs(s.end[1] - s.start[1]) for s in chain)


def to_the_axis(loop: Loop) -> Loop:
    """The outline of a half section (its first coordinate is the radius) with all that lies
    between it and the axis: a slot through the middle took that from the blank, and no section
    shows it."""
    corners = [s.start for s in loop]
    ends = []
    for level in (max(v for _, v in corners), min(v for _, v in corners)):
        as_high = [p for p in corners if abs(p[1] - level) < LEVEL_MM]
        ends.append(corners.index(min(as_high, key=lambda p: p[0])))
    a, b = ends
    outside = max(((loop[i:j] if i < j else loop[i:] + loop[:j]) for i, j in ((a, b), (b, a))),
                  key=_reach)  # fmt: skip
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


def _angles(F: list, foot: np.ndarray, z: np.ndarray, x: np.ndarray, tol: float) -> list[float]:
    """All around, and where the largest turned faces are: between flats little is left of one."""
    faces = [f for f in F if f.kind != "plane" and PP.turns_about(f, foot, z, tol)]
    faces.sort(key=lambda f: -f.area)
    arms = [f.point - foot for f in faces[: len(HALVES)]]
    return [*HALVES, *(float(np.arctan2(v @ np.cross(z, x), v @ x)) for v in arms)]


def turned_guesses(S: ShapeHandle, F: list, tol: float) -> list[HistoryFeature]:
    """The solid as it was turned: its largest section through the axis, whole where a slot is
    not, and the one that it shows most often, beside what stands on it; each as it is and
    without the hollow about the axis."""
    axis = turning_axis(F, tol)
    if axis is None:
        return []
    foot, z = axis
    x0, cuts = across(z), []
    for angle in _angles(F, foot, z, x0, tol):
        x = np.cos(angle) * x0 + np.sin(angle) * np.cross(z, x0)
        half = half_section(S, foot, z, x)
        if len(half.faces) == 1:
            cuts.append((round(half.area, 6), half, x))
    if not cuts:
        return []
    areas, out = [area for area, *_ in cuts], []
    often = max(areas, key=lambda area: (areas.count(area), area))
    for wanted in dict.fromkeys((max(areas), often)):
        _, half, x = cuts[areas.index(wanted)]
        plane = (frame := Frame.through(foot, np.cross(x, z), x)).plane()
        loops = tuple(loop_of(run, frame, tol) for run in outlines(half))
        params = {"axis_point": foot.tolist(), "axis_direction": z.tolist(), "angle_deg": 360.0}
        drawn = [loops]
        if len(loops[0]) > 1:
            blank = to_the_axis(loops[0])
            if {s.start for s in blank} != {s.start for s in loops[0]}:
                drawn.append((blank,))
        out += [HistoryFeature("", "revolve", params, Sketch(plane, how)) for how in drawn]
    return out


__all__ = ["to_the_axis", "turned_guesses", "turning_axis"]
