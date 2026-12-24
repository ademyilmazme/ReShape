"""The border of a plane section as a sketch loop: exact lines and arcs, splines for the rest.

A run of neighbouring curves on one line or circle becomes one segment, and the corner between two
of them is where the exact curves meet (``parametric_profile.meeting``). What is neither is fitted
by cubic splines (``geometry.curvefit``) to ``FIT_SHARE`` of the tolerance, with as few poles as
that takes, one from kink to kink. A border that is one smooth curve throughout is fitted as a
whole and then cut into two splines that go on into each other, at its two ends the long way: of an
aerofoil these are the leading and the trailing edge, and beginning there took 141 poles, beginning
beside them 222. CAD systems want a closed spline profile in at least two parts.
"""

from __future__ import annotations

import numpy as np

from ..geometry.bcurve import Curve, insert_knots
from ..geometry.curvefit import fit_curve
from ..ir.history import Segment
from ..kernel.sections import SectionCurve
from .parametric_frame import Frame, plain, unit
from .parametric_profile import Trace, meeting, profile_segment

FIT_SHARE = 0.1  # of the tolerance: how close a spline follows the section
SAME_SHARE = 0.2  # ... and how close two curves are that are one
KINK_DEG = 8.0  # the points of a smooth curve turn by at most one degree from chord to chord
CORNER_MM = 1e-9  # a segment shorter than this is none


def _trace(c: SectionCurve, frame: Frame) -> Trace:
    if c.kind == "line":
        a, b = frame.uv(c.points[[0, -1]])
        return ("line", a, unit(b - a))
    if c.kind == "circle":
        return ("circle", frame.uv(c.center), float(c.radius))
    return ("spline", None, None)


def _go_on(a: Trace, b: Trace, points: np.ndarray, within: float) -> bool:
    """Is ``b`` with these ``points`` the same line or circle as ``a``?"""
    if a[0] != b[0]:
        return False
    if a[0] == "line":
        off = points - a[1]
        return bool(np.abs(off[:, 0] * a[2][1] - off[:, 1] * a[2][0]).max() <= within)
    if a[0] == "circle":
        return abs(a[2] - b[2]) <= within and float(np.linalg.norm(a[1] - b[1])) <= within
    return True  # splines go on until the next line or circle


def _runs(curves: list[SectionCurve], frame: Frame, within: float) -> list[list[tuple]]:
    """The curves in runs of one line, one circle or splines: (trace, points, length) each."""
    items = [(_trace(c, frame), frame.uv(c.points), c.length) for c in curves]
    runs: list[list[tuple]] = []
    for item in items:
        if runs and _go_on(runs[-1][-1][0], item[0], item[1], within):
            runs[-1].append(item)
        else:
            runs.append([item])
    if len(runs) > 1 and _go_on(runs[-1][-1][0], runs[0][0][0], runs[0][0][1], within):
        runs[0] = runs.pop() + runs[0]
    return runs


def _joined(run: list[tuple]) -> np.ndarray:
    points = np.vstack([p if k == 0 else p[1:] for k, (_, p, _) in enumerate(run)])
    step = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return points[np.r_[True, step > CORNER_MM]]


def _middle(points: np.ndarray) -> np.ndarray:
    """The point halfway along."""
    way = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    return np.array([np.interp(0.5 * way[-1], way, points[:, k]) for k in (0, 1)])


# -- splines ---------------------------------------------------------------------------------
def _turns(points: np.ndarray, closed: bool) -> np.ndarray:
    """By how many degrees the line of points turns at each of them (0 at the ends of an open
    one)."""
    p = np.vstack([points[-2], points]) if closed else np.vstack([points[0], points])
    d = np.diff(np.vstack([p, points[1] if closed else points[-1]]), axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1), 1e-300)[:, None]
    return np.degrees(np.arccos(np.clip((d[1:] * d[:-1]).sum(1), -1.0, 1.0)))


def _segment(poles: np.ndarray, flat: np.ndarray, degree: int, deviation: float) -> Segment:
    knots, times = np.unique(flat, return_counts=True)
    points = tuple(plain(p[:2]) for p in poles)
    return Segment("spline", points[0], points[-1], degree=degree, poles=points,
                   knots=plain(knots), multiplicities=tuple(int(m) for m in times),
                   deviation_mm=float(deviation))  # fmt: skip


def _fitted(points: np.ndarray, within: float, in_two: bool) -> list[Segment]:
    """One spline through ``points`` with its ends on the first and last of them, or two that go
    on into each other at the point farthest from there."""
    fit = fit_curve(np.c_[points, np.zeros(len(points))], within)
    if fit is None:
        raise ValueError("a spline without a length")
    p, knots, poles = fit.degree, fit.knots, fit.poles
    poles[[0, -1], :2] = points[[0, -1]]  # not only to round-off: neighbours share these ends
    if not in_two:
        return [_segment(poles, knots, p, fit.max_dev)]
    x = float(fit.params[np.argmax(np.linalg.norm(points - points[0], axis=1))])
    near = np.abs(knots - x) <= 1e-6 * float(knots[-1] - knots[0])
    x = float(knots[near][0]) if near.any() else x
    whole = insert_knots(Curve(poles, np.ones(len(poles)), knots, p), [x] * (p - int(near.sum())))
    at = int(np.searchsorted(whole.knots, x, side="left"))
    return [
        _segment(whole.poles[:at], np.r_[whole.knots[: at + p], x], p, fit.max_dev),
        _segment(whole.poles[at - 1 :], np.r_[x, whole.knots[at:]], p, fit.max_dev),
    ]


def _splines(points: np.ndarray, closed: bool, within: float) -> list[Segment]:
    """Splines from kink to kink."""
    turns = _turns(points, closed)
    if closed:
        first = int(np.argmax(turns[:-1]))
        if turns[first] <= KINK_DEG:  # smooth throughout: begin at an end the long way
            off = points[:-1] - points[:-1].mean(0)
            first = int(np.argmin(off @ np.linalg.svd(off, full_matrices=False)[2][0]))
        points = np.vstack([points[first:-1], points[: first + 1]])
        turns = np.r_[turns[first:-1], turns[: first + 1]]
    cuts = [0, *(int(k) for k in np.flatnonzero(turns[1:-1] > KINK_DEG) + 1), len(points) - 1]
    in_two = closed and len(cuts) == 2
    return [s for a, b in zip(cuts[:-1], cuts[1:], strict=True)
            for s in _fitted(points[a : b + 1], within, in_two)]  # fmt: skip


# -- loops -----------------------------------------------------------------------------------
def loop_of(curves: list[SectionCurve], frame: Frame, tol: float) -> tuple[Segment, ...]:
    """The closed border ``curves`` as segments in the sketch plane ``frame``."""
    runs = _runs(curves, frame, SAME_SHARE * tol)
    traces = [max(run, key=lambda item: item[2])[0] for run in runs]
    borders = [_joined(run) for run in runs]
    if len(runs) == 1:
        if traces[0][0] == "spline":
            return tuple(_splines(borders[0], True, FIT_SHARE * tol))
        if traces[0][0] == "line":
            raise ValueError("a border of a single line")
        return (Segment("circle", center=plain(traces[0][1]), radius=traces[0][2]),)
    n = len(runs)
    corners = [
        borders[j][0] if "spline" in (traces[j - 1][0], traces[j][0])
        else meeting(traces[j - 1], traces[j], borders[j][0], tol)
        for j in range(n)
    ]  # fmt: skip
    out: list[Segment] = []
    for j in range(n):
        a, b = corners[j], corners[(j + 1) % n]
        if traces[j][0] == "spline":
            out += _splines(np.vstack([a, borders[j][1:-1], b]), False, FIT_SHARE * tol)
        elif np.linalg.norm(b - a) > CORNER_MM:
            out.append(profile_segment(traces[j], a, b, _middle(borders[j])))
    return tuple(out)


__all__ = ["loop_of"]
