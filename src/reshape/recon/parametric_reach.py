"""Pieces that end at a wall of the body which is not flat.

What a keyway took from a shaft has the shaft's own round surface on top, and the pipe that branches
off another one stands on the round wall of that. Neither is a prism. But a cut may go on outside
of the body, and what is added may begin inside of it. So such a piece is taken with the prism that
holds it: its largest section along a direction, from end to end, provided that this takes nothing
else away, or adds nothing else. The countersink of a hexagon socket, or the chamfer of a nut, is
taken in the same way with the body of revolution that holds it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace

import numpy as np

from ..ir.history import HistoryFeature
from ..kernel import ShapeHandle
from ..kernel.cut_reach import span_along
from ..kernel.guard import tried
from ..kernel.leftover import leftover, shared
from ..kernel.queries import area, volume
from ..kernel.sections import section
from ..kernel.soundings import inside, outside
from .parametric_check import rebuilt
from .parametric_cuts import cut_margin, placed, profile_size
from .parametric_features import PARALLEL
from .parametric_frame import Frame, clean_direction, unit
from .parametric_outline import beside, box, in_space
from .parametric_profile import ACROSS
from .parametric_slabs import normals, prism_of
from .parametric_turned import turned_guesses

HEIGHTS = (0.5, 0.02, 0.98)  # of the sections
MORE_HEIGHTS = (0.2, 0.8, 1e-5, 1.0 - 1e-5)  # ... where those are not the same
WAYS = 6  # directions that are tried
SAME = 1e-6  # of an area
EXACT = 1e-9  # of a volume
ALONG = (0.03, 0.4, 0.97)  # of a prism or of a turn, where points are asked
CLEARLY = 4.0  # times a wafer: so far from a surface a point is on one side

Ways = list[tuple[HistoryFeature, ...]]


def _ways(F: list, E: list) -> list[np.ndarray]:
    """The normals of the planar faces, and the straight edges, the longest first: what a chamfer
    took is a strip with mitred ends, along which no face looks."""
    lines = [e.points[-1] - e.points[0] for e in E if e.kind == "line"]
    lines.sort(key=np.linalg.norm, reverse=True)
    out: list[np.ndarray] = []
    for d in [*normals(F), *(clean_direction(unit(v)) for v in lines)]:
        if all(abs(d @ q) < PARALLEL for q in out):
            out.append(d)
    return out[:WAYS]


def _on_edges(E: list) -> np.ndarray:
    return np.vstack([e.points[[0, len(e.points) // 2, -1]] for e in E if not e.degenerate])


def _sticks_out(f: HistoryFeature, E: list, thin: float) -> bool:
    """Do edges of the piece go beyond the profile? A look at their extents saves booleans."""
    plane = f.sketch.plane
    q = Frame.through(plane.origin, plane.normal, plane.x_dir).uv(_on_edges(E))
    low, high = box(f.sketch.loops[0])
    return bool((q.min(0) < low - thin).any() or (q.max(0) > high + thin).any())


def plainly_wrong(
    f: HistoryFeature, body: ShapeHandle, S: ShapeHandle, cut: bool, thin: float
) -> bool:
    """Do points of the ``body`` of a feature tell already that it would cut something of ``S``,
    or add to it?"""
    points = in_space(f, beside(f.sketch.loops[0], -CLEARLY * thin), ALONG)
    points = points[inside(body, points)]
    return len(points) > 0 and int((inside(S, points) == cut).sum()) > 1


def off(f: HistoryFeature, piece: ShapeHandle, E: list, S: ShapeHandle, cut: bool, tol: float,
        thin: float) -> float | None:  # fmt: skip
    """The volume of the piece (``E``: its edges) that a body has not, and of ``S`` that it would
    cut, or that it would add to ``S``; ``None`` if any of it is more than a wafer."""
    body, total = rebuilt((replace(f, id="B1"),), None, tol), 0.0
    if int(outside(body, _on_edges(E), CLEARLY * thin).sum()) > 1:
        return None
    if plainly_wrong(f, body, S, cut, thin):
        return None
    for of, a, b in ((leftover, piece, body), (shared if cut else leftover, body, S)):
        wrong = of(a, b, 0.0)
        if any(2.0 * volume(p) > thin * area(p) for p in wrong):
            return None
        total += sum(map(volume, wrong))
    return total


def _starts_inside(f: HistoryFeature, F: list, d: np.ndarray, low: float, high: float, tol: float):
    """Where a prism from ``low`` to ``high`` can begin, inside the wall that it stands on: at the
    axis of that wall, or a margin inside it, or, if it only leans on one, where it does."""
    walls = [g for g in F if g.kind in ("cylinder", "cone")]
    walls = [g for g in walls if abs(unit(g.frame["z"]) @ d) < ACROSS]
    middles = [float(np.asarray(g.frame["O"], float) @ d) for g in walls]
    inside = cut_margin(profile_size(f.sketch))
    yield from ((h, high) for h in middles if h <= low + tol)
    yield from ((low, h) for h in middles if h >= high - tol)
    yield from ((low - inside, high), (low, high + inside), (low, high))


def _holding(
    piece: ShapeHandle, F: list, E: list, d: np.ndarray, cut: bool, tol: float, thin: float
) -> tuple[float, list[HistoryFeature]]:
    """The prisms along ``d`` that may hold the piece, and how much of them it fills."""
    low, high = span_along(piece, d)
    cuts = [section(piece, d, low + x * (high - low)) for x in HEIGHTS]
    if np.ptp([c.area for c in cuts]) > SAME * cuts[0].area:
        cuts += [section(piece, d, low + x * (high - low)) for x in MORE_HEIGHTS]
    most = max(c.area for c in cuts)
    widest = next(c for c in cuts if c.area >= (1.0 - SAME) * most)
    if len(widest.faces) != 1:
        return 0.0, []
    f = prism_of(widest, d, low, high, tol)
    if any(s.kind == "spline" for loop in f.sketch.loops for s in loop) and all(
        g.kind != "other" for g in F
    ):
        return 0.0, []  # where a round wall was cut at a slant, which is no wall along ``d``
    if _sticks_out(f, E, thin):
        return 0.0, []
    spans = ((low, high),) if cut else _starts_inside(f, F, d, low, high, tol)
    filled = volume(piece) / (widest.area * (high - low))
    return round(filled, 6), [prism_of(widest, d, start, end, tol) for start, end in spans]


def _best_of(
    offers: Iterator[list[HistoryFeature]], piece: ShapeHandle, E: list, S: ShapeHandle,
    cut: bool, tol: float, thin: float, over: Callable[[], bool],
) -> Ways:  # fmt: skip
    """The best of each offer, those that are off by the least, in this order; no more are looked
    at once an exact one opens somewhere."""
    found: list[tuple[float, HistoryFeature]] = []
    exact = EXACT * volume(piece)
    for offer in offers:
        if over():
            break
        best: tuple[float, HistoryFeature] | None = None
        for f in offer:
            wrong, _ = tried("history_reach", off, f, piece, E, S, cut, tol, thin)
            if wrong is not None and (best is None or wrong < best[0]):
                best = wrong, f
                if wrong <= exact:
                    break
        if best is not None:
            f, _ = tried("history_reach", placed, best[1], S, cut, thin)
            found += [(best[0], f)] if f is not None else []
            if f is not None and best[0] <= exact and f.params.get("margin") != 0.0:
                break
    most = min((wrong for wrong, _ in found), default=0.0) + exact
    return [(f,) for wrong, f in found if wrong <= most]


def holding_prisms(
    piece: ShapeHandle, S: ShapeHandle, F: list, E: list, cut: bool, tol: float, thin: float,
    over: Callable[[], bool],
) -> Ways:  # fmt: skip
    """The prisms that a ``piece`` of ``S`` (or a piece that is ``cut`` from it) can be made with,
    each drawn where it stands or opens; ``F``, ``E``: the faces and edges of the piece. First
    those whose prism it fills best: a flat across the chamfer of a shaft is cut along the shaft."""
    ways = []
    for d in _ways(F, E):
        got, _ = tried("history_reach", _holding, piece, F, E, d, cut, tol, thin)
        if got is not None and got[1]:
            ways.append(got)
    ways.sort(key=lambda w: -w[0])
    return _best_of((offer for _, offer in ways), piece, E, S, cut, tol, thin, over)


def holding_revolution(
    piece: ShapeHandle, S: ShapeHandle, F: list, E: list, cut: bool, tol: float, thin: float,
    over: Callable[[], bool],
) -> Ways:  # fmt: skip
    """The same with bodies of revolution, those to the axis first, of a piece with a face that no
    prism has."""
    if all(f.kind not in ("cone", "torus", "sphere") for f in F):
        return []
    blanks, _ = tried("history_reach", turned_guesses, piece, F, E, tol)
    blanks = sorted(blanks or (), key=lambda f: box(f.sketch.loops[0])[0][0] > SAME)
    return _best_of(([f] for f in blanks), piece, E, S, cut, tol, thin, over)


__all__ = ["holding_prisms", "holding_revolution", "off", "plainly_wrong"]
