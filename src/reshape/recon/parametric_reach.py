"""Pieces that end at a wall of the body which is not flat.

What a keyway took from a shaft has the shaft's own round surface on top, and the pipe that branches
off another one stands on the round wall of that. Neither is a prism. But a cut may go on outside
of the body, and what is added may begin inside of it. So such a piece is taken with the prism that
holds it: its largest section along a direction, from end to end, provided that this takes nothing
else away, or adds nothing else.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from ..ir.history import HistoryFeature
from ..kernel import ShapeHandle
from ..kernel.cut_reach import span_along
from ..kernel.guard import tried
from ..kernel.leftover import leftover
from ..kernel.queries import area, volume
from ..kernel.sections import section
from .parametric_check import rebuilt
from .parametric_cuts import cut_margin, profile_size
from .parametric_features import PARALLEL
from .parametric_frame import clean_direction, unit
from .parametric_profile import ACROSS
from .parametric_slabs import normals, prism_of

HEIGHTS = (0.5, 0.2, 0.8, 0.02, 0.98, 1e-5, 1.0 - 1e-5)  # of the sections
WAYS = 6  # directions that are tried
SAME = 1e-6  # of an area
EXACT = 1e-9  # of a volume

Found = tuple[float, float, HistoryFeature]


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


def _too_small(f: HistoryFeature, piece: ShapeHandle, tol: float, thin: float) -> bool:
    """Is the piece wider or higher than the profile? A look at their extents saves booleans."""
    prism, plane = rebuilt((replace(f, id="B1"),), None, tol), f.sketch.plane
    for way in np.array([plane.x_dir, plane.y_dir]):
        (a, b), (low, high) = span_along(piece, way), span_along(prism, way)
        if a < low - thin or b > high + thin:
            return True
    return False


def _off(f: HistoryFeature, piece: ShapeHandle, S: ShapeHandle, cut: bool, tol: float,
         thin: float) -> float | None:  # fmt: skip
    """The volume of the piece that the prism has not, and of ``S`` that it would cut, or that it
    would add to ``S``; ``None`` if that is more than wafers."""
    prism = rebuilt((replace(f, id="B1"),), None, tol)
    missing = leftover(piece, prism, 0.0)
    if any(2.0 * volume(p) > thin * area(p) for p in missing):
        return None
    outside = leftover(prism, S, 0.0)
    wrong = sum(map(volume, outside))
    if cut:
        wrong = max(volume(prism) - wrong, 0.0)
        if 2.0 * wrong > thin * area(prism):
            return None
    elif any(2.0 * volume(p) > thin * area(p) for p in outside):
        return None
    return wrong + sum(map(volume, missing))


def _starts_inside(f: HistoryFeature, F: list, d: np.ndarray, low: float, high: float):
    """Where a prism from ``low`` to ``high`` can begin, inside the wall that it stands on: at the
    axis of that wall, or a margin inside it, or, if it only leans on one, where it does."""
    walls = [g for g in F if g.kind in ("cylinder", "cone")]
    walls = [g for g in walls if abs(unit(g.frame["z"]) @ d) < ACROSS]
    middles = [float(np.asarray(g.frame["O"], float) @ d) for g in walls]
    inside = cut_margin(profile_size(f.sketch))
    yield from ((h, high) for h in middles if h < low)
    yield from ((low, h) for h in middles if h > high)
    yield from ((low - inside, high), (low, high + inside), (low, high))


def _holding(piece: ShapeHandle, S: ShapeHandle, F: list, d: np.ndarray, cut: bool, tol: float,
             thin: float) -> Found | None:  # fmt: skip
    low, high = span_along(piece, d)
    cuts = [section(piece, d, low + x * (high - low)) for x in HEIGHTS]
    most = max(c.area for c in cuts)
    widest = next(c for c in cuts if c.area >= (1.0 - SAME) * most)
    if len(widest.faces) != 1:
        return None
    f = prism_of(widest, d, low, high, tol)
    if _too_small(f, piece, tol, thin):
        return None
    for start, end in ((low, high),) if cut else _starts_inside(f, F, d, low, high):
        f = prism_of(widest, d, start, end, tol)
        if (off := _off(f, piece, S, cut, tol, thin)) is not None:
            return off, volume(piece) / (widest.area * (high - low)), f
    return None


def holding_prisms(
    piece: ShapeHandle, S: ShapeHandle, F: list, E: list, cut: bool, tol: float, thin: float,
    over: Callable[[], bool],
) -> list[tuple[HistoryFeature, ...]]:  # fmt: skip
    """The prisms that a ``piece`` of ``S`` (or a piece that is ``cut`` from it) can be made with;
    ``F``, ``E``: its faces and edges. Of several directions the most exact ones, and of these those
    whose prism the piece fills best: a flat across the chamfer of a shaft is cut along the
    shaft."""
    out: list[Found] = []
    for d in _ways(F, E):
        if over():
            break
        found, _ = tried("history_reach", _holding, piece, S, F, d, cut, tol, thin)
        if found is not None:
            out.append(found)
    if not out:
        return []
    most = min(off for off, *_ in out) + EXACT * volume(piece)
    exact = [(filled, f) for off, filled, f in out if off <= most]
    best = max(filled for filled, _ in exact)
    return [(f,) for filled, f in exact if filled >= (1.0 - SAME) * best]


__all__ = ["holding_prisms"]
