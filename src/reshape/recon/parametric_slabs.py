"""A solid in slabs along one direction: a base prism, prisms added to it and prisms cut from it.

Where every face of a solid lies across one direction or runs along it (planes, cylinders and
freeform faces that were swept along it), the planar faces across it divide the solid into slabs,
and each slab has one section from its bottom to its top (``kernel.sections``). One of the
sections, over one or several slabs, is the base. What the other sections have more is added, what
they have less is cut, by as few prisms as fill it: each goes on over every neighbouring slab it
fits in, the greatest is taken first.

Every section over every sensible range of slabs is tried as the base. The best needs the fewest
features, then the shortest sketches, then the least change. And its walls exist: a base whose
sides are for the greater part not there on the solid (the core of a cross, a block around
everything) counts as up to ``PHANTOM / 2`` features more.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..ir.history import HistoryFeature, Sketch
from ..kernel import ShapeHandle
from ..kernel.sections import PlaneArea, common, leaning, minus, outlines, section
from .parametric_features import PARALLEL
from .parametric_frame import Frame, clean_direction, unit
from .parametric_loops import loop_of
from .parametric_profile import ACROSS

LEVEL_SHARE = 0.5  # of the tolerance: planar faces closer than this lie at one height
WIDTH_SHARE = 0.5  # ... and what is narrower than this between two sections is noise
WIDTH_MM = 1e-3
MAX_SLABS = 60
MAX_DIRECTIONS = 4
MAX_BASES = 40  # sections with a range of slabs that are tried as the base
PHANTOM = 8.0
RING_POINTS = 200  # on the border of a base, to ask which of its walls exist


@dataclass(frozen=True, slots=True, eq=False)
class _Slabs:
    """The heights of the planar faces along ``direction`` and the sections between them."""

    direction: np.ndarray
    levels: tuple[float, ...]
    sections: tuple[PlaneArea, ...]
    width: float  # what is narrower is noise
    _more: dict[tuple[int, int], list[PlaneArea]] = field(default_factory=dict)
    _walls: dict[int, np.ndarray] = field(default_factory=dict)

    @property
    def count(self) -> int:
        return len(self.sections)

    def thickness(self, first: int, last: int) -> float:
        return self.levels[last] - self.levels[first]

    def more(self, i: int, j: int) -> list[PlaneArea]:
        """The pieces of section ``i`` that are not in section ``j``."""
        if i == j:
            return []
        if (i, j) not in self._more:
            self._more[i, j] = minus(self.sections[i], self.sections[j], self.width).pieces()
        return self._more[i, j]

    def holds(self, i: int, piece: PlaneArea) -> bool:
        return not minus(piece, self.sections[i], self.width)

    def free_of(self, i: int, piece: PlaneArea) -> bool:
        return not common(piece, self.sections[i], self.width)

    def walls(self, i: int) -> np.ndarray:
        """The borders of section ``i`` as straight pieces (n, 2, 3)."""
        if i not in self._walls:
            runs = [c.points for p in self.sections[i].pieces() for run in outlines(p) for c in run]
            self._walls[i] = np.concatenate([np.stack([p[:-1], p[1:]], axis=1) for p in runs])
        return self._walls[i]


@dataclass(frozen=True, slots=True, eq=False)
class _Prism:
    piece: PlaneArea
    first: int  # slab
    last: int  # the slab after the last


@dataclass(frozen=True, slots=True, eq=False)
class _Plan:
    """A base and what is added to it and cut from it."""

    slabs: _Slabs
    base: _Prism
    adds: tuple[_Prism, ...]
    cuts: tuple[_Prism, ...]
    cost: tuple[float, int, float]


# -- slabs -----------------------------------------------------------------------------------
def _directions(F: list) -> list[np.ndarray]:
    """The normals of the planar faces, by the area across them; along the global sense."""
    found: list[list] = []
    for f in sorted((f for f in F if f.kind == "plane"), key=lambda f: -f.area):
        n = unit(f.frame["z"])
        same = next((q for q in found if abs(n @ q[0]) > PARALLEL), None)
        if same is None:
            found.append([n if n[int(np.argmax(np.abs(n)))] > 0 else -n, f.area])
        else:
            same[1] += f.area
    found.sort(key=lambda q: -q[1])
    return [clean_direction(n) for n, _ in found[:MAX_DIRECTIONS]]


def _runs_along(D: ShapeHandle, f, d: np.ndarray) -> bool:
    if f.kind == "plane":
        return abs(unit(f.frame["z"]) @ d) < ACROSS
    if f.kind == "cylinder":
        return abs(unit(f.frame["z"]) @ d) > PARALLEL
    return f.kind == "other" and leaning(D, f.index, d) < ACROSS  # a curve swept along it


def _slabs_along(D: ShapeHandle, F: list, d: np.ndarray, tol: float) -> _Slabs | tuple[int, str]:
    """The slabs of ``D`` along ``d``, or how many faces are in the way and why."""
    caps = [f for f in F if f.kind == "plane" and abs(unit(f.frame["z"]) @ d) > PARALLEL]
    amiss = [f for f in F if f not in caps and not _runs_along(D, f, d)]
    if amiss:
        kinds = ", ".join(sorted({f.kind if f.kind != "other" else "freeform" for f in amiss}))
        return len(amiss), f"faces neither across nor along the direction: {len(amiss)} ({kinds})"
    levels: list[list[float]] = []  # height and area
    for h, size in sorted((float(f.point @ d), f.area) for f in caps):
        if levels and h - levels[-1][0] <= LEVEL_SHARE * tol:
            whole = levels[-1][1] + size
            levels[-1][:] = [(levels[-1][0] * levels[-1][1] + h * size) / whole, whole]
        else:
            levels.append([h, size])
    if not 2 <= len(levels) <= MAX_SLABS + 1:
        return 1, f"{len(levels)} heights of faces across the direction"
    heights = tuple(h for h, _ in levels)
    middles = [0.5 * (a + b) for a, b in zip(heights[:-1], heights[1:], strict=True)]
    sections = tuple(section(D, d, h) for h in middles)
    if not all(sections):
        return 1, "an empty section between two faces across the direction"
    return _Slabs(d, heights, sections, max(WIDTH_SHARE * tol, WIDTH_MM))


# -- prisms that fill the difference between a base and the sections -------------------------
def _filling(
    slabs: _Slabs,
    wanted: dict[int, list[PlaneArea]],
    fits: Callable[[int, PlaneArea], bool],
    of_use: Callable[[int, PlaneArea], bool],
    over: Callable[[], bool],
) -> list[_Prism] | None:
    """Prisms that fill the ``wanted`` pieces of every slab, the greatest first, each over all
    neighbouring slabs that it ``fits`` and is ``of_use`` in. A hole in a piece is left out where
    the piece fits without it: around a shaft a flange is drawn by its outline. ``None`` when
    time is up before all is filled."""
    waiting, order = [], 0  # by the volume each may fill; it can only shrink
    for i, pieces in wanted.items():
        for piece in pieces:
            first, last = i, i + 1
            while first > 0 and of_use(first - 1, piece) and fits(first - 1, piece):
                first -= 1
            while last < slabs.count and of_use(last, piece) and fits(last, piece):
                last += 1
            whole = piece.filled()
            if whole.area > piece.area and all(fits(j, whole) for j in range(first, last)):
                piece = whole
            prism = _Prism(piece, first, last)
            heapq.heappush(waiting, (-piece.area * slabs.thickness(first, last), order, prism))
            order += 1
    rest = {i: pieces for i, pieces in wanted.items() if pieces}
    out: list[_Prism] = []
    while rest:
        if not waiting or over():
            return None
        _, order, prism = heapq.heappop(waiting)
        shared = {
            j: sum(common(p, prism.piece, slabs.width).area for p in rest[j])
            for j in range(prism.first, prism.last)
            if j in rest
        }
        within = [j for j, size in shared.items() if size > 0.0]
        if not within:
            continue
        # not through what an earlier one has filled: a cut begins where there is material
        prism = _Prism(prism.piece, within[0], within[-1] + 1)
        fills = sum(slabs.thickness(j, j + 1) * shared[j] for j in within)
        if waiting and fills < -waiting[0][0] * (1.0 - 1e-6):
            heapq.heappush(waiting, (-fills, order, prism))
            continue
        out.append(prism)
        for j in within:
            left = [q for p in rest[j] for q in minus(p, prism.piece, slabs.width).pieces()]
            if left:
                rest[j] = left
            else:
                del rest[j]
    return out


def _ranges(slabs: _Slabs, k: int) -> list[tuple[int, int]]:
    """Over which slabs section ``k`` may be the base: its own, all, and as far as the sections
    lie within it, or hold it."""
    out = {(k, k + 1), (0, slabs.count)}
    for apart in (lambda i: slabs.more(i, k), lambda i: slabs.more(k, i)):
        a, b = k, k + 1
        while a > 0 and not apart(a - 1):
            a -= 1
        while b < slabs.count and not apart(b):
            b += 1
        out.add((a, b))
    return sorted(out)


def _real(slabs: _Slabs, base: _Prism, k: int) -> float:
    """The share of the base's outer sides that are walls of the solid."""
    line = np.vstack([c.points for c in outlines(base.piece)[0]])
    way = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    at = np.linspace(0.0, way[-1], RING_POINTS, endpoint=False)
    ring = np.stack([np.interp(at, way, line[:, c]) for c in range(3)], axis=1)[:, None, :]
    share = 0.0
    for i in range(base.first, base.last):
        on = 1.0
        if i != k:
            a, b = slabs.walls(i)[:, 0], slabs.walls(i)[:, 1]
            along = b - a
            t = ((ring - a) * along).sum(2) / np.maximum((along * along).sum(1), 1e-300)
            foot = a + np.clip(t, 0.0, 1.0)[..., None] * along
            near = np.linalg.norm(ring - foot, axis=2).min(1) <= 2.0 * slabs.width
            on = float(near.mean())
        share += on * slabs.thickness(i, i + 1)
    return share / slabs.thickness(base.first, base.last)


def _curves(piece: PlaneArea) -> int:
    return sum(len(run) for run in outlines(piece))


def _plan_on(
    slabs: _Slabs, k: int, a: int, b: int, over: Callable[[], bool], limit: float
) -> _Plan | None:
    """The plan on section ``k`` over the slabs ``a`` to ``b``, unless it needs more than
    ``limit`` features."""
    (piece,) = slabs.sections[k].pieces()
    base = _Prism(piece, a, b)
    less = {i: slabs.more(k, i) for i in range(a, b)}
    more = {i: slabs.more(i, k) if a <= i < b else slabs.sections[i].pieces()
            for i in range(slabs.count)}  # fmt: skip
    real = _real(slabs, base, k)
    features = 1.0 + PHANTOM * max(0.0, 0.5 - real)
    if features + any(less.values()) + any(more.values()) > limit:
        return None

    def in_base(i: int, piece: PlaneArea) -> bool:
        return a <= i < b

    def beside_base(i: int, piece: PlaneArea) -> bool:
        return not a <= i < b or slabs.free_of(k, piece)

    cuts = _filling(slabs, less, slabs.free_of, in_base, over)
    adds = None if cuts is None else _filling(slabs, more, slabs.holds, beside_base, over)
    if cuts is None or adds is None:
        return None
    adds.sort(key=lambda p: max(a - p.last, p.first - b, 0))  # outward from the base
    curves = sum(_curves(p.piece) for p in (base, *adds, *cuts))
    change = sum(p.piece.area * slabs.thickness(p.first, p.last) for p in (*adds, *cuts))
    cost = (round(features + len(adds) + len(cuts), 1), curves, change)
    return _Plan(slabs, base, tuple(adds), tuple(cuts), cost)


def _best_plan(slabs: _Slabs, over: Callable[[], bool]) -> _Plan | None:
    best, tried = None, 0
    size = [s.area * slabs.thickness(i, i + 1) for i, s in enumerate(slabs.sections)]
    for k in sorted(range(slabs.count), key=lambda i: -size[i]):
        if len(slabs.sections[k].faces) != 1:
            continue
        for a, b in _ranges(slabs, k):
            tried += 1
            if tried > MAX_BASES or (over() and best is not None):
                return best
            plan = _plan_on(slabs, k, a, b, over, best.cost[0] if best else math.inf)
            if plan is not None and (best is None or plan.cost < best.cost):
                best = plan
    return best


# -- features --------------------------------------------------------------------------------
def _extrude(
    p: _Prism, slabs: _Slabs, down: bool, tol: float, operation: dict[str, Any]
) -> HistoryFeature:
    """The prism with its sketch on its top (going ``down``) or on its bottom."""
    d = -slabs.direction if down else slabs.direction
    start = -slabs.levels[p.last] if down else slabs.levels[p.first]
    frame = Frame.at(d, start)
    loops = tuple(loop_of(run, frame, tol) for run in outlines(p.piece))
    params = {"direction": frame.normal.tolist(), "distance": slabs.thickness(p.first, p.last)}
    return HistoryFeature("", "extrude", params | operation, Sketch(frame.plane(), loops))


def _free(slabs: _Slabs, p: _Prism) -> tuple[float, float]:
    """How far the next material inside the profile is below and above a cut (0: it is closed
    there, infinite: there is none)."""
    below = next((i for i in range(p.first - 1, -1, -1) if not slabs.free_of(i, p.piece)), None)
    above = next((i for i in range(p.last, slabs.count) if not slabs.free_of(i, p.piece)), None)
    return (
        math.inf if below is None else slabs.thickness(below + 1, p.first),
        math.inf if above is None else slabs.thickness(p.last, above),
    )


def _cut(p: _Prism, slabs: _Slabs, tol: float) -> HistoryFeature:
    """The cut from its open side, the upper one if both are; a round one is a hole."""
    below, above = _free(slabs, p)
    down = above > 0.0 or below == 0.0
    through = above > 0.0 and below > 0.0
    ahead = min(below, above) if through else max(below, above)
    margin = cut_margin(2.0 * math.sqrt(p.piece.area / math.pi), ahead)
    how = {"operation": "cut", "margin": margin, "through": through, "through_all": False}
    f = _extrude(p, slabs, down, tol, how)
    (first, *inner) = f.sketch.loops
    if inner or first[0].kind != "circle" or margin == 0.0:
        return f
    params = {
        "diameter": 2.0 * first[0].radius,
        "depth": f.params["distance"],
        "through": through,
        "entry": list(f.sketch.plane.point(first[0].center)),
        "direction": f.params["direction"],
        "margin": margin,
        "through_all": False,
    }
    return HistoryFeature("", "hole", params)


def cut_margin(size: float, ahead: float) -> float:
    """How far before its profile a cut of this ``size`` begins: well clear of the body, but no
    more than half the way to what lies ``ahead``."""
    return min(max(0.2, 0.05 * size), 0.5 * ahead)


def _features(plan: _Plan, tol: float) -> tuple[HistoryFeature, ...]:
    slabs, base = plan.slabs, plan.base
    out = [_extrude(base, slabs, False, tol, {})]
    for p in plan.adds:
        out.append(_extrude(p, slabs, p.last <= base.first, tol, {"operation": "add"}))
    out += [_cut(p, slabs, tol) for p in plan.cuts]
    named = []
    for k, f in enumerate(out):
        named.append(HistoryFeature(f"B{k + 1}", f.kind, f.params, f.sketch))
    return tuple(named)


def layered(
    D: ShapeHandle, F: list, tol: float, over: Callable[[], bool]
) -> tuple[list[tuple[HistoryFeature, ...]], str]:
    """Histories of ``D`` as prisms along one direction, the simplest first, or why there is none.
    ``over``: is the time up?"""
    plans: list[_Plan] = []
    refused: list[tuple[int, str]] = []
    for d in _directions(F):
        if over():
            refused.append((0, "the time was up"))
            break
        slabs = _slabs_along(D, F, d, tol)
        if not isinstance(slabs, _Slabs):
            refused.append(slabs)
            continue
        plan = _best_plan(slabs, over)
        if plan is None:
            refused.append((0, "no section of one piece that the others could be made from"))
            continue
        plans.append(plan)
        if plan.cost[0] <= 1.0:
            break
    if plans:
        plans.sort(key=lambda p: p.cost)
        return [_features(p, tol) for p in plans], ""
    return [], min(refused, key=lambda r: r[0])[1] if refused else "no planar faces"


__all__ = ["cut_margin", "layered"]
