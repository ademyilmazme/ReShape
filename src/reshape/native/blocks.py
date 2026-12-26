"""Freedoms of definitions, edited in place (report 43, sections 14, 16 and 29).

A block is what one definition of a feature can still do: the free curves of a sketch, the plane
of a sketch that stands free in space, the direction of an extrusion, the axis of a revolved
feature, a taper. Its amounts are millimetres of motion (a taper: degrees), zero where the part is
now. What follows another object of the part is not free, and is not freed."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .controls import OPEN_MM, TURN_MM, Control, Policy, protected_keys, text_of, value_edit
from .fit import Linear, least_maximum, least_squares
from .records import Feature, NativeHistory, Sketch
from .sketchspace import SketchSpace

STEP_MM = 0.02  # the first probe of a motion
MOST_TAPER_DEG = 5.0
WORTH_LEVEL = 0.05  # a block is worth adding when the largest miss falls by this share of the limit
WORTH_SQUARE = 0.05  # or this share of the squared misfit goes
DIGITS = 9


def turned(v: np.ndarray, turn: np.ndarray) -> np.ndarray:
    """``v`` turned about the direction of ``turn`` by its length (radians)."""
    angle = float(np.linalg.norm(turn))
    if angle < 1e-300:
        return np.asarray(v, float)
    k = turn / angle
    return (v * math.cos(angle) + np.cross(k, v) * math.sin(angle)
            + k * np.dot(k, v) * (1.0 - math.cos(angle)))  # fmt: skip


def across(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two unit directions at right angles to ``d`` and to each other."""
    d = d / np.linalg.norm(d)
    u = np.cross(d, np.eye(3)[int(np.argmin(np.abs(d)))])
    u /= np.linalg.norm(u)
    return u, np.cross(d, u)


def carried(frame: Mapping[str, Any], about: np.ndarray, turn: np.ndarray,
            shift: np.ndarray) -> dict[str, list[float]]:  # fmt: skip
    """The frame of a sketch after a turn about a point and a shift."""
    o, n, u = (np.array(frame[k], float) for k in ("origin", "normal", "x_dir"))
    n, u = turned(n, turn), turned(u, turn)
    u -= np.dot(u, n) * n
    return {"origin": (about + turned(o - about, turn) + shift).tolist(),
            "normal": (n / np.linalg.norm(n)).tolist(),
            "x_dir": (u / np.linalg.norm(u)).tolist()}  # fmt: skip


def _controls(kind: str, of: str, title: str, names: Sequence[str], reach: frozenset[int],
              unit: str = "mm", step: float = STEP_MM,
              most: float = OPEN_MM) -> list[Control]:  # fmt: skip
    return [Control(f"{kind}:{of}:{k}", 2, kind, of, f"{title}: {n}", 0.0, unit, step, -most, most,
                    reach, f"{kind}:{of}") for k, n in enumerate(names)]  # fmt: skip


@dataclass(frozen=True, slots=True, eq=False)
class SketchCurves:
    """The free motions of the curves of a sketch."""

    sketch: Sketch
    space: SketchSpace
    controls: list[Control] = field(default_factory=list)

    @classmethod
    def of(cls, sketch: Sketch, space: SketchSpace, reach: frozenset[int]) -> SketchCurves:
        curves = {c.key: c for c in sketch.curves}
        names = []
        for key, k in space.leads:
            kind = curves[key].kind
            pole = "point" if kind == "spline" and curves[key].shape.get("points") else "pole"
            what = {"spline": f"{pole} {k // 2 + 1}", "point": "point", "arc": "arc"}.get(
                kind, ("start", "end")[k // 2 % 2])  # fmt: skip
            names.append(f"{kind} {key}, {what}, {'uv'[k % 2]}")
        return cls(sketch, space, _controls("curve", sketch.key, sketch.name, names, reach))

    def edits(self, z: np.ndarray, frame: Mapping[str, Any]) -> list[dict[str, Any]] | None:
        x = self.space.solved(z)
        if x is None:
            return None
        curves = self.space.shapes(x)
        return [{"kind": "sketch", "key": self.sketch.key, "frame": dict(frame),
                 "curves": curves}] if curves else []  # fmt: skip


@dataclass(frozen=True, slots=True, eq=False)
class SketchPlane:
    """The plane of a sketch that follows nothing: a shift and a turn about the middle of its
    curves. ``ways``: (is it a turn, direction)."""

    sketch: Sketch
    middle: np.ndarray
    arm: float
    ways: list[tuple[bool, np.ndarray]]
    controls: list[Control] = field(default_factory=list)

    @classmethod
    def of(cls, sketch: Sketch, space: SketchSpace, reach: frozenset[int]) -> SketchPlane | None:
        o, n, u = (np.array(sketch.frame[k], float) for k in ("origin", "normal", "x_dir"))
        v = np.cross(n, u)
        flat = _points(sketch)
        if not len(flat):
            return None
        middle = o + flat.mean(axis=0) @ np.stack([u, v])
        arm = max(float(np.linalg.norm(flat - flat.mean(axis=0), axis=1).max()), 1.0)
        ways = [("along its normal", False, n), ("tilt about its x axis", True, u),
                ("tilt about its y axis", True, v)]  # fmt: skip
        if space.size < 3:  # the curves cannot move within the plane by themselves
            ways += [("along its x axis", False, u), ("along its y axis", False, v),
                     ("turn within itself", True, n)]  # fmt: skip
        names = [f"plane, {name}" for name, *_ in ways]
        return cls(sketch, middle, arm, [(turn, way) for _, turn, way in ways],
                   _controls("plane", sketch.key, sketch.name, names, reach))  # fmt: skip

    def frame(self, z: np.ndarray) -> dict[str, list[float]]:
        """The frame of the sketch after the motion."""
        shift, turn = np.zeros(3), np.zeros(3)
        for amount, (is_turn, way) in zip(z, self.ways, strict=True):
            if is_turn:
                turn += amount / self.arm * way
            else:
                shift += amount * way
        return carried(self.sketch.frame, self.middle, turn, shift)


@dataclass(frozen=True, slots=True, eq=False)
class Direction:
    """The direction of an extrusion that is given by numbers."""

    feature: Feature
    arm: float
    controls: list[Control] = field(default_factory=list)

    @classmethod
    def of(cls, f: Feature, arm: float, reach: frozenset[int]) -> Direction:
        names = ("direction, tilt 1", "direction, tilt 2")
        return cls(f, arm, _controls("direction", f.key, f.title, names, reach))

    def edits(self, z: np.ndarray, _: Any = None) -> list[dict[str, Any]]:
        if not np.any(z):
            return []
        d = np.array(self.feature.definition["direction"], float)
        a, b = across(d)
        return [{"kind": "direction", "key": self.feature.key, "point": [0.0, 0.0, 0.0],
                 "direction": turned(d, (z[0] * a + z[1] * b) / self.arm).tolist()}]  # fmt: skip


@dataclass(frozen=True, slots=True, eq=False)
class Axis:
    """The axis of a revolved feature that is given by numbers. The planes of its profile that stand
    free go with it: a profile that ends on the axis cannot be built beside it."""

    feature: Feature
    arm: float
    profiles: tuple[Sketch, ...] = ()
    controls: list[Control] = field(default_factory=list)

    @classmethod
    def of(cls, f: Feature, arm: float, reach: frozenset[int],
           profiles: tuple[Sketch, ...] = ()) -> Axis:  # fmt: skip
        what = "axis and profile" if profiles else "axis"
        names = [f"{what}, {way}" for way in ("shift 1", "shift 2", "tilt 1", "tilt 2")]
        return cls(f, arm, profiles, _controls("axis", f.key, f.title, names, reach))

    def motion(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(a point that it turns about, turn, shift)"""
        d, p = (np.array(self.feature.definition[k], float) for k in ("axis", "point"))
        a, b = across(d)
        return p, (z[2] * a + z[3] * b) / self.arm, z[0] * a + z[1] * b

    def edits(self, z: np.ndarray, _: Any = None) -> list[dict[str, Any]]:
        if not np.any(z):
            return []
        p, turn, shift = self.motion(z)
        d = np.array(self.feature.definition["axis"], float)
        return [{"kind": "axis", "key": self.feature.key, "point": (p + shift).tolist(),
                 "axis": turned(d, turn).tolist()}]  # fmt: skip


@dataclass(frozen=True, slots=True, eq=False)
class Taper:
    """A draft for an extrusion that has none."""

    feature: Feature
    controls: list[Control] = field(default_factory=list)

    @classmethod
    def of(cls, f: Feature, size_mm: float, reach: frozenset[int]) -> Taper:
        step = 2.0 * math.degrees(TURN_MM / size_mm)
        return cls(f, _controls("taper", f.key, f.title, ("taper",), reach, "deg", step,
                                MOST_TAPER_DEG))  # fmt: skip

    def edits(self, z: np.ndarray, _: Any = None) -> list[dict[str, Any]]:
        return [{"kind": "taper", "key": self.feature.key, "text": text_of(z[0], DIGITS)}] \
            if z[0] else []


Block = SketchCurves | SketchPlane | Direction | Axis | Taper


def _points(sketch: Sketch) -> np.ndarray:
    rows = []
    for c in sketch.curves:
        s = c.shape or {}
        rows += s.get("poles", ()) or [s[k] for k in ("start", "end", "center") if k in s]
    return np.array(rows, float).reshape(-1, 2)


# ---- which definitions there are -----------------------------------------------------------
def drivers(history: NativeHistory, sketch: Sketch) -> set[str]:
    """The numbers that the dimensions of a sketch depend on. While its curves are moved directly
    these keep their values: the system would solve the sketch again for a new one."""
    seen, todo = set(), [d.number for d in sketch.dimensions if d.number in history.number]
    while todo:
        key = todo.pop()
        if key not in seen:
            seen.add(key)
            todo += [k for k in history.number[key].inputs if k in history.number]
    return seen


def blocks_for(history: NativeHistory, places: Iterable[int], policy: Policy,
               size_mm: float) -> tuple[list[Block], dict[str, str]]:  # fmt: skip
    """The free definitions of the features at ``places`` and of all they stand on, in the order of
    the tree; and why the others are not free, by their names."""
    wanted, (_, features) = set(places), protected_keys(history, policy.protected)
    out: list[Block] = []
    held: dict[str, str] = {}

    def usable(key: str, title: str) -> frozenset[int] | None:
        f = history.feature.get(key)
        reach = frozenset(history.followers([key])) if f is not None else frozenset()
        if f is None or f.suppressed or not reach & wanted:
            return None
        if key in features:
            held[title] = "protected"
            return None
        return reach

    for f in sorted(history.steps, key=lambda f: f.at):
        for s in (s for s in history.sketches if s.feature == f.key):
            if (reach := usable(f.key, s.name)) is None:
                continue
            space = SketchSpace(s)
            if space.size:
                out.append(SketchCurves.of(s, space, reach))
            else:
                held[s.name] = "its relations and dimensions leave no curve free"
            if s.follows:
                held[f"{s.name}, plane"] = f"it follows {s.follows}"
            elif (block := SketchPlane.of(s, space, reach)) is not None:
                out.append(block)
        if f.definition and (reach := usable(f.key, f.title)) is not None:
            if "direction" in f.definition:
                if f.definition.get("free"):
                    out.append(Direction.of(f, 0.5 * size_mm, reach))
                else:
                    held[f"{f.title}, direction"] = "it follows another object"
                if not f.definition.get("tapered"):
                    out.append(Taper.of(f, size_mm, reach))
            elif "axis" in f.definition:
                if f.definition.get("free"):
                    own = tuple(s for s in history.sketches
                                if s.feature in f.parents and not s.follows)  # fmt: skip
                    out.append(Axis.of(f, 0.5 * size_mm, reach, own))
                else:
                    held[f"{f.title}, axis"] = "it follows another object"
    return out, held


class Model:
    """Numbers and blocks together as one set of controls; ``at``: their values now."""

    def __init__(self, history: NativeHistory, numbers: Sequence[Control],
                 blocks: Sequence[Block] = ()) -> None:  # fmt: skip
        still = set().union(*(drivers(history, b.sketch) for b in blocks
                              if isinstance(b, SketchCurves)))  # fmt: skip
        self.history, self.blocks = history, list(blocks)
        self.numbers = [c for c in numbers if c.of not in still]
        self.controls = [*self.numbers, *(c for b in self.blocks for c in b.controls)]
        self.at = np.array([c.value for c in self.controls], float)

    def edits(self, x: np.ndarray) -> list[dict[str, Any]] | None:
        """The edits that lead to the values ``x``: numbers first, then planes, then the curves on
        them, then the features; ``None`` when a sketch cannot be solved there."""
        out = [value_edit(self.history.number[c.of], text_of(v, 12))
               for c, v in zip(self.numbers, x, strict=False) if v != c.value]  # fmt: skip
        k, parts, frames = len(self.numbers), [], {}
        for b in self.blocks:
            parts.append((b, x[k : k + len(b.controls)]))
            k += len(b.controls)
        for b, z in parts:
            if isinstance(b, SketchPlane) and np.any(z):
                frames[b.sketch.key] = b.frame(z)
        for b, z in parts:
            for s in b.profiles if isinstance(b, Axis) and np.any(z) else ():
                frames[s.key] = carried(frames.get(s.key, s.frame), *b.motion(z))
        out += [{"kind": "plane", "key": key, **frame} for key, frame in frames.items()]
        for b, z in sorted(parts, key=lambda p: not isinstance(p[0], SketchCurves)):
            if isinstance(b, SketchPlane):
                continue
            on = frames.get(b.sketch.key, b.sketch.frame) if isinstance(b, SketchCurves) else None
            new = b.edits(z, on)
            if new is None:
                return None
            out += new
        return out

    def bends(self) -> np.ndarray | None:
        """What holds back needless bending of splines, for all controls."""
        rows, k = [], len(self.numbers)
        for b in self.blocks:
            n = len(b.controls)
            if isinstance(b, SketchCurves) and len(own := b.space.bends()):
                row = np.zeros((len(own), len(self.controls)))
                row[:, k : k + n] = own
                rows.append(row)
            k += n
        return np.vstack(rows) if rows else None


# ---- which ones to add ---------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class Added:
    """A block that was chosen, and what the linear model leaves with it: the largest miss as a
    share of its limit, the sum of the squared misses (mm2)."""

    block: int
    level: float
    square: float


def within_reach(m: Linear, keep: np.ndarray) -> tuple[float, float]:
    """What the controls ``keep`` leave of the misfit in the linear model at best, each by itself:
    (the largest miss as a share of its limit, the sum of the squared misses, mm2)."""
    k = np.flatnonzero(keep)
    part = Linear(m.a[:, k], m.r, m.limit, m.scale[k], m.low[k], m.high[k], m.fixed[:, k], m.due)
    return least_maximum(part)[1], float(np.sum(part.left(least_squares(part)) ** 2))


def choose(m: Linear, base: np.ndarray, blocks: Sequence[np.ndarray], share: float,
           ) -> tuple[tuple[float, float], list[Added]]:  # fmt: skip
    """Which of the ``blocks`` (masks of their controls) to add to the controls ``base``: one at a
    time, the one that lowers the largest miss most, and where none does, the one that takes most
    of the squared misfit; until ``share`` of the limits is in reach or nothing helps. What the
    ``base`` alone leaves comes first in the answer. A block that only repeats what the others can
    do takes nothing away and is never chosen (report 43, section 29)."""
    keep = base.copy()
    now = start = within_reach(m, keep)
    out: list[Added] = []
    while now[0] > share and len(out) < len(blocks):
        there = {a.block for a in out}
        ways = {k: within_reach(m, keep | b) for k, b in enumerate(blocks) if k not in there}
        best = min(ways, key=lambda k: ways[k][0])
        if now[0] - ways[best][0] < WORTH_LEVEL:
            best = min(ways, key=lambda k: ways[k][1])
            if now[1] - ways[best][1] < WORTH_SQUARE * now[1]:
                break
        keep, now = keep | blocks[best], ways[best]
        out.append(Added(best, *now))
    return start, out


__all__ = ["Added", "Axis", "Block", "Direction", "Model", "SketchCurves", "SketchPlane", "Taper",
           "across",
           "blocks_for", "carried", "choose", "drivers", "turned", "within_reach"]  # fmt: skip
