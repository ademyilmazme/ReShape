"""Kernel-neutral parametric feature history (``feature_history.json``).

An ordered list of CAD operations that rebuilds a solid: a base feature (``extrude`` of a planar
sketch, ``revolve`` of a sketch in a half-plane, or ``imported_body``) followed by extrudes that
add or cut, ``hole``, ``pattern_circular``, ``fillet`` and ``replace_face`` features. Lengths are
millimetres, angles degrees, points and directions global coordinates. Sketch segments are 2D in
their plane's (x_dir, y_dir) frame: ``line`` (start, end), ``arc`` (start, mid, end; centre and
radius for information), ``circle`` (centre, radius) and ``spline`` (a curve that is none of these,
see ``Segment``). The history is ``verified`` only when its replay matched the input solid within
the tolerance; ``verification`` says how. No CAD-system concepts.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any

FORMAT = "reshape.feature_history"
VERSION = 2  # 2: spline segments; extrudes and revolves that add or cut

Vec3 = tuple[float, float, float]
Vec2 = tuple[float, float]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


@dataclass(frozen=True, slots=True)
class SketchPlane:
    """A sketch frame: ``origin``, unit ``normal`` and unit in-plane ``x_dir``
    (``y_dir = normal x x_dir``)."""

    origin: Vec3
    normal: Vec3
    x_dir: Vec3

    @property
    def y_dir(self) -> Vec3:
        return _cross(self.normal, self.x_dir)

    def point(self, uv: Vec2) -> Vec3:
        """The global point of sketch coordinates ``uv``."""
        y = self.y_dir
        return tuple(self.origin[i] + uv[0] * self.x_dir[i] + uv[1] * y[i] for i in range(3))


@dataclass(frozen=True, slots=True)
class Segment:
    """One sketch curve in 2D sketch coordinates (see the module docstring).

    A ``spline`` is a B-spline that is not rational and not periodic: ``poles``, distinct rising
    ``knots`` and their ``multiplicities``, clamped, so that it begins at its first pole (=
    ``start``) and ends at its last (= ``end``). A closed profile of splines has at least two of
    them. ``deviation_mm``: how far it lies from the curve it stands for."""

    kind: str  # line, arc, circle, spline
    start: Vec2 | None = None
    end: Vec2 | None = None
    mid: Vec2 | None = None
    center: Vec2 | None = None
    radius: float | None = None
    degree: int | None = None
    poles: tuple[Vec2, ...] | None = None
    knots: tuple[float, ...] | None = None
    multiplicities: tuple[int, ...] | None = None
    deviation_mm: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass(frozen=True, slots=True)
class Sketch:
    """Closed loops of segments on a plane; the first loop is the outer boundary."""

    plane: SketchPlane
    loops: tuple[tuple[Segment, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "plane": asdict(self.plane),
            "loops": [[s.to_dict() for s in loop] for loop in self.loops],
        }


@dataclass(frozen=True, slots=True)
class HistoryFeature:
    """One operation. ``params`` holds JSON-compatible values (see ``FeatureHistory``)."""

    id: str
    kind: str  # see ``FeatureHistory``
    params: dict[str, Any]
    sketch: Sketch | None = None
    depends_on: tuple[str, ...] = ()
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"id": self.id, "kind": self.kind, "params": self.params}
        if self.sketch is not None:
            d["sketch"] = self.sketch.to_dict()
        if self.depends_on:
            d["depends_on"] = list(self.depends_on)
        if self.evidence:
            d["evidence"] = self.evidence
        return d


@dataclass(frozen=True, slots=True)
class FeatureHistory:
    """The ordered history and its verification.

    Parameters by kind:

    - ``extrude``: ``direction`` (along the sketch normal or against it), ``distance``; the sketch
      lies where the extrusion begins. ``operation``: ``new`` (when absent: the base), ``add``
      (united with the body; the sketch lies on the face it stands on) or ``cut``: the sketch lies
      where the cut opens, ``direction`` points into the material; ``through`` (open at its end
      too), ``through_all`` (nothing of the body lies further on, so everything may be cut),
      ``margin`` (0: closed at both ends) and ``beyond`` as of a hole.
    - ``revolve``: ``axis_point``, ``axis_direction``, ``angle_deg``; sketch in a plane through
      the axis (u = radius along ``x_dir``, v = position along the axis); ``operation`` as above.
    - ``imported_body``: ``file`` (STEP next to the history), ``volume_mm3``, ``area_mm2``,
      ``faces``.
    - ``pocket``: ``depth``, ``margin``; sketch on the floor, its normal out of the material: a cut
      from the floor to ``margin`` above the open side.
    - ``hole``: ``diameter``, ``depth`` (entry to bottom), ``through``, ``entry`` (axis point
      where the hole meets the body), ``direction`` (into the material), ``margin`` (the cutting
      tool starts ``margin`` before the entry and, for a through hole, ends ``beyond`` past the
      exit, or as far as ``margin`` where that is absent), ``through_all`` (as of a cut); flat
      bottom.
    - ``pattern_circular``: ``seed`` (a hole id), ``count`` (with the seed),
      ``angle_step_deg`` (right-handed about the axis), ``axis_point``, ``axis_direction``.
    - ``fillet``: ``radius`` and ``edges`` (each ``mid``, ``start``, ``end``: points of the
      sharp edge of the body before the fillet, for geometric matching).
    - ``replace_face``: the flat face that holds ``point`` and has the outward ``normal`` there
      takes the shape of the surface in ``file`` (STEP next to the history, one face that reaches
      beyond the walls): the walls around it are led on to that surface.

    ``verification["volumes_mm3"]``: the volume of the body after each feature of the replay, by
    its id; whoever builds the history elsewhere can compare every step.
    """

    features: tuple[HistoryFeature, ...]
    base: str  # extrude, revolve or imported
    verification: dict[str, Any]
    units: str = "mm"
    source: dict[str, Any] = field(default_factory=dict)
    rejected: tuple[dict[str, Any], ...] = ()
    files: dict[str, str] = field(default_factory=dict)

    @property
    def verified(self) -> bool:
        return bool(self.verification.get("verified"))

    @property
    def parametric(self) -> bool:
        """True when the history is more than the imported input body."""
        return not (
            len(self.features) == 1
            and self.features[0].kind == "imported_body"
            and self.verification.get("imported_input", False)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": FORMAT,
            "version": VERSION,
            "units": self.units,
            "base": self.base,
            "verified": self.verified,
            "parametric": self.parametric,
            "features": [f.to_dict() for f in self.features],
            "verification": self.verification,
            "rejected": list(self.rejected),
            "source": self.source,
            "files": self.files,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=1, default=float)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FeatureHistory:
        if d.get("format") != FORMAT:
            raise ValueError("not a ReShape feature history")
        feats = []
        for f in d["features"]:
            sk = f.get("sketch")
            sketch = None
            if sk is not None:
                pl = sk["plane"]
                plane = SketchPlane(
                    *(tuple(float(x) for x in pl[k]) for k in ("origin", "normal", "x_dir"))
                )
                loops = tuple(tuple(_segment(s) for s in loop) for loop in sk["loops"])
                sketch = Sketch(plane, loops)
            feats.append(
                HistoryFeature(
                    f["id"],
                    f["kind"],
                    dict(f["params"]),
                    sketch,
                    tuple(f.get("depends_on", ())),
                    dict(f.get("evidence", {})),
                )
            )
        return cls(
            tuple(feats),
            d["base"],
            dict(d["verification"]),
            d.get("units", "mm"),
            dict(d.get("source", {})),
            tuple(d.get("rejected", ())),
            dict(d.get("files", {})),
        )

    @classmethod
    def from_json(cls, text: str) -> FeatureHistory:
        return cls.from_dict(json.loads(text))


def _segment(s: dict[str, Any]) -> Segment:
    def v2(key):
        return None if s.get(key) is None else (float(s[key][0]), float(s[key][1]))

    def number(key):
        return None if s.get(key) is None else float(s[key])

    spline = {}
    if s["kind"] == "spline":
        spline = {
            "degree": int(s["degree"]),
            "poles": tuple((float(x), float(y)) for x, y in s["poles"]),
            "knots": tuple(float(k) for k in s["knots"]),
            "multiplicities": tuple(int(m) for m in s["multiplicities"]),
            "deviation_mm": number("deviation_mm"),
        }
    ends = (v2(key) for key in ("start", "end", "mid", "center"))
    return Segment(s["kind"], *ends, number("radius"), **spline)


def arc_through(p0: Vec2, pm: Vec2, p1: Vec2) -> tuple[Vec2, float] | None:
    """Centre and radius of the circle through three 2D points (``None`` if collinear)."""
    ax, ay = p0
    bx, by = pm
    cx, cy = p1
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-14:
        return None
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    return (ux, uy), math.hypot(ax - ux, ay - uy)


__all__ = [
    "FORMAT",
    "VERSION",
    "FeatureHistory",
    "HistoryFeature",
    "Segment",
    "Sketch",
    "SketchPlane",
    "arc_through",
]
