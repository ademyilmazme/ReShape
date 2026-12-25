"""What one solid has that another has not, or has too, as solids of their own.

OpenCascade's subtraction is no help with solids that were fitted to a mesh. Two faces that are
the same but for a millionth of a millimetre are none to it, and then it returned the whole of a
solid that lies inside the other one, or lost one of two pieces, without a word. So the solids are
only cut up by each other's faces here, and where a piece belongs is asked at points inside it.
The pieces of a solid must have its volume, each must lie on one side of the other solid, what the
two have in common must be as large seen from one as from the other, and none may hang on another
by a skin of no thickness. If that is not so, nearly equal faces count as one. Of the solid whose
pieces are not wanted some may be missing, as long as it has something in common with the other.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_BuilderAlgo
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_ListOfShape

from .feature_geom import _inside_point
from .guard import occ_guard
from .history_build import _merged
from .queries import area, quick_size, volume
from .shapes import ShapeHandle
from .soundings import FAR_MM, Walls

NEAR_MM = (0.0, 1e-5, 1e-4, 1e-3)  # faces as near as this are one, tried in this order
LOST = 1e-5  # of a volume: nothing is missing
LOST_MM = 1e-4  # ... or so thick a layer on all faces: edges are no better than their fit
SKIN_MM = 2e-3  # a wall this thin is where two faces should have been one
LARGE = 0.1  # of the area of a piece: a face that a skin would have
WAFER_MM = 1e-5  # so thin a piece is an error of the boolean
ASKED = 16  # faces and edges near which a piece is asked where it lies
DEPTHS = (0.12, 0.5, 0.88)  # on the way from a face to the wall behind it
NEAR_EDGE = 0.9  # on the way from the middle of a piece to an edge
DEEP = 0.1  # of its width: so far from its walls a point can tell
CLEAR = 0.5  # of that: so far from them in the plane that it lies in

Solids = list[ShapeHandle]


@dataclass(frozen=True, slots=True, eq=False)
class _Part:
    solid: ShapeHandle
    volume: float
    area: float

    @classmethod
    def of(cls, shape) -> _Part:
        solid = ShapeHandle.from_shape(topods.Solid(shape), "leftover")
        return cls(solid, *quick_size(solid))

    def measured(self) -> _Part:
        """The same with an adaptive integration."""
        return _Part(self.solid, volume(self.solid), area(self.solid))

    def width(self) -> float:
        return 2.0 * self.volume / self.area if self.area > 0.0 else 0.0


@dataclass(frozen=True, slots=True, eq=False)
class _Sides:
    """The pieces of a solid outside and inside of another one; is that all of it?"""

    outside: list[_Part]
    inside: list[_Part]
    whole: bool


def _parts(shape, kind) -> list:
    exp, out = TopExp_Explorer(shape, kind), []
    while exp.More():
        out.append(exp.Current())
        exp.Next()
    return out


def _listed(shapes) -> TopTools_ListOfShape:
    out = TopTools_ListOfShape()
    for s in shapes:
        out.Append(s)
    return out


def _cut_up(a: list, b: list, near: float) -> tuple[list, list] | None:
    """The pieces of the solids ``a`` and of ``b`` between all their faces."""
    fuse = BRepAlgoAPI_BuilderAlgo()
    fuse.SetArguments(_listed([*a, *b]))
    fuse.SetNonDestructive(True)
    if near:
        fuse.SetFuzzyValue(near)
    fuse.Build()
    if not fuse.IsDone() or fuse.HasErrors():
        return None
    out = []
    for solids in (a, b):
        pieces = []
        for s in solids:
            split = list(fuse.Modified(s))
            pieces += split or ([] if fuse.IsDeleted(s) else [s])
        out.append(pieces)
    return out[0], out[1]


def _behind(face, walls: Walls) -> tuple[np.ndarray, np.ndarray, float]:
    """A point on a face of a solid, the direction into the solid there, and how far the wall
    behind it is (0: none)."""
    p, n = _inside_point(face, BRepAdaptor_Surface(face), face.Orientation() == TopAbs_REVERSED)
    met = walls.met(p, -n, 1e-6, FAR_MM) if n.any() else []
    return p, -n, min(met, default=0.0)


def _points(part: _Part, own: Walls) -> list[np.ndarray]:
    """Points inside a piece, all over it, the deepest first. Between the ends of a shaft one may
    lie in the plane of a shoulder, a hair off, where the other solid's shoulder is as near: only
    points that are clear of the piece's own walls are asked, if there are any."""
    faces, edges = (_parts(part.solid.shape, kind) for kind in (TopAbs_FACE, TopAbs_EDGE))
    lines = [_behind(topods.Face(f), own) for f in faces[:: 1 + len(faces) // ASKED]]
    lines.sort(key=lambda line: -line[2])
    deep = DEEP * part.width()
    out = [p + x * far * d for x in DEPTHS[1:2] for p, d, far in lines if x * far > deep]
    out += [p + x * far * d for x in DEPTHS[::2] for p, d, far in lines if (1.0 - x) * far > deep]
    out = [p for p in out if own.hold(p)]
    for e in map(topods.Edge, edges[:: 1 + len(edges) // ASKED] if out else ()):
        if not BRep_Tool.Degenerated(e):
            c = BRepAdaptor_Curve(e)
            q = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
            p = out[0] + NEAR_EDGE * (np.array([q.X(), q.Y(), q.Z()]) - out[0])
            out += [p] if own.hold(p) else []
    near = CLEAR * deep
    clear = [p for p in out if not any(own.met(p, d, -near, near) for d in np.eye(3))]
    return clear or out


def _is_in(part: _Part, other: Walls) -> bool | None:
    """Does a piece lie inside the ``other`` solid? ``None``: here and there, so it has not been
    cut up. One ray for each of the points will do as long as they agree."""
    points = _points(part, Walls(part.solid.shape))
    said = [other.odd(p) for p in points]
    if len(set(said)) > 1:
        said = [other.hold(p) for p in points]
    return said[0] if len(set(said)) == 1 else None


def _has_skin(part: _Part) -> bool:
    """Is there next to nothing behind one of the larger faces?"""
    walls = Walls(part.solid.shape)
    for f in map(topods.Face, _parts(part.solid.shape, TopAbs_FACE)):
        if 0.0 < _behind(f, walls)[2] < SKIN_MM:
            if area(ShapeHandle.from_shape(f, "face")) > LARGE * part.area:
                return True
    return False


def _sorted(parts: list[_Part]) -> Solids:
    """Faces on one surface merged, the largest first."""
    out = []
    for p in sorted(parts, key=lambda p: -p.volume):
        whole = _parts(_merged(p.solid.shape), TopAbs_SOLID)
        out += [ShapeHandle.from_shape(topods.Solid(s), "leftover") for s in whole]
    return out


def _slack(size: float, parts: list[_Part]) -> float:
    """How far a sum of volumes may be from the volume of the whole."""
    return max(LOST * size, LOST_MM * sum(p.area for p in parts))


def _on_sides(shapes: list, solid: ShapeHandle, other: Walls, thin: float) -> _Sides | None:
    """The pieces of a solid outside of the other one and those inside, without wafers; ``None``
    if one is here and there."""
    parts, size = [_Part.of(p) for p in shapes], quick_size(solid)[0]
    if abs(sum(p.volume for p in parts) - size) > _slack(size, parts):
        parts, size = [p.measured() for p in parts], volume(solid)
    whole = abs(sum(p.volume for p in parts) - size) <= _slack(size, parts)
    out: dict[bool | None, list[_Part]] = {False: [], True: [], None: []}
    for p in parts:
        if p.volume > 0.0 and p.width() > max(thin, WAFER_MM):
            out[_is_in(p, other)].append(p)
    return None if out[None] else _Sides(out[False], out[True], whole)


def _both_on_sides(
    pieces: tuple[list, list], solids: tuple[ShapeHandle, ShapeHandle], thin: float,
    wanted: set[int],
) -> list[_Sides] | None:  # fmt: skip
    """``_on_sides`` of the two solids, the one with fewer faces first: it is the quicker one, and
    tells as well that nothing has been cut. The ``wanted`` ones must be there as a whole."""
    sides: list = [None, None]
    for k in sorted((0, 1), key=lambda k: len(_parts(solids[k].shape, TopAbs_FACE))):
        sides[k] = _on_sides(pieces[k], solids[k], Walls(solids[1 - k].shape), thin)
        if sides[k] is None or not (sides[k].whole or (sides[k].inside and k not in wanted)):
            return None
    common = [s.inside for s in sides]
    first, second = (sum(p.volume for p in parts) for parts in common)
    slack = _slack(max(first, second), common[0] + common[1])
    if abs(first - second) > slack:
        first, second = (sum(p.measured().volume for p in parts) for parts in common)
    return sides if abs(first - second) <= slack else None


def _parted(
    a: ShapeHandle, b: ShapeHandle, thin: float, wanted: tuple[tuple[int, str], ...]
) -> list[Solids]:
    """The ``wanted`` pieces: those of ``a`` (0) or ``b`` (1) that lie "inside" the other solid or
    "outside" of it."""
    with occ_guard("parted"):
        solids = [_parts(s.shape, TopAbs_SOLID) for s in (a, b)]
        first = None
        for near in NEAR_MM:
            pieces = _cut_up(*solids, near)
            sides = _both_on_sides(pieces, (a, b), thin, set(dict(wanted))) if pieces else None
            if sides is None:
                continue
            found = [getattr(sides[k], side) for k, side in wanted]
            if not any(_has_skin(p) for part in found for p in part):
                return [_sorted(part) for part in found]
            first = first or found
        if first is None:
            raise RuntimeError("two solids could not be cut up by each other's faces")
        return [_sorted(part) for part in first]


def parted(a: ShapeHandle, b: ShapeHandle, thin: float) -> tuple[Solids, Solids]:
    """The solids that only ``a`` has and those that only ``b`` has, the largest first, faces on
    one surface merged; wafers (twice the volume by the area) thinner than ``thin`` are none."""
    more, less = _parted(a, b, thin, ((0, "outside"), (1, "outside")))
    return more, less


def leftover(a: ShapeHandle, b: ShapeHandle, thin: float) -> Solids:
    """The solids of ``a`` without ``b``."""
    return _parted(a, b, thin, ((0, "outside"),))[0]


def shared(a: ShapeHandle, b: ShapeHandle, thin: float) -> Solids:
    """The solids that ``a`` and ``b`` have in common, cut from ``a``: of ``b`` may be missing
    what is outside of it."""
    return _parted(a, b, thin, ((0, "inside"),))[0]


__all__ = ["leftover", "parted", "shared"]
