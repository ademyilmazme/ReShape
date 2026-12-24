"""A freeform face that closes a prism, cut off flat (report 40).

Where all faces around a freeform face run along one direction, the body is a prism up to there. Cut
flat below the lowest point of the face (``levelled``) it may have a native base: a sketch and an
extrusion. The way back is the feature ``replace_face`` of a history (``history_build``): the walls
are led on, and the surface closes them. CAD systems have a command for it.

The surface is handed on whole, and wider than the face where the face reaches its boundary: walls
that are moved later still meet it."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.GeomLib import geomlib
from OCC.Core.gp import gp_Dir, gp_Pln, gp_Pnt, gp_Vec
from OCC.Core.TopAbs import TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer

from . import splines
from .booleans import boolean
from .facegeom import edge_points
from .facepoints import SolidPoints, solid_points
from .guard import occ_guard
from .ownperiod import uv_bounds
from .shapes import ShapeHandle

LEAN = 0.25  # of the tolerance: how far a wall may lean over its height
STEEP = 0.1  # the face looks at least so much along the direction (a cosine) everywhere
WIDER = 0.1  # of the size of the face: how far the surface reaches beyond it


@dataclass(frozen=True, slots=True, eq=False)
class Levelled:
    """What is left of the solid below the level; ``point`` and outward ``normal`` of its flat face;
    ``surface``: the freeform surface as one face."""

    solid: ShapeHandle
    point: np.ndarray
    normal: np.ndarray
    surface: ShapeHandle


def freeform_faces(handle: ShapeHandle) -> list[int]:
    return [k for k, kind in enumerate(handle.index.surface_types) if kind == "bspline"]


def _neighbours(handle: ShapeHandle, cap: int) -> tuple[list[int], list[int]]:
    """The edges of a face, and the faces beyond them."""
    pairs = [(e, f) for e, f in enumerate(handle.index.edge_faces) if cap in f]
    return [e for e, _ in pairs], sorted({k for _, f in pairs for k in f} - {cap})


def _direction(on: SolidPoints, cap: int, walls: list[int], tol: float) -> np.ndarray | None:
    """The unit direction along which all ``walls`` run, out of the solid through ``cap``."""
    own = np.isin(on.faces, walls)
    across, out = on.normals[own], on.normals[on.faces == cap]
    size, way = np.linalg.eigh(across.T @ across / max(len(across), 1))
    if not len(out) or size[1] < 1e-3:  # parallel walls alone do not say which
        return None
    n = way[:, 0] * (1.0 if (out @ way[:, 0]).sum() > 0.0 else -1.0)
    high = float(np.ptp(on.points[own] @ n))
    k = int(np.argmax(np.abs(n)))
    if np.linalg.norm(np.delete(n, k)) * high <= LEAN * tol:
        n = np.eye(3)[k] * np.sign(n[k])
    if np.abs(across @ n).max() * high > LEAN * tol or (out @ n).min() < STEEP:
        return None
    return n


def _round_number(low: float, high: float) -> float:
    """The number with the fewest digits between two positive ones."""
    digits = math.floor(math.log10(high)) + 1
    while True:
        for part in (1.0, 2.0, 5.0):
            step = 10.0**digits / part
            x = math.floor(high / step + 1e-9) * step
            if x >= low:
                return x
        digits -= 1


def _whole(face) -> ShapeHandle | None:
    """The surface of a face as a face of its own; continued where the face comes near its end."""
    s = Geom_BSplineSurface.DownCast(splines.untrimmed(BRep_Tool.Surface(face)).Copy())
    if s is None or s.IsUPeriodic() or s.IsVPeriodic():
        return None
    ends, used = s.Bounds(), uv_bounds(face)
    corner = [np.array(s.Value(u, v).Coord()) for u in ends[:2] for v in ends[2:]]
    for way, (a, b) in enumerate(((0, 1), (2, 3))):
        length = np.linalg.norm(corner[2 - way] - corner[0]) + 1e-9
        for after, (end, last) in enumerate(((ends[a], used[a]), (ends[b], used[b]))):
            if abs(end - last) < WIDER * abs(ends[b] - ends[a]):
                s = geomlib.ExtendSurfByLength(s, WIDER * length, 2, way == 0, bool(after))
                s = Geom_BSplineSurface.DownCast(s)
    return ShapeHandle.from_shape(BRepBuilderAPI_MakeFace(s, 1e-7).Face(), "freeform cap")


def levelled(handle: ShapeHandle, cap: int, tolerance_mm: float) -> Levelled | None:
    """The solid without its freeform face ``cap`` (0-based), if the faces around it are, within the
    tolerance, the walls of a prism that go on below it."""
    edges, walls = _neighbours(handle, cap)
    with occ_guard("levelled"):
        on = solid_points(handle, 2000, least=12)
        n = _direction(on, cap, walls, tolerance_mm) if walls else None
        if n is None:
            return None

        def heights(faces: list[int]) -> np.ndarray:
            own = [e for e, f in enumerate(handle.index.edge_faces) if set(f) & set(faces)]
            rims = [edge_points(handle, e, 33)[1] for e in own]
            return np.concatenate([on.points[np.isin(on.faces, faces)], *rims]) @ n

        bottom = float((on.all @ n).min())
        ends = max(float(heights([k]).min()) for k in walls) - bottom
        lowest = float(min(heights([cap]).min(), *(
            (edge_points(handle, e, 129)[1] @ n).min() for e in edges))) - bottom  # fmt: skip
        room = lowest - ends
        if room <= 1e-3 * max(lowest, 1e-9):
            return None
        level = bottom + _round_number(ends + 0.5 * room, lowest - 0.02 * room)
        size = 4.0 * float(np.ptp(on.all, axis=0).max())
        middle = on.points[on.faces == cap].mean(axis=0)
        at = middle + (level - middle @ n) * n
        plane = gp_Pln(gp_Pnt(*map(float, at)), gp_Dir(*map(float, n)))
        flat = BRepBuilderAPI_MakeFace(plane, -size, size, -size, size).Face()
        above = BRepPrimAPI_MakePrism(flat, gp_Vec(*map(float, size * n))).Shape()
        below = boolean(BRepAlgoAPI_Cut, handle.shape, above)
        if below is None:
            return None
        exp = TopExp_Explorer(below, TopAbs_SOLID)
        if not exp.More():
            return None
        solid = ShapeHandle.from_shape(exp.Current(), "levelled")
        exp.Next()
        surface = _whole(handle.index.face(handle.index.faces[cap]))
    if exp.More() or surface is None:
        return None
    left = solid_points(solid, 500, least=20)
    top = np.abs(left.points @ n - level) <= 1e-7 * size
    flats = np.unique(left.faces[top & (left.normals @ n > 1.0 - 1e-9)])
    if len(flats) != 1 or len(solid.index.faces) != len(handle.index.faces):
        return None  # something else reached above the level
    inside = left.points[left.faces == flats[0]]
    point = inside[np.argmin(np.linalg.norm(inside - inside.mean(axis=0), axis=1))]
    return Levelled(solid, point, n, surface)


__all__ = ["Levelled", "freeform_faces", "levelled"]
