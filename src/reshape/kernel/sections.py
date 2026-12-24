"""Plane sections of a solid, compared with each other and read as exact curves.

``section`` cuts a solid with a plane across a direction and lays the faces of the cut into the
plane through the origin: there sections at several heights can be subtracted from each other
(``minus``) and intersected (``common``). Two walls that should be one differ by the noise of the
input; the slivers between them are left out by their mean width, twice the area by the length of
the border.

``outlines`` reads the wires of a piece, edge by edge: lines, circles and, of anything else, points
so dense that a curve can be fitted to them. The section of a cylinder that leans by a hair, or was
split, comes out of the kernel as a spline: within ``CIRCLE_MM`` it is the circle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepTools import BRepTools_WireExplorer, breptools
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.GCPnts import GCPnts_TangentialDeflection
from OCC.Core.GeomAbs import GeomAbs_Circle, GeomAbs_Line
from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pln, gp_Pnt, gp_Pnt2d, gp_Trsf, gp_Vec
from OCC.Core.GProp import GProp_GProps
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_REVERSED, TopAbs_WIRE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Compound, topods

from .booleans import boolean
from .feature_geom import _uv_normal
from .guard import occ_guard
from .ownperiod import uv_bounds
from .queries import bounding_box
from .shapes import ShapeHandle

CIRCLE_MM = 2e-3  # a section curve this close to a circle or a line is one
CHORD_MM = 2e-4  # the points of other curves: the largest distance of a chord from its arc
TURN_DEG = 1.0  # ... and the largest angle between two chords


@dataclass(frozen=True, slots=True)
class PlaneArea:
    """Faces in the plane through the origin across one direction. The faces are the kernel's:
    others pass them on."""

    faces: tuple[Any, ...]
    area: float

    def __bool__(self) -> bool:
        return bool(self.faces)

    def pieces(self) -> list[PlaneArea]:
        return [PlaneArea((f,), _measure(f)[0]) for f in self.faces]

    def filled(self) -> PlaneArea:
        """A single face without the holes in it."""
        (face,) = self.faces
        surface = BRep_Tool.Surface(face)
        with occ_guard("filled"):
            whole = BRepBuilderAPI_MakeFace(surface, breptools.OuterWire(face), True).Face()
            return PlaneArea((whole,), abs(_measure(whole)[0]))


@dataclass(frozen=True, slots=True)
class SectionCurve:
    """One edge of a border, along the direction in which the border runs."""

    kind: str  # line, circle or other
    points: np.ndarray  # (n, 3), the ends among them
    length: float
    center: np.ndarray | None = None  # of a circle
    radius: float | None = None


def _parts(shape, kind) -> list:
    exp, out = TopExp_Explorer(shape, kind), []
    while exp.More():
        out.append(exp.Current())
        exp.Next()
    return out


def _measure(face) -> tuple[float, float]:
    """Area and length of the border."""
    size, border = GProp_GProps(), GProp_GProps()
    brepgprop.SurfaceProperties(face, size)
    brepgprop.LinearProperties(face, border)
    return float(size.Mass()), float(border.Mass())


def _area_of(shape, width: float) -> PlaneArea:
    faces, total = [], 0.0
    for f in _parts(shape, TopAbs_FACE):
        size, border = _measure(f)
        if size > 0.0 and 2.0 * size > width * border:
            faces.append(topods.Face(f))
            total += size
    return PlaneArea(tuple(faces), total)


def _one_shape(a: PlaneArea):
    if len(a.faces) == 1:
        return a.faces[0]
    out, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(out)
    for f in a.faces:
        builder.Add(out, f)
    return out


def _boolean(kind, a, b, what: str):
    out = boolean(kind, a, b)
    if out is None:
        raise RuntimeError(f"the {what} failed")
    return out


def section(handle: ShapeHandle, direction: np.ndarray, height: float) -> PlaneArea:
    """The section of a solid by the plane ``x . direction = height``."""
    d = np.asarray(direction, float)
    with occ_guard("section"):
        box = bounding_box(handle)
        middle = 0.5 * (np.asarray(box.lo) + np.asarray(box.hi))
        at = middle + (height - middle @ d) * d
        r = box.diagonal
        plane = gp_Pln(gp_Pnt(*map(float, at)), gp_Dir(*map(float, d)))
        face = BRepBuilderAPI_MakeFace(plane, -r, r, -r, r).Face()
        back = gp_Trsf()
        back.SetTranslation(gp_Vec(*map(float, -height * d)))
        cut = _boolean(BRepAlgoAPI_Common, face, handle.shape, "section")
        return _area_of(cut.Moved(TopLoc_Location(back)), 0.0)


def half_section(handle: ShapeHandle, point: np.ndarray, axis: np.ndarray, x) -> PlaneArea:
    """The section of a solid by the half plane that begins at the line through ``point`` along
    ``axis`` and goes towards ``x``, at its place."""
    with occ_guard("half_section"):
        box = bounding_box(handle)
        r = box.diagonal + float(np.linalg.norm(box.centre - point))
        normal = np.cross(x, axis)
        place = gp_Ax3(*(kind(*map(float, v)) for kind, v in
                         ((gp_Pnt, point), (gp_Dir, normal), (gp_Dir, x))))  # fmt: skip
        half = BRepBuilderAPI_MakeFace(gp_Pln(place), 0.0, r, -r, r).Face()
        return _area_of(_boolean(BRepAlgoAPI_Common, half, handle.shape, "half section"), 0.0)


def minus(a: PlaneArea, b: PlaneArea, width: float) -> PlaneArea:
    """What of ``a`` is not in ``b``, without parts narrower than ``width``."""
    if not a or not b:
        return a
    with occ_guard("section_minus"):
        return _area_of(_boolean(BRepAlgoAPI_Cut, _one_shape(a), _one_shape(b), "difference"),
                        width)  # fmt: skip


def common(a: PlaneArea, b: PlaneArea, width: float) -> PlaneArea:
    """What of ``a`` is in ``b``, without parts narrower than ``width``."""
    if not a or not b:
        return PlaneArea((), 0.0)
    with occ_guard("section_common"):
        return _area_of(_boolean(BRepAlgoAPI_Common, _one_shape(a), _one_shape(b), "intersection"),
                        width)  # fmt: skip


# -- borders ---------------------------------------------------------------------------------
def _known_curve(points: np.ndarray, length: float) -> dict[str, Any]:
    """The line or circle that the points of another curve lie on within ``CIRCLE_MM``."""
    a, b = points[0], points[-1]
    if (span := float(np.linalg.norm(b - a))) > 0.5 * length:
        u, q = (b - a) / span, points - a
        if np.linalg.norm(q - np.outer(q @ u, u), axis=1).max() <= CIRCLE_MM:
            return {"kind": "line"}
    middle = points.mean(0)
    axes = np.linalg.svd(points - middle, full_matrices=False)[2][:2]
    flat = (points - middle) @ axes.T
    rows = np.c_[2.0 * flat, np.ones(len(flat))]
    x, y, z = np.linalg.lstsq(rows, (flat * flat).sum(1), rcond=None)[0]
    r = math.sqrt(max(z + x * x + y * y, 0.0))
    off = np.abs(np.hypot(flat[:, 0] - x, flat[:, 1] - y) - r).max()
    if off <= CIRCLE_MM and length > 0.02 * r:  # a shorter arc does not tell its radius
        return {"kind": "circle", "center": middle + x * axes[0] + y * axes[1], "radius": r}
    return {"kind": "other"}


def _read_edge(edge) -> SectionCurve:
    c = BRepAdaptor_Curve(edge)
    a, b, kind = c.FirstParameter(), c.LastParameter(), c.GetType()
    if kind in (GeomAbs_Line, GeomAbs_Circle):
        n = 9 if kind == GeomAbs_Line else max(9, int(abs(b - a) / math.radians(2.0)) + 2)
        points = np.array([c.Value(float(t)).Coord() for t in np.linspace(a, b, n)])
    else:
        fine = GCPnts_TangentialDeflection(c, a, b, math.radians(TURN_DEG), CHORD_MM, 9, 1e-7)
        points = np.array([fine.Value(i + 1).Coord() for i in range(fine.NbPoints())])
    if edge.Orientation() == TopAbs_REVERSED:
        points = points[::-1]
    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    if kind == GeomAbs_Line:
        return SectionCurve("line", points, length)
    if kind == GeomAbs_Circle:
        circle = c.Circle()
        at, r = np.array(circle.Location().Coord()), float(circle.Radius())
        return SectionCurve("circle", points, abs(b - a) * r, at, r)
    return SectionCurve(points=points, length=length, **_known_curve(points, length))


def outlines(piece: PlaneArea) -> list[list[SectionCurve]]:
    """The borders of a single face, the outer one first, each as a closed run of curves."""
    (face,) = piece.faces
    with occ_guard("outlines"):
        outer, out = breptools.OuterWire(face), []
        for w in _parts(face, TopAbs_WIRE):
            wire, run = topods.Wire(w), []
            walk = BRepTools_WireExplorer(wire, face)
            while walk.More():
                run.append(_read_edge(walk.Current()))
                walk.Next()
            if len(run) != len(_parts(wire, TopAbs_EDGE)):
                raise ValueError("a border of the section touches itself")
            run = [c for c in run if c.length > 1e-7]
            out.insert(0, run) if wire.IsSame(outer) else out.append(run)
        return out


# -- walls -----------------------------------------------------------------------------------
def leaning(handle: ShapeHandle, face: int, direction: np.ndarray) -> float:
    """The sine of the largest angle between ``direction`` and a face (0-based): 0 for a wall that
    was swept along it."""
    d, worst = np.asarray(direction, float), 0.0
    with occ_guard("leaning"):
        f = handle.index.face(handle.index.faces[face])
        surface, inside = BRepAdaptor_Surface(f), BRepTopAdaptor_FClass2d(f, 1e-9)
        u0, u1, v0, v1 = uv_bounds(f)
        for u in np.linspace(u0, u1, 23)[1:-1]:
            for v in np.linspace(v0, v1, 9)[1:-1]:
                if inside.Perform(gp_Pnt2d(float(u), float(v))) == TopAbs_IN:
                    n = _uv_normal(surface, float(u), float(v), False)
                    worst = max(worst, abs(float(n @ d)) if n is not None else 0.0)
    return worst


__all__ = [
    "PlaneArea",
    "SectionCurve",
    "common",
    "half_section",
    "leaning",
    "minus",
    "outlines",
    "section",
]
