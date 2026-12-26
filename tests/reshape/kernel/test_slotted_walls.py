"""Seams of walls round an axis between ends with several slots, and of two walls with one edge
(``rims.seam_vertices``; docs/architecture/42_large_exact_meshes.md)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeVertex,
    BRepBuilderAPI_Transform,
)
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeHalfSpace,
    BRepPrimAPI_MakePrism,
)
from OCC.Core.GeomAbs import GeomAbs_BSplineSurface, GeomAbs_Cylinder, GeomAbs_Plane
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods
from scipy.interpolate import make_interp_spline

from reshape.kernel import build
from reshape.kernel.build import analytic_solid, bspline_surface
from reshape.kernel.checks import analyzer_report, closure_report
from reshape.kernel.queries import volume
from reshape.kernel.shapes import ShapeHandle
from reshape.kernel.tangency import Moved
from reshape.kernel.tessellate import tessellate
from reshape.recon.bsurface import FreeformSurface

UP, R, HIGH = gp_Dir(0, 0, 1), 4.0, 12.0
WIDE, NARROW, CONE = 5.0, 4.0, 8.0  # radii and height of each of two cones, base to base


def _turn(shape, deg: float, way, z: float = 0.0):
    turn = gp_Trsf()
    turn.SetRotation(gp_Ax1(gp_Pnt(0.0, 0.0, z), way), float(np.radians(deg)))
    return BRepBuilderAPI_Transform(shape, turn).Shape()


def _without(shape, slots):
    """``shape`` without slots from x = 1 outwards: ``(corners, slant, height, place)``, the corners
    (y, z) of their section, z from the height, about which it is turned by the slant (degrees); the
    place is that round the bar (degrees)."""
    for corners, slant, z, at in slots:
        wire = BRepBuilderAPI_MakePolygon()
        for y, up in corners:
            wire.Add(gp_Pnt(1.0, y, z + up))
        wire.Close()
        slot = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(wire.Wire()).Face(), gp_Vec(8, 0, 0))
        slot = _turn(_turn(slot.Shape(), slant, gp_Dir(1, 0, 0), z), at, UP)
        shape = BRepAlgoAPI_Cut(shape, slot).Shape()
    return shape


def _box(wide: float, deep: float) -> list[tuple[float, float]]:
    """The section of a straight slot of this half width, so deep into the bar from both sides."""
    return [(-wide, -deep), (wide, -deep), (wide, deep), (-wide, deep)]


def _roof() -> FreeformSurface:
    """``z = 9 + 0.02 x^2 - 0.1 y`` over the bar: a B-spline surface, exactly."""
    s, u = np.linspace(-6.0, 6.0, 4), np.linspace(0.0, 1.0, 4)
    x, y = np.meshgrid(s, s, indexing="ij")
    along = make_interp_spline(u, np.stack([x, y, 9.0 + 0.02 * x**2 - 0.1 * y], axis=-1), k=3)
    across = make_interp_spline(u, np.moveaxis(along.c, 1, 0), k=3)
    a = np.linspace(0.05, 0.95, 15)
    uv = np.stack(np.meshgrid(a, a, indexing="ij"), axis=-1).reshape(-1, 2)
    bare = FreeformSurface(np.moveaxis(across.c, 1, 0), along.t, across.t, np.zeros((1, 3)),
                           np.zeros((1, 2)), "pca")  # fmt: skip
    return replace(bare, seed_xyz=bare.evaluate(*uv.T), seed_uv=uv, cache={})


def _mesh(shape, roof=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """The mesh of ``shape``, its faces as regions, and their surfaces (freeform: ``roof``)."""
    handle = ShapeHandle.from_shape(shape, "body")
    m = tessellate(handle, 0.01, 0.15)
    V, T, labels = np.asarray(m.vertices), np.asarray(m.triangles), np.asarray(m.face_index)
    t, fits = V[T], {}
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    for r in np.unique(labels).tolist():
        way = n[labels == r].sum(axis=0) / np.linalg.norm(n[labels == r].sum(axis=0))
        kind = BRepAdaptor_Surface(handle.index.face(handle.index.faces[r])).GetType()
        if kind == GeomAbs_Plane:
            fits[r] = "plane", {"n": way, "d": float(way @ t[labels == r][0, 0])}
        elif kind == GeomAbs_Cylinder:
            fits[r] = "cylinder", {"p0": np.zeros(3), "a": np.array([0.0, 0, 1]), "R": R}
        elif kind == GeomAbs_BSplineSurface:
            fits[r] = "bspline", {"surface": roof}
        else:
            up, k = np.sign(t[labels == r][..., 2].mean()), (WIDE - NARROW) / CONE
            fits[r] = "cone", {"apex": np.array([0.0, 0.0, up * WIDE / k]),
                               "a": np.array([0.0, 0.0, -up]), "beta": float(np.arctan(k)),
                               "side": 1.0}  # fmt: skip
    return V, T, labels, fits


def _seam_to_others(solid) -> float:
    """How near the seams come to the other edges of their faces, but for their own ends (mm)."""
    least = np.inf
    for entity in solid.index.faces:
        face, edges = solid.index.face(entity), []
        look = TopExp_Explorer(face, TopAbs_EDGE)
        while look.More():
            edges.append(topods.Edge(look.Current()))
            look.Next()
        others = [e for e in edges if not BRep_Tool.IsClosed(e, face)]
        for seam in (e for e in edges if BRep_Tool.IsClosed(e, face)):
            curve = BRepAdaptor_Curve(seam)
            for s in np.linspace(curve.FirstParameter(), curve.LastParameter(), 21)[1:-1]:
                at = BRepBuilderAPI_MakeVertex(curve.Value(float(s))).Vertex()
                least = min([least, *(BRepExtrema_DistShapeShape(at, e).Value() for e in others)])
    return least


def _made(V, T, labels, fits) -> Moved:
    """The solid is made, closed and right, no seam runs along another edge; the seams chosen."""
    moved = Moved()
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=0.01, moved=moved)
    assert solid is not None, info
    assert closure_report(solid).free_edges == ()
    assert analyzer_report(solid).valid
    assert len(solid.index.faces) == len(fits)
    t = V[T]
    inside = np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0
    assert volume(solid) == pytest.approx(inside, rel=4e-3)
    assert _seam_to_others(solid) > 0.1
    return moved


def _at_once(body, monkeypatch) -> Moved:
    """``_made`` at the first try (a second one has the seams of the first, and shows nothing)."""
    tries, real = [], build._solid
    monkeypatch.setattr(build, "_solid", lambda *a, **k: tries.append(1) or real(*a, **k))
    moved = _made(*body)
    assert len(tries) == 1
    return moved


def _bar(slots) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    return _mesh(_without(BRepPrimAPI_MakeCylinder(R, HIGH).Shape(), slots))


def test_where_no_pair_of_corners_has_room_the_seam_goes_to_the_free_part_of_the_rim():
    """The same dovetail in both ends, one above the other: all corners of the wall are pairs, and
    all of them beside an overhang."""
    low = [(-1.0, -1.0), (1.0, -1.0), (1.0, 0.0), (1.6, 2.5), (-1.6, 2.5), (-1.0, 0.0)]
    V, T, labels, fits = _bar([(low, 0.0, 0.0, 0.0), ([(y, -z) for y, z in low], 0.0, HIGH, 0.0)])
    (v,) = _made(V, T, labels, fits).seams.values()
    assert abs(np.arctan2(V[v, 1], V[v, 0])) > np.radians(30.0)


def test_the_pair_of_corners_that_the_kernel_takes_is_the_one_that_counts():
    """It takes a pair wherever it is: here under an overhang, far from the start of the wall."""
    _made(*_bar([(_box(1.0, 2.5), -10.0, 0.0, 0.0), (_box(1.0, 2.5), 10.0, HIGH, 0.0),
                 (_box(1.0, 2.5), 0.0, 0.0, 260.0), (_box(1.0, 2.5), 0.0, HIGH, 260.0),
                 (_box(0.8, 2.0), 0.0, 0.0, 60.0),
                 (_box(0.8, 2.0), 0.0, HIGH, 190.0)]))  # fmt: skip


def _leaning(deg: float, mm: float, high: float) -> np.ndarray:
    """An axis that leans towards this place round the bar, by so much over this height."""
    lean, at = mm / high, np.radians(deg)
    return np.array([np.cos(at) * np.sin(lean), np.sin(at) * np.sin(lean), np.cos(lean)])


@pytest.mark.parametrize(("slots", "exponent", "deg"), [
    ([(0.0, 180.0)], -5.8, 270.0), ([(0.0, 0.0)], -4.8, 270.0),
    ([(0.0, 75.0), (HIGH, 75.0)], -7.4, 0.0), ([(0.0, 180.0), (HIGH, 310.0)], -5.6, 270.0),
    ([(0.0, 300.0), (0.0, 120.0)], -6.0, 90.0), ([(0.0, 75.0), (HIGH, 75.0)], -5.6, 90.0),
])  # fmt: skip
def test_no_seam_runs_along_the_side_of_a_straight_slot(slots, exponent, deg, monkeypatch):
    """The surface is right but for 1e-5 mm and less, so the two corners of a side are nearly on one
    line. From the lower one the seam ran along the side: one of thirty such bars was not made (the
    first four), and in one of four the two edges lay on each other."""
    V, T, labels, fits = _bar([(_box(1.0, 2.5), 0.0, z, at) for z, at in slots])
    wall = next(r for r, (kind, _g) in fits.items() if kind == "cylinder")
    fits[wall][1]["a"] = _leaning(deg, 10.0**exponent, 2.5)
    assert _at_once((V, T, labels, fits), monkeypatch).seams


def test_a_straight_slot_that_follows_the_axis_exactly_needs_no_other_seam(monkeypatch):
    body = _bar([(_box(1.0, 2.5), 0.0, 0.0, 0.0), (_box(1.0, 2.5), 0.0, HIGH, 90.0)])
    assert not _at_once(body, monkeypatch).seams


@pytest.mark.parametrize("exponent", [-5.667, -5.502, -5.336])
def test_two_cones_of_a_lapped_pin_are_made_beside_the_corners_of_the_lap(exponent, monkeypatch):
    """The same with a whole end: half of the lower cone is cut away up to a height of 3 mm."""
    lower = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(0, 0, -CONE), UP), NARROW, WIDE, CONE).Shape()
    cones = BRepAlgoAPI_Fuse(BRepPrimAPI_MakeCone(WIDE, NARROW, CONE).Shape(), lower).Shape()
    half = BRepPrimAPI_MakeBox(gp_Pnt(-20, 0, -20), gp_Pnt(20, 20, -5)).Shape()
    V, T, labels, fits = _mesh(BRepAlgoAPI_Cut(cones, half).Shape())
    for kind, g in fits.values():
        if kind == "cone" and g["apex"][2] < 0:
            g["a"] = _leaning(135.0, 10.0**exponent, 3.0)
            g["apex"] = g["apex"] - [*g["a"][:2] * abs(g["apex"][2]), 0.0]
    assert _at_once((V, T, labels, fits), monkeypatch).seams


def test_a_vertex_chosen_for_one_wall_is_a_corner_of_the_next(monkeypatch):
    """The seam of the upper cone starts at a vertex of the edge between the two. With that corner
    the kernel would put the seam of the lower one, which was good before, under an overhang."""
    lower = BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(0, 0, -CONE), UP), NARROW, WIDE, CONE).Shape()
    cones = BRepAlgoAPI_Fuse(BRepPrimAPI_MakeCone(WIDE, NARROW, CONE).Shape(), lower).Shape()
    slots = [(_box(0.5, 2.0), 0.0, CONE, 330.0), (_box(0.6, 2.0), 0.0, -CONE, 100.0),
             (_box(0.6, 2.0), -15.0, -CONE, 240.0)]  # fmt: skip
    pocket = BRepPrimAPI_MakeBox(gp_Pnt(3.0, -0.6, -1.5), gp_Pnt(9.0, 0.6, 1.5)).Shape()
    V, T, labels, fits = _mesh(BRepAlgoAPI_Cut(_without(cones, slots), pocket).Shape())
    assert [k for k, _g in fits.values()].count("cone") == 2
    a, b = _at_once((V, T, labels, fits), monkeypatch).seams.values()
    assert a == b
    assert V[a, 2] == 0.0


@pytest.mark.parametrize(("cone", "slant", "at", "wide"), [
    (False, -15.0, 200.0, 1.0), (False, 25.0, 160.0, 0.6),
    (True, -25.0, 80.0, 1.0), (True, 15.0, 120.0, 1.0),
])  # fmt: skip
def test_the_edge_of_a_whole_end_has_a_corner_where_it_begins(cone, slant, at, wide, monkeypatch):
    """A pin with one slanted slot in its lower end: where the slot passes over the corner nearest
    to the start of the wall, the kernel put the seam there and made no face, or half a one. Every
    fifth such pin was not made."""
    pin = (BRepPrimAPI_MakeCone(WIDE, NARROW, CONE) if cone
           else BRepPrimAPI_MakeCylinder(R, HIGH)).Shape()  # fmt: skip
    slot = _box(wide, 1.0 + 2.0 * (wide > 0.6))
    assert _at_once(_mesh(_without(pin, [(slot, slant, 0.0, at)])), monkeypatch).seams


@pytest.mark.parametrize(("slant", "at"), [(-20.0, 40.0), (20.0, 160.0), (20.0, 280.0)])
def test_the_edge_of_a_whole_end_at_a_freeform_face_begins_on_the_seam(slant, at, monkeypatch):
    """There the edge begins at its sharpest turn, wherever that is, unless it is told where to."""
    roof = _roof()
    face = BRepBuilderAPI_MakeFace(bspline_surface(roof), 1e-7).Face()
    above = BRepPrimAPI_MakeHalfSpace(face, gp_Pnt(0.0, 0.0, 30.0)).Solid()
    bar = BRepAlgoAPI_Cut(BRepPrimAPI_MakeCylinder(R, HIGH).Shape(), above).Shape()
    slots = [(_box(1.0, 3.0), slant, 0.0, at), (_box(0.6, 2.0), -slant, 0.0, at + 100.0)]
    V, T, labels, fits = _mesh(_without(bar, slots), roof)
    moved = _at_once((V, T, labels, fits), monkeypatch)
    (v,) = moved.seams.values()
    assert V[v, 2] < 4.0
