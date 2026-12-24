"""The reference as B-splines (report 39): the same solid, whatever angle its seams are at."""

from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Splitter
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeVertex,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.BRepLib import breplib
from OCC.Core.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCC.Core.Geom import (
    Geom_BezierSurface,
    Geom_BSplineCurve,
    Geom_Circle,
    Geom_ConicalSurface,
    Geom_CylindricalSurface,
    Geom_OffsetSurface,
    Geom_RectangularTrimmedSurface,
    Geom_SphericalSurface,
    Geom_ToroidalSurface,
)
from OCC.Core.Geom2d import Geom2d_Curve, Geom2d_Line
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Ax2, gp_Ax3, gp_Dir, gp_Dir2d, gp_Pnt, gp_Pnt2d, gp_Vec, gp_Vec2d
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Edge
from OCC.Core.ShapeBuild import ShapeBuild_Edge
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TopAbs import TopAbs_FORWARD
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_ListOfShape

from reshape.geometry.bspline import Patch
from reshape.geometry.unroll import patch_window
from reshape.kernel import (
    ShapeHandle,
    analyzer_report,
    shape_to_bytes,
    topology_signature,
    vertex_positions,
)
from reshape.kernel.convert import edge_curves, nurbs_convert, patch_to_geom, stored_pcurves

TURN = 2.0 * math.pi
ROUND = {
    c.__name__: c
    for c in (
        Geom_ConicalSurface,
        Geom_CylindricalSurface,
        Geom_SphericalSurface,
        Geom_ToroidalSurface,
    )
}


def _dome():
    below = BRepPrimAPI_MakeBox(gp_Pnt(-20, -20, -20), 40, 40, 20).Shape()
    return BRepAlgoAPI_Cut(BRepPrimAPI_MakeSphere(12.0).Shape(), below).Shape()


def _drilled_dome():
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-20, 0, 0), gp_Dir(1, 0, 0)), 4.0, 40.0)
    below = BRepPrimAPI_MakeBox(gp_Pnt(-20, -20, -26), 40, 40, 20).Shape()
    ball = BRepAlgoAPI_Cut(BRepPrimAPI_MakeSphere(12.0).Shape(), below).Shape()
    return BRepAlgoAPI_Cut(ball, hole.Shape()).Shape()


SHAPES = {
    "cylinder": lambda: BRepPrimAPI_MakeCylinder(10.0, 40.0).Shape(),
    "cone": lambda: BRepPrimAPI_MakeCone(12.0, 5.0, 30.0).Shape(),
    "pointed cone": lambda: BRepPrimAPI_MakeCone(12.0, 0.0, 30.0).Shape(),
    "ball": lambda: BRepPrimAPI_MakeSphere(12.0).Shape(),
    "torus": lambda: BRepPrimAPI_MakeTorus(20.0, 5.0).Shape(),
    "dome": _dome,
    "drilled dome": _drilled_dome,
}


def _forward(idx, name: str):
    return topods.Edge(idx.edge(name).Oriented(TopAbs_FORWARD))


def _turned(shape, degrees: float) -> ShapeHandle:
    """The same solid, its surfaces of revolution described in axes turned by ``-degrees``: every
    seam lies at the angle ``degrees``, as in most CAD files with closed faces."""
    work = ShapeHandle.from_shape(shape, "turned", prefix="ref").copy_for_update()
    idx, bld, here, by = work.index, BRep_Builder(), TopLoc_Location(), math.radians(degrees)
    for k, name in enumerate(idx.faces):
        face = idx.face(name)
        surface = BRep_Tool.Surface(face)
        kind = ROUND.get(surface.DynamicType().Name())
        if kind is None:
            continue
        surface = kind.DownCast(surface.Copy())
        axes = surface.Position()
        axes.Rotate(axes.Axis(), -by)
        surface.SetPosition(axes)
        moved = []
        for e, faces in enumerate(idx.edge_faces):
            if k in faces:
                edge = _forward(idx, idx.edges[e])
                pcs, span = stored_pcurves(edge, face)
                pcs = [Geom2d_Curve.DownCast(pc.Copy()) for pc in pcs]
                for pc in pcs:
                    pc.Translate(gp_Vec2d(by, 0.0))
                moved.append((edge, pcs, span))
        bld.UpdateFace(face, surface, here, 1e-7)
        for edge, pcs, span in moved:
            bld.UpdateEdge(edge, *pcs, surface, here, 1e-7)
            bld.Range(edge, surface, here, *span)
    return ShapeHandle.from_shape(work.shape, "turned", prefix="ref")


def _off(handle: ShapeHandle) -> float:
    """The farthest an edge is from one of its faces."""
    sae, idx = ShapeAnalysis_Edge(), handle.index
    return max(
        float(sae.CheckSameParameter(_forward(idx, idx.edges[e]), idx.face(idx.faces[k]), 401)[1])
        for (e, k), flags in idx.flags.items()
        if not flags.degenerate
    )


@pytest.mark.parametrize("degrees", [0.0, 40.0, 90.0, 180.0, 270.0])
@pytest.mark.parametrize("name", SHAPES)
def test_a_seam_may_lie_at_any_angle(name, degrees):
    """The kernel's conversion put such edges 0.19 to 0.46 mm beside their faces, broke the
    drilled dome and refused the torus."""
    ref = _turned(SHAPES[name](), degrees)
    before = hashlib.sha256(shape_to_bytes(ref)).hexdigest()
    assert analyzer_report(ref).valid
    loose = _off(ref)
    model = nurbs_convert(ref)
    assert analyzer_report(model.handle).valid
    assert topology_signature(model.handle) == topology_signature(ref)
    assert set(model.handle.index.surface_types) == {"bspline"}
    assert _off(model.handle) < loose + 1e-9
    assert np.array_equal(vertex_positions(model.handle), vertex_positions(ref))
    idx = model.handle.index
    stated = [BRep_Tool.Tolerance(idx.edge(e)) for e in idx.edges]
    assert max(stated) <= max(1.1 * loose, 1e-7)
    assert not model.approximated
    assert not model.settled
    assert hashlib.sha256(shape_to_bytes(ref)).hexdigest() == before


def _strip(surface, u: float, v: float, rise: float, high: float):
    """A strip in the parameter plane: from (0, 0) to (u, rise), ``high`` wide."""
    corners = [(0.0, 0.0), (u, rise), (u, rise + high), (0.0, high)]
    wire = BRepBuilderAPI_MakeWire()
    for (a, b), (c, d) in zip(corners, corners[1:] + corners[:1], strict=True):
        length = math.hypot(c - a, d - b)
        line = Geom2d_Line(gp_Pnt2d(a, b), gp_Dir2d((c - a) / length, (d - b) / length))
        wire.Add(BRepBuilderAPI_MakeEdge(line, surface, 0.0, length).Edge())
    face = BRepBuilderAPI_MakeFace(surface, wire.Wire(), True).Face()
    breplib.BuildCurves3d(face)
    return face


def test_a_strip_can_wind_round_a_cylinder_by_more_than_a_turn():
    """ABC 00006773 (7.15 rad): brought into one period its trimming curves cross each other."""
    surface = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(1, 2, 3), gp_Dir(0, 0, 1)), 8.0)
    ref = ShapeHandle.from_shape(_strip(surface, 7.15, 0.0, 20.0, 5.0), "strip", prefix="ref")
    assert analyzer_report(ref).valid
    model = nurbs_convert(ref)
    assert model.patches[0].u_range == pytest.approx((0.0, 7.15), abs=1e-6)
    assert analyzer_report(model.handle).valid
    assert _off(model.handle) < _off(ref) + 1e-6


def test_two_faces_that_share_a_closed_surface():
    """A cylinder split along its seam: both halves of its wall lie on one surface object, and the
    kernel calls the edge between them closed on both, though each uses it once. Such a part
    (ABC 00002738) got trimming curves a period off."""
    of, by = TopTools_ListOfShape(), TopTools_ListOfShape()
    of.Append(BRepPrimAPI_MakeCylinder(10.0, 30.0).Shape())
    by.Append(BRepPrimAPI_MakeBox(gp_Pnt(-20, 0, -5), 40, 20, 50).Shape())
    split = BRepAlgoAPI_Splitter()
    split.SetArguments(of)
    split.SetTools(by)
    split.Build()
    ref = ShapeHandle.from_shape(split.Shape(), "halves", prefix="ref")
    idx = ref.index
    walls = [k for k, t in enumerate(idx.surface_types) if t == "cylinder"]
    between = [e for e, faces in enumerate(idx.edge_faces) if set(walls) <= set(faces)]
    closed = [[bool(BRep_Tool.IsClosed(idx.edge(idx.edges[e]), idx.face(idx.faces[k])))
               for k in walls] for e in between]  # fmt: skip
    assert sorted(closed) == [[False, False], [True, True]]
    seam = between[closed.index([True, True])]
    assert not any(idx.flags[seam, k].seam for k in walls)
    model = nurbs_convert(ref)
    assert analyzer_report(model.handle).valid
    assert _off(model.handle) < 1e-7
    turns = sorted(model.patches[k].u_range for k in walls)
    assert np.allclose(turns, [(0.0, math.pi), (math.pi, TURN)], rtol=0, atol=1e-9)


def _bumpy() -> Patch:
    x, y = np.meshgrid(np.linspace(0, 30, 6), np.linspace(0, 20, 5), indexing="ij")
    z = 2.0 * np.sin(0.2 * x) * np.cos(0.25 * y)
    ku, kv = np.r_[[0.0] * 4, 0.4, 0.7, [1.0] * 4], np.r_[[0.0] * 4, 0.5, [1.0] * 4]
    return Patch(np.stack([x, y, z], axis=2), np.ones((6, 5)), ku, kv, 3, 3)


def test_an_offset_surface_is_interpolated_in_its_own_parameters():
    """The kernel's approximation of one runs at another speed: 0.45 mm beside the trimming
    curves (ABC 00001964)."""
    surface = Geom_OffsetSurface(patch_to_geom(_bumpy()), 1.5)
    ref = ShapeHandle.from_shape(
        BRepBuilderAPI_MakeFace(surface, 0.1, 0.9, 0.2, 1.0, 1e-7).Face(), "offset", prefix="ref"
    )
    model = nurbs_convert(ref)
    assert list(model.approximated)[0] == "ref:F1"
    assert max(model.approximated.values()) < 2e-6
    u, v = (x.ravel() for x in np.meshgrid(np.linspace(0.1, 0.9, 31), np.linspace(0.2, 1.0, 31)))
    want = np.array([surface.Value(a, b).Coord() for a, b in zip(u, v, strict=True)])
    assert np.linalg.norm(model.patches[0].evaluate(u, v) - want, axis=1).max() < 2e-6
    assert _off(model.handle) < 1e-5
    assert analyzer_report(model.handle).valid


@pytest.mark.parametrize(("near", "away"), [(28.0, 1.0), (28.0, -1.0), (29.5, 3.0)])
def test_an_offset_surface_that_turns_sharply_is_as_exact(near, away):
    """An arc that is slow in its middle (with a cusp at ``near`` = 30): its offset turns there
    within a hundredth of its range. 64 equal cells were too wide, and the copy was 0.03, 0.03
    and 1.3 mm off."""
    arc = ((0.0, 0.0), (near, 0.0), (15.0, 15.0 - near), (15.0, 15.0))
    poles = np.array([[[x, y, z] for y in (0.0, 8.0)] for x, z in arc])
    ends = np.array([0.0, 1.0])
    sheet = Patch(poles, np.ones((4, 2)), np.repeat(ends, 4), np.repeat(ends, 2), 3, 1)
    surface = Geom_OffsetSurface(patch_to_geom(sheet), away)
    face = BRepBuilderAPI_MakeFace(surface, 0.0, 1.0, 0.0, 1.0, 1e-7).Face()
    model = nurbs_convert(ShapeHandle.from_shape(face, "bent", prefix="ref"))
    assert max(model.approximated.values()) < 2e-6
    u, v = np.linspace(0.0, 1.0, 2001), 0.4
    want = np.array([surface.Value(float(a), v).Coord() for a in u])
    off = model.patches[0].evaluate(u, np.full(len(u), v)) - want
    assert np.linalg.norm(off, axis=1).max() < 2e-6


@pytest.mark.parametrize("end", [0.965, 0.998])
def test_a_surface_goes_on_to_where_its_trimming_curves_reach(end):
    """Those of some faces pass the end of their surface by a little (SimJEB 466: by up to 4 % of
    its range). The kernel evaluates its last polynomials there, and so has the copy to."""
    whole = _bumpy()
    short = patch_window(whole, (0.0, 0.0), (0.95, 1.0), (None, None))
    assert short.u_range == pytest.approx((0.0, 0.95))
    face = _strip(patch_to_geom(short), end, 0.0, 0.0, 0.9)
    ref = ShapeHandle.from_shape(face, "beyond", prefix="ref")
    model = nurbs_convert(ref)
    patch = model.patches[0]
    assert patch.u_range == pytest.approx((0.0, end))
    u, v = (x.ravel() for x in np.meshgrid(np.linspace(0.0, end, 41), np.linspace(0, 0.9, 11)))
    assert np.linalg.norm(patch.evaluate(u, v) - whole.evaluate(u, v), axis=1).max() < 1e-9
    assert not model.approximated
    assert analyzer_report(model.handle).valid
    assert _off(model.handle) < _off(ref) + 1e-6


def test_an_edge_without_a_trimming_curve_is_projected_and_named():
    """A broken file may lack one: the kernel's converter ended the process on it."""
    round_ = BRepPrimAPI_MakeCylinder(10.0, 30.0).Shape()
    half = BRepAlgoAPI_Cut(round_, BRepPrimAPI_MakeBox(gp_Pnt(-20, 0, -5), 40, 20, 50).Shape())
    ref = ShapeHandle.from_shape(half.Shape(), "half", prefix="ref").copy_for_update()
    idx = ref.index
    wall = idx.surface_types.index("cylinder")
    e = next(e for e, faces in enumerate(idx.edge_faces) if wall in faces
             and not idx.flags[e, wall].seam)  # fmt: skip
    edge, face = _forward(idx, idx.edges[e]), idx.face(idx.faces[wall])
    ShapeBuild_Edge().RemovePCurve(edge, face)
    assert stored_pcurves(edge, face)[0][0] is None
    model = nurbs_convert(ref)
    assert list(model.approximated) == [f"{idx.edges[e]}/{idx.faces[wall]}"]
    assert max(model.approximated.values()) < 1e-6
    assert analyzer_report(model.handle).valid
    assert _off(model.handle) < 1e-6


def test_a_periodic_b_spline_is_written_from_the_seam_of_its_face_on():
    round_ = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 10.0)
    wall = Geom_RectangularTrimmedSurface(round_, 0.0, TURN, 0.0, 30.0)
    surface = geomconvert.SurfaceToBSplineSurface(wall)
    if not surface.IsUPeriodic():
        surface.SetUPeriodic()
    face = BRepBuilderAPI_MakeFace(surface, 1.0, 1.0 + surface.UPeriod(), 0.0, 30.0, 1e-7).Face()
    ref = ShapeHandle.from_shape(face, "periodic", prefix="ref")
    model = nurbs_convert(ref)
    patch = model.patches[0]
    assert patch.u_range == pytest.approx((1.0, 1.0 + surface.UPeriod()))
    assert np.array_equal(patch.poles[0], patch.poles[-1])
    assert analyzer_report(model.handle).valid
    assert _off(model.handle) < _off(ref) + 1e-9


def _disc(start: float) -> ShapeHandle:
    """A short cylinder whose two circles are closed B-splines and begin at ``start``."""
    circle = Geom_Circle(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 10.0)
    curve = Geom_BSplineCurve.DownCast(geomconvert.CurveToBSplineCurve(circle))
    curve.SetPeriodic()
    corner = BRepBuilderAPI_MakeVertex(curve.Value(start)).Vertex()
    edge = BRepBuilderAPI_MakeEdge(curve, corner, corner, start, start + curve.Period()).Edge()
    face = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(edge).Wire(), True).Face()
    return ShapeHandle.from_shape(BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, 5)).Shape(), "disc",
                                  prefix="ref")  # fmt: skip


@pytest.mark.parametrize("start", [0.0, 2e-6, 1.0, 5.0])
def test_an_edge_may_run_over_the_seam_of_its_own_curve(start):
    """Such a circle was read between the knots only and was one point from the seam on: its edge
    counted as 20 mm off its faces, and the morph of ABC 1353 failed."""
    ref = _disc(start)
    model = nurbs_convert(ref)
    circles = [c for c in edge_curves(model).values() if c.v0 == c.v1]
    assert len(circles) == 2
    for c in circles:
        given, a, b = BRep_Tool.Curve(_forward(ref.index, ref.index.edges[c.edge]))
        t = np.linspace(a, b, 60)
        assert (c.a, c.b) == pytest.approx((a, b), abs=1e-12)
        P = np.array([given.Value(float(x)).Coord() for x in t])
        assert np.abs(c.curve.evaluate(t) - P).max() < 1e-12
        assert np.array_equal(c.curve.poles[0], c.curve.poles[-1])
    assert model.settled == {}
    assert analyzer_report(model.handle).valid
    assert topology_signature(model.handle) == topology_signature(ref)
    assert _off(model.handle) < 1e-9


def _tent() -> ShapeHandle:
    """A pyramid: the kernel stores its slanted edges as Bezier curves of degree one."""
    P = [gp_Pnt(10.0 * x, 7.0 * y, 0.0) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    wire = BRepBuilderAPI_MakeWire()
    for a, b in zip(P, P[1:] + P[:1], strict=True):
        wire.Add(BRepBuilderAPI_MakeEdge(a, b).Edge())
    loft = BRepOffsetAPI_ThruSections(True, True)
    loft.AddWire(wire.Wire())
    loft.AddVertex(BRepBuilderAPI_MakeVertex(gp_Pnt(1.0, 0.5, 12.0)).Vertex())
    return ShapeHandle.from_shape(loft.Shape(), "tent", prefix="ref")


def _sheet() -> ShapeHandle:
    """One face on a Bezier surface, whose edges are Bezier curves."""
    P = TColgp_Array2OfPnt(1, 4, 1, 3)
    for i in range(4):
        for j in range(3):
            P.SetValue(i + 1, j + 1, gp_Pnt(5.0 * i, 6.0 * j, math.sin(i + 2.0 * j)))
    face = BRepBuilderAPI_MakeFace(Geom_BezierSurface(P), 1e-7).Face()
    return ShapeHandle.from_shape(face, "sheet", prefix="ref")


@pytest.mark.parametrize("part", [_tent, _sheet])
def test_bezier_curves_and_surfaces_are_written_as_b_splines(part):
    """The copy refused every part with such an edge ('Failed to downcast Geom_BezierCurve')."""
    ref = part()
    curves = [BRep_Tool.Curve(_forward(ref.index, e))[0] for e in ref.index.edges]
    assert any(c.IsKind("Geom_BezierCurve") for c in curves)
    model = nurbs_convert(ref)
    idx = model.handle.index
    for e in idx.edges:
        assert BRep_Tool.Curve(_forward(idx, e))[0].IsKind("Geom_BSplineCurve")
    for f in idx.faces:
        assert BRep_Tool.Surface(idx.face(f)).IsKind("Geom_BSplineSurface")
    assert model.approximated == {}
    assert analyzer_report(model.handle).valid
    assert topology_signature(model.handle) == topology_signature(ref)
    assert _off(model.handle) < 1e-9
    assert np.abs(vertex_positions(model.handle) - vertex_positions(ref)).max() == 0.0
    assert set(edge_curves(model)) == set(range(len(idx.edges)))
