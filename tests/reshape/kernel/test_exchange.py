"""Forms of a solid for CAD systems that do not take every STEP file rightly (report 40)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_Copy,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_Transform,
)
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeTorus,
)
from OCC.Core.BRepTools import breptools
from OCC.Core.Geom import (
    Geom_Circle,
    Geom_CylindricalSurface,
    Geom_RectangularTrimmedSurface,
)
from OCC.Core.GeomAbs import GeomAbs_BSplineCurve, GeomAbs_Circle
from OCC.Core.gp import gp_Ax2, gp_Ax3, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCC.Core.TopoDS import topods

from reshape.kernel import BRepDistance, ShapeHandle, area, read_step, volume, write_step
from reshape.kernel.exchange import halved, turned, within_radius
from reshape.kernel.facegeom import surface_deviation
from reshape.kernel.facepoints import solid_points
from reshape.kernel.ownperiod import begun_at_faces
from reshape.validation.sameshape import same_shape


def _handle(shape) -> ShapeHandle:
    return ShapeHandle.from_shape(shape, "t")


def _edges(shape) -> list:
    index = _handle(shape).index
    return [index.edge(e) for e in index.edges]


def _drilled() -> object:
    """A block with a hole through it and a ring: closed faces of three kinds and closed edges."""
    block = BRepPrimAPI_MakeBox(gp_Pnt(-20, -15, 0), 40.0, 30.0, 12.0).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(3, 2, -1), gp_Dir(0, 0, 1)), 5.0, 14.0).Shape()
    groove = BRepPrimAPI_MakeTorus(gp_Ax2(gp_Pnt(3, 2, 12), gp_Dir(0, 0, 1)), 9.0, 2.0).Shape()
    return BRepAlgoAPI_Cut(BRepAlgoAPI_Cut(block, hole).Shape(), groove).Shape()


def _closed_faces(shape) -> int:
    index = _handle(shape).index
    faces = [topods.Face(index.face(f)) for f in index.faces]
    return sum(any(BRep_Tool.IsClosed(topods.Edge(e), f) for e in _edges(f)) for f in faces)


def test_halved_is_the_same_solid_without_closed_faces_and_edges(tmp_path):
    solid = _drilled()
    before = breptools.WriteToString(solid)
    assert _closed_faces(solid) >= 2
    out = halved(solid)
    assert breptools.WriteToString(solid) == before
    assert BRepCheck_Analyzer(out).IsValid()
    assert _closed_faces(out) == 0
    for e in _edges(out):
        a, b = BRep_Tool.Range(topods.Edge(e))
        curve = BRepAdaptor_Curve(topods.Edge(e))
        assert curve.Value(a).Distance(curve.Value(b)) > 1e-3, "a closed edge is left"
    assert (volume(out), area(out)) == pytest.approx((volume(solid), area(solid)), rel=1e-9)
    for a, b in ((solid, out), (out, solid)):
        points = solid_points(_handle(a), 300).all
        assert BRepDistance(b).distance(points).distance.max() < 1e-6
    write_step(out, tmp_path / "h.step")
    again = read_step(tmp_path / "h.step").handle
    assert volume(again) == pytest.approx(volume(solid), rel=1e-9)


def test_distances_to_faces_that_reach_beyond_their_trimmed_surface():
    """The kernel's own halving leaves a half that lies across the end of the period on a trimmed
    surface that ends there. The foot of a point on the rest of it was not found: a bracket's
    halves were 3.2 mm off."""
    cylinder = Geom_CylindricalSurface(gp_Ax3(), 5.0)
    first, last = 5.4, 5.4 + math.pi
    face = BRepBuilderAPI_MakeFace(cylinder, first, last, 0.0, 10.0, 1e-9).Face()
    edges, build = _edges(face), BRep_Builder()
    curves = [BRep_Tool.CurveOnSurface(topods.Edge(e), face)[:3] for e in edges]
    short = Geom_RectangularTrimmedSurface(cylinder, first, 2.0 * math.pi, 0.0, 10.0)
    build.UpdateFace(face, short, face.Location(), 1e-7)
    for e, (curve, a, b) in zip(edges, curves, strict=True):
        build.UpdateEdge(topods.Edge(e), curve, face, 1e-7)
        build.Range(topods.Edge(e), face, a, b)
    assert BRep_Tool.Surface(face).Bounds()[1] < breptools.UVBounds(face)[1] - 1.0
    angles = np.linspace(first + 0.01, last - 0.01, 40)
    at = np.stack([7.0 * np.cos(angles), 7.0 * np.sin(angles), np.full(40, 4.0)], axis=1)
    assert BRepDistance(face).distance(at).distance == pytest.approx(np.full(40, 2.0), abs=1e-9)


def test_halves_of_a_closed_spline_edge_have_curves_of_their_own():
    from test_ownperiod import _wall  # the wall of an elliptic bar: its rims are closed splines

    out = halved(_wall(0.3))
    for e in _edges(out):
        curve, a, b = BRep_Tool.Curve(topods.Edge(e))
        if curve.DynamicType().Name() == "Geom_BSplineCurve":
            assert not curve.IsPeriodic()
            assert (curve.FirstParameter(), curve.LastParameter()) == pytest.approx((a, b))


def _strip(radius: float):
    """A plate of 40 x 10 x 5 mm one edge of which lies on a circle of ``radius``."""
    solid = BRepBuilderAPI_Copy(BRepPrimAPI_MakeBox(40.0, 10.0, 5.0).Shape()).Shape()
    edge = max(_edges(solid), key=lambda e: BRep_Tool.Range(topods.Edge(e))[1])
    edge = topods.Edge(edge)
    curve, a, b = BRep_Tool.Curve(edge)
    ends = [curve.Value(t) for t in (a, b)]
    way = gp_Vec(*ends)
    half = math.asin(0.5 * way.Magnitude() / radius)
    side = gp_Vec(0, 0, 1).Crossed(way).Normalized()
    middle = gp_Pnt(*(0.5 * (p + q) for p, q in zip(ends[0].Coord(), ends[1].Coord(), strict=True)))
    centre = middle.Translated(side.Multiplied(radius * math.cos(half)))
    frame = gp_Ax2(centre, gp_Dir(0, 0, 1), gp_Dir(gp_Vec(centre, ends[0])))
    circle = Geom_Circle(frame, radius)
    assert circle.Value(2 * half).Distance(ends[1]) < 1e-6
    build = BRep_Builder()
    build.UpdateEdge(edge, circle, 1e-4)
    build.Range(edge, 0.0, 2 * half, True)
    return solid


@pytest.mark.parametrize("radius", [2e7, 9.27e7])
def test_arcs_on_huge_circles_become_splines(radius):
    solid = _strip(radius)
    kinds = [BRepAdaptor_Curve(topods.Edge(e)).GetType() for e in _edges(solid)]
    assert kinds.count(GeomAbs_Circle) == 1
    assert within_radius(solid, 1e9) is solid
    out = within_radius(solid, 9e6)
    now = [BRepAdaptor_Curve(topods.Edge(e)).GetType() for e in _edges(out)]
    k = kinds.index(GeomAbs_Circle)
    assert now[k] == GeomAbs_BSplineCurve
    assert now.count(GeomAbs_Circle) == 0
    (c0, a0, b0), (c1, a1, b1) = (BRep_Tool.Curve(topods.Edge(_edges(s)[k])) for s in (solid, out))
    assert (a1, b1) == pytest.approx((a0, b0), abs=1e-18)
    for t in np.linspace(0.0, 1.0, 21).tolist():  # the same points at the same parameters
        there, here = (c.Value(a + t * (b - a)) for c, a, b in ((c0, a0, b0), (c1, a1, b1)))
        assert here.Distance(there) < 2e-6


def test_a_closed_wall_is_written_with_a_surface_that_begins_at_its_seam(tmp_path):
    from test_ownperiod import _wall

    wall = _wall(0.3)
    out = begun_at_faces(wall)
    assert begun_at_faces(out) is out
    lo = breptools.UVBounds(topods.Face(wall))[0]
    assert BRep_Tool.Surface(topods.Face(out)).Bounds()[0] == pytest.approx(lo, abs=1e-9)
    write_step(wall, tmp_path / "w.step")
    face = read_step(tmp_path / "w.step").handle.index
    face = topods.Face(face.face(face.faces[0]))
    u0, u1, *_ = breptools.UVBounds(face)
    s0, s1, *_ = BRep_Tool.Surface(face).Bounds()
    assert (u0, u1) == pytest.approx((s0, s1), abs=1e-6)


@pytest.mark.parametrize("start", [0.0, 0.3, 0.9])
def test_such_a_wall_is_compared_with_the_one_that_was_written(start, tmp_path):
    """The file's surface has a knot more, where the face begins, and no bound held for the two: a
    vane that came back within 1e-8 mm failed, 0.36 mm off by a wrong distance of the kernel's."""
    from test_ownperiod import _wall

    wall = _handle(_wall(start))
    write_step(wall, tmp_path / "w.step")
    same = same_shape(wall, read_step(tmp_path / "w.step").handle)
    assert not same.reasons
    assert not same.unproven
    assert same.surfaces["exact"] == 1
    assert same.surfaces["max_mm"] < 1e-9


def test_a_wall_that_begins_a_hair_before_its_surface_is_compared_too():
    """What comes back from a file may do so by the rounding of its numbers. Begun there, it has a
    knot more than the one that was written, and a face of an ABC part stayed undecided."""
    from test_ownperiod import _wall

    exact, hair = _handle(_wall(0.0)), _handle(_wall(-3e-9))
    assert begun_at_faces(hair.shape) is not hair.shape
    for a, b in ((exact, hair), (hair, exact)):
        ((off, basis),) = surface_deviation(a, b)
        assert basis == "exact"
        assert off < 1e-9


def _kinds(shape) -> list[str]:
    index = _handle(shape).index
    faces = [topods.Face(index.face(f)) for f in index.faces]
    return [BRep_Tool.Surface(f).DynamicType().Name() for f in faces]


@pytest.mark.parametrize("mirrored", [False, True])
def test_a_torus_becomes_the_surface_its_circle_makes(tmp_path, mirrored):
    """Also in a left-handed frame, as mirroring makes it."""
    solid = _drilled()
    if mirrored:
        mirror = gp_Trsf()
        mirror.SetMirror(gp_Ax2(gp_Pnt(1, 2, 3), gp_Dir(1, 2, 0.5)))
        solid = BRepBuilderAPI_Transform(solid, mirror, True).Shape()
    before = breptools.WriteToString(solid)
    made = turned(solid)
    assert breptools.WriteToString(solid) == before
    was, now = _kinds(solid), _kinds(made)
    assert was.count("Geom_ToroidalSurface") == 1
    assert now == [k.replace("ToroidalSurface", "SurfaceOfRevolution") for k in was]
    assert BRepCheck_Analyzer(made).IsValid()
    write_step(made, tmp_path / "turned.step")
    for other in (_handle(made), read_step(tmp_path / "turned.step").handle):
        assert volume(other) == pytest.approx(volume(solid), rel=1e-7)
        assert area(other) == pytest.approx(area(solid), rel=1e-7)
        drawn = solid_points(other, 400).all
        assert BRepDistance(_handle(solid)).distance(drawn).distance.max() < 1e-6


def test_without_a_torus_nothing_is_turned():
    block = BRepPrimAPI_MakeBox(4.0, 3.0, 2.0).Shape()
    assert turned(block) is block
