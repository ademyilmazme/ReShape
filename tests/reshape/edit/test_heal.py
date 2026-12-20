# ruff: noqa: PT018
"""Healing operations of the CAD repair workspace: Simplify, Fix Inexact Edges, Remove Short
Edges, Fill (report 31, section 7)."""

from __future__ import annotations

import math

import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_NurbsConvert,
    BRepBuilderAPI_Sewing,
)
from OCC.Core.BRepLib import breplib
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
)
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

import reshape.api as api
from reshape.edit import fill, fix_inexact_edges, remove_short_edges, simplify
from reshape.kernel import ShapeHandle, write_brep
from reshape.kernel.checks import analyzer_report, closure_report, tolerance_report
from reshape.kernel.edit_graph import face_graph
from reshape.kernel.edit_ops import split_face_by_plane
from reshape.kernel.queries import volume

TOL = 0.1


def _h(shape) -> ShapeHandle:
    return ShapeHandle.from_shape(shape, "test")


def _valid_solid(h: ShapeHandle) -> bool:
    return analyzer_report(h).valid and not closure_report(h).free_edges


def _nurbs_block() -> ShapeHandle:
    """A block with a through hole, every face converted to a B-spline (as a morph leaves it)."""
    box = BRepPrimAPI_MakeBox(20, 20, 10).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(10, 10, -1), gp_Dir(0, 0, 1)), 4, 12).Shape()
    return _h(BRepBuilderAPI_NurbsConvert(BRepAlgoAPI_Cut(box, hole).Shape(), True).Shape())


def test_simplify_turns_bspline_edges_on_analytic_faces_into_lines_and_circles():
    from collections import Counter

    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.GeomAdaptor import GeomAdaptor_Curve
    from OCC.Core.GeomAbs import GeomAbs_BSplineCurve, GeomAbs_Circle, GeomAbs_Line
    from OCC.Core.TopAbs import TopAbs_EDGE
    from OCC.Core.TopExp import topexp
    from OCC.Core.TopTools import TopTools_IndexedMapOfShape
    from OCC.Core.TopoDS import topods

    out, o = simplify(_nurbs_block(), None, TOL)
    assert o.ok
    assert _valid_solid(out)
    assert o.detail["edges"]["converted"] == 14
    m = TopTools_IndexedMapOfShape()
    topexp.MapShapes(out.shape, TopAbs_EDGE, m)
    kinds = Counter(GeomAdaptor_Curve(BRep_Tool.Curve(topods.Edge(m.FindKey(i)))[0]).GetType()
                    for i in range(1, m.Size() + 1))  # fmt: skip
    # the box's 12 edges are lines, the hole's ends circles; its seam keeps its curve
    assert kinds[GeomAbs_Line] == 12
    assert kinds[GeomAbs_Circle] == 2
    assert kinds[GeomAbs_BSplineCurve] == 1
    assert o.change_mm == pytest.approx(0.0, abs=1e-6)


def test_a_large_radius_band_keeps_its_radius_instead_of_becoming_a_plane():
    """A 20 mm wide band of a 600 mm cylinder (sagitta 0.083 mm) lies within 0.1 mm of a
    plane; OpenCascade's simplest type is that plane, but its minimum-gap cylinder is exact."""
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder
    from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

    from reshape.kernel.edit_heal import canonical_surface

    sector = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 600.0, 10.0,
                                      20.0 / 600.0).Shape()  # fmt: skip
    h = _h(BRepBuilderAPI_NurbsConvert(sector, True).Shape())
    g = face_graph(h)
    band = max(range(g.n_faces), key=lambda k: g.centre[k][0])  # the curved side, at x = R
    surf, gap = canonical_surface(h, band, TOL)
    assert surf.DynamicType().Name() == "Geom_CylindricalSurface"
    assert gap < 1e-6


def test_simplify_moves_bspline_faces_back_onto_planes_and_cylinders():
    h = _nurbs_block()
    assert set(face_graph(h).face_type) == {"bspline"}
    out, o = simplify(h, None, TOL)
    assert o.ok and _valid_solid(out) and o.change_mm == pytest.approx(0.0, abs=1e-6)
    assert sorted(face_graph(out).face_type) == ["cylinder"] + ["plane"] * 6
    assert volume(out) == pytest.approx(20 * 20 * 10 - math.pi * 16 * 10, rel=1e-6)


def test_fill_closes_a_missing_face_with_a_plane():
    box = BRepPrimAPI_MakeBox(10, 10, 10).Shape()
    sew, ex = BRepBuilderAPI_Sewing(1e-6), TopExp_Explorer(box, TopAbs_FACE)
    faces = []
    while ex.More():
        faces.append(ex.Current())
        ex.Next()
    g = face_graph(_h(box))
    top = max(range(g.n_faces), key=lambda k: g.centre[k][2])
    for k, f in enumerate(faces):
        if k != top:
            sew.Add(f)
    sew.Perform()
    open_box = _h(sew.SewedShape())
    assert closure_report(open_box).free_edges
    out, o = fill(open_box, (), TOL)
    assert o.ok and o.faces_after == 6 and _valid_solid(out)
    assert volume(out) == pytest.approx(1000.0, rel=1e-9)
    assert o.detail["planes"] == 1 and "intended change" in o.warnings[0]


def test_fill_patches_a_removed_half_cylinder_tangent_to_the_other_half():
    cyl = _h(BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 5, 10).Shape())
    side = face_graph(cyl).face_type.index("cylinder")
    cut, why = split_face_by_plane(cyl, side, (0, 0, 0), (1, 0, 0))
    assert cut is not None, why
    g = face_graph(cut)
    half = next(k for k in range(g.n_faces) if g.face_type[k] == "cylinder" and g.centre[k][0] > 0)
    out, o = fill(cut, [half], TOL)
    assert o.ok and _valid_solid(out) and o.detail["patches"] == 1
    # tangent along the straight edges (the other half continues smoothly), only through the
    # circular ones (a sharp edge with the end faces): the patch is the half cylinder again
    assert volume(out) == pytest.approx(math.pi * 25 * 10, rel=0.01)
    assert o.change_mm <= TOL and o.max_tolerance_mm <= TOL


def test_fix_inexact_edges_lowers_a_tolerance_the_geometry_does_not_need():
    box = BRepPrimAPI_MakeBox(10, 10, 10).Shape()
    BRep_Builder().UpdateEdge(topods.Edge(TopExp_Explorer(box, TopAbs_EDGE).Current()), 0.05)
    breplib.UpdateTolerances(box, False)
    h = _h(box)
    assert tolerance_report(h).max_mm == pytest.approx(0.05)
    out, o = fix_inexact_edges(h, None, TOL)
    assert o.ok and _valid_solid(out) and o.detail["lowered"] == 1
    assert tolerance_report(out).max_mm < 1e-6  # the edge and its vertices


def test_remove_short_edges_merges_a_tiny_edge():
    poly = BRepBuilderAPI_MakePolygon()
    for x, y in ((0, 0), (10, 0), (10, 10), (0.02, 10), (0, 9.98)):  # a 0.028 mm edge
        poly.Add(gp_Pnt(x, y, 0))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()
    h = _h(BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, 5)).Shape())
    out, o = remove_short_edges(h, TOL)
    assert o.ok and _valid_solid(out) and o.edges_after == o.edges_before - 2
    assert o.change_mm <= TOL


def test_api_offers_the_healing_operations(tmp_path):
    healing = {"simplify", "fix_inexact_edges", "remove_short_edges", "fill"}
    assert healing <= set(api.EDIT_OPERATIONS)
    src = tmp_path / "nurbs.brep"
    write_brep(_nurbs_block(), src)
    d = api.edit_cad("simplify", src, tmp_path / "v1.brep", tolerance_mm=TOL)
    assert d["ok"] and (tmp_path / "v1.brep").exists() and (tmp_path / "v1.step").exists()
    assert d["graph"]["face_type"].count("plane") == 6
