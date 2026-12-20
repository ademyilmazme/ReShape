"""The CAD repair workspace operations (report 31) on solids with known answers."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_Transform,
)
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Compound
from OCC.Core.BRep import BRep_Builder

import reshape.api as api
from reshape.edit import (
    delete_faces,
    edge_chains,
    merge_faces,
    remove_extra_edges,
    remove_small_faces,
    small_faces,
    split_face,
    stitch,
    tangent_faces,
)
from reshape.edit.check import check_geometry
from reshape.kernel import ShapeHandle, write_brep
from reshape.kernel.checks import analyzer_report, closure_report
from reshape.kernel.edit_graph import face_graph
from reshape.kernel.queries import volume

TOL = 0.1


def _h(shape) -> ShapeHandle:
    return ShapeHandle.from_shape(shape, "test")


@pytest.fixture(scope="module")
def two_boxes() -> ShapeHandle:
    """Two boxes fused side by side: four of the faces are split in two coplanar halves."""
    a = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 10.0, 10.0, 10.0).Shape()
    b = BRepPrimAPI_MakeBox(gp_Pnt(10, 0, 0), 10.0, 10.0, 10.0).Shape()
    return _h(BRepAlgoAPI_Fuse(a, b).Shape())


@pytest.fixture(scope="module")
def faceted_cylinder() -> ShapeHandle:
    """A 64-sided prism of radius 10 (a faceted cylinder: chord error 0.012 mm)."""
    poly = BRepBuilderAPI_MakePolygon()
    for k in range(64):
        t = 2 * math.pi * k / 64
        poly.Add(gp_Pnt(10 * math.cos(t), 10 * math.sin(t), 0.0))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()
    return _h(BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, 20)).Shape())


def _top(g, z: float) -> list[int]:
    return [k for k in range(g.n_faces) if abs(g.centre[k][2] - z) < 1e-6]


def _valid_solid(h: ShapeHandle) -> bool:
    return analyzer_report(h).valid and not closure_report(h).free_edges


def test_merge_faces_on_one_plane_is_exact(two_boxes):
    g = face_graph(two_boxes)
    assert g.n_faces == 10
    out, o = merge_faces(two_boxes, _top(g, 10.0), TOL)
    assert o.ok and out is not None and o.faces_after == 9
    assert o.method.startswith("exact") and o.change_mm == pytest.approx(0.0, abs=1e-6)
    assert _valid_solid(out) and volume(out) == pytest.approx(2000.0, rel=1e-9)
    assert len(o.changed_faces) == 1  # the merged top face


def test_remove_extra_edges_merges_every_coplanar_pair_but_keeps_sharp_edges(two_boxes):
    out, o = remove_extra_edges(two_boxes, None, TOL)
    assert o.ok and o.faces_after == 6 and o.edges_after == 12  # a plain box
    assert o.change_mm == pytest.approx(0.0, abs=1e-6) and _valid_solid(out)


def test_faces_meeting_at_a_sharp_edge_are_not_merged(two_boxes):
    g = face_graph(two_boxes)
    top, side = _top(g, 10.0)[0], next(k for k in range(g.n_faces) if abs(g.centre[k][1]) < 1e-6)
    out, o = merge_faces(two_boxes, [top, side], TOL)
    assert out is None and not o.ok and o.faces_after == o.faces_before


def test_faceted_cylinder_is_refitted_as_a_cylinder_and_its_polygons_become_curves(
    faceted_cylinder,
):
    g = face_graph(faceted_cylinder)
    sides = tangent_faces(g, [0 if g.face_type[0] == "plane" and abs(g.centre[0][2] - 10) < 1
                              else next(k for k in range(g.n_faces) if abs(g.centre[k][2] - 10) < 1)],
                          20.0)  # fmt: skip
    assert len(sides) == 64  # the facets, not the caps (90 degrees)
    out, o = merge_faces(faceted_cylinder, sides, TOL)
    assert o.ok and o.faces_after == 3 and "cylinder" in o.method
    assert o.change_mm <= TOL and _valid_solid(out)
    out2, o2 = remove_extra_edges(out, None, TOL)
    assert o2.ok and o2.edges_after < o2.edges_before and _valid_solid(out2)
    assert o2.change_mm <= TOL
    # the caps' polygons are one curve each now: no run of edges left
    assert not edge_chains(face_graph(out2), None, 20.0, face_graph(out2).edge_tangents)


def test_split_then_remove_the_sliver(two_boxes):
    box = _h(BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 10.0, 10.0, 10.0).Shape())
    g = face_graph(box)
    top = _top(g, 10.0)[0]
    out, o = split_face(box, top, (0.05, 5.0, 10.0), (1.0, 0.0, 0.0), TOL)
    assert o.ok and o.faces_after == 7 and o.change_mm == pytest.approx(0.0, abs=1e-6)
    gs = face_graph(out)
    assert small_faces(gs, TOL)  # the 0.05 mm strip
    clean, o2 = remove_small_faces(out, None, TOL)
    assert o2.ok and o2.faces_after == 6 and _valid_solid(clean)
    assert volume(clean) == pytest.approx(1000.0, rel=1e-9)


def test_delete_face_and_heal_removes_a_hole():
    box = BRepPrimAPI_MakeBox(gp_Pnt(-10, -10, 0), 20.0, 20.0, 10.0).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -1), gp_Dir(0, 0, 1)), 3.0, 12.0).Shape()
    h = _h(BRepAlgoAPI_Cut(box, hole).Shape())
    g = face_graph(h)
    cyl = [k for k in range(g.n_faces) if g.face_type[k] == "cylinder"]
    # deleting is intended: the change is measured and reported, not held to 0.1 mm (the hole
    # wall at mid-height is 5 mm from the top and bottom faces now); the result must still be
    # one valid solid
    out, o = delete_faces(h, cyl, TOL)
    assert o.ok and o.faces_after == 6 and _valid_solid(out)
    assert volume(out) == pytest.approx(4000.0, rel=1e-9)
    assert o.change_mm == pytest.approx(5.0, abs=0.05) and "intended change" in o.warnings[0]


def test_face_removal_must_stay_in_the_region_of_the_removed_faces():
    """``confined_change`` (the guard of Analysis Situs' face suppression): removing the hole
    wall may add the hole's material back, but not material far from it (a neighbour extended
    round its periodic surface gives such a valid but wrong solid)."""
    from reshape.kernel.feature_geom import confined_change, defeature

    box = BRepPrimAPI_MakeBox(gp_Pnt(-50, -50, 0), 100.0, 100.0, 10.0).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -1), gp_Dir(0, 0, 1)), 3.0, 12.0).Shape()
    h = _h(BRepAlgoAPI_Cut(box, hole).Shape())
    g = face_graph(h)
    cyl = [k for k in range(g.n_faces) if g.face_type[k] == "cylinder"]
    out, why = defeature(h, cyl)
    assert out is not None
    assert why == ""
    assert confined_change(h, cyl, out) == (True, "")
    # the same removal claimed for a solid that also lost a slab far from the hole
    slab = BRepPrimAPI_MakeBox(gp_Pnt(30, 30, -1), 20.0, 20.0, 12.0).Shape()
    wrong = _h(BRepAlgoAPI_Cut(out.shape, slab).Shape())
    ok, why = confined_change(h, cyl, wrong)
    assert not ok
    assert "more than the region of the removed faces" in why
    # the input is not touched by the removal (it runs on a copy)
    assert face_graph(h).n_faces == g.n_faces


def test_a_removal_must_change_the_volume_in_the_direction_of_its_rim():
    """A hole's rim is convex: removing its wall must add material; a boss's base is concave:
    removing it must take material away (the sign guard of Analysis Situs' suppression)."""
    from reshape.edit.operations import _rim_sign
    from reshape.kernel.feature_geom import confined_change, defeature

    box = BRepPrimAPI_MakeBox(gp_Pnt(-50, -50, 0), 100.0, 100.0, 10.0).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -1), gp_Dir(0, 0, 1)), 3.0, 12.0).Shape()
    h = _h(BRepAlgoAPI_Cut(box, hole).Shape())
    g = face_graph(h)
    cyl = [k for k in range(g.n_faces) if g.face_type[k] == "cylinder"]
    assert _rim_sign(g, cyl) == 1
    out, why = defeature(h, cyl, 1)
    assert out is not None
    assert why == ""
    ok, why = confined_change(h, cyl, out, -1)  # the same result claimed for a protrusion
    assert not ok
    assert "should make it shrink" in why
    pin = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 10), gp_Dir(0, 0, 1)), 3.0, 5.0).Shape()
    hb = _h(BRepAlgoAPI_Fuse(box, pin).Shape())
    gb = face_graph(hb)
    boss = [k for k in range(gb.n_faces) if gb.face_type[k] == "cylinder"
            or (gb.face_type[k] == "plane" and gb.centre[k][2] > 14.0)]  # fmt: skip
    assert _rim_sign(gb, boss) == -1
    out, why = delete_faces(hb, boss, TOL)
    assert why.ok
    assert volume(out) == pytest.approx(100 * 100 * 10, rel=1e-9)


def test_genus_counts_the_holes_through_a_solid():
    from reshape.kernel.checks import genus

    box = BRepPrimAPI_MakeBox(20.0, 20.0, 10.0).Shape()

    def hole(x):
        axis = gp_Ax2(gp_Pnt(x, 10, -1), gp_Dir(0, 0, 1))
        return BRepPrimAPI_MakeCylinder(axis, 2.0, 12.0).Shape()

    assert genus(_h(box)) == 0
    assert genus(_h(BRepAlgoAPI_Cut(box, hole(10)).Shape())) == 1
    assert genus(_h(BRepAlgoAPI_Cut(BRepAlgoAPI_Cut(box, hole(5)).Shape(), hole(15)).Shape())) == 2


def test_a_lone_fillet_that_defeaturing_cannot_remove_is_refused_not_patched():
    """One fillet of a filleted box runs into corner patches: Defeaturing cannot remove it
    alone, and a patch over its hole would only round the edge again."""
    from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCC.Core.TopAbs import TopAbs_EDGE

    b = BRepPrimAPI_MakeBox(20.0, 20.0, 10.0).Shape()
    mf = BRepFilletAPI_MakeFillet(b)
    ex = TopExp_Explorer(b, TopAbs_EDGE)
    while ex.More():
        mf.Add(2.0, ex.Current())
        ex.Next()
    h = _h(mf.Shape())
    g = face_graph(h)
    one = [k for k in range(g.n_faces) if g.face_type[k] == "cylinder"][:1]
    out, o = delete_faces(h, one, TOL)
    assert out is None
    assert not o.ok
    assert "fillets" in o.message


def test_stitch_closes_a_gap():
    box = BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape()
    comp, bld = TopoDS_Compound(), BRep_Builder()
    bld.MakeCompound(comp)
    ex = TopExp_Explorer(box, TopAbs_FACE)
    first = True
    while ex.More():
        f = ex.Current()
        if first:  # one face 0.02 mm away from the others: a gap
            t = gp_Trsf()
            t.SetTranslation(gp_Vec(0.0, 0.0, 0.0) if False else gp_Vec(-0.02, 0.0, 0.0))
            f = BRepBuilderAPI_Transform(f, t, True).Shape()
            first = False
        bld.Add(comp, f)
        ex.Next()
    h = _h(comp)
    assert closure_report(h).free_edges
    out, o = stitch(h, TOL)
    assert o.ok and _valid_solid(out) and o.detail["free_edges_after"] == 0
    assert o.change_mm <= TOL


def test_check_geometry_reports_findings_with_entities(two_boxes, tmp_path):
    rep = check_geometry(two_boxes, TOL, self_intersection=False)
    by = {f["check"]: f for f in rep["findings"]}
    assert by["validity"]["status"] == "pass" and by["closure"]["status"] == "pass"
    assert rep["figures"]["faces"] == 10 and rep["figures"]["volume_mm3"] == pytest.approx(2000.0)
    # deviation from a mesh of itself: zero
    from reshape.kernel.tessellate import tessellate

    fm = tessellate(two_boxes, 0.01)
    rep = check_geometry(two_boxes, TOL, self_intersection=False, mesh=(fm.vertices, fm.triangles))
    assert rep["figures"]["deviation"]["max_mm"] == pytest.approx(0.0, abs=1e-6)


def test_api_edit_cad_writes_brep_and_step_and_returns_the_graph(two_boxes, tmp_path):
    src = tmp_path / "v0.brep"
    write_brep(two_boxes, src)
    g = api.cad_topology(src, out=tmp_path / "copy.brep")
    assert len(g["area"]) == 10 and (tmp_path / "copy.brep").is_file()
    top = [k for k, c in enumerate(g["centre"]) if abs(c[2] - 10.0) < 1e-6]
    d = api.edit_cad("merge_faces", src, tmp_path / "v1.brep", faces=top)
    assert d["ok"] and d["out"] and d["step"] and len(d["graph"]["area"]) == 9
    assert api.step_properties(d["step"])["faces"] == 9
    assert api.select_tangent_faces(g, [top[0]], 20.0) == top  # stops at the sharp edges
    with pytest.raises(ValueError):
        api.edit_cad("explode", src, tmp_path / "x.brep")


def test_edge_chains_follow_a_polyline_and_stop_at_sharp_turns():
    # a square loop of 8 edges between faces 0 and 1: 4 smooth runs at 20 degrees (sharp corners)
    pts = [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
    ev = [(k, (k + 1) % 8) for k in range(8)]
    tang = []
    for a, b in ev:
        d = np.array([*np.subtract(pts[b], pts[a]), 0.0], float)
        d /= np.linalg.norm(d)
        tang.append([d, d])
    graph = {"edge_vertices": ev, "edge_faces": [[0, 1]] * 8,
             "edge_angle": [10.0] * 8}  # fmt: skip
    runs = edge_chains(graph, None, 20.0, np.array(tang))
    assert sorted(len(c) for c, _ in runs) == [2, 2, 2, 2]
    runs = edge_chains(graph, None, 95.0, np.array(tang))  # corners allowed: one closed run
    assert [len(c) for c, _ in runs] == [8]


def test_a_selected_sharp_boundary_run_is_joined_and_stays_sharp(faceted_cylinder):
    g = face_graph(faceted_cylinder)
    sides = [k for k in range(g.n_faces) if abs(g.centre[k][2] - 10.0) < 1.0]
    out, _ = merge_faces(faceted_cylinder, sides, TOL)
    g2 = face_graph(out)
    bottom = [j for j in range(g2.n_edges) if abs(g2.edge_mid[j][2]) < 1e-6]
    assert len(bottom) == 64 and all(g2.edge_angle[j] > 80 for j in bottom)  # a sharp boundary
    out2, o = remove_extra_edges(out, bottom, TOL)
    assert o.ok and o.edges_after == o.edges_before - 63 and _valid_solid(out2)
    g3 = face_graph(out2)
    assert all(g3.edge_angle[j] > 80 for j in range(g3.n_edges) if abs(g3.edge_mid[j][2]) < 1e-6)


def test_tangent_selection_fills_enclosed_islands_but_not_features():
    # faces 0..3 around island 4 (smooth at 25 degrees); face 5 a wall at 90 degrees inside 6
    graph = {"area": [1.0] * 8,
             "edge_faces": [[0, 1], [1, 2], [2, 3], [3, 0], [0, 4], [1, 4], [2, 4], [3, 4],
                            [6, 5], [6, 7]],
             "edge_angle": [5.0, 5.0, 5.0, 5.0, 25.0, 25.0, 25.0, 25.0, 90.0, 5.0]}  # fmt: skip
    assert tangent_faces(graph, [0], 20.0) == [0, 1, 2, 3, 4]  # the island at 25 <= 40
    assert tangent_faces(graph, [6], 20.0) == [6, 7]  # the wall at 90 stays out
