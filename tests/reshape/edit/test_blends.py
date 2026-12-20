"""Fillet recognition (``kernel.edit_blends``, the curvature test of Analysis Situs) and the
convex/concave edges of the face graph, on solids with known fillets."""

from __future__ import annotations

import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer

import reshape.api as api
from reshape.edit import delete_faces
from reshape.kernel import ShapeHandle, write_brep
from reshape.kernel.checks import analyzer_report
from reshape.kernel.edit_blends import blend_faces
from reshape.kernel.edit_graph import face_graph
from reshape.kernel.queries import volume


def _filleted(shape, radius: float):
    mf = BRepFilletAPI_MakeFillet(shape)
    ex = TopExp_Explorer(shape, TopAbs_EDGE)
    while ex.More():
        mf.Add(radius, ex.Current())
        ex.Next()
    return ShapeHandle.from_shape(mf.Shape(), "test")


def _l_prism():
    step = BRepPrimAPI_MakeBox(gp_Pnt(10, -1, 5), 11, 12, 6).Shape()
    return BRepAlgoAPI_Cut(BRepPrimAPI_MakeBox(20, 10, 10).Shape(), step).Shape()


def test_edges_are_convex_or_concave():
    g = face_graph(ShapeHandle.from_shape(BRepPrimAPI_MakeBox(10, 10, 10).Shape(), "box"))
    assert (g.edge_convex == 1).all()
    g = face_graph(ShapeHandle.from_shape(_l_prism(), "L"))
    assert (g.edge_convex == -1).sum() == 1
    assert (g.edge_convex == 1).sum() == g.n_edges - 1
    # the fillets of a filleted box meet their neighbours tangentially
    box = _filleted(BRepPrimAPI_MakeBox(20, 20, 10).Shape(), 2.0)
    assert (face_graph(box).edge_convex == 0).all()


def test_rounds_and_corner_patches_of_a_filleted_box():
    h = _filleted(BRepPrimAPI_MakeBox(20, 20, 10).Shape(), 2.0)
    b = blend_faces(h, face_graph(h), 5.0)
    edge = [x for x in b if x.kind == "edge"]
    vertex = [x for x in b if x.kind == "vertex"]
    assert len(edge) == 12
    assert len(vertex) == 8
    assert all(x.convex for x in b)
    assert all(x.radius_mm == pytest.approx(2.0, rel=1e-6) for x in b)
    assert blend_faces(h, face_graph(h), 1.0) == []  # all larger than the limit


def test_a_concave_fillet_and_a_boss_wall_that_is_no_fillet():
    L = _filleted(_l_prism(), 1.0)
    b = blend_faces(L, face_graph(L), 5.0)
    assert len(b) == 30
    assert sum(not x.convex for x in b) == 1  # the inner corner
    box = BRepPrimAPI_MakeBox(20, 20, 10).Shape()
    pin = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(10, 10, 10), gp_Dir(0, 0, 1)), 3, 5).Shape()
    h = _filleted(BRepAlgoAPI_Fuse(box, pin).Shape(), 0.5)
    g = face_graph(h)
    fillets = {x.face for x in blend_faces(h, g, 5.0)}
    walls = [k for k in range(g.n_faces) if g.face_type[k] == "cylinder" and k not in fillets]
    assert len(fillets) == 22
    assert len(walls) == 1  # the boss wall bends along its edges only
    assert g.area[walls[0]] == pytest.approx(2 * 3.141592653589793 * 3 * 4.0, rel=0.05)


def _profile_prism(points_and_arcs, depth: float = 10.0) -> ShapeHandle:
    """A prism of a closed planar profile in z = 0: segments and arcs through three points."""
    from OCC.Core.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeWire,
    )
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCC.Core.GC import GC_MakeArcOfCircle
    from OCC.Core.gp import gp_Vec

    wire = BRepBuilderAPI_MakeWire()
    for item in points_and_arcs:
        pts = [gp_Pnt(x, y, 0.0) for x, y in item]
        if len(pts) == 2:
            wire.Add(BRepBuilderAPI_MakeEdge(*pts).Edge())
        else:
            wire.Add(BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(*pts).Value()).Edge())
    face = BRepBuilderAPI_MakeFace(wire.Wire()).Face()
    return ShapeHandle.from_shape(BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, depth)).Shape(), "t")


def test_a_curved_face_filleted_all_round_is_no_corner_patch():
    """A large-radius arc roof with its four edges filleted is the fillets' support face, not a
    vertex blend (Analysis Situs' rule; it was one before)."""
    import math

    r_roof, half = 200.0, 10.0
    sag = r_roof - math.sqrt(r_roof**2 - half**2)
    roof = _profile_prism([((-half, 0), (half, 0)), ((half, 0), (half, 10)),
                           ((half, 10), (0, 10 + sag), (-half, 10)), ((-half, 10), (-half, 0))],
                          depth=20.0)  # fmt: skip
    g0 = face_graph(roof)
    top = [k for k in range(g0.n_faces) if g0.face_type[k] == "cylinder"]
    mf = BRepFilletAPI_MakeFillet(roof.shape)
    top_face = roof.index.face(roof.index.faces[top[0]])
    ex = TopExp_Explorer(top_face, TopAbs_EDGE)
    while ex.More():
        mf.Add(3.0, ex.Current())
        ex.Next()
    h = ShapeHandle.from_shape(mf.Shape(), "t")
    g = face_graph(h)
    b = {x.face: x for x in blend_faces(h, g, 5.0)}
    roof = max((k for k in range(g.n_faces) if g.face_type[k] == "cylinder"),
               key=lambda k: g.area[k])  # the R 200 roof, trimmed by the fillets
    assert roof not in b  # the roof keeps its role: support of the fillets
    assert sum(x.kind == "edge" for x in b.values()) == 4


def test_a_fillet_with_one_tangent_side_is_a_cliff_blend_left_out_of_the_selection(tmp_path):
    import math

    c, r = (14.0, 4.0), 6.0
    end = (c[0] + r * math.cos(math.radians(60)), c[1] + r * math.sin(math.radians(60)))
    mid = (c[0] + r * math.cos(math.radians(30)), c[1] + r * math.sin(math.radians(30)))
    h = _profile_prism([((0, 0), (20, 0)), ((20, 0), (20, 4)), ((20, 4), mid, end),
                        (end, (0, end[1])), ((0, end[1]), (0, 0))])  # fmt: skip
    b = blend_faces(h, face_graph(h), 10.0)
    assert [x.kind for x in b] == ["cliff"]
    assert b[0].radius_mm == pytest.approx(6.0, rel=1e-6)
    write_brep(h, tmp_path / "c.brep")
    graph = api.cad_topology(tmp_path / "c.brep")
    assert api.select_fillets(graph, 10.0) == []
    assert api.select_fillets(graph, 10.0, cliffs=True) == [b[0].face]


def test_select_fillets_and_remove_them(tmp_path):
    h = _filleted(BRepPrimAPI_MakeBox(20, 20, 10).Shape(), 2.0)
    write_brep(h, tmp_path / "v.brep")
    graph = api.cad_topology(tmp_path / "v.brep")
    assert sum(r is not None for r in graph["face_blend_radius"]) == 20
    assert api.select_fillets(graph, 1.0) == []
    faces = api.select_fillets(graph, 2.5)
    assert len(faces) == 20
    out, o = delete_faces(h, faces, 0.1)
    assert o.ok
    assert o.faces_after == 6
    assert analyzer_report(out).valid
    assert volume(out) == pytest.approx(20 * 20 * 10, rel=1e-6)
