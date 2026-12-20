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
