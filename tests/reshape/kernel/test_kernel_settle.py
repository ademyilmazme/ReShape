"""Loose edges of a reference, settled on its converted copy: read, changed, checked, reported."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.Geom import Geom_Line, Geom_Plane
from OCC.Core.Geom2d import Geom2d_BezierCurve
from OCC.Core.Geom2dConvert import geom2dconvert
from OCC.Core.gp import gp_Pnt2d, gp_Vec
from OCC.Core.ShapeFix import ShapeFix_ShapeTolerance
from OCC.Core.TColgp import TColgp_Array1OfPnt2d
from OCC.Core.TColStd import TColStd_Array1OfReal
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_VERTEX
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import topods

from reshape.kernel import ShapeHandle, analyzer_report, shape_to_bytes, topology_signature
from reshape.kernel.certify import boundary_spans
from reshape.kernel.convert import nurbs_convert, stored_pcurves

LOOSE = 0.05  # mm: what the file states for its edges and vertices
OFF = 0.03


def _box():
    return ShapeHandle.from_shape(
        BRepPrimAPI_MakeBox(20.0, 16.0, 10.0).Shape(), "box", prefix="ref"
    )


def _stated(work: ShapeHandle, tol: float) -> ShapeHandle:
    idx, bld = work.index, BRep_Builder()
    for e in idx.edges:
        bld.UpdateEdge(topods.Edge(idx.edge(e)), tol)
    for v in idx.vertices:
        bld.UpdateVertex(idx.vertex(v), tol)
    return ShapeHandle.from_shape(work.shape, "loose", prefix="ref")


def _face_moved(by: float) -> tuple[ShapeHandle, int]:
    """A box whose face at x = 20 lies ``by`` farther out than its four edges."""
    work = _box().copy_for_update()
    idx = work.index
    for k, name in enumerate(idx.faces):
        face = idx.face(name)
        plane = Geom_Plane.DownCast(BRep_Tool.Surface(face).Copy())
        if abs(plane.Location().X() - 20.0) < 1e-9 and abs(plane.Axis().Direction().X()) > 0.9:
            plane.Translate(gp_Vec(by, 0.0, 0.0))
            uses = []
            for e, faces in enumerate(idx.edge_faces):
                if k in faces:
                    edge = topods.Edge(idx.edge(idx.edges[e]))
                    uses.append((edge, *stored_pcurves(edge, face)))
            BRep_Builder().UpdateFace(face, plane, TopLoc_Location(), 1e-7)
            for edge, pcs, _ in uses:
                BRep_Builder().UpdateEdge(edge, *pcs, plane, TopLoc_Location(), LOOSE)
            return _stated(work, LOOSE), k
    raise AssertionError("no such face")


def _worst(handle: ShapeHandle, proven: str = "upper_mm") -> float:
    return max(getattr(u.bound, proven) for u in boundary_spans(handle)[0])


def test_edges_beside_a_face_go_where_the_faces_meet():
    """The face lies outside its edges, so the four faces beside it end too early: their surfaces
    are continued to where the edges now are."""
    ref, moved = _face_moved(OFF)
    before = hashlib.sha256(shape_to_bytes(ref)).hexdigest()
    assert analyzer_report(ref).valid
    assert _worst(ref) == pytest.approx(OFF, rel=0.05)
    model = nurbs_convert(ref)
    got = model.settled
    assert (got["edges_moved"], got["vertices_moved"]) == (8, 4)  # with the four that end there
    assert got["edge_move_max_mm"] == pytest.approx(OFF, abs=2e-3)
    assert got["gap_after_max_mm"] < 2.5e-3
    assert _worst(model.handle) < 2.5e-3
    assert topology_signature(model.handle) == topology_signature(ref)
    assert analyzer_report(model.handle).valid
    idx = model.handle.index
    stated = sorted(BRep_Tool.Tolerance(idx.edge(e)) for e in idx.edges)
    assert stated[7] < 2.5e-3
    assert stated[8:] == [LOOSE] * 4  # the edges of the opposite face: as the file has them
    ends = [p.evaluate(*np.array([(u, v) for u in p.u_range for v in p.v_range]).T)[:, 0].max()
            for k, p in enumerate(model.patches) if k != moved]  # fmt: skip
    assert sorted(ends)[1:] == pytest.approx([20.0 + OFF] * 4, abs=2e-3)
    assert hashlib.sha256(shape_to_bytes(ref)).hexdigest() == before


def test_a_part_whose_edges_are_right_is_not_touched():
    for shape in (_box().shape, BRepPrimAPI_MakeCylinder(8.0, 20.0).Shape()):
        ref = ShapeHandle.from_shape(shape, "clean", prefix="ref")
        assert nurbs_convert(ref).settled == {}
    small, _ = _face_moved(1e-3)
    got = nurbs_convert(small).settled  # only said: a run may have a target of 0.005 mm
    assert got["edges_moved"] == got["vertices_moved"] == got["trimming_curves_renewed"] == 0
    assert list(got["largest_left_mm"].values()) == pytest.approx([1e-3] * 4)


def test_what_stays_apart_is_reported_though_nothing_was_changed():
    """ABC 00004693: two edges 0.019 mm beside one of their faces, and not a word. Here the file
    states 1e-7 mm for edges 0.03 mm from a face, so none of them may go there."""
    work = _face_moved(OFF)[0].copy_for_update()
    for kind in (TopAbs_EDGE, TopAbs_VERTEX):
        ShapeFix_ShapeTolerance().SetTolerance(work.shape, 1e-7, kind)
    model = nurbs_convert(ShapeHandle.from_shape(work.shape, "tight", prefix="ref"))
    got = model.settled
    assert (got["edges_moved"], got["trimming_curves_renewed"], got["vertices_moved"]) == (0, 0, 0)
    assert got["gap_before_max_mm"] == got["gap_after_max_mm"] == pytest.approx(OFF, rel=1e-3)
    assert len(got["largest_left_mm"]) == 4
    assert min(got["largest_left_mm"].values()) == pytest.approx(OFF, rel=1e-3)
    assert got["given_up"] == ""


def test_the_gap_at_a_seam_is_reported():
    """Fusion 21271, edge 24: 0.0042 mm off, while the largest gap was said to be 0.00006."""
    work = ShapeHandle.from_shape(
        BRepPrimAPI_MakeCylinder(8.0, 20.0).Shape(), "rod", prefix="ref"
    ).copy_for_update()
    idx = work.index
    (e,) = {e for (e, _), use in idx.flags.items() if use.seam}
    edge = topods.Edge(idx.edge(idx.edges[e]))
    line = Geom_Line.DownCast(BRep_Tool.Curve(edge)[0].Copy())
    line.Translate(gp_Vec(OFF, 0.0, 0.0))
    BRep_Builder().UpdateEdge(edge, line, TopLoc_Location(), LOOSE)
    model = nurbs_convert(_stated(work, LOOSE))
    assert model.settled["gap_after_max_mm"] == pytest.approx(OFF, rel=1e-3)
    assert list(model.settled["largest_left_mm"]) == [idx.edges[e]]
    assert _worst(model.handle, "lower_mm") == pytest.approx(OFF, rel=1e-3)


@pytest.mark.parametrize("stop", ["moves", "faces"])
def test_giving_up_is_reported(monkeypatch, stop):
    """Nothing is changed then, and the edges are as far from their faces as in the file."""
    if stop == "moves":
        monkeypatch.setattr("reshape.surfnet.settle.ROUNDS", 0)
    else:
        found = iter(([0], []))  # a face of the changed shape is invalid that was not before
        monkeypatch.setattr("reshape.kernel.settle.ROUNDS", 1)
        monkeypatch.setattr("reshape.kernel.settle.invalid_faces", lambda *_: next(found))
    ref, _ = _face_moved(OFF)
    model = nurbs_convert(ref)
    got = model.settled
    assert stop in got["given_up"]
    assert got["edges_moved"] == got["trimming_curves_renewed"] == 0
    assert len(got["largest_left_mm"]) == 4
    assert got["gap_after_max_mm"] == pytest.approx(OFF, rel=1e-3)
    assert _worst(model.handle, "lower_mm") == pytest.approx(OFF, rel=1e-3)


def test_a_trimming_curve_out_of_step_with_its_edge():
    """The same line in the parameter plane, run through at another speed: 0.4 mm apart in the
    middle at an edge that lies on its face. The edge stays."""
    work = _box().copy_for_update()
    idx = work.index
    edge, face = topods.Edge(idx.edge(idx.edges[0])), idx.face(idx.faces[idx.edge_faces[0][0]])
    (pc,), (a, b) = stored_pcurves(edge, face)
    p, q = pc.Value(a), pc.Value(b)
    poles = TColgp_Array1OfPnt2d(1, 3)
    share = 0.5 + 0.8 / p.Distance(q)
    poles.SetValue(1, p)
    poles.SetValue(2, gp_Pnt2d(p.X() + share * (q.X() - p.X()), p.Y() + share * (q.Y() - p.Y())))
    poles.SetValue(3, q)
    slow = Geom2d_BezierCurve(poles)  # on [0, 1]; the edge's range is [a, b]
    slow = geom2dconvert.CurveToBSplineCurve(slow)
    knots = TColStd_Array1OfReal(1, 2)
    knots.SetValue(1, a)
    knots.SetValue(2, b)
    slow.SetKnots(knots)
    BRep_Builder().UpdateEdge(edge, slow, face, 0.5)
    ref = ShapeHandle.from_shape(work.shape, "slow", prefix="ref")
    assert _worst(ref, "lower_mm") == pytest.approx(0.4, rel=0.05)
    model = nurbs_convert(ref)
    assert (model.settled["edges_moved"], model.settled["trimming_curves_renewed"]) == (0, 1)
    assert _worst(model.handle) < 1e-3
    assert analyzer_report(model.handle).valid
