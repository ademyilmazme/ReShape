"""An edge states the distance that is proven of it, no more and no less (report 39, P5)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf
from OCC.Core.ShapeFix import ShapeFix_ShapeTolerance
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_VERTEX
from OCC.Core.TopExp import topexp

from reshape.kernel import ShapeHandle, analyzer_report
from reshape.kernel.certify import EdgeUse, boundary_spans
from reshape.kernel.stated import stated
from reshape.surfnet.span import SpanBound, SpanStatus


def _drilled(tol: float | None = None) -> ShapeHandle:
    """A bar with a skew hole: the curve where two cylinders meet is an approximation."""
    bar = BRepPrimAPI_MakeCylinder(5.0, 30.0).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(-10, 0, 14), gp_Dir(1, 0.1, 0.2)), 2.0, 30.0)
    s = BRepAlgoAPI_Cut(bar, hole.Shape()).Shape()
    h = ShapeHandle.from_shape(s, "test").copy_for_update()
    if tol is not None:
        ShapeFix_ShapeTolerance().SetTolerance(h.shape, tol, TopAbs_VERTEX)
        ShapeFix_ShapeTolerance().SetTolerance(h.shape, tol, TopAbs_EDGE)
    return h


def _tolerances(h: ShapeHandle) -> np.ndarray:
    return np.array([BRep_Tool.Tolerance(h.index.edge(e)) for e in h.index.edges])


def test_a_tolerance_far_above_the_proven_gap_is_lowered_to_it():
    before = _drilled(0.3)
    after, info = stated(before)
    assert info["lowered"] == len(before.index.edges)
    assert info["raised"] == 0
    assert info["max_before_mm"] == 0.3
    assert _tolerances(after).max() < 1e-3
    assert _tolerances(before).min() == 0.3  # the solid given is not changed
    assert analyzer_report(after).valid


def test_a_tolerance_below_the_proven_gap_is_raised_to_it():
    """The numbers are the bounds of ``boundary_spans``: every use lies within its own."""
    before = _drilled(1e-7)
    after, info = stated(before)
    uses, left = boundary_spans(after)
    assert left == 0
    assert info["raised"] > 0
    assert all(u.bound.upper_mm <= 1.000001 * max(u.tolerance_mm, 1e-7) for u in uses)
    assert analyzer_report(after).valid


def test_a_tolerance_just_below_the_proven_gap_is_raised_as_well():
    """One 0.5 % too small stayed, and the certificate of the result then said that it is."""
    proven, _ = stated(_drilled())
    for share, changes in ((0.995, True), (1.005, False)):
        h = proven.copy_for_update()
        for e in h.index.edges:
            edge = h.index.edge(e)
            tol = share * BRep_Tool.Tolerance(edge)
            ShapeFix_ShapeTolerance().SetTolerance(edge, tol, TopAbs_EDGE)
        after, info = stated(h)
        assert (info["raised"] > 0) is changes
        assert info["lowered"] == 0
        uses, _ = boundary_spans(after)
        assert all(u.bound.upper_mm <= 1.000001 * max(u.tolerance_mm, 1e-7) for u in uses)


def test_a_bound_that_is_no_number_is_no_proof(monkeypatch):
    """``max(1e-7, nan)`` is 1e-7: an edge nothing was proven of stated the least tolerance."""
    nan = SpanBound(SpanStatus.UNRESOLVED, 0.0, math.nan, 1)
    before = _drilled(0.3)
    uses = [EdgeUse(str(e), "f", 0.3, nan) for e in before.index.edges]
    monkeypatch.setattr("reshape.kernel.stated.boundary_spans", lambda *_a, **_k: (uses, 0))
    after, info = stated(before)
    assert after is before
    assert info["lowered"] == info["raised"] == 0


def test_an_edge_states_what_was_shown_on_one_of_its_faces():
    """Beside an offset face there is no proof, and the edge kept 2.4e-4 mm where its other face was
    shown to be 3.3e-4 mm away."""
    before = _drilled(1e-4)
    names, inf = [str(e) for e in before.index.edges], math.inf
    said = {names[0]: ((2.9e-4, 3e-4), (0.0, inf)), names[1]: ((1e-5, 2e-5), (4e-4, inf)),
            names[2]: ((1e-5, 2e-5), (0.0, inf))}  # fmt: skip
    uses = [EdgeUse(e, f"f{k}", 1e-4, SpanBound(
                SpanStatus.UNRESOLVED if hi == inf else SpanStatus.WITHIN, lo, hi, 1))
            for e in names for k, (lo, hi) in enumerate(said.get(e, ((0.0, inf),)))]  # fmt: skip
    after, info = stated(before, spans=(uses, 0))
    assert np.allclose(_tolerances(after)[:3], [3e-4, 4e-4, 1e-4], rtol=1e-12)
    assert (_tolerances(after)[3:] == 1e-4).all()
    assert (info["raised"], info["lowered"]) == (2, 0)
    for name in after.index.edges:
        edge = after.index.edge(name)
        for v in (topexp.FirstVertex(edge), topexp.LastVertex(edge)):
            assert BRep_Tool.Tolerance(v) >= BRep_Tool.Tolerance(edge)


def test_without_a_proof_the_tolerance_stays():
    before = _drilled(0.3)
    after, info = stated(before, max_pieces=-1)  # no edge is examined
    assert after is before
    assert info["lowered"] == info["raised"] == 0


def test_bounds_that_are_known_are_not_computed_again(monkeypatch):
    before = _drilled(0.3)
    spans = boundary_spans(before)
    want, _ = stated(before)

    def again(*_a, **_k):
        raise AssertionError("computed again")

    monkeypatch.setattr("reshape.kernel.stated.boundary_spans", again)
    after, info = stated(before, spans=spans)
    assert info["lowered"] == len(before.index.edges)
    assert np.allclose(_tolerances(after), _tolerances(want), rtol=1e-12)


def test_what_the_kernels_check_refuses_is_not_stated(monkeypatch):
    before = _drilled(0.3)
    monkeypatch.setattr("reshape.kernel.stated.analyzer_report",
                        lambda h: SimpleNamespace(valid=h is before))  # fmt: skip
    after, info = stated(before)
    assert after is before
    assert "refused" in info
    assert info["lowered"] == info["raised"] == 0
    assert info["max_after_mm"] == info["max_before_mm"] == 0.3


def test_the_vertices_hold_the_ends_of_their_edges():
    after, _ = stated(_drilled(0.3))
    for name in after.index.edges:
        edge = after.index.edge(name)
        c, a, b = BRep_Tool.Curve(edge)
        for v, t in ((topexp.FirstVertex(edge), a), (topexp.LastVertex(edge), b)):
            tol = BRep_Tool.Tolerance(v)
            assert tol >= (1.0 - 1e-6) * BRep_Tool.Tolerance(edge)
            assert BRep_Tool.Pnt(v).Distance(c.Value(t)) <= tol
            assert tol < 1e-3


def _box_with(change) -> tuple[ShapeHandle, float]:
    """A box whose first vertex ``change`` was applied to, and the tolerance it has then."""
    h = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(10.0, 8.0, 6.0).Shape(), "box")
    h = h.copy_for_update()
    vertex = h.index.vertex(h.index.vertices[0])
    change(vertex)
    return h, BRep_Tool.Tolerance(vertex)


def test_a_vertex_beside_its_edges_is_raised_though_no_edge_changes():
    """The new tolerance was computed and thrown away with the copy: the box stayed invalid."""

    def aside(vertex) -> None:
        p = BRep_Tool.Pnt(vertex)
        BRep_Builder().UpdateVertex(vertex, gp_Pnt(p.X() - 0.05, p.Y(), p.Z()), 1e-7)

    before, was = _box_with(aside)
    assert was < 1e-6
    assert not analyzer_report(before).valid
    after, info = stated(before)
    assert (info["lowered"], info["raised"], info["vertices"]) == (0, 0, 1)
    tol = BRep_Tool.Tolerance(after.index.vertex(after.index.vertices[0]))
    assert 0.05 < tol < 0.0501
    assert analyzer_report(after).valid


def test_rounding_is_no_reason_for_a_new_solid():
    """The edges of a turned box end some 1e-15 mm beside its vertices. These got a tolerance larger
    by that, and the solid was copied for it, as 129 of 349 CAD files were."""
    turn = gp_Trsf()
    turn.SetRotation(gp_Ax1(gp_Pnt(3, 1, 2), gp_Dir(1, 2, 3)), 0.7)
    box = BRepPrimAPI_MakeBox(10.0, 8.0, 6.0).Shape()
    before = ShapeHandle.from_shape(BRepBuilderAPI_Transform(box, turn, True).Shape(), "turned")
    after, info = stated(before)
    assert after is before
    assert info["vertices"] == 0


def test_a_vertex_that_states_too_much_is_lowered():
    def loose(vertex) -> None:
        ShapeFix_ShapeTolerance().SetTolerance(vertex, 0.2, TopAbs_VERTEX)

    before, was = _box_with(loose)
    after, info = stated(before)
    assert (was, info["vertices"]) == (0.2, 1)
    assert BRep_Tool.Tolerance(after.index.vertex(after.index.vertices[0])) < 1e-6
    again, info = stated(after)
    assert again is after
    assert info["vertices"] == 0
