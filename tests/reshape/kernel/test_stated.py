"""An edge states the distance that is proven of it, no more and no less (report 39, P5)."""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCC.Core.ShapeFix import ShapeFix_ShapeTolerance
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_VERTEX
from OCC.Core.TopExp import topexp

from reshape.kernel import ShapeHandle, analyzer_report
from reshape.kernel.certify import boundary_spans
from reshape.kernel.stated import stated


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
    assert all(u.bound.upper_mm <= 1.011 * max(u.tolerance_mm, 1e-7) for u in uses)
    assert analyzer_report(after).valid


def test_without_a_proof_the_tolerance_stays():
    before = _drilled(0.3)
    after, info = stated(before, max_pieces=-1)  # no edge is examined
    assert after is before
    assert info["lowered"] == info["raised"] == 0


def test_the_vertices_hold_the_ends_of_their_edges():
    after, _ = stated(_drilled(0.3))
    for name in after.index.edges:
        edge = after.index.edge(name)
        c, a, b = BRep_Tool.Curve(edge)
        for v, t in ((topexp.FirstVertex(edge), a), (topexp.LastVertex(edge), b)):
            tol = BRep_Tool.Tolerance(v)
            assert tol >= 0.99 * BRep_Tool.Tolerance(edge)
            assert BRep_Tool.Pnt(v).Distance(c.Value(t)) <= tol
            assert tol < 1e-3
