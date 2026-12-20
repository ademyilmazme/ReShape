"""Untrim Face (``kernel.edit_untrim``): a four-sided trimmed face on a boundary-conforming
B-spline, its edges kept."""

from __future__ import annotations

from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from reshape.edit import untrim
from reshape.kernel import ShapeHandle
from reshape.kernel.checks import analyzer_report
from reshape.kernel.edit_graph import face_graph

TOL = 0.1


def test_a_trimmed_cylinder_patch_becomes_a_boundary_conforming_bspline():
    """A box cut by a large cylinder whose axis is turned 25 degrees: its curved top is a
    cylinder face trimmed by four curves that are no iso lines of it."""
    box = BRepPrimAPI_MakeBox(gp_Pnt(-10, -10, 0), 20.0, 20.0, 60.0).Shape()
    axis = gp_Ax2(gp_Pnt(-60, -28, 0), gp_Dir(0.906, 0.423, 0.0))
    cyl = BRepPrimAPI_MakeCylinder(axis, 50.0, 140.0).Shape()
    h = ShapeHandle.from_shape(BRepAlgoAPI_Common(box, cyl).Shape(), "t")
    g = face_graph(h)
    top = [k for k in range(g.n_faces) if g.face_type[k] == "cylinder"]
    assert len(top) == 1
    out, o = untrim(h, top, TOL)
    assert o.ok, o.message
    assert analyzer_report(out).valid
    assert o.change_mm <= 0.9 * TOL + 1e-9
    info = next(iter(o.detail["untrimmed"].values()))
    assert info["deviation_mm"] <= 0.9 * TOL
    assert sorted(face_graph(out).face_type).count("bspline") == 1


def test_a_face_that_is_not_four_sided_is_refused():
    h = ShapeHandle.from_shape(BRepPrimAPI_MakeCylinder(5.0, 10.0).Shape(), "t")
    g = face_graph(h)
    side = [k for k in range(g.n_faces) if g.face_type[k] == "cylinder"]
    out, o = untrim(h, side, TOL)
    assert out is None
    assert "four-sided" in o.message
