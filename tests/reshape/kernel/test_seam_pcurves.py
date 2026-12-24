"""Pcurves at a seam: an end that passes it by rounding, and the tolerances of the vertices."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
)
from OCC.Core.Geom2d import Geom2d_BSplineCurve
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Pnt2d
from OCC.Core.TopAbs import TopAbs_FORWARD
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import topods

from reshape.kernel import ShapeHandle, analyzer_report, read_step, vertex_positions, write_step
from reshape.kernel.convert import edge_curves, nurbs_convert, stored_pcurves
from reshape.kernel.update import update_geometry
from reshape.surfnet import Clearance, Skeleton, SolvedEdge

STATED = 3e-6  # mm: the tolerance of the edges and vertices at the seam


def _rod(x: float, y: float, z: float, r: float, length: float):
    """A cylinder along x that starts at (x, y, z)."""
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(1, 0, 0)), r, length).Shape()


def _forward(handle: ShapeHandle, e: int):
    return topods.Edge(handle.index.edge(handle.index.edges[e]).Oriented(TopAbs_FORWARD))


def _bspline_pcurve(handle: ShapeHandle, e: int, k: int):
    """A copy of the pcurve of edge ``e`` on face ``k``, and its range."""
    (pc,), span = stored_pcurves(_forward(handle, e), handle.index.face(handle.index.faces[k]))
    return Geom2d_BSplineCurve.DownCast(pc.Copy()), span


def _store(handle: ShapeHandle, e: int, k: int, pc, span, tol: float) -> None:
    face = handle.index.face(handle.index.faces[k])
    BRep_Builder().UpdateEdge(_forward(handle, e), pc, face, tol)
    BRep_Builder().Range(_forward(handle, e), face, *span)


def _as_splines(shape) -> ShapeHandle:
    """The shape as a file exported through splines has it: periodic surfaces and all."""
    return ShapeHandle.from_shape(BRepBuilderAPI_NurbsConvert(shape, True).Shape(), "splines")


def _drilled_bar(past: float) -> ShapeHandle:
    """A cross-drilled cylinder, its cylinders stored as periodic B-spline surfaces, whose pcurves
    pass the seam they end on by ``past`` (rad)."""
    bar = BRepPrimAPI_MakeCylinder(10.0, 40.0).Shape()
    cut = BRepAlgoAPI_Cut(bar, _rod(0, 1.5, 20, 4.0, 30.0)).Shape()
    handle = _as_splines(cut).copy_for_update()
    idx, moved = handle.index, 0
    for (e, k), flags in idx.flags.items():
        surf = BRep_Tool.Surface(idx.face(idx.faces[k]))
        if flags.seam or flags.degenerate or not surf.IsUPeriodic():
            continue
        pc, span = _bspline_pcurve(handle, e, k)
        lo, hi = surf.Bounds()[:2]
        ends = [(i, pc.Pole(i)) for i in (1, pc.NbPoles())]
        if abs(ends[0][1].X() - ends[1][1].X()) > 6.0:
            continue  # a whole turn: it ends on both sides of the seam
        for i, p in ends:
            side = (abs(p.X() - hi) < 1e-7) - (abs(p.X() - lo) < 1e-7)
            pc.SetPole(i, gp_Pnt2d(p.X() + side * past, p.Y()))
            moved += abs(side)
        _store(handle, e, k, pc, span, STATED)
    for v in idx.vertices:
        BRep_Builder().UpdateVertex(idx.vertex(v), STATED)
    assert moved >= 3
    return ShapeHandle.from_shape(handle.shape, "past the seam", prefix="ref")


def _update_without_a_move(model):
    """``update_geometry`` with the solved network of a displacement that is zero everywhere."""
    V, faces = vertex_positions(model.handle), model.handle.index.edge_faces
    edges = {e: SolvedEdge(e, faces[e], c.a, c.b, c.v0, c.v1, c.curve, 0.0, 0.0, {})
             for e, c in edge_curves(model).items() if c.curve is not None}  # fmt: skip
    still = Skeleton(V, np.zeros(len(V)), ({},) * len(V), edges, Clearance({}, V), 1e-3)
    return update_geometry(model, model.patches, skeleton=still, fit_tol_mm=1e-5)


def _edge_above_its_vertex(handle: ShapeHandle) -> float:
    """Largest tolerance of an edge as a multiple of the tolerance of one of its vertices."""
    out = []
    for name in handle.index.edges:
        edge = handle.index.edge(name)
        ends = (topexp.FirstVertex(edge), topexp.LastVertex(edge))
        out += [BRep_Tool.Tolerance(edge) / BRep_Tool.Tolerance(v) for v in ends]
    return max(out)


def test_pcurves_that_pass_the_seam_by_rounding_stay_where_they_are():
    """An update that moves nothing: edge tolerance 7.26 mm -> 8e-7 mm. Because its end lay 3e-8
    rad outside the box, as after a STEP round trip, a whole pcurve was moved by one period."""
    ref = _drilled_bar(3e-8)
    assert analyzer_report(ref).valid
    result = _update_without_a_move(nurbs_convert(ref))
    assert max(result.edge_tolerance.values()) < 1e-4
    assert analyzer_report(result.handle).valid


def test_no_vertex_is_more_exact_than_its_edges_after_an_update():
    """The kernel asks for vertex tolerance >= edge tolerance: the edges had up to 8.3 times that
    of their vertices."""
    result = _update_without_a_move(nurbs_convert(_drilled_bar(0.0)))
    assert _edge_above_its_vertex(result.handle) <= 1.0


def test_a_repaired_pcurve_leaves_no_vertex_below_its_other_edges():
    """One pcurve of a box contradicts its edge by 1.06 mm and is projected again; the edges beside
    it are stated to 0.01 mm. Their common vertices were set to 1e-7 mm, 100,000 times less."""
    ref = _as_splines(BRepPrimAPI_MakeBox(20.0, 16.0, 10.0).Shape()).copy_for_update()
    for e, faces in enumerate(ref.index.edge_faces):
        _store(ref, e, faces[0], *_bspline_pcurve(ref, e, faces[0]), 0.01)
    for v in ref.index.vertices:
        BRep_Builder().UpdateVertex(ref.index.vertex(v), 0.01)
    k = ref.index.edge_faces[0][0]
    pc, span = _bspline_pcurve(ref, 0, k)
    pc.IncreaseDegree(2)
    middle = pc.Pole(2)
    pc.SetPole(2, gp_Pnt2d(middle.X() + 1.5, middle.Y() + 1.5))
    _store(ref, 0, k, pc, span, 0.01)
    model = nurbs_convert(ShapeHandle.from_shape(ref.shape, "contradiction", prefix="ref"))
    assert list(model.repaired_pcurves) == ["ref:E1"]
    assert _edge_above_its_vertex(model.handle) <= 1.0


@pytest.fixture(scope="module")
def drilled_ball(tmp_path_factory):
    """A ball of radius 12 with a through hole of radius 4 along x, read from STEP: the reader
    turns the sphere until its seam (then at u = 90 degrees) does not cross the hole."""
    ball = BRepAlgoAPI_Cut(BRepPrimAPI_MakeSphere(12.0).Shape(), _rod(-20, 0, 0, 4.0, 40.0))
    path = tmp_path_factory.mktemp("ball") / "ball.step"
    write_step(ball.Shape(), path)
    ref = read_step(path).handle
    k = ref.index.surface_types.index("sphere")
    flags = ref.index.flags
    e = next(e for e, f in flags if f == k and flags[e, f].seam and not flags[e, f].degenerate)
    return nurbs_convert(ref), e, k


def test_the_seam_of_a_drilled_ball_lies_on_its_surface(drilled_ball):
    """The kernel's conversion bent both pcurves of the seam: 0.125 mm beside it."""
    model, e, k = drilled_ball
    pcs, (a, b) = stored_pcurves(model.edge(e), model.face(k))
    surf, curve = BRep_Tool.Surface(model.face(k)), BRepAdaptor_Curve(_forward(model.handle, e))
    gaps = [surf.Value(*pc.Value(t).Coord()).Distance(curve.Value(t))
            for pc in pcs for t in np.linspace(a, b, 101).tolist()]  # fmt: skip
    assert len(pcs) == 2
    assert max(gaps) < 1e-3
    assert BRep_Tool.Tolerance(model.edge(e)) < 1e-3


def test_a_ball_is_cut_open_along_its_seam(drilled_ball):
    """The kernel's conversion cuts the sphere beside its seam, with pcurves up to 0.053 rad off
    the sides of the surface. They are its two sides, and the sides are one curve."""
    model, e, k = drilled_ball
    patch = model.patches[k]
    pcs, (a, b) = stored_pcurves(model.edge(e), model.face(k))
    u = sorted([pc.Value(t).X() for t in np.linspace(a, b, 9).tolist()] for pc in pcs)
    assert np.allclose(u[0], patch.u_range[0], rtol=0, atol=1e-9)
    assert np.allclose(u[1], patch.u_range[1], rtol=0, atol=1e-9)
    assert np.allclose(patch.poles[0], patch.poles[-1], rtol=0, atol=1e-9)
    assert np.allclose(patch.weights[0], patch.weights[-1], rtol=1e-9, atol=0)
