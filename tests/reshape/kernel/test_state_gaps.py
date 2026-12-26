"""Edges that state how far their two curves are apart (``buildface.state_gaps``)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeVertex
from OCC.Core.Geom2d import Geom2d_Curve
from OCC.Core.gp import gp_Pnt, gp_Vec2d
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Edge
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import topods

from reshape.kernel.build import make_surface
from reshape.kernel.buildface import pick_face, state_gaps
from reshape.kernel.checks import face_status
from reshape.kernel.crossing import crossed
from reshape.kernel.lines import line_curve, line_trim
from reshape.kernel.trims import add_trim
from reshape.kernel.wires import closed_wire

R, HIGH, SEW_MM = 0.3, 0.9, 0.01
TUBE = {"p0": np.zeros(3), "a": np.array([0.0, 0.0, 1.0]), "R": R}


def _ring(surface, z: float, n: int, seed: int):
    """A rim of the tube along ``n`` vertices at uneven distances: one closed edge of lines."""
    step = np.random.default_rng(seed).uniform(0.3, 1.0, n)
    u = 2.0 * np.pi * np.r_[0.0, np.cumsum(step)] / step.sum()
    u = u if z == 0.0 else -u - 1.0  # (it does not begin on the line of the other)
    X = np.c_[R * np.cos(u), R * np.sin(u), np.full(n + 1, z)]
    X[-1] = X[0]
    curve = line_curve(X)
    v = BRepBuilderAPI_MakeVertex(gp_Pnt(*X[0].tolist())).Vertex()
    edge = BRepBuilderAPI_MakeEdge(curve, v, v, curve.FirstParameter(), curve.LastParameter())
    add_trim(edge.Edge(), surface, line_trim("cylinder", TUBE, surface, curve))
    return closed_wire([edge.Edge()])


def _tube(seed: int):
    """The tube between two such rims, as the kernel closes it with a seam. (Its area is wanted, but
    a rim of so many lines falls short of the round one by less than 0.1 %.)"""
    surface = make_surface("cylinder", TUBE, np.array([[R, 0.0, 0.0], [R, 0.0, HIGH]]))
    wires = [_ring(surface, 0.0, 171, seed), _ring(surface, HIGH, 164, seed + 100)]
    return pick_face(surface, wires, False, 2.0 * np.pi * R * HIGH)


def _edges(face) -> list:
    out, ex = [], TopExp_Explorer(face, TopAbs_EDGE)
    while ex.More():
        out.append(topods.Edge(ex.Current()))
        ex.Next()
    return out


def _gap(edge, face, n: int = 23) -> float:
    return float(ShapeAnalysis_Edge().CheckSameParameter(edge, face, n)[1])


def test_a_tube_whose_seam_cuts_a_rim_of_many_lines_does_not_cross_itself():
    """The parts of the rim had the tolerance of the whole, and the kernel's check found more on
    them: it called the face unorientable, and that was read as a border that crosses itself."""
    refused = 0
    for seed in range(12):
        face = _tube(seed)
        before = [BRep_Tool.Tolerance(e) for e in _edges(face)]
        wrong = "UnorientableShape" in face_status(face)
        refused += wrong
        assert wrong == any(_gap(e, face) > 1.000001 * t
                            for e, t in zip(_edges(face), before, strict=True))  # fmt: skip
        assert crossed(face, SEW_MM) is None
        assert "UnorientableShape" not in face_status(face)
        if wrong:
            after = [BRep_Tool.Tolerance(e) for e in _edges(face)]
            assert all(b <= a for b, a in zip(before, after, strict=True))
            assert max(after) < 3.0 * max(before)
            assert max(after) < 1e-3  # (the lines are 0.00005 mm from the arcs)
    assert refused >= 3  # when this fails, the kernel has changed


@pytest.mark.parametrize("off_mm", [0.004, 0.15])
def test_a_gap_that_is_a_fault_is_not_stated(off_mm):
    """A trimming curve that runs beside its edge by more than parts are sewn over is no gap to
    state, but one to be found."""
    face = _tube(1)
    edge = next(e for e in _edges(face) if not BRep_Tool.IsClosed(e, face))
    surface = BRep_Tool.Surface(face)
    curve = Geom2d_Curve.DownCast(BRep_Tool.CurveOnSurface(edge, face)[0].Copy())
    curve.Translate(gp_Vec2d(0.0, off_mm))
    said = BRep_Tool.Tolerance(edge)
    BRep_Builder().UpdateEdge(edge, curve, surface, TopLoc_Location(), said)
    assert _gap(edge, face) == pytest.approx(off_mm, rel=1e-2)
    state_gaps(face, SEW_MM)
    if off_mm < SEW_MM:
        assert BRep_Tool.Tolerance(edge) == pytest.approx(off_mm, rel=1e-2)
    else:
        assert BRep_Tool.Tolerance(edge) < 1e-3
        assert "UnorientableShape" in face_status(face)
