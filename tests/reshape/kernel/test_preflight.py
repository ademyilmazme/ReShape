"""The reference's own topology: doubled edges are shared again, openings are only reported."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
)
from OCC.Core.BRepTools import BRepTools_ReShape
from OCC.Core.GCE2d import GCE2d_MakeSegment
from OCC.Core.gp import gp_Pnt, gp_Pnt2d, gp_Trsf, gp_Vec
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_SHELL
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Compound, TopoDS_Shell, TopoDS_Solid, topods

from reshape.kernel import ShapeHandle, analyzer_report, tolerance_report, vertex_positions
from reshape.kernel.consistency import loop_gaps, shape_stage
from reshape.kernel.preflight import join_open_edges, open_edges, same_curve_pairs
from reshape.kernel.queries import volume
from reshape.surfnet.diagnose import Kind


def _shell(shape, *, split: bool = True, drop: int | None = None) -> ShapeHandle:
    """The faces of ``shape`` in one shell; the first face gets its own copy of one edge
    (``split``), or one face is left out (``drop``)."""
    bld = BRep_Builder()
    shell = TopoDS_Shell()
    bld.MakeShell(shell)
    ex, i = TopExp_Explorer(shape, TopAbs_FACE), 0
    while ex.More():
        face = ex.Current()
        if i == 0 and split:
            edge = TopExp_Explorer(face, TopAbs_EDGE).Current()
            twin = BRepBuilderAPI_Copy(edge.Oriented(TopAbs_FORWARD), True, False).Shape()
            # the copy keeps the vertices of the shape, as a file with a doubled edge does
            swap = BRepTools_ReShape()
            swap.Replace(edge.Oriented(TopAbs_FORWARD), _with_vertices(twin, edge))
            face = swap.Apply(face)
        if i != drop:
            bld.Add(shell, face)
        ex.Next()
        i += 1
    shell.Closed(False)
    return ShapeHandle.from_shape(shell, "shell")


def _with_vertices(twin, edge):
    from OCC.Core.TopAbs import TopAbs_REVERSED
    from OCC.Core.TopExp import topexp

    fwd = topods.Edge(edge.Oriented(TopAbs_FORWARD))
    out = topods.Edge(twin.EmptyCopied())
    bld = BRep_Builder()
    bld.Add(out, topexp.FirstVertex(fwd).Oriented(TopAbs_FORWARD))
    bld.Add(out, topexp.LastVertex(fwd).Oriented(TopAbs_REVERSED))
    return out


def test_an_edge_stored_twice_is_shared_again_and_the_shell_becomes_a_solid():
    given = _shell(BRepPrimAPI_MakeBox(10.0, 8.0, 6.0).Shape())
    assert len(open_edges(given)) == 2
    (pair,), others = same_curve_pairs(given)
    assert pair[2] < 1e-12
    assert others == []
    before = tolerance_report(given).max_mm
    joined, report = join_open_edges(given)
    assert joined.index.counts == {"faces": 6, "edges": 12, "vertices": 8, "shells": 1, "solids": 1}
    assert len(report["joined"]) == 1
    assert analyzer_report(joined).valid
    assert tolerance_report(joined).max_mm <= before * (1 + 1e-9)
    assert len(open_edges(given)) == 2  # the given shape is not changed
    assert np.allclose(np.sort(vertex_positions(joined), axis=0),
                       np.sort(vertex_positions(given), axis=0), atol=0)  # fmt: skip


def _box(corner, size):
    return BRepPrimAPI_MakeBox(gp_Pnt(*corner), *size).Shape()


def _solid(*shells):
    out, bld = TopoDS_Solid(), BRep_Builder()
    bld.MakeSolid(out)
    for shell in shells:
        bld.Add(out, shell)
    return out


def _shells(shape) -> list:
    out, ex = [], TopExp_Explorer(shape, TopAbs_SHELL)
    while ex.More():
        out.append(ex.Current())
        ex.Next()
    return out


def _doubled(shell):
    """The shell with one of its edges stored twice, on the same side of its faces."""
    return _shell(shell).shape.Oriented(shell.Orientation())


@pytest.mark.parametrize("which", ["outer", "cavity"])
@pytest.mark.parametrize("turned", [False, True])
def test_a_solid_keeps_its_cavity(which, turned):
    """The two closed shells came back without a solid, and every result of the part failed S3."""
    cut = BRepAlgoAPI_Cut(_box((0, 0, 0), (30.0, 30.0, 30.0)), _box((10, 10, 10), (5.0, 5.0, 5.0)))
    outer, cavity = _shells(cut.Shape())
    shells = (_doubled(outer), cavity) if which == "outer" else (outer, _doubled(cavity))
    given = ShapeHandle.from_shape(_solid(*(s.Reversed() if turned else s for s in shells)), "void")
    joined, report = join_open_edges(given)
    assert len(report["joined"]) == 1
    assert joined.index.counts == {"faces": 12, "edges": 24, "vertices": 16, "shells": 2,
                                   "solids": 1}  # fmt: skip
    assert analyzer_report(joined).valid
    assert volume(joined) == pytest.approx(27000.0 - 125.0)  # the cavity is empty


@pytest.mark.parametrize("where", ["cavity", "beside"])
def test_a_ball_keeps_its_shell_of_one_face(where):
    """The sewing gives such a face back without its shell: nothing was joined."""
    box, size = _box((0, 0, 0), (40.0, 40.0, 40.0)), 4.0 / 3.0 * math.pi * 9.0**3
    if where == "cavity":
        cut = BRepAlgoAPI_Cut(box, BRepPrimAPI_MakeSphere(gp_Pnt(20, 20, 20), 9.0).Shape())
        outer, ball = _shells(cut.Shape())
        part, solids, size = _solid(_doubled(outer), ball), 1, -size
    else:
        part, solids, bld = TopoDS_Compound(), 2, BRep_Builder()
        bld.MakeCompound(part)
        bld.Add(part, BRepPrimAPI_MakeSphere(gp_Pnt(70, 0, 0), 9.0).Shape())
        bld.Add(part, _solid(_doubled(_shells(box)[0])))
    joined, report = join_open_edges(ShapeHandle.from_shape(part, "ball"))
    assert len(report["joined"]) == 1
    assert joined.index.counts["solids"] == solids
    assert joined.index.counts["shells"] == 2
    assert analyzer_report(joined).valid
    assert volume(joined) == pytest.approx(40.0**3 + size)


def test_every_body_of_a_part_stays_a_solid():
    """Two placements of one body whose shell has a doubled edge, and a sound one."""
    body = _solid(_doubled(_shells(_box((0, 0, 0), (10.0, 8.0, 6.0)))[0]))
    there = gp_Trsf()
    there.SetTranslation(gp_Vec(40.0, 0.0, 0.0))
    part, bld = TopoDS_Compound(), BRep_Builder()
    bld.MakeCompound(part)
    for x in (body, body.Located(TopLoc_Location(there)), _box((80, 0, 0), (5.0, 5.0, 5.0))):
        bld.Add(part, x)
    joined, report = join_open_edges(ShapeHandle.from_shape(part, "three"))
    assert len(report["joined"]) == 2
    assert joined.index.counts["solids"] == joined.index.counts["shells"] == 3
    assert open_edges(joined) == []
    assert analyzer_report(joined).valid
    assert volume(joined) == pytest.approx(2 * 480.0 + 125.0)


def test_a_missing_face_is_reported_and_not_closed():
    given = _shell(BRepPrimAPI_MakeBox(10.0, 8.0, 6.0).Shape(), split=False, drop=2)
    same, report = join_open_edges(given)
    assert same is given
    assert report["joined"] == []
    assert len(report["left_open"]) == 4
    stage = shape_stage("reference", given)
    assert {f.kind for f in stage.open()} == {Kind.TOPOLOGY}
    assert len(stage.open()) == 4


def test_two_arcs_of_one_circle_are_not_the_same_edge():
    """Equal ends, different curves: half circles of an open cylinder side."""
    ends = [BRepPrimAPI_MakeCylinder(5.0, 3.0, a).Shape() for a in (math.pi,)]
    given = _shell(ends[0], split=False, drop=0)
    pairs, others = same_curve_pairs(given)
    assert pairs == []
    assert len(others) == len(open_edges(given)) > 0


@pytest.fixture
def sphere_with_a_moved_pole():
    """A quarter sphere whose degenerate edge no longer starts where the wire arrives: what the
    kernel's own conversion to B-splines does to a pole (SimJEB 270, face 128)."""
    h = ShapeHandle.from_shape(
        BRepPrimAPI_MakeSphere(5.0, 0.0, math.pi / 2, math.pi / 2).Shape(), "octant"
    )
    h = ShapeHandle.from_shape(BRepBuilderAPI_Copy(h.shape, True, False).Shape(), "octant")
    idx = h.index
    e, k = next((e, k) for (e, k), f in idx.flags.items() if f.degenerate)
    edge = topods.Edge(idx.edge(idx.edges[e]).Oriented(TopAbs_FORWARD))
    pc, a, b = BRep_Tool.CurveOnSurface(edge, idx.face(idx.faces[k]))
    p, q = pc.Value(a), pc.Value(b)
    q = gp_Pnt2d(q.X() + 0.2 * (p.X() - q.X()), q.Y())
    line = GCE2d_MakeSegment(p, q).Value()
    bld = BRep_Builder()
    bld.UpdateEdge(edge, line, idx.face(idx.faces[k]), 1e-7)
    bld.Range(edge, idx.face(idx.faces[k]), line.FirstParameter(), line.LastParameter())
    return ShapeHandle.from_shape(h.shape, "moved"), k


def test_a_loop_open_at_a_collapsed_side_is_measured(sphere_with_a_moved_pole):
    h, k = sphere_with_a_moved_pole
    gaps = loop_gaps(h, k)
    assert len(gaps) == 1
    _, share, gap = gaps[0]
    assert 0.1 < share < 0.3
    assert gap < 1e-9  # no distance in space: only the wire is open
    stage = shape_stage("converted", h)
    assert Kind.TRIMMING in {f.kind for f in stage.open()}
