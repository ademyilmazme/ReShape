"""The consistency of a kernel shape: corners that touch, loops that close, tolerances that grew."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.Geom2d import Geom2d_BSplineCurve, Geom2d_TrimmedCurve
from OCC.Core.Geom2dConvert import geom2dconvert
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Pnt2d
from OCC.Core.TColgp import TColgp_Array1OfPnt2d
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCC.Core.TopAbs import TopAbs_REVERSED

from reshape.kernel import ShapeHandle, analyzer_report, vertex_positions
from reshape.kernel.certify import boundary_spans
from reshape.kernel.consistency import edges_off, loop_gaps, reference_stages, shape_stage
from reshape.kernel.convert import nurbs_convert, stored_pcurves
from reshape.surfnet.diagnose import Kind, origin


def _box(lo, hi):
    return BRepPrimAPI_MakeBox(gp_Pnt(*lo), gp_Pnt(*hi)).Shape()


def _two_pockets(corner: float) -> ShapeHandle:
    """A block with a pocket from above that ends in the corner (10, 10, 5) and one from below
    that begins in the corner (``corner``, ``corner``, 5)."""
    upper = BRepAlgoAPI_Cut(_box((0, 0, 0), (20, 20, 10)), _box((4, 4, 5), (10, 10, 12)))
    both = BRepAlgoAPI_Cut(upper.Shape(), _box((corner, corner, -2), (16, 16, 5)))
    return ShapeHandle.from_shape(both.Shape(), "pockets")


def _rod() -> tuple[ShapeHandle, int]:
    """A cylinder of radius 10, and the number of a planar cap: one circle bounds it."""
    handle = ShapeHandle.from_shape(BRepPrimAPI_MakeCylinder(10.0, 20.0).Shape(), "rod")
    return handle, handle.index.surface_types.index("plane")


def test_corners_that_touch_in_one_vertex_are_a_topology_finding():
    """A valid solid with two faces at every edge, but not a 2-manifold where its two pockets
    meet: no stage said anything."""
    touching = _two_pockets(10.0)
    assert analyzer_report(touching).valid
    found = shape_stage("reference", touching).open()
    assert [f.kind for f in found] == [Kind.TOPOLOGY]
    vertex = int(found[0].entity.removeprefix("V")) - 1
    assert vertex_positions(touching)[vertex] == pytest.approx((10.0, 10.0, 5.0))
    assert len(found[0].faces) == 6  # the three of each corner
    assert shape_stage("reference", _two_pockets(11.0)).open() == ()

    from reshape.kernel.pinch import pinched_ids

    assert pinched_ids(touching) == (touching.index.vertices[vertex],)


def test_the_loops_of_a_reversed_face_with_a_seam_are_closed():
    """The wall of a drilled hole: four gaps of 100 % of its range, 0 mm in space, because the
    two pcurves of its seam were read the wrong way round."""
    drill = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(20, 15, -5), gp_Dir(0, 0, 1)), 6.0, 40.0)
    block = BRepAlgoAPI_Cut(_box((0, 0, 0), (40, 30, 20)), drill.Shape()).Shape()
    handle = ShapeHandle.from_shape(block, "drilled")
    wall = handle.index.surface_types.index("cylinder")
    assert handle.index.face(handle.index.faces[wall]).Orientation() == TopAbs_REVERSED
    assert loop_gaps(handle, wall) == []


def test_a_face_bounded_by_one_circle_is_closed():
    """The size of the face was taken from its one vertex, so 2e-15 mm were 0.24 % of it."""
    handle, cap = _rod()
    assert loop_gaps(handle, cap) == []


def test_a_loop_that_is_open_is_still_reported():
    """A cap whose circle ends 0.5 mm beside its start: 1.4 % of its range, not 100 %."""
    rod, cap = _rod()
    handle = rod.copy_for_update()
    idx = handle.index
    edge = idx.edge(idx.edges[next(e for e, k in idx.flags if k == cap)])
    (circle,), (a, b) = stored_pcurves(edge, idx.face(idx.faces[cap]))
    spline = geom2dconvert.CurveToBSplineCurve(Geom2d_TrimmedCurve(circle, a, b))
    end = spline.Pole(spline.NbPoles())
    spline.SetPole(spline.NbPoles(), gp_Pnt2d(end.X(), end.Y() + 0.5))
    BRep_Builder().UpdateEdge(edge, spline, idx.face(idx.faces[cap]), 1e-7)
    gaps = loop_gaps(handle, cap)
    assert len(gaps) == 1
    _, share, gap = gaps[0]
    assert 0.005 < share < 0.05
    assert gap == pytest.approx(0.5)


def test_a_tolerance_that_grew_is_a_finding_only_beyond_the_limit():
    before = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(20.0, 16.0, 10.0).Shape(), "box")
    after = before.copy_for_update()
    BRep_Builder().UpdateEdge(after.index.edge("ref:E1"), 0.05)
    found = shape_stage("converted", after, before, 0.025).open()
    assert [(f.kind, f.entity, f.faces) for f in found] == [(Kind.REALIZATION, "E1", ("F1", "F3"))]
    assert np.allclose((found[0].measured_mm, found[0].limit_mm), (0.05, 0.025))
    assert shape_stage("converted", after, before, 0.06).open() == ()


def _filled(kind, values):
    array = kind(1, len(values))
    for i, x in enumerate(values, 1):
        array.SetValue(i, x)
    return array


def _bulge(states: float) -> ShapeHandle:
    """A box with an edge E1 that states ``states`` mm, although its trimming curve on F1 leaves it
    by 0.3 mm: on a hundredth of its length, between two of the points the kernel's check reads."""
    box = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(20.0, 16.0, 10.0).Shape(), "box")
    work = box.copy_for_update()
    idx = work.index
    edge, face = idx.edge(idx.edges[0]), idx.face(idx.faces[idx.edge_faces[0][0]])
    (line,), (a, b) = stored_pcurves(edge, face)
    knots = [0.0, *(0.7 + 0.004 * np.arange(4)), 1.0]
    full = [0.0, 0.0, *knots, 1.0, 1.0]
    poles = [line.Value(a + (b - a) * (s + t) / 2.0)
             for s, t in zip(full[1:-2], full[2:-1], strict=True)]  # fmt: skip
    along = np.array(line.Value(b).Coord()) - np.array(line.Value(a).Coord())
    side = 0.4 * np.array([-along[1], along[0]]) / np.linalg.norm(along)
    poles[3] = gp_Pnt2d(poles[3].X() + side[0], poles[3].Y() + side[1])
    at = _filled(TColStd_Array1OfReal, [a + (b - a) * k for k in knots])
    mults = _filled(TColStd_Array1OfInteger, [3, 1, 1, 1, 1, 3])
    curve = Geom2d_BSplineCurve(_filled(TColgp_Array1OfPnt2d, poles), at, mults, 2)
    BRep_Builder().UpdateEdge(edge, curve, face, states)
    return ShapeHandle.from_shape(work.shape, "bulge", prefix="ref")


def test_an_edge_of_the_file_that_lies_off_its_face_is_measured_and_named():
    """The file states 1e-5 mm for it, and the stage of the file repeated that. The B-spline copy
    has the gap closed, so nothing of it is left to a later stage."""
    ref = _bulge(1e-5)
    assert shape_stage("reference", ref).findings == ()
    proven = max(boundary_spans(ref)[0], key=lambda u: u.bound.lower_mm)
    assert proven.edge.endswith(":E1")
    assert proven.bound.lower_mm == pytest.approx(0.3, rel=0.02)
    model = nurbs_convert(ref)
    file, copy = reference_stages(ref, model.handle, 0.025)
    assert file.measured["edge_tolerance_mm"] < 2e-5
    assert file.measured["edge_gap_mm"] == pytest.approx(proven.bound.lower_mm, rel=0.01)
    (found,) = file.findings
    face = proven.face.partition(":")[2]
    assert (found.kind, found.entity, found.faces) == (Kind.TRIMMING, "E1", (face,))
    assert found.measured_mm == file.measured["edge_gap_mm"]
    assert found.resolved
    assert copy.measured["edge_gap_mm"] < 1e-3
    assert copy.findings == ()
    assert origin([file, copy]) is None


def test_an_edge_the_copy_does_not_close_stays_open_and_is_traced_to_the_file():
    ref = _bulge(1e-5)
    stages = reference_stages(ref, ref, 0.025, "transformed")
    assert [len(s.open()) for s in stages] == [1, 1]
    assert [s.name for s in stages] == ["reference", "transformed"]
    assert origin(stages)["stage"] == "reference"


def test_an_edge_that_states_its_distance_is_measured_and_no_finding():
    ref = _bulge(0.5)
    worst, off = edges_off(ref, 0.025)
    assert worst == pytest.approx(0.3, rel=0.02)
    assert list(off.values()) == [(worst, 0.5)]
    stage = reference_stages(ref, ref, 0.025)[0]
    assert stage.findings == ()
    assert stage.measured["edge_gap_mm"] == worst
