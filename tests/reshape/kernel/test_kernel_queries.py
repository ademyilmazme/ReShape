# ruff: noqa: PT018, PT011
"""Exact queries: box, volume, area, tolerances and the exact point-to-B-Rep distance."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
)
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from reshape.core.errors import Cancelled
from reshape.core.issues import Issue, Severity
from reshape.kernel import (
    BRepDistance,
    ShapeHandle,
    area,
    bounding_box,
    faces_compound,
    max_entity_tolerance,
    reference_distance,
    tessellate,
    tolerance_report,
    volume,
)
from reshape.kernel.extent import boxes

BOX_HOLE_VOLUME = 40 * 30 * 20 - math.pi * 25 * 20
BOX_HOLE_AREA = 2 * (40 * 30 + 40 * 20 + 30 * 20) - 2 * math.pi * 25 + 2 * math.pi * 5 * 20


def test_bounding_box_volume_area_of_box_with_hole(part_handle):
    bb = bounding_box(part_handle)
    assert bb.lo == pytest.approx([-20, -15, -10]) and bb.hi == pytest.approx([20, 15, 10])
    assert bb.diagonal == pytest.approx(math.sqrt(40**2 + 30**2 + 20**2))
    assert bb.centre == pytest.approx([0, 0, 0]) and bb.max_abs_coordinate == pytest.approx(20)
    assert volume(part_handle) == pytest.approx(BOX_HOLE_VOLUME, rel=1e-10)
    assert area(part_handle) == pytest.approx(BOX_HOLE_AREA, rel=1e-10)
    assert max_entity_tolerance(part_handle) >= 1e-7


def test_the_largest_tolerance_is_that_of_any_entity():
    """A vertex holds the ends of all its edges, so it mostly has the largest one."""
    box = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(10, 10, 10).Shape(), "t").copy_for_update()
    index, build = box.index, BRep_Builder()
    assert max_entity_tolerance(box) == pytest.approx(1e-7)
    build.UpdateFace(index.face(index.faces[2]), 1e-4)
    assert max_entity_tolerance(box) == 1e-4
    build.UpdateEdge(index.edge(index.edges[5]), 2e-4)
    assert max_entity_tolerance(box) == 2e-4
    build.UpdateVertex(index.vertex(index.vertices[3]), 3e-3)
    assert max_entity_tolerance(box) == tolerance_report(box).max_mm == 3e-3


def test_bounding_box_of_sphere_is_geometric_not_tessellated():
    sphere = BRepPrimAPI_MakeSphere(5.0).Shape()
    BRepMesh_IncrementalMesh(sphere, 1.0, False, 0.8)  # a coarse triangulation is inscribed
    bb = bounding_box(sphere)
    assert bb.hi == pytest.approx([5, 5, 5], abs=1e-9)


def test_distance_box_known_answers_inside_and_outside():
    box = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(10, 10, 10).Shape(), "t")
    eng = BRepDistance(box)
    pts = np.array(
        [
            [5, 5, 15],  # above the top face: 5
            [5, 5, 5],  # centre of the solid: 5 from every face (not 0)
            [5, 5, 2],  # inside, 2 above the bottom face
            [13, 5, 5],  # beside a face: 3
            [13, 14, 5],  # beside an edge: 5
            [13, 14, 17],  # beside a corner: sqrt(9 + 16 + 49)
            [0, 0, 0],  # on a vertex
        ],
        dtype=float,
    )
    d = eng.distance(pts).distance
    assert d == pytest.approx([5, 5, 2, 3, 5, math.sqrt(74), 0], abs=1e-9)


def test_distance_to_faces_not_to_the_solid_for_interior_points(part_handle):
    inside = np.array([[10.0, 8.0, 0.0]])  # in the material, 7 mm from the +Y wall
    d = BRepDistance(part_handle).distance(inside).distance[0]
    assert d == pytest.approx(7.0, abs=1e-9)
    # BRepExtrema on the solid itself would say 0; the face compound gives the surface distance
    assert reference_distance(part_handle, inside)[0] == pytest.approx(7.0, abs=1e-9)


def test_distance_sphere_and_cylinder_known_answers():
    sph = BRepDistance(BRepPrimAPI_MakeSphere(5.0).Shape())
    r = sph.distance(np.array([[0.0, 0, 8], [0.0, 0, 0], [3, 4, 0], [0, 0, 5.0]]))
    assert r.distance == pytest.approx([3, 5, 0, 0], abs=1e-9)
    cyl = BRepDistance(BRepPrimAPI_MakeCylinder(5.0, 10.0).Shape())
    r = cyl.distance(np.array([[8.0, 0, 5], [0, 0, 12], [0, 0, 5.0], [7, 0, 13]]))
    assert r.distance == pytest.approx([3, 2, 5, math.sqrt(4 + 9)], abs=1e-9)


def test_distance_matches_brepextrema_on_random_points(part_handle):
    rng = np.random.default_rng(7)
    pts = rng.uniform([-30, -25, -20], [30, 25, 20], (60, 3))
    ours = BRepDistance(part_handle).distance(pts)
    ref = reference_distance(part_handle, pts)
    assert ours.distance == pytest.approx(ref, abs=1e-8)
    # the foot is on the surface at the reported distance
    assert np.linalg.norm(ours.foot - pts, axis=1) == pytest.approx(ours.distance, abs=1e-9)


def test_distance_on_trimmed_periodic_cylinder_face():
    """A half cylinder face (trim in u) and a seam placed away from the origin direction."""
    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(1, 1, 1)), 4.0, 9.0).Shape()
    cutter = BRepPrimAPI_MakeBox(gp_Pnt(-10, -10, -10), 20, 10, 20).Shape()
    part = BRepAlgoAPI_Cut(cyl, cutter).Shape()
    rng = np.random.default_rng(3)
    pts = rng.uniform(-8, 8, (80, 3))
    ours = BRepDistance(part).distance(pts).distance
    assert ours == pytest.approx(reference_distance(part, pts), abs=1e-8)


def test_distance_after_tessellation_uses_exact_boxes(part_shape):
    """Regression: boxes from an (inscribed) triangulation could skip the nearest face."""
    shape = BRepPrimAPI_MakeSphere(5.0).Shape()
    BRepMesh_IncrementalMesh(shape, 2.0, False, 1.0)  # very coarse
    index = ShapeHandle.from_shape(shape, "sphere").index
    faces, edges = ([of(x) for x in ids] for of, ids in ((index.face, index.faces),
                                                         (index.edge, index.edges)))  # fmt: skip
    lo, hi = boxes(faces, [e for e in edges if not BRep_Tool.Degenerated(e)], 0.0)[0][0]
    r = 5.0 + BRep_Tool.Tolerance(faces[0])  # what the sphere's own tolerance allows
    assert hi == pytest.approx([r, r, r], abs=1e-9) and lo == pytest.approx([-r, -r, -r], abs=1e-9)
    p = np.array([[5.5, 0.0, 0.0], [0.0, 3.0, 4.0]])
    assert BRepDistance(shape).distance(p).distance == pytest.approx([0.5, 0.0], abs=1e-9)


def test_distance_reports_nearest_face_and_edge_indices(part_handle):
    eng = BRepDistance(part_handle)
    r = eng.distance(np.array([[12.0, 0.0, 14.0], [25.0, 20.0, 0.0]]))
    assert r.edge[0] == -1 and part_handle.index.surface_types[r.face[0]] == "plane"
    assert r.face[1] == -1 and r.edge[1] >= 0  # nearest to a vertical edge of the block
    assert r.n_faces_tested > 0 and eng.n_faces == 7


def test_distance_cancellation_callback():
    box = BRepPrimAPI_MakeBox(1, 1, 1).Shape()
    calls = []

    def cancel():
        calls.append(1)
        if len(calls) == 2:
            raise Cancelled(Issue("CANCELLED.REQUESTED", Severity.FATAL, "s", "stop"))

    with pytest.raises(Cancelled):
        BRepDistance(box).distance(np.zeros((100, 3)), cancel_check=cancel)
    assert len(calls) == 2


def test_faces_compound_contains_only_faces(part_handle):
    comp = faces_compound(part_handle)
    h = ShapeHandle.from_shape(comp, "c")
    assert h.index.counts["faces"] == 7 and h.index.counts["solids"] == 0


def test_tessellated_reference_is_not_modified(part_handle):
    """tessellate works on a copy, so the reference never receives a triangulation."""
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.TopLoc import TopLoc_Location

    tessellate(part_handle, 0.1)
    for fid in part_handle.index.faces:
        assert BRep_Tool.Triangulation(part_handle.index.face(fid), TopLoc_Location()) is None


def test_mass_memo_integrates_each_object_once_inside_the_block(part_handle, monkeypatch):
    from reshape.kernel import area_precision, mass_memo, queries, volume_precision

    calls = []
    real = queries.brepgprop

    class Counting:
        @staticmethod
        def VolumeProperties(*a):
            calls.append("volume")
            return real.VolumeProperties(*a)

        @staticmethod
        def SurfaceProperties(*a):
            calls.append("area")
            return real.SurfaceProperties(*a)

    monkeypatch.setattr(queries, "brepgprop", Counting)
    outside = volume_precision(part_handle)
    with mass_memo():
        first = volume_precision(part_handle)
        assert volume_precision(part_handle) == first == outside
        area_precision(part_handle)
        area_precision(part_handle)
        volume_precision(part_handle, 1e-6)  # another eps: integrated
    volume_precision(part_handle)  # the block has ended: integrated again
    assert calls == ["volume", "volume", "area", "volume", "volume"]


def test_a_mass_memo_in_another_one_keeps_its_values(part_handle, monkeypatch):
    from reshape.kernel import mass_memo, queries, solid_report, volume_precision

    calls = []
    real = queries.brepgprop

    class Counting:
        @staticmethod
        def VolumeProperties(*a):
            calls.append(a[2])
            return real.VolumeProperties(*a)

    monkeypatch.setattr(queries, "brepgprop", Counting)
    with mass_memo():
        volume = volume_precision(part_handle, queries.MASS_EPS)
        with mass_memo():
            assert solid_report(part_handle).volume_mm3 == volume.value
        volume_precision(part_handle, queries.MASS_EPS)
    assert calls == [queries.MASS_EPS]
