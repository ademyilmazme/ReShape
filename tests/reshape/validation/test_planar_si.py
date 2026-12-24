# ruff: noqa: PT018, PT011
"""S4 for pairs of planar polygonal faces, decided exactly (report 35, roadmap item 2):
closed-form triangle decisions, faceted and polygonal solids, and the rule that a constructed
self-intersection is never ``clear``."""

from __future__ import annotations

import math

import numpy as np
import pytest
import trimesh
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCC.Core.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Shell, topods

from reshape.kernel import ShapeHandle, inject_fault
from reshape.kernel.facets import faceted_solid
from reshape.kernel.polyfaces import polygon_faces
from reshape.kernel.selfint import SIGeometry
from reshape.recon.reconstruct import solid_checks
from reshape.validation import facesep, planar_si
from reshape.validation.planar_si import (
    absolute_s4,
    fold_angle,
    planar_check,
    sector_gap,
    sector_gaps,
    tri_tri_distance,
)
from reshape.validation.selfint import restricted_check

FAULT = RuntimeError("OpenCASCADE Error [Standard_Failure]: forced by the test")


def _box(origin=(0, 0, 0), size=(10, 8, 6)):
    return BRepPrimAPI_MakeBox(gp_Pnt(*origin), *size).Shape()


def _overlapping_boxes():
    shell, b = TopoDS_Shell(), BRep_Builder()
    b.MakeShell(shell)
    for shp in (_box(), _box(origin=(5, 4, 3))):
        ex = TopExp_Explorer(shp, TopAbs_FACE)
        while ex.More():
            b.Add(shell, topods.Face(ex.Current()))
            ex.Next()
    return BRepBuilderAPI_MakeSolid(shell).Solid()


def _slot(width):
    """A block with a slot of ``width`` mm: two planar walls ``width`` apart, z from 3 to 10."""
    return BRepAlgoAPI_Cut(_box((0, 0, 0), (30, 20, 10)), _box((14, -1, 3), (width, 22, 8))).Shape()


def _octahedron(apex=(0.0, 0.0, 1.0)):
    V = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], apex, [0, 0, -1]], float)
    T = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4],
                  [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]])  # fmt: skip
    return faceted_solid(V, T)


# -- closed forms --------------------------------------------------------------------------------


def test_triangle_distance_is_exact_for_parallel_crossing_and_touching_triangles():
    t = np.array([[[0, 0, 0], [4, 0, 0], [0, 4, 0]]], float)
    up = t + [0, 0, 1.5]
    assert tri_tri_distance(t, up)[0] == pytest.approx(1.5)
    pierce = np.array([[[1, 1, -1], [1, 1, 1], [1.2, 1.3, 1]]], float)  # an edge through t
    assert tri_tri_distance(t, pierce)[0] == pytest.approx(0.0, abs=1e-12)
    corner = np.array([[[5, 5, 0], [6, 5, 0], [5, 6, 0]]], float)  # in the plane, beyond
    assert tri_tri_distance(t, corner)[0] == pytest.approx(6 / math.sqrt(2), rel=1e-12)


def test_fold_angle_runs_from_folded_shut_to_flat():
    p, q = np.array([[0.0, 0, 0]]), np.array([[1.0, 0, 0]])
    a = np.array([[0.5, 1.0, 0]])
    assert fold_angle(p, q, a, np.array([[0.3, 0.0, 1.0]]))[0] == pytest.approx(math.pi / 2)
    assert fold_angle(p, q, a, np.array([[0.2, 2.0, 0]]))[0] == pytest.approx(0.0, abs=1e-9)
    assert fold_angle(p, q, a, np.array([[0.2, -2.0, 0]]))[0] == pytest.approx(math.pi)


def test_sector_gap_finds_overlap_and_separation_at_a_shared_vertex():
    v = np.zeros(3)
    x, y, z = np.eye(3)
    gap, d = sector_gap(v, x, y, x + 0.1 * y + z, y + z)  # above the first sector: apart
    assert gap > math.radians(0.5) and d is None
    gap, d = sector_gap(v, x, y, 0.5 * x + 0.5 * y - 0.3 * z, 0.5 * x + 0.5 * y + 0.3 * z)
    assert gap == 0.0 and d is not None  # the second sector crosses the first
    gap, _ = sector_gap(v, x, y, -x, -y)  # opposite quadrants in one plane
    assert gap == pytest.approx(math.pi / 2)
    rows = [(v, x, y, x + 0.1 * y + z, y + z), (v, x, y, -x, -y),
            (v, x, y, 0.5 * x + 0.5 * y - 0.3 * z, 0.5 * x + 0.5 * y + 0.3 * z)]  # fmt: skip
    vec = sector_gaps(*(np.array([r[k] for r in rows]) for k in range(5)))
    assert vec == pytest.approx([sector_gap(*r)[0] for r in rows])


# -- solids --------------------------------------------------------------------------------------


@pytest.mark.parametrize("make", [
    lambda: faceted_solid(*(lambda m: (m.vertices, m.faces))(trimesh.creation.icosphere(2, 10.0))),
    lambda: _octahedron(),
    lambda: ShapeHandle.from_shape(_slot(0.4), "slot"),
])  # fmt: skip
def test_valid_polygonal_solids_are_clear_by_exact_decisions(make):
    h = make()
    pf = polygon_faces(h)
    assert pf.polygonal.all() and len(pf.tris) >= len(h.index.faces)
    r = planar_check(h, pf)
    assert r["verdict"] == "clear" and not r["witnesses"] and r["margin_mm"] >= 1e-3
    assert sum(r["basis_counts"].values()) == 2 * r["n_pairs"]  # each pair decided once


@pytest.mark.parametrize("make", [
    lambda: ShapeHandle.from_shape(_overlapping_boxes(), "x"),
    lambda: _octahedron(apex=(1.5, 0.05, -0.5)),  # the top apex pushed out sideways below
])  # fmt: skip
def test_constructed_self_intersection_is_found_with_a_verified_witness(make):
    r = absolute_s4(make())
    assert r["verdict"] == "intersecting" and r["witnesses"]
    assert all(len(w["witness"]) == 3 for w in r["witnesses"])


def test_walls_closer_than_the_clear_margin_are_inconclusive_never_clear():
    r = absolute_s4(ShapeHandle.from_shape(_slot(5e-4), "slot"))
    assert r["verdict"] == "inconclusive" and "apart" in str(r["reasons"])


def test_curved_faces_and_their_pairs_are_decided_by_the_exact_stages():
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(5, 4, -1), gp_Dir(0, 0, 1)), 2.0, 8.0).Shape()
    h = ShapeHandle.from_shape(BRepAlgoAPI_Cut(_box(), hole).Shape(), "holed")
    r = absolute_s4(h)
    # the four sides; the top and bottom carry the hole's circles, the hole is a cylinder
    assert r["verdict"] == "clear" and r["planar_faces"] == 4
    stages = r["exact_stages"]
    assert stages["faces"]["total"] == len(h.index.faces) - 4 and stages["verdict"] == "clear"
    assert stages["sampled_search"]["n_faces_checked"] == 0  # nothing was left open


def test_what_is_left_open_is_not_cleared_by_samples(monkeypatch):
    # until report 39 a single face left open was: here the sampled rule finds nothing either
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(5, 4, -1), gp_Dir(0, 0, 1)), 2.0, 8.0).Shape()
    h = ShapeHandle.from_shape(BRepAlgoAPI_Cut(_box(), hole).Shape(), "holed")
    bore = h.index.surface_types.index("cylinder")
    monkeypatch.setattr(SIGeometry, "analytic_embedded", lambda _geo, _k: False)
    monkeypatch.setattr(facesep, "FACE_STAGE_WORK", 0)  # and no work for the cones and hulls
    r = absolute_s4(h)
    assert r["verdict"] == "inconclusive"
    assert {x["face"] for x in r["reasons"]} >= {bore + 1}
    assert r["exact_stages"]["sampled_search"]["n_faces_checked"] == len(h.index.faces) - 4
    monkeypatch.setattr(planar_si, "MAX_FACES", 1)
    r = absolute_s4(h)
    assert r["verdict"] == "inconclusive" and "non-planar faces" in str(r["reasons"])


def test_planar_walls_closer_than_their_edges_tolerances_are_decided_by_the_exact_stages():
    # walls 0.05 mm apart whose edges have a tolerance of 0.03 mm (ABC 2556, Fusion 133389)
    shape = _slot(0.05)
    ex = TopExp_Explorer(shape, TopAbs_EDGE)
    while ex.More():
        BRep_Builder().UpdateEdge(topods.Edge(ex.Current()), 0.03)
        ex.Next()
    h = ShapeHandle.from_shape(shape, "test")
    alone = planar_check(h, polygon_faces(h))
    assert alone["verdict"] == "inconclusive" and alone["open_pairs"]
    r = absolute_s4(h)
    assert r["verdict"] == "clear", r["reasons"]
    assert r["planar"]["verdict"] == "inconclusive"  # what the triangles alone say stays on record
    assert r["exact_stages"]["hull"]["n_open"] == 0


def test_a_faceted_solid_above_2000_faces_is_now_checked():
    m = trimesh.creation.icosphere(4, 10.0)  # 5 120 faces: before, S4 was not evaluated
    s4 = next(c for c in solid_checks(faceted_solid(m.vertices, m.faces)) if c["id"] == "S4")
    assert s4["status"] == "pass" and s4["details"]["planar_faces"] == 5120


@pytest.mark.parametrize("fault_at", ["polygon_faces", "selfint_sampling"])
def test_a_kernel_failure_is_never_clear(fault_at):
    h = ShapeHandle.from_shape(_overlapping_boxes(), "x")
    with inject_fault(fault_at, FAULT):
        r = absolute_s4(h)
    assert r["verdict"] in ("intersecting", "inconclusive")
    if fault_at == "selfint_sampling":  # the witnesses cannot be verified
        assert r["verdict"] == "inconclusive" and "kernel failure" in str(r["reasons"])


def _wedge(angle_deg, length=50.0, height=10.0):
    """A prism over a triangle whose apex angle is ``angle_deg``: two faces meet at that fold."""
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakePolygon
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCC.Core.gp import gp_Vec

    w = length * math.tan(math.radians(angle_deg))
    poly = BRepBuilderAPI_MakePolygon(gp_Pnt(0, 0, 0), gp_Pnt(length, 0, 0), gp_Pnt(length, w, 0),
                                      True)  # fmt: skip
    face = BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()
    return ShapeHandle.from_shape(BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, height)).Shape(), "w")


def test_a_sharp_valid_fold_is_clear_and_a_sliver_beyond_the_band_is_not():
    """Exact angles need no wedge limit: two faces at 0.3 deg meet only on their edge and are a
    clear margin apart beyond (clear margin + tolerances) / sin(0.3 deg) = 0.19 mm, within the
    band cap; at 1e-4 deg that band (570 mm) exceeds the cap: inconclusive, never clear."""
    sharp = absolute_s4(_wedge(0.3))
    assert sharp["verdict"] == "clear" and sharp["planar"]["band_cap_mm"] > 0.19
    sliver = absolute_s4(_wedge(1e-4))
    assert sliver["verdict"] == "inconclusive" and "band cap" in str(sliver["reasons"])


def test_a_rounded_plate_under_a_sharp_block_is_clear():
    # a fillet and a flat side part with a common tangent at the corner where they meet: the
    # sampled rule leaves them open
    plate = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 40.0, 30.0, 3.0).Shape()
    fillet = BRepFilletAPI_MakeFillet(plate)
    ex = TopExp_Explorer(plate, TopAbs_EDGE)
    seen = []
    while ex.More():
        e = topods.Edge(ex.Current())
        c = BRepAdaptor_Curve(e)
        up = abs(c.Value(c.FirstParameter()).Z() - c.Value(c.LastParameter()).Z()) > 1.0
        if up and not any(e.IsSame(x) for x in seen):
            fillet.Add(6.0, e)
            seen.append(e)
        ex.Next()
    block = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 3), 40.0, 30.0, 5.0).Shape()
    one = ShapeUpgrade_UnifySameDomain(BRepAlgoAPI_Fuse(fillet.Shape(), block).Shape())
    one.Build()
    h = ShapeHandle.from_shape(one.Shape(), "plate")
    n = len(h.index.faces)
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    assert restricted_check(h, range(n), pairs)["verdict"] == "inconclusive"
    r = absolute_s4(h)
    assert r["verdict"] == r["exact_stages"]["verdict"] == "clear"
