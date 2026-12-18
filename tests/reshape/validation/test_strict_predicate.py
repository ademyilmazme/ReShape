# ruff: noqa: PT018, PT011
"""Strict solid predicate S1-S6 on valid and deliberately invalid shapes, and the STEP round trip.

The invalid shapes are constructed here on purpose; none of them is a remedy for a failing run
(in particular the inflated tolerance is built with ``BRep_Builder`` only to prove S6 detects it).
"""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Compound, TopoDS_Shell, TopoDS_Solid, topods

from reshape.core.tolerance import InputCharacteristics, ToleranceContext, ToleranceSpec
from reshape.kernel import ShapeHandle, inject_fault
from reshape.validation import check_step_roundtrip, evaluate_strict
from reshape.validation.roundtrip import _vertex_deviation

TC = ToleranceContext.from_spec(ToleranceSpec.tier("engineering"), InputCharacteristics(50, 60))


def _box(x=10.0, y=20.0, z=30.0, origin=(0, 0, 0)):
    return BRepPrimAPI_MakeBox(gp_Pnt(*origin), x, y, z).Shape()


def _faces(shape):
    ex, out = TopExp_Explorer(shape, TopAbs_FACE), []
    while ex.More():
        out.append(topods.Face(ex.Current()))
        ex.Next()
    return out


def _solid_from_faces(faces):
    shell, solid, b = TopoDS_Shell(), TopoDS_Solid(), BRep_Builder()
    b.MakeShell(shell)
    for f in faces:
        b.Add(shell, f)
    b.MakeSolid(solid)
    b.Add(solid, shell)
    return solid


@pytest.fixture(scope="module")
def ref():
    return ShapeHandle.from_shape(_box(), "t")


def _status(report):
    return {c.id: c.status for c in report.criteria}


def test_valid_box_passes_every_criterion_and_reports_them_separately(ref):
    rep = evaluate_strict(ref, ref, TC)
    assert rep.passed and [c.id for c in rep.criteria] == ["S1", "S2", "S3", "S4", "S5", "S6"]
    assert all(c.status == "pass" for c in rep.criteria)
    assert rep.criterion("S3").details["volume_mm3"] == pytest.approx(6000.0)
    assert rep.criterion("S4").details["verdict"] == "clear"


def test_open_shell_fails_closure_with_the_free_edges_named(ref):
    open_solid = ShapeHandle.from_shape(_solid_from_faces(_faces(_box())[:-1]), "t")
    rep = evaluate_strict(open_solid, ref, TC)
    s2 = rep.criterion("S2")
    assert not rep.passed and not s2.passed and len(s2.details["free_edges"]) == 4
    assert s2.details["free_bounds_edge_count"] == 4
    assert [i.code for i in s2.issues] == ["VALIDATION.NOT_CLOSED"]
    assert not rep.criterion("S3").passed  # the shell is not closed either


def test_two_disjoint_solids_fail_the_solid_count(ref):
    comp, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(comp)
    b.Add(comp, _box())
    b.Add(comp, _box(origin=(50, 0, 0)))
    rep = evaluate_strict(ShapeHandle.from_shape(comp, "t"), ref, TC)
    s3 = rep.criterion("S3")
    assert not s3.passed and s3.details["n_solids"] == 2 and s3.details["expected_solids"] == 1
    assert [i.code for i in s3.issues] == ["VALIDATION.SOLID_STRUCTURE"]


def test_reversed_solid_has_negative_volume_and_fails(ref):
    rev = ShapeHandle.from_shape(_box().Reversed(), "t")
    s3 = evaluate_strict(rev, ref, TC).criterion("S3")
    assert not s3.passed and s3.details["volume_mm3"] < 0
    assert not s3.details["far_point_classified_outside"]


def test_inflated_edge_tolerance_fails_s6_only_and_is_never_a_remedy(ref):
    shape = _box()
    ex = TopExp_Explorer(shape, TopAbs_EDGE)
    BRep_Builder().UpdateEdge(topods.Edge(ex.Current()), 0.05)  # above the target tau = 0.01 mm
    rep = evaluate_strict(ShapeHandle.from_shape(shape, "t"), ref, TC)
    s6 = rep.criterion("S6")
    assert not s6.passed and rep.failed() == ("S6",)
    assert s6.details["edge_max_mm"] == pytest.approx(0.05) and s6.details["limit_mm"] == 0.01
    assert s6.issues[0].code == "VALIDATION.ENTITY_TOLERANCE_EXCEEDED"
    assert s6.details["worst_entities"]["edge"].startswith("ref:E")


def test_edge_tolerance_above_its_share_but_within_the_target_is_a_warning(ref):
    """Acceptance policy: an entity gap within the target never rejects a valid solid; above
    the edge share (0.25 tau) it is reported."""
    shape = _box()
    BRep_Builder().UpdateEdge(topods.Edge(TopExp_Explorer(shape, TopAbs_EDGE).Current()), 0.005)
    s6 = evaluate_strict(ShapeHandle.from_shape(shape, "t"), ref, TC).criterion("S6")
    assert s6.passed and s6.details["edge_share_mm"] == 0.0025
    assert [i.code for i in s6.issues] == ["VALIDATION.ENTITY_TOLERANCE_ABOVE_SHARE"]
    assert s6.issues[0].severity.value == "warning"


def test_self_intersecting_solid_is_flagged_by_s4(ref):
    faces = _faces(_box()) + _faces(_box(origin=(5, 5, 5)))  # two overlapping boxes, one shell
    rep = evaluate_strict(ShapeHandle.from_shape(_solid_from_faces(faces), "t"), ref, TC)
    s4 = rep.criterion("S4")
    assert not s4.passed and s4.status == "fail" and s4.details["verdict"] == "intersecting"
    assert s4.details["independent"]["witnesses"]  # a verified witness, not just a flag
    assert s4.details["kernel"]["state"] == "flagged" and s4.details["kernel"]["n_reports"] > 0
    assert [i.code for i in s4.issues] == ["VALIDATION.SELF_INTERFERENCE_FLAGGED"]


def test_kernel_error_is_reported_next_to_the_independent_verdict(ref):
    with inject_fault("self_interference", RuntimeError("OpenCASCADE Error [Standard_Failure]: x")):
        s4 = evaluate_strict(ref, ref, TC, criteria=("S4",)).criterion("S4")
    assert s4.details["kernel"]["state"] == "error"  # never reported as clear
    assert s4.status == "pass" and s4.details["verdict"] == "clear"  # decided independently


def test_topology_difference_fails_s5(ref):
    cyl = ShapeHandle.from_shape(BRepPrimAPI_MakeCylinder(5.0, 10.0).Shape(), "t")
    s5 = evaluate_strict(cyl, ref, TC, criteria=("S5",)).criterion("S5")
    assert not s5.passed and s5.issues[0].code == "VALIDATION.TOPOLOGY_CHANGED"
    assert s5.details["counts"]["faces"] == 3 and s5.details["reference_counts"]["faces"] == 6


@pytest.mark.parametrize(
    "maker", [lambda: _box(), lambda: BRepPrimAPI_MakeCylinder(5.0, 10.0).Shape()]
)
def test_step_round_trip_passes(maker, tmp_path):
    h = ShapeHandle.from_shape(maker(), "t")
    rt = check_step_roundtrip(h, tmp_path / "r.step")
    assert rt.passed and rt.reasons == () and rt.counts_equal
    assert rt.vertex_deviation_mm <= 1e-6 and rt.strict.passed
    assert rt.volume_rel_diff < 1e-9 and rt.write.name == "r.step"
    assert (tmp_path / "r.step").stat().st_size > 0


def test_vertex_match_falls_back_to_nearest_neighbour_when_ids_are_renumbered():
    a = np.random.default_rng(0).uniform(0, 10, (8, 3))
    d, how = _vertex_deviation(a, a[::-1])
    assert how == "nearest_neighbour" and d == 0.0
    d2, how2 = _vertex_deviation(a, a)
    assert how2 == "mapshapes_order" and d2 == 0.0


def test_exchange_comparison_ignores_degenerate_edges_but_not_real_ones():
    """A STEP reader may close a B-spline face's parameter gap at a pole with a degenerate edge
    (no geometry: the same solid); an extra edge with geometry is still a topology change."""
    from types import SimpleNamespace

    from reshape.validation.strict import _canonical, degenerate_edges

    base = SimpleNamespace(counts={"faces": 2, "edges": 3, "vertices": 2},
                           edge_flags=((0, False, False), (1, False, False)),
                           edge_vertices=((0, 1), (0, 1)), face_wires=(1, 1))  # fmt: skip
    base.edge_flags = tuple((fl,) for fl in base.edge_flags) + (((0, False, False),
                                                                 (1, False, False)),)  # fmt: skip
    base.edge_vertices = base.edge_vertices + ((0, 1),)
    pole = SimpleNamespace(counts={"faces": 2, "edges": 4, "vertices": 2},
                           edge_flags=base.edge_flags + (((1, False, True),),),
                           edge_vertices=base.edge_vertices + ((1,),),
                           face_wires=(1, 1))  # fmt: skip
    real = SimpleNamespace(counts={"faces": 2, "edges": 4, "vertices": 2},
                           edge_flags=base.edge_flags + (((1, False, False),),),
                           edge_vertices=base.edge_vertices + ((1,),),
                           face_wires=(1, 1))  # fmt: skip
    types = ("bspline", "plane")
    assert degenerate_edges(pole) == 1 and degenerate_edges(base) == 0
    assert _canonical(pole, types) == _canonical(base, types)
    assert _canonical(real, types) != _canonical(base, types)
