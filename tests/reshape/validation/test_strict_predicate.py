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


def _sig(edges, faces=2, vertices=2):
    """A topology signature: ``edges`` as (faces, flags, vertices) triples."""
    from types import SimpleNamespace

    return SimpleNamespace(
        counts={"faces": faces, "edges": len(edges), "vertices": vertices, "shells": 1,
                "solids": 1},
        edge_faces=tuple(e[0] for e in edges), edge_flags=tuple(e[1] for e in edges),
        edge_vertices=tuple(e[2] for e in edges), face_wires=(1,) * faces,
    )  # fmt: skip


_E0 = ((0, 1), ((0, False, False), (1, False, False)), (0, 1))
_E1 = ((0,), ((0, True, False), (0, True, False)), (0, 1))
_POLE = ((1,), ((1, False, True),), (1,))


def test_round_trip_edge_map_leaves_out_degenerate_edges_added_by_the_reader():
    """Report 35: SimJEB re-imports gained 2-13 degenerate edges at B-spline poles; the other
    edges keep their order, so the relative S4 can read the re-imported shape through a map."""
    from reshape.validation.roundtrip import edge_map_without_degenerate as emap

    a = _sig([_E0, _E1])
    assert emap(a, _sig([_E0, _POLE, _E1])) == ((0, 2), (1,), "")
    assert emap(_sig([_E0, _POLE, _E1]), _sig([_POLE, _E0, _POLE, _E1])) == ((1, 0, 3), (2,), "")
    real = ((1,), ((1, False, False),), (1,))  # an extra edge with geometry: a topology change
    assert emap(a, _sig([_E0, real, _E1]))[0] is None
    assert emap(a, _sig([_E1, _E0, _POLE]))[0] is None  # order not reproduced
    assert emap(a, _sig([_E0, _E1, _POLE], vertices=3))[0] is None


def test_judged_shape_edges_are_read_through_the_edge_map(ref):
    from reshape.validation.selfint_rel import RelativeS4

    rel = RelativeS4("morph", ref, ref, edge_map=tuple(range(11, -1, -1)))
    rel.cache["adj"] = ({(0, 1): [0, 2]}, {})
    assert rel.judged_pair_edges() == {(0, 1): [11, 9]}
    tol = {e: float(k) for k, e in enumerate(ref.index.edges)}
    keyed = rel.judged_tolerances(ref, tol)
    assert keyed[ref.index.edges[0]] == 11.0 and keyed[ref.index.edges[11]] == 0.0
    plain = RelativeS4("morph", ref, ref)
    plain.cache["adj"] = rel.cache["adj"]
    assert plain.judged_pair_edges() == {(0, 1): [0, 2]}
    assert plain.judged_tolerances(ref, tol) is tol


@pytest.mark.parametrize(("scale", "carried"), [(1.0, True), (0.4, False)])
def test_identical_round_trip_reuses_the_exact_similarity_verdict(scale, carried, tmp_path):
    """Report 35: an exact similarity S4 (injective map) holds for the re-imported shape when it
    is the same within 1e-7 mm and no tolerance grew; a scale below 0.5 does not keep the clear
    margin's gap, so the check is recomputed instead (also clear here). A hemisphere: its STEP
    round trip keeps the entity order (a box's renumbers the vertices)."""
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeSphere

    from reshape.validation.selfint_rel import RelativeS4, relative_check

    shape = BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), 5.0, 0.0, 0.5 * np.pi).Shape()
    h = ShapeHandle.from_shape(shape, "t")
    rel = RelativeS4("similarity", h, h, similarity=scale * np.eye(3))
    assert relative_check(h, rel)["verdict"] == "clear"
    rt = check_step_roundtrip(h, tmp_path / "r.step", s4_relative=rel)
    s4 = next(c for c in rt.strict.criteria if c.id == "S4")
    assert rt.s4_mode == "relative" and s4.status == "pass"
    assert bool(s4.details["relative"].get("carried_over")) is carried


@pytest.mark.parametrize("verdict", ["clear", "inconclusive"])
def test_pairs_opening_from_a_corner_are_judged_again_after_the_round_trip(
        verdict, tmp_path, monkeypatch):  # fmt: skip
    """Report 37: a pair cleared by less than the touch distance beside a corner is not covered
    by the allowed change of the surfaces. It has to be clear on the re-imported shape by itself,
    otherwise nothing is reused."""
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeSphere

    from reshape.validation import roundtrip
    from reshape.validation.selfint_rel import RelativeS4, relative_check

    shape = BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), 5.0, 0.0, 0.5 * np.pi).Shape()
    h = ShapeHandle.from_shape(shape, "t")
    rel = RelativeS4("similarity", h, h, similarity=np.eye(3))
    assert relative_check(h, rel)["verdict"] == "clear"
    rel.cache["s4_out"]["hull"] = {"opened": [[1, 2]]}
    seen, settle = [], roundtrip.settle

    def judged(shape, faces, pairs, p, cancel):
        r = settle(shape, faces, pairs, p, cancel)
        seen.append((pairs, r["verdict"]))
        return {**r, "verdict": verdict}

    monkeypatch.setattr(roundtrip, "settle", judged)
    rt = check_step_roundtrip(h, tmp_path / "r.step", s4_relative=rel)
    s4 = next(c for c in rt.strict.criteria if c.id == "S4")
    assert seen == [([(0, 1)], "clear")]
    assert bool(s4.details["relative"].get("carried_over")) is (verdict == "clear")


def _spindle(R, r):
    import math

    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeTorus
    from OCC.Core.gp import gp_Ax2, gp_Dir

    ax = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    shape = BRepPrimAPI_MakeTorus(ax, R, r, -math.pi / 3, math.pi / 3, math.pi / 2).Shape()
    return ShapeHandle.from_shape(shape, "spindle")


def test_a_torus_written_as_a_surface_of_revolution_is_the_same_face(tmp_path):
    """Report 35 (SimJEB 446): STEP writes a self-intersecting torus (minor radius above the
    major one) as a surface of revolution; S5 counts it unchanged only when the re-imported face
    lies within 1e-6 mm of the in-memory one both ways, and lists it."""
    from reshape.validation.roundtrip import _representation

    h = _spindle(2.5, 2.6)
    rt = check_step_roundtrip(h, tmp_path / "t.step")
    assert rt.reimported.index.surface_types[0] == "revolution" and rt.passed
    assert [c["in_memory"] for c in rt.to_dict()["representation_changed"]] == ["torus"]
    other = check_step_roundtrip(_spindle(2.5, 2.7), tmp_path / "o.step").reimported
    assert _representation(h, other) == (None, [])  # a different surface is not excused
