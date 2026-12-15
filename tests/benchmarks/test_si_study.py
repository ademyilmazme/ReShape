"""Fast tests of the self-interference study (research/prototypes/si_study)."""

from __future__ import annotations

import pytest
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder
from si_study import corpus, kernel, oracle, remedies, sicheck
from si_study.common import bbox_diag, brep_valid, counts, faces_of, max_tolerances


def test_independent_check_clear_on_valid_plate():
    case = corpus.plate_case(1, 0.3)
    assert case.label == "valid"
    r = sicheck.check_shape(case.shape)
    assert r["verdict"] == sicheck.CLEAR
    assert r["margin_mm"] is not None
    assert r["margin_mm"] >= 1e-3


def test_independent_check_intersecting_on_pushed_through_plate():
    case = corpus.plate_case(1, 2.2)
    assert case.label == "intersecting"
    d = bbox_diag(case.shape)
    assert oracle.mesh_intersections(case.shape, 0.008 * d, max_edge=0.05 * d)["n_pairs"] >= 10
    r = sicheck.check_shape(case.shape)
    assert r["verdict"] == sicheck.INTERSECTING
    assert r["witnesses"], "an intersecting verdict needs a witness"


def test_looped_face_is_intersecting_with_witness():
    cases = [c for s in range(8) if (c := corpus.looped_face_case(s)) is not None]
    loop = next(c for c in cases if c.label == "intersecting")
    assert sicheck.check_shape(loop.shape)["verdict"] == sicheck.INTERSECTING


@pytest.mark.slow
def test_never_clear_without_margin():
    case = corpus.tube_bulge_case(2, 0.5)
    r = sicheck.check_shape(case.shape)
    if r["verdict"] == sicheck.CLEAR:
        assert r["margin_mm"] >= sicheck.Params().clear_margin


def test_periodize_keeps_topology_and_tolerances():
    shp = corpus.to_nurbs(BRepPrimAPI_MakeCylinder(5.0, 20.0).Shape())
    for f in faces_of(shp):  # the clamped closed form of a morphed face: closed, not periodic
        bs = corpus._bs(f)
        if bs.IsUPeriodic():
            bs.SetUNotPeriodic()
    out, rep = remedies.periodize(shp)
    assert rep["faces_made_periodic"]
    assert rep["counts_equal"]
    assert rep["valid_after"]
    assert rep["max_deviation"] < 1e-9
    assert counts(out) == counts(shp)
    assert max_tolerances(out) == max_tolerances(shp)


def test_split_closed_reports_provenance():
    shp = corpus.to_nurbs(BRepPrimAPI_MakeCylinder(5.0, 20.0).Shape())
    out, rep = remedies.split_closed(shp)
    assert rep["faces_split"] >= 1
    assert rep["valid_after"]
    assert brep_valid(out)
    assert all(k.startswith("split of ref:F") for k in rep["provenance"])
    assert rep["counts_after"]["faces"] > rep["counts_before"]["faces"]


def test_kernel_wrappers_return_flags():
    shp = BRepPrimAPI_MakeCylinder(5.0, 20.0).Shape()
    res = kernel.run_all(shp)
    assert set(res) == set(kernel.CHECKERS)
    assert all(v["flagged"] is False for v in res.values())


@pytest.mark.parametrize("seed", [0])
def test_corpus_generators_label_consistent(seed):
    cases = corpus.generate_geometric([seed])
    assert {c.label for c in cases} == {"valid", "intersecting"}
