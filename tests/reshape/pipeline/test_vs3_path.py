# ruff: noqa: PT018, PT011
"""The non-affine path with analytic preservation, end to end on a flange (VS3)."""

from __future__ import annotations

import hashlib

import pytest
from rsbench.mode3_vs2 import VS2Case, prepare
from rsbench.synth import part_id_of

import reshape.api as api
import reshape.pipeline.morph_path as morph_path
from reshape.kernel import read_brep
from reshape.pipeline import Status

pytestmark = pytest.mark.slow  # module fixtures run a full morph (about 10-17 s)

PID = part_id_of("flange", 0)
CASE = VS2Case(f"{PID}__torsion", "flange", 0, 0, PID, "dev", "torsion", 0.1, "test")


@pytest.fixture(scope="module")
def flange(tmp_path_factory):
    work = tmp_path_factory.mktemp("flange")
    prepare(CASE, work)
    return work


def _morph(work, out, **options):
    return api.morph_cad(work / "reference.step", work / "nodes.csv", tolerance="engineering",
                         semantics="forward", direction="cold_to_hot", options=options or None,
                         output_dir=out)  # fmt: skip


@pytest.fixture(scope="module")
def run(flange, tmp_path_factory):
    out = tmp_path_factory.mktemp("job_kept")
    sha = hashlib.sha256((flange / "reference.step").read_bytes()).hexdigest()
    return {"r": _morph(flange, out), "out": out, "sha": sha}


def test_flange_succeeds_with_mixed_analytic_and_bspline_faces(run):
    r = run["r"]
    assert r.status is Status.SUCCESS, [(i.code, i.message) for i in r.issues]
    v = r.validation.verdicts
    assert v["strict_predicate"] == "pass" and v["step_roundtrip"] == "pass"
    assert v["accuracy_target"] == "pass"
    res = read_brep(r.outputs["brep"])
    res = getattr(res, "handle", res)
    types = set(res.index.surface_types)
    assert "bspline" in types and types & {"cylinder", "plane"}
    m = r.report.sections["morph"]
    assert m["analytic_faces"]["kept"] >= 1 and m["reference_unchanged"]
    assert m["surface_types_result"].get("bspline", 0) >= 1


def test_the_report_lists_a_plan_per_face_with_evidence_and_reason(run):
    m = run["r"].report.sections["morph"]
    plans = m["face_plans"]
    assert len(plans) == sum(m["surface_types_reference"].values())
    assert {p["kind"] for p in plans} == {"keep_analytic", "morph_bspline"}
    for p in plans:
        assert p["reason"] and p["face"].startswith("ref:F")
        if p["kind"] == "keep_analytic":
            assert p["evidence"]["fit_max_mm"] <= 0.5 * 0.01
            assert "heldout_fit_max_mm" in p["evidence"]
    dev = run["r"].report.sections["deviation"]
    assert dev["nodal_misfit_training"]["basis"] == "exact"
    assert m["analytic_slip"]  # the tangential part a refit cannot follow is reported


def test_the_reference_file_is_not_changed(flange, run):
    assert hashlib.sha256((flange / "reference.step").read_bytes()).hexdigest() == run["sha"]


def test_preserve_parametrisation_forces_bspline_end_to_end(flange, tmp_path):
    r = _morph(flange, tmp_path / "job", preserve_parametrisation=True)
    assert r.status is Status.SUCCESS, [(i.code, i.message) for i in r.issues]
    m = r.report.sections["morph"]
    assert m["analytic_faces"]["kept"] == 0
    assert all(p["kind"] == "morph_bspline" for p in m["face_plans"])
    res = read_brep(r.outputs["brep"])
    res = getattr(res, "handle", res)
    assert set(res.index.surface_types) == {"bspline"}


def test_the_revert_loop_triggers_is_bounded_and_recorded(flange, tmp_path, monkeypatch):
    """With an impossible edge share every kept face reverts; the rounds are recorded."""
    monkeypatch.setattr(morph_path, "EDGE_SHARE", 1e-9)
    r = _morph(flange, tmp_path / "job")
    m = r.report.sections["morph"]
    rounds = m["analytic_revert_rounds"]
    assert rounds and len(rounds) <= morph_path.MAX_REVERT_ROUNDS + 1
    assert rounds[0]["kept_faces"] and rounds[0]["reverted_faces"]
    assert m["analytic_faces"]["kept"] == 0 and m["analytic_faces"]["planned_before_update"] >= 1
    reverted = [p for p in m["face_plans"] if p["history"]]
    assert reverted and all(p["kind"] == "morph_bspline" for p in reverted)
    assert all("reverted to B-spline" in p["history"][0] for p in reverted)
    assert read_brep(r.outputs.get("brep") or r.outputs["partial_brep"]) is not None
