# ruff: noqa: PT018, PT011
"""The non-affine Mode 3 path end to end on a small bending case (VS2; Gaun morph, report 29)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

import reshape.api as api
from reshape.kernel import inject_fault, read_brep, read_step
from reshape.pipeline import Status

pytestmark = pytest.mark.slow  # module fixtures run a full morph (about 10-17 s)

FAULT = RuntimeError("OpenCASCADE Error [Standard_Failure]: forced by the test")


@pytest.fixture(scope="module")
def bent_run(part_step, part_bent, tmp_path_factory):
    out = tmp_path_factory.mktemp("bent") / "job"
    sha = hashlib.sha256(part_step.read_bytes()).hexdigest()
    r = api.morph_cad(part_step, part_bent.csv_path, tolerance="engineering",
                      semantics="forward", direction="cold_to_hot", output_dir=out)  # fmt: skip
    return {"r": r, "out": out, "sha": sha, "step": part_step}


def test_bending_case_succeeds_with_a_valid_mixed_solid(bent_run):
    r = bent_run["r"]
    assert r.status is Status.SUCCESS, [(i.code, i.message) for i in r.issues]
    v = r.validation.verdicts
    assert v["strict_predicate"] == "pass" and v["step_roundtrip"] == "pass"
    assert v["accuracy_target"] == "pass" and all(v[f"S{i}"] == "pass" for i in range(1, 7))
    names = [s["name"] for s in r.report.stages]
    # report 29: the accuracy is measured first (it does not depend on validity), then S1-S6,
    # then the STEP export and round trip; the VS4 neighbour solve is superseded
    assert names[4:] == ["affine_test", "convert", "associate", "plan", "morph", "update",
                         "deviation", "strict_validation", "export"]  # fmt: skip
    assert {"step", "brep"} <= set(r.outputs) and all(p.is_file() for p in r.outputs.values())
    res = read_brep(r.outputs["brep"])
    res = getattr(res, "handle", res)
    assert "bspline" in set(res.index.surface_types)  # the sparse end faces are morphed
    assert read_step(r.outputs["step"]).handle.index.counts == res.index.counts


def test_report_sections_of_the_morph(bent_run):
    sec = bent_run["r"].report.sections
    m = sec["morph"]
    assert m["reference_unchanged"] and m["analytic_preservation"].startswith("per face plan")
    assert {p["kind"] for p in m["face_plans"]} <= {"keep_analytic", "morph_bspline"}
    assert m["analytic_faces"]["kept"] >= 1  # the long planes and the hole follow the field
    assert m["association"]["n_unassociated"] == 0 and m["association"]["n_holdout"] > 0
    assert m["transfer"]["parameters"]["fit_budget_mm"] == 0.5 * 0.01
    assert m["transfer"]["method"].startswith("Gaun et al. 2014")
    assert m["update"]["face_tolerance_mm"] == 1e-7
    s4 = next(c for c in sec["strict_validation"]["criteria"] if c["id"] == "S4")
    assert s4["details"]["verdict"] == "clear" and "kernel" in s4["details"]
    dev = sec["deviation"]
    assert dev["eq21_training"]["basis"] == "exact" and dev["eq21_heldout"]["n_samples"] > 0
    assert dev["combined_max_error"]["upper_mm"] <= 0.01  # Gaun Eq. 21, judged at the target
    assert dev["fe_node_to_result_distance"]["basis"] == "estimated"  # sampled, reported only
    assert dev["fixed_parameter_residual_mm"]["training"] is not None
    cons = dev["consistency"]
    assert cons["edge_curve_to_face_distance"]["max_mm"] <= 0.25 * 0.01
    assert cons["g1_normal_jump"]["per_edge_deg"]  # the hole's seam is nominally G1
    assert "no geometric claim" in dev["statement"]


def test_reference_is_not_mutated_and_displacements_are_not_reversed(bent_run, part_bent):
    assert hashlib.sha256(bent_run["step"].read_bytes()).hexdigest() == bent_run["sha"]
    r = bent_run["r"]
    res = read_brep(r.outputs["brep"])
    from reshape.kernel import BRepDistance

    h = getattr(res, "handle", res)
    d_fwd = BRepDistance(h).distance(part_bent.X + part_bent.U).distance
    d_rev = BRepDistance(h).distance(part_bent.X - part_bent.U).distance
    assert d_fwd.max() < 1e-4 and d_rev.max() > 10 * d_fwd.max() + 1e-3  # kept hole: refit residual


def test_markdown_report_has_the_deviation_section(bent_run):
    md = (bent_run["out"] / "report.md").read_text(encoding="utf-8")
    assert "## Deviation against the nodal field" in md and "eq21_heldout" in md
    assert "normal jump across nominally G1 edges" in md
    doc = json.loads((bent_run["out"] / "report.json").read_text(encoding="utf-8"))
    assert doc["status"] == "success"


def test_inconclusive_s4_gives_status_inconclusive_and_keeps_the_result(
    part_step, part_bent, tmp_path
):
    with inject_fault("selfint_sampling", FAULT):
        r = api.morph_cad(part_step, part_bent.csv_path, tolerance="engineering",
                          semantics="forward", output_dir=tmp_path / "job")  # fmt: skip
    assert r.status is Status.INCONCLUSIVE
    v = r.validation.verdicts
    assert v["S4"] == "inconclusive" and v["strict_predicate"] == "inconclusive"
    assert all(v[f"S{i}"] == "pass" for i in (1, 2, 3, 5, 6)) and v["accuracy_target"] == "pass"
    assert "VALIDATION.SELF_INTERFERENCE_INCONCLUSIVE" in [i.code for i in r.issues]
    assert (tmp_path / "job" / "outputs" / "result.step").is_file()  # kept, not partial_
    assert not np.isnan(r.report.sections["deviation"]["combined_max_error"]["upper_mm"])


@pytest.mark.slow
def test_a_changed_reference_checksum_is_fatal_reference_mutated(part_step, part_bent, monkeypatch):
    """REFERENCE.MUTATED: the BinTools checksum of the reference before and after the update
    must agree; the run stops without a result when it does not (the checksum is faked here)."""
    import reshape.pipeline.morph_path as morph_path

    calls = iter(["before", "after"])
    monkeypatch.setattr(morph_path, "_sha", lambda handle: next(calls))
    r = api.morph_cad(part_step, part_bent.csv_path, tolerance="engineering",
                      semantics="forward", direction="cold_to_hot")  # fmt: skip
    assert r.status is Status.FAILED
    assert [i.code for i in r.issues if i.severity.value == "fatal"] == ["REFERENCE.MUTATED"]
    assert r.report.sections["morph"]["reference_unchanged"] is False


@pytest.mark.slow
def test_an_edge_fit_fallback_is_reported_and_validated_like_any_other_edge(
    part_step, part_bent, monkeypatch
):
    """KERNEL.EDGE_FIT_FALLBACK: a coarser edge interpolation is a warning with the entity ids;
    the strict predicate (S6 included) still judges the result."""
    import reshape.surfnet.skeleton as skeleton

    real = skeleton.interpolate
    forced = {}

    def interpolate(fun, a, b, length, tol):
        curve, dev = real(fun, a, b, length, tol)
        return curve, 2.0 * tol if forced.setdefault("edge", (a, b, length)) == (
            a,
            b,
            length,
        ) else dev

    monkeypatch.setattr(skeleton, "interpolate", interpolate)
    r = api.morph_cad(
        part_step, part_bent.csv_path, tolerance="engineering",
        semantics="forward", direction="cold_to_hot",
    )  # fmt: skip
    (issue,) = r.issues_with("KERNEL.EDGE_FIT_FALLBACK")
    assert issue.severity.value == "warning" and issue.entities[0].startswith("ref:E")
    assert "S6" in r.report.verdicts and r.report.verdicts["strict_predicate"] == "pass"
