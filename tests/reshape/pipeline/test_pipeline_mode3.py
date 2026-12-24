# ruff: noqa: PT018, PT011
"""Mode 3 pipeline: input stages, the affine test, and the hand-over of a non-affine field to the
B-spline morph (VS2; tests that only need the input stages cancel at ``convert``)."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from reshape.core.config import Mode3Options
from reshape.core.context import CancelToken, RunContext
from reshape.core.issues import DiagnosticsSink, Severity
from reshape.core.tolerance import ToleranceSpec
from reshape.kernel import inject_fault
from reshape.pipeline import Job, Status, run_mode3

TIER = ToleranceSpec.tier("engineering")


def _run(reference, nodes, *, out=None, options=None, tolerance=TIER, cancel=None, progress=None):
    opts = options or Mode3Options()
    job = Job(reference, nodes, tolerance, opts, out)
    kw = {} if progress is None else {"progress": progress}
    ctx = RunContext(
        config=opts, cancel=cancel or CancelToken(), diagnostics=DiagnosticsSink(), **kw
    )
    return run_mode3(job, ctx)


def _codes(result, severity=None):
    return [i.code for i in result.issues if severity is None or i.severity is severity]


def _stages(result):
    return [(s["name"], s["status"]) for s in result.report.stages]


class _StopAt:
    """Progress sink that requests cancellation when ``stage`` starts."""

    def __init__(self, stage, token):
        self.stage, self.token = stage, token

    def report(self, stage, fraction, message=""):
        if stage == self.stage:
            self.token.set()


def _run_until_convert(reference, nodes, **kw):
    token = CancelToken()
    return _run(reference, nodes, cancel=token, progress=_StopAt("convert", token), **kw)


def test_non_affine_field_goes_to_the_bspline_morph(part_step, part_bent, tmp_path):
    r = _run_until_convert(part_step, part_bent.csv_path, out=tmp_path / "job")
    assert r.status is Status.CANCELLED
    assert "PIPELINE.STAGE_NOT_AVAILABLE" not in _codes(r)
    assert r.issues_with("MORPH.NON_AFFINE_FIELD")
    assert r.report.sections["affine_test"]["is_affine"] is False
    assert r.report.sections["affine_test"]["fits"]["similarity"]["residuals"]["max_all_mm"] > 0.005
    assert [n for n, _ in _stages(r)] == [
        "import",
        "characterise",
        "read_nodes",
        "validate_nodes",
        "affine_test",
        "convert",
    ]
    assert r.nodal is not None and r.nodal.passed
    assert set(r.outputs) == {"report", "report_md"}
    assert all(p.is_file() for p in r.outputs.values())


def test_report_json_content_and_no_absolute_paths(part_step, part_bent, tmp_path):
    out = tmp_path / "job"
    r = _run_until_convert(part_step, part_bent.csv_path, out=out,
                           options=Mode3Options(semantics="forward"))  # fmt: skip
    text = r.outputs["report"].read_text(encoding="utf-8")
    doc = json.loads(text)
    assert doc["schema_version"] == 1 and doc["status"] == "cancelled" and doc["mode"] == "mode3"
    assert [i["name"] for i in doc["inputs"]] == ["part.step", part_bent.csv_path.name]
    assert all(len(i["sha256"]) == 64 and i["size_bytes"] > 0 for i in doc["inputs"])
    assert doc["configuration"]["hash"] == Mode3Options(semantics="forward").fingerprint()
    assert doc["tolerance"]["target_mm"] == 0.010 and doc["tolerance"]["resolvable"] is True
    assert doc["tolerance"]["budget"]["surface_mm"] == pytest.approx(0.005)
    assert {"python", "numpy", "scipy", "pythonocc-core", "occt", "platform"} <= set(
        doc["environment"]
    )
    assert [s["name"] for s in doc["stages"]][:2] == ["import", "characterise"]
    assert all(s["seconds"] >= 0 for s in doc["stages"]) and doc["peak_working_set_bytes"] > 0
    assert doc["sections"]["reference"]["counts"]["faces"] == 7
    assert doc["sections"]["nodal_field"]["semantics"] == "forward"
    assert doc["sections"]["nodal_validation"]["passed"] is True
    assert [i["code"] for i in doc["issues"]][-1] == "CANCELLED.REQUESTED"
    md = r.outputs["report_md"].read_text(encoding="utf-8")
    assert "# ReShape run report" in md and "MORPH.NON_AFFINE_FIELD" in md
    for forbidden in (
        str(tmp_path),
        str(part_step.parent),
        str(part_bent.csv_path.parent),
    ):
        assert forbidden not in text and forbidden not in md


def test_semantics_warnings(part_step, part_bent):
    unknown = _run_until_convert(part_step, part_bent.csv_path)
    assert "MORPH.SEMANTICS_UNKNOWN" in _codes(unknown, Severity.WARNING)
    rev = _run_until_convert(
        part_step,
        part_bent.csv_path,
        options=Mode3Options(semantics="reversed_approximation"),
    )
    assert "MORPH.REVERSED_APPROXIMATION" in _codes(rev, Severity.WARNING)
    fwd = _run_until_convert(part_step, part_bent.csv_path,
                             options=Mode3Options(semantics="forward"))  # fmt: skip
    assert _codes(fwd) == ["MORPH.NON_AFFINE_FIELD", "CANCELLED.REQUESTED"]


def test_fatal_units_issue_ends_the_run_before_the_morph_stage(part_step, part_bent, write_nodes):
    path = write_nodes(
        part_bent.ids,
        part_bent.X / 1000,
        part_bent.U / 1000,
        units="m",
    )
    r = _run(part_step, path)
    assert r.status is Status.FAILED
    assert {"UNITS.SCALE_MISMATCH", "UNITS.DECLARED_MISMATCH"} <= set(_codes(r, Severity.FATAL))
    assert "PIPELINE.STAGE_NOT_AVAILABLE" not in _codes(r)
    assert _stages(r)[-1] == ("validate_nodes", "ok") and r.nodal is not None
    assert not r.nodal.passed


def test_declared_unit_factor_lets_the_metre_file_through(part_step, part_bent, write_nodes):
    path = write_nodes(
        part_bent.ids,
        part_bent.X / 1000,
        part_bent.U / 1000,
        units="m",
    )
    r = _run_until_convert(
        part_step, path, options=Mode3Options(unit_factor=1000.0, semantics="forward")
    )
    assert _codes(r, Severity.FATAL) == ["CANCELLED.REQUESTED"]
    assert "UNITS.FACTOR_APPLIED" in _codes(r, Severity.INFO)
    assert r.report.sections["nodal_field"]["unit_factor"] == 1000.0


def test_insufficient_correspondence_is_a_fatal_nodal_issue(part_step, part_bent, write_nodes):
    X = part_bent.X.copy()
    X[: len(X) // 3] += [300.0, 0.0, 0.0]
    r = _run(part_step, write_nodes(part_bent.ids, X, part_bent.U))
    assert r.status is Status.FAILED and "NODAL.FAR_NODES" in _codes(r, Severity.FATAL)


def test_input_failures_are_issues_not_exceptions(part_step, part_bent, tmp_path):
    missing = _run(tmp_path / "none.step", part_bent.csv_path)
    assert missing.status is Status.FAILED and _codes(missing, Severity.FATAL) == [
        "INPUT.FILE_NOT_FOUND"
    ]
    assert _stages(missing) == [("import", "failed")]

    garbage = tmp_path / "g.step"
    garbage.write_text("not a step file\n" * 10)
    assert _codes(_run(garbage, part_bent.csv_path)) == ["INPUT.STEP_READ_FAILED"]

    empty = tmp_path / "e.step"
    empty.write_bytes(b"")
    assert _codes(_run(empty, part_bent.csv_path)) == ["INPUT.EMPTY_FILE"]

    ragged = tmp_path / "r.csv"
    ragged.write_text("NodeID,X,Y,Z,UX,UY,UZ\n1,0,0,0,0,0,0\n2,1,1\n")
    r = _run(part_step, ragged)
    assert "INPUT.RAGGED_ROWS" in _codes(r, Severity.FATAL)
    assert _stages(r)[-1] == ("read_nodes", "failed")
    assert [i["name"] for i in r.report.inputs] == ["part.step"]  # only what was read

    no_nodes = _run(part_step, tmp_path / "nope.csv")
    assert "INPUT.FILE_NOT_FOUND" in _codes(no_nodes, Severity.FATAL)


def test_kernel_failure_during_import_is_classified(part_step, part_bent):
    boom = RuntimeError("OpenCASCADE Error [Standard_Failure]: injected")
    with inject_fault("step_read", boom):
        r = _run(part_step, part_bent.csv_path)
    assert _codes(r, Severity.FATAL) == ["INPUT.STEP_READ_FAILED"]


@pytest.mark.slow
def test_tolerance_floor_warnings(part_step, part_bent):
    below = _run(part_step, part_bent.csv_path, tolerance=ToleranceSpec(absolute_mm=1e-9))
    assert "TOLERANCE.BELOW_FLOOR" in _codes(below, Severity.WARNING)
    assert below.report.tolerance["resolvable"] is False
    near = _run(part_step, part_bent.csv_path, tolerance=ToleranceSpec(absolute_mm=5e-7))
    assert "TOLERANCE.NEAR_FLOOR" in _codes(near, Severity.WARNING)
    assert "TOLERANCE.BELOW_FLOOR" not in _codes(near)
    rel = _run(part_step, part_bent.csv_path, tolerance=ToleranceSpec(relative=1e-4))
    assert rel.report.tolerance["target_mm"] == pytest.approx(1e-4 * 53.85164807, rel=1e-6)


def test_cancelled_before_start_and_between_stages(part_step, part_bent):
    token = CancelToken()
    token.set()
    r = _run(part_step, part_bent.csv_path, cancel=token)
    assert r.status is Status.CANCELLED and _codes(r) == ["CANCELLED.REQUESTED"]
    assert r.report.status == "cancelled" and r.report.stages == ()

    token2 = CancelToken()

    class CancelAtReadNodes:
        def report(self, stage, fraction, message=""):
            if stage == "read_nodes":
                token2.set()

    mid = _run(part_step, part_bent.csv_path, cancel=token2, progress=CancelAtReadNodes())
    assert mid.status is Status.CANCELLED
    assert _stages(mid) == [("import", "ok"), ("characterise", "ok"), ("read_nodes", "ok")]
    assert "PIPELINE.STAGE_NOT_AVAILABLE" not in _codes(mid)


@pytest.mark.slow
def test_progress_is_monotone_and_ends_at_one(part_step, part_bent):
    seen = []

    class Recording:
        def report(self, stage, fraction, message=""):
            seen.append((stage, fraction))

    _run(part_step, part_bent.csv_path, progress=Recording())
    fractions = [f for _, f in seen]
    assert fractions == sorted(fractions) and fractions[0] == 0.0 and fractions[-1] == 1.0
    assert [s for s, _ in seen][:4] == ["import", "characterise", "read_nodes", "validate_nodes"]


def test_unexpected_exception_becomes_an_internal_issue(part_step, part_bent, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("synthetic bug")

    monkeypatch.setattr("reshape.pipeline.mode3.read_nodal_file", boom)
    r = _run(part_step, part_bent.csv_path)
    assert r.status is Status.FAILED and _codes(r, Severity.FATAL) == ["INTERNAL.UNEXPECTED"]
    assert "synthetic bug" in r.issues[0].message and r.report.stages[-1]["status"] == "failed"


def test_context_and_job_options_must_agree(part_step, part_bent):
    job = Job(part_step, part_bent.csv_path, TIER, Mode3Options())
    ctx = RunContext(config=replace(Mode3Options(), refinement_max_rounds=3))
    with pytest.raises(ValueError, match="must equal job.options"):
        run_mode3(job, ctx)


@pytest.mark.slow
def test_no_output_dir_writes_nothing(part_step, part_bent, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r = _run(part_step, part_bent.csv_path)
    assert r.outputs == {} and not list(tmp_path.iterdir()) and r.report.status == "success"


def _entity_ids(result):
    """Entity ids of the result B-Rep (``outputs`` is empty without a job directory, so the ids
    of the report's face plans and the reference counts stand in when there is no output)."""
    sec = result.report.sections
    plans = [p["face"] for p in sec.get("morph", {}).get("face_plans", [])]
    return plans, sec["reference"]["counts"]


def _assert_deterministic(a, b, *, morph):
    """Criterion 4.12: decisions, ids, plans and issue codes exactly; numbers to 1e-9 relative."""
    assert a.status is b.status
    assert [(i.code, i.severity, i.message) for i in a.issues] == [
        (i.code, i.severity, i.message) for i in b.issues
    ]
    assert _entity_ids(a) == _entity_ids(b)
    da, db = a.report.to_dict(), b.report.to_dict()
    assert da["verdicts"] == db["verdicts"] and da["status"] == db["status"]
    assert da["configuration"] == db["configuration"]
    for key in ("affine_test", "nodal_field", "reference"):  # no timings or file hashes inside
        assert da["sections"][key] == db["sections"][key]
    _close(da["sections"]["deviation"], db["sections"]["deviation"], abs_tol=RESIDUAL_ABS)
    if morph:
        ma, mb = da["sections"]["morph"], db["sections"]["morph"]
        assert ma["face_plans"] == mb["face_plans"]  # kinds, reasons, history, evidence: exact
        assert ma["analytic_faces"] == mb["analytic_faces"]
        assert ma["analytic_revert_rounds"] == mb["analytic_revert_rounds"]
        assert ma["surface_types_result"] == mb["surface_types_result"]
        _close(ma["transfer"], mb["transfer"], abs_tol=RESIDUAL_ABS)  # BLAS noise
        _close(ma["analytic_slip"], mb["analytic_slip"], abs_tol=RESIDUAL_ABS)
    s4 = [next(c for c in d["sections"]["strict_validation"]["criteria"] if c["id"] == "S4")
          for d in (da, db)]  # fmt: skip
    assert s4[0]["status"] == s4[1]["status"]
    # absolute check (``independent``) or relative to the reference (P5.1, ``relative``)
    m0, m1 = ((x["details"].get("independent") or x["details"].get("relative"))["margin_mm"]
              for x in s4)  # fmt: skip
    assert (m0 is None and m1 is None) or m0 == pytest.approx(m1, rel=1e-9)
    s6 = [next(c for c in d["sections"]["strict_validation"]["criteria"] if c["id"] == "S6")
          for d in (da, db)]  # fmt: skip
    _close(s6[0]["details"], s6[1]["details"])


@pytest.mark.slow
def test_two_runs_make_identical_decisions_non_affine_with_kept_analytic_faces(
    part_step, part_bent
):
    a = _run(part_step, part_bent.csv_path)
    b = _run(part_step, part_bent.csv_path)
    assert a.report.sections["morph"]["analytic_faces"]["kept"] >= 1
    _assert_deterministic(a, b, morph=True)


@pytest.mark.slow
def test_two_runs_make_identical_decisions_affine(part_step, part_nodes):
    a = _run(part_step, part_nodes.csv_path)
    b = _run(part_step, part_nodes.csv_path)
    assert a.report.sections["affine_test"]["is_affine"] and a.status is Status.SUCCESS
    assert "morph" not in a.report.sections  # exact path: nothing converted
    network = a.report.sections["network_consistency"]
    assert [s["stage"] for s in network["stages"]] == ["reference", "transformed"]
    assert network["first_unresolved"] is None and network["origin_of_open_criteria"] == {}
    gaps = [s["measured"]["edge_gap_mm"] for s in network["stages"]]
    assert max(gaps) < 1e-6
    _assert_deterministic(a, b, morph=False)


#: Residual-type numbers (misfits, slips) are differences of O(0.1 mm) values: the last-digit noise
#: of the threaded BLAS (1e-14 relative) reaches them amplified by the conditioning of the solve
#: (measured under load: 4e-11 mm on a 9e-5 mm misfit), so they are compared to 1e-9 mm absolute
#: as well as 1e-9 relative; every other number to 1e-12 mm absolute.
RESIDUAL_ABS = 1e-9


def _close(x, y, path="root", abs_tol=1e-12):
    if isinstance(x, dict):
        assert set(x) == set(y), path
        for k in x:
            _close(x[k], y[k], f"{path}.{k}", abs_tol)
    elif isinstance(x, list) and isinstance(y, list):
        assert len(x) == len(y), path
        for i, (a, b) in enumerate(zip(x, y, strict=True)):
            _close(a, b, f"{path}[{i}]", abs_tol)
    elif isinstance(x, float) and isinstance(y, float):
        assert x == pytest.approx(y, rel=1e-9, abs=abs_tol, nan_ok=True), path
    else:
        assert x == y, path
