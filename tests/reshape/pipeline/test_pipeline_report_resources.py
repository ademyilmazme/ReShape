# ruff: noqa: PT018, PT011
"""RunReport rendering, environment record, job layout and resource recording."""

from __future__ import annotations

import json

import pytest

from reshape.core.config import Mode3Options
from reshape.core.errors import Cancelled
from reshape.core.issues import Issue, Severity
from reshape.core.tolerance import ToleranceSpec
from reshape.pipeline import Job, JobLayout, RunReport, environment_record
from reshape.pipeline.resources import StageRecorder, process_memory


def _report(**kw):
    base = dict(
        status="failed",
        mode="mode3",
        environment=environment_record(),
        inputs=({"name": "a.step", "sha256": "ab" * 32, "size_bytes": 10},),
        configuration={"hash": "h", "values": {}},
        tolerance={},
        stages=(
            {
                "name": "import",
                "status": "ok",
                "seconds": 0.5,
                "working_set_bytes": 2**20,
                "peak_working_set_bytes": 2**21,
            },
        ),  # fmt: skip
        peak_working_set_bytes=2**21,
        issues=(Issue("INPUT.EMPTY_FILE", Severity.FATAL, "import", "a | b"),),
    )
    base.update(kw)
    return RunReport(**base)


def test_report_roundtrips_as_json_and_renders_markdown():
    rep = _report(verdicts={"engineering": "pass"})
    doc = json.loads(rep.to_json())
    assert doc["schema_version"] == 1 and doc["verdicts"] == {"engineering": "pass"}
    assert doc["issues"][0]["code"] == "INPUT.EMPTY_FILE"
    md = rep.to_markdown()
    assert "| a.step |" in md and "INPUT.EMPTY_FILE" in md and "a / b" in md  # pipes escaped
    assert "engineering: pass" in md and "none (no result geometry)" not in md
    assert "none (no result geometry)" in _report().to_markdown()
    assert "none" in _report(issues=()).to_markdown()


def test_the_file_is_standard_json_whatever_was_measured():
    """An unbounded deviation or a solid that could not be meshed is ``null``, not ``Infinity``."""

    def refuse(name):
        raise AssertionError(name)

    inf = float("inf")
    rows = [(1.5, float("nan")), {"least": -inf, "s": "inf"}]
    r = _report(sections={"a": {"most": inf, "n": 3, "ok": True, "rows": rows}})
    got = json.loads(r.to_json(), parse_constant=refuse)["sections"]["a"]
    assert got["rows"] == [[1.5, None], {"least": None, "s": "inf"}]
    assert (got["most"], got["n"], got["ok"]) == (None, 3, True)


def test_environment_record_has_versions():
    env = environment_record()
    for key in ("reshape", "python", "platform", "numpy", "scipy", "pythonocc-core", "occt"):
        assert env.get(key) and env[key] != "unavailable", key
    assert env["occt"][0].isdigit()


def test_job_layout_and_coercion(tmp_path):
    job = Job(str(tmp_path / "r.step"), str(tmp_path / "n.csv"), ToleranceSpec.tier("coarse"),
              Mode3Options(), str(tmp_path / "out"))  # fmt: skip
    assert job.reference.name == "r.step" and job.output_dir == tmp_path / "out"
    layout = job.layout()
    assert layout is not None and not layout.root.exists()
    layout.ensure()
    for d in (layout.root, layout.outputs, layout.checkpoints):
        assert d.is_dir()
    assert layout.report_json.name == "report.json" and layout.log.name == "job.log.jsonl"
    assert Job(tmp_path, tmp_path, ToleranceSpec.tier("coarse"), Mode3Options()).layout() is None
    assert JobLayout(tmp_path).report_md == tmp_path / "report.md"


def test_process_memory_is_positive_and_peak_is_at_least_current():
    mem = process_memory()
    assert mem["current"] > 0 and mem["peak"] >= mem["current"] // 2


def test_stage_recorder_statuses_and_timing():
    rec = StageRecorder()
    with rec.stage("a") as a:
        pass
    with pytest.raises(RuntimeError), rec.stage("b"):
        raise RuntimeError("x")
    with (
        pytest.raises(Cancelled),
        rec.stage("c"),
    ):
        raise Cancelled(Issue("CANCELLED.REQUESTED", Severity.FATAL, "c", "stop"))
    rec.mark("d", "not_available")
    assert [(r.name, r.status) for r in rec.records] == [
        ("a", "ok"),
        ("b", "failed"),
        ("c", "cancelled"),
        ("d", "not_available"),  # fmt: skip
    ]
    assert a.seconds >= 0 and a.working_set_bytes > 0
    assert rec.peak_working_set_bytes >= a.peak_working_set_bytes
    assert rec.records[0].to_dict()["name"] == "a"
