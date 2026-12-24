"""A run starts in a clean job folder: what an earlier run left there is never read as its own."""

from __future__ import annotations

import json
import os
import stat
from subprocess import CompletedProcess

import numpy as np
import pytest
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from rsbench import mode3_simjeb
from rsbench.deform import UniformExpansion, make_mode2_input

import reshape.api as api
from reshape.core.config import Mode3Options
from reshape.core.tolerance import ToleranceSpec
from reshape.pipeline import Execution, Job, JobSupervisor, Status

TARGET = ToleranceSpec(0.1)


def _files(folder) -> set[str]:
    return {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}


def _morph(step, nodes, out):
    return api.morph_cad(step, nodes, tolerance=TARGET, semantics="forward", output_dir=out)


def _stopped(step, nodes, out):
    """A run in a worker that its time limit ends before it has read anything."""
    job = Job(step, nodes, TARGET, Mode3Options(semantics="forward"), out)
    return JobSupervisor(job, execution=Execution(mode="worker", timeout_s=0.2, grace_s=0.2)).run()


@pytest.fixture
def mesh(tmp_path):
    """A closed box."""
    box = BRepPrimAPI_MakeBox(10.0, 10.0, 10.0).Shape()
    make_mode2_input(box, UniformExpansion(0.0, 10.0), tmp_path / "box.stl", deflection_mm=0.5)
    return tmp_path / "box.stl"


@pytest.fixture
def done(part_step, part_nodes, tmp_path):
    """The folder of a finished run, with files in it that are not of the program."""
    out = tmp_path / "job"
    assert _morph(part_step, part_nodes.csv_path, out).status is Status.SUCCESS
    for own in ("notes.txt", "outputs/notes.txt", "outputs/mine.step", "checkpoints/x.json"):
        (out / own).write_text("mine", encoding="utf-8")
    (out / "provisional_report.json").write_text("{}", encoding="utf-8")
    (out / "outputs" / "unverified_result.brep").write_text("old", encoding="utf-8")
    return out


MINE = {"notes.txt", "outputs/notes.txt", "outputs/mine.step", "checkpoints/x.json"}


def test_a_stopped_run_leaves_nothing_of_an_earlier_one(done, part_step, part_nodes):
    """Its report said success, and its result was the earlier part."""
    (done / "job.log.jsonl").write_text("earlier\n", encoding="utf-8")
    r = _stopped(part_step, part_nodes.csv_path, done)
    assert r.status is Status.FAILED
    assert [i.code for i in r.issues] == ["RESOURCE.TIME_BUDGET"]
    assert json.loads((done / "report.json").read_text(encoding="utf-8"))["status"] == "failed"
    assert set(r.outputs) == {"report", "report_md"}
    assert _files(done) == {*MINE, "report.json", "report.md", "job.log.jsonl"}
    assert "earlier" not in (done / "job.log.jsonl").read_text(encoding="utf-8")


def test_a_failed_run_in_this_process_leaves_no_result_of_an_earlier_one(done, part_step, tmp_path):
    nodes = tmp_path / "empty.csv"
    nodes.write_text("", encoding="utf-8")
    r = _morph(part_step, nodes, done)
    assert r.status is Status.FAILED
    assert json.loads((done / "report.json").read_text(encoding="utf-8"))["status"] == "failed"
    assert _files(done) == {*MINE, "report.json", "report.md"}


def test_an_input_in_the_job_folder_is_never_deleted(done, part_nodes):
    """The result of the earlier run is morphed again, into the same folder."""
    step = done / "outputs" / "result.step"
    nodes = done / "nodes.csv"
    nodes.write_bytes(part_nodes.csv_path.read_bytes()[:200])
    before = step.read_bytes(), nodes.read_bytes()
    again = done / "outputs" / ".." / "outputs" / "RESULT.step" if os.name == "nt" else step
    for run in (_morph, _stopped):
        r = run(again, nodes, done)
        assert r.status is Status.FAILED
        assert (step.read_bytes(), nodes.read_bytes()) == before
        assert set(r.outputs) == {"report", "report_md"}
        assert not (done / "outputs" / "result.brep").exists()


def test_mode_1_starts_in_a_clean_folder_too(mesh, tmp_path):
    out, data = tmp_path / "job", mesh.read_bytes()
    n = int.from_bytes(data[80:84], "little")
    open_one = tmp_path / "open.stl"  # without its last triangle
    open_one.write_bytes(data[:80] + (n - 1).to_bytes(4, "little") + data[84:-50])
    r = api.reconstruct_mesh(mesh, tolerance=TARGET, output_dir=out, design_intent=True)
    assert r.status is Status.SUCCESS, [(i.code, i.message) for i in r.issues]
    assert {"outputs/result.step", "outputs/feature_graph.json",
            "outputs/feature_history.json"} <= _files(out)  # fmt: skip
    r = api.reconstruct_mesh(open_one, tolerance=TARGET, output_dir=out)
    assert r.status is Status.FAILED
    assert _files(out) == {"report.json", "report.md"}


@pytest.mark.parametrize("name", ["outputs/result.step", "report.json", "provisional_report.json"])
def test_a_file_that_another_program_has_open_is_replaced(name, done, part_step, part_nodes):
    with (done / name).open("rb"):  # Windows does not let it be deleted
        r = _stopped(part_step, part_nodes.csv_path, done)
        assert set(r.outputs) == {"report", "report_md"}
        assert json.loads((done / "report.json").read_text(encoding="utf-8"))["status"] == "failed"
        if name != "report.json" and (done / name).exists():
            assert (done / name).stat().st_size == 0
        if name != "provisional_report.json":
            assert _morph(part_step, part_nodes.csv_path, done).status is Status.SUCCESS


@pytest.mark.skipif(os.name != "nt", reason="a file is deleted here whatever its own mode")
def test_a_file_that_cannot_be_replaced_stops_the_run_at_its_start(
    done, part_step, part_nodes, mesh
):
    result = done / "outputs" / "result.step"
    result.chmod(stat.S_IREAD)
    try:
        for r in (
            _morph(part_step, part_nodes.csv_path, done),
            _stopped(part_step, part_nodes.csv_path, done),
            api.reconstruct_mesh(mesh, tolerance=TARGET, output_dir=done),
        ):
            assert r.status is Status.FAILED
            (issue,) = r.issues
            assert (issue.code, issue.stage) == ("INPUT.WRITE_FAILED", "start")
            assert "result.step" in issue.message
            assert str(done) not in issue.message
            assert "step" not in r.outputs
    finally:
        result.chmod(stat.S_IWRITE | stat.S_IREAD)


def test_a_benchmark_case_does_not_read_the_report_of_an_earlier_run(tmp_path, monkeypatch):
    """The program may end before it has made its job folder clean."""
    (tmp_path / "step").mkdir()
    (tmp_path / "step" / "7.stp").write_text("part", encoding="utf-8")
    ids, X = np.arange(1, 4), np.eye(3)
    monkeypatch.setattr(mode3_simjeb, "SJ", tmp_path)
    monkeypatch.setattr(mode3_simjeb, "load_nodes", lambda _model, _case: (ids, X, X))
    monkeypatch.setattr(mode3_simjeb, "_cli", lambda args, _: CompletedProcess(args, 2, "", ""))
    case = mode3_simjeb.SJCase("simjeb_7__ver", "7", "ver", "dev")
    job = tmp_path / "cases_simjeb" / case.case_id / "job"
    job.mkdir(parents=True)
    old = {"status": "success", "verdicts": {}, "issues": [], "sections": {}, "tolerance": {}}
    (job / "report.json").write_text(json.dumps(old), encoding="utf-8")
    assert "run_status" not in mode3_simjeb.run_case(case, tmp_path)
