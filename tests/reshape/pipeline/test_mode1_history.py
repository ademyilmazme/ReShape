"""The feature history of a Mode 1 run is an extra: the report is written before it is begun, it
gets the time that the caller leaves, and what happens to it costs the run nothing."""

from __future__ import annotations

import json
import math
import multiprocessing
import time

import pytest
import trimesh

from reshape import api
from reshape.core.context import RunContext
from reshape.core.errors import ResourceExceeded
from reshape.core.tolerance import ToleranceSpec
from reshape.pipeline import Status, run_mode1
from reshape.pipeline import history as H
from reshape.pipeline.job import Job
from reshape.pipeline.worker import Execution, JobSupervisor

TARGET = ToleranceSpec(absolute_mm=0.1)


@pytest.fixture(scope="module")
def mesh(tmp_path_factory):
    path = tmp_path_factory.mktemp("mesh") / "block.stl"
    trimesh.creation.box(extents=(40.0, 30.0, 20.0)).export(path)
    return path


def _read(out):
    return json.loads((out / "report.json").read_text(encoding="utf-8"))


def _job(mesh, out):
    options = api.Mode3Options(semantics="unknown")
    return Job(None, None, TARGET, options, out, mesh_file=mesh, design_intent=True)


def test_the_report_is_there_before_the_features_are_looked_for(mesh, tmp_path, monkeypatch):
    out, seen = tmp_path / "job", {}

    def recognise(step, *_):
        seen.update(_read(out), step=step.is_file())
        raise RuntimeError("the kernel did not like it")

    monkeypatch.setattr(H, "recognise", recognise)
    r = api.reconstruct_mesh(mesh, tolerance=TARGET, design_intent=True, output_dir=out)
    assert seen["step"]
    assert (seen["status"], seen["mode"]) == ("success", "mode1")
    assert seen["verdicts"] == r.report.verdicts
    assert r.status is Status.SUCCESS
    assert "feature_history" not in r.outputs
    (issue,) = [i for i in r.issues if i.code == "RECOGNITION.NO_FEATURE_HISTORY"]
    assert "the kernel did not like it" in issue.message
    said = _read(out)
    assert [i["code"] for i in said["issues"]].count("RECOGNITION.NO_FEATURE_HISTORY") == 1
    assert said["stages"][-1]["name"] == "feature_history"


@pytest.mark.parametrize("left", [None, 25.0, 5.0])
def test_in_a_worker_the_features_get_the_time_that_is_left(left, mesh, tmp_path, monkeypatch):
    given = []

    def apart(*_, timeout_s, cancelled):
        given.append(timeout_s)
        raise H._problem("RESOURCE.TIME_BUDGET", ResourceExceeded, "too late")

    monkeypatch.setattr(H, "recognise_apart", apart)
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: object())
    job = _job(mesh, tmp_path / "job")
    until = None if left is None else time.monotonic() + left
    r = run_mode1(job, RunContext(config=job.options, until=until))
    assert r.status is Status.SUCCESS
    assert [i.message for i in r.issues] == ["no feature history: too late"]
    if left is None:
        assert given == [H.TIMEOUT_S]
    else:
        assert left - 10.0 - 20.0 < given[0] < left - 10.0


def test_without_time_no_process_is_started(mesh, monkeypatch):
    monkeypatch.setattr(H, "_attempt", lambda *_: 1 / 0)
    with pytest.raises(ResourceExceeded):
        H.recognise_apart(mesh, TARGET, None, None, timeout_s=-3.0)


def _in_a_pool(mesh, out):
    r = api.reconstruct_mesh(mesh, tolerance=TARGET, design_intent=True, output_dir=out)
    return r.status.value, sorted(r.outputs), [i.message for i in r.issues]


def _isolated(step):
    return api.parametric_history(step, isolated=True).base


def test_a_process_of_a_pool_has_no_children_and_does_it_itself(mesh, tmp_path):
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        status, outputs, issues = pool.apply(_in_a_pool, (mesh, tmp_path / "job"))
        base = pool.apply(_isolated, (tmp_path / "job/outputs/result.step",))
    assert (status, issues) == ("success", [])
    assert "feature_history" in outputs
    assert base == "extrude"


def test_the_report_of_a_run_that_was_ended_names_its_mode(mesh, tmp_path):
    job = _job(mesh, tmp_path / "job")
    r = JobSupervisor(job, execution=Execution(mode="worker", timeout_s=0.05)).run()
    assert r.status is Status.FAILED
    assert r.report.mode == _read(tmp_path / "job")["mode"] == "mode1"
    assert math.isfinite(r.report.sections["worker"]["elapsed_s"])
