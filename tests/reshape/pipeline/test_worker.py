# ruff: noqa: PT018, PT011
"""The worker-process runner (VS4): events, cancellation, termination, crash, budgets.

Fault hooks (``fault=`` of ``JobSupervisor``) are explicit test inputs; without them nothing in
the worker can sleep, exit or allocate. Every test that starts a worker pays a process spawn.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from pathlib import Path

import pytest

from reshape.core.config import Mode3Options
from reshape.core.context import CancelToken
from reshape.core.issues import Issue, Severity
from reshape.core.tolerance import ToleranceSpec
from reshape.pipeline import Execution, Job, JobSupervisor, RunReport, Status
from reshape.pipeline.job import JobLayout
from reshape.pipeline.mode3 import PROVISIONAL
from reshape.pipeline.resources import process_memory
from reshape.pipeline.worker import (
    Finished,
    Heartbeat,
    Progress,
    StageStarted,
    Started,
    _blas_environment,
    _minimal_report,
)

OPTS = Mode3Options(semantics="forward", direction="cold_to_hot")


def _job(step, nodes, out) -> Job:
    return Job(step, nodes, ToleranceSpec.tier("engineering"), OPTS, out)


def _supervise(job, *, fault=None, cancel=None, on_event=None, **execution):
    execution.setdefault("grace_s", 2.0)
    sup = JobSupervisor(
        job, execution=Execution(mode="worker", **execution), fault=fault, cancel=cancel,
        on_event=on_event,
    )  # fmt: skip
    return sup, sup.run()


@pytest.mark.slow
def test_a_full_job_streams_events_with_monotone_progress_and_writes_to_the_job_dir(
    part_step, part_bent, tmp_path
):
    seen: list[tuple[str, float]] = []

    class Sink:
        def report(self, stage, fraction, message=""):
            seen.append((stage, fraction))

    out = tmp_path / "job"
    sup = JobSupervisor(
        _job(part_step, part_bent.csv_path, out), execution=Execution(mode="worker"),
        progress=Sink(),
    )  # fmt: skip
    r = sup.run()
    assert r.status in (Status.SUCCESS, Status.INCONCLUSIVE), [
        (i.code, i.message) for i in r.issues
    ]
    ev = sup.events
    assert isinstance(ev[0], Started) and isinstance(ev[-1], Finished)
    assert ev[-1].status == r.status.value
    fractions = [e.fraction for e in ev if isinstance(e, Progress)]
    assert len(fractions) > 5 and fractions == sorted(fractions) and fractions[-1] == 1.0
    assert [f for _, f in seen] == fractions  # the caller's sink got the same sequence
    stages = [e.stage for e in ev if isinstance(e, StageStarted)]
    assert stages[:3] == ["import", "characterise", "read_nodes"] and "morph" in stages
    assert any(isinstance(e, Heartbeat) and e.stage == "morph" for e in ev)
    # results come from the job directory, not the pipe
    assert (out / "worker_result.json").is_file() and (out / "report.json").is_file()
    assert (out / "job.log.jsonl").read_text(encoding="utf-8").count("\n") >= len(ev)
    assert r.outputs["report"] == out / "report.json" and r.report.status == r.status.value
    assert r.validation.verdicts and sup.stats["terminated"] is None
    assert sup.stats["peak_working_set_bytes"] > 50 * 2**20 and sup.stats["exit_code"] == 0


def test_cooperative_cancel_ends_cancelled_and_keeps_partial_artefacts(
    part_step, part_nodes, tmp_path
):
    token = CancelToken()
    t = {}

    def on_event(e):
        if isinstance(e, Heartbeat) and e.stage == "validate_nodes" and not token.is_set():
            t["cancel"] = time.monotonic()
            token.set()

    out = tmp_path / "job"
    fault = {"stage": "validate_nodes", "action": "sleep_cancellable", "seconds": 60}
    sup, r = _supervise(_job(part_step, part_nodes.csv_path, out), fault=fault, cancel=token,
                        on_event=on_event, grace_s=10.0)  # fmt: skip
    latency = time.monotonic() - t["cancel"]
    assert r.status is Status.CANCELLED
    assert [i.code for i in r.issues] == ["CANCELLED.REQUESTED"]
    assert sup.stats["terminated"] is None and sup.stats["exit_code"] == 0
    assert latency < 5.0
    # the partial report of the stages that ran is on disk
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["status"] == "cancelled"
    assert [s["name"] for s in rep["stages"]][:3] == ["import", "characterise", "read_nodes"]


def test_a_hung_worker_is_terminated_after_the_grace_period(part_step, part_nodes, tmp_path):
    token = CancelToken()
    t = {}

    def on_event(e):
        if isinstance(e, Heartbeat) and e.stage == "validate_nodes" and not token.is_set():
            t["cancel"] = time.monotonic()
            token.set()

    fault = {"stage": "validate_nodes", "action": "sleep", "seconds": 120}  # ignores cancel
    sup, r = _supervise(_job(part_step, part_nodes.csv_path, tmp_path / "job"), fault=fault,
                        cancel=token, on_event=on_event, grace_s=1.5)  # fmt: skip
    waited = time.monotonic() - t["cancel"]
    assert r.status is Status.CANCELLED
    assert [i.code for i in r.issues] == ["CANCELLED.TERMINATED"]
    assert sup.stats["terminated"] == "CANCELLED.TERMINATED"
    assert 1.5 <= waited < 1.5 + 3.0  # within the grace period plus the termination
    assert sup.stats["terminate_s"] < 3.0
    assert r.report.sections["worker"]["last_heartbeat"]["stage"] == "validate_nodes"
    assert (tmp_path / "job" / "report.json").is_file()  # partial report written by the supervisor


def test_an_abnormal_exit_is_a_kernel_crash_with_the_last_heartbeat(
    part_step, part_nodes, tmp_path
):
    fault = {"stage": "validate_nodes", "action": "exit", "code": 3}
    sup, r = _supervise(_job(part_step, part_nodes.csv_path, tmp_path / "job"), fault=fault)
    assert r.status is Status.FAILED
    (issue,) = r.issues
    assert issue.code == "KERNEL.CRASH" and issue.severity is Severity.FATAL
    assert issue.stage == "validate_nodes" and "exit code 3" in issue.message
    assert sup.stats["exit_code"] == 3 and sup.stats["terminated"] is None
    assert RunReport.from_dict(json.loads((tmp_path / "job" / "report.json").read_text()))


@pytest.mark.slow
def test_the_wall_time_budget_terminates_the_worker(part_step, part_nodes, tmp_path):
    fault = {"stage": "validate_nodes", "action": "sleep", "seconds": 120}
    t0 = time.monotonic()
    sup, r = _supervise(_job(part_step, part_nodes.csv_path, tmp_path / "job"), fault=fault,
                        timeout_s=6.0)  # fmt: skip
    assert r.status is Status.FAILED
    (issue,) = r.issues
    assert issue.code == "RESOURCE.TIME_BUDGET" and issue.stage == "validate_nodes"
    assert issue.limit == 6.0 and issue.measured >= 6.0
    assert time.monotonic() - t0 < 6.0 + 15.0 and sup.stats["terminated"] == issue.code


def test_the_memory_budget_terminates_the_worker(part_step, part_nodes, tmp_path):
    fault = {"stage": "validate_nodes", "action": "alloc", "mb": 700, "seconds": 120}
    sup, r = _supervise(_job(part_step, part_nodes.csv_path, tmp_path / "job"), fault=fault,
                        memory_budget_mb=500.0, timeout_s=120.0)  # fmt: skip
    assert r.status is Status.FAILED
    (issue,) = r.issues
    assert issue.code == "RESOURCE.MEMORY_BUDGET" and issue.unit == "MiB"
    assert issue.measured > 500.0 and sup.stats["peak_working_set_bytes"] > 500 * 2**20


@pytest.mark.slow
def test_cli_worker_end_to_end(part_step, part_nodes, tmp_path, capsys):
    from reshape import cli

    out = tmp_path / "job"
    code = cli.main([
        "morph", "--reference", str(part_step), "--nodes", str(part_nodes.csv_path),
        "--tier", "engineering", "--semantics", "forward", "--direction", "cold_to_hot",
        "--out", str(out), "--worker", "--timeout-s", "300", "--memory-budget-mb", "4000",
    ])  # fmt: skip
    cap = capsys.readouterr()
    assert code in (0, 3), cap.out
    assert "status:" in cap.out and "report:" in cap.out
    assert "%]" in cap.err and "import" in cap.err  # progress lines on stderr
    assert (out / "report.json").is_file() and (out / "worker_result.json").is_file()


def test_cli_budgets_need_the_worker_flag(part_step, part_nodes, tmp_path, capsys):
    from reshape import cli

    code = cli.main([
        "morph", "--reference", str(part_step), "--nodes", str(part_nodes.csv_path),
        "--tier", "engineering", "--semantics", "forward", "--out", str(tmp_path / "j"),
        "--timeout-s", "10",
    ])  # fmt: skip
    assert code == cli.EXIT_USAGE and "--worker" in capsys.readouterr().err


def test_api_worker_mode_cancels_before_start_and_creates_a_job_directory(part_step, part_nodes):
    import reshape.api as api

    token = CancelToken()
    token.set()
    r = api.morph_cad(part_step, part_nodes.csv_path, tolerance="engineering",
                      semantics="forward", cancel=token,
                      execution=api.Execution(mode="worker", grace_s=20.0))  # fmt: skip
    assert r.status is Status.CANCELLED
    assert r.outputs["report"].is_file() and r.outputs["report"].parent.name.startswith(
        "reshape_job_"
    )


def test_execution_validates_its_arguments():
    assert Execution().mode == "in_process"
    for bad in ({"mode": "fork"}, {"mode": "worker", "timeout_s": 0},
                {"mode": "worker", "memory_budget_mb": -1}, {"mode": "worker", "grace_s": -1},
                {"timeout_s": 5}, {"mode": "worker", "blas_threads": 0}):  # fmt: skip
        with pytest.raises(ValueError):
            Execution(**bad)


def test_a_worker_job_needs_an_output_directory(part_step, part_nodes):
    with pytest.raises(ValueError):
        JobSupervisor(_job(part_step, part_nodes.csv_path, None))


def test_blas_threads_are_set_for_the_spawn_and_restored(monkeypatch):
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "7")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    with _blas_environment(2):
        assert os.environ["OPENBLAS_NUM_THREADS"] == "2" == os.environ["MKL_NUM_THREADS"]
    assert os.environ["OPENBLAS_NUM_THREADS"] == "7" and "MKL_NUM_THREADS" not in os.environ


def test_process_memory_of_a_pid():
    own = process_memory(os.getpid())
    assert own["current"] > 10 * 2**20 and own["peak"] >= own["current"] * 0.5
    assert process_memory(2**22 + 1) == {"current": 0, "peak": 0}  # no such process


@pytest.mark.parametrize(("known", "share", "status", "what"), [
    ({"accuracy_target": "pass"}, 0.0, Status.INCONCLUSIVE, "unverified"),
    ({"accuracy_target": "fail"}, 0.03, Status.INCONCLUSIVE, "unverified"),  # local deviations
    ({"accuracy_target": "fail"}, 0.4, Status.FAILED, "accuracy_above_target"),
    ({"accuracy_target": "pass", "S4": "fail"}, 0.0, Status.FAILED, "self_intersection"),
    ({}, None, Status.INCONCLUSIVE, "unverified"),
])  # fmt: skip
def test_a_validation_that_is_stopped_says_what_is_known(known, share, status, what, tmp_path):
    """Its accuracy of 0.17 mm at a target of 0.10 was reported as nothing but unverified."""
    layout = JobLayout(tmp_path).ensure()
    provisional = replace(_minimal_report(Status.INCONCLUSIVE, (), {}), verdicts=known,
                          sections={"deviation": {"share_of_nodes_above_target": share}})
    (layout.root / PROVISIONAL).write_text(provisional.to_json(), encoding="utf-8")
    sup = JobSupervisor(_job(Path("x.step"), Path("x.csv"), tmp_path),
                        execution=Execution(mode="worker"))  # fmt: skip
    cause = Issue("RESOURCE.VALIDATION_BUDGET", Severity.ERROR, "roundtrip", "stopped")
    r = sup._unverified(layout, cause, {"stage": "roundtrip", "entity": None, "peak": 0})
    assert (r.status, r.report.verdicts["result_class"]) == (status, what)
    assert r.report.verdicts["step_roundtrip"] == "not_evaluated"
    assert r.report.verdicts["shared_boundary"] == "not_evaluated"
    assert r.report.verdicts["accuracy_target"] == known.get("accuracy_target", "not_evaluated")
    assert json.loads(layout.report_json.read_text(encoding="utf-8"))["status"] == status.value


def test_issue_and_report_round_trip_through_json():
    issue = Issue("KERNEL.CRASH", Severity.FATAL, "morph", "x", entities=("ref:F1",),
                  measured=1.5, limit=2.0, unit="s")  # fmt: skip
    assert Issue.from_dict(json.loads(json.dumps(issue.to_dict()))) == issue


def test_the_wall_time_budget_ends_a_worker_that_is_silent_and_holds_the_gil(
    part_step, part_nodes, tmp_path
):
    """P5.1a: a long kernel call sends no event and holds the GIL; the budget still fires."""
    fault = {"stage": "validate_nodes", "action": "block_gil", "seconds": 120}
    t0 = time.monotonic()
    sup, r = _supervise(_job(part_step, part_nodes.csv_path, tmp_path / "job"), fault=fault,
                        timeout_s=3.0, grace_s=1.0)  # fmt: skip
    (issue,) = r.issues
    assert issue.code == "RESOURCE.TIME_BUDGET" and issue.stage == "validate_nodes"
    assert 3.0 <= issue.measured < 3.0 + 1.0
    assert time.monotonic() - t0 < 3.0 + 1.0 + 6.0  # budget + grace + a few seconds
    assert sup.stats["terminated"] == issue.code and sup.stats["terminate_s"] < 5.0


@pytest.mark.slow
@pytest.mark.parametrize("field", ["part_bent", "part_nodes"], ids=["bent", "similarity"])
def test_the_validation_budget_keeps_geometry_and_accuracy_and_ends_inconclusive(
    field, part_step, request, tmp_path
):
    """Report 29: with a separate validation budget, a run stopped in validation keeps its
    measured accuracy and its unverified geometry and is INCONCLUSIVE, never a success; the
    checks it did not reach are ``not_evaluated``. A similarity takes the path of its own."""
    nodes = request.getfixturevalue(field).csv_path
    fault = {"stage": "strict_validation", "action": "sleep", "seconds": 600}
    out = tmp_path / "job"
    sup, r = _supervise(_job(part_step, nodes, out), fault=fault, timeout_s=600.0,
                        validation_timeout_s=5.0)  # fmt: skip
    assert r.status is Status.INCONCLUSIVE
    assert [i.code for i in r.issues] == ["RESOURCE.VALIDATION_BUDGET"]
    assert sup.stats["terminated"] == "RESOURCE.VALIDATION_BUDGET"
    assert (out / "outputs" / "unverified_result.brep").is_file()
    assert not (out / "outputs" / "result.step").exists()
    v = r.report.verdicts
    assert v["accuracy_target"] == "pass" and v["S4"] == "not_evaluated"
    assert v["strict_predicate"] == "not_evaluated" and v["step_roundtrip"] == "not_evaluated"
    sec = r.report.sections
    assert sec["verification"]["completed"] is False and "combined_max_error" in sec["deviation"]
    assert sec["runtime"]["reconstruction_s"] > 0
    doc = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert doc["status"] == "inconclusive" and not (out / "provisional_report.json").exists()


_SUPERVISOR_SCRIPT = """
import sys
from pathlib import Path
from reshape.core.config import Mode3Options
from reshape.core.tolerance import ToleranceSpec
from reshape.pipeline import Execution, Job, JobSupervisor
from reshape.pipeline.worker import Started

if __name__ == "__main__":
    step, nodes, out, pidfile = sys.argv[1:5]
    opts = Mode3Options(semantics="forward", direction="cold_to_hot")
    job = Job(Path(step), Path(nodes), ToleranceSpec.tier("engineering"), opts, Path(out))
    fault = {"stage": "validate_nodes", "action": "block_gil", "seconds": 300}

    def on_event(e):
        if isinstance(e, Started):
            Path(pidfile).write_text(str(e.pid))

    JobSupervisor(job, execution=Execution(mode="worker", timeout_s=300.0), fault=fault,
                  on_event=on_event).run()
"""


@pytest.mark.skipif(os.name != "nt", reason="Job Objects are Windows-only")
def test_a_worker_dies_with_a_supervisor_that_is_killed_hard(part_step, part_nodes, tmp_path):
    import subprocess
    import sys

    script, pidfile = tmp_path / "supervisor.py", tmp_path / "worker.pid"
    script.write_text(_SUPERVISOR_SCRIPT, encoding="utf-8")
    args = [sys.executable, str(script), str(part_step), str(part_nodes.csv_path),
            str(tmp_path / "job"), str(pidfile)]  # fmt: skip
    import reshape

    src = str(Path(reshape.__file__).parents[1])
    env = {**os.environ, "PYTHONPATH": src}
    sup = subprocess.Popen(args, env=env)
    pid = 0
    try:
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline and not pid and sup.poll() is None:
            if pidfile.is_file() and pidfile.read_text().strip():
                pid = int(pidfile.read_text())
            time.sleep(0.1)
        assert pid and process_memory(pid)["current"] > 0  # the worker is running
        time.sleep(1.0)
        sup.kill()  # hard: no cleanup code of the supervisor runs
        sup.wait(10.0)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline and process_memory(pid)["current"] > 0:
            time.sleep(0.1)
        assert process_memory(pid)["current"] == 0, "orphaned worker"
    finally:
        if sup.poll() is None:
            sup.kill()
        if pid and process_memory(pid)["current"] > 0:  # pragma: no cover - cleanup on failure
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True)


def test_job_log_keeps_the_traceback_of_an_unexpected_exception():
    import logging

    from reshape.pipeline.worker import _PipeHandler

    events = []
    log = logging.getLogger("reshape.test.worker_traceback")
    handler = _PipeHandler(events.append)
    log.addHandler(handler)
    try:
        try:
            format(None, ".3g")
        except TypeError:
            log.exception("unexpected exception")
    finally:
        log.removeHandler(handler)
    (event,) = events
    assert event.message.startswith("unexpected exception\nTraceback")
    assert "TypeError" in event.message
