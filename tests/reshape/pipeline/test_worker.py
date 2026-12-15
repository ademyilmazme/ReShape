# ruff: noqa: PT018, PT011
"""The worker-process runner (VS4): events, cancellation, termination, crash, budgets.

Fault hooks (``fault=`` of ``JobSupervisor``) are explicit test inputs; without them nothing in
the worker can sleep, exit or allocate. Every test that starts a worker pays a process spawn.
"""

from __future__ import annotations

import json
import os
import time

import pytest

from reshape.core.config import Mode3Options
from reshape.core.context import CancelToken
from reshape.core.issues import Issue, Severity
from reshape.core.tolerance import ToleranceSpec
from reshape.pipeline import Execution, Job, JobSupervisor, RunReport, Status
from reshape.pipeline.resources import process_memory
from reshape.pipeline.worker import (
    Finished,
    Heartbeat,
    Progress,
    StageStarted,
    Started,
    _blas_environment,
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


def test_issue_and_report_round_trip_through_json():
    issue = Issue("KERNEL.CRASH", Severity.FATAL, "morph", "x", entities=("ref:F1",),
                  measured=1.5, limit=2.0, unit="s")  # fmt: skip
    assert Issue.from_dict(json.loads(json.dumps(issue.to_dict()))) == issue
