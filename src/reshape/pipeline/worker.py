"""Worker-process execution of a Mode 3 job (architecture 10 sections 1-2; VS4).

Why a process: OpenCascade calls hold the GIL and have no progress indicator (measured, 10
section 1), so a thread can neither cancel nor sample memory during a call. A ``JobSupervisor``
in the caller starts ``worker_main`` in a **spawned** process (one job per process, no pool),
and receives ``Event`` records through a ``multiprocessing.Pipe`` (not a ``Queue``). The
results are written to the job directory (``report.json``, ``outputs/``, ``worker_result.json``);
the pipe carries events only. The supervisor:

- cancels cooperatively first (the process-safe ``CancelToken`` of the worker), and terminates
  the worker after the grace period (status ``CANCELLED``, issue ``CANCELLED.TERMINATED``);
- turns an abnormal exit into ``KERNEL.CRASH`` with the stage and entity of the last heartbeat;
- enforces a wall-time budget (``RESOURCE.TIME_BUDGET``) and a memory budget
  (``RESOURCE.MEMORY_BUDGET``, the working set of the child sampled by the supervisor with
  ``GetProcessMemoryInfo``), terminating the worker in both cases.

BLAS threads are set per worker (``OPENBLAS_NUM_THREADS``, ``MKL_NUM_THREADS``) through the
environment the child is spawned with: one by default. The linear systems of a morph are many and
small, and six threads took as long as one (SimJEB 248 and 459: 23 and 29 s for 22 and 31 s, with
six times the processor time); with other jobs beside it they waited for each other ten times
longer (307 s). One thread also gives the same digits in every run. Fault hooks (``fault`` of the
supervisor, tests only) are inert unless a test passes one explicitly; they fire inside the
worker's cancel checks.
"""

from __future__ import annotations

import ctypes
import json
import logging
import multiprocessing
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from ..core.context import CancelToken, ProgressSink, RunContext
from ..core.errors import ReShapeError
from ..core.issues import DiagnosticsSink, Issue, Severity
from ..core.tolerance import Verdict
from ..validation.summary import ValidationSummary
from ._jobobject import KillOnCloseJob
from .acceptance import accuracy_outcome, result_class
from .job import PROVISIONAL, Job, JobLayout
from .mode1 import run_mode1
from .mode2 import run_mode2
from .mode3 import VALIDATION_STAGES, run_mode3
from .report import RunReport, environment_record
from .resources import process_memory
from .result import RunResult, Status

HEARTBEAT_EVERY_S = 0.25
POLL_S = 0.05
DRAIN_MAX_S = 0.5

# -- events ---------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Started:
    pid: int


@dataclass(frozen=True, slots=True)
class StageStarted:
    stage: str


@dataclass(frozen=True, slots=True)
class Progress:
    stage: str
    fraction: float  # monotone non-decreasing over a job
    message: str = ""


@dataclass(frozen=True, slots=True)
class IssueRaised:
    issue: dict[str, Any]


@dataclass(frozen=True, slots=True)
class Log:
    level: str
    name: str
    message: str


@dataclass(frozen=True, slots=True)
class Heartbeat:
    stage: str
    entity: str = ""


@dataclass(frozen=True, slots=True)
class Finished:
    status: str


Event = Started | StageStarted | Progress | IssueRaised | Log | Heartbeat | Finished


@dataclass(frozen=True, slots=True)
class Execution:
    """Where a library call runs: ``in_process`` (default) or in a ``worker`` process with
    budgets. ``timeout_s`` is the wall-time budget, ``memory_budget_mb`` the working-set budget
    of the worker, ``grace_s`` the time a cancelled worker gets before it is terminated.
    ``validation_timeout_s`` (report 29) separates validation from reconstruction: then
    ``timeout_s`` covers the stages up to the first validation stage and
    ``validation_timeout_s`` the validation stages (accuracy, S1-S6, STEP round trip). A run
    stopped by it keeps its geometry and measured accuracy and is ``INCONCLUSIVE``."""

    mode: str = "in_process"
    timeout_s: float | None = None
    validation_timeout_s: float | None = None
    memory_budget_mb: float | None = None
    grace_s: float = 5.0
    blas_threads: int | None = None

    def __post_init__(self) -> None:
        if self.mode not in ("in_process", "worker"):
            raise ValueError("Execution.mode must be 'in_process' or 'worker'")
        for name in ("timeout_s", "memory_budget_mb", "validation_timeout_s"):
            v = getattr(self, name)
            if v is not None and not (v > 0):
                raise ValueError(f"{name} must be positive")
        if not self.grace_s >= 0:
            raise ValueError("grace_s must be non-negative")
        if self.mode == "in_process" and (self.timeout_s or self.memory_budget_mb
                                          or self.validation_timeout_s):
            raise ValueError("budgets need Execution(mode='worker')")
        if self.blas_threads is not None and self.blas_threads < 1:
            raise ValueError("blas_threads must be >= 1")


# -- worker side ----------------------------------------------------------------------------


class _Emitter:
    """Sends events; a broken pipe (supervisor gone) never raises into the job."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    def __call__(self, event: Event) -> None:
        try:
            self._conn.send(event)
        except OSError, ValueError:
            pass


class _WorkerCancel(CancelToken):
    """Process-safe token that also emits heartbeats and runs the (test-only) fault hook at the
    cancel checks of the stages."""

    def __init__(self, event: Any, emit: _Emitter, fault: dict[str, Any] | None) -> None:
        super().__init__(event)
        self._emit, self._fault = emit, fault
        self.entity, self.entity_stage = "", ""  # last progress message and its stage
        self._last_where, self._last_t = "", 0.0

    def check(self, where: str = "") -> None:
        now = time.monotonic()
        if where != self._last_where or now - self._last_t >= HEARTBEAT_EVERY_S:
            self._last_where, self._last_t = where, now
            self._emit(Heartbeat(where, self.entity if self.entity_stage == where else ""))
        if self._fault is not None and where == self._fault.get("stage"):
            fault, self._fault = self._fault, None  # fires once
            self._run_fault(fault, where)
        super().check(where)

    def _run_fault(self, fault: dict[str, Any], where: str) -> None:
        action = fault["action"]
        if action == "exit":
            os._exit(int(fault.get("code", 3)))
        if action == "alloc":  # touch every page: the working set must really grow
            size = int(fault["mb"] * 2**20)
            self._ballast = bytearray(size)
            self._ballast[::4096] = b"\x01" * len(range(0, size, 4096))
        if action == "block_gil":  # like a long OpenCascade call: no events, GIL held
            _block_holding_gil(float(fault.get("seconds", 60.0)))
            return
        end = time.monotonic() + float(fault.get("seconds", 60.0))
        while time.monotonic() < end:
            time.sleep(0.05)
            if action == "sleep_cancellable":
                CancelToken.check(self, where)


def _block_holding_gil(seconds: float) -> None:
    """Sleep in a foreign call that keeps the GIL (``PyDLL``), as an OpenCascade call does."""
    if os.name == "nt":
        ctypes.PyDLL("kernel32").Sleep(int(seconds * 1000))
    else:
        ctypes.PyDLL(None).usleep(int(seconds * 1e6))


class _Sink:
    """Progress sink: monotone fractions, stage changes and heartbeats."""

    def __init__(self, emit: _Emitter, cancel: _WorkerCancel) -> None:
        self._emit, self._cancel = emit, cancel
        self._stage, self._fraction = "", 0.0

    def report(self, stage: str, fraction: float, message: str = "") -> None:
        if stage != self._stage:
            self._stage = stage
            self._emit(StageStarted(stage))
        self._fraction = max(self._fraction, float(fraction))
        self._cancel.entity, self._cancel.entity_stage = message, stage
        self._emit(Progress(stage, self._fraction, message))
        self._emit(Heartbeat(stage, message))


class _EventDiagnostics(DiagnosticsSink):
    def __init__(self, emit: _Emitter) -> None:
        super().__init__()
        self._emit = emit

    def add(self, issue: Issue) -> Issue:
        super().add(issue)
        self._emit(IssueRaised(issue.to_dict()))
        return issue


class _PipeHandler(logging.Handler):
    def __init__(self, emit: _Emitter) -> None:
        super().__init__(logging.INFO)
        self._emit = emit

    def emit(self, record: logging.LogRecord) -> None:
        message = record.getMessage()
        if record.exc_info:  # the job log is the only place the traceback is kept
            message += "\n" + logging.Formatter().formatException(record.exc_info)
        self._emit(Log(record.levelname, record.name, message))


def _write_result(layout: JobLayout, result: RunResult, seconds: float) -> None:
    payload = {
        "status": result.status.value,
        "outputs": {k: str(v) for k, v in result.outputs.items()},
        "issues": [i.to_dict() for i in result.issues],
        "validation": result.validation.to_dict(),
        "pid": os.getpid(),
        "seconds": seconds,
    }
    layout.worker_result.write_text(json.dumps(payload, default=str, indent=1), encoding="utf-8")


def worker_main(
    conn: Any, job: Job, cancel_event: Any, fault: dict[str, Any] | None = None,
    until: float | None = None,
) -> None:  # fmt: skip
    """Entry point of the spawned process: run the job, write the results to the job directory
    and report ``Finished``. Never raises."""
    emit = _Emitter(conn)
    emit(Started(os.getpid()))
    handler = _PipeHandler(emit)
    logger = logging.getLogger("reshape")
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    layout = job.layout()
    assert layout is not None
    t0 = time.monotonic()
    cancel = _WorkerCancel(cancel_event, emit, fault)
    ctx = RunContext(
        config=job.options,
        cancel=cancel,
        progress=_Sink(emit, cancel),
        diagnostics=_EventDiagnostics(emit),
        seed=job.options.seed,
        until=until,
    )
    try:
        run = {"mode1": run_mode1, "mode2": run_mode2, "mode3": run_mode3}[job.mode]
        result = run(job, ctx)
    except BaseException as exc:  # bug barrier: the supervisor always finds a result file
        message = f"{type(exc).__name__}: {exc}"
        issue = Issue("INTERNAL.UNEXPECTED", Severity.FATAL, "worker", message)
        report = _minimal_report(job, Status.FAILED, (issue,), {"worker": {"error": str(exc)}})
        result = RunResult(Status.FAILED, {}, ValidationSummary(), (issue,), report)
    _write_result(layout.ensure(), result, time.monotonic() - t0)
    emit(Finished(result.status.value))
    logger.removeHandler(handler)
    try:
        conn.close()
    except OSError:
        pass


def _minimal_report(job: Job, status: Status, issues: tuple[Issue, ...], worker: dict) -> RunReport:
    return RunReport(
        status=status.value, mode=job.mode, environment=environment_record(), inputs=(),
        configuration={}, tolerance={}, stages=(), peak_working_set_bytes=0, issues=issues,
        sections={"worker": worker},
    )  # fmt: skip


# -- supervisor side ------------------------------------------------------------------------


@contextmanager
def _blas_environment(threads: int) -> Iterator[None]:
    """The child inherits the environment at spawn time, before NumPy is imported there."""
    names = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    previous = {n: os.environ.get(n) for n in names}
    for n in names:
        os.environ[n] = str(threads)
    try:
        yield
    finally:
        for n, v in previous.items():
            if v is None:
                os.environ.pop(n, None)
            else:
                os.environ[n] = v


class JobSupervisor:
    """Runs one job in a spawned worker process and returns its ``RunResult``.

    ``job.output_dir`` is required (the job directory holds the results and the event log
    ``job.log.jsonl``). After ``run()``, ``stats`` holds ``elapsed_s``, ``exit_code``,
    ``peak_working_set_bytes`` (largest value the supervisor sampled), ``terminated`` (cause or
    None), ``cancel_latency_s`` (request to worker exit) and ``terminate_s`` (time of the
    termination call).
    """

    def __init__(
        self,
        job: Job,
        *,
        execution: Execution | None = None,
        progress: ProgressSink | None = None,
        cancel: CancelToken | None = None,
        on_event: Callable[[Event], None] | None = None,
        fault: dict[str, Any] | None = None,
    ) -> None:
        if job.output_dir is None:
            raise ValueError("a worker job needs an output directory")
        self.job = job
        self.execution = execution or Execution(mode="worker")
        self._progress, self._cancel = progress, cancel
        self._on_event, self._fault = on_event, fault
        self.stats: dict[str, Any] = {}
        self.events: list[Event] = []
        self._job_obj: KillOnCloseJob | None = None
        self._proc_pid = 0

    def _blas_threads(self) -> int:
        return self.execution.blas_threads or 1

    def run(self) -> RunResult:
        try:
            layout = self.job.begin().ensure()  # type: ignore[union-attr]
        except ReShapeError as exc:
            return RunResult.not_started(exc.issue, self.job.mode)
        mp = multiprocessing.get_context("spawn")
        recv, send = mp.Pipe(duplex=False)
        cancel_event = mp.Event()
        t0 = time.monotonic()  # one clock for all processes
        until = None if self.execution.timeout_s is None else t0 + self.execution.timeout_s
        proc = mp.Process(
            target=worker_main, args=(send, self.job, cancel_event, self._fault, until),
            name="reshape-worker",
        )  # fmt: skip
        self._job_obj = KillOnCloseJob()  # the worker dies with this process, however it dies
        with _blas_environment(self._blas_threads()):
            proc.start()
        self._job_obj.assign(proc.pid)  # type: ignore[union-attr]
        self._proc_pid = proc.pid
        send.close()
        st: dict[str, Any] = {
            "stage": "", "entity": "", "finished": None, "finished_t": None, "eof": False,
            "peak": 0, "cancel_t": None, "cause": None, "exit_t": None, "terminate_s": None,
            "val_t0": None,
        }  # fmt: skip
        with layout.log.open("w", encoding="utf-8") as log:
            try:
                while True:
                    self._drain(recv, st, log, t0)
                    now = time.monotonic()
                    if not proc.is_alive():
                        self._drain(recv, st, log, t0)
                        break
                    self._enforce(proc, cancel_event, st, now, t0)
                    if st["cause"] is not None and not proc.is_alive():
                        break
                    if st["eof"]:
                        time.sleep(POLL_S)
            finally:
                if proc.is_alive():
                    self._terminate(proc, st)
                recv.close()
                if self._job_obj is not None:
                    self._job_obj.close()
        elapsed = time.monotonic() - t0
        self.stats.update(
            elapsed_s=elapsed, exit_code=proc.exitcode, peak_working_set_bytes=st["peak"],
            terminated=None if st["cause"] is None else st["cause"].code,
            terminate_s=st["terminate_s"],
            cancel_latency_s=None if st["cancel_t"] is None else time.monotonic() - st["cancel_t"],
        )  # fmt: skip
        return self._result(layout, proc.exitcode, st)

    def _drain(self, recv: Any, st: dict[str, Any], log: Any, t0: float) -> None:
        deadline = time.monotonic() + DRAIN_MAX_S  # a chatty worker must not starve _enforce
        try:
            while not st["eof"] and time.monotonic() < deadline and recv.poll(POLL_S):
                event = recv.recv()
                self.events.append(event)
                record = {"t": round(time.monotonic() - t0, 3), "type": type(event).__name__}
                log.write(json.dumps({**record, **asdict(event)}) + "\n")
                log.flush()
                if isinstance(event, Started):
                    if event.pid != self._proc_pid and self._job_obj is not None:
                        self._job_obj.assign(event.pid)  # interpreter behind a launcher stub
                if (isinstance(event, (Heartbeat, StageStarted, Progress))
                        and event.stage in VALIDATION_STAGES and st["val_t0"] is None):
                    st["val_t0"] = time.monotonic()  # reconstruction ends, validation begins
                if isinstance(event, Heartbeat):
                    st["stage"], st["entity"] = event.stage, event.entity
                elif isinstance(event, Progress) and self._progress is not None:
                    try:
                        self._progress.report(event.stage, event.fraction, event.message)
                    except Exception:  # a caller's sink never breaks the supervisor
                        logging.getLogger("reshape.pipeline.worker").exception("progress sink")
                elif isinstance(event, Finished):
                    st["finished"], st["finished_t"] = event, time.monotonic()
                if self._on_event is not None:
                    self._on_event(event)
        except EOFError, OSError:
            st["eof"] = True

    def _enforce(
        self, proc: Any, cancel_event: Any, st: dict[str, Any], now: float, t0: float
    ) -> None:
        ex = self.execution
        if st["finished"] is not None:  # normal end: the interpreter should exit soon
            if now - st["finished_t"] > max(ex.grace_s, 1.0):
                self._terminate(proc, st)
            return
        mem = process_memory(proc.pid)
        st["peak"] = max(st["peak"], mem["peak"], mem["current"])
        if ex.memory_budget_mb is not None and mem["current"] > ex.memory_budget_mb * 2**20:
            st["cause"] = Issue(
                "RESOURCE.MEMORY_BUDGET", Severity.FATAL, st["stage"],
                f"working set {mem['current'] / 2**20:.0f} MiB exceeds the budget of "
                f"{ex.memory_budget_mb:.0f} MiB (stage {st['stage']!r}, {st['entity']!r})",
                measured=mem["current"] / 2**20, limit=float(ex.memory_budget_mb), unit="MiB",
            )  # fmt: skip
            self._terminate(proc, st)
            return
        if ex.validation_timeout_s is not None and st["val_t0"] is not None:
            if now - st["val_t0"] > ex.validation_timeout_s:
                st["cause"] = Issue(
                    "RESOURCE.VALIDATION_BUDGET", Severity.ERROR, st["stage"],
                    f"validation exceeds its budget of {ex.validation_timeout_s:g} s (stage "
                    f"{st['stage']!r}); the result is kept unverified",
                    measured=now - st["val_t0"], limit=float(ex.validation_timeout_s), unit="s",
                )  # fmt: skip
                self._terminate(proc, st)
                return
        elif ex.timeout_s is not None and now - t0 > ex.timeout_s:
            st["cause"] = Issue(
                "RESOURCE.TIME_BUDGET", Severity.FATAL, st["stage"],
                f"wall time exceeds the budget of {ex.timeout_s:g} s "
                f"(stage {st['stage']!r}, {st['entity']!r})",
                measured=now - t0, limit=float(ex.timeout_s), unit="s",
            )  # fmt: skip
            self._terminate(proc, st)
            return
        if st["cancel_t"] is None and self._cancel is not None and self._cancel.is_set():
            cancel_event.set()
            st["cancel_t"] = now
        if st["cancel_t"] is not None and now - st["cancel_t"] > ex.grace_s:
            st["cause"] = Issue(
                "CANCELLED.TERMINATED", Severity.FATAL, st["stage"],
                f"no stop within the grace period of {ex.grace_s:g} s; worker terminated "
                f"(stage {st['stage']!r}, {st['entity']!r})",
            )  # fmt: skip
            self._terminate(proc, st)

    @staticmethod
    def _terminate(proc: Any, st: dict[str, Any]) -> None:
        t = time.monotonic()
        proc.terminate()
        proc.join(5.0)
        if proc.is_alive():  # pragma: no cover - TerminateProcess is final on Windows
            proc.kill()
            proc.join(5.0)
        st["terminate_s"] = time.monotonic() - t

    def _result(self, layout: JobLayout, exit_code: int | None, st: dict[str, Any]) -> RunResult:
        cause: Issue | None = st["cause"]
        if cause is None and st["finished"] is not None and layout.worker_result.exists():
            return self._from_files(layout)
        if cause is not None and cause.code == "RESOURCE.VALIDATION_BUDGET":
            stopped = self._unverified(layout, cause, st)
            if stopped is not None:
                return stopped
        if cause is None:
            cause = Issue(
                "KERNEL.CRASH", Severity.FATAL, st["stage"],
                f"worker exited abnormally (exit code {exit_code}) during stage "
                f"{st['stage']!r}, entity {st['entity']!r}",
                entities=(st["entity"],) if st["entity"] else (),
            )  # fmt: skip
        status = Status.CANCELLED if cause.code == "CANCELLED.TERMINATED" else Status.FAILED
        worker = {"exit_code": exit_code, "last_heartbeat": {"stage": st["stage"],
                  "entity": st["entity"]}, "terminated_by_supervisor": st["cause"] is not None,
                  "elapsed_s": self.stats.get("elapsed_s")}  # fmt: skip
        report = _minimal_report(self.job, status, (cause,), worker)
        report = replace(report, peak_working_set_bytes=st["peak"])
        if layout.report_json not in self.job.written():  # a report of the killed run
            layout.report_json.write_text(report.to_json(), encoding="utf-8")
            layout.report_md.write_text(report.to_markdown(), encoding="utf-8")
        outputs = {p.name: p for p in self.job.written() if p.parent == layout.outputs}
        outputs.update({"report": layout.report_json, "report_md": layout.report_md})
        return RunResult(status, outputs, ValidationSummary(), (cause,), report)

    def _unverified(self, layout: JobLayout, cause: Issue, st: dict[str, Any]) -> RunResult | None:
        """The result of a run stopped by the validation budget: the provisional report (the
        accuracy and whatever checks completed), the remaining checks ``not_evaluated``, status
        ``INCONCLUSIVE`` (``FAILED`` when the accuracy or a check is known to fail); the geometry
        stays as ``unverified_result.brep``."""
        prov = layout.root / PROVISIONAL
        if prov not in self.job.written():
            return None
        report = RunReport.from_dict(json.loads(prov.read_text(encoding="utf-8")))
        verdicts = dict(report.verdicts)
        accuracy = "undecided"
        if "accuracy_target" in verdicts:
            share = report.sections.get("deviation", {}).get("share_of_nodes_above_target")
            accuracy = accuracy_outcome(Verdict(verdicts["accuracy_target"]), share)
        checks = ("strict_predicate", "S1", "S2", "S3", "S4", "S5", "S6", "step_roundtrip")
        for key in ("accuracy_target", *checks, "shared_boundary"):
            verdicts.setdefault(key, "not_evaluated")
        verdicts["result_class"] = result_class(verdicts, accuracy)
        failed = "fail" in (accuracy, *(verdicts[k] for k in checks))
        status = Status.FAILED if failed else Status.INCONCLUSIVE
        sections = {**report.sections,
                    "verification": {"completed": False, "stopped_in_stage": st["stage"],
                                     "validation_budget_s": self.execution.validation_timeout_s},
                    "worker": {"terminated_by_supervisor": True,
                               "elapsed_s": self.stats.get("elapsed_s")}}  # fmt: skip
        report = replace(report, status=status.value, verdicts=verdicts,
                         issues=(*report.issues, cause), sections=sections,
                         peak_working_set_bytes=max(report.peak_working_set_bytes, st["peak"]))
        prov.unlink(missing_ok=True)
        layout.report_json.write_text(report.to_json(), encoding="utf-8")
        layout.report_md.write_text(report.to_markdown(), encoding="utf-8")
        outputs = {p.name: p for p in self.job.written() if p.parent == layout.outputs}
        outputs.update({"report": layout.report_json, "report_md": layout.report_md})
        return RunResult(status, outputs, ValidationSummary(verdicts, {}),
                         (cause,), report)  # fmt: skip

    @staticmethod
    def _from_files(layout: JobLayout) -> RunResult:
        data = json.loads(layout.worker_result.read_text(encoding="utf-8"))
        report = RunReport.from_dict(json.loads(layout.report_json.read_text(encoding="utf-8")))
        val = data.get("validation", {})
        return RunResult(
            status=Status(data["status"]),
            outputs={k: Path(v) for k, v in data["outputs"].items()},
            validation=ValidationSummary(val.get("verdicts", {}), val.get("details", {})),
            issues=tuple(Issue.from_dict(i) for i in data["issues"]),
            report=report,
        )


def run_in_worker(
    job: Job,
    execution: Execution,
    *,
    progress: ProgressSink | None = None,
    cancel: CancelToken | None = None,
) -> RunResult:
    """Run ``job`` in a worker process under the budgets of ``execution``."""
    return JobSupervisor(job, execution=execution, progress=progress, cancel=cancel).run()


__all__ = [
    "Event",
    "Execution",
    "Finished",
    "Heartbeat",
    "IssueRaised",
    "JobSupervisor",
    "Log",
    "Progress",
    "StageStarted",
    "Started",
    "run_in_worker",
    "worker_main",
]
