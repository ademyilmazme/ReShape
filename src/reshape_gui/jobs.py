# ruff: noqa: E501
"""Running a job off the GUI thread. The worker process does the work; a ``QThread`` waits for
it, so the event loop stays free. Results and progress reach the GUI only through signals."""

from __future__ import annotations

import multiprocessing
import time
from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QThread, Signal

from reshape.api import CancelToken, Execution, morph_cad, morph_to_mesh, reconstruct_mesh

from .workers import field_main, nx_command, run_command


@dataclass(frozen=True, slots=True)
class JobRequest:
    """Everything one run needs. ``mode`` is 3 (nodal file), 2 (reference + deformed STL) or
    1 (closed STL only; ``reference`` is empty)."""

    mode: int
    reference: str
    data_file: str  # nodal CSV/TXT (mode 3) or STL (mode 2)
    tier: str
    output_dir: str | None = None
    semantics: str = "forward"
    direction: str = "unspecified"
    register: bool = False
    design_intent: bool = False
    timeout_s: float | None = None
    grace_s: float = 5.0


class _SignalProgress:
    """``ProgressSink`` that forwards to a Qt signal (queued across threads)."""

    def __init__(self, signal: Any) -> None:
        self._signal = signal

    def report(self, stage: str, fraction: float, message: str = "") -> None:
        try:
            self._signal.emit(stage, float(fraction), message)
        except Exception:  # noqa: BLE001 - a sink must never raise
            return


class JobThread(QThread):
    """Runs one ``JobRequest`` through the public API in a worker process.

    Signals: ``progress(stage, fraction, message)``; ``done(result)`` with the ``RunResult``;
    ``failed(message)`` if the call itself raised (argument misuse).
    """

    progress = Signal(str, float, str)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, request: JobRequest, parent: Any = None) -> None:
        super().__init__(parent)
        self.request = request
        self.cancel_token = CancelToken()

    def cancel(self) -> None:
        self.cancel_token.set()

    def run(self) -> None:
        r = self.request
        common: dict[str, Any] = {
            "tolerance": r.tier,
            "output_dir": r.output_dir or None,
            "cancel": self.cancel_token,
            "progress": _SignalProgress(self.progress),
            "execution": Execution(mode="worker", timeout_s=r.timeout_s, grace_s=r.grace_s),
        }
        try:
            if r.mode == 1:
                result = reconstruct_mesh(r.data_file, design_intent=r.design_intent, **common)
            elif r.mode == 3:
                result = morph_cad(
                    r.reference, r.data_file, semantics=r.semantics, direction=r.direction, **common
                )
            else:
                result = morph_to_mesh(r.reference, r.data_file, register=r.register, **common)
        except Exception as exc:  # noqa: BLE001 - reported to the user, never lost
            self.failed.emit(f"{type(exc).__name__}: {exc}")
            return
        self.done.emit(result)


FIELD_TIMEOUT_S = 300.0
NX_TIMEOUT_S = 900.0


class FieldThread(QThread):
    """Computes ``reshape.api.deviation_field`` in a spawned worker process, so the GUI process
    (and its GIL) is never held by the OpenCascade tessellation. A hard timeout and ``cancel``
    terminate the worker; the process is always reaped, whatever happens.

    Signals: ``done(DeviationField)``; ``failed(message)`` (error, timeout or cancel).
    """

    done = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        result_step: str,
        *,
        target_mesh: str | None = None,
        nodal_file: str | None = None,
        timeout_s: float = FIELD_TIMEOUT_S,
        parent: Any = None,
    ) -> None:
        super().__init__(parent)
        self._params = {
            "result_step": result_step,
            "target_mesh": target_mesh,
            "nodal_file": nodal_file,
        }
        self._timeout_s = timeout_s
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        ctx = multiprocessing.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=field_main, args=(child_conn, self._params), daemon=True)
        message = ""
        payload: Any = None
        try:
            proc.start()
            child_conn.close()
            deadline = time.monotonic() + self._timeout_s
            while True:
                if parent_conn.poll(0.05):
                    kind, payload = parent_conn.recv()
                    message = "" if kind == "ok" else str(payload)
                    break
                if self._cancelled:
                    message = "cancelled"
                    break
                if time.monotonic() > deadline:
                    message = f"timed out after {self._timeout_s:g} s"
                    break
                if not proc.is_alive() and not parent_conn.poll(0.2):
                    message = f"worker exited with code {proc.exitcode}"
                    break
        except (EOFError, OSError) as exc:
            message = f"{type(exc).__name__}: {exc}"
        finally:
            _reap(proc)
            parent_conn.close()
        if message:
            self.failed.emit(message)
        else:
            self.done.emit(payload)


def _reap(proc: Any) -> None:
    """Make sure a process we started is gone: join, terminate, kill."""
    try:
        proc.join(0.5)
        if proc.is_alive():
            proc.terminate()
            proc.join(3.0)
        if proc.is_alive():
            proc.kill()
            proc.join(3.0)
        proc.close()
    except ValueError, OSError:
        pass


class NxExportThread(QThread):
    """Runs ``python -m reshape_adapters nx --step ... --out ...`` in a subprocess with a hard
    timeout. Signals: ``finished_export(ok, message)``."""

    finished_export = Signal(bool, str)

    def __init__(
        self, step: str, out: str, timeout_s: float = NX_TIMEOUT_S, parent: Any = None
    ) -> None:
        super().__init__(parent)
        self._step, self._out, self._timeout_s = step, out, timeout_s
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            code, text = run_command(
                nx_command(self._step, self._out), self._timeout_s, lambda: self._cancelled
            )
        except OSError as exc:
            self.finished_export.emit(False, f"cannot start the NX export: {exc}")
            return
        tail = "\n".join(text.strip().splitlines()[-12:])
        self.finished_export.emit(
            code == 0, tail if code is not None else f"export stopped ({text})"
        )
