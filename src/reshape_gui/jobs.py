"""Running a job off the GUI thread. The worker process does the work; a ``QThread`` waits for
it, so the event loop stays free. Results and progress reach the GUI only through signals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PySide6.QtCore import QThread, Signal

from reshape.api import CancelToken, Execution, morph_cad, morph_to_mesh, reconstruct_mesh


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
