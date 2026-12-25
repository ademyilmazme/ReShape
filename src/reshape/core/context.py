"""Run context: cancellation token, progress sink, diagnostics and logger (03 section 2, 10).

Stages log through ``logging.getLogger("reshape.<package>.<stage>")``. The ``reshape``
package adds only a ``NullHandler``; handlers are attached by the CLI, the GUI or the worker.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

from .config import Mode3Options
from .errors import Cancelled
from .issues import DiagnosticsSink, Issue, Severity
from .tolerance import ToleranceContext


class _EventLike(Protocol):
    def set(self) -> None: ...
    def is_set(self) -> bool: ...


class CancelToken:
    """Cooperative cancellation flag.

    Wraps any object with ``set()``/``is_set()``: the default is a ``threading.Event``;
    pass a ``multiprocessing.Event`` to cancel from another process (the worker runner of
    VS4 does). ``check()`` raises ``Cancelled`` once the flag is set.
    """

    def __init__(self, event: _EventLike | None = None) -> None:
        self._event: _EventLike = event if event is not None else threading.Event()

    def set(self) -> None:
        self._event.set()

    def is_set(self) -> bool:
        return bool(self._event.is_set())

    def check(self, where: str = "") -> None:
        if self.is_set():
            suffix = f" at {where}" if where else ""
            raise Cancelled(
                Issue(
                    code="CANCELLED.REQUESTED",
                    severity=Severity.FATAL,
                    stage=where,
                    message=f"cancellation requested{suffix}",
                )
            )


@runtime_checkable
class ProgressSink(Protocol):
    """Receives progress; ``report`` must never raise."""

    def report(self, stage: str, fraction: float, message: str = "") -> None: ...


class NullProgress:
    """Progress sink that discards everything."""

    def report(self, stage: str, fraction: float, message: str = "") -> None:
        return None


#: Alias: Mode 1 and Mode 2 will get their own options; the context is generic over them.
RunConfig = Mode3Options


@dataclass(frozen=True, slots=True)
class RunContext:
    """Everything a stage needs besides its inputs."""

    config: RunConfig
    cancel: CancelToken = field(default_factory=CancelToken)
    progress: ProgressSink = field(default_factory=NullProgress)
    diagnostics: DiagnosticsSink = field(default_factory=DiagnosticsSink)
    tolerances: ToleranceContext | None = None  # set by the characterise stage
    seed: int = 0
    until: float | None = None  # by ``time.monotonic()``: when the caller ends the run

    def logger(self, stage: str) -> logging.Logger:
        """``reshape.<stage>`` logger; ``stage`` is e.g. ``"pipeline.import"``."""
        return logging.getLogger(f"reshape.{stage}")

    def report(self, stage: str, fraction: float, message: str = "") -> None:
        """Forward progress; a failing sink never breaks a run."""
        try:
            self.progress.report(stage, min(1.0, max(0.0, fraction)), message)
        except Exception:  # progress must never raise into a stage
            logging.getLogger("reshape.core.context").exception("progress sink failed")
