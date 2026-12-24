"""The feature history of the solid in a STEP file, if wanted in a process of its own.

To see what features a solid has, the recognition takes faces off it and builds fillets, dozens on a
larger part, and OpenCascade can fail in both without a word. Of 36 parts that no test had used, one
ended the process in the fillet builder (``kernel.pinch`` knows three reasons for that beforehand;
this was a fourth), and on another one the removal of a few faces was not done after seven minutes.
Neither may cost a run its result or an export its part. So the work is done in a spawned process
that says which of these calls comes next (``kernel.guard.announced``). If the process ends on it,
or stays on it for ``CALL_S``, another one begins anew and leaves that call out.

As with every job in a worker process, a script that asks for it needs the line
``if __name__ == "__main__":`` on Windows.
"""

from __future__ import annotations

import multiprocessing
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..core.errors import Cancelled, KernelError, ResourceExceeded
from ..core.issues import Issue, Severity
from ..core.tolerance import ToleranceSpec
from ..ir import FeatureHistory
from ..kernel import bounding_box, read_step
from ..kernel.guard import watched
from ..kernel.history_build import solids_of
from ..recon.parametric import build_history, write_outputs
from ._jobobject import KillOnCloseJob

TIMEOUT_S = 300.0  # for all attempts together; the recognition itself looks for 60 s at most
CALL_S = 30.0  # a call that takes this long does not come back
ATTEMPTS = 6
POLL_S = 0.1
STAGE = "feature_history"


def recognise(
    step: Path, tolerance: ToleranceSpec, graph: dict[str, Any] | None, folder: Path | None
) -> FeatureHistory:
    """The history of the one solid in ``step``, in this process; its files go to ``folder``."""
    solid, n = solids_of(read_step(step).handle)
    if solid is None:
        raise ValueError(f"the STEP file holds {n} solids; one is needed")
    limit = tolerance.value_mm(bounding_box(solid).diagonal)
    found = build_history(solid, tolerance_mm=limit, graph=graph)
    if folder is not None:
        write_outputs(found, folder)
    return found.history


# -- in the process of its own ----------------------------------------------------------------
def _work(pipe: Any, request: tuple[Any, ...], left_out: tuple[str, ...]) -> None:
    """Sends ``("at", call)`` before each announced call, ``("at", "")`` after it, at last the
    answer."""

    def tell(name: str) -> bool:
        if name in left_out:
            return False
        pipe.send(("at", name))
        return True

    try:
        with watched(tell):
            answer = ("history", recognise(*request))
    except ValueError as exc:
        answer = ("unfit", str(exc))
    except Exception as exc:  # noqa: BLE001 - raised again on the other side
        answer = ("failed", f"{type(exc).__name__}: {exc}")
    pipe.send(answer)


# -- and around it ----------------------------------------------------------------------------
def _problem(code: str, kind: type, text: str) -> Exception:
    return kind(Issue(code, Severity.ERROR, STAGE, text))


def _attempt(
    request: tuple[Any, ...], left_out: tuple[str, ...], end: float, cancelled: Callable[[], bool]
) -> tuple[str, Any]:
    """What one process said last: its answer, or the call on which it ended or stayed."""
    mp = multiprocessing.get_context("spawn")
    here, there = mp.Pipe(duplex=False)
    process = mp.Process(target=_work, args=(there, request, left_out), name="reshape-history")
    held = KillOnCloseJob()  # it ends with this process, however that ends
    said, since = ("at", ""), time.monotonic()
    try:
        process.start()
        held.assign(process.pid)  # type: ignore[arg-type]
        there.close()
        while said[0] == "at":
            if cancelled():
                raise _problem("CANCELLED.REQUESTED", Cancelled, "cancellation requested")
            now = time.monotonic()
            if now > end:
                raise _problem("RESOURCE.TIME_BUDGET", ResourceExceeded,
                               "the features could not be recognised in time")  # fmt: skip
            if said[1] and now - since > CALL_S:
                break
            try:
                if here.poll(POLL_S):
                    said, since = here.recv(), time.monotonic()
            except EOFError, OSError:  # it has ended
                break
    finally:
        if said[0] == "at" and process.is_alive():
            process.kill()
        process.join(5.0)
        here.close()
        held.close()
    return said


def recognise_apart(
    step: Path,
    tolerance: ToleranceSpec,
    graph: dict[str, Any] | None,
    folder: Path | None,
    *,
    timeout_s: float = TIMEOUT_S,
    cancelled: Callable[[], bool] = lambda: False,
) -> FeatureHistory:
    """``recognise`` in a process of its own. Raises what it raises, ``KernelError`` where the
    process ends and leaving out a call does not help, ``ResourceExceeded`` after ``timeout_s`` and
    ``Cancelled`` when ``cancelled`` says so; it is asked several times a second."""
    left_out: list[str] = []
    end = time.monotonic() + timeout_s
    while True:
        kind, what = _attempt((step, tolerance, graph, folder), tuple(left_out), end, cancelled)
        if kind == "history":
            return what
        if kind == "unfit":
            raise ValueError(what)
        if kind == "at" and what and len(left_out) < ATTEMPTS:
            left_out.append(what)
            continue
        text = what if kind == "failed" else "the geometry kernel ended the process that did it"
        raise _problem("KERNEL.CRASH", KernelError, text)


__all__ = ["recognise", "recognise_apart"]
