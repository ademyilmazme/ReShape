"""The feature history of the solid in a STEP file, if wanted in a process of its own.

To see what features a solid has, the recognition takes faces off it and builds fillets, dozens on a
larger part, and OpenCascade can fail in both without a word. Of 36 parts that no test had used, one
ended the process in the fillet builder (``kernel.pinch`` knows three reasons for that beforehand;
this was a fourth), and on another one the removal of a few faces was not done after seven minutes.
Neither may cost a run its result or an export its part. So the work is done in a spawned process
that says which of these calls comes next (``kernel.guard.announced``). If the process ends on it,
or stays on it for ``CALL_S``, another one begins anew and leaves that call out.

On the part from which the kernel does not come back, every set of faces with two certain ones in it
is such a call, and the search goes through one set after the other. So the patience with a new call
becomes less with every lost one, and after a few of them, or when time gets short, only calls are
made that have come back before: what was found until then is the result. One of these may yet stay
where the machine has more to do; it is left out like any other. And where the process ends on none
of them, as it did once on a part with which it did not in ten more runs, one more is started.

As with every job in a worker process, a script that asks for it needs the line
``if __name__ == "__main__":`` on Windows.
"""

from __future__ import annotations

import multiprocessing
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..core.errors import Cancelled, KernelError, ResourceExceeded
from ..core.issues import Issue, Severity
from ..core.tolerance import ToleranceSpec
from ..ir import FeatureHistory
from ..kernel import bounding_box, read_step
from ..kernel.guard import watched
from ..kernel.history_build import solids_of
from ..recon.parametric import BUDGET_S, build_history, write_outputs
from ._jobobject import KillOnCloseJob

TIMEOUT_S = 300.0  # for all attempts together
CALL_S = 30.0  # what takes longer does not come back; for a new call after n lost ones / (n + 1)
LOST_CALLS = 6  # after so many nothing new is tried
LAST_SHARE = 0.4  # of the time, kept for what has come back
POLL_S = 0.1
STAGE = "feature_history"


def recognise(
    step: Path,
    tolerance: ToleranceSpec,
    graph: dict[str, Any] | None,
    folder: Path | None,
    budget_s: float = BUDGET_S,
) -> FeatureHistory:
    """The history of the one solid in ``step``, in this process; its files go to ``folder``."""
    solid, n = solids_of(read_step(step).handle)
    if solid is None:
        raise ValueError(f"the STEP file holds {n} solids; one is needed")
    limit = tolerance.value_mm(bounding_box(solid).diagonal)
    found = build_history(solid, tolerance_mm=limit, graph=graph, budget_s=budget_s)
    if folder is not None:
        write_outputs(found, folder)
    return found.history


# -- in the process of its own ----------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class _Order:
    """What a process leaves out, and when it looks for nothing new."""

    left_out: tuple[str, ...]
    known: frozenset[str] | None  # at last: the only calls that are made
    budget_s: float


def _work(pipe: Any, request: tuple[Any, ...], order: _Order) -> None:
    """Sends ``("at", call)`` before each announced call, ``("at", "")`` after it, at last the
    answer."""

    def tell(name: str) -> bool:
        if name in order.left_out or (order.known is not None and name not in order.known):
            return False
        pipe.send(("at", name))
        return True

    try:
        with watched(tell):
            answer = ("history", recognise(*request, order.budget_s))
    except ValueError as exc:
        answer = ("unfit", str(exc))
    except Exception as exc:  # noqa: BLE001 - raised again on the other side
        answer = ("failed", f"{type(exc).__name__}: {exc}")
    pipe.send(answer)


# -- and around it ----------------------------------------------------------------------------
def _problem(code: str, kind: type, text: str) -> Exception:
    return kind(Issue(code, Severity.ERROR, STAGE, text))


def _attempt(
    request: tuple[Any, ...],
    order: _Order,
    end: float,
    cancelled: Callable[[], bool],
    back: set[str],
) -> tuple[str, Any]:
    """What one process said last: its answer, or the call on which it ended or stayed; "ended" if
    it was on none, and "late" when ``end`` came first. The calls that came back are added to
    ``back``."""
    mp = multiprocessing.get_context("spawn")
    here, there = mp.Pipe(duplex=False)
    process = mp.Process(target=_work, args=(there, request, order), name="reshape-history")
    process.start()
    held = KillOnCloseJob()  # it ends with this process, however that ends
    said, since = ("at", ""), time.monotonic()
    try:
        held.assign(process.pid)  # type: ignore[arg-type]
        there.close()
        while said[0] == "at":
            if cancelled():
                raise _problem("CANCELLED.REQUESTED", Cancelled, "cancellation requested")
            now, patience = time.monotonic(), CALL_S
            if said[1] not in back:
                patience /= len(order.left_out) + 1
            if now > end:
                said = ("late", "")
            elif said[1] and now - since > patience:
                break
            else:
                try:
                    if here.poll(POLL_S):
                        call, said, since = said[1], here.recv(), time.monotonic()
                        back |= {call} - {""}
                    elif not process.is_alive() and not here.poll():
                        break  # so early that it had not opened its end: nothing else tells
                except EOFError, OSError:  # it has ended
                    break
    finally:
        if said[0] in ("at", "late") and process.is_alive():
            process.kill()
        process.join(5.0)
        here.close()
        held.close()
    return said if said != ("at", "") else ("ended", f"exit code {process.exitcode}")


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
    ``Cancelled`` when ``cancelled`` says so; it is asked several times a second. A process of a
    pool may have no other one: there it is done in that."""
    if timeout_s <= 0.0:
        raise _problem("RESOURCE.TIME_BUDGET", ResourceExceeded, "no time is left for the features")
    if multiprocessing.current_process().daemon:
        return recognise(step, tolerance, graph, folder, min(BUDGET_S, 0.5 * timeout_s))
    lost: list[str] = []
    back: set[str] = set()
    end, last, ended = time.monotonic() + timeout_s, False, False
    while True:
        until = end if last else end - LAST_SHARE * timeout_s
        budget = min(BUDGET_S, 0.5 * max(until - time.monotonic(), 0.0))
        order = _Order(tuple(lost), frozenset(back) if last else None, budget)
        kind, what = _attempt((step, tolerance, graph, folder), order, until, cancelled, back)
        if kind == "history":
            return what
        if kind == "unfit":
            raise ValueError(what)
        if kind == "late" and last:
            raise _problem("RESOURCE.TIME_BUDGET", ResourceExceeded,
                           "the features could not be recognised in time")  # fmt: skip
        if kind == "failed" or (kind == "ended" and ended):
            text = f"the geometry kernel ended the process that did it ({what})"
            raise _problem("KERNEL.CRASH", KernelError, what if kind == "failed" else text)
        ended = ended or kind == "ended"
        if kind == "at":
            lost.append(what)
            back.discard(what)
        last = last or kind == "late" or len(lost) >= LOST_CALLS


__all__ = ["recognise", "recognise_apart"]
