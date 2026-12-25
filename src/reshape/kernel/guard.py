"""Conversion of OpenCascade failures into ``KernelError`` (architecture 08 s2, 10 s1).

pythonocc reports OpenCASCADE exceptions as ``RuntimeError``/``TypeError`` whose text starts
with ``OpenCASCADE Error [Name]``. Using an unwrapped class raises pythonocc's
``ClassNotWrappedError``, which derives from ``BaseException`` and is therefore caught
explicitly. Some failures are silent (a builder that is not done, a reader status); the
``check_*`` helpers turn them into errors.

A test-only fault hook (``inject_fault``, 08 section 6) forces an exception or a ``not_done``
result at a named operation so tests can exercise failure paths.

What no exception reports is a call that ends the process (an access violation) or never comes back.
Those that have done so are made through ``announced``: whoever runs them in a process of its own is
told beforehand (``watched``).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from OCC.Core.Exception import ClassNotWrappedError
from OCC.Core.Message import Message_Fail, message

from ..core.errors import Cancelled, KernelError
from ..core.issues import Issue, Severity

_OCC_RE = re.compile(r"OpenCASCADE Error\s*\[(?P<name>[^\]]*)\](?P<rest>.*)", re.DOTALL)

_FAULTS: dict[str, BaseException | str] = {}
_WATCHERS: list[Callable[[str], bool]] = []
# why an announced call was not made
LOST = "the kernel does not come back from it, or there was no time to find out"


def parse_occ_error(text: str) -> tuple[str, str] | None:
    """Split ``OpenCASCADE Error [Name] ...`` into ``(Name, remaining text)``; ``None`` if the
    text does not have that form."""
    m = _OCC_RE.match(text.lstrip())
    if m is None:
        return None
    return m.group("name").strip(), m.group("rest").strip()


def _kernel_error(
    code: str,
    operation: str,
    detail: str,
    entities: tuple[str, ...],
    *,
    stage: str,
    occ_name: str = "",
) -> KernelError:
    where = f" on {', '.join(entities)}" if entities else ""
    text = f"{operation}{where}: {detail}"
    issue = Issue(code=code, severity=Severity.ERROR, stage=stage, message=text, entities=entities)
    return KernelError(issue, operation=operation, occ_name=occ_name)


@contextmanager
def occ_guard(
    operation: str, *, entities: Collection[str] = (), stage: str = "kernel"
) -> Iterator[None]:
    """Run OpenCascade calls and convert their failures into ``KernelError``.

    Exceptions that are not OpenCascade failures (bugs, ``KernelError`` itself, ``Cancelled``)
    pass through unchanged.
    """
    ents = tuple(entities)
    fault = _FAULTS.get(operation)
    try:
        if isinstance(fault, BaseException):
            raise fault
        yield
    except KernelError:
        raise
    except ClassNotWrappedError as exc:
        raise _kernel_error(
            "KERNEL.NOT_WRAPPED", operation, str(exc) or "class not wrapped", ents, stage=stage
        ) from exc
    except (RuntimeError, TypeError, IndexError, KeyError, ValueError, ArithmeticError) as exc:
        # pythonocc maps Standard_OutOfRange to IndexError, Standard_NoSuchObject to KeyError
        # (whose str() is quoted), ...: converted only when the text is an OpenCascade error
        raw = exc.args[0] if exc.args and isinstance(exc.args[0], str) else str(exc)
        parsed = parse_occ_error(raw)
        if parsed is None:
            raise
        name, rest = parsed
        raise _kernel_error(
            "KERNEL.OCC_ERROR", operation, f"{name}: {rest}", ents, stage=stage, occ_name=name
        ) from exc


def tried(operation: str, call: Callable[..., Any], *args: Any, **named: Any) -> tuple[Any, str]:
    """``(call(...), "")``, or ``(None, reason)`` where it fails: for a trial whose failure is an
    answer, whatever the kernel or a library raises in it. Only a request to stop passes."""
    try:
        with occ_guard(operation):
            return call(*args, **named), ""
    except Cancelled:
        raise
    except Exception as exc:  # noqa: BLE001 - see above
        return None, str(exc) if isinstance(exc, KernelError) else f"{type(exc).__name__}: {exc}"


@contextmanager
def watched(tell: Callable[[str], bool]) -> Iterator[None]:
    """Inside the block ``tell`` hears the name of every ``announced`` call before it is made, and
    "" when it has come back. A call it answers with False is not made."""
    _WATCHERS.append(tell)
    try:
        yield
    finally:
        _WATCHERS.remove(tell)


def announced(name: str, call: Callable[[], Any]) -> bool:
    """Make a ``call`` that can end the process or never come back, unless someone who watches says
    no (``LOST``). ``name`` is the same for the same call in another process. Was it made?"""
    if not all([tell(name) for tell in _WATCHERS]):
        return False
    try:
        call()
    finally:
        for tell in _WATCHERS:
            tell("")
    return True


def by_name(name: str, call: Callable[[], Any]) -> Any:
    """The result of an ``announced`` call; it is an error if it was not made."""
    out: list[Any] = []
    if not announced(name, lambda: out.append(call())):
        raise RuntimeError(f"{name}: {LOST}")
    return out[0]


def check_done(
    builder: Any, operation: str, *, entities: Collection[str] = (), stage: str = "kernel"
) -> None:
    """Raise ``KernelError`` unless ``builder.IsDone()`` (also honours an injected fault)."""
    if _FAULTS.get(operation) == "not_done" or not builder.IsDone():
        raise _kernel_error(
            "KERNEL.NOT_DONE", operation, "IsDone() is false", tuple(entities), stage=stage
        )


def check_status(
    status: Any,
    ok: Collection[Any],
    operation: str,
    *,
    names: Mapping[Any, str] | None = None,
    entities: Collection[str] = (),
    stage: str = "kernel",
) -> Any:
    """Raise ``KernelError`` unless ``status`` is one of ``ok`` (silent reader/writer failures)."""
    if status not in ok:
        label = (names or {}).get(status, str(status))
        raise _kernel_error(
            "KERNEL.BAD_STATUS", operation, f"status {label}", tuple(entities), stage=stage
        )
    return status


@contextmanager
def inject_fault(operation: str, fault: BaseException | str) -> Iterator[None]:
    """Test-only: make ``occ_guard(operation)`` raise ``fault``, or (``"not_done"``) make
    ``check_done(..., operation)`` fail. Removed on exit."""
    if not (isinstance(fault, BaseException) or fault == "not_done"):
        raise ValueError("fault must be an exception instance or 'not_done'")
    previous = _FAULTS.get(operation)
    _FAULTS[operation] = fault
    try:
        yield
    finally:
        if previous is None:
            _FAULTS.pop(operation, None)
        else:
            _FAULTS[operation] = previous


@contextmanager
def quiet_occ() -> Iterator[None]:
    """Silence OpenCascade's own console traces (STEP transfer statistics) inside the block."""
    printers = []
    try:
        seq = message.DefaultMessenger().Printers()
        for i in range(1, seq.Length() + 1):
            printer = seq.Value(i)
            printers.append((printer, printer.GetTraceLevel()))
            printer.SetTraceLevel(Message_Fail)
    except RuntimeError, TypeError, AttributeError:  # pragma: no cover - cosmetic only
        printers = []
    try:
        yield
    finally:
        for printer, level in printers:
            printer.SetTraceLevel(level)
