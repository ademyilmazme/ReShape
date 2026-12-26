"""A native NX part edited to the cold shape of a finished Mode 3 job, with its feature history
(report 45).

The original part is read, copied and compared, never opened by NX itself and never written: NX
works on private copies, the edited part goes to another file, and the original's checksum is taken
before and after. ``reshape.api.edit_native_history`` decides what is edited and whether the part
is good; a second NX session opens the saved part for that. Without success there is no part, only
the report that says why, and the Mode 3 result stays the result."""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reshape.api import HISTORY_LEVELS, edit_native_history

from .nx import find_run_journal, forget_history, where
from .nx_batch import HINTS, NxJobError, check_target, replace_file, trouble
from .nx_session import NxSession

LIMIT_S = 3600.0  # for the search; the checks afterwards take some minutes at most
MORE_HINTS = {
    "same_file": "Choose another name: the original part is never overwritten.",
    "other_part": "Use the STEP file that was exported from this part, and the Mode 3 result that "
                  "was made from that STEP file.",
    "not_reached": "The Mode 3 result remains valid; it can be exported to NX as a solid.",
    "no_history": "The part has no features that could be edited; export the Mode 3 result to NX "
                  "as a solid.",
    "drift": "Open the part in NX, update it, save it, export its STEP file again and run Mode 3 "
             "with that file.",
    "assembly": "Open the component in NX and use its own part file.",
}  # fmt: skip


@dataclass(frozen=True, slots=True)
class NxHistory:
    """What came of it. ``prt``: the edited part, or ``None``; ``level``: the highest level of
    editing that was needed (1 numbers, 2 definitions, 3 single faces); ``label``: what is known of
    the question whether the part can become the cold shape; ``report``: the folder of the report.
    """

    available: bool
    prt: Path | None = None
    verified: bool = False
    code: str = ""
    message: str = ""
    hint: str = ""
    level: int = 0
    label: str = ""
    summary: dict[str, Any] = field(default_factory=dict)
    report: Path | None = None
    log_folder: Path | None = None
    earlier_part: Path | None = None


def checksum(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def check_original(prt: str | os.PathLike[str], target: Path) -> Path:
    """The part to start from: a file, and another one than the target."""
    source = Path(os.path.abspath(prt))
    if not source.is_file() or source.suffix.lower() != ".prt":
        raise NxJobError("no_part", f"{source} is not an NX part file")
    if target.exists() and os.path.samefile(source, target):
        raise NxJobError("same_file", "the edited part would overwrite the original",
                         MORE_HINTS["same_file"])  # fmt: skip
    return source


def put_report(files: Sequence[str], folder: Path) -> Path | None:
    """The report files in their place; what else lies there is left alone."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
        for name in files:
            shutil.copyfile(name, folder / Path(name).name)
    except OSError as exc:
        raise trouble(exc, f"cannot write the report into {folder}", "target_folder") from exc
    return folder


def edit_nx_history(
    prt: str | os.PathLike[str], result: str | os.PathLike[str],
    reference: str | os.PathLike[str], nodes: str | os.PathLike[str],
    out: str | os.PathLike[str], *, levels: Sequence[int] = HISTORY_LEVELS,
    protected: Sequence[str] = (), ranges: Mapping[str, tuple[float, float]] | None = None,
    edits: str = "accurate", target_mm: float = 0.10, limit_s: float = LIMIT_S,
    report: str | os.PathLike[str] | None = None, run_journal: Path | None = None,
    on_stage: Callable[[str], None] = lambda text: None,
    cancelled: Callable[[], bool] = lambda: False,
) -> NxHistory:  # fmt: skip
    """The hot part ``prt`` with its history edited to the cold shape in the Mode 3 folder
    ``result``, written to ``out``. ``reference`` and ``nodes``: the files that Mode 3 was given.
    The report goes to ``report`` (default: ``<out>_history`` beside the part). See
    ``reshape.api.edit_native_history`` for the rest."""
    exe = run_journal or find_run_journal()
    if exe is None:
        return NxHistory(False, code="nx_missing", message="Siemens NX is not installed")
    logs: list[Path] = []

    def session(path: Path | None) -> NxSession:
        on_stage("starting NX")
        s = NxSession(path or source, exe, name=target.stem, cancelled=cancelled)
        sessions.append(s)
        return s

    sessions: list[NxSession] = []
    try:
        target = check_target(out)
        source = check_original(prt, target)
        was = checksum(source)
        with tempfile.TemporaryDirectory(prefix="reshape_history_",
                                         ignore_cleanup_errors=True) as folder:  # fmt: skip
            got = edit_native_history(
                result, reference, nodes, session, folder, levels=levels, protected=protected,
                ranges=ranges, edits=edits, target_mm=target_mm, limit_s=limit_s,
                about={"original part": was}, on_stage=on_stage,
            )  # fmt: skip
            place = Path(report) if report else target.with_name(f"{target.stem}_history")
            written = put_report(got["files"], place) if got["files"] else None
            more = {"level": got["level"], "label": got["label"], "summary": got["summary"],
                    "report": written}  # fmt: skip
            if checksum(source) != was:
                raise NxJobError("original_changed", "the original part was changed by another "
                                 "program while it was worked on")  # fmt: skip
            if not got["ok"]:
                return NxHistory(True, code=got["code"], message=got["message"],
                                 hint=MORE_HINTS.get(got["code"], ""), **more)  # fmt: skip
            placed = replace_file(Path(got["part"]), target)
    except NxJobError as exc:
        logs += [s.log_folder for s in sessions if s.log_folder]
        return NxHistory(True, code=exc.code, message=str(exc),
                         hint=exc.hint or MORE_HINTS.get(exc.code, ""),
                         log_folder=logs[-1] if logs else None)  # fmt: skip
    except OSError as exc:
        return NxHistory(True, code="files", message=f"a file cannot be read or written: {exc}")
    put: dict[str, Any] = {"prt": placed}
    if placed != target:
        put |= {"earlier_part": target, "code": "target_locked", "hint": HINTS["target_locked"]}
    forget_history(placed)  # of an earlier export: it is not this part's
    return NxHistory(True, verified=True, message=where(put) + got["message"], **put, **more)


__all__ = ["LIMIT_S", "NxHistory", "edit_nx_history"]
