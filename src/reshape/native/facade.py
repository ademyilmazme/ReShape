"""Editing the feature history of a native part behind ``reshape.api`` (report 45): plain paths and
dicts in and out. The CAD system stays outside: ``open_session`` gives an open part that answers
the questions of ``workpart.Session``; ``reshape_adapters`` has one for Siemens NX."""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

HISTORY_LEVELS = (1, 2, 3)  # values of numbers; definitions of features; single faces


def edit_native_history(
    result: str | os.PathLike[str], reference: str | os.PathLike[str],
    nodes: str | os.PathLike[str], open_session: Callable[[Path | None], Any],
    folder: str | os.PathLike[str], *, levels: Sequence[int] = HISTORY_LEVELS,
    protected: Sequence[str] = (), ranges: Mapping[str, tuple[float, float]] | None = None,
    edits: str = "accurate", target_mm: float = 0.10, limit_s: float = 3600.0,
    about: Mapping[str, Any] | None = None, on_stage: Callable[[str], None] = lambda text: None,
) -> dict[str, Any]:  # fmt: skip
    """Edit the history of a native part until the part is the cold shape of a finished Mode 3 job.

    ``result``: the folder of the job; it is only read. ``reference``: the hot STEP or BREP and
    ``nodes``: the displacement file it was made from (both are checked by their checksums).
    ``open_session(None)`` opens the original part, ``open_session(path)`` the edited one, each as
    a context manager in a process of its own. ``protected``: names of numbers and features that
    must stay as they are and do what they did. ``ranges``: the least and the greatest value of
    numbers by their names. ``edits``: ``accurate`` or ``fewest``. ``about``: what the report is to
    say of the original part besides. ``folder`` takes the report (``report.json``, ``report.md``,
    the history before and after) and, on success, the part.

    The answer: ``ok``, ``code``, ``message``, ``label``, ``level`` (the highest that was needed),
    ``part`` (a path or ``None``), ``summary`` and ``files``. Without success there is no part; the
    Mode 3 result is what it was."""
    from ..core.errors import ReShapeError
    from .controls import Policy
    from .report import record, write
    from .service import edit_history
    from .targets import load_target

    if not set(levels) <= set(HISTORY_LEVELS) or not levels:
        raise ValueError(f"levels must be some of {HISTORY_LEVELS}, got {tuple(levels)}")
    policy = Policy(levels=tuple(sorted(set(levels))), protected=tuple(protected),
                    ranges=dict(ranges or {}), edits=edits, target_mm=target_mm,
                    working_mm=0.8 * target_mm, limit_s=limit_s)  # fmt: skip
    try:
        target = load_target(Path(result), Path(reference), Path(nodes))
        outcome = edit_history(target, open_session, Path(folder), policy, on_stage)
    except ReShapeError as exc:  # the files do not belong together, or cannot be read
        return {"ok": False, "code": exc.code, "message": exc.issue.message, "label": "",
                "level": 0, "part": None, "summary": {}, "files": []}  # fmt: skip
    outcome.report["about"] = dict(about or {})
    files = write(outcome, Path(folder))
    rep = record(outcome)
    summary = {k: rep.get(k) for k in ("original", "replaced_faces", "open_faces", "times_s")}
    if v := rep.get("verification"):
        summary |= {k: v[k] for k in ("kept", "numbers", "remarks", "wrong")}
        summary |= {"drivers": v["drivers"], "largest_mm": v["distance"]["largest_mm"]}
    return {"ok": outcome.ok, "code": outcome.code, "message": outcome.message,
            "label": outcome.label, "level": outcome.level,
            "part": str(outcome.part) if outcome.part else None, "summary": summary,
            "files": [str(f) for f in files]}  # fmt: skip


__all__ = ["HISTORY_LEVELS", "edit_native_history"]
