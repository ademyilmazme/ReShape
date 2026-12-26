# ruff: noqa: E501
"""One run of the session: its inputs, status, result, (once computed) deviation field and the
versions of its result edited in the repair workspace (report 31)."""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .jobs import JobRequest
from .project import Project

RUNNING = "running"


@dataclass(slots=True)
class RunRecord:
    """A run in the Results branch. ``status`` is ``running`` until the result arrives, then the
    ``RunResult`` status value (``success``, ``failed``, ``cancelled``, ...)."""

    index: int
    request: JobRequest
    mesh: str  # the STL used (modes 1, 2), else ""
    nodal: str  # the nodal file used (mode 3), else ""
    status: str = RUNNING
    result: Any = None
    started: float = field(default_factory=time.time)
    field: Any = None  # reshape.api.DeviationField once computed
    field_state: str = "none"  # none | pending | ready | error: <text>
    error: str = ""  # the message of a run that could not even start
    # repair workspace: versions {"brep", "step", "label", "graph", "outcome", "check"}; version
    # 0 is the run's own result (its BREP as the workspace numbers it), ``edit_pos`` the current
    edits: list[dict[str, Any]] = dataclasses.field(default_factory=list)  # (``field`` is taken)
    edit_pos: int = 0
    nx_history: dict[str, str] = dataclasses.field(default_factory=dict)  # summary, part, report, state

    @classmethod
    def of(cls, index: int, request: JobRequest, project: Project) -> RunRecord:
        return cls(
            index,
            request,
            project.mesh if project.mode != 3 else "",
            project.nodal if project.mode == 3 else "",
        )

    @property
    def title(self) -> str:
        return f"Run {self.index}: mode {self.request.mode}, {self.status}"

    @property
    def edited(self) -> bool:
        """The current geometry is an edited version, not the run's own result."""
        return 0 < self.edit_pos < len(self.edits)

    @property
    def step(self) -> Path | None:
        """The STEP of the current geometry: the edited version when there is one (display,
        export and deviation follow the edit), else the run's own result."""
        if self.edited:
            value = self.edits[self.edit_pos].get("step")
            return Path(value) if value and Path(value).is_file() else None
        return self.original_step

    @property
    def original_step(self) -> Path | None:
        if self.result is None:
            return None
        value = self.result.outputs.get("step")
        return Path(value) if value is not None and Path(value).is_file() else None

    @property
    def brep(self) -> Path | None:
        """The BREP of the current geometry (edited version, else the run's own)."""
        if self.edited:
            value = self.edits[self.edit_pos].get("brep")
            return Path(value) if value and Path(value).is_file() else None
        return self._output("brep")

    @property
    def report_md(self) -> Path | None:
        return self._output("report_md")

    @property
    def report_json(self) -> Path | None:
        return self._output("report")

    @property
    def folder(self) -> Path | None:
        for key in ("report", "step"):
            path = self._output(key)
            if path is not None:
                return path.parent
        return Path(self.request.output_dir) if self.request.output_dir else None

    def _output(self, key: str) -> Path | None:
        if self.result is None:
            return None
        value = self.result.outputs.get(key)
        return Path(value) if value is not None and Path(value).is_file() else None

    @property
    def issues(self) -> tuple[Any, ...]:
        return () if self.result is None else tuple(self.result.issues)
