"""``Job``: inputs, options, target and output directory; and the job-directory layout."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ..core.config import Mode3Options
from ..core.tolerance import ToleranceSpec


@dataclass(frozen=True, slots=True)
class JobLayout:
    """Files of one job directory.

    ``report.json`` and ``report.md`` hold the shareable report (names and checksums only);
    ``outputs/`` the result artefacts (``partial_`` prefix when incomplete);
    ``checkpoints/`` stage checkpoints; ``job.log.jsonl`` the event log of the worker runner;
    ``worker_result.json`` the result of the worker process.
    """

    root: Path

    @property
    def report_json(self) -> Path:
        return self.root / "report.json"

    @property
    def report_md(self) -> Path:
        return self.root / "report.md"

    @property
    def outputs(self) -> Path:
        return self.root / "outputs"

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def log(self) -> Path:
        return self.root / "job.log.jsonl"

    @property
    def worker_result(self) -> Path:
        """Written by the worker process: status, outputs, issues, validation summary."""
        return self.root / "worker_result.json"

    def ensure(self) -> JobLayout:
        for d in (self.root, self.outputs, self.checkpoints):
            d.mkdir(parents=True, exist_ok=True)
        return self


@dataclass(frozen=True, slots=True)
class Job:
    """A job: reference STEP, nodal file (Mode 3) or deformed mesh (``mesh_file``, Mode 2),
    accuracy target, options, output directory.

    With ``output_dir=None`` nothing is written; the result still carries the report.
    ``register`` (Mode 2): rigid registration of the mesh onto the reference first.
    """

    reference: Path | None
    nodal_file: Path | None
    tolerance: ToleranceSpec
    options: Mode3Options
    output_dir: Path | None = None
    mesh_file: Path | None = None
    register: bool = False
    design_intent: bool = False  # Mode 1: relations, features and replay (R3)

    def __post_init__(self) -> None:
        if (self.nodal_file is None) == (self.mesh_file is None):
            raise ValueError("a job needs one of nodal_file (Mode 3) and mesh_file (Modes 1, 2)")
        if self.nodal_file is not None and self.reference is None:
            raise ValueError("a Mode 3 job needs a reference")
        if self.reference is not None:
            object.__setattr__(self, "reference", Path(self.reference))
        if self.nodal_file is not None:
            object.__setattr__(self, "nodal_file", Path(self.nodal_file))
        if self.mesh_file is not None:
            object.__setattr__(self, "mesh_file", Path(self.mesh_file))
        if self.output_dir is not None:
            object.__setattr__(self, "output_dir", Path(self.output_dir))

    @property
    def mode(self) -> str:
        if self.mesh_file is None:
            return "mode3"
        return "mode2" if self.reference is not None else "mode1"

    def layout(self) -> JobLayout | None:
        return None if self.output_dir is None else JobLayout(self.output_dir)
