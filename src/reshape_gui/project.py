# ruff: noqa: E501
"""The ReShape project: input paths, mode and settings (no Qt, no OpenCascade).

A project file (``*.rsproj``) is a small JSON document. Paths are stored relative to the project
file where possible and resolved against its folder when it is loaded.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

PROJECT_SUFFIX = ".rsproj"
PROJECT_FILTER = f"ReShape project (*{PROJECT_SUFFIX});;All files (*)"
FORMAT_NAME = "reshape-project"
FORMAT_VERSION = 1

TIER_NAMES = ("ultra", "high", "engineering", "standard", "coarse")
#: Length unit of the STL file and its factor to mm. Most STL files state none, so it is
#: declared; a unit the file's header states (``stated_unit`` of the mesh summary) is taken.
MESH_UNITS = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, "ft": 304.8, "um": 1e-3}
DIRECTIONS = ("unspecified", "hot_to_cold", "cold_to_hot")
SEMANTICS = ("forward", "converged_inverse", "reversed_approximation", "unknown")
MODE_NAMES = {
    1: "Mode 1: mesh to CAD",
    2: "Mode 2: CAD to deformed mesh",
    3: "Mode 3: CAD morphed by a nodal field",
}
#: The inputs each mode needs, in tree order.
MODE_INPUTS = {1: ("mesh",), 2: ("reference", "mesh"), 3: ("reference", "nodal")}
INPUT_KEYS = ("reference", "mesh", "nodal")
INPUT_TITLES = {"reference": "Reference CAD", "mesh": "Mesh (STL)", "nodal": "Nodal field"}


class ProjectError(ValueError):
    """A project file that cannot be read."""


@dataclass(slots=True)
class Project:
    """Inputs, mode and settings of one working session."""

    mode: int = 3
    reference: str = ""
    mesh: str = ""
    nodal: str = ""
    tier: str = "coarse"  # reshape.api.DEFAULT_TIER: 0.100 mm
    semantics: str = "forward"
    direction: str = "unspecified"
    register: bool = False
    design_intent: bool = False
    mesh_unit: str = "mm"
    output_dir: str = ""
    path: Path | None = field(default=None, compare=False)

    # ----- queries ------------------------------------------------------------------------------
    def input_path(self, key: str) -> str:
        return str(getattr(self, key))

    def required(self) -> tuple[str, ...]:
        return MODE_INPUTS[self.mode]

    def missing_inputs(self) -> list[str]:
        """The keys of the required inputs that are not set or do not exist."""
        return [k for k in self.required() if not self._is_file(self.input_path(k))]

    @staticmethod
    def _is_file(value: str) -> bool:
        return bool(value) and Path(value).is_file()

    def ready(self) -> bool:
        return not self.missing_inputs()

    @property
    def mesh_factor(self) -> float:
        """The STL's unit in mm (``mesh_unit``)."""
        return MESH_UNITS[self.mesh_unit]

    # ----- file ---------------------------------------------------------------------------------
    def to_dict(self, base: Path | None = None) -> dict[str, Any]:
        def rel(value: str) -> str:
            if not value or base is None:
                return value
            try:
                return Path(os.path.relpath(value, base)).as_posix()
            except ValueError:  # another drive: keep it absolute
                return value

        return {
            "format": FORMAT_NAME,
            "version": FORMAT_VERSION,
            "mode": self.mode,
            "inputs": {k: rel(self.input_path(k)) for k in INPUT_KEYS},
            "settings": {
                "tier": self.tier,
                "semantics": self.semantics,
                "direction": self.direction,
                "register": self.register,
                "design_intent": self.design_intent,
                "mesh_unit": self.mesh_unit,
                "output_dir": rel(self.output_dir),
            },
        }

    def save(self, path: str | os.PathLike[str]) -> Path:
        target = Path(path)
        if target.suffix.lower() != PROJECT_SUFFIX:
            target = target.with_name(target.name + PROJECT_SUFFIX)
        data = self.to_dict(target.resolve().parent)
        target.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        self.path = target
        return target

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Project:
        source = Path(path)
        try:
            data = json.loads(source.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ProjectError(f"cannot read project file {source.name}: {exc}") from exc
        if not isinstance(data, dict) or data.get("format") != FORMAT_NAME:
            raise ProjectError(f"{source.name} is not a ReShape project file")
        if int(data.get("version", 0)) > FORMAT_VERSION:
            raise ProjectError(f"{source.name} was written by a newer version of ReShape")
        base = source.resolve().parent

        def absolute(value: Any) -> str:
            text = str(value or "")
            if not text:
                return ""
            return text if Path(text).is_absolute() else str((base / text).resolve())

        inputs = data.get("inputs") or {}
        settings = data.get("settings") or {}
        mode = int(data.get("mode", 3))
        if mode not in MODE_INPUTS:
            raise ProjectError(f"{source.name}: unknown mode {mode}")
        project = cls(mode=mode)
        for key in INPUT_KEYS:
            setattr(project, key, absolute(inputs.get(key)))
        project.output_dir = absolute(settings.get("output_dir"))
        for name, allowed in (
            ("tier", TIER_NAMES),
            ("semantics", SEMANTICS),
            ("direction", DIRECTIONS),
            ("mesh_unit", tuple(MESH_UNITS)),
        ):
            value = str(settings.get(name, getattr(project, name)))
            if value not in allowed:
                raise ProjectError(f"{source.name}: invalid {name} {value!r}")
            setattr(project, name, value)
        project.register = bool(settings.get("register", False))
        project.design_intent = bool(settings.get("design_intent", False))
        project.path = source
        return project

    def settings_snapshot(self) -> tuple[Any, ...]:
        """Everything that is saved, for the unsaved-changes mark."""
        return tuple(getattr(self, f.name) for f in fields(self) if f.name != "path")
