"""``RunReport``: schema-versioned JSON plus a Markdown summary of one run.

Shareable by design: input files appear by name and SHA-256 only, never by absolute path
(08 section 4). Contains the environment record, input checksums, the configuration hash and
values, stage timings, peak working set, issues and verdicts.

``environment_record`` and the checksums are promoted from ``rsbench.manifest`` (Phase 2).
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from typing import Any

from .. import __version__
from ..core.issues import Issue
from ..kernel import versions as kernel_versions

SCHEMA_VERSION = 1


def environment_record() -> dict[str, str]:
    """Python, platform and library versions (07/08: an OCCT change is not bitwise-stable)."""
    env: dict[str, str] = {
        "reshape": __version__,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for dist in ("numpy", "scipy", "rtree"):
        try:
            env[dist] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            env[dist] = "unavailable"
    env.update(kernel_versions())
    return env


@dataclass(frozen=True, slots=True)
class RunReport:
    """The record of one run, written as ``report.json`` and ``report.md``."""

    status: str
    mode: str
    environment: dict[str, str]
    inputs: tuple[dict[str, Any], ...]
    configuration: dict[str, Any]  # {"hash": ..., "values": ...}
    tolerance: dict[str, Any]
    stages: tuple[dict[str, Any], ...]
    peak_working_set_bytes: int
    issues: tuple[Issue, ...]
    verdicts: dict[str, str] = field(default_factory=dict)
    sections: dict[str, Any] = field(default_factory=dict)  # reference, nodal field, validation
    schema_version: int = SCHEMA_VERSION
    created_utc: str = field(
        default_factory=lambda: datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "created_utc": self.created_utc,
            "mode": self.mode,
            "status": self.status,
            "environment": self.environment,
            "inputs": list(self.inputs),
            "configuration": self.configuration,
            "tolerance": self.tolerance,
            "stages": list(self.stages),
            "peak_working_set_bytes": self.peak_working_set_bytes,
            "verdicts": self.verdicts,
            "issues": [i.to_dict() for i in self.issues],
            "sections": self.sections,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=False) + "\n"

    def to_markdown(self) -> str:
        lines = [
            f"# ReShape run report ({self.mode})",
            "",
            f"- **Status:** {self.status}",
            f"- **Schema version:** {self.schema_version}",
            f"- **Created (UTC):** {self.created_utc}",
            f"- **Configuration hash:** `{self.configuration.get('hash', '')}`",
            f"- **Peak working set:** {self.peak_working_set_bytes / 2**20:.1f} MiB",
            "",
            "## Inputs",
            "",
            "| file | SHA-256 | bytes |",
            "|---|---|---|",
        ]
        lines += [f"| {i['name']} | `{i['sha256']}` | {i['size_bytes']} |" for i in self.inputs]
        tol = self.tolerance
        if tol:
            lines += [
                "",
                "## Tolerance",
                "",
                f"- target: {tol.get('target_mm')} mm (spec: {tol.get('spec', {}).get('name')})",
                f"- floor: {tol.get('floor_mm')} mm; resolvable: {tol.get('resolvable')}",
                f"- diagonal: {tol.get('diagonal_mm')} mm",
            ]
        lines += [
            "",
            "## Stages",
            "",
            "| stage | status | seconds | working set MiB |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {s['name']} | {s['status']} | {s['seconds']:.3f} | "
            f"{s['working_set_bytes'] / 2**20:.1f} |"
            for s in self.stages
        ]
        lines += ["", "## Issues", ""]
        if self.issues:
            lines += ["| severity | code | stage | message |", "|---|---|---|---|"]
            lines += [
                f"| {i.severity.value} | {i.code} | {i.stage} | {i.message.replace('|', '/')} |"
                for i in self.issues
            ]
        else:
            lines.append("none")
        nodal = self.sections.get("nodal_validation")
        if nodal:
            lines += [
                "",
                "## Nodal validation",
                "",
                "| check | status | message |",
                "|---|---|---|",
            ]
            lines += [
                f"| {c['name']} | {c['status']} | {c['message'].replace('|', '/')} |"
                for c in nodal["checks"]
            ]
        lines += ["", "## Verdicts", ""]
        lines += [f"- {k}: {v}" for k, v in self.verdicts.items()] or ["none (no result geometry)"]
        return "\n".join(lines) + "\n"
