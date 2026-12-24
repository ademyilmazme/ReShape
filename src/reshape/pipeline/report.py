"""``RunReport``: schema-versioned JSON plus a Markdown summary of one run.

Shareable by design: input files appear by name and SHA-256 only, never by absolute path
(08 section 4). Contains the environment record, input checksums, the configuration hash and
values, stage timings, peak working set, issues and verdicts.

``environment_record`` and the checksums are promoted from ``rsbench.manifest`` (Phase 2).
"""

from __future__ import annotations

import json
import math
import platform
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import metadata
from typing import Any

from .. import __version__
from ..core.issues import Issue
from ..kernel import versions as kernel_versions
from .accuracy import accuracy_lines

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


def _standard(x: Any) -> Any:
    """``x`` with ``None`` for every number that is not finite: JSON has no infinity and no NaN,
    and what a report leaves unbounded or unmeasured reads as such in every parser."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _standard(v) for k, v in x.items()}
    return [_standard(v) for v in x] if isinstance(x, list | tuple) else x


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

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunReport:
        """Inverse of ``to_dict``."""
        return cls(
            status=data["status"],
            mode=data["mode"],
            environment=data["environment"],
            inputs=tuple(data["inputs"]),
            configuration=data["configuration"],
            tolerance=data["tolerance"],
            stages=tuple(data["stages"]),
            peak_working_set_bytes=int(data["peak_working_set_bytes"]),
            issues=tuple(Issue.from_dict(i) for i in data["issues"]),
            verdicts=data.get("verdicts", {}),
            sections=data.get("sections", {}),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            created_utc=data.get("created_utc", ""),
        )

    def to_json(self) -> str:
        return json.dumps(_standard(self.to_dict()), indent=2, allow_nan=False) + "\n"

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
        accuracy = accuracy_lines(self.sections.get("accuracy") or {})
        if accuracy:  # Mode 1: against the mesh and against the original part, kept apart
            lines += ["", "## Accuracy", "", self.sections["accuracy"]["statement"], ""]
            lines += [f"- {x}" for x in accuracy]
        lines += _deviation_markdown(self.sections.get("deviation"),
                                     "the mesh" if accuracy else "the nodal field")  # fmt: skip
        lines += ["", "## Verdicts", ""]
        lines += [f"- {k}: {v}" for k, v in self.verdicts.items()] or ["none (no result geometry)"]
        return "\n".join(lines) + "\n"


def _deviation_markdown(dev: dict[str, Any] | None, against: str) -> list[str]:
    """Deviation section: measurements with bracket and basis, verdicts, consistency."""
    if not dev:
        return []
    lines = ["", f"## Deviation against {against}", "", str(dev.get("statement", "")), "",
             "| measure | lower mm | upper mm | basis | samples | method |",
             "|---|---|---|---|---|---|"]  # fmt: skip
    for key in ("eq21_training", "eq21_heldout", "combined_max_error",
                "fe_node_to_result_distance",  # morph path (Gaun Eq. 21; report 29)
                "nodal_misfit_training", "nodal_misfit_heldout",
                "node_to_result_surface_distance"):  # affine path  # fmt: skip
        m = dev.get(key)
        if m:
            lines.append(f"| {key} | {m['lower_mm']:.4g} | {m['upper_mm']} | {m['basis']} | "
                         f"{m['n_samples']} | {str(m['method']).replace('|', '/')} |")  # fmt: skip
    lines += ["", f"- verdict at target: {dev.get('verdict_at_target')}"]
    tiers = dev.get("tier_verdicts", {})
    if tiers:
        lines.append("- tiers: " + ", ".join(f"{k} {v}" for k, v in tiers.items()))
    mass = dev.get("volume_area", {})
    if mass:
        lines.append(f"- volume change {mass.get('volume_rel_change', 0.0):.3e}, area change "
                     f"{mass.get('area_rel_change', 0.0):.3e} (relative)")  # fmt: skip
    cons = dev.get("consistency")
    if cons:
        ec, g1 = cons["edge_curve_to_face_distance"], cons["g1_normal_jump"]
        lines.append(f"- edge curve to face distance max {ec['max_mm']:.3g} mm over "
                     f"{ec['n_edges']} edges (budget {ec['edge_budget_mm']:.3g} mm)")  # fmt: skip
        lines.append(f"- normal jump across nominally G1 edges max {g1['max_deg']:.3g} deg "
                     f"({len(g1['per_edge_deg'])} edges)")  # fmt: skip
    return lines
