"""Result types of the nodal validation: checks, issues and the ``NodalValidationReport``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.issues import Issue, Severity

PASS, WARN, FAIL, SKIPPED = "pass", "warn", "fail", "skipped"
_RANK = {PASS: 0, SKIPPED: 0, WARN: 1, FAIL: 2}


def to_plain(obj: Any) -> Any:
    """Convert NumPy scalars/arrays and tuples into JSON-compatible Python values."""
    if isinstance(obj, dict):
        return {str(k): to_plain(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [to_plain(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_plain(obj.tolist())
    if isinstance(obj, np.generic):
        return to_plain(obj.item())
    if isinstance(obj, float) and not np.isfinite(obj):
        return "nan" if np.isnan(obj) else ("inf" if obj > 0 else "-inf")
    return obj


@dataclass(frozen=True, slots=True)
class Check:
    """One validation check with the numbers behind its status."""

    name: str
    status: str  # pass | warn | fail | skipped
    message: str
    values: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class NodalValidationReport:
    """Checks, the issues they raised and the thresholds used (03 section 8)."""

    checks: tuple[Check, ...]
    issues: tuple[Issue, ...]
    thresholds: dict[str, Any]
    n_nodes: int

    @property
    def status(self) -> str:
        return max((c.status for c in self.checks), key=_RANK.__getitem__, default=PASS)

    @property
    def passed(self) -> bool:
        """True when no check raised a fatal issue."""
        return not any(i.severity is Severity.FATAL for i in self.issues)

    def get(self, name: str) -> Check:
        for c in self.checks:
            if c.name == name:
                return c
        raise KeyError(name)

    def issues_with(self, code: str) -> tuple[Issue, ...]:
        return tuple(i for i in self.issues if i.code == code)

    def summary(self) -> str:
        return "\n".join(f"[{c.status.upper():4}] {c.name}: {c.message}" for c in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "passed": self.passed,
            "n_nodes": self.n_nodes,
            "checks": [
                {
                    "name": c.name,
                    "status": c.status,
                    "message": c.message,
                    "values": to_plain(c.values),
                }  # fmt: skip
                for c in self.checks
            ],
            "issues": [i.to_dict() for i in self.issues],
            "thresholds": to_plain(self.thresholds),
        }


class ReportBuilder:
    """Accumulates checks and issues, then freezes them into a ``NodalValidationReport``."""

    def __init__(self, stage: str = "validate_nodes") -> None:
        self.stage = stage
        self.checks: list[Check] = []
        self.issues: list[Issue] = []

    def add(
        self,
        name: str,
        status: str,
        message: str,
        *,
        issue: tuple[str, Severity] | None = None,
        measured: float | None = None,
        limit: float | None = None,
        unit: str | None = None,
        **values: Any,
    ) -> Check:
        """Append a check; ``issue=(code, severity)`` also records an ``Issue``."""
        check = Check(name, status, message, to_plain(values))
        self.checks.append(check)
        if issue is not None:
            code, severity = issue
            self.issues.append(
                Issue(
                    code=code,
                    severity=severity,
                    stage=self.stage,
                    message=message,
                    measured=measured,
                    limit=limit,
                    unit=unit,
                )
            )
        return check

    def note(self, code: str, severity: Severity, message: str, **kw: Any) -> None:
        """Record an issue without a check (informational)."""
        self.issues.append(
            Issue(code=code, severity=severity, stage=self.stage, message=message, **kw)
        )

    def build(self, thresholds: dict[str, Any], n_nodes: int) -> NodalValidationReport:
        return NodalValidationReport(tuple(self.checks), tuple(self.issues), thresholds, n_nodes)


def failure_report(
    issue: Issue, *, check: str = "file", thresholds: dict[str, Any] | None = None
) -> NodalValidationReport:
    """A report for input that could not even be checked: one failed check, one issue."""
    failed = Check(check, FAIL, issue.message, {"code": issue.code})
    return NodalValidationReport((failed,), (issue,), thresholds or {}, 0)
