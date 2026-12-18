"""``Status`` and ``RunResult`` (architecture 03 section 9)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from ..core.issues import Issue
from ..morph.nodal_report import NodalValidationReport
from ..validation.summary import ValidationSummary
from .report import RunReport


class Status(Enum):
    SUCCESS = "success"  # valid closed solid within the target
    # valid, verified solid whose deviation exceeds the target only locally (at most
    # ``acceptance.LOCAL_FRACTION`` of the judged points): delivered with explicit warnings
    SUCCESS_WITH_WARNINGS = "success_with_warnings"
    NOT_RESOLVABLE = "not_resolvable"  # valid solid, but target below the floor or INCONCLUSIVE
    INCONCLUSIVE = (
        "inconclusive"  # valid run, nothing fails, the strict predicate is undecided (S4)
    )
    FAILED = "failed"  # anything else; partial artefacts may exist
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class RunResult:
    """Outcome of a run. The API never raises for a failed run; it returns this."""

    status: Status
    outputs: dict[str, Path]  # "report" (json), "report_md"; later "step", "brep"
    validation: ValidationSummary
    issues: tuple[Issue, ...]
    report: RunReport
    nodal: NodalValidationReport | None = None  # nodal validation (extension of 03 section 9)

    def issues_with(self, code: str) -> tuple[Issue, ...]:
        return tuple(i for i in self.issues if i.code == code)

    @property
    def ok(self) -> bool:
        return self.status is Status.SUCCESS
