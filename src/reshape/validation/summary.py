"""``ValidationSummary``: the validation part of a ``RunResult`` (03 section 9)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class ValidationSummary:
    """Predicate details and accuracy verdicts of a run. Empty in VS0: no result geometry
    exists yet, so no verdict is claimed."""

    verdicts: dict[str, str] = field(default_factory=dict)  # tier or target -> verdict value
    details: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {"verdicts": dict(self.verdicts), "details": dict(self.details)}
