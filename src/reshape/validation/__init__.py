"""Runtime self-validation: strict solid predicate, deviation against the input, round trip."""

from .deviation import NO_CLAIM_STATEMENT, DeviationReport, measure_deviation
from .roundtrip import LIMIT_MM, RoundtripReport, check_step_roundtrip
from .strict import ALL_CRITERIA, CriterionResult, StrictReport, evaluate_strict
from .summary import ValidationSummary

__all__ = [
    "ALL_CRITERIA",
    "LIMIT_MM",
    "NO_CLAIM_STATEMENT",
    "CriterionResult",
    "DeviationReport",
    "RoundtripReport",
    "StrictReport",
    "ValidationSummary",
    "check_step_roundtrip",
    "evaluate_strict",
    "measure_deviation",
]
