"""Runtime self-validation: strict solid predicate, deviation against the input, round trip."""

from .deviation import (
    NO_CLAIM_STATEMENT,
    ConsistencyReport,
    DeviationReport,
    measure_deviation,
    morph_consistency,
)
from .roundtrip import LIMIT_MM, RoundtripReport, check_step_roundtrip
from .selfint import SIParams, independent_check
from .strict import ALL_CRITERIA, CriterionResult, StrictReport, evaluate_strict
from .summary import ValidationSummary

__all__ = [
    "ALL_CRITERIA",
    "LIMIT_MM",
    "NO_CLAIM_STATEMENT",
    "ConsistencyReport",
    "CriterionResult",
    "SIParams",
    "DeviationReport",
    "RoundtripReport",
    "StrictReport",
    "ValidationSummary",
    "check_step_roundtrip",
    "evaluate_strict",
    "independent_check",
    "measure_deviation",
    "morph_consistency",
]
