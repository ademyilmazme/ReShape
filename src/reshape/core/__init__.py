"""Foundation: tolerances, issues, errors, run context and configuration.

Imports only the standard library and NumPy (architecture 02 section 3, rule 1).
"""

from .config import (
    DIRECTIONS,
    ConfigError,
    FieldSemantics,
    Mode3Options,
    NodalThresholds,
    parse_direction,
)
from .context import CancelToken, NullProgress, ProgressSink, RunContext
from .errors import (
    Cancelled,
    GeometryError,
    InputError,
    InternalError,
    KernelError,
    NotResolvableError,
    NumericalError,
    ReShapeError,
    ResourceExceeded,
    TopologyError,
    ValidationError,
)
from .issues import CODES, DiagnosticsSink, Issue, Severity
from .tolerance import (
    TIERS_MM,
    ErrorBudget,
    Floor,
    InputCharacteristics,
    Measurement,
    ToleranceContext,
    ToleranceSpec,
    Verdict,
    floor,
    judge,
)

__all__ = [
    "CODES",
    "DIRECTIONS",
    "TIERS_MM",
    "CancelToken",
    "Cancelled",
    "ConfigError",
    "DiagnosticsSink",
    "ErrorBudget",
    "FieldSemantics",
    "Floor",
    "GeometryError",
    "InputCharacteristics",
    "InputError",
    "InternalError",
    "Issue",
    "KernelError",
    "Measurement",
    "Mode3Options",
    "NodalThresholds",
    "NotResolvableError",
    "NullProgress",
    "NumericalError",
    "ProgressSink",
    "ReShapeError",
    "ResourceExceeded",
    "RunContext",
    "Severity",
    "ToleranceContext",
    "ToleranceSpec",
    "TopologyError",
    "ValidationError",
    "Verdict",
    "floor",
    "judge",
    "parse_direction",
]
