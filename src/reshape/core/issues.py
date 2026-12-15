"""Issues, severities, the issue-code registry and the diagnostics sink (architecture 08).

An ``Issue`` is the one record of a recoverable event, a threshold decision or a fatal
failure. Every code is ``PREFIX.NAME`` and is listed in ``CODES`` with a description and a
hint; building an ``Issue`` with an unregistered code is a programming error and raises.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum

#: Failure classes of 08 section 1, plus ``PIPELINE`` (stage orchestration, see the
#: implementation log of Phase 4).
PREFIXES = frozenset(
    {
        "INPUT",
        "UNITS",
        "NODAL",
        "TOLERANCE",
        "MESH",
        "RECOGNITION",
        "FIT",
        "TOPOLOGY",
        "BREP",
        "HEAL",
        "KERNEL",
        "VALIDATION",
        "REFERENCE",
        "MORPH",
        "RESOURCE",
        "CANCELLED",
        "INTERNAL",
        "PIPELINE",
    }
)


class Severity(Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    FATAL = "fatal"

    @property
    def rank(self) -> int:
        return _RANK[self]

    @property
    def log_level(self) -> int:
        return _LOG_LEVEL[self]


_RANK = {Severity.INFO: 0, Severity.WARNING: 1, Severity.ERROR: 2, Severity.FATAL: 3}
_LOG_LEVEL = {
    Severity.INFO: logging.INFO,
    Severity.WARNING: logging.WARNING,
    Severity.ERROR: logging.ERROR,
    Severity.FATAL: logging.CRITICAL,
}


@dataclass(frozen=True, slots=True)
class CodeInfo:
    description: str
    hint: str


CODES: dict[str, CodeInfo] = {}


def _register(code: str, description: str, hint: str) -> None:
    prefix, _, name = code.partition(".")
    if prefix not in PREFIXES or not name or code in CODES:
        raise ValueError(f"bad or duplicate issue code {code!r}")
    CODES[code] = CodeInfo(description, hint)


# -- INPUT ---------------------------------------------------------------------------------
_register(
    "INPUT.FILE_NOT_FOUND",
    "an input file does not exist or is not a file",
    "Check the path; relative paths are resolved against the working directory.",
)
_register(
    "INPUT.EMPTY_FILE",
    "an input file is empty (no data)",
    "Re-export the file; a zero-length or comment-only file carries no data.",
)
_register(
    "INPUT.UNREADABLE",
    "an input file could not be read or decoded",
    "Check file permissions and that it is a text file in UTF-8.",
)
_register(
    "INPUT.STEP_READ_FAILED",
    "the STEP reader rejected the file",
    "Check that the file is a valid STEP (AP203/AP214/AP242) file.",
)
_register(
    "INPUT.BREP_READ_FAILED",
    "the BREP or BinTools reader rejected the data",
    "The data is corrupt or was written by an incompatible OpenCascade version.",
)
_register(
    "INPUT.NO_SHAPE",
    "the file was read but contains no B-Rep geometry",
    "The STEP file may contain only assembly structure or non-solid entities.",
)
_register(
    "INPUT.STEP_UNIT_CONVERTED",
    "the STEP file is not in millimetres and was converted",
    "Informational: lengths were scaled to mm at import; the source unit is recorded.",
)
_register(
    "INPUT.WRITE_FAILED",
    "an output file could not be written",
    "Check that the output directory exists and is writable.",
)
_register(
    "INPUT.MISSING_COLUMNS",
    "the nodal file lacks required columns",
    "Provide Node ID, X, Y, Z, UX, UY, UZ (header aliases are accepted).",
)
_register(
    "INPUT.BAD_HEADER",
    "the nodal file header is ambiguous",
    "Two header names map to the same column; rename one of them.",
)
_register(
    "INPUT.RAGGED_ROWS",
    "data rows have differing numbers of columns",
    "Check the delimiter and quoting; every row needs the same number of fields.",
)
_register(
    "INPUT.NON_NUMERIC",
    "a nodal value is not a number",
    "Check for text in numeric columns or a decimal comma with a comma delimiter.",
)
_register("INPUT.NON_INTEGER_ID", "a node ID is not an integer", "Node IDs must be whole numbers.")
_register(
    "INPUT.NON_FINITE",
    "a nodal value is NaN or infinite",
    "Remove or repair the affected rows in the source FE result.",
)
_register(
    "INPUT.BAD_UNIT_FACTOR",
    "the declared unit factor is not a positive finite number",
    "Use a factor such as 1000 (metres to mm) or 25.4 (inches to mm).",
)

# -- UNITS ---------------------------------------------------------------------------------
_register(
    "UNITS.SCALE_MISMATCH",
    "node extent versus CAD extent matches a known unit factor",
    "Declare the unit conversion explicitly (unit_factor); units are never guessed.",
)
_register(
    "UNITS.SCALE_SUSPECT",
    "node extent differs from the CAD extent without a known factor",
    "The node set may cover only part of the model, or the scale is wrong.",
)
_register(
    "UNITS.DECLARED_MISMATCH",
    "the units declared in the file contradict the unit factor",
    "Set unit_factor to the value that converts the declared unit to mm.",
)
_register(
    "UNITS.UNDECLARED",
    "the nodal file declares no units",
    "Add a '# units: mm' comment line; mm is assumed.",
)
_register(
    "UNITS.FACTOR_APPLIED",
    "a user-declared unit factor was applied to the nodal data",
    "Informational: coordinates and displacements were multiplied by the factor.",
)
_register(
    "UNITS.COORDINATE_SYSTEM",
    "the nodes are offset or rotated against the CAD frame",
    "Export the nodes in the CAD global frame; no transform is applied automatically.",
)

# -- NODAL ---------------------------------------------------------------------------------
_register(
    "NODAL.DUPLICATE_IDS",
    "node IDs occur more than once",
    "Each node needs a unique ID; remove duplicate rows from the export.",
)
_register(
    "NODAL.NONPOSITIVE_IDS",
    "some node IDs are zero or negative",
    "Unusual for FE node IDs; check the export.",
)
_register(
    "NODAL.ID_GAPS",
    "node IDs are not contiguous",
    "Informational: normal when the file is a subset of an FE model.",
)
_register(
    "NODAL.OFFSET_ABOVE_TOLERANCE",
    "the nodes are not on the CAD surface",
    "The median node-to-CAD distance exceeds the pass level; check frame and mesh source.",
)
_register(
    "NODAL.FAR_NODES",
    "nodes lie far from every CAD face",
    "Too many nodes are not on the reference geometry; check the model and units.",
)
_register(
    "NODAL.UNCOVERED_FACES",
    "CAD faces have too few nodes",
    "Faces without nodes cannot be morphed from data; supply nodes on every face.",
)
_register(
    "NODAL.DISPLACEMENT_TOO_LARGE",
    "the displacement is a large fraction of the part size",
    "Implausible for a thermal or elastic field; check units and the source result.",
)
_register(
    "NODAL.DISPLACEMENT_LARGE",
    "the displacement is a notable fraction of the part size",
    "Large deformations reduce first-order transfer quality; review the field.",
)
_register(
    "NODAL.ZERO_DISPLACEMENT",
    "all displacements are zero",
    "The result is the unchanged reference; check that the right column set was exported.",
)
_register(
    "NODAL.DISPLACEMENT_OUTLIERS",
    "a few displacement magnitudes are statistical outliers",
    "Reported, not removed; inspect these nodes in the source result.",
)
_register(
    "NODAL.NEIGHBOUR_JUMP",
    "displacement jumps between connected nodes",
    "Neighbouring nodes disagree strongly; check the mesh connectivity and field.",
)
_register(
    "NODAL.SUBSET_CHECKED",
    "the proximity check used a random subset of the nodes",
    "Informational: raise max_check_nodes in the thresholds for a full check.",
)

# -- TOLERANCE, MORPH ----------------------------------------------------------------------
_register(
    "TOLERANCE.BELOW_FLOOR",
    "the target is below the achievability floor",
    "The target cannot be verified for this input; the run can end NOT_RESOLVABLE at best.",
)
_register(
    "TOLERANCE.NEAR_FLOOR",
    "the target is within 10x of the achievability floor",
    "Verification will be uncertain; consider a looser target or better-conditioned inputs.",
)
_register(
    "MORPH.SEMANTICS_UNKNOWN",
    "the field semantics were not declared",
    "State whether the field is forward, converged_inverse or reversed_approximation.",
)
_register(
    "MORPH.REVERSED_APPROXIMATION",
    "the field is a first-order reversed approximation",
    "Accuracy is limited to first order in the displacement; it is never reversed again.",
)

# -- KERNEL --------------------------------------------------------------------------------
_register(
    "KERNEL.OCC_ERROR",
    "OpenCascade raised an exception",
    "See the operation and entity ids in the message for the failing call.",
)
_register(
    "KERNEL.NOT_WRAPPED",
    "a pythonocc class or method is not wrapped",
    "The installed pythonocc-core lacks this API; this is an environment problem.",
)
_register(
    "KERNEL.NOT_DONE",
    "an OpenCascade algorithm reported IsDone() == false",
    "The builder failed without an exception; inspect the input entities.",
)
_register(
    "KERNEL.BAD_STATUS",
    "an OpenCascade call returned a failure status",
    "The status value in the message names the failure.",
)
_register(
    "KERNEL.TESSELLATION_FAILED",
    "a face could not be tessellated",
    "The face is degenerate or invalid; the reference may need repair before use.",
)

# -- PIPELINE, CANCELLED, INTERNAL ---------------------------------------------------------
_register(
    "PIPELINE.STAGE_NOT_AVAILABLE",
    "a pipeline stage is not implemented in this build",
    "Input validation ran; the morphing stages arrive in a later increment.",
)
_register(
    "CANCELLED.REQUESTED",
    "the run was cancelled on request",
    "Partial artefacts, if any, carry a 'partial_' prefix.",
)
_register(
    "INTERNAL.UNEXPECTED",
    "an unexpected exception ended the run",
    "This is a bug; the log has the traceback. Please report it with the report file.",
)


def code_info(code: str) -> CodeInfo:
    """Description and hint of a registered code (``KeyError`` if unregistered)."""
    return CODES[code]


@dataclass(frozen=True, slots=True)
class Issue:
    """One diagnostic record. ``hint`` defaults to the registry hint of the code."""

    code: str
    severity: Severity
    stage: str
    message: str
    entities: tuple[str, ...] = ()
    measured: float | None = None
    limit: float | None = None
    unit: str | None = None
    hint: str | None = None

    def __post_init__(self) -> None:
        if self.code not in CODES:
            raise ValueError(f"unregistered issue code {self.code!r}")
        if not isinstance(self.severity, Severity):
            raise TypeError("severity must be a Severity")
        if self.hint is None:
            object.__setattr__(self, "hint", CODES[self.code].hint)

    @property
    def prefix(self) -> str:
        return self.code.partition(".")[0]

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "severity": self.severity.value,
            "stage": self.stage,
            "entities": list(self.entities),
            "measured": _json_float(self.measured),
            "limit": _json_float(self.limit),
            "unit": self.unit,
            "message": self.message,
            "hint": self.hint,
        }


def _json_float(value: float | None) -> float | str | None:
    if value is None or math.isfinite(value):
        return value
    return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")


class DiagnosticsSink:
    """Collects ``Issue`` records in order and logs each once under ``reshape.diagnostics``."""

    def __init__(self, issues: Iterable[Issue] = ()) -> None:
        self._issues: list[Issue] = []
        self._log = logging.getLogger("reshape.diagnostics")
        for issue in issues:
            self.add(issue)

    def add(self, issue: Issue) -> Issue:
        self._issues.append(issue)
        self._log.log(
            issue.severity.log_level, "%s [%s] %s", issue.code, issue.stage, issue.message
        )
        return issue

    def extend(self, issues: Iterable[Issue]) -> None:
        for issue in issues:
            self.add(issue)

    @property
    def issues(self) -> tuple[Issue, ...]:
        return tuple(self._issues)

    def __len__(self) -> int:
        return len(self._issues)

    def has_at_least(self, severity: Severity) -> bool:
        return any(i.severity.rank >= severity.rank for i in self._issues)

    @property
    def has_fatal(self) -> bool:
        return self.has_at_least(Severity.FATAL)

    def with_code(self, code: str) -> tuple[Issue, ...]:
        return tuple(i for i in self._issues if i.code == code)
