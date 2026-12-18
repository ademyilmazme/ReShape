"""Tolerance targets, achievability floor, measurement brackets and verdicts.

Promoted from ``benchmarks/rsbench/tolerances.py`` (Phase 2), architecture 07.
Changes: ``ToleranceTarget`` became ``ToleranceSpec`` with the named tiers of PD-3; the floor
takes the measurement term from the method that produced the number (exact kernel queries:
``hypot(8 eps64 max|x|, shape_tol)``, sampled estimates: their stated resolution) instead of a
free parameter; ``judge`` takes a ``Measurement`` bracket [LB, UB] and returns the four-valued
``Verdict`` of 07 section 2 instead of a pass/fail string; the error-budget shares and the
``ToleranceContext`` derived once per run are new. ``rsbench`` keeps its own copy so the
benchmark stays independent; the two are cross-tested.

Every stage takes its limits from the ``ToleranceContext``; no stage introduces a tolerance
constant of its own (07, preamble).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

#: Unit round-off of IEEE double precision, 2**-53 (as in rsbench).
EPS64 = 2.0**-53
#: Unit round-off of IEEE single precision (binary STL), 2**-24.
EPS32 = 2.0**-24

#: ``Precision::Confusion`` of OpenCascade, in mm (07 section 1).
KERNEL_CONFUSION_MM = 1e-7

#: Named accuracy tiers of PD-3, in millimetres.
TIERS_MM: dict[str, float] = {
    "ultra": 0.001,
    "high": 0.005,
    "engineering": 0.010,
    "standard": 0.050,
    "coarse": 0.100,
}
_TIER_ALIASES = {"ultra_precision": "ultra", "high_precision": "high"}

#: The target a run uses when none is given (0.100 mm): every stage derives its thresholds from
#: the run's target (fitting 0.5x, edges and vertices 0.25x, ``ErrorBudget``), so this is the
#: only place the default lives. Any tier or an absolute / relative target can be chosen.
DEFAULT_TIER = "coarse"
# acceptance policy (report 29): deviations above the target at no more than this share of the
# judged points are local; valid geometry is then delivered with a warning, not rejected
LOCAL_FRACTION = 0.05


def _positive_finite(name: str, value: float) -> None:
    if not (isinstance(value, int | float) and math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")


@dataclass(frozen=True, slots=True)
class ToleranceSpec:
    """The user's accuracy target: absolute mm, relative to the diagonal, or both (PD-3).

    With both parts given, the *stricter* (smaller) value wins unless ``combine="looser"``.
    """

    absolute_mm: float | None = None
    relative: float | None = None
    combine: Literal["stricter", "looser"] = "stricter"
    name: str = "custom"

    def __post_init__(self) -> None:
        if self.absolute_mm is None and self.relative is None:
            raise ValueError("a tolerance needs an absolute or a relative value")
        if self.absolute_mm is not None:
            _positive_finite("absolute_mm", self.absolute_mm)
        if self.relative is not None:
            _positive_finite("relative", self.relative)
        if self.combine not in ("stricter", "looser"):
            raise ValueError("combine must be 'stricter' or 'looser'")

    @classmethod
    def tier(cls, name: str) -> ToleranceSpec:
        """One of the five named tiers (``ultra``, ``high``, ``engineering``, ``standard``,
        ``coarse``)."""
        key = _TIER_ALIASES.get(name, name)
        if key not in TIERS_MM:
            raise ValueError(f"unknown tolerance tier {name!r}; choose from {sorted(TIERS_MM)}")
        return cls(absolute_mm=TIERS_MM[key], name=key)

    def value_mm(self, diagonal_mm: float) -> float:
        """The resolved target for a model of bounding-box diagonal ``diagonal_mm``."""
        parts = []
        if self.absolute_mm is not None:
            parts.append(self.absolute_mm)
        if self.relative is not None:
            parts.append(self.relative * diagonal_mm)
        return min(parts) if self.combine == "stricter" else max(parts)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "absolute_mm": self.absolute_mm,
            "relative": self.relative,
            "combine": self.combine,
        }


@dataclass(frozen=True, slots=True)
class InputCharacteristics:
    """What is known about the inputs of a run that limits the resolvable accuracy."""

    max_abs_coordinate_mm: float
    diagonal_mm: float
    coordinate_epsilon: float = EPS64  # EPS32 for float32 (binary STL) inputs
    input_uncertainty_mm: float = 0.0  # stated noise, FE result precision, printed digits
    tessellation_deflection_mm: float | None = None
    condition_factor: float = 1.0e3  # kappa: conservative conditioning of fits and projections
    shape_tolerance_mm: float = 0.0  # largest entity tolerance of the reference B-Rep

    def __post_init__(self) -> None:
        for name in (
            "max_abs_coordinate_mm",
            "diagonal_mm",
            "input_uncertainty_mm",
            "shape_tolerance_mm",
        ):
            value = getattr(self, name)
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
        if not (math.isfinite(self.coordinate_epsilon) and self.coordinate_epsilon > 0):
            raise ValueError("coordinate_epsilon must be positive and finite")


@dataclass(frozen=True, slots=True)
class Floor:
    """The achievability floor ``f`` and its components (07 section 2)."""

    total_mm: float
    terms_mm: dict[str, float] = field(default_factory=dict)


def floor(
    ch: InputCharacteristics,
    *,
    method: Literal["exact", "sampled"] = "exact",
    measurement_resolution_mm: float = 0.0,
) -> Floor:
    """Smallest deviation the input and the measurement method can resolve.

    ``f = eps_c max|x| + sqrt((kappa eps64 D)^2 + sigma_in^2 + r_meas^2 + delta_tess^2)``.

    For ``method="exact"`` (kernel queries) ``r_meas = hypot(8 eps64 max|x|, shape_tol)`` and
    ``delta_tess = 0``. For ``method="sampled"`` the caller supplies the certified or stated
    resolution of the estimate and the tessellation deflection enters.
    """
    quantisation = ch.coordinate_epsilon * ch.max_abs_coordinate_mm
    conditioning = ch.condition_factor * EPS64 * ch.diagonal_mm
    if method == "exact":
        r_meas = math.hypot(8.0 * EPS64 * ch.max_abs_coordinate_mm, ch.shape_tolerance_mm)
        tess = 0.0
    elif method == "sampled":
        if not (math.isfinite(measurement_resolution_mm) and measurement_resolution_mm >= 0):
            raise ValueError("measurement_resolution_mm must be finite and >= 0")
        r_meas = measurement_resolution_mm
        tess = ch.tessellation_deflection_mm or 0.0
    else:
        raise ValueError("method must be 'exact' or 'sampled'")
    terms = {
        "quantisation": quantisation,
        "conditioning": conditioning,
        "input_uncertainty": ch.input_uncertainty_mm,
        "measurement": r_meas,
        "tessellation": tess,
    }
    rss = math.sqrt(sum(v * v for k, v in terms.items() if k != "quantisation"))
    return Floor(total_mm=quantisation + rss, terms_mm=terms)


class Verdict(Enum):
    """Outcome of comparing a measured bracket with a target (07 section 2)."""

    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"
    NOT_RESOLVABLE = "not_resolvable"


@dataclass(frozen=True, slots=True)
class Measurement:
    """A measured maximum error as a bracket [LB, UB] with its provenance."""

    lower_mm: float
    upper_mm: float  # may be +inf when no upper bound is known
    basis: Literal["exact", "bounded", "estimated"]
    method: str
    n_samples: int

    def __post_init__(self) -> None:
        if self.basis not in ("exact", "bounded", "estimated"):
            raise ValueError("basis must be 'exact', 'bounded' or 'estimated'")
        if math.isnan(self.lower_mm) or math.isnan(self.upper_mm):
            raise ValueError("measurement bounds must not be NaN")
        if not (0.0 <= self.lower_mm <= self.upper_mm):
            raise ValueError(f"need 0 <= LB <= UB, got [{self.lower_mm}, {self.upper_mm}]")
        if self.n_samples < 0:
            raise ValueError("n_samples must be >= 0")

    @classmethod
    def exact(cls, value_mm: float, method: str, n_samples: int = 0) -> Measurement:
        """A value without bracket width (LB = UB), e.g. an exact kernel evaluation."""
        return cls(value_mm, value_mm, "exact", method, n_samples)


def judge(measurement: Measurement, target_mm: float, floor_mm: float) -> Verdict:
    """The interval rule of 07 section 2.

    ``NOT_RESOLVABLE`` if the target is below the floor (checked first: below the floor neither
    a pass nor a fail is meaningful); ``FAIL`` if LB > target; ``PASS`` if UB <= target;
    otherwise ``INCONCLUSIVE``.
    """
    _positive_finite("target_mm", target_mm)
    if not (math.isfinite(floor_mm) and floor_mm >= 0):
        raise ValueError(f"floor_mm must be finite and >= 0, got {floor_mm!r}")
    if target_mm < floor_mm:
        return Verdict.NOT_RESOLVABLE
    if measurement.lower_mm > target_mm:
        return Verdict.FAIL
    if measurement.upper_mm <= target_mm:
        return Verdict.PASS
    return Verdict.INCONCLUSIVE


@dataclass(frozen=True, slots=True)
class ErrorBudget:
    """Shares of the target given to local decisions (07 section 3); configurable."""

    surface_share: float = 0.5  # surface representation (fit and morph residual)
    edge_share: float = 0.25  # edge and vertex consistency (entity tolerances)

    def __post_init__(self) -> None:
        for name in ("surface_share", "edge_share"):
            value = getattr(self, name)
            if not (math.isfinite(value) and 0 < value <= 1):
                raise ValueError(f"{name} must be in (0, 1], got {value!r}")
        if self.surface_share + self.edge_share > 1.0 + 1e-12:
            raise ValueError("surface_share + edge_share must not exceed 1")

    @property
    def reserve_share(self) -> float:
        return max(0.0, 1.0 - self.surface_share - self.edge_share)


@dataclass(frozen=True, slots=True)
class ToleranceContext:
    """Tolerances derived once per run and passed to every stage."""

    target_mm: float
    floor_mm: float
    resolvable: bool  # target_mm >= floor_mm
    vertex_tol_mm: float  # tau_v
    budget: ErrorBudget
    angular_resolution_rad: float | None = None  # theta-hat (Mode 1)
    kernel_confusion_mm: float = KERNEL_CONFUSION_MM
    diagonal_mm: float = 0.0
    spec: ToleranceSpec | None = None
    floor_terms_mm: dict[str, float] = field(default_factory=dict)
    #: per-node floor (decision D1): reference entities whose own tolerance puts the floor above
    #: the target ("loose", id -> mm), the nodes inside their tolerance zones (indices into the
    #: nodal field; excluded from the accuracy verdict and listed) and the floor of the whole
    #: reference, used for tiers finer than the target. Empty / equal to ``floor_mm`` without D1.
    loose_entities_mm: dict[str, float] = field(default_factory=dict)
    unresolvable_nodes: tuple[int, ...] = ()
    full_floor_mm: float | None = None

    @classmethod
    def from_spec(
        cls,
        spec: ToleranceSpec,
        characteristics: InputCharacteristics,
        budget: ErrorBudget | None = None,
        *,
        angular_resolution_rad: float | None = None,
    ) -> ToleranceContext:
        """Resolve ``spec`` against the model diagonal and compute the exact-query floor."""
        budget = budget or ErrorBudget()
        target = spec.value_mm(characteristics.diagonal_mm)
        fl = floor(characteristics, method="exact")
        tau_v = max(
            KERNEL_CONFUSION_MM,
            characteristics.coordinate_epsilon * characteristics.max_abs_coordinate_mm
            + characteristics.input_uncertainty_mm,
        )
        return cls(
            target_mm=target,
            floor_mm=fl.total_mm,
            resolvable=target >= fl.total_mm,
            vertex_tol_mm=tau_v,
            budget=budget,
            angular_resolution_rad=angular_resolution_rad,
            diagonal_mm=characteristics.diagonal_mm,
            spec=spec,
            floor_terms_mm=dict(fl.terms_mm),
        )

    @property
    def surface_budget_mm(self) -> float:
        """Allowed surface representation error (default 0.5 tau)."""
        return self.budget.surface_share * self.target_mm

    @property
    def edge_budget_mm(self) -> float:
        """Allowed entity tolerance of edges and vertices (default 0.25 tau)."""
        return self.budget.edge_share * self.target_mm

    def floor_for(self, target_mm: float) -> float:
        """Floor that applies to ``target_mm``: below the run's target the loose entities count
        again (their zones were only excluded for the run's target): the whole-reference floor.
        """
        full = self.floor_mm if self.full_floor_mm is None else self.full_floor_mm
        return self.floor_mm if target_mm >= self.target_mm else full

    def resolvable_tiers(self) -> dict[str, bool]:
        """For information: which of the five named tiers are above the floor."""
        return {name: mm >= self.floor_for(mm) for name, mm in TIERS_MM.items()}
