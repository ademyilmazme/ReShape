"""Reconstruction tolerances: configurable targets and an achievability floor.

No universal reconstruction tolerance is hard-coded. A benchmark run states a
*target*: an absolute tolerance, a relative tolerance (fraction of the model's
bounding-box diagonal), or both. The five named tiers are initial benchmark
targets, not guaranteed accuracies.

Whether a target is meaningful for a given input is decided by the *floor*: the
smallest deviation that the input data and the measurement can resolve. It
combines

- coordinate quantisation of the input (float32 STL stores 24 significand bits,
  so the rounding error is up to 2^-24 times the largest coordinate magnitude;
  float64 inputs are effectively exact at these scales);
- source tessellation: vertices of CAD tessellations lie on the surface, but any
  quantity evaluated between vertices inherits the chord deviation (deflection);
- stated input uncertainty (measurement noise, FE result precision, CSV digits);
- numerical conditioning: a relative floor (machine epsilon times a condition
  factor times the model size) for fits and projections;
- measurement resolution of the metric itself (sampling density, evaluation
  deflection).

Contributions are combined as a root-sum-square of independent terms, except the
quantisation bound, which is a hard bound and is added. A target below the floor
is reported as *not resolvable* rather than as a pass or a fail.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

FLOAT32_RELATIVE = 2.0**-24
FLOAT64_RELATIVE = 2.0**-53

#: Initial benchmark targets in millimetres (Phase 2 instruction, 2026-12-15).
TIERS_MM: dict[str, float] = {
    "ultra_precision": 0.001,
    "high_precision": 0.005,
    "engineering": 0.010,
    "standard": 0.050,
    "coarse": 0.100,
}


@dataclass(frozen=True)
class ToleranceTarget:
    """A requested tolerance. At least one of the two parts must be given.

    The effective value for a model of bounding-box diagonal ``diagonal_mm`` is
    the *stricter* (smaller) of the absolute value and ``relative * diagonal``,
    unless ``combine="looser"`` is chosen.
    """

    absolute_mm: float | None = None
    relative: float | None = None
    combine: str = "stricter"
    name: str = "custom"

    def __post_init__(self) -> None:
        if self.absolute_mm is None and self.relative is None:
            raise ValueError("a tolerance target needs an absolute or a relative value")
        for value in (self.absolute_mm, self.relative):
            if value is not None and not (value > 0 and math.isfinite(value)):
                raise ValueError(f"tolerance values must be positive and finite, got {value}")
        if self.combine not in ("stricter", "looser"):
            raise ValueError("combine must be 'stricter' or 'looser'")

    def value_mm(self, diagonal_mm: float) -> float:
        parts = []
        if self.absolute_mm is not None:
            parts.append(self.absolute_mm)
        if self.relative is not None:
            parts.append(self.relative * diagonal_mm)
        return min(parts) if self.combine == "stricter" else max(parts)

    @classmethod
    def tier(cls, name: str) -> ToleranceTarget:
        return cls(absolute_mm=TIERS_MM[name], name=name)


@dataclass(frozen=True)
class InputCharacteristics:
    """What is known about an input that limits the achievable accuracy."""

    max_abs_coordinate_mm: float
    diagonal_mm: float
    coordinate_precision: str = "float64"  # "float32" (binary STL) or "float64"
    deflection_mm: float = 0.0  # source tessellation chord deviation, if relevant
    input_uncertainty_mm: float = 0.0  # noise, FE precision, printed digits
    condition_factor: float = 1.0e3  # conservative default for fits/projections
    measurement_resolution_mm: float = 0.0  # sampling/evaluation error of the metric
    notes: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Floor:
    total_mm: float
    terms_mm: dict[str, float]


def floor(ch: InputCharacteristics, *, between_vertices: bool = False) -> Floor:
    """Smallest deviation the input and the metric can resolve.

    ``between_vertices`` adds the tessellation deflection, for quantities that are
    evaluated between the input vertices (area samples, facet interiors).
    """
    rel = FLOAT32_RELATIVE if ch.coordinate_precision == "float32" else FLOAT64_RELATIVE
    quantisation = rel * ch.max_abs_coordinate_mm
    conditioning = ch.condition_factor * FLOAT64_RELATIVE * ch.diagonal_mm
    terms = {
        "quantisation": quantisation,
        "conditioning": conditioning,
        "input_uncertainty": ch.input_uncertainty_mm,
        "measurement": ch.measurement_resolution_mm,
        "tessellation": ch.deflection_mm if between_vertices else 0.0,
    }
    rss = math.sqrt(sum(v * v for k, v in terms.items() if k != "quantisation"))
    return Floor(total_mm=quantisation + rss, terms_mm=terms)


@dataclass(frozen=True)
class Verdict:
    target_mm: float
    floor_mm: float
    error_mm: float
    status: str  # "pass", "fail" or "not_resolvable"


def judge(error_mm: float, target: ToleranceTarget, ch: InputCharacteristics, **kw) -> Verdict:
    """Compare a measured error with a target, honouring the achievability floor."""
    t = target.value_mm(ch.diagonal_mm)
    f = floor(ch, **kw).total_mm
    if t < f:
        status = "not_resolvable"
    else:
        status = "pass" if error_mm <= t else "fail"
    return Verdict(target_mm=t, floor_mm=f, error_mm=error_mm, status=status)


def tier_report(error_mm: float, ch: InputCharacteristics, **kw) -> dict[str, str]:
    """Status of one measured error against all named tiers."""
    return {name: judge(error_mm, ToleranceTarget.tier(name), ch, **kw).status for name in TIERS_MM}
