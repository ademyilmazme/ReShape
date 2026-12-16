"""Kernel-neutral design-intent representation (architecture 03 section 6): datums, features,
relations and the recovery level. No CAD-system concepts."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

from .history import (
    FeatureHistory,
    HistoryFeature,
    Segment,
    Sketch,
    SketchPlane,
)


@dataclass(frozen=True, slots=True)
class Param:
    value: float
    unit: str
    interval: tuple[float, float]  # values compatible with the data within the tolerance
    how: str  # how it was inferred


@dataclass(frozen=True, slots=True)
class Datum:
    id: str
    kind: str  # "plane" or "axis"
    params: dict[str, Any]


@dataclass(frozen=True, slots=True)
class Relation:
    kind: str  # parallel, axis_aligned, coaxial, equal_radius
    members: tuple[str, ...]  # face ids
    value: float | None = None
    tolerance: float = 0.0
    accepted: bool = True
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Feature:
    id: str
    kind: str  # hole, fillet, pattern_circular, imported_geometry, ...
    parameters: dict[str, Param]
    inputs: tuple[str, ...]
    produces_faces: tuple[str, ...]
    verified: bool
    confidence: float


@dataclass(frozen=True, slots=True)
class FeatureGraph:
    datums: tuple[Datum, ...]
    features: tuple[Feature, ...]
    relations: tuple[Relation, ...]
    level: str  # "R2" (analytic faces) or "R3" (constraints and features verified)
    replay: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=1, default=float)


__all__ = [
    "Datum",
    "Feature",
    "FeatureGraph",
    "FeatureHistory",
    "HistoryFeature",
    "Param",
    "Relation",
    "Segment",
    "Sketch",
    "SketchPlane",
]
