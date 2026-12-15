"""Frozen, validated run configuration for Mode 3 (architecture 03, 07 section 3).

``Mode3Options`` and its parts are built from plain mappings with ``from_mapping`` (unknown
keys are rejected) and serialised with ``to_dict``; ``fingerprint`` is the configuration hash
recorded in every report. The nodal-validation thresholds (promoted from
``rsbench.deform.validate.Thresholds``) live here because the options own them.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from enum import Enum
from typing import Any

from .tolerance import ErrorBudget

DIRECTIONS = ("hot_to_cold", "cold_to_hot", "unspecified")
PROXIMITY_METHODS = ("rtree", "kdtree")


class ConfigError(ValueError):
    """Invalid configuration value or unknown key (misuse, not a run failure)."""


class FieldSemantics(Enum):
    """What the displacement field means. A recorded label, never inferred (PD-6)."""

    FORWARD = "forward"  # computed on the reference geometry
    CONVERGED_INVERSE = "converged_inverse"
    REVERSED_APPROXIMATION = "reversed_approximation"  # flagged: first-order only
    UNKNOWN = "unknown"  # allowed, reported as a warning

    @classmethod
    def parse(cls, value: FieldSemantics | str) -> FieldSemantics:
        if isinstance(value, cls):
            return value
        try:
            return cls(str(value).strip().lower())
        except ValueError:
            raise ConfigError(
                f"unknown semantics {value!r}; choose from {[m.value for m in cls]}"
            ) from None


def parse_direction(value: str) -> str:
    """Validate a direction label (``hot_to_cold``, ``cold_to_hot`` or ``unspecified``)."""
    label = str(value).strip().lower()
    if label not in DIRECTIONS:
        raise ConfigError(f"unknown direction {value!r}; choose from {list(DIRECTIONS)}")
    return label


def _number(name: str, value: Any, *, lo: float | None = None, hi: float | None = None,
            lo_open: bool = False, hi_open: bool = False) -> None:  # fmt: skip
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ConfigError(f"{name} must be a finite number, got {value!r}")
    if lo is not None and (value < lo or (lo_open and value == lo)):
        raise ConfigError(f"{name} must be {'>' if lo_open else '>='} {lo}, got {value!r}")
    if hi is not None and (value > hi or (hi_open and value == hi)):
        raise ConfigError(f"{name} must be {'<' if hi_open else '<='} {hi}, got {value!r}")


@dataclass(frozen=True, slots=True)
class NodalThresholds:
    """Thresholds of the nodal validation, mm unless stated. ``diag`` is the CAD diagonal."""

    unit_ratio_pass: tuple[float, float] = (0.8, 1.25)  # node/CAD bbox diagonal, same units
    unit_hint_rel_tol: float = 0.15  # match tolerance for known unit factors
    offset_pass_mm: float = 0.01  # median node-to-CAD distance: pass at or below ...
    offset_pass_rel: float = 1e-4  # ... or this fraction of diag, whichever is larger
    offset_fail_mm: float = 0.5  # fail above max(this, offset_fail_rel * diag)
    offset_fail_rel: float = 5e-3
    centre_offset_warn_rel: float = 1e-3  # bbox-centre shift as a fraction of diag
    axes_angle_warn_deg: float = 5.0  # principal-axes rotation; counts only if offset is not small
    node_far_mm: float = 0.5  # a node farther than max(this, node_far_rel * diag) is "far"
    node_far_rel: float = 5e-3
    far_fraction_warn: float = 0.0  # any far node warns
    far_fraction_fail: float = 0.05
    face_min_nodes: int = 1  # nodes within tolerance for a face to count as covered
    face_coverage_warn: float = 1.0  # warn below full coverage
    face_coverage_fail: float = 0.5
    disp_warn_rel: float = 0.05  # max |U| / diag
    disp_fail_rel: float = 0.5
    disp_outlier_mads: float = 10.0  # |U| beyond median + k scaled MADs is an outlier
    neighbour_jump_warn: float = 0.5  # |dU| / edge length across connectivity edges
    cad_deflection_rel: float = 5e-4  # check tessellation deflection as fraction of diag
    exact_sample: int = 20  # nodes in the exact kernel distance sample
    max_check_nodes: int = 100_000  # beyond this the proximity check uses a random subset
    proximity_method: str = "rtree"  # or "kdtree" (E9)
    seed: int = 0

    def __post_init__(self) -> None:
        a, b = self.unit_ratio_pass
        _number("unit_ratio_pass[0]", a, lo=0, lo_open=True)
        _number("unit_ratio_pass[1]", b, lo=a, lo_open=True)
        for name in ("unit_hint_rel_tol", "offset_pass_mm", "offset_pass_rel", "offset_fail_mm",
                     "offset_fail_rel", "centre_offset_warn_rel", "axes_angle_warn_deg",
                     "node_far_mm", "node_far_rel", "disp_warn_rel", "disp_fail_rel",
                     "cad_deflection_rel"):  # fmt: skip
            _number(name, getattr(self, name), lo=0)
        _number("cad_deflection_rel", self.cad_deflection_rel, lo=0, lo_open=True)
        _number("disp_outlier_mads", self.disp_outlier_mads, lo=0, lo_open=True)
        _number("neighbour_jump_warn", self.neighbour_jump_warn, lo=0)
        for name in ("far_fraction_warn", "far_fraction_fail", "face_coverage_warn",
                     "face_coverage_fail"):  # fmt: skip
            _number(name, getattr(self, name), lo=0, hi=1)
        for name in ("face_min_nodes", "exact_sample", "max_check_nodes", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ConfigError(f"{name} must be a non-negative integer, got {value!r}")
        if self.face_min_nodes < 1 or self.max_check_nodes < 1:
            raise ConfigError("face_min_nodes and max_check_nodes must be >= 1")
        if self.proximity_method not in PROXIMITY_METHODS:
            raise ConfigError(f"proximity_method must be one of {PROXIMITY_METHODS}")


@dataclass(frozen=True, slots=True)
class Mode3Options:
    """Options of a Mode 3 run. Fields used by later increments are validated now."""

    semantics: FieldSemantics = FieldSemantics.UNKNOWN
    direction: str = "unspecified"  # recorded label; vectors are never reversed (PD-6)
    holdout_fraction: float = 0.2  # nodes kept out of the fit to measure transfer error
    smoothing: float = 0.1  # control-net smoothing weight of the morph solve (E8 tuned)
    refinement_max_rounds: int = 6  # knot refinement rounds per face (unused in VS2, see 18)
    nodes_per_pole: float = 4.0  # stop refining at this node density (E8)
    coupling_weight_g0: float = 10.0  # joint edge coupling, position (E8 ``lam0``)
    coupling_weight_g1: float = 1.0  # joint edge coupling, tangent (E8 ``lam1``)
    keep_analytic: bool = True  # keep analytic faces where the target allows
    preserve_parametrisation: bool = False  # True forces B-spline everywhere (fixed (u, v) kept)
    require_certified_accuracy: bool = False  # INCONCLUSIVE counts as not successful
    unit_factor: float | None = None  # declared file-to-mm factor; None means 1 (mm)
    input_uncertainty_mm: float = 0.0  # stated precision of the nodal data
    budget: ErrorBudget = field(default_factory=ErrorBudget)
    thresholds: NodalThresholds = field(default_factory=NodalThresholds)
    seed: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "semantics", FieldSemantics.parse(self.semantics))
        object.__setattr__(self, "direction", parse_direction(self.direction))
        _number("holdout_fraction", self.holdout_fraction, lo=0, hi=0.5, hi_open=True)
        _number("smoothing", self.smoothing, lo=0)
        _number("nodes_per_pole", self.nodes_per_pole, lo=0, lo_open=True)
        _number("coupling_weight_g0", self.coupling_weight_g0, lo=0)
        _number("coupling_weight_g1", self.coupling_weight_g1, lo=0)
        _number("input_uncertainty_mm", self.input_uncertainty_mm, lo=0)
        if self.unit_factor is not None:
            _number("unit_factor", self.unit_factor, lo=0, lo_open=True)
        rounds = self.refinement_max_rounds
        if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 0:
            raise ConfigError("refinement_max_rounds must be a non-negative integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ConfigError("seed must be an integer")
        for name in ("keep_analytic", "preserve_parametrisation", "require_certified_accuracy"):
            if not isinstance(getattr(self, name), bool):
                raise ConfigError(f"{name} must be a bool")

    @property
    def effective_unit_factor(self) -> float:
        """The factor applied to file values; 1.0 unless the user declared one."""
        return 1.0 if self.unit_factor is None else float(self.unit_factor)

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> Mode3Options:
        """Build from a plain mapping; unknown keys raise ``ConfigError``."""
        return _build(
            cls,
            mapping,
            {
                "semantics": FieldSemantics.parse,
                "budget": lambda v: _build(ErrorBudget, v, {}),
                "thresholds": lambda v: _build(NodalThresholds, v, {"unit_ratio_pass": tuple}),
            },
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible dictionary; ``from_mapping(options.to_dict()) == options``."""
        return _to_plain(self)

    def fingerprint(self) -> str:
        """SHA-256 of the canonical JSON form: the configuration hash of the report."""
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _build(cls: type, mapping: Any, coerce: dict[str, Callable[[Any], Any]]) -> Any:
    if isinstance(mapping, cls):
        return mapping
    if not isinstance(mapping, Mapping):
        raise ConfigError(f"{cls.__name__} needs a mapping, got {type(mapping).__name__}")
    names = {f.name for f in fields(cls)}
    unknown = sorted(set(mapping) - names)
    if unknown:
        raise ConfigError(f"unknown {cls.__name__} key(s): {unknown}; valid keys: {sorted(names)}")
    kwargs = {k: (coerce[k](v) if k in coerce else v) for k, v in mapping.items()}
    try:
        return cls(**kwargs)
    except TypeError as exc:  # e.g. a list where a tuple of two numbers is required
        raise ConfigError(str(exc)) from exc


def _to_plain(obj: Any) -> Any:
    if hasattr(obj, "__dataclass_fields__"):
        return {f.name: _to_plain(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, tuple | list):
        return [_to_plain(v) for v in obj]
    return obj
