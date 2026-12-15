"""STEP export and re-import check (criterion 4.10, architecture 14 section 2).

The result is written as STEP (mm), read back, and compared with the in-memory result:

- the strict predicate S1-S5 on the re-imported shape (S5 order-independent, against the
  in-memory result: STEP may renumber entities);
- equal topology counts;
- relative volume and area difference (stated integrator precision);
- the maximum vertex position difference, vertices matched by ``MapShapes`` order. The match is
  verified: if the order does not reproduce positions within the limit, vertices are matched by
  nearest neighbour instead and the method is recorded.

Passing needs vertex deviation <= ``LIMIT_MM`` (1e-6 mm) and no failing criterion; an
``inconclusive`` S4 on the re-imported shape is reported (``inconclusive``), not a failure.
Volume and area must agree within ``max(1e-6 relative, A t)`` and ``max(1e-6 relative, L t)``
with ``t`` the largest entity tolerance of the in-memory result, ``A`` its area and ``L`` its
total edge length (VS2: the STEP reader re-derives edge geometry within the entity
tolerances; a morphed aerofoil changed its volume by 6e-6 relative, a mean shift of 1e-5 mm).
The vertex comparison is exact at the vertices; it is not a distance between the surfaces
between vertices (no sampling is claimed).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..core.issues import Issue, Severity
from ..kernel import (
    ShapeHandle,
    StepWriteInfo,
    area_precision,
    edge_length,
    read_step,
    tolerance_report,
    vertex_positions,
    volume_precision,
    write_step,
)
from .strict import StrictReport, evaluate_strict

LIMIT_MM = 1e-6
MASS_REL_LIMIT = 1e-6


@dataclass(frozen=True, slots=True)
class RoundtripReport:
    passed: bool
    write: StepWriteInfo
    strict: StrictReport
    counts_equal: bool
    counts: dict[str, int]
    counts_reimported: dict[str, int]
    vertex_deviation_mm: float
    vertex_match: str  # "mapshapes_order" or "nearest_neighbour"
    volume_rel_diff: float
    area_rel_diff: float
    reasons: tuple[str, ...]
    issues: tuple[Issue, ...]
    reimported: ShapeHandle | None = None
    inconclusive: tuple[str, ...] = ()
    mass_limits: tuple[float, float] = (MASS_REL_LIMIT, MASS_REL_LIMIT)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "file": self.write.name,
            "schema": self.write.schema,
            "sha256": self.write.sha256,
            "size_bytes": self.write.size_bytes,
            "strict_S1_S5": self.strict.to_dict(),
            "counts_equal": self.counts_equal,
            "counts": self.counts,
            "counts_reimported": self.counts_reimported,
            "vertex_deviation_mm": self.vertex_deviation_mm,
            "vertex_deviation_limit_mm": LIMIT_MM,
            "vertex_match": self.vertex_match,
            "volume_rel_diff": self.volume_rel_diff,
            "area_rel_diff": self.area_rel_diff,
            "mass_rel_limit_volume_area": list(self.mass_limits),
            "reasons": list(self.reasons),
            "inconclusive_criteria": list(self.inconclusive),
        }


def _vertex_deviation(a: np.ndarray, b: np.ndarray) -> tuple[float, str]:
    if len(a) == len(b) and len(a):
        d = float(np.linalg.norm(a - b, axis=1).max())
        if d <= LIMIT_MM:
            return d, "mapshapes_order"
    if not len(a) or not len(b):
        return float("inf"), "nearest_neighbour"
    d1 = cKDTree(b).query(a)[0].max()
    d2 = cKDTree(a).query(b)[0].max()
    return float(max(d1, d2)), "nearest_neighbour"


def check_step_roundtrip(
    result: ShapeHandle, path: str | Path, *, cancel_check=None
) -> RoundtripReport:
    """Write ``result`` to ``path`` as STEP, re-import it and run the comparison."""
    info = write_step(result, path)
    back = read_step(path, stage="roundtrip").handle
    strict = evaluate_strict(
        back, result, criteria=("S1", "S2", "S3", "S4", "S5"), ordered_topology=False,
        cancel_check=cancel_check,
    )  # fmt: skip
    equal = back.index.counts == result.index.counts
    dev, how = _vertex_deviation(vertex_positions(result), vertex_positions(back))
    v0, v1 = volume_precision(result).value, volume_precision(back).value
    a0, a1 = area_precision(result).value, area_precision(back).value
    dv, da = abs(v1 - v0) / abs(v0), abs(a1 - a0) / abs(a0)
    t = tolerance_report(result).max_mm
    lim_v = max(MASS_REL_LIMIT, a0 * t / abs(v0))
    lim_a = max(MASS_REL_LIMIT, edge_length(result) * t / abs(a0))
    reasons = []
    if strict.failed():
        reasons.append(f"strict predicate failed on the re-imported shape: {strict.failed()}")
    if not equal:
        reasons.append(f"topology counts differ: {result.index.counts} vs {back.index.counts}")
    if not dev <= LIMIT_MM:
        reasons.append(f"vertex deviation {dev:.3g} mm > {LIMIT_MM:g} mm")
    if dv > lim_v or da > lim_a:
        reasons.append(f"volume/area relative difference {dv:.3g}/{da:.3g} > {lim_v:.3g}/"
                       f"{lim_a:.3g}")  # fmt: skip
    passed = not reasons
    issues = ()
    if not passed:
        issues = (
            Issue(
                "IO.STEP_ROUNDTRIP_MISMATCH", Severity.ERROR, "roundtrip", "; ".join(reasons),
                measured=dev, limit=LIMIT_MM, unit="mm",
            ),
        )  # fmt: skip
    return RoundtripReport(
        passed, info, strict, equal, result.index.counts, back.index.counts, dev, how, dv, da,
        tuple(reasons), issues, back, strict.inconclusive(), (lim_v, lim_a),
    )  # fmt: skip
