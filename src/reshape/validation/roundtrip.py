"""STEP export and re-import check (criterion 4.10, architecture 14 section 2).

The result is written as STEP (mm), read back, and compared with the in-memory result:

- the strict predicate S1-S5 on the re-imported shape (S5 order-independent, against the
  in-memory result: STEP may renumber entities);
- equal topology counts;
- relative volume and area difference (stated integrator precision);
- the maximum vertex position difference, vertices matched by ``MapShapes`` order. The match is
  verified: if the order does not reproduce positions within the limit, vertices are matched by
  nearest neighbour instead and the method is recorded.

Passing needs vertex deviation <= ``LIMIT_MM`` (1e-6 mm). The vertex comparison is exact at the
vertices; it is not a distance between the surfaces between vertices (no sampling is claimed).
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
    read_step,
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
            "mass_rel_limit": MASS_REL_LIMIT,
            "reasons": list(self.reasons),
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


def check_step_roundtrip(result: ShapeHandle, path: str | Path) -> RoundtripReport:
    """Write ``result`` to ``path`` as STEP, re-import it and run the comparison."""
    info = write_step(result, path)
    back = read_step(path, stage="roundtrip").handle
    strict = evaluate_strict(
        back, result, criteria=("S1", "S2", "S3", "S4", "S5"), ordered_topology=False
    )
    equal = back.index.counts == result.index.counts
    dev, how = _vertex_deviation(vertex_positions(result), vertex_positions(back))
    v0, v1 = volume_precision(result).value, volume_precision(back).value
    a0, a1 = area_precision(result).value, area_precision(back).value
    dv, da = abs(v1 - v0) / abs(v0), abs(a1 - a0) / abs(a0)
    reasons = []
    if not strict.passed:
        reasons.append(f"strict predicate failed on the re-imported shape: {strict.failed()}")
    if not equal:
        reasons.append(f"topology counts differ: {result.index.counts} vs {back.index.counts}")
    if not dev <= LIMIT_MM:
        reasons.append(f"vertex deviation {dev:.3g} mm > {LIMIT_MM:g} mm")
    if dv > MASS_REL_LIMIT or da > MASS_REL_LIMIT:
        reasons.append(f"volume/area relative difference {dv:.3g}/{da:.3g} > {MASS_REL_LIMIT:g}")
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
        tuple(reasons), issues, back,
    )  # fmt: skip
