"""Distribution of a distance sample against a target (release benchmark, report 35).

``distance_summary(d, target_mm)``: maximum, RMS, P95, P99 and the share of the samples farther
than the target. The statistics describe the samples only: they are as dense as the sampling.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def distance_summary(d: Any, target_mm: float) -> dict[str, Any] | None:
    """Max, RMS, P95, P99 (mm) and the share of samples above ``target_mm``; None if empty."""
    d = np.asarray(d, dtype=float).ravel()
    d = d[np.isfinite(d)]
    if not len(d):
        return None
    return {
        "max_mm": float(d.max()),
        "rms_mm": float(np.sqrt(np.mean(d * d))),
        "p95_mm": float(np.percentile(d, 95.0)),
        "p99_mm": float(np.percentile(d, 99.0)),
        "share_above_target": float(np.mean(d > target_mm)),
        "target_mm": float(target_mm),
        "n": int(len(d)),
    }


#: product stages that build the geometry; every other stage verifies, exports or measures it
RECONSTRUCTION_STAGES = ("import", "read_mesh", "characterise", "reconstruct", "design_intent",
                         "register", "correspond", "read_nodes", "validate_nodes", "node_floor",
                         "affine_test",
                         "convert", "associate", "plan", "morph", "update")  # fmt: skip


def runtime_split(stages: Any) -> dict[str, float]:
    """Reconstruction and validation seconds from a report's stage records (repeated stages
    are summed). Validation: S1-S6, export with the STEP round trip, the deviation."""
    rec = val = 0.0
    for st in stages or ():
        s = float(st.get("seconds") or 0.0)
        if st.get("name") in RECONSTRUCTION_STAGES:
            rec += s
        else:
            val += s
    return {"reconstruction_s": rec, "validation_s": val}
