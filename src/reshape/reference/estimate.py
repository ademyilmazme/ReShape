"""Mode 2 numerics: sample spacing, mesh support per face, the estimated nodal field and the
shape measure (two-sided distance between a result and the mesh, sampled both ways)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..core.config import FieldSemantics
from ..core.tolerance import TIERS_MM, Measurement, ToleranceContext, Verdict, judge
from ..kernel import BRepDistance, ShapeHandle, area
from ..kernel.sampling import area_samples, local_maxima
from ..mesh import TriangleIndex
from ..mesh.stl import StlMesh
from ..morph.nodal_io import FileSource, NodalField

MAX_SAMPLES = 60_000  # reference samples (tessellation vertices)
MAX_STL_CHECK = 30_000  # mesh vertices checked against the result (exact B-Rep distance)
PEAKS = 48  # largest result-to-mesh samples refined to their local maxima
MAX_DISTANCE_REL = 0.05  # correspondence search radius, relative to the model diagonal
MISMATCH_SHARE = 0.2  # a face with less support than this is a topology mismatch
WEAK_SHARE = 0.8  # below this a face's support is reported


@dataclass(frozen=True, slots=True)
class ShapeDeviation:
    """Two-sided distance between the result and the mesh (sampled in both directions)."""

    mesh_to_result: Measurement
    result_to_mesh: Measurement
    combined: Measurement
    verdict: Verdict
    tier_verdicts: dict[str, Verdict]
    over_fraction: float | None = None  # share of samples above the target (larger direction)

    def to_dict(self) -> dict[str, Any]:
        def m(x: Measurement) -> dict[str, Any]:
            return {"lower_mm": x.lower_mm, "upper_mm": x.upper_mm, "basis": x.basis,
                    "method": x.method, "n_samples": x.n_samples}  # fmt: skip

        return {
            "statement": "Mode 2 claims the shape only: the result lies within the target of "
            "the mesh and the mesh within the target of the result, at the samples; no "
            "material correspondence or tangential displacement is claimed",
            "mesh_to_result": m(self.mesh_to_result),
            "result_to_mesh": m(self.result_to_mesh),
            "combined_max_error": m(self.combined),
            "verdict_at_target": self.verdict.value,
            "tier_verdicts": {k: v.value for k, v in self.tier_verdicts.items()},
            "share_of_samples_above_target": self.over_fraction,
        }


def sample_spacing(ref: ShapeHandle) -> float:
    """Sample spacing for about 300 area samples per face, 3000 to 30000 in all (the morph
    refines each face to about 4 samples per pole)."""
    n = min(30_000, max(3_000, 300 * len(ref.index.faces)))
    return max(1e-3, math.sqrt(area(ref) / n))


def shape_measure(
    stl: StlMesh,
    index: TriangleIndex,
    tolerance: Callable[[], ToleranceContext],
    h: float,
    cancel: Callable[[], None],
) -> Callable[[ShapeHandle], ShapeDeviation]:
    """The Mode 2 accuracy measure of a result; ``tolerance()`` gives the run's context."""
    rng = np.random.default_rng(0)
    V = stl.vertices
    sel = np.sort(rng.choice(len(V), MAX_STL_CHECK, replace=False)) if len(V) > MAX_STL_CHECK \
        else np.arange(len(V))  # fmt: skip

    def measure(res: ShapeHandle) -> ShapeDeviation:
        tc = tolerance()
        d1 = BRepDistance(res).distance(V[sel], cancel_check=cancel).distance
        P, _n, F = area_samples(res, h)
        if len(P) > MAX_SAMPLES:
            keep = np.sort(rng.choice(len(P), MAX_SAMPLES, replace=False))
            P, F = P[keep], F[keep]
        d2 = index.nearest(P, cancel_check=cancel).distance
        # the largest distances climbed to their local maxima on the result's faces: a sampled
        # maximum alone moved with where the samples fell (a 1e-15 change of a solid moved
        # them and flipped a verdict at the target, report 27)
        top = np.argsort(d2)[-PEAKS:]
        peaks = local_maxima(res, P[top], F[top],
                             lambda Q: index.nearest(Q, cancel_check=cancel).distance, h)
        d2 = np.concatenate([d2, peaks])
        m1 = Measurement(float(d1.max()), float(d1.max()), "estimated",
                         "mesh vertices to the result B-Rep (exact at the vertices)"
                         + ("" if len(sel) == len(V) else f", {len(sel)} of {len(V)} vertices"),
                         len(sel))  # fmt: skip
        m2 = Measurement(float(d2.max()), float(d2.max()), "estimated",
                         "result area samples, the largest climbed to local maxima, to the "
                         "mesh triangles (exact at the samples)",
                         len(P))  # fmt: skip
        mx = max(m1.upper_mm, m2.upper_mm)
        comb = Measurement(mx, mx, "estimated", "max of both directions (sampled)",
                           m1.n_samples + m2.n_samples)  # fmt: skip
        verdict = judge(comb, tc.target_mm, tc.floor_mm)
        tiers = {k: judge(comb, mm, tc.floor_for(mm)) for k, mm in TIERS_MM.items()}
        over = max(float((d1 > tc.target_mm).mean()) if len(d1) else 0.0,
                   float((d2 > tc.target_mm).mean()) if len(d2) else 0.0)  # fmt: skip
        return ShapeDeviation(m1, m2, comb, verdict, tiers, over)

    return measure


def support(labels: np.ndarray, ok: np.ndarray, n_faces: int) -> tuple[list[int], list[int]]:
    """Faces without (mismatch) or with weak mesh support: share of supported samples."""
    bad, weak = [], []
    for f in range(n_faces):
        sel = labels == f
        if sel.sum() < 4:
            continue
        s = float(ok[sel].mean())
        if s < MISMATCH_SHARE:
            bad.append(f)
        elif s < WEAK_SHARE:
            weak.append(f)
    return bad, weak


def estimated_field(
    X: np.ndarray, U: np.ndarray, ok: np.ndarray, stl: StlMesh, direction: str
) -> NodalField:
    """The estimated displacement at the supported samples as a nodal field."""
    return NodalField(
        node_ids=np.arange(1, int(ok.sum()) + 1, dtype=np.int64), X=X[ok], U=U[ok],
        unit_factor=1.0, coordinate_system="reference CAD",
        semantics=FieldSemantics.parse("forward"), direction=direction,
        source=FileSource(f"{stl.name} (estimated correspondence)", stl.sha256, stl.size_bytes,
                          "none", False, 0, (), (), {"generated": "Mode 2 correspondence"}),
    )  # fmt: skip


__all__ = ["ShapeDeviation", "estimated_field", "sample_spacing", "shape_measure", "support"]
