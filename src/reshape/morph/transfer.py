"""Mode 3 non-affine transfer (VS2): converted faces + associated nodes -> morphed B-splines.

Steps (promoted from ``research/prototypes/morphing/morph.py``, configuration ``edge='J'``,
``analytic='convert'``; see ``morph.solve`` for the reviewed changes):

1. per face plan: every face is morphed as a B-spline in VS2 (``FacePlan.kind == "bspline"``).
   The plan is the hook for VS3, which may keep an analytic type where the target allows;
2. each converted patch is clamped and raised to degree 3 and refined (exact knot insertion)
   to about ``nodes_per_pole`` training nodes per pole (cap 40 spans per direction);
3. empty knot cells get artificial samples (flagged, not data);
4. one joint least-squares problem with smoothing, G0 rows on every shared edge and seam and
   G1 rows on nominally G1 edges (``morph.solve.solve_joint``).

The (u, v) of the nodes are fixed; weights are fixed; the displacements are used as given
(never negated or reversed). ``ctx.cancel`` is checked between faces and stages.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.config import Mode3Options
from ..geometry.bspline import Patch, clamp_and_elevate, refine_to_spans
from ..kernel.convert import EdgeSamples, NurbsModel, edge_samples
from .associate import Association
from .solve import FaceProblem, artificial_samples, pole_ties, solve_joint, target_spans

MIN_DEGREE = 3  # E8: degree elevation to 3 before refinement
MAX_SPANS = 40  # E8 ``max_spans``
N_EDGE_SAMPLES = 25  # E8 ``n_edge_samples``


@dataclass(frozen=True, slots=True)
class FacePlan:
    """How one face is represented in the result. VS2: always ``bspline`` (VS3 hook)."""

    face: int
    kind: str = "bspline"
    reason: str = "non-affine field: every face is converted and morphed as a B-spline (VS2)"


@dataclass(frozen=True, slots=True, eq=False)
class TransferResult:
    plans: tuple[FacePlan, ...]
    nominal: tuple[Patch, ...]  # refined nominal patches (same surfaces as the reference)
    morphed: tuple[Patch, ...]  # nominal poles + displacement
    edges: tuple[EdgeSamples, ...]
    info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.info)


def _plans(model: NurbsModel) -> tuple[FacePlan, ...]:
    return tuple(FacePlan(k) for k in range(len(model.patches)))


def run_transfer(
    model: NurbsModel,
    assoc: Association,
    U: np.ndarray,
    opts: Mode3Options,
    *,
    cancel_check: Callable[[], None] | None = None,
) -> TransferResult:
    """Morph every face of ``model`` with the training rows of ``assoc``."""
    U = np.asarray(U, float)
    plans = _plans(model)
    problems: list[FaceProblem] = []
    faces_info = []
    for plan in plans:
        if cancel_check is not None:
            cancel_check()
        k = plan.face
        rows = assoc.rows_of(k, training=True)
        uv, Uk = assoc.uv[rows], U[assoc.node[rows]]
        base = clamp_and_elevate(model.patches[k], MIN_DEGREE)
        tu, tv = target_spans(base, len(rows), opts.nodes_per_pole, MAX_SPANS)
        patch = refine_to_spans(base, tu, tv)
        art_uv, art_U = artificial_samples(patch, uv, Uk)
        red = pole_ties(patch)
        problems.append(FaceProblem(k, patch, red, uv, Uk, art_uv, art_U))
        faces_info.append({
            "face": k + 1, "plan": plan.kind, "degree": [patch.p, patch.q],
            "poles": [patch.nu, patch.nv], "spans": list(patch.spans),
            "n_training_rows": int(len(rows)), "n_artificial": int(len(art_uv)),
            "n_tied_unknowns": int(red.max()) + 1,
        })  # fmt: skip
    edges = edge_samples(model, N_EDGE_SAMPLES)
    if cancel_check is not None:
        cancel_check()
    dps, solver = solve_joint(
        problems, edges, smoothing=opts.smoothing, lam0=opts.coupling_weight_g0,
        lam1=opts.coupling_weight_g1, cancel_check=cancel_check,
    )  # fmt: skip
    nominal = tuple(pr.patch for pr in problems)
    morphed = tuple(pr.patch.with_poles(pr.patch.poles + dp) for pr, dp in
                    zip(problems, dps, strict=True))  # fmt: skip
    info = {
        "method": "joint least squares of pole displacements, fixed (u, v) and weights "
                  "(E8 configuration J/convert)",
        "parameters": {"smoothing": opts.smoothing, "nodes_per_pole": opts.nodes_per_pole,
                       "lam0_g0": opts.coupling_weight_g0, "lam1_g1": opts.coupling_weight_g1,
                       "min_degree": MIN_DEGREE, "max_spans": MAX_SPANS,
                       "edge_samples": N_EDGE_SAMPLES},
        "n_faces": len(plans),
        "face_plans": {"bspline": len(plans)},
        "n_artificial_samples": int(sum(len(p.art_uv) for p in problems)),
        "artificial_samples_note": "centres of knot cells without data, interpolated from "
                                   "the data; they are not data and carry no accuracy claim",
        "n_edges_coupled": len(edges),
        "n_g1_edges": int(sum(e.g1 for e in edges)),
        "solver": solver,
        "faces": faces_info,
    }  # fmt: skip
    return TransferResult(plans, nominal, morphed, tuple(edges), info)


__all__ = ["FacePlan", "TransferResult", "run_transfer"]
