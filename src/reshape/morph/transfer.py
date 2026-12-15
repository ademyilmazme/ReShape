"""Mode 3 non-affine transfer (VS2): converted faces + associated nodes -> morphed B-splines.

Steps (promoted from ``research/prototypes/morphing/morph.py``, configuration ``edge='J'``,
``analytic='convert'``; see ``morph.solve`` for the reviewed changes):

1. per face plan (``morph.plan``): a face planned ``keep_analytic`` (VS3) is not morphed; every
   other face is converted and morphed as a B-spline;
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
from .plan import KEEP, MORPH, FacePlan, kept
from .solve import (
    FaceProblem,
    artificial_samples,
    local_affine_field,
    pole_ties,
    solve_joint,
    target_spans,
)

MIN_DEGREE = 3  # E8: degree elevation to 3 before refinement
MAX_SPANS = 40  # E8 ``max_spans``
N_EDGE_SAMPLES = 25  # E8 ``n_edge_samples`` (the minimum)
EDGE_SAMPLES_PER_POLE = 3  # G0 samples per pole along the longer parameter direction (VS3)
MAX_EDGE_SAMPLES = 1200  # P5.2: 3 per pole up to 400 poles (SimJEB 459 strips: 232-253 poles)


def _translated(patch: Patch, du: float, dv: float) -> Patch:
    return Patch(patch.poles, patch.weights, patch.uknots - du, patch.vknots - dv, patch.p, patch.q)


def _restore(knots: np.ndarray, shift: float, original: np.ndarray) -> np.ndarray:
    """``knots + shift`` with every value that reproduces an original knot (up to a few ulps of
    the translation) set to that original value exactly, so the domain is the face's own."""
    out = np.asarray(knots, float) + shift
    orig = np.unique(np.asarray(original, float))
    tol = 16.0 * float(np.spacing(max(abs(shift), float(np.abs(orig).max()), 1.0)))
    j = np.clip(np.searchsorted(orig, out), 1, max(len(orig) - 1, 1))
    lo, hi = orig[j - 1], orig[np.minimum(j, len(orig) - 1)]
    near = np.where(np.abs(lo - out) <= np.abs(hi - out), lo, hi)
    return np.where(np.abs(near - out) <= tol, near, out)


def nominal_patch(patch: Patch, n_rows: int, nodes_per_pole: float) -> Patch:
    """The converted patch clamped, raised to degree ``MIN_DEGREE`` and refined to the density
    rule (exact; the same surface). The work is done in parameters translated to start at 0:
    the knot tests of ``geometry.bspline`` use absolute tolerances (1e-12), which a face whose
    parameters are far from 0 defeats (P5.2, SimJEB 192: a cylinder with v in [499946.76,
    499971.74], where rounding the end knot by one ulp made it count as an interior knot of
    multiplicity 2 > degree 1). A translation of the parameter changes no pole; the original
    knot values are restored exactly afterwards."""
    du, dv = float(patch.uknots[0]), float(patch.vknots[0])
    base = clamp_and_elevate(_translated(patch, du, dv), MIN_DEGREE)
    tu, tv = target_spans(base, n_rows, nodes_per_pole, MAX_SPANS)
    ref = refine_to_spans(base, tu, tv)
    return Patch(ref.poles, ref.weights, _restore(ref.uknots, du, patch.uknots),
                 _restore(ref.vknots, dv, patch.vknots), ref.p, ref.q)  # fmt: skip


def training_field(model: NurbsModel, assoc: Association, U: np.ndarray):
    """Local affine interpolant of the training displacements in 3D (nominal points of the
    training rows, one per node; held-out nodes never enter), for the artificial samples of
    knot cells outside a face's own data hull (``solve.artificial_samples``)."""
    tr = np.flatnonzero(~assoc.holdout[assoc.node])
    if not len(tr):
        return None
    _, first = np.unique(assoc.node[tr], return_index=True)
    rows = tr[np.sort(first)]
    P = np.empty((len(rows), 3))
    for k in np.unique(assoc.face[rows]):
        sel = assoc.face[rows] == k
        r = rows[sel]
        P[sel] = model.patches[int(k)].evaluate(assoc.uv[r, 0], assoc.uv[r, 1])
    return local_affine_field(P, U[assoc.node[rows]])


@dataclass(frozen=True, slots=True, eq=False)
class TransferResult:
    plans: tuple[FacePlan, ...]
    nominal: tuple[Patch, ...]  # refined nominal patches (same surfaces as the reference)
    morphed: tuple[Patch, ...]  # nominal poles + displacement
    edges: tuple[EdgeSamples, ...]
    info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.info)


def run_transfer(
    model: NurbsModel,
    assoc: Association,
    U: np.ndarray,
    opts: Mode3Options,
    *,
    plans: tuple[FacePlan, ...] | None = None,
    cancel_check: Callable[[], None] | None = None,
) -> TransferResult:
    """Morph the ``morph_bspline`` faces of ``model`` with the training rows of ``assoc``; faces
    planned ``keep_analytic`` are not morphed (their nominal patch is returned) and anchor the
    G0 rows of their morphed neighbours to the refitted surface."""
    U = np.asarray(U, float)
    if plans is None:
        plans = tuple(FacePlan(k, MORPH) for k in range(len(model.patches)))
    problems: list[FaceProblem] = []
    faces_info = []
    analytic = kept(plans)
    ambient = training_field(model, assoc, U)
    for plan in plans:
        if cancel_check is not None:
            cancel_check()
        k = plan.face
        if plan.kind == KEEP:
            faces_info.append({"face": k + 1, "plan": plan.kind})
            continue
        rows = assoc.rows_of(k, training=True)
        uv, Uk = assoc.uv[rows], U[assoc.node[rows]]
        patch = nominal_patch(model.patches[k], len(rows), opts.nodes_per_pole)
        art_uv, art_U = artificial_samples(patch, uv, Uk, ambient)
        red = pole_ties(patch)
        problems.append(FaceProblem(k, patch, red, uv, Uk, art_uv, art_U))
        faces_info.append({
            "face": k + 1, "plan": plan.kind, "degree": [patch.p, patch.q],
            "poles": [patch.nu, patch.nv], "spans": list(patch.spans),
            "n_training_rows": int(len(rows)), "n_artificial": int(len(art_uv)),
            "n_tied_unknowns": int(red.max()) + 1,
        })  # fmt: skip
    # the G0 rows must be denser than the poles along an edge, else the faces drift apart between
    # the samples (VS2 gap: S6 edge tolerances 3.9e-3 mm on disks with 40-span circular edges)
    poles = {pr.face: max(pr.patch.nu, pr.patch.nv) for pr in problems}
    edges = edge_samples(
        model, N_EDGE_SAMPLES,
        lambda faces: int(min(MAX_EDGE_SAMPLES, max(
            [N_EDGE_SAMPLES] + [EDGE_SAMPLES_PER_POLE * poles[f] for f in faces if f in poles]))),
    )  # fmt: skip
    if cancel_check is not None:
        cancel_check()
    dps, solver = solve_joint(
        problems, edges, smoothing=opts.smoothing, lam0=opts.coupling_weight_g0,
        lam1=opts.coupling_weight_g1, anchored=analytic,
        cancel_check=cancel_check, ambient=ambient, identify_density=opts.nodes_per_pole,
    )  # fmt: skip
    nominal_by = {pr.face: pr.patch for pr in problems}
    morphed_by = {pr.face: pr.patch.with_poles(pr.patch.poles + dp) for pr, dp in
                  zip(problems, dps, strict=True)}  # fmt: skip
    nominal = tuple(nominal_by.get(k, model.patches[k]) for k in range(len(plans)))
    morphed = tuple(morphed_by.get(k, model.patches[k]) for k in range(len(plans)))
    info = {
        "method": "joint least squares of pole displacements, fixed (u, v) and weights "
                  "(E8 configuration J/convert)",
        "parameters": {"smoothing": opts.smoothing, "nodes_per_pole": opts.nodes_per_pole,
                       "lam0_g0": opts.coupling_weight_g0, "lam1_g1": opts.coupling_weight_g1,
                       "min_degree": MIN_DEGREE, "max_spans": MAX_SPANS,
                       "edge_samples_min": N_EDGE_SAMPLES,
                       "edge_samples_per_pole": EDGE_SAMPLES_PER_POLE},
        "n_faces": len(plans),
        "face_plans": {KEEP: len(analytic), MORPH: len(plans) - len(analytic)},
        "n_artificial_samples": int(sum(len(p.art_uv) for p in problems)),
        "artificial_samples_note": "centres of knot cells without data, interpolated from "
                                   "the data; they are not data and carry no accuracy claim",
        "n_edges_coupled": len(edges),
        "n_g1_edges": int(sum(e.g1 for e in edges)),
        "solver": solver,
        "faces": faces_info,
    }  # fmt: skip
    return TransferResult(plans, nominal, morphed, tuple(edges), info)


__all__ = ["TransferResult", "run_transfer"]
