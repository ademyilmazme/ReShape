"""Per-face plans of the non-affine morph (VS3): keep an analytic face or morph it as a B-spline.

The decision of a reference face that is a plane, cylinder, cone, sphere or torus (resolves
open question A12; Phase 3 probe, ``research/prototypes/brep_update``):

keep analytic if and only if, on the **training** nodes of the face,

1. there are at least ``2 x`` as many nodes as the primitive has parameters;
2. the free refit (centred, scaled solve) converged and its parameters are identifiable: the
   Jacobian of the nodal residuals with respect to the gauge-free degrees of freedom has a
   condition number below ``COND_MAX`` (collinear nodes on a plane or a narrow band on a cone do
   not pass: the nodes are not well spread for the parameter count);
3. the maximum residual of the training nodes to the refit is at most ``0.5 tau``;
4. the converted patch lies on the nominal analytic surface and the material map (invert the
   local coordinates, evaluate on the refit) is well defined there (checked).

Held-out nodes are reported (residual, fixed-(u, v) slip) and never enter the decision. After
the geometry update the pipeline reverts a kept face whose adjacent edge or vertex measures above
``0.25 tau``; ``revert`` records each such change in the plan (``history``). Options:
``Mode3Options.preserve_parametrisation`` forces B-spline everywhere (a refit does not preserve
the fixed (u, v) of the nodes: its tangential slip is reported per face), ``keep_analytic=False``
disables the plan.

The refit is free: As-Is parameters are never constrained to the nominal ones.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.config import Mode3Options
from ..geometry.primitives import (
    COND_MAX,
    N_PARAMS,
    AnalyticFace,
    eval_primitive,
    fit_primitive,
    invert_primitive,
    primitive_distance,
)
from ..kernel import ShapeHandle
from ..kernel.analytic import read_primitive
from ..kernel.convert import NurbsModel
from .associate import Association

KEEP = "keep_analytic"
MORPH = "morph_bspline"
KEEP_FRACTION = 0.5  # max training residual of the refit, in units of tau
EDGE_SHARE = 0.25  # max adjacent edge / vertex tolerance of a kept face, in units of tau
MIN_NODES_PER_PARAMETER = 2
PARAM_CHECK_TOL_MM = 1e-6


@dataclass(frozen=True, slots=True, eq=False)
class FacePlan:
    """How one face is represented in the result."""

    face: int  # 0-based
    kind: str = MORPH
    reason: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    analytic: AnalyticFace | None = None  # the refit, when ``kind == KEEP``
    history: tuple[str, ...] = ()  # reverts after the update, in order

    def to_dict(self, face_id: str) -> dict[str, Any]:
        return {"face": face_id, "kind": self.kind, "reason": self.reason,
                "evidence": self.evidence, "history": list(self.history)}  # fmt: skip


def _bspline_plan(k: int, reason: str, **evidence: Any) -> FacePlan:
    return FacePlan(k, MORPH, reason, dict(evidence))


def _parametrisation_gap(model: NurbsModel, k: int, kind: str, prm: dict) -> float:
    """Largest deviation of the converted patch from the nominal analytic surface on a 5 x 5
    grid of its parameter box: distance to the primitive and the round trip of the material map
    (invert the local coordinates, evaluate again)."""
    p = model.patches[k]
    uu, vv = np.meshgrid(np.linspace(*p.u_range, 5), np.linspace(*p.v_range, 5), indexing="ij")
    P = p.evaluate(uu.ravel(), vv.ravel())
    u, v = invert_primitive(kind, prm, P)
    back = eval_primitive(kind, prm, u, v)
    return float(
        max(np.abs(primitive_distance(kind, prm, P)).max(), np.linalg.norm(back - P, axis=1).max())
    )


def plan_faces(
    model: NurbsModel,
    reference: ShapeHandle,
    assoc: Association,
    X: np.ndarray,
    U: np.ndarray,
    opts: Mode3Options,
    tau_mm: float,
) -> tuple[FacePlan, ...]:
    """One plan per face of ``model`` (same order as the reference faces)."""
    types = reference.index.surface_types
    plans: list[FacePlan] = []
    for k in range(len(model.patches)):
        rtype = types[k]
        if rtype not in N_PARAMS:
            plans.append(_bspline_plan(k, f"reference face is {rtype}, not analytic",
                                       reference_type=rtype))  # fmt: skip
            continue
        if opts.preserve_parametrisation:
            plans.append(_bspline_plan(k, "preserve_parametrisation forces B-spline",
                                       reference_type=rtype))  # fmt: skip
            continue
        if not opts.keep_analytic:
            plans.append(_bspline_plan(k, "keep_analytic is off", reference_type=rtype))
            continue
        plans.append(_plan_one(model, reference, assoc, X, U, k, rtype, tau_mm))
    return tuple(plans)


def _plan_one(model, reference, assoc, X, U, k, rtype, tau) -> FacePlan:
    prim = read_primitive(reference.index.face(reference.index.faces[k]))
    if prim is None:  # pragma: no cover - the index and the adaptor disagree
        return _bspline_plan(k, "frame of the reference face unreadable", reference_type=rtype)
    kind, prm = prim
    ev: dict[str, Any] = {"reference_type": kind, "tau_mm": tau,
                          "keep_limit_mm": KEEP_FRACTION * tau}  # fmt: skip
    rows = assoc.rows_of(k, training=True)
    nodes = assoc.node[rows]
    ev["n_training_nodes"] = int(len(nodes))
    ev["n_required_nodes"] = MIN_NODES_PER_PARAMETER * N_PARAMS[kind]
    if len(nodes) < ev["n_required_nodes"]:
        return FacePlan(k, MORPH, f"only {len(nodes)} training nodes for {N_PARAMS[kind]} "
                        f"parameters (need {ev['n_required_nodes']})", ev)  # fmt: skip
    gap = _parametrisation_gap(model, k, kind, prm)
    ev["parametrisation_gap_mm"] = gap
    if gap > PARAM_CHECK_TOL_MM:
        return FacePlan(k, MORPH, "converted face is not the nominal analytic surface", ev)
    fit = fit_primitive(kind, prm, X[nodes], U[nodes])
    if fit is None or not fit.converged:
        ev["notes"] = list(fit.notes) if fit is not None else ["too few nodes"]
        return FacePlan(k, MORPH, "refit did not converge", ev)
    ev.update(fit_max_mm=fit.max_error, fit_rms_mm=fit.rms_error, identifiability_cond=fit.cond,
              cond_limit=COND_MAX, node_cloud_extent_mm=fit.length)  # fmt: skip
    af = AnalyticFace(kind, prm, fit.refit)
    P0 = model.patches[k].evaluate(assoc.uv[rows, 0], assoc.uv[rows, 1])
    slip = np.linalg.norm(af.map_points(P0) - (X[nodes] + U[nodes]), axis=1)
    ev["fixed_uv_slip_max_mm"] = float(slip.max())  # tangential part a refit cannot follow
    ev["fixed_uv_slip_rms_mm"] = float(np.sqrt(np.mean(slip**2)))
    hrows = assoc.rows_of(k, training=False)
    if len(hrows):
        hn = assoc.node[hrows]
        hres = np.abs(fit.residual(X[hn] + U[hn]))
        ev.update(n_heldout_nodes=int(len(hn)), heldout_fit_max_mm=float(hres.max()),
                  heldout_fit_rms_mm=float(np.sqrt(np.mean(hres**2))))  # fmt: skip
    else:
        ev["n_heldout_nodes"] = 0
    ev["refit_change"] = {key: float(np.linalg.norm(np.asarray(fit.refit[key], float)
                                                    - np.asarray(prm[key], float)))
                          for key in prm if key in fit.refit}  # fmt: skip
    if fit.cond > COND_MAX:
        return FacePlan(k, MORPH, f"nodes do not determine the {kind} parameters "
                        f"(condition {fit.cond:.3g} > {COND_MAX:.0e})", ev)  # fmt: skip
    if fit.max_error > KEEP_FRACTION * tau:
        return FacePlan(k, MORPH, f"refit residual {fit.max_error:.3g} mm at the training nodes "
                        f"exceeds {KEEP_FRACTION} tau = {KEEP_FRACTION * tau:.3g} mm",
                        ev)  # fmt: skip
    return FacePlan(k, KEEP, f"free {kind} refit within {KEEP_FRACTION} tau at the training nodes "
                    f"(max {fit.max_error:.3g} mm)", ev, af)  # fmt: skip


def revert(
    plans: tuple[FacePlan, ...], faces: set[int], why: dict[int, str]
) -> tuple[FacePlan, ...]:
    """Plans with the given kept faces turned into B-spline faces; each change is recorded."""
    out = []
    for p in plans:
        if p.face in faces and p.kind == KEEP:
            note = f"reverted to B-spline: {why.get(p.face, 'adjacent edge/vertex over its share')}"
            out.append(FacePlan(p.face, MORPH, note, p.evidence, None, (*p.history, note)))
        else:
            out.append(p)
    return tuple(out)


def kept(plans: tuple[FacePlan, ...]) -> dict[int, AnalyticFace]:
    return {p.face: p.analytic for p in plans if p.kind == KEEP and p.analytic is not None}


__all__ = [
    "EDGE_SHARE",
    "KEEP",
    "KEEP_FRACTION",
    "MORPH",
    "FacePlan",
    "kept",
    "plan_faces",
    "revert",
]
