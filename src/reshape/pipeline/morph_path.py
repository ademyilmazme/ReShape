"""The non-affine Mode 3 path (VS2): convert, associate, solve, update, then the shared tail.

Stages: ``convert`` (``NurbsConvert`` of a reference copy, order verified), ``associate``
(exact projection, fixed (u, v), seeded held-out split), ``plan`` (keep or morph per face),
``morph`` (joint B-spline least
squares), ``update`` (topology-preserving geometry replacement on a copy), then
``pipeline.conclude``: strict predicate S1-S6 (S4 independent), STEP export and round trip,
deviation (nodal misfit at fixed (u, v) on the result faces, exact node-to-result distance,
edge consistency, G1 normal jumps, volume and area). The displacements are applied as given:
no code path negates or reverses them. Per-face plans (VS3, ``morph.plan``) keep analytic faces
where the free refit meets the target; a kept face whose adjacent edge or vertex measures above
0.25 tau reverts to a B-spline and the solve and update repeat (bounded, recorded).
"""

from __future__ import annotations

import hashlib
from typing import Any

from ..core.context import RunContext
from ..core.issues import Issue, Severity
from ..core.tolerance import ToleranceContext
from ..kernel import ShapeHandle, shape_to_bytes
from ..kernel.analytic import AnalyticFaceError
from ..kernel.convert import nurbs_convert
from ..kernel.update import invalid_faces, update_geometry
from ..morph.associate import analytic_slip, associate, misfit_bounds_distance, nodal_misfit
from ..morph.nodal_io import NodalField
from ..morph.plan import (
    EDGE_SHARE,
    KEEP_FRACTION,
    MORPH,
    FacePlan,
    kept,
    neighbour_violators,
    plan_faces,
    revert,
    training_misfit_by_face,
)
from ..morph.transfer import run_transfer
from ..validation import measure_deviation, morph_consistency
from ..validation.motion import morph_motion
from ..validation.selfint_rel import RelativeS4
from .conclude import PathOutcome, conclude
from .job import JobLayout
from .resources import StageRecorder

MISFIT_METHOD = (
    "nodal misfit |S_f(u_i, v_i) - (X_i + U_i)| on the result faces at fixed (u, v); "
    "on kept analytic faces the distance of the target to the refitted surface"
)
MAX_REVERT_ROUNDS = 4  # bound of the revert-and-update loop (VS3)
MAX_NEIGHBOUR_ROUNDS = 3  # bound of the neighbour-misfit reverts (VS4), counted separately


def _neighbour_round(model, assoc, field_, tr, plans, tc, ids, rounds, baseline, opts, cancel):
    """VS4 rule on training data only: revert a kept face that raises the training misfit of an
    adjacent B-spline face above 0.5 tau while the B-spline-only plan stays within 0.5 tau. The
    B-spline-only solve is run once, and only if a neighbour is above the limit."""
    limit, target = KEEP_FRACTION * tc.target_mm, field_.X + field_.U
    with_kept = training_misfit_by_face(plans, tr.morphed, assoc, target)
    keep = set(kept(plans))
    idx = model.handle.index
    edge_faces = [tuple(fs) for fs in idx.edge_faces]
    near = {f for fs in edge_faces if keep & set(fs) for f in fs if f in with_kept}
    suspects = {f: m for f, m in with_kept.items() if f in near and m > limit}
    if not suspects:
        return {}, baseline
    if baseline is None:  # same solve with every face morphed
        all_morph = tuple(FacePlan(k, MORPH) for k in range(len(plans)))
        base_tr = run_transfer(model, assoc, field_.U, opts, plans=all_morph,
                               cancel_check=lambda: cancel.check("morph"))  # fmt: skip
        baseline = training_misfit_by_face(all_morph, base_tr.morphed, assoc, target)
    why, evidence = neighbour_violators(edge_faces, plans, suspects, baseline, tc.target_mm)
    if why:
        rounds.append({"round": len(rounds) + 1, "source": "neighbour training misfit",
                       "kept_faces": sorted(k + 1 for k in keep),
                       "evidence_by_neighbour_face": {ids[int(f)]: e
                                                      for f, e in evidence.items()}})  # fmt: skip
    return why, baseline


def _sha(handle: ShapeHandle) -> str:
    return hashlib.sha256(shape_to_bytes(handle)).hexdigest()


def _violators(model, up, plans, tau: float) -> tuple[set[int], dict[int, str]]:
    """Kept faces next to an edge or vertex whose measured tolerance exceeds its share."""
    share, idx = EDGE_SHARE * tau, model.handle.index
    keep = set(kept(plans))
    bad: set[int] = set()
    why: dict[int, str] = {}
    for e, tol in up.edge_tolerance.items():
        if tol > share:
            for k in keep & set(idx.edge_faces[e]):
                bad.add(k)
                why.setdefault(k, f"edge {idx.edges[e]} tolerance {tol:.3g} mm > {share:.3g} mm")
    for v, tol in enumerate(up.vertex_tolerance):
        if tol > share:
            for k in keep & set(up.vertex_faces[v]):
                bad.add(k)
                why.setdefault(k, f"vertex {idx.vertices[v]} tolerance {tol:.3g} mm > "
                                  f"{share:.3g} mm")  # fmt: skip
    return bad, why


def _data_violators(tr, plans, tau: float, ids, rounds) -> tuple[set[int], dict[int, str]]:
    """Kept faces whose morphed neighbours' own boundary (the data-driven solve without the ties)
    lies farther than the edge share from the refit: the nodes next to the edge contradict the
    kept surface, so tying the neighbour to it would fight the data."""
    share = EDGE_SHARE * tau
    shifts = tr.info.get("solver", {}).get("anchor_shift_by_face", {})
    bad = {k for k, v in shifts.items() if v > share and k in kept(plans)}
    why = {k: f"neighbouring boundary data lie {shifts[k]:.3g} mm from the refit (> {share:.3g} mm)"
           for k in bad}  # fmt: skip
    if bad:
        rounds.append({"round": len(rounds) + 1, "kept_faces": sorted(k + 1 for k in kept(plans)),
                       "source": "boundary data vs refit"})  # fmt: skip
    return bad, why


def _update_round(model, tr, plans, tc, rounds):
    """One geometry update with the current plans; ``(update, bad faces, reasons)``. A round
    that has to revert is appended to ``rounds``."""
    analytic = kept(plans)
    entry: dict[str, Any] = {"round": len(rounds) + 1, "source": "edge/vertex tolerance",
                             "kept_faces": sorted(k + 1 for k in analytic)}  # fmt: skip
    slip = {k: float(plans[k].evidence.get("fixed_uv_slip_max_mm", 0.0)) for k in analytic}
    try:
        up = update_geometry(model, tr.morphed, fit_tol_mm=1e-3 * tc.target_mm, analytic=analytic,
                             snap_tol_mm=KEEP_FRACTION * tc.target_mm, slip_mm=slip)  # fmt: skip
    except AnalyticFaceError as exc:
        entry["failure"] = str(exc)
        rounds.append(entry)
        return None, {exc.face}, {exc.face: f"pcurve derivation failed: {exc}"}
    bad, why = _violators(model, up, plans, tc.target_mm)
    for k in invalid_faces(up.handle, set(analytic) - bad):
        bad.add(k)
        why[k] = "BRepCheck rejects the kept face (its re-derived pcurves do not form a valid wire)"
    if bad:
        entry["edge_tolerance_max_mm"] = up.report["edge_tolerance_max_mm"]
        rounds.append(entry)
    return up, bad, why


def run_morph_path(
    reference: ShapeHandle,
    field_: NodalField,
    tc: ToleranceContext,
    ctx: RunContext,
    recorder: StageRecorder,
    layout: JobLayout | None,
    out: PathOutcome,
    *,
    measure_override=None,
) -> PathOutcome:
    opts, cancel = ctx.config, ctx.cancel
    th = opts.thresholds
    sha_before = _sha(reference)

    cancel.check("convert")
    ctx.report("convert", 0.55, "converting a copy of the reference to B-splines")
    with recorder.stage("convert"):
        model = nurbs_convert(reference)

    cancel.check("associate")
    ctx.report("associate", 0.58, "associating nodes with faces (exact projection)")
    far = max(th.node_far_mm, th.node_far_rel * tc.diagonal_mm)
    with recorder.stage("associate"):
        assoc = associate(model, field_.X, holdout_fraction=opts.holdout_fraction,
                          seed=opts.seed, max_mm=far,
                          cancel_check=lambda: cancel.check("associate"))  # fmt: skip
    n_faces = len(model.patches)
    summary = assoc.summary(n_faces)
    ids = reference.index.faces
    if summary["n_unassociated"]:
        ctx.diagnostics.add(Issue("MORPH.NODES_UNASSOCIATED", Severity.WARNING, "associate",
                                  f"{summary['n_unassociated']} node(s) farther than {far:.3g} mm "
                                  "from every face take no part in the morph",
                                  measured=float(summary["n_unassociated"])))  # fmt: skip
    if summary["faces_without_training_nodes"]:
        ctx.diagnostics.add(Issue("MORPH.FACES_WITHOUT_NODES", Severity.WARNING, "associate",
                                  f"{len(summary['faces_without_training_nodes'])} face(s) without "
                                  "training nodes follow from smoothing and coupling only",
                                  tuple(ids[k - 1] for k in
                                        summary["faces_without_training_nodes"][:20])))  # fmt: skip

    cancel.check("plan")
    ctx.report("plan", 0.60, "planning analytic preservation per face")
    with recorder.stage("plan"):
        plans = plan_faces(model, reference, assoc, field_.X, field_.U, opts, tc.target_mm)
    n_kept0 = len(kept(plans))

    rounds: list[dict[str, Any]] = []
    baseline: dict[int, float] | None = None  # B-spline-only training misfit per face (lazy)
    n_neighbour = 0
    while True:
        cancel.check("morph")
        ctx.report("morph", 0.62, "solving the joint B-spline least squares")
        with recorder.stage("morph"):
            tr = run_transfer(model, assoc, field_.U, opts, plans=plans,
                              cancel_check=lambda: cancel.check("morph"))  # fmt: skip
        cancel.check("update")
        ctx.report("update", 0.66, "topology-preserving geometry update on a copy")
        bad, why = _data_violators(tr, plans, tc.target_mm, ids, rounds)
        if not bad and kept(plans) and n_neighbour < MAX_NEIGHBOUR_ROUNDS:
            with recorder.stage("neighbour_check"):
                why, baseline = _neighbour_round(model, assoc, field_, tr, plans, tc, ids,
                                                 rounds, baseline, opts, cancel)  # fmt: skip
            bad = set(why)
            n_neighbour += bool(bad)
        with recorder.stage("update"):
            up = None
            if not bad:
                up, bad, why = _update_round(model, tr, plans, tc, rounds)
        if not bad:
            break
        # bound reached: every remaining kept face reverts
        if len(rounds) - n_neighbour > MAX_REVERT_ROUNDS:
            bad = set(kept(plans))
            why = {k: "revert bound reached" for k in bad}
        plans = revert(plans, bad, why)
        rounds[-1]["reverted_faces"] = [ids[k] for k in sorted(bad)]
        rounds[-1]["reasons"] = {ids[k]: why[k] for k in sorted(bad)}
    result = up.handle
    analytic = kept(plans)
    if tr.info["n_artificial_samples"]:
        ctx.diagnostics.add(Issue("MORPH.ARTIFICIAL_SAMPLES", Severity.INFO, "morph",
                                  f"{tr.info['n_artificial_samples']} artificial sample(s) in knot "
                                  "cells without data (interpolated, not data)",
                                  measured=float(tr.info["n_artificial_samples"])))  # fmt: skip
    fallbacks = up.report.get("edge_fit_fallbacks") or {}
    if fallbacks:
        worst = max(v["deviation_at_samples_mm"] for v in fallbacks.values())
        ctx.diagnostics.add(Issue("KERNEL.EDGE_FIT_FALLBACK", Severity.WARNING, "update",
                                  f"{len(fallbacks)} edge curve(s) used a coarser interpolation "
                                  f"(deviation at the samples up to {worst:.3g} mm, part of the "
                                  "measured edge tolerance)", tuple(sorted(fallbacks))[:20],
                                  worst, tc.edge_budget_mm, "mm"))  # fmt: skip
    sha_after = _sha(reference)
    converted = sum(a != b for a, b in zip(reference.index.surface_types,
                                           result.index.surface_types, strict=True))  # fmt: skip
    ctx.diagnostics.add(Issue("MORPH.TYPES_CONVERTED", Severity.INFO, "update",
                              f"{converted} of {n_faces} face(s) changed surface type "
                              f"({len(analytic)} kept analytic, {n_kept0 - len(analytic)} "
                              "reverted after planning)"))  # fmt: skip
    target = field_.X + field_.U
    out.sections["morph"] = {
        "association": summary,
        "converted_pcurves": {
            "note": "pcurves of the NurbsConvert copy (never the reference): the reference's own "
                    "pcurve put back on unchanged B-spline faces, and pcurves that contradicted "
                    "their edge by more than its reference tolerance re-projected",
            "restored_from_reference": len(model.restored_pcurves),
            "re_projected": {k: dict(v) for k, v in model.repaired_pcurves.items()},
        },
        "transfer": tr.to_dict(),
        "update": up.report,
        "face_plans": [p.to_dict(ids[p.face]) for p in plans],
        "analytic_faces": {"kept": len(analytic),
                           "total_analytic_in_reference": sum(
                               t in ("plane", "cylinder", "cone", "sphere", "torus")
                               for t in reference.index.surface_types),
                           "planned_before_update": n_kept0},  # fmt: skip
        "analytic_revert_rounds": rounds,
        "neighbour_rule": {"rounds": n_neighbour, "limit_mm": KEEP_FRACTION * tc.target_mm,
                           "bspline_only_solve_run": baseline is not None,
                           "basis": "training nodes only; held-out nodes never decide"},
        "analytic_slip": analytic_slip(result, assoc, target, analytic),
        "surface_types_reference": reference.index.surface_type_counts(),
        "surface_types_result": result.index.surface_type_counts(),
        "analytic_preservation": "per face plan: kept where the free refit meets 0.5 tau at the "
                                 "training nodes and every adjacent edge/vertex stays within "
                                 "0.25 tau; the other faces are B-splines",
        "displacements": "applied as given; never negated or reversed",
        "reference_bintools_sha256_before": sha_before,
        "reference_bintools_sha256_after": sha_after,
        "reference_unchanged": sha_before == sha_after,
    }  # fmt: skip
    if sha_before != sha_after:
        ctx.diagnostics.add(Issue("REFERENCE.MUTATED", Severity.FATAL, "update",
                                  "the BinTools checksum of the reference changed"))  # fmt: skip
        return out

    def measure(res: ShapeHandle):
        mis = nodal_misfit(res, assoc, target, analytic)
        return measure_deviation(
            res, reference, field_.X, field_.U, None, assoc.holdout, tc,
            max_distance_nodes=th.max_check_nodes, seed=opts.seed, misfit=mis,
            misfit_method=MISFIT_METHOD, cancel_check=lambda: cancel.check("deviation"),
            bounded=misfit_bounds_distance(assoc, mis, analytic),
        )  # fmt: skip

    def extra(res: ShapeHandle) -> dict[str, Any]:
        cons = morph_consistency(res, sorted(model.g1_edges), tc)
        return {"consistency": cons.to_dict()}

    s4_rel = RelativeS4(
        "morph", model.handle, reference,
        motion_fn=lambda: morph_motion(model.handle, model.patches, tr.nominal, tr.morphed,
                                       analytic, result, periods=model.periods),
    )  # fmt: skip
    return conclude(result, reference, tc, ctx, recorder, layout, out,
                    measure_override or measure, extra, s4_relative=s4_rel)  # fmt: skip


__all__ = ["run_morph_path"]
