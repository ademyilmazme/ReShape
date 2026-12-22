"""The non-affine Mode 3 path: convert, associate, plan, morph, update, then the shared tail.

Stages: ``convert`` (``NurbsConvert`` of a reference copy, order verified), ``associate``
(exact projection, fixed (u, v), edge feet, seeded held-out split), ``plan`` (keep or morph per
face, VS3), ``morph`` (Gaun et al. 2014: vertices, edge curves, faces with shared boundaries
first, symmetric G1 correction; ``morph.transfer``), ``update`` (topology-preserving geometry
replacement on a copy), then ``pipeline.conclude``: accuracy (Gaun Eq. 21 on the B-Rep),
strict predicate S1-S6 (S4 independent), STEP export and round trip. The displacements are
applied as given: no code path negates or reverses them. A kept analytic face whose morphed
edges leave its refit reverts inside the morph (once); one whose adjacent edge or vertex
still measures above 0.25 tau after the update reverts and the morph repeats (bounded).
"""

from __future__ import annotations

import hashlib
from typing import Any

from ..core.context import RunContext
from ..core.issues import Issue, Severity
from ..core.tolerance import ToleranceContext
from ..kernel import ShapeHandle, shape_to_bytes
from ..kernel.analytic import AnalyticFaceError
from ..kernel.consistency import shape_stage
from ..kernel.convert import nurbs_convert
from ..kernel.update import invalid_faces, update_geometry
from ..morph.associate import analytic_slip, associate, node_targets
from ..morph.nodal_io import NodalField
from ..morph.plan import EDGE_SHARE, kept, plan_faces, revert
from ..morph.transfer import run_transfer
from ..surfnet.diagnose import Stage, fitting_stages, origin
from ..validation import morph_consistency
from ..validation.morph_accuracy import measure_morph_accuracy
from ..validation.motion import morph_motion
from ..validation.selfint_rel import RelativeS4
from .conclude import PathOutcome, conclude
from .job import JobLayout
from .resources import StageRecorder

MAX_REVERT_ROUNDS = 4  # bound of the revert-and-morph loop after the update (VS3)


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


def _update_round(model, tr, plans, tc, rounds):
    """One geometry update with the current plans; ``(update, bad faces, reasons)``. A round
    that has to revert is appended to ``rounds``."""
    analytic = kept(plans)
    entry: dict[str, Any] = {"round": len(rounds) + 1, "source": "edge/vertex tolerance",
                             "kept_faces": sorted(k + 1 for k in analytic)}  # fmt: skip
    try:
        up = update_geometry(model, tr.morphed, fit_tol_mm=1e-3 * tc.target_mm, analytic=analytic,
                             skeleton=tr.skeleton)  # fmt: skip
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


def _report_consistency(
    ctx: RunContext, out: PathOutcome, stages: list[Stage], ids: tuple[str, ...]
) -> None:
    """The consistency of every stage into the report, and the faces the network left open."""
    out.sections["network_consistency"] = {
        "note": "what was measured at each stage of the surface network; a finding is resolved "
                "when a later step took care of it",
        "stages": [s.to_dict() for s in stages],
        "first_unresolved": origin(stages),
    }  # fmt: skip
    left = [f for s in stages if s.name == "correction" for f in s.open()]
    if left:
        worst = max(f.measured_mm or 0.0 for f in left)
        ctx.diagnostics.add(Issue("MORPH.NETWORK_INCONSISTENT", Severity.INFO, "morph",
                                  f"{len(left)} face(s) cannot follow their shared edges within "
                                  f"the network's budgets (up to {worst:.3g} mm; "
                                  f"{left[0].detail})",
                                  tuple(ids[int(f.entity[1:]) - 1] for f in left[:20]),
                                  worst, unit="mm"))  # fmt: skip


def _entities(criterion: dict[str, Any]) -> set[str]:
    """The faces, edges and vertices an open criterion of the strict predicate names."""
    details = criterion.get("details", {})
    names = [x for key in ("entity_statuses", "free_edges", "non_manifold_edges")
             for x in details.get(key, ())]  # fmt: skip
    names += [*details.get("worst_entities", {}).values(), details.get("excess_worst_entity", "")]
    out = {n.rpartition(":")[2] for n in names if n}
    for r in details.get("relative", {}).get("reasons", ()):
        out |= {f"F{k}" for k in (*r.get("pair", ()), *([r["face"]] if "face" in r else ()))}
    return out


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
        stages = [shape_stage("reference", reference), shape_stage("converted", model.handle)]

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
                                  "training nodes follow from their boundaries and interpolated "
                                  "samples only",
                                  tuple(ids[k - 1] for k in
                                        summary["faces_without_training_nodes"][:20])))  # fmt: skip

    cancel.check("plan")
    ctx.report("plan", 0.60, "planning analytic preservation per face")
    with recorder.stage("plan"):
        plans = plan_faces(model, reference, assoc, field_.X, field_.U, opts, tc.target_mm)
    n_kept0 = len(kept(plans))

    rounds: list[dict[str, Any]] = []
    tr = None
    while True:
        cancel.check("morph")
        ctx.report("morph", 0.62, "morphing vertices, edge curves and faces (Gaun 2014)")
        before = {p.face for p in plans if p.kind == "keep_analytic"}
        with recorder.stage("morph"):
            tr = run_transfer(model, assoc, field_.U, opts, target_mm=tc.target_mm, plans=plans,
                              cancel_check=lambda: cancel.check("morph"),
                              previous=tr)  # fmt: skip
        plans = tr.plans
        edge_reverted = before - set(kept(plans))
        if edge_reverted:
            rounds.append({"round": len(rounds) + 1, "source": "morphed edges vs refit",
                           "kept_faces": sorted(k + 1 for k in before),
                           "reverted_faces": [ids[k] for k in sorted(edge_reverted)],
                           "reasons": {ids[k]: plans[k].reason for k in sorted(edge_reverted)}})
        cancel.check("update")
        ctx.report("update", 0.66, "topology-preserving geometry update on a copy")
        with recorder.stage("update"):
            up, bad, why = _update_round(model, tr, plans, tc, rounds)
        if not bad:
            break
        if sum(r.get("source") == "edge/vertex tolerance" for r in rounds) > MAX_REVERT_ROUNDS:
            bad = set(kept(plans))
            why = {k: "revert bound reached" for k in bad}
        plans = revert(plans, bad, why)
        rounds[-1]["reverted_faces"] = [ids[k] for k in sorted(bad)]
        rounds[-1]["reasons"] = {ids[k]: why[k] for k in sorted(bad)}
    result = up.handle
    analytic = kept(plans)
    stages += [*fitting_stages(tr.info["network"]), shape_stage("realized", result)]
    _report_consistency(ctx, out, stages, ids)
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
        "analytic_slip": analytic_slip(result, assoc, target, analytic),
        "surface_types_reference": reference.index.surface_type_counts(),
        "surface_types_result": result.index.surface_type_counts(),
        "analytic_preservation": "per face plan: kept where the free refit meets 0.5 tau at the "
                                 "training nodes, its morphed edges lie on the refit within "
                                 "0.25 tau and every adjacent edge/vertex stays within 0.25 tau "
                                 "after the update; the other faces are B-splines",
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
        targets = node_targets(tr.nominal, res, assoc, field_.X, field_.U, analytic,
                               tr.morphed)
        return measure_morph_accuracy(res, reference, targets, assoc.holdout, tc,
                                      cancel_check=lambda: cancel.check("deviation"))  # fmt: skip

    def extra(res: ShapeHandle) -> dict[str, Any]:
        cons = morph_consistency(res, sorted(model.g1_edges), tc)
        return {"consistency": cons.to_dict()}

    s4_rel = RelativeS4(
        "morph", model.handle, reference,
        motion_fn=lambda: morph_motion(model.handle, model.patches, tr.nominal, tr.morphed,
                                       analytic, result, periods=model.periods),
    )  # fmt: skip
    out = conclude(result, reference, tc, ctx, recorder, layout, out,
                   measure_override or measure, extra, s4_relative=s4_rel)  # fmt: skip
    found = {c["id"]: origin(stages, who)
             for c in out.sections.get("strict_validation", {}).get("criteria", ())
             if c["status"] != "pass" and (who := _entities(c))}  # fmt: skip
    out.sections["network_consistency"]["origin_of_open_criteria"] = found
    return out


__all__ = ["run_morph_path"]
