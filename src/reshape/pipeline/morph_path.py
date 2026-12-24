"""The non-affine Mode 3 path: convert, associate, plan, morph, update, then the shared tail.

Stages: ``convert`` (an exact B-spline copy of the reference, order verified), ``associate``
(exact projection, fixed (u, v), edge feet, seeded held-out split), ``plan`` (keep or morph per
face, VS3), ``morph`` (Gaun et al. 2014: vertices, edge curves, faces with shared boundaries
first, symmetric G1 correction; ``morph.transfer``), ``update`` (topology-preserving geometry
replacement on a copy), then ``pipeline.conclude``: accuracy (Gaun Eq. 21 on the B-Rep),
strict predicate S1-S6 (S4 independent), STEP export and round trip. The displacements are
applied as given: no code path negates or reverses them. A kept analytic face that cannot meet its
neighbours reverts inside the morph (``morph.network``); one that is itself more than 0.25 tau from
one of its edges or vertices after the update reverts and the morph repeats (bounded).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any

from ..core.context import RunContext
from ..core.issues import Issue, Severity
from ..core.tolerance import ToleranceContext
from ..kernel import ShapeHandle, shape_to_bytes
from ..kernel.analytic import AnalyticFaceError
from ..kernel.consistency import reference_stages, shape_stage
from ..kernel.convert import nurbs_convert
from ..kernel.update import invalid_faces, update_geometry
from ..morph.associate import analytic_slip, associate, node_targets
from ..morph.coverage import bare_warnings
from ..morph.nodal_io import NodalField
from ..morph.plan import EDGE_SHARE, kept, plan_faces, revert
from ..morph.transfer import run_transfer
from ..surfnet.diagnose import Stage, consistency, fitting_stages
from ..validation import morph_consistency
from ..validation.morph_accuracy import measure_morph_accuracy
from ..validation.selfint_rel import RelativeS4
from .conclude import PathOutcome, conclude, name_origins
from .job import JobLayout
from .resources import StageRecorder

MAX_REVERT_ROUNDS = 4  # bound of the revert-and-morph loop after the update (VS3)
APART_SHARE = 0.125  # of the target: what a face may be off its edge (``network``: ``budget``)
KINK_DEG = 1.0  # an angle between two faces that shows where the reference has none
INEXACT_MM = 1e-3  # a hundredth of the target: an interpolated copy that is farther off is named


def _sha(handle: ShapeHandle) -> str:
    return hashlib.sha256(shape_to_bytes(handle)).hexdigest()


def _inexact_copy(ctx: RunContext, approximated: Mapping[str, float]) -> None:
    """Name what the B-spline copy of the reference does not reproduce: an offset surface or curve
    that turns too sharply to be interpolated (``surfnet.exact``), or a trimming curve that the
    file lacks and that was projected."""
    off = sorted(((d, name) for name, d in approximated.items() if d > INEXACT_MM), reverse=True)
    if off:
        worst, name = off[0]
        names = tuple(dict.fromkeys(n.partition("/")[0] for _, n in off))
        ctx.diagnostics.add(Issue("REFERENCE.INEXACT_COPY", Severity.WARNING, "convert",
                                  f"{len(names)} face(s) or edge(s) have no exact B-spline form: "
                                  f"the copy the morph starts from is up to {worst:.3g} mm off "
                                  f"({name})", names[:20], worst, INEXACT_MM, "mm"))  # fmt: skip


def _loose_edges(ctx: RunContext, settled, target_mm: float) -> None:
    """What was done about edges that the file leaves beside their faces (``kernel.settle``), and
    how many of them stay farther off than a face may be from its edge."""
    if not settled:
        return
    limit = APART_SHARE * target_mm
    apart = [e for e, g in settled["largest_left_mm"].items() if g > limit]
    changed = settled["edges_moved"] or settled["trimming_curves_renewed"]
    if not (changed or apart or settled["given_up"]):
        return
    text = f"edges up to {settled['gap_before_max_mm']:.3g} mm from the faces they bound: "
    if changed:
        text += (
            f"{settled['edges_moved']} edge(s) moved by up to {settled['edge_move_max_mm']:.2g} "
            f"mm, {settled['trimming_curves_renewed']} trimming curve(s) put in step"
        )
    else:
        text += "none was moved" + (f": {settled['given_up']}" if settled["given_up"] else "")
    if apart:
        text += (
            f"; {len(apart)} edge(s) stay more than {limit:.3g} mm from a face they bound, up to "
            f"{settled['gap_after_max_mm']:.3g} mm"
        )
    level = Severity.WARNING if apart else Severity.INFO
    ctx.diagnostics.add(Issue("REFERENCE.LOOSE_EDGES", level, "convert", text, tuple(apart)[:20],
                              settled["gap_after_max_mm"], limit, "mm"))  # fmt: skip


def _violators(model, up, plans, tau: float) -> tuple[set[int], dict[int, str]]:
    """Kept faces that are themselves farther from one of their edges or vertices than its share of
    the target. The tolerance of an edge is that of the farther of its two faces: where the free
    face beside a kept one cannot follow, giving up the kept one does not bring it closer."""
    share, idx = EDGE_SHARE * tau, model.handle.index
    keep = set(kept(plans))
    why: dict[int, str] = {}
    for names, gaps in ((idx.edges, up.edge_gap), (idx.vertices, up.vertex_gap)):
        for (i, k), gap in sorted(gaps.items()):
            if k in keep and gap > share:
                why.setdefault(k, f"{names[i]} lies {gap:.3g} mm from it (share {share:.3g} mm)")
    return set(why), why


def _update_round(model, tr, plans, tc, rounds):
    """One geometry update with the current plans; ``(update, bad faces, reasons)``. A round
    that has to revert is appended to ``rounds``."""
    analytic = kept(plans)
    entry: dict[str, Any] = {"round": len(rounds) + 1, "source": "edges and vertices",
                             "kept_faces": sorted(k + 1 for k in analytic)}  # fmt: skip
    try:
        up = update_geometry(model, tr.morphed, tr.skeleton, fit_tol_mm=1e-3 * tc.target_mm,
                             analytic=analytic, trims=tr.trims)  # fmt: skip
    except AnalyticFaceError as exc:
        entry["failure"] = str(exc)
        rounds.append(entry)
        return None, {exc.face}, {exc.face: f"pcurve derivation failed: {exc}"}
    renewed = {k for _, k in up.report["trimming_curves_renewed"]}
    for k, face in tr.info["network"]["faces"].items():
        if k not in renewed and "gap_at_reference_trims_mm" in face:  # its new ones were refused
            face["gap_after_mm"] = face["gap_at_reference_trims_mm"]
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
    """The consistency of every stage into the report, and what the network left open."""
    out.sections["network_consistency"] = consistency(stages)
    left = [f for s in stages if s.name in ("prediction", "correction") for f in s.open()]
    if left:
        worst = max(left, key=lambda f: f.measured_mm or 0.0)
        faces = dict.fromkeys(n for f in left for n in (f.faces or (f.entity,)))
        size = worst.measured_mm or 0.0
        ctx.diagnostics.add(Issue("MORPH.NETWORK_INCONSISTENT", Severity.INFO, "morph",
                                  f"{len(faces)} face(s) miss their shared edges or their nodes "
                                  f"by more than the network allows (up to {size:.3g} mm at "
                                  f"{worst.entity}: {worst.detail})",
                                  tuple(ids[int(n[1:]) - 1] for n in list(faces)[:20]),
                                  size, unit="mm"))  # fmt: skip


def _report_kinks(ctx: RunContext, jump_deg: Mapping[str, float]) -> None:
    """Say so where faces that go over smoothly in the reference meet at an angle in the result.
    That is no fault of the result by any of its tolerances, and it shows on a polished part."""
    over = sorted((e for e, x in jump_deg.items() if x > KINK_DEG), key=lambda e: -jump_deg[e])
    if over:
        most = jump_deg[over[0]]
        ctx.diagnostics.add(Issue("MORPH.SMOOTH_EDGE_KINKED", Severity.WARNING, "deviation",
                                  f"{len(over)} of {len(jump_deg)} edges that are smooth in the "
                                  f"reference have a kink above {KINK_DEG:g} degree in the result "
                                  f"(up to {most:.3g} degrees)", tuple(over[:20]), most, KINK_DEG,
                                  "deg"))  # fmt: skip


#: What the stages say of an open criterion when none of them recorded a finding for the entities
#: it names: that is no proof that they are consistent.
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
        _inexact_copy(ctx, model.approximated)
        _loose_edges(ctx, model.settled, tc.target_mm)
        share = EDGE_SHARE * tc.target_mm
        stages = reference_stages(reference, model.handle, share)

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
    ctx.diagnostics.extend(bare_warnings(field_.validation, "associate"))
    if summary["faces_without_training_nodes"]:  # the large ones of them have a warning
        ctx.diagnostics.add(Issue("MORPH.FACES_WITHOUT_NODES", Severity.INFO, "associate",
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
            rounds.append({"round": len(rounds) + 1, "source": "the surface network",
                           "kept_faces": sorted(k + 1 for k in before),
                           "reverted_faces": [ids[k] for k in sorted(edge_reverted)],
                           "reasons": {ids[k]: plans[k].reason for k in sorted(edge_reverted)}})
        cancel.check("update")
        ctx.report("update", 0.66, "topology-preserving geometry update on a copy")
        with recorder.stage("update"):
            up, bad, why = _update_round(model, tr, plans, tc, rounds)
        if not bad:
            break
        if sum(r.get("source") == "edges and vertices" for r in rounds) > MAX_REVERT_ROUNDS:
            bad = set(kept(plans))
            why = {k: "revert bound reached" for k in bad}
        plans = revert(plans, bad, why)
        rounds[-1]["reverted_faces"] = [ids[k] for k in sorted(bad)]
        rounds[-1]["reasons"] = {ids[k]: why[k] for k in sorted(bad)}
    result = up.handle
    analytic = kept(plans)
    stages += [*fitting_stages(tr.info["network"]),
               shape_stage("realized", result, model.handle, share)]  # fmt: skip
    _report_consistency(ctx, out, stages, ids)
    if tr.info["n_artificial_samples"]:
        ctx.diagnostics.add(Issue("MORPH.ARTIFICIAL_SAMPLES", Severity.INFO, "morph",
                                  f"{tr.info['n_artificial_samples']} artificial sample(s) in knot "
                                  "cells without data (values of the node field, not data)",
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
        "converted_reference": {
            "note": "the B-spline copy of the reference the morph starts from (the reference "
                    "stays as it is): exact forms; offset surfaces and curves interpolated; "
                    "pcurves that contradicted their edge by more than its tolerance projected "
                    "again; edges the file leaves beside their faces put where the faces meet",
            "approximated_mm": dict(model.approximated),
            "re_projected": {k: dict(v) for k, v in model.repaired_pcurves.items()},
            "settled": dict(model.settled),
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
                                 "training nodes, it meets its kept neighbours after a joint "
                                 "change within its fit, and it lies within 0.25 tau of each of "
                                 "its edges and vertices after the update; the other faces are "
                                 "B-splines",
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
        _report_kinks(ctx, cons.normal_jump_deg)
        return {"consistency": cons.to_dict()}

    s4_rel = RelativeS4("morph", model.handle, reference, refits=analytic)
    out = conclude(result, reference, tc, ctx, recorder, layout, out,
                   measure_override or measure, extra, s4_relative=s4_rel)  # fmt: skip
    name_origins(out, stages, result)
    return out


__all__ = ["run_morph_path"]
