"""The non-affine Mode 3 path (VS2): convert, associate, solve, update, then the shared tail.

Stages: ``convert`` (``NurbsConvert`` of a reference copy, order verified), ``associate``
(exact projection, fixed (u, v), seeded held-out split), ``morph`` (joint B-spline least
squares), ``update`` (topology-preserving geometry replacement on a copy), then
``pipeline.conclude``: strict predicate S1-S6 (S4 independent), STEP export and round trip,
deviation (nodal misfit at fixed (u, v) on the result faces, exact node-to-result distance,
edge consistency, G1 normal jumps, volume and area). The displacements are applied as given:
no code path negates or reverses them. Every face becomes a B-spline (VS3 keeps analytic types).
"""

from __future__ import annotations

import hashlib
from typing import Any

from ..core.context import RunContext
from ..core.issues import Issue, Severity
from ..core.tolerance import ToleranceContext
from ..kernel import ShapeHandle, shape_to_bytes
from ..kernel.convert import nurbs_convert
from ..kernel.update import update_geometry
from ..morph.associate import associate, nodal_misfit
from ..morph.nodal_io import NodalField
from ..morph.transfer import run_transfer
from ..validation import measure_deviation, morph_consistency
from .conclude import PathOutcome, conclude
from .job import JobLayout
from .resources import StageRecorder

MISFIT_METHOD = "nodal misfit |S_f(u_i, v_i) - (X_i + U_i)| on the result faces at fixed (u, v)"


def _sha(handle: ShapeHandle) -> str:
    return hashlib.sha256(shape_to_bytes(handle)).hexdigest()


def run_morph_path(
    reference: ShapeHandle,
    field_: NodalField,
    tc: ToleranceContext,
    ctx: RunContext,
    recorder: StageRecorder,
    layout: JobLayout | None,
    out: PathOutcome,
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

    cancel.check("morph")
    ctx.report("morph", 0.62, "solving the joint B-spline least squares")
    with recorder.stage("morph"):
        tr = run_transfer(model, assoc, field_.U, opts, cancel_check=lambda: cancel.check("morph"))
    if tr.info["n_artificial_samples"]:
        ctx.diagnostics.add(Issue("MORPH.ARTIFICIAL_SAMPLES", Severity.INFO, "morph",
                                  f"{tr.info['n_artificial_samples']} artificial sample(s) in knot "
                                  "cells without data (interpolated, not data)",
                                  measured=float(tr.info["n_artificial_samples"])))  # fmt: skip

    cancel.check("update")
    ctx.report("update", 0.66, "topology-preserving geometry update on a copy")
    with recorder.stage("update"):
        up = update_geometry(model, tr.morphed, fit_tol_mm=1e-3 * tc.target_mm)
    result = up.handle
    sha_after = _sha(reference)
    converted = sum(a != b for a, b in zip(reference.index.surface_types,
                                           result.index.surface_types, strict=True))  # fmt: skip
    ctx.diagnostics.add(Issue("MORPH.TYPES_CONVERTED", Severity.INFO, "update",
                              f"{converted} of {n_faces} face(s) changed surface type "
                              "(all faces are B-splines in VS2)"))  # fmt: skip
    out.sections["morph"] = {
        "association": summary,
        "transfer": tr.to_dict(),
        "update": up.report,
        "face_plans": [{"face": ids[p.face], "kind": p.kind, "reason": p.reason}
                       for p in tr.plans],
        "surface_types_reference": reference.index.surface_type_counts(),
        "surface_types_result": result.index.surface_type_counts(),
        "analytic_preservation": "not claimed for non-affine fields (VS3)",
        "displacements": "applied as given; never negated or reversed",
        "reference_bintools_sha256_before": sha_before,
        "reference_bintools_sha256_after": sha_after,
        "reference_unchanged": sha_before == sha_after,
    }  # fmt: skip
    if sha_before != sha_after:
        ctx.diagnostics.add(Issue("REFERENCE.MUTATED", Severity.FATAL, "update",
                                  "the BinTools checksum of the reference changed"))  # fmt: skip
        return out
    target = field_.X + field_.U

    def measure(res: ShapeHandle):
        mis = nodal_misfit(res, assoc, target)
        return measure_deviation(
            res, reference, field_.X, field_.U, None, assoc.holdout, tc,
            max_distance_nodes=th.max_check_nodes, seed=opts.seed, misfit=mis,
            misfit_method=MISFIT_METHOD, cancel_check=lambda: cancel.check("deviation"),
        )  # fmt: skip

    def extra(res: ShapeHandle) -> dict[str, Any]:
        cons = morph_consistency(res, sorted(model.g1_edges), tc)
        return {"consistency": cons.to_dict()}

    return conclude(result, reference, tc, ctx, recorder, layout, out, measure, extra)


__all__ = ["run_morph_path"]
