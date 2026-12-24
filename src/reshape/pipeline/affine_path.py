"""The affine exact path of the Mode 3 pipeline (VS1): test, transform, validate, export.

Stages after the nodal validation: ``affine_test``, then (affine fields only) ``transform`` and
the shared tail of ``pipeline.conclude`` (``strict_validation``, ``export`` with the STEP round
trip, ``deviation``). A field that no rigid or similarity model reproduces within the surface
budget is *non-affine*: ``out.non_affine`` is set and the pipeline continues with the
B-spline morph (``pipeline.morph_path``, VS2).

``SUCCESS`` needs the strict predicate S1-S6, the accuracy verdict at the target ``PASS`` and a
passing STEP round trip. Nothing is repaired or relaxed to reach it.
"""

from __future__ import annotations

import hashlib

from ..core.context import RunContext
from ..core.issues import Issue, Severity
from ..core.tolerance import ToleranceContext
from ..kernel import ShapeHandle, shape_to_bytes, similarity_transform
from ..kernel.consistency import reference_stages
from ..morph.affine import AffineAssessment, assess_affine
from ..morph.coverage import bare_warnings
from ..morph.nodal_io import NodalField
from ..morph.plan import EDGE_SHARE
from ..surfnet.diagnose import consistency
from ..validation import measure_deviation
from ..validation.selfint_rel import RelativeS4
from .conclude import PathOutcome, conclude, name_origins
from .job import JobLayout
from .resources import StageRecorder

AffineOutcome = PathOutcome  # VS1 name


def _sha(handle: ShapeHandle) -> str:
    return hashlib.sha256(shape_to_bytes(handle)).hexdigest()


def _fatal(ctx: RunContext, code: str, message: str, stage: str) -> None:
    ctx.diagnostics.add(Issue(code, Severity.FATAL, stage, message))


def run_affine_path(
    reference: ShapeHandle,
    field_: NodalField,
    tc: ToleranceContext,
    ctx: RunContext,
    recorder: StageRecorder,
    layout: JobLayout | None,
    out: PathOutcome,
    *,
    measure=None,
) -> PathOutcome:
    """``measure`` (Mode 2: the shape against the mesh) replaces the nodal deviation."""
    opts = ctx.config
    cancel = ctx.cancel

    cancel.check("affine_test")
    ctx.report("affine_test", 0.55, "testing the field for a rigid or similarity map")
    with recorder.stage("affine_test"):
        assessment = assess_affine(
            field_.X, field_.U, tc.surface_budget_mm,
            holdout_fraction=opts.holdout_fraction, seed=opts.seed,
        )  # fmt: skip
    out.sections["affine_test"] = assessment.to_dict()
    fit = assessment.selected
    if fit is None:
        ctx.diagnostics.add(
            Issue(
                "MORPH.NON_AFFINE_FIELD",
                Severity.INFO,
                "affine_test",
                "no rigid or similarity model reproduces the field within the surface budget "
                f"{tc.surface_budget_mm:.3g} mm"
                + (f" ({assessment.note})" if assessment.note else "")
                + "; the field goes to the B-spline morph",
            )
        )
        out.non_affine = True
        return out
    ctx.diagnostics.add(
        Issue(
            "MORPH.AFFINE_MODEL_SELECTED",
            Severity.INFO,
            "affine_test",
            f"{fit.model} fit, max nodal residual {fit.stats.max_all_mm:.3g} mm "
            f"<= budget {tc.surface_budget_mm:.3g} mm",
            measured=fit.stats.max_all_mm,
            limit=tc.surface_budget_mm,
            unit="mm",
        )
    )
    ctx.diagnostics.extend(bare_warnings(field_.validation, "affine_test"))

    cancel.check("transform")
    ctx.report("transform", 0.6, "transforming a copy of the reference")
    sha_before = _sha(reference)
    with recorder.stage("transform"):
        tr = similarity_transform(reference, fit.rotation, fit.scale, fit.translation)
    sha_after = _sha(reference)
    result = tr.handle
    preserved = result.index.surface_types == reference.index.surface_types
    changed = [
        {"face": f, "before": b, "after": a}
        for f, b, a in zip(
            reference.index.faces, reference.index.surface_types, result.index.surface_types,
            strict=True,
        )
        if a != b
    ]  # fmt: skip
    out.sections["transform"] = {
        "method": "BRepBuilderAPI_Transform (gp_Trsf) on a deep copy",
        "model": fit.model,
        "applied_matrix": tr.matrix.tolist(),
        "applied_translation_mm": tr.translation.tolist(),
        "surface_types_preserved": preserved,
        "surface_type_changes": changed,
        "surface_types": result.index.surface_type_counts(),
        "reference_bintools_sha256_before": sha_before,
        "reference_bintools_sha256_after": sha_after,
        "reference_unchanged": sha_before == sha_after,
    }
    if sha_before != sha_after:
        _fatal(ctx, "REFERENCE.MUTATED", "the BinTools checksum of the reference changed",
               "transform")  # fmt: skip
        return out
    if not preserved:
        ctx.diagnostics.add(
            Issue(
                "MORPH.SURFACE_TYPE_CHANGED",
                Severity.WARNING,
                "transform",
                f"{len(changed)} face(s) changed surface type under a similarity map",
                tuple(c["face"] for c in changed[:20]),
            )  # fmt: skip
        )

    # a rigid motion carries along what the file leaves open
    stages = reference_stages(reference, result, EDGE_SHARE * tc.target_mm, "transformed")
    out.sections["network_consistency"] = consistency(stages)
    out = conclude(
        result, reference, tc, ctx, recorder, layout, out,
        measure=measure or (lambda res: _affine_deviation(res, reference, field_, tr,
                                                          assessment, fit.scale, tc, ctx)),
        s4_relative=RelativeS4("similarity", reference, reference, similarity=tr.matrix),
    )  # fmt: skip
    name_origins(out, stages, result)
    return out


def _affine_deviation(result, reference, field_, tr, assessment: AffineAssessment, scale: float,
                      tc: ToleranceContext, ctx: RunContext):  # fmt: skip
    """Every node is projected, however many there are (0.1 to 0.7 ms each): of the largest distance
    a subset gives no upper bound, and without one no target is met."""
    return measure_deviation(
        result, reference, field_.X, field_.U, tr.apply(field_.X), assessment.holdout, tc,
        max_distance_nodes=field_.n, det_a=scale**3,
        cancel_check=lambda: ctx.cancel.check("deviation"),
    )  # fmt: skip


__all__ = ["AffineOutcome", "PathOutcome", "run_affine_path"]
