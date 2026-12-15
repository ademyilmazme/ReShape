"""The affine exact path of the Mode 3 pipeline (VS1): test, transform, validate, export.

Stages after the nodal validation: ``affine_test``, then (affine fields only) ``transform``,
``strict_validation``, ``export``, ``roundtrip`` and ``deviation``. A field that no rigid or
similarity model reproduces within the surface budget is *non-affine*: the run ends ``FAILED``
with ``PIPELINE.STAGE_NOT_AVAILABLE`` and the affine residuals in the report.

``SUCCESS`` needs the strict predicate S1-S6, the accuracy verdict at the target ``PASS`` and a
passing STEP round trip. Nothing is repaired or relaxed to reach it.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any

from ..core.context import RunContext
from ..core.errors import ReShapeError
from ..core.issues import Issue, Severity
from ..core.tolerance import ToleranceContext, Verdict
from ..kernel import ShapeHandle, shape_to_bytes, similarity_transform, write_brep
from ..morph.affine import assess_affine
from ..morph.nodal_io import NodalField
from ..validation import check_step_roundtrip, evaluate_strict, measure_deviation
from ..validation.summary import ValidationSummary
from .job import JobLayout
from .resources import StageRecorder
from .result import Status


class AffineOutcome:
    """Mutable accumulator of the affine path (status, report sections, verdicts, outputs)."""

    def __init__(self) -> None:
        self.status: Status = Status.FAILED
        self.sections: dict[str, Any] = {}
        self.verdicts: dict[str, str] = {}
        self.outputs: dict[str, Path] = {}
        self.validation: ValidationSummary = ValidationSummary()


def _sha(handle: ShapeHandle) -> str:
    return hashlib.sha256(shape_to_bytes(handle)).hexdigest()


def _fatal(ctx: RunContext, code: str, message: str, stage: str) -> None:
    ctx.diagnostics.add(Issue(code, Severity.FATAL, stage, message))


def _partial(layout: JobLayout | None, handle: ShapeHandle, out: AffineOutcome) -> None:
    """Partial artefacts (the shape exists but the predicate failed) carry a ``partial_`` prefix."""
    if layout is None:
        return
    layout.ensure()
    path = layout.outputs / "partial_result.brep"
    write_brep(handle, path)
    out.outputs["partial_brep"] = path


def run_affine_path(
    reference: ShapeHandle,
    field_: NodalField,
    tc: ToleranceContext,
    ctx: RunContext,
    recorder: StageRecorder,
    layout: JobLayout | None,
) -> AffineOutcome:
    out = AffineOutcome()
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
                + (f" ({assessment.note})" if assessment.note else ""),
            )
        )
        cancel.check("morph")
        recorder.mark("morph", "not_available")
        _fatal(ctx, "PIPELINE.STAGE_NOT_AVAILABLE",
               "non-affine morphing is not available in this build", "morph")  # fmt: skip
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

    cancel.check("strict_validation")
    ctx.report("strict_validation", 0.7, "strict solid predicate S1-S6")
    with recorder.stage("strict_validation"):
        strict = evaluate_strict(result, reference, tc)
    ctx.diagnostics.extend(strict.issues)
    out.sections["strict_validation"] = strict.to_dict()
    out.verdicts["strict_predicate"] = "pass" if strict.passed else "fail"
    out.verdicts.update({c.id: c.status for c in strict.criteria})
    if not strict.passed:
        _partial(layout, result, out)
        out.validation = ValidationSummary(dict(out.verdicts), {"strict": strict.to_dict()})
        return out

    cancel.check("export")
    ctx.report("export", 0.8, "writing result.step and result.brep")
    with recorder.stage("export"):
        scratch = None
        if layout is not None:
            layout.ensure()
            step_path = layout.outputs / "result.step"
            brep_path = layout.outputs / "result.brep"
        else:
            scratch = tempfile.TemporaryDirectory(prefix="reshape_rt_")
            step_path = Path(scratch.name) / "result.step"
            brep_path = Path(scratch.name) / "result.brep"
        try:
            rt = check_step_roundtrip(result, step_path)
            write_brep(result, brep_path)
        except ReShapeError:
            if scratch is not None:
                scratch.cleanup()
            raise
    cancel.check("deviation")
    ctx.report("deviation", 0.9, "deviation against the nodal field")
    with recorder.stage("deviation"):
        dev = measure_deviation(
            result, reference, field_.X, field_.U, tr.apply(field_.X), assessment.holdout, tc,
            max_distance_nodes=opts.thresholds.max_check_nodes, seed=opts.seed,
            det_a=fit.scale**3, cancel_check=lambda: cancel.check("deviation"),
        )  # fmt: skip
    if scratch is not None:
        scratch.cleanup()
    out.sections["roundtrip"] = rt.to_dict()
    out.sections["deviation"] = dev.to_dict()
    ctx.diagnostics.extend(rt.issues)
    out.verdicts["step_roundtrip"] = "pass" if rt.passed else "fail"
    out.verdicts["accuracy_target"] = dev.verdict.value
    out.verdicts.update({f"accuracy_{k}": v.value for k, v in dev.tier_verdicts.items()})
    if layout is not None:
        out.outputs.update({"step": step_path, "brep": brep_path})

    verdict = dev.verdict
    if verdict is Verdict.FAIL:
        ctx.diagnostics.add(Issue("VALIDATION.ACCURACY_ABOVE_TARGET", Severity.ERROR, "deviation",
                                  f"measured error >= {dev.combined.lower_mm:.3g} mm exceeds the "
                                  f"target {tc.target_mm:.3g} mm", measured=dev.combined.lower_mm,
                                  limit=tc.target_mm, unit="mm"))  # fmt: skip
    elif verdict is Verdict.INCONCLUSIVE:
        ctx.diagnostics.add(Issue("VALIDATION.ACCURACY_INCONCLUSIVE", Severity.WARNING, "deviation",
                                  "the measured bracket straddles the target",
                                  measured=dev.combined.upper_mm, limit=tc.target_mm,
                                  unit="mm"))  # fmt: skip
    elif verdict is Verdict.NOT_RESOLVABLE:
        ctx.diagnostics.add(Issue("VALIDATION.ACCURACY_NOT_RESOLVABLE", Severity.WARNING,
                                  "deviation", "the target is below the floor",
                                  measured=tc.floor_mm, limit=tc.target_mm,
                                  unit="mm"))  # fmt: skip

    if not rt.passed or verdict is Verdict.FAIL:
        out.status = Status.FAILED
    elif verdict is Verdict.PASS:
        out.status = Status.SUCCESS
    else:
        out.status = Status.NOT_RESOLVABLE
    if out.status is Status.FAILED and layout is not None:
        for key, p in (("step", step_path), ("brep", brep_path)):
            q = p.with_name("partial_" + p.name)
            p.replace(q)
            out.outputs.pop(key, None)
            out.outputs["partial_" + key] = q
    out.validation = ValidationSummary(
        dict(out.verdicts),
        {"strict": strict.to_dict(), "deviation": dev.to_dict(), "roundtrip": rt.to_dict()},
    )
    return out


__all__ = ["AffineOutcome", "run_affine_path"]
