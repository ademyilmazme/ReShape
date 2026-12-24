"""Shared tail of the Mode 3 paths: accuracy, strict predicate, export + round trip, status.

Order (report 29): the accuracy against the nodes first (it does not depend on validity), then
the geometry is written as ``outputs/unverified_result.brep`` and a provisional report is
checkpointed (``PathOutcome.checkpoint``), then the strict predicate S1-S6, then the STEP
export and its round trip. A run whose validation budget ends before this is complete keeps
its measured accuracy and its unverified geometry and is ``INCONCLUSIVE``
(``RESOURCE.VALIDATION_BUDGET``, ``pipeline.worker``): never a success. A completed
validation removes the unverified file.

Used by the affine exact path (VS1) and the non-affine morph (VS2). Statuses:

- ``FAILED``: a strict criterion fails (S1-S6, outputs renamed ``partial_*``), the STEP round
  trip fails, S6 fails on the solid read back (``validation.readback``), or the accuracy is above
  the target at more than a local share of the points (``pipeline.acceptance``);
- ``SUCCESS_WITH_WARNINGS``: valid and verified, above the target only locally: delivered with
  ``VALIDATION.LOCAL_DEVIATION``;
- ``INCONCLUSIVE``: nothing fails but S4 (in memory or after the round trip) is inconclusive:
  the independent check could neither verify an intersection nor state a margin. Or a surface of
  the file is only compared at points. The result is kept and the verdict is never upgraded (VS2
  deviation from 03 section 9);
- ``SUCCESS``: S1-S6 pass, the round trip passes and the accuracy verdict is ``PASS``;
- ``NOT_RESOLVABLE``: otherwise (accuracy ``INCONCLUSIVE`` or ``NOT_RESOLVABLE``).

Nothing is repaired or relaxed to reach a status. P5.1: ``s4_relative`` (built by the path)
makes S4 relative to the reference, in memory and after the round trip (decision D2).
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..core.context import RunContext
from ..core.issues import Issue, Severity
from ..core.tolerance import ToleranceContext, Verdict
from ..kernel import ShapeHandle, mass_memo, write_brep
from ..kernel.consistency import entity_faces
from ..surfnet.diagnose import Stage, origin
from ..validation import check_step_roundtrip, evaluate_strict
from ..validation.deviation import DeviationReport
from ..validation.readback import read_tolerances
from ..validation.selfint_rel import RelativeS4
from ..validation.summary import ValidationSummary
from .acceptance import accuracy_outcome, boundary_issue, local_issue, result_class
from .job import JobLayout
from .resources import StageRecorder
from .result import Status


class PathOutcome:
    """Mutable accumulator of a Mode 3 path (status, report sections, verdicts, outputs)."""

    def __init__(self) -> None:
        self.status: Status = Status.FAILED
        self.sections: dict[str, Any] = {}
        self.verdicts: dict[str, str] = {}
        self.outputs: dict[str, Path] = {}
        self.validation: ValidationSummary = ValidationSummary()
        self.non_affine: bool = False
        self.checkpoint: Callable[[], None] | None = None  # provisional report (run_pipeline)


NOT_SEEN = {"stage": None, "detail": "no stage recorded a finding for these entities"}


def _entities(criterion: dict[str, Any], result: ShapeHandle) -> set[str]:
    """The entities an open criterion of the strict predicate names, and the faces that meet at
    its edges and vertices: the network's findings are about faces."""
    details = criterion.get("details", {})
    names = [x for key in ("entity_statuses", "free_edges", "non_manifold_edges",
                           "pinched_vertices") for x in details.get(key, ())]  # fmt: skip
    if criterion["id"] == "S6":  # the largest increase over the reference
        names.append(details.get("excess_worst_entity", ""))
    out = {n.rpartition(":")[2] for n in names if n}
    out |= {f for n in list(out) for f in entity_faces(result, n)}
    for found in (details.get("independent", {}), details.get("relative", {})):
        for r in (*found.get("reasons", ()), *found.get("witnesses", ())):
            out |= {f"F{k}" for k in (*(r.get("pair") or ()), *([r["face"]] if "face" in r else ()))
                    if isinstance(k, int)}  # fmt: skip
    return out


def name_origins(out: PathOutcome, stages: list[Stage], result: ShapeHandle) -> None:
    """The stage at which each open criterion of the strict predicate began, into the section
    ``network_consistency``."""
    found = {c["id"]: origin(stages, who) or NOT_SEEN
             for c in out.sections.get("strict_validation", {}).get("criteria", ())
             if c["status"] != "pass" and (who := _entities(c, result))}  # fmt: skip
    out.sections["network_consistency"]["origin_of_open_criteria"] = found


def write_partial(layout: JobLayout | None, handle: ShapeHandle, out: PathOutcome) -> None:
    """Partial artefacts (the shape exists but the predicate failed) carry a ``partial_`` prefix."""
    if layout is None:
        return
    layout.ensure()
    path = layout.outputs / "partial_result.brep"
    write_brep(handle, path)
    out.outputs["partial_brep"] = path


def _accuracy_issue(ctx: RunContext, dev: DeviationReport, tc: ToleranceContext) -> None:
    v = dev.verdict
    share = getattr(dev, "over_fraction", None)
    if accuracy_outcome(v, share) == "local":
        ctx.diagnostics.add(local_issue("deviation", dev.combined.lower_mm, tc.target_mm, share))
        return
    if v is Verdict.FAIL:
        ctx.diagnostics.add(Issue("VALIDATION.ACCURACY_ABOVE_TARGET", Severity.ERROR, "deviation",
                                  f"measured error >= {dev.combined.lower_mm:.3g} mm exceeds the "
                                  f"target {tc.target_mm:.3g} mm", measured=dev.combined.lower_mm,
                                  limit=tc.target_mm, unit="mm"))  # fmt: skip
    elif v is Verdict.INCONCLUSIVE:
        ctx.diagnostics.add(Issue("VALIDATION.ACCURACY_INCONCLUSIVE", Severity.WARNING, "deviation",
                                  "the measured bracket straddles the target",
                                  measured=dev.combined.upper_mm, limit=tc.target_mm,
                                  unit="mm"))  # fmt: skip
    elif v is Verdict.NOT_RESOLVABLE:
        ctx.diagnostics.add(Issue("VALIDATION.ACCURACY_NOT_RESOLVABLE", Severity.WARNING,
                                  "deviation", "the target is below the floor",
                                  measured=tc.floor_mm, limit=tc.target_mm,
                                  unit="mm"))  # fmt: skip


def conclude(
    result: ShapeHandle,
    reference: ShapeHandle,
    tc: ToleranceContext,
    ctx: RunContext,
    recorder: StageRecorder,
    layout: JobLayout | None,
    out: PathOutcome,
    measure: Callable[[ShapeHandle], DeviationReport],
    extra: Callable[[ShapeHandle], dict[str, Any]] | None = None,
    s4_relative: RelativeS4 | None = None,
) -> PathOutcome:
    """Measure ``result`` against the nodes, validate it, export it and set ``out.status``."""
    cancel = ctx.cancel
    unverified = None
    if layout is not None:  # the geometry survives a validation stop (``pipeline.worker``)
        layout.ensure()
        unverified = layout.outputs / "unverified_result.brep"
        write_brep(result, unverified)
        out.outputs["unverified_brep"] = unverified
    if out.checkpoint is not None:
        out.checkpoint()
    with mass_memo():
        cancel.check("deviation")
        ctx.report("deviation", 0.7, "accuracy against the nodal field")
        with recorder.stage("deviation"):
            dev = measure(result)
            extra_sections = extra(result) if extra is not None else {}
        out.sections["deviation"] = {**dev.to_dict(), **extra_sections}
        out.verdicts["accuracy_target"] = dev.verdict.value
        out.verdicts.update({f"accuracy_{k}": v.value for k, v in dev.tier_verdicts.items()})
        _accuracy_issue(ctx, dev, tc)
        if out.checkpoint is not None:
            out.checkpoint()

        cancel.check("strict_validation")
        ctx.report("strict_validation", 0.8, "strict solid predicate S1-S6")
        with recorder.stage("strict_validation"):
            strict = evaluate_strict(
                result,
                reference,
                tc,
                cancel_check=lambda: cancel.check("strict_validation"),
                s4_relative=s4_relative,
            )
        ctx.diagnostics.extend(strict.issues)
        out.sections["strict_validation"] = strict.to_dict()
        out.verdicts["strict_predicate"] = strict.outcome
        out.verdicts.update({c.id: c.status for c in strict.criteria})
        acc = accuracy_outcome(dev.verdict, getattr(dev, "over_fraction", None))
        out.verdicts["result_class"] = result_class(out.verdicts, acc)
        if out.checkpoint is not None:
            out.checkpoint()
        if strict.failed():
            _drop(out, unverified)
            write_partial(layout, result, out)
            out.status = Status.FAILED
            out.validation = ValidationSummary(dict(out.verdicts), {"strict": strict.to_dict()})
            return out

        # the result's volume and area enter the round trip and the deviation: integrated once
        cancel.check("export")
        ctx.report("export", 0.9, "writing result.step and result.brep")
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
                rt = check_step_roundtrip(result, step_path,
                                          cancel_check=lambda: cancel.check("export"),
                                          s4_relative=s4_relative)  # fmt: skip
                write_brep(result, brep_path)
            finally:
                if scratch is not None:
                    scratch.cleanup()
    _drop(out, unverified)
    read = read_tolerances(rt, reference, tc)
    report = {**rt.to_dict(), "entity_tolerances": read.to_dict()}
    out.sections["roundtrip"] = report
    ctx.diagnostics.extend((*rt.issues, *read.issues))
    out.verdicts["S6"] = read.status  # it has passed in memory
    if "S4" in rt.inconclusive:
        ctx.diagnostics.add(
            Issue(
                "VALIDATION.SELF_INTERFERENCE_INCONCLUSIVE",
                Severity.WARNING,
                "roundtrip",
                "S4 is inconclusive on the re-imported STEP shape",
            )
        )
    out.verdicts["step_roundtrip"] = ("pass" if rt.passed and not rt.inconclusive
                                      else ("inconclusive" if rt.passed else "fail"))  # fmt: skip
    if (gap := boundary_issue(rt.boundary, tc.target_mm, out.verdicts)) is not None:
        ctx.diagnostics.add(gap)
    if layout is not None:
        out.outputs.update({"step": step_path, "brep": brep_path})

    verdict = dev.verdict
    if not rt.passed or not read.passed or acc == "fail":
        out.status = Status.FAILED
    elif strict.inconclusive() or rt.inconclusive:
        out.status = Status.INCONCLUSIVE  # unverified: never a success
    elif acc == "local":
        out.status = Status.SUCCESS_WITH_WARNINGS  # valid, verified, local deviation
    elif verdict is Verdict.PASS:
        out.status = Status.SUCCESS if gap is None else Status.SUCCESS_WITH_WARNINGS
    else:
        out.status = Status.NOT_RESOLVABLE
    out.verdicts["result_class"] = result_class(out.verdicts, acc)
    if out.status is Status.FAILED and layout is not None:
        for key, p in (("step", step_path), ("brep", brep_path)):
            q = p.with_name("partial_" + p.name)
            p.replace(q)
            out.outputs.pop(key, None)
            out.outputs["partial_" + key] = q
    out.validation = ValidationSummary(
        dict(out.verdicts),
        {"strict": strict.to_dict(), "deviation": out.sections["deviation"],
         "roundtrip": report},
    )  # fmt: skip
    return out


def _drop(out: PathOutcome, unverified: Path | None) -> None:
    """A completed validation supersedes the unverified copy of the geometry."""
    if unverified is not None:
        unverified.unlink(missing_ok=True)
        out.outputs.pop("unverified_brep", None)


__all__ = ["PathOutcome", "conclude", "write_partial"]
