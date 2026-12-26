"""Mode 1 As-Is pipeline: closed triangle mesh (STL) -> valid B-Rep solid (R1), with analytic
faces recovered where the mesh allows (R2).

Stages: ``read_mesh`` (closed, consistently oriented 2-manifold required), ``characterise``
(the mesh's quantisation and faceting error enter the floor), ``reconstruct`` (sharp edges,
segmentation, analytic fits, assembly; faceted fallback), ``validate`` (S1-S4 without a
reference), ``export`` (STEP round trip, and S6: the largest entity tolerance of the solid read
back), ``deviation`` (two-sided distance to the mesh, and what it is worth against the original
part: ``accuracy``). With design intent ``feature_history`` follows, after the report has been
written: what the kernel does to it costs the run nothing.
The claim is the shape of the mesh within the target, as a valid solid, where the mesh itself is
fine enough to show the part within the target (estimated); else the solid is delivered as
``not_resolvable``. Feature intent (constraints, features) is Mode 1 Design Intent and not part
of this pipeline.
"""

from __future__ import annotations

import logging
import math
import multiprocessing
import tempfile
import time
from pathlib import Path
from typing import Any

from ..core.context import RunContext
from ..core.errors import Cancelled, ReShapeError
from ..core.files import FileRecord
from ..core.issues import Issue, Severity
from ..core.tolerance import (
    EPS64,
    TIERS_MM,
    InputCharacteristics,
    Measurement,
    ToleranceContext,
    ToleranceSpec,
    Verdict,
    judge,
)
from ..kernel import write_brep
from ..kernel.facets import MOST_FACETS, faceted_solid
from ..mesh import TriangleIndex
from ..mesh.stl import read_stl, unit_issues
from ..recon.reconstruct import chord_cap, design_intent, reconstruct, solid_checks
from ..reference.estimate import ShapeDeviation, sample_spacing, shape_measure
from ..surfnet.diagnose import Stage, assembly_stages, consistency
from ..validation.roundtrip import check_step_roundtrip
from ..validation.strict import evaluate_strict
from ..validation.summary import ValidationSummary
from .acceptance import accuracy_outcome, boundary_issue, local_issue, result_class
from .accuracy import assess, unresolved_issue
from .job import Job
from .report import RunReport, environment_record
from .resources import StageRecorder
from .result import RunResult, Status

_LOG = logging.getLogger("reshape.pipeline.mode1")
RESERVE_S = 10.0  # of the caller's time: kept for the end of the run after the features


def mesh_tolerance(stl, spec, config) -> ToleranceContext:
    """The tolerance of a Mode 1 run on ``stl`` (its ``surface_budget_mm`` is the fit
    tolerance of the regions): ``spec`` resolved against the mesh's diagonal, with the mesh's
    quantisation and faceting as input uncertainty."""
    lo, hi = stl.vertices.min(axis=0), stl.vertices.max(axis=0)
    diag = float(math.dist(lo.tolist(), hi.tolist()))
    sigma = math.hypot(stl.quantisation_mm, stl.sagitta_mm) + config.input_uncertainty_mm
    ch = InputCharacteristics(
        max_abs_coordinate_mm=float(abs(stl.vertices).max()),
        diagonal_mm=diag,
        coordinate_epsilon=EPS64,
        input_uncertainty_mm=sigma,
    )
    return ToleranceContext.from_spec(spec, ch, config.budget)


def facet_cap(stl) -> float:
    """Bound of the chord error of the mesh's facets (``fits.facet_ok``)."""
    return chord_cap(stl.sagitta_mm)


def run_mode1(job: Job, ctx: RunContext) -> RunResult:
    """Run Mode 1 As-Is in-process; never raises for a failed run."""
    if job.mesh_file is None or job.reference is not None:
        raise ValueError("a Mode 1 job has a mesh_file and no reference")
    recorder = StageRecorder()
    status = Status.FAILED
    sections: dict[str, Any] = {}
    verdicts: dict[str, str] = {}
    outputs: dict[str, Path] = {}
    inputs: list[FileRecord] = []
    tolerance: dict[str, Any] = {}
    layout = job.layout()
    cancel = ctx.cancel
    graph, ended = None, False

    def concluded() -> RunResult:
        """The result as it stands, with its report written."""
        report = RunReport(
            status=status.value, mode="mode1", environment=environment_record(),
            inputs=tuple(r.to_dict() for r in inputs),
            configuration={"hash": ctx.config.fingerprint(), "values": ctx.config.to_dict()},
            tolerance=tolerance, stages=tuple(r.to_dict() for r in recorder.records),
            peak_working_set_bytes=recorder.peak_working_set_bytes, issues=ctx.diagnostics.issues,
            verdicts=verdicts, sections=sections,
        )  # fmt: skip
        if layout is not None:
            layout.ensure()
            layout.report_json.write_text(report.to_json(), encoding="utf-8")
            layout.report_md.write_text(report.to_markdown(), encoding="utf-8")
            outputs.update({"report": layout.report_json, "report_md": layout.report_md})
        return RunResult(status=status, outputs=outputs,
                         validation=ValidationSummary(dict(verdicts), {}),
                         issues=ctx.diagnostics.issues, report=report)  # fmt: skip

    try:
        cancel.check("start")
        ctx.report("read_mesh", 0.0, "reading the mesh")
        with recorder.stage("read_mesh"):
            stl = read_stl(job.mesh_file, ctx.config.unit_factor or 1.0)
            inputs.append(FileRecord(stl.name, stl.sha256, stl.size_bytes))
            sections["mesh"] = stl.summary()
            for issue in unit_issues(stl, ctx.config.unit_factor or 1.0):
                ctx.diagnostics.add(issue)
        if not (stl.watertight and stl.winding_consistent):
            ctx.diagnostics.add(Issue(
                "MESH.NOT_CLOSED", Severity.ERROR, "read_mesh",
                "the mesh is not a closed, consistently oriented 2-manifold: a solid cannot be "
                f"built (watertight {stl.watertight}, winding consistent "
                f"{stl.winding_consistent})"))  # fmt: skip
            raise _Stop
        if stl.n_bodies > 1:
            ctx.diagnostics.add(Issue(
                "MESH.SEVERAL_BODIES", Severity.ERROR, "read_mesh",
                f"the mesh holds {stl.n_bodies} separate bodies: they are no single solid",
                measured=float(stl.n_bodies), limit=1.0))  # fmt: skip
            raise _Stop
        with recorder.stage("characterise"):
            tc = mesh_tolerance(stl, job.tolerance, ctx.config)
            tolerance = {"target_mm": tc.target_mm, "floor_mm": tc.floor_mm,
                         "resolvable": tc.resolvable, "floor_terms_mm": tc.floor_terms_mm,
                         "diagonal_mm": tc.diagonal_mm}  # fmt: skip
        cancel.check("reconstruct")
        ctx.report("reconstruct", 0.2, "edges, segmentation, fits, assembly")
        with recorder.stage("reconstruct"):
            result, info, model = reconstruct(
                stl.vertices, stl.triangles, fit_tol_mm=tc.surface_budget_mm,
                sew_tol_mm=max(1e-4, 0.1 * tc.target_mm),
                facet_cap_mm=facet_cap(stl), target_mm=tc.target_mm,
                cancel_check=lambda: cancel.check("reconstruct"),
            )  # fmt: skip
            sections["reconstruction"] = info
            sections["network_consistency"] = _network(info, tc)
        if result is None:
            ctx.diagnostics.add(_too_many_flat_faces(info["fallback_reason"], info["flat_faces"]))
            raise _Stop
        if job.design_intent:
            cancel.check("design_intent")
            ctx.report("design_intent", 0.5, "relations, features, replay")
            with recorder.stage("design_intent"):
                if model is None:
                    sections["design_intent"] = {"level": "R1", "note": "faceted or partial "
                                                 "solid: design intent needs every face "
                                                 "fitted"}  # fmt: skip
                else:
                    solid, graph, dinfo = design_intent(
                        model, result, fit_tol_mm=tc.surface_budget_mm, target_mm=tc.target_mm,
                        sew_tol_mm=max(1e-4, 0.1 * tc.target_mm),
                        spacing_mm=sample_spacing(result),
                    )  # fmt: skip
                    sections["design_intent"] = {**dinfo, "level": graph.level,
                                                 "graph": graph.to_dict()}  # fmt: skip
                    if solid is not None:  # the report describes what is delivered
                        result, was = solid, info["analytic_build"]
                        info.update(sections["design_intent"].pop("reconstruction"),
                                    as_is_build=was)  # fmt: skip
                        info["mesh_limit"]["beyond_chords_share"] = info["analytic_build"][
                            "beyond_chords_share"]  # fmt: skip
                    else:
                        why = dinfo["replay"]["reason"]
                        ctx.diagnostics.add(Issue(
                            "RECOGNITION.INTENT_NOT_VERIFIED", Severity.WARNING, "design_intent",
                            f"the constrained model was not used: {why}"))  # fmt: skip

        loose: list[Issue] = []  # what the round trip and S6 say of the solid checked last

        def check(result):
            """S1-S6, the STEP round trip and the accuracy of a result (its verdicts)."""
            cancel.check("validate")
            ctx.report("validate", 0.6, "solid checks S1-S4")
            with recorder.stage("validate"):
                checks = solid_checks(result)
                sections["strict_validation"] = {"criteria": checks}
                verdicts.update({c["id"]: c["status"] for c in checks})
            cancel.check("export")
            ctx.report("export", 0.75, "writing result.step and result.brep")
            with recorder.stage("export"):
                scratch = None
                if layout is not None:
                    layout.ensure()
                    step, brep = layout.outputs / "result.step", layout.outputs / "result.brep"
                else:
                    scratch = tempfile.TemporaryDirectory(prefix="reshape_m1_")
                    step = Path(scratch.name) / "result.step"
                    brep = Path(scratch.name) / "result.brep"
                # a faceted solid is S1-checked once above; its round trip checks closure, the
                # solid and the topology (a second BRepCheck of thousands of faces is skipped)
                faceted = info["level"] == "faceted"
                crit = ("S2", "S3", "S5") if faceted else ("S1", "S2", "S3", "S5")
                rt = check_step_roundtrip(result, step,
                                          cancel_check=lambda: cancel.check("export"),
                                          criteria=crit)  # fmt: skip
                write_brep(result, brep)
                sections["roundtrip"] = rt.to_dict()
                undecided = "inconclusive" if rt.inconclusive else "pass"
                verdicts["step_roundtrip"] = undecided if rt.passed else "fail"
                s6 = evaluate_strict(rt.reimported, None, tc, criteria=("S6",),
                                     expected_solids=1).criteria[0]  # fmt: skip
                checks.append(s6.to_dict())
                verdicts["S6"], loose[:] = s6.status, (*rt.issues, *s6.issues)
                if scratch is not None:
                    scratch.cleanup()
            cancel.check("deviation")
            ctx.report("deviation", 0.85, "two-sided distance to the mesh")
            with recorder.stage("deviation"):
                if faceted:
                    dev = _faceted_deviation(tc)
                else:
                    index = TriangleIndex(stl.vertices, stl.triangles)
                    dev = shape_measure(stl, index, lambda: tc, sample_spacing(result),
                                        lambda: cancel.check("deviation"))(result)  # fmt: skip
                sections["deviation"] = {
                    **dev.to_dict(),
                    "statement": "Distance between the result and the mesh, both ways; the "
                    "accuracy against the original part is in 'accuracy'",
                }
                dev, sections["accuracy"] = assess(
                    dev,
                    info.get("mesh_limit"),
                    tc,
                    level=info["level"],
                    quantisation_mm=stl.quantisation_mm,
                )
                verdicts["accuracy_target"] = dev.verdict.value
                verdicts.update({f"accuracy_{k}": v.value for k, v in dev.tier_verdicts.items()})
            return checks, rt, dev, step, brep

        checks, rt, dev, step, brep = check(result)
        failed = any(c["status"] == "fail" for c in checks) or not rt.passed
        acc = accuracy_outcome(dev.verdict, dev.over_fraction)
        why = "accuracy" if not failed else "solid checks / round trip"
        refused = info["level"] == "mixed" and (failed or acc == "fail")
        if refused and len(stl.triangles) > MOST_FACETS:  # it stays the result of a failed run
            ctx.diagnostics.add(_too_many_flat_faces(f"the mixed solid failed its {why}",
                                                     len(stl.triangles)))  # fmt: skip
        elif refused:
            # a partial solid that fails a check or the accuracy is not delivered: the faceted
            # solid (the mesh itself) is, validated in its turn
            info.update(level="faceted", mixed_rejected=why,
                        fallback_reason=f"the mixed solid failed its {why}")  # fmt: skip
            result, model = faceted_solid(stl.vertices, stl.triangles, origin="mode1"), None
            checks, rt, dev, step, brep = check(result)
            failed = any(c["status"] == "fail" for c in checks) or not rt.passed
            acc = accuracy_outcome(dev.verdict, dev.over_fraction)
        ctx.diagnostics.extend(loose)
        # again, now that it is known which solid is delivered
        sections["network_consistency"] = _network(info, tc, sections.get("design_intent"))
        if info["level"] == "faceted":
            ctx.diagnostics.add(Issue(
                "BREP.FACETED_FALLBACK", Severity.WARNING, "reconstruct",
                f"no analytic solid: {info.get('fallback_reason')}; the result is the faceted "
                "solid (coplanar facets merged)"))  # fmt: skip
        elif info["level"] == "mixed":
            ctx.diagnostics.add(Issue(
                "BREP.PARTIAL_RECONSTRUCTION", Severity.WARNING, "reconstruct",
                f"{info['freeform_regions']} region(s) without a surface fit stay faceted "
                f"({100 * (1 - info['fitted_area_share']):.1f}% of the area): a partial "
                "reconstruction, not a complete CAD model"))  # fmt: skip
        verdicts["cad_reconstruction"] = {"faceted": "none", "mixed": "partial"}.get(
            info["level"], "complete"
        )
        if failed or acc == "fail":
            status = Status.FAILED
        elif rt.inconclusive or any(c["status"] == "inconclusive" for c in checks):
            status = Status.INCONCLUSIVE  # unverified: never a success
        elif acc == "local":
            status = Status.SUCCESS_WITH_WARNINGS
            ctx.diagnostics.add(local_issue("deviation", dev.combined.lower_mm, tc.target_mm,
                                            dev.over_fraction))  # fmt: skip
        elif dev.verdict is Verdict.PASS:
            status = Status.SUCCESS
        else:
            status = Status.NOT_RESOLVABLE
        if (gap := boundary_issue(rt.boundary, tc.target_mm, verdicts)) is not None:
            ctx.diagnostics.add(gap)
            if status is Status.SUCCESS:
                status = Status.SUCCESS_WITH_WARNINGS
        verdicts["result_class"] = result_class(verdicts, acc)
        if not failed and (vague := unresolved_issue(sections["accuracy"], tc)) is not None:
            ctx.diagnostics.add(vague)
            if status is Status.SUCCESS:  # the faces hold the mesh; it cannot tell what they are
                status = Status.SUCCESS_WITH_WARNINGS
                verdicts["result_class"] = "strips_may_be_round"
        if info["level"] != "faceted" and (thin := info["analytic_build"].get("skins")):
            ctx.diagnostics.add(_skins_left_out(thin, tc.surface_budget_mm))
            if status is Status.SUCCESS:
                status = Status.SUCCESS_WITH_WARNINGS
        if layout is not None and graph is not None:
            fg = layout.outputs / "feature_graph.json"
            fg.write_text(graph.to_json(), encoding="utf-8")
            outputs["feature_graph"] = fg
        if layout is not None:
            prefix = "partial_" if status is Status.FAILED else ""
            for key, p in (("step", step), ("brep", brep)):
                q = p.with_name(prefix + p.name)
                if q != p:
                    p.replace(q)
                outputs[prefix + key] = q
        ended = True
    except _Stop:
        pass
    except Cancelled as exc:
        ctx.diagnostics.add(exc.issue)
        status = Status.CANCELLED
    except ReShapeError as exc:
        ctx.diagnostics.add(exc.issue)
    except Exception as exc:  # bug barrier: a run always ends in a RunResult
        _LOG.exception("unexpected exception")
        ctx.diagnostics.add(Issue("INTERNAL.UNEXPECTED", Severity.FATAL, "pipeline",
                                  f"{type(exc).__name__}: {exc}"))  # fmt: skip
    result = concluded()
    if ended and layout is not None and graph is not None:
        step = outputs.get("step") or outputs["partial_step"]
        with recorder.stage("feature_history"):
            found = _feature_history(step, tolerance["target_mm"], graph.to_dict(), ctx)
        if found is not None:
            outputs["feature_history"] = step.with_name("feature_history.json")
            sections["feature_history"] = found
        result = concluded()
    if ended:
        ctx.report("done", 1.0, "finished")
    return result


def _too_many_flat_faces(why: str, count: int) -> Issue:
    return Issue("BREP.TOO_MANY_FLAT_FACES", Severity.ERROR, "reconstruct",
                 f"no solid: {why}; it would have {count} flat faces, and no more than "
                 f"{MOST_FACETS} are built", measured=float(count),
                 limit=float(MOST_FACETS))  # fmt: skip


def _skins_left_out(thin: list[dict[str, Any]], limit_mm: float) -> Issue:
    most, large = max(s["thickest_mm"] for s in thin), max(thin, key=lambda s: s["area_mm2"])
    at = ", ".join(f"{x:.4g}" for x in large["at"])
    return Issue("BREP.SKIN_LEFT_OUT", Severity.WARNING, "reconstruct",
                 f"the solid is open where the mesh has a skin of {large['area_mm2']:.3g} mm^2 at "
                 f"({at})" + (f" and {len(thin) - 1} smaller" if len(thin) > 1 else "")
                 + f"; it is at most {most:.2g} mm thick", measured=most,
                 limit=limit_mm, unit="mm")  # fmt: skip


def _feature_history(
    step: Path, target_mm: float, graph: dict[str, Any], ctx: RunContext
) -> dict[str, Any] | None:
    """The parametric feature history (``recon.parametric``) beside ``step``, and what the report
    says of it; ``None``, with an issue, if there is none. A worker process has another one do it
    (``history.recognise_apart``), in the time that the caller leaves. A program that calls the
    library may not be one that can be started a second time: there it is done here."""
    try:
        from . import history as H

        ctx.report(H.STAGE, 0.95, "recognising the features")
        request = step, ToleranceSpec(absolute_mm=target_mm), graph, step.parent
        if multiprocessing.parent_process() is None:
            found = H.recognise(*request).to_dict()
        else:
            left = math.inf if ctx.until is None else ctx.until - time.monotonic() - RESERVE_S
            found = H.recognise_apart(*request, timeout_s=min(H.TIMEOUT_S, left),
                                      cancelled=ctx.cancel.is_set).to_dict()  # fmt: skip
    except Exception as exc:  # optional output: never fails the run
        why = exc.issue.message if isinstance(exc, ReShapeError) else f"{type(exc).__name__}: {exc}"
        ctx.diagnostics.add(Issue("RECOGNITION.NO_FEATURE_HISTORY", Severity.WARNING,
                                  "feature_history", f"no feature history: {why}"))  # fmt: skip
        return None
    told = {k: found[k] for k in ("base", "verified", "parametric")}
    return {**told, "features": [f["kind"] for f in found["features"]]}


def _network(info: dict[str, Any], tc: ToleranceContext, intent: dict[str, Any] | None = None
             ) -> dict[str, Any]:  # fmt: skip
    """What each stage left of the solid that is delivered (``surfnet.diagnose``): the one that was
    assembled, the faceted one in its place, or the constrained model of the design intent."""
    why = info.get("fallback_reason", "no surface")
    lacking = dict.fromkeys(info.get("without_surface", ()), "no surface holds its vertices and "
                            f"facets within {tc.surface_budget_mm:.3g} mm")  # fmt: skip
    stages = assembly_stages(info.get("analytic_build", {"failed": why}),
                             info.get("fit_max_residual_mm"), tc.target_mm, without=lacking,
                             instead=why if "mixed_rejected" in info else None)  # fmt: skip
    replay = (intent or {}).get("replay") or {}
    if replay.get("verified"):
        stages.append(Stage("design intent", {"off_the_assembled_mm": replay["distance_mm"]}))
    return consistency(stages)


def _faceted_deviation(tc: ToleranceContext) -> ShapeDeviation:
    """The faceted solid is the mesh's own triangles (coplanar ones merged): its distance to
    the mesh is zero by construction, in both directions."""
    m = Measurement(0.0, 0.0, "exact", "faceted solid built from the mesh triangles (coplanar "
                    "facets merged): identical to the mesh by construction", 0)  # fmt: skip
    tiers = {k: judge(m, mm, tc.floor_for(mm)) for k, mm in TIERS_MM.items()}
    return ShapeDeviation(m, m, m, judge(m, tc.target_mm, tc.floor_mm), tiers)


class _Stop(Exception):
    """End the run early (its issue is already recorded)."""


__all__ = ["run_mode1"]
