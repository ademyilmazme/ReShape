"""Mode 3 pipeline (architecture 04, 15).

Stages: ``import`` (reference STEP), ``characterise`` (input characteristics, floor, tolerance
context), ``read_nodes``, ``validate_nodes``, then the affine exact path of VS1
(``pipeline.affine_path``): a field that is a rigid or similarity map within the surface budget
is transformed, validated (strict predicate S1-S6, deviation, STEP round trip) and exported.
Any other field goes to the non-affine B-spline morph of VS2 (``pipeline.morph_path``) with
the same validation tail. Fatal findings of the validation end the run earlier with their own
issues. In-process execution only; the worker runner comes in VS4.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

from ..core.context import RunContext
from ..core.errors import Cancelled, ReShapeError
from ..core.files import FileRecord
from ..core.issues import Issue, Severity
from ..core.tolerance import (
    EPS64,
    TIERS_MM,
    InputCharacteristics,
    ToleranceContext,
)
from ..kernel import (
    ShapeHandle,
    bounding_box,
    closure_report,
    max_entity_tolerance,
    read_step,
)
from ..kernel.preflight import join_open_edges
from ..morph.nodal_io import NodalField, read_nodal_file
from ..morph.nodal_report import NodalValidationReport
from ..morph.validate import validate_nodal
from ..validation.nodefloor import NodeFloor, apply, loose_entities, node_floor
from ..validation.summary import ValidationSummary
from .affine_path import AffineOutcome, PathOutcome, run_affine_path
from .job import PROVISIONAL, Job
from .morph_path import run_morph_path
from .report import RunReport, environment_record
from .resources import StageRecorder
from .result import RunResult, Status

_LOG = logging.getLogger("reshape.pipeline.mode3")
STAGES = (
    "import", "characterise", "read_nodes", "validate_nodes", "node_floor",
    "affine_test", "transform", "convert", "associate", "morph", "update",
    "strict_validation", "export", "deviation",
)  # fmt: skip


class _State:
    """Mutable bag of what the stages produced (the stage functions stay pure apart from it)."""

    def __init__(self) -> None:
        self.inputs: list[FileRecord] = []
        self.reference: ShapeHandle | None = None
        self.reference_info: dict[str, Any] = {}
        self.tolerance: ToleranceContext | None = None
        self.field: NodalField | None = None
        self.nodal: NodalValidationReport | None = None
        self.affine: AffineOutcome | None = None
        self.loose: tuple[dict[str, float], float] | None = None  # D1 decided after the nodes
        self.node_floor: NodeFloor | None = None
        self.measure: Any = None  # Mode 2: the shape measure replacing the nodal deviation
        self.extra_sections: dict[str, Any] = {}  # Mode 2: mesh, registration, correspondence


def _stage_import(job: Job, ctx: RunContext, state: _State) -> None:
    imported = read_step(job.reference)
    state.inputs.append(imported.source)
    ctx.diagnostics.extend(imported.issues)
    state.reference, joined = join_open_edges(
        imported.handle, lambda: read_step(job.reference, repair_solids=False).handle
    )
    if joined["joined"]:
        ctx.diagnostics.add(Issue("REFERENCE.EDGES_JOINED", Severity.INFO, "import",
                                  f"{len(joined['joined'])} shared edge(s) stored twice in the "
                                  "reference were joined (the same curve within "
                                  f"{max(p['distance_mm'] for p in joined['joined']):.2g} mm)",
                                  tuple(e for p in joined["joined"] for e in p["edges"])[:20]))
    elif joined["open_edges"]:
        ctx.diagnostics.add(Issue("REFERENCE.OPEN_SHELL", Severity.WARNING, "import",
                                  f"{joined['open_edges']} edge(s) of the reference bound one face "
                                  "only: its shell is open and no result can be a solid",
                                  tuple(joined["left_open"][:20])))
    if over := closure_report(state.reference).non_manifold_edges:
        ctx.diagnostics.add(Issue("REFERENCE.NON_MANIFOLD_EDGE", Severity.WARNING, "import",
                                  f"{len(over)} edge(s) of the reference bound more than two "
                                  "faces: no result can be a sound solid", tuple(over[:20])))
    state.reference_info = {
        "file": imported.source.name,
        "source_unit": imported.source_unit,
        "source_unit_to_mm": imported.source_unit_to_mm,
        "flattened_locations": imported.flattened_locations,
        "n_roots": imported.n_roots,
        "counts": imported.handle.index.counts,
        "surface_types": imported.handle.index.surface_type_counts(),
        "open_edges": joined,
    }


def _stage_characterise(job: Job, ctx: RunContext, state: _State) -> RunContext:
    assert state.reference is not None
    box = bounding_box(state.reference)
    characteristics = InputCharacteristics(
        max_abs_coordinate_mm=box.max_abs_coordinate,
        diagonal_mm=box.diagonal,
        coordinate_epsilon=EPS64,
        input_uncertainty_mm=ctx.config.input_uncertainty_mm,
        shape_tolerance_mm=max_entity_tolerance(state.reference),
    )
    tc = ToleranceContext.from_spec(job.tolerance, characteristics, ctx.config.budget)
    state.tolerance = tc
    state.reference_info["bbox_mm"] = {"lo": box.lo.tolist(), "hi": box.hi.tolist()}
    if not tc.resolvable:
        loose, core = loose_entities(state.reference, characteristics, tc.target_mm)
        if loose and tc.target_mm >= core:
            state.loose = (loose, core)  # per-node floor (D1), decided after the nodes
        else:
            ctx.diagnostics.add(_below_floor(tc, "characterise"))
    elif tc.target_mm < 10.0 * tc.floor_mm:
        ctx.diagnostics.add(
            Issue(
                "TOLERANCE.NEAR_FLOOR",
                Severity.WARNING,
                "characterise",
                f"target {tc.target_mm:.3g} mm is within 10x of the floor {tc.floor_mm:.3g} mm",
                measured=tc.target_mm,
                limit=tc.floor_mm,
                unit="mm",
            )
        )
    return replace(ctx, tolerances=tc)


def _below_floor(tc: ToleranceContext, stage: str, note: str = "") -> Issue:
    return Issue(
        "TOLERANCE.BELOW_FLOOR",
        Severity.WARNING,
        stage,
        f"target {tc.target_mm:.3g} mm is below the floor {tc.floor_mm:.3g} mm{note}",
        measured=tc.target_mm,
        limit=tc.floor_mm,
        unit="mm",
    )


def _stage_node_floor(ctx: RunContext, state: _State) -> RunContext:
    """Decision D1: judge the run without the nodes in loose entity zones, or keep it
    NOT_RESOLVABLE when they are more than 5 % of the nodes."""
    assert state.loose is not None
    assert state.field is not None
    assert state.tolerance is not None
    loose, core = state.loose
    nf = node_floor(state.reference, loose, core, state.field.X,
                    cancel_check=lambda: ctx.cancel.check("node_floor"))  # fmt: skip
    state.node_floor = nf
    tc = state.tolerance
    if not nf.applied:
        ctx.diagnostics.add(_below_floor(tc, "node_floor", (
            f"; {100 * nf.fraction:.1f} % of the nodes lie in the zones of {len(loose)} loose "
            f"entities (more than {100 * 0.05:.0f} %)")))  # fmt: skip
        return ctx
    tc = apply(tc, nf)
    state.tolerance = tc
    ctx.diagnostics.add(
        Issue(
            "TOLERANCE.NODES_NOT_RESOLVABLE",
            Severity.WARNING,
            "node_floor",
            f"{int(nf.mask.sum())} node(s) ({100 * nf.fraction:.2f} %) in the tolerance zones of "
            f"{len(loose)} loose reference entities (up to {max(loose.values()):.3g} mm) are not "
            f"judged; floor without them {core:.3g} mm",
            measured=nf.fraction,
            limit=0.05,
        )
    )
    return replace(ctx, tolerances=tc)


def _stage_read_nodes(job: Job, ctx: RunContext, state: _State) -> None:
    opts = ctx.config
    field = read_nodal_file(
        job.nodal_file,
        semantics=opts.semantics,
        direction=opts.direction,
        unit_factor=opts.unit_factor,
    )
    state.field = field
    src = field.source
    state.inputs.append(FileRecord(src.name, src.sha256, src.size_bytes))
    if field.semantics.value == "unknown":
        ctx.diagnostics.add(
            Issue(
                "MORPH.SEMANTICS_UNKNOWN",
                Severity.WARNING,
                "read_nodes",
                "the field semantics were not declared (unknown); the field is applied as given",
            )
        )
    elif field.semantics.value == "reversed_approximation":
        ctx.diagnostics.add(
            Issue(
                "MORPH.REVERSED_APPROXIMATION",
                Severity.WARNING,
                "read_nodes",
                "the field is labelled a reversed approximation: first-order accuracy only",
            )
        )


def _stage_validate_nodes(job: Job, ctx: RunContext, state: _State) -> bool:
    assert state.field is not None
    assert state.reference is not None
    report = validate_nodal(
        state.field,
        state.reference,
        ctx.config.thresholds,
        cancel_check=lambda: ctx.cancel.check("validate_nodes"),
    )
    state.nodal = report
    state.field = state.field.with_validation(report)
    ctx.diagnostics.extend(report.issues)
    return report.passed


def _build_report(
    status: Status,
    ctx: RunContext,
    state: _State,
    recorder: StageRecorder,
    mode: str = "mode3",
) -> RunReport:
    tolerance: dict[str, Any] = {}
    if state.tolerance is not None:
        tc = state.tolerance
        tolerance = {
            "spec": tc.spec.to_dict() if tc.spec else {},
            "target_mm": tc.target_mm,
            "floor_mm": tc.floor_mm,
            "floor_terms_mm": tc.floor_terms_mm,
            "resolvable": tc.resolvable,
            "diagonal_mm": tc.diagonal_mm,
            "vertex_tol_mm": tc.vertex_tol_mm,
            "budget": {
                "surface_share": tc.budget.surface_share,
                "edge_share": tc.budget.edge_share,
                "reserve_share": tc.budget.reserve_share,
                "surface_mm": tc.surface_budget_mm,
                "edge_mm": tc.edge_budget_mm,
            },
            "resolvable_tiers": tc.resolvable_tiers(),
            "tiers_mm": dict(TIERS_MM),
        }
        if state.node_floor is not None and state.field is not None:
            tolerance["node_floor"] = state.node_floor.summary(state.field.node_ids)
    sections: dict[str, Any] = {"reference": state.reference_info}
    if state.field is not None:
        sections["nodal_field"] = state.field.summary()
    if state.nodal is not None:
        sections["nodal_validation"] = state.nodal.to_dict()
    sections.update(state.extra_sections)
    if state.affine is not None:
        sections.update(state.affine.sections)
    sections["runtime"] = runtime_split([r.to_dict() for r in recorder.records])
    return RunReport(
        status=status.value,
        mode=mode,
        environment=environment_record(),
        inputs=tuple(r.to_dict() for r in state.inputs),
        configuration={"hash": ctx.config.fingerprint(), "values": ctx.config.to_dict()},
        tolerance=tolerance,
        stages=tuple(r.to_dict() for r in recorder.records),
        peak_working_set_bytes=recorder.peak_working_set_bytes,
        issues=ctx.diagnostics.issues,
        verdicts=dict(state.affine.verdicts) if state.affine is not None else {},
        sections=sections,
    )


RECONSTRUCTION_STAGES = ("import", "characterise", "read_nodes", "validate_nodes", "node_floor",
                         "affine_test", "convert", "associate", "plan", "morph", "update")
VALIDATION_STAGES = ("deviation", "strict_validation", "export")


def runtime_split(stages) -> dict[str, float]:
    """Seconds of reconstruction (input to geometry) and of validation (accuracy, S1-S6, STEP
    round trip), summed over the recorded stages."""
    rec = sum(s["seconds"] for s in stages if s["name"] in RECONSTRUCTION_STAGES)
    val = sum(s["seconds"] for s in stages if s["name"] in VALIDATION_STAGES)
    return {"reconstruction_s": rec, "validation_s": val}


def _provisional(job: Job, ctx: RunContext, state: _State, recorder: StageRecorder,
                 mode: str) -> None:
    """Checkpoint of the report while validation runs (the status is provisional)."""
    layout = job.layout()
    if layout is None:
        return
    rep = _build_report(Status.INCONCLUSIVE, ctx, state, recorder, mode)
    layout.ensure()
    (layout.root / PROVISIONAL).write_text(rep.to_json(), encoding="utf-8")


def run_mode3(job: Job, ctx: RunContext) -> RunResult:
    """Run the Mode 3 pipeline in-process and return the result; never raises for a failed run.

    ``ctx.config`` must equal ``job.options`` (``ValueError`` otherwise: misuse).
    """
    if ctx.config != job.options:
        raise ValueError("ctx.config must equal job.options")
    return run_pipeline(job, ctx, _front_mode3, "mode3")


def _front_mode3(
    job: Job, ctx: RunContext, state: _State, recorder: StageRecorder
) -> tuple[RunContext, bool]:
    ctx.cancel.check("start")
    ctx.report("import", 0.0, "reading reference STEP")
    with recorder.stage("import"):
        _stage_import(job, ctx, state)
    ctx.cancel.check("characterise")
    ctx.report("characterise", 0.25, "characterising inputs")
    with recorder.stage("characterise"):
        ctx = _stage_characterise(job, ctx, state)
    ctx.cancel.check("read_nodes")
    ctx.report("read_nodes", 0.4, "reading nodal file")
    with recorder.stage("read_nodes"):
        _stage_read_nodes(job, ctx, state)
    ctx.cancel.check("validate_nodes")
    ctx.report("validate_nodes", 0.5, "validating nodal data")
    with recorder.stage("validate_nodes"):
        passed = _stage_validate_nodes(job, ctx, state)
    return ctx, passed


def run_pipeline(job: Job, ctx: RunContext, front: Any, mode: str) -> RunResult:
    """Shared driver of Modes 2 and 3: ``front(job, ctx, state, recorder) -> (ctx, passed)``
    builds the nodal field (read for Mode 3, estimated from the mesh for Mode 2); then the
    per-node floor, the affine or morph path, the report. Never raises for a failed run."""
    state = _State()
    recorder = StageRecorder()
    status = Status.FAILED
    log = ctx.logger(f"pipeline.{mode}")
    try:
        job.begin()
        ctx, passed = front(job, ctx, state, recorder)
        if passed and state.loose is not None:
            ctx.cancel.check("node_floor")
            with recorder.stage("node_floor"):
                ctx = _stage_node_floor(ctx, state)
        if passed:
            assert state.reference is not None
            assert state.field is not None
            assert state.tolerance is not None
            state.affine = PathOutcome()
            state.affine.checkpoint = lambda: _provisional(job, ctx, state, recorder, mode)
            state.affine = run_affine_path(
                state.reference, state.field, state.tolerance, ctx, recorder, job.layout(),
                state.affine, measure=state.measure,
            )  # fmt: skip
            if state.affine.non_affine:
                state.affine = run_morph_path(
                    state.reference, state.field, state.tolerance, ctx, recorder, job.layout(),
                    state.affine, measure_override=state.measure,
                )  # fmt: skip
            status = state.affine.status
        ctx.report("done", 1.0, "finished")
    except Cancelled as exc:
        ctx.diagnostics.add(exc.issue)
        status = Status.CANCELLED
    except ReShapeError as exc:
        log.log(logging.ERROR, "run failed: %s", exc)
        ctx.diagnostics.add(exc.issue)
    except Exception as exc:  # bug barrier: a run always ends in a RunResult (08 section 2)
        log.exception("unexpected exception")
        ctx.diagnostics.add(
            Issue(
                "INTERNAL.UNEXPECTED",
                Severity.FATAL,
                "pipeline",
                f"{type(exc).__name__}: {exc}",
            )
        )

    report = _build_report(status, ctx, state, recorder, mode)
    outputs = dict(state.affine.outputs) if state.affine is not None else {}
    layout = job.layout()
    if layout is not None:
        layout.ensure()
        (layout.root / PROVISIONAL).unlink(missing_ok=True)
        layout.report_json.write_text(report.to_json(), encoding="utf-8")
        layout.report_md.write_text(report.to_markdown(), encoding="utf-8")
        outputs.update({"report": layout.report_json, "report_md": layout.report_md})
    return RunResult(
        status=status,
        outputs=outputs,
        validation=state.affine.validation if state.affine is not None else ValidationSummary(),
        issues=ctx.diagnostics.issues,
        report=report,
        nodal=state.nodal,
    )
