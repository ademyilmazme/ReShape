"""Public programmatic interface (architecture 02 section 5, 03 section 11).

The functions take paths plus configuration and return result objects. They never print,
never call ``sys.exit`` and never attach logging handlers. A failed run is a ``RunResult``
with status ``FAILED`` and issues; only misuse (wrong argument types or values) raises.
"""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .core.config import FieldSemantics, Mode3Options, parse_direction
from .core.context import CancelToken, ProgressSink, RunContext
from .core.errors import ReShapeError
from .core.issues import DiagnosticsSink
from .core.tolerance import DEFAULT_TIER, ToleranceSpec, Verdict
from .pipeline import (
    Execution,
    Job,
    NodalValidationReport,
    RunReport,
    RunResult,
    Status,
    check_nodes,
    run_in_worker,
    run_mode1,
    run_mode2,
    run_mode3,
)

if TYPE_CHECKING:
    from .kernel.handover import HandOver

__all__ = [
    "DEFAULT_TIER",
    "Execution",
    "FieldSemantics",
    "Mode3Options",
    "NodalValidationReport",
    "RunReport",
    "RunResult",
    "Status",
    "ToleranceSpec",
    "Verdict",
    "check_nodal_file",
    "morph_cad",
    "morph_to_mesh",
    "reconstruct_mesh",
    "step_properties",
]


def _path(value: str | os.PathLike[str], what: str) -> Path:
    if not isinstance(value, str | os.PathLike):
        raise TypeError(f"{what} must be a path, got {type(value).__name__}")
    return Path(value)


def _tolerance(value: ToleranceSpec | str) -> ToleranceSpec:
    if isinstance(value, ToleranceSpec):
        return value
    if isinstance(value, str):
        return ToleranceSpec.tier(value)
    raise TypeError("tolerance must be a ToleranceSpec or a tier name")


def _options(
    options: Mode3Options | Mapping[str, Any] | None,
    semantics: FieldSemantics | str | None,
    direction: str | None,
    unit_factor: float | None = None,
) -> Mode3Options:
    if options is None:
        opts = Mode3Options()
    elif isinstance(options, Mode3Options):
        opts = options
    elif isinstance(options, Mapping):
        opts = Mode3Options.from_mapping(options)
    else:
        raise TypeError("options must be a Mode3Options, a mapping or None")
    changes: dict[str, Any] = {}
    if semantics is not None:
        changes["semantics"] = FieldSemantics.parse(semantics)
    if direction is not None:
        changes["direction"] = parse_direction(direction)
    if unit_factor is not None:
        changes["unit_factor"] = unit_factor
    return replace(opts, **changes) if changes else opts


def morph_cad(
    reference: str | os.PathLike[str],
    nodal_file: str | os.PathLike[str],
    *,
    tolerance: ToleranceSpec | str = DEFAULT_TIER,
    semantics: FieldSemantics | str,
    direction: str = "unspecified",
    options: Mode3Options | Mapping[str, Any] | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    cancel: CancelToken | None = None,
    progress: ProgressSink | None = None,
    execution: Execution | None = None,
) -> RunResult:
    """Morph the reference CAD with an externally supplied nodal displacement field.

    ``semantics`` and ``direction`` are recorded labels; the field is applied as given and
    never reversed. ``tolerance`` is a ``ToleranceSpec`` or a tier name. Affine fields take the
    exact transform path; other fields the morph path (analytic faces are kept where the free
    refit meets the target, the others become B-splines).

    ``execution`` selects where the run happens: in this process (default) or in a spawned
    worker process (``Execution(mode="worker", timeout_s=..., memory_budget_mb=..., grace_s=...)``)
    that can be cancelled with ``cancel``, terminated after the grace period, and held to a
    wall-time and a memory budget (``RESOURCE.*``); a worker crash is ``KERNEL.CRASH``. A worker
    job needs a job directory: without ``output_dir`` a temporary one is created and kept.
    """
    opts = _options(options, semantics, direction)
    job = Job(
        reference=_path(reference, "reference"),
        nodal_file=_path(nodal_file, "nodal_file"),
        tolerance=_tolerance(tolerance),
        options=opts,
        output_dir=None if output_dir is None else _path(output_dir, "output_dir"),
    )
    if execution is not None and execution.mode == "worker":
        if job.output_dir is None:
            job = replace(job, output_dir=Path(tempfile.mkdtemp(prefix="reshape_job_")))
        return run_in_worker(job, execution, progress=progress, cancel=cancel)
    ctx = RunContext(
        config=opts,
        cancel=cancel or CancelToken(),
        diagnostics=DiagnosticsSink(),
        seed=opts.seed,
        **({} if progress is None else {"progress": progress}),
    )
    return run_mode3(job, ctx)


def morph_to_mesh(
    reference: str | os.PathLike[str],
    mesh_file: str | os.PathLike[str],
    *,
    tolerance: ToleranceSpec | str = DEFAULT_TIER,
    register: bool = False,
    options: Mode3Options | Mapping[str, Any] | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    cancel: CancelToken | None = None,
    progress: ProgressSink | None = None,
    execution: Execution | None = None,
) -> RunResult:
    """Mode 2: morph the reference CAD onto a deformed triangle mesh (STL).

    The displacement is estimated from the mesh (closest point: the normal part is observed, the
    tangential part is not), then the Mode 3 morph runs on it. The accuracy claim is the shape:
    the two-sided distance between the result and the mesh. ``register`` first aligns the mesh
    rigidly with the reference (point-to-plane ICP); the result stays in the reference frame.
    Other arguments as ``morph_cad``.
    """
    opts = _options(options, "forward", "unspecified")
    job = Job(
        reference=_path(reference, "reference"),
        nodal_file=None,
        tolerance=_tolerance(tolerance),
        options=opts,
        output_dir=None if output_dir is None else _path(output_dir, "output_dir"),
        mesh_file=_path(mesh_file, "mesh_file"),
        register=register,
    )
    if execution is not None and execution.mode == "worker":
        if job.output_dir is None:
            job = replace(job, output_dir=Path(tempfile.mkdtemp(prefix="reshape_job_")))
        return run_in_worker(job, execution, progress=progress, cancel=cancel)
    ctx = RunContext(
        config=opts,
        cancel=cancel or CancelToken(),
        diagnostics=DiagnosticsSink(),
        seed=opts.seed,
        **({} if progress is None else {"progress": progress}),
    )
    return run_mode2(job, ctx)


def reconstruct_mesh(
    mesh_file: str | os.PathLike[str],
    *,
    tolerance: ToleranceSpec | str = DEFAULT_TIER,
    design_intent: bool = False,
    options: Mode3Options | Mapping[str, Any] | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    cancel: CancelToken | None = None,
    progress: ProgressSink | None = None,
    execution: Execution | None = None,
) -> RunResult:
    """Mode 1 As-Is: a closed triangle mesh (STL) to a valid B-Rep solid, with analytic faces
    (plane, cylinder, cone, sphere, torus) recovered where the mesh allows and a faceted solid
    otherwise (``BREP.FACETED_FALLBACK``). The accuracy claim is the two-sided distance to the
    mesh. ``design_intent`` adds relations (axis alignment, parallelism, coaxiality, equal
    radii), features (holes, fillets, circular patterns) and a replay check; the constrained solid
    is delivered with ``feature_graph.json`` when it stays within the target of the As-Is solid
    and its edges lie as close to its faces. Other arguments as ``morph_cad``."""
    opts = _options(options, "unknown", "unspecified")
    job = Job(
        reference=None,
        nodal_file=None,
        tolerance=_tolerance(tolerance),
        options=opts,
        output_dir=None if output_dir is None else _path(output_dir, "output_dir"),
        mesh_file=_path(mesh_file, "mesh_file"),
        design_intent=design_intent,
    )
    if execution is not None and execution.mode == "worker":
        if job.output_dir is None:
            job = replace(job, output_dir=Path(tempfile.mkdtemp(prefix="reshape_job_")))
        return run_in_worker(job, execution, progress=progress, cancel=cancel)
    ctx = RunContext(
        config=opts,
        cancel=cancel or CancelToken(),
        diagnostics=DiagnosticsSink(),
        seed=opts.seed,
        **({} if progress is None else {"progress": progress}),
    )
    try:
        job.begin()  # Modes 2 and 3 do it in ``run_pipeline``
    except ReShapeError as exc:
        return RunResult.not_started(exc.issue, job.mode)
    return run_mode1(job, ctx)


def step_properties(step_file: str | os.PathLike[str], *, eps: float = 1e-9) -> dict[str, Any]:
    """Volume (mm^3), area (mm^2) and topology counts of a STEP file (exact integration to the
    relative accuracy ``eps``), for comparing an exported or a CAD-native model with the
    ReShape result."""
    from .kernel import area, read_step, volume

    h = read_step(_path(step_file, "step_file")).handle
    return {"volume_mm3": volume(h, eps), "area_mm2": area(h, eps), **h.index.counts}


def check_nodal_file(
    reference: str | os.PathLike[str],
    nodal_file: str | os.PathLike[str],
    *,
    semantics: FieldSemantics | str | None = None,
    direction: str | None = None,
    unit_factor: float | None = None,
    options: Mode3Options | Mapping[str, Any] | None = None,
    cancel: CancelToken | None = None,
) -> NodalValidationReport:
    """Validate a nodal file against the reference CAD without morphing.

    Unreadable input does not raise: the report carries one failed check and its fatal issue.
    ``unit_factor`` is the user-declared file-to-mm factor (never inferred).
    """
    opts = _options(options, semantics, direction, unit_factor)
    return check_nodes(_path(reference, "reference"), _path(nodal_file, "nodal_file"), opts, cancel)


# -- display data for front ends (appended; plain arrays, no OpenCascade objects) ---------------

from .validation.field import DeviationField, MeshArrays, PointField  # noqa: E402

__all__ += [
    "DeviationField",
    "MeshArrays",
    "PointField",
    "deviation_field",
    "inspect_mesh",
    "inspect_nodal_file",
    "mesh_segmentation",
]


def inspect_mesh(mesh_file: str | os.PathLike[str]) -> MeshArrays:
    """Read an STL as arrays for display: ``MeshArrays`` (vertices and triangles in mm and a
    summary with counts, bounding box and watertightness). Raises ``ValueError`` if unreadable."""
    from .mesh import read_stl
    from .validation.field import bounds_of

    mesh = read_stl(_path(mesh_file, "mesh_file"))
    summary = {**mesh.summary(), "bounds": bounds_of(mesh.vertices)}
    return MeshArrays(mesh.vertices, mesh.triangles, summary)


def inspect_nodal_file(
    nodal_file: str | os.PathLike[str], *, unit_factor: float | None = None
) -> PointField:
    """Read a Mode 3 nodal file as arrays for display: ``PointField`` (positions, displacements
    and magnitudes in mm and a summary). Raises ``ValueError`` if the file cannot be read."""
    from .core.errors import ReShapeError
    from .morph.nodal_io import read_nodal_file
    from .validation.field import point_field

    try:
        field = read_nodal_file(_path(nodal_file, "nodal_file"), unit_factor=unit_factor)
    except ReShapeError as exc:
        raise ValueError(str(exc)) from exc
    return point_field(field.X, field.U)


def mesh_segmentation(
    mesh_file: str | os.PathLike[str],
    *,
    tolerance: ToleranceSpec | str = DEFAULT_TIER,
    unit_factor: float = 1.0,
    cancel: CancelToken | None = None,
) -> Any:
    """The regions Mode 1 would build faces from, for inspection before a run
    (``recon.regions.MeshSegmentation``: the mesh in mm, the region of each triangle, per
    region its surface type, triangles, area and fitting error, the sharp, tangent and region
    boundary edges). Same tolerance as a Mode 1 run at ``tolerance``; ``unit_factor`` converts
    the STL's unit to mm. Raises ``ValueError`` for an unreadable or open mesh and for one with
    several bodies."""
    import time

    from .core.config import Mode3Options
    from .mesh import read_stl
    from .pipeline.mode1 import facet_cap, mesh_tolerance
    from .recon.regions import MeshSegmentation, edge_sets, find_regions, region_rows

    t0 = time.perf_counter()
    stl = read_stl(_path(mesh_file, "mesh_file"), unit_factor)
    if not (stl.watertight and stl.winding_consistent):
        raise ValueError("the mesh is not closed and consistently oriented")
    if stl.n_bodies > 1:
        raise ValueError(f"the mesh holds {stl.n_bodies} separate bodies: save each as a file")
    tc = mesh_tolerance(stl, _tolerance(tolerance), Mode3Options())
    check = None if cancel is None else (lambda: cancel.check("segmentation"))
    regions = find_regions(stl.vertices, stl.triangles, fit_tol_mm=tc.surface_budget_mm,
                           facet_cap_mm=facet_cap(stl), cancel_check=check)  # fmt: skip
    rows = tuple(region_rows(regions))
    kinds: dict[str, int] = {}
    for row in rows:
        kinds[row["kind"]] = kinds.get(row["kind"], 0) + 1
    seg = regions.seg
    info = {
        "fit_tolerance_mm": tc.surface_budget_mm, "target_mm": tc.target_mm,
        "n_regions": len(rows), "region_types": kinds,
        "n_groups": seg.get("n_groups"), "n_merged": seg.get("n_merged_across_groups"),
        "n_reassigned": seg.get("n_triangles_reassigned"),
        "seconds": time.perf_counter() - t0,
    }  # fmt: skip
    return MeshSegmentation(stl.vertices, stl.triangles, regions.labels, rows,
                            edge_sets(regions), info)  # fmt: skip


def deviation_field(
    result_step: str | os.PathLike[str],
    *,
    target_mesh: str | os.PathLike[str] | None = None,
    nodal_file: str | os.PathLike[str] | None = None,
    linear_deflection_mm: float | None = None,
    cancel: CancelToken | None = None,
    mesh_unit_factor: float = 1.0,
) -> DeviationField:
    """Colour field of a result for display: its STEP surface tessellated, with one value per
    vertex (``DeviationField``: vertices, triangles, values and statistics, all plain arrays).

    With ``target_mesh`` (Modes 1 and 2) the value is the signed distance to that STL in mm
    (positive outside the mesh); with ``nodal_file`` (Mode 3) it is the displacement magnitude
    of the field carried to the surface. A visual aid, not the accuracy claim of the run.
    ``cancel`` is checked while the distances are computed; ``mesh_unit_factor`` converts the
    STL's unit to mm (as the run's unit factor). Raises ``ValueError`` for misuse or an
    unreadable input.
    """
    from .mesh import read_stl
    from .validation.field import mesh_deviation_field, nodal_displacement_field

    if (target_mesh is None) == (nodal_file is None):
        raise ValueError("give exactly one of target_mesh and nodal_file")
    step = _path(result_step, "result_step")
    if target_mesh is not None:
        mesh = read_stl(_path(target_mesh, "target_mesh"), mesh_unit_factor)
        check = None if cancel is None else (lambda: cancel.check("deviation_field"))
        return mesh_deviation_field(
            step,
            mesh.vertices,
            mesh.triangles,
            linear_deflection_mm=linear_deflection_mm,
            cancel_check=check,
        )
    field = inspect_nodal_file(nodal_file)  # type: ignore[arg-type]
    return nodal_displacement_field(
        step, field.points, field.displacement, linear_deflection_mm=linear_deflection_mm
    )


# -- parametric feature history (v1.1, appended) ---------------------------------------------


def parametric_history(
    step_file: str | os.PathLike[str],
    *,
    tolerance: ToleranceSpec | str = DEFAULT_TIER,
    feature_graph: str | os.PathLike[str] | Mapping[str, Any] | None = None,
    output_dir: str | os.PathLike[str] | None = None,
    isolated: bool = False,
    cancelled: Callable[[], bool] = lambda: False,
) -> Any:
    """The ordered, verified feature history (``reshape.ir.FeatureHistory``) of the solid in
    ``step_file``: base extrude or revolve (else the imported, defeatured body), fillets, holes
    and circular patterns, replayed with OpenCascade and compared with the solid within the
    tolerance (``history.verified``). ``feature_graph`` (Mode 1 ``feature_graph.json`` or its
    content) is recorded as provenance. With ``output_dir``: ``feature_history.json``, the
    replayed solid and any imported body are written there as STEP. ``isolated``: in a process of
    its own, since OpenCascade may end it or not come back (``pipeline.history``), which
    ``cancelled`` stops. Raises ``ValueError`` when the file does not hold exactly one solid."""
    import json

    from .pipeline.history import recognise, recognise_apart

    graph = dict(feature_graph) if isinstance(feature_graph, Mapping) else None
    if graph is None and feature_graph is not None:
        graph = json.loads(_path(feature_graph, "feature_graph").read_text(encoding="utf-8"))
    out = None if output_dir is None else _path(output_dir, "output_dir")
    request = _path(step_file, "step_file"), _tolerance(tolerance), graph, out
    return recognise_apart(*request, cancelled=cancelled) if isolated else recognise(*request)


def compare_step_solids(
    step_file: str | os.PathLike[str], reference_step: str | os.PathLike[str]
) -> dict[str, Any]:
    """The shape in ``step_file`` against the solid in ``reference_step``: two-sided sampled
    distance (exact distance of area samples of each to the other), volumes, areas, the
    relative volume difference and ``n_solids`` of the first file."""
    from .kernel import read_step
    from .kernel.history_build import compare_solids, solids_of

    a = read_step(_path(step_file, "step_file")).handle
    b = read_step(_path(reference_step, "reference_step")).handle
    sa, n = solids_of(a)
    sb, _ = solids_of(b)
    out = compare_solids(sa or a, sb or b)
    out["n_solids"] = n
    return out


def hand_over(
    step_file: str | os.PathLike[str],
    folder: str | os.PathLike[str],
    *,
    max_radius_mm: float = math.inf,
) -> HandOver:
    """The solid in ``step_file`` for another CAD system: STEP files in ``folder``, made if it is
    not there, in the order to try them, and numbers and points of the solid to measure the other
    system's body by (``kernel.handover``). ``max_radius_mm``: the largest circle it knows. Raises
    ``ValueError`` for a file that cannot be read, holds no solid or would be written over."""
    from .kernel.handover import hand_over as write

    step, out = _path(step_file, "step_file"), _path(folder, "folder")
    try:
        return write(step, out, max_radius_mm=max_radius_mm)
    except ReShapeError as exc:
        raise ValueError(exc.issue.message) from exc


__all__ += ["compare_step_solids", "hand_over", "parametric_history"]


# -- result classification (v1.1, appended) --------------------------------------------------


def classify(result: RunResult, best_tier: str | None = None) -> dict[str, str]:
    """Three separate statements about a run (v1.1), for summaries and front ends:

    - ``valid_solid``: S1-S3 pass (a closed, BRepCheck-valid, single solid);
    - ``geometrically_accurate``: the accuracy of a tier passes with S4 (self-interference)
      clear and S6 within it (``best_tier`` from the caller), else ``undecided`` (S4 open)
      or ``no``;
    - ``parametric_model``: ``verified`` when a feature history was rebuilt and matched the
      solid within the tier, ``not verified``, or ``not built``.
    """
    report = getattr(result, "report", None)
    v = dict(getattr(report, "verdicts", None) or {})
    sections = dict(getattr(report, "sections", None) or {})
    valid = all(v.get(c) == "pass" for c in ("S1", "S2", "S3"))
    if best_tier is not None and v.get("S4") == "pass":
        accurate = f"yes ({best_tier})"
        if sections.get("accuracy"):  # Mode 1: measured against the mesh only (report 38)
            accurate += " to the mesh; to the original CAD estimated, not certified"
    elif v.get("S4") == "inconclusive" and valid:
        accurate = "undecided (S4 self-interference not ruled out)"
    elif sections.get("accuracy") and valid and v.get("accuracy_target") == "not_resolvable":
        accurate = "not verifiable from this mesh"
    else:
        accurate = "no"
    hist = sections.get("feature_history") or {}
    if not hist:
        param = "not built"
    elif hist.get("verified") and hist.get("parametric"):
        feats = hist.get("features") or []
        param = f"verified ({hist.get('base')} base, {len(feats)} features)"
    else:
        param = "not verified (imported body)"
    return {"valid_solid": "yes" if valid else "no", "geometrically_accurate": accurate,
            "parametric_model": param}  # fmt: skip


def accuracy_lines(result: RunResult) -> list[str]:
    """What a Mode 1 run knows about accuracy, one quantity per line (report 38): the distance
    to the mesh (measured), the mesh's own uncertainty (estimated), the distance to the original
    CAD (estimated) and what is certified. Empty for the other modes."""
    from .pipeline import accuracy

    sections = dict(getattr(getattr(result, "report", None), "sections", None) or {})
    return accuracy.accuracy_lines(sections.get("accuracy") or {})


_WARNINGS = {  # by the result class: the reason of a valid result with warnings, what to do
    "local_deviation": (
        "local deviation above the target",
        "look at the places above the target (report.json, deviation) before use",
    ),
    "shared_boundary_gap": (
        "gap at a shared edge",
        "inspect the edge named in report.json (roundtrip, shared_boundary) before use",
    ),
    "shared_boundary_unproven": (
        "not proven for every shared edge that it lies on its faces",
        "no gap was found: report.json (roundtrip, shared_boundary) counts the edges that were "
        "only sampled or not examined",
    ),
    "strips_may_be_round": (
        "flat strips that may stand for a round face",
        "compare the faces named in the issues with the part, or use a finer mesh",
    ),
}


def warning_reason(result: RunResult) -> tuple[str, str]:
    """Why a run ended ``success_with_warnings`` and what to do, for summaries and front ends."""
    verdicts = getattr(getattr(result, "report", None), "verdicts", None) or {}
    return _WARNINGS.get(verdicts.get("result_class"), _WARNINGS["local_deviation"])


def consistency_line(result: RunResult) -> str | None:
    """The first stage at which something did not fit together and stayed so (report 39), its
    kind, the first entity and how many more there are; ``None`` where nothing is open."""
    sections = getattr(getattr(result, "report", None), "sections", None) or {}
    first = (sections.get("network_consistency") or {}).get("first_unresolved")
    if not first:
        return None
    more = first["count"] - 1
    return (f"first inconsistent stage: {first['stage']} ({', '.join(first['kinds'])}): "
            f"{first['entities'][0]}: {first['detail']}"
            + (f" (and {more} more)" if more else ""))  # fmt: skip


__all__ += ["accuracy_lines", "classify", "consistency_line", "warning_reason"]


def export_bodies(
    source: str | os.PathLike[str], out: str | os.PathLike[str], bodies=None
) -> dict[str, Any]:
    """Write bodies of a result (STEP or BREP) to ``out`` as STEP or BREP by its suffix.

    ``bodies``: 1-based numbers in the order front ends show them (solids, else shells, else
    the whole shape); ``None`` writes all. Returns the path, format, bodies and file size."""
    from .kernel import export_bodies as _export

    return _export(_path(source, "source"), Path(out), bodies)


__all__ += ["export_bodies"]


# -- CAD repair workspace (report 31): implemented in ``reshape.edit.facade`` ------------------
from .edit.facade import (  # noqa: E402
    EDIT_OPERATIONS,
    cad_topology,
    check_cad,
    edit_cad,
    select_extra_edges,
    select_fillets,
    select_similar,
    select_small_faces,
    select_tangent_faces,
)

# -- Retopology workspace (report 34): implemented in ``reshape.retopo.facade`` ----------------
from .retopo import facade as retopo  # noqa: E402

__all__ += ["retopo"]

__all__ += ["EDIT_OPERATIONS", "cad_topology", "check_cad", "edit_cad", "select_extra_edges",
            "select_fillets", "select_similar", "select_small_faces",
            "select_tangent_faces"]  # fmt: skip

# -- Editing a native feature history (report 45): implemented in ``reshape.native.facade`` ------
from .native.facade import HISTORY_LEVELS, edit_native_history  # noqa: E402

__all__ += ["HISTORY_LEVELS", "edit_native_history"]
