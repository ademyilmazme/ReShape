"""Mode 2 pipeline (architecture 04 section 3): reference STEP + deformed triangle mesh (STL).

Stages: ``import``, ``read_mesh``, ``characterise`` (the mesh's quantisation and faceting error
enter the floor), ``register`` (optional rigid registration; the mesh is moved into the reference
frame), ``correspond`` (reference samples to the mesh: closest point, normal part observed,
tangential part assumed), ``validate_nodes``, then the Mode 3 affine or morph path on the
estimated field. Accuracy is the shape claim of Mode 2: the two-sided distance between the result
and the mesh (sampled), not a displacement. The reference topology and entity ids are kept.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

from ..core.context import RunContext
from ..core.files import FileRecord
from ..core.issues import Issue, Severity
from ..kernel import BRepDistance, bounding_box
from ..kernel.bezier import sharp_edge_samples
from ..kernel.sampling import area_samples
from ..mesh import TriangleIndex
from ..mesh.stl import read_stl, unit_issues
from ..reference import correspond, register_rigid, regularised_field, slippage
from ..reference.estimate import estimated_field, sample_spacing, shape_measure, support
from .job import Job
from .mode3 import _stage_characterise, _stage_import, _stage_validate_nodes, run_pipeline
from .resources import StageRecorder
from .result import RunResult

MAX_DISTANCE_REL = 0.05  # correspondence search radius, relative to the model diagonal
# 1.1: facet weighting, vertex and sharp-edge anchors only for coarse meshes (faceting
# estimate at or above this: coarser than a 0.01 mm export); finer meshes are fitted as in 1.0
COARSE_SAGITTA_MM = 0.015


def _front_mode2(
    job: Job, ctx: RunContext, state: Any, recorder: StageRecorder
) -> tuple[RunContext, bool]:
    cancel = ctx.cancel
    cancel.check("start")
    ctx.report("import", 0.0, "reading reference STEP")
    with recorder.stage("import"):
        _stage_import(job, ctx, state)
    ctx.report("read_mesh", 0.1, "reading the deformed mesh")
    with recorder.stage("read_mesh"):
        stl = read_stl(job.mesh_file, ctx.config.unit_factor or 1.0)
        state.inputs.append(FileRecord(stl.name, stl.sha256, stl.size_bytes))
        for issue in unit_issues(stl, ctx.config.unit_factor or 1.0):
            ctx.diagnostics.add(issue)
    # the mesh's own resolution: float32 rounding and faceting error (estimated)
    sigma = math.hypot(stl.quantisation_mm, stl.sagitta_mm)
    cfg = replace(ctx.config, input_uncertainty_mm=ctx.config.input_uncertainty_mm + sigma)
    ctx = replace(ctx, config=cfg)
    cancel.check("characterise")
    ctx.report("characterise", 0.2, "characterising inputs")
    with recorder.stage("characterise"):
        ctx = _stage_characterise(job, ctx, state)
    ref = state.reference
    diag = bounding_box(ref).diagonal
    sections: dict[str, Any] = {"mesh": stl.summary()}
    V, Nt = stl.vertices, stl.normals
    reg_info = None
    with recorder.stage("register"):
        h = sample_spacing(ref)
        X, vn, labels = area_samples(ref, h)
        index = TriangleIndex(V, stl.triangles)
        if job.register:
            cancel.check("register")
            ctx.report("register", 0.3, "rigid registration of the mesh")
            R, t, reg_info = register_rigid(
                X, index, Nt, max_distance_mm=MAX_DISTANCE_REL * diag, normals=vn,
                cancel_check=lambda: cancel.check("register"),
            )  # fmt: skip
            V, Nt = (V - t) @ R, Nt @ R  # the mesh into the reference frame: R^T (v - t)
            vnorm = None if stl.vertex_normals is None else stl.vertex_normals @ R
            stl = replace(stl, vertices=V, normals=Nt, vertex_normals=vnorm)
            index = TriangleIndex(V, stl.triangles)
            if reg_info["ill_conditioned"]:
                ctx.diagnostics.add(Issue(
                    "REFERENCE.REGISTRATION_ILL_CONDITIONED", Severity.WARNING, "register",
                    f"the registration leaves a rigid motion poorly constrained (eigenvalue "
                    f"ratio {reg_info['hessian_eigen_ratio']:.2g}), e.g. the rotation of a "
                    "turned part about its axis", measured=reg_info["hessian_eigen_ratio"],
                    limit=1e-4))  # fmt: skip
    sections["registration"] = reg_info or {
        "performed": False,
        "note": "mesh used in the reference frame as given",
    }
    cancel.check("correspond")
    ctx.report("correspond", 0.4, "reference samples to the mesh")
    with recorder.stage("correspond"):
        cor = correspond(X, vn, index, Nt, max_distance_mm=MAX_DISTANCE_REL * diag,
                         cancel_check=lambda: cancel.check("correspond"))  # fmt: skip
        n_faces = len(ref.index.faces)
        bad, weak = support(labels, cor.supported, n_faces)
        E, Et = sharp_edge_samples(ref, h) if stl.sagitta_mm >= COARSE_SAGITTA_MM else (None, None)
        coarse = stl.sagitta_mm >= COARSE_SAGITTA_MM
        anchors = {} if not coarse else dict(
            facet_sag=stl.facet_sag, vertices=stl.vertices, vertex_normals=stl.vertex_normals,
            normals=vn, sigma_mm=max(stl.quantisation_mm, 1e-3),
            project_reference=lambda pts: BRepDistance(ref).distance(
                pts, cancel_check=lambda: cancel.check("correspond")).foot,
            edge_points=E, edge_tangents=Et, mesh_features=stl.feature_points,
        )  # fmt: skip
        U, field_info = (regularised_field(
            X, cor, index, Nt, cancel_check=lambda: cancel.check("correspond"), **anchors,
        ) if not bad else (cor.U, {}))  # fmt: skip
        field_info = {**field_info, "coarse_mesh_anchors": coarse}
        slip = slippage(X, vn, labels, n_faces)
    sections["correspondence"] = {**cor.summary(), "sample_spacing_mm": h, "field": field_info,
                                  "faces_without_support": [f + 1 for f in bad],
                                  "faces_with_weak_support": [f + 1 for f in weak]}  # fmt: skip
    sections["observability"] = {
        "method": "per-face slippage (Gelfand 2004) from the point-to-plane matrix of the "
                  "face's samples; slippable motions leave no trace in the mesh",
        "faces": [s for s in slip if s.get("n_slippable")],
        "tangential_displacement": "assumed (smoothness regulariser), never claimed",
    }  # fmt: skip
    state.extra_sections = sections
    ids = ref.index.faces
    if weak:
        ctx.diagnostics.add(Issue(
            "REFERENCE.WEAK_SUPPORT", Severity.WARNING, "correspond",
            f"{len(weak)} face(s) are only partly covered by the mesh",
            tuple(ids[f] for f in weak[:20]),
        ))  # fmt: skip
    if bad:
        ctx.diagnostics.add(Issue(
            "REFERENCE.TOPOLOGY_MISMATCH", Severity.ERROR, "correspond",
            f"{len(bad)} reference face(s) have no counterpart in the mesh (removed material, "
            "contact or a different part)",
            tuple(ids[f] for f in bad[:20]),
        ))  # fmt: skip
        return ctx, False
    ok = cor.supported
    field = estimated_field(X, U, ok, stl, ctx.config.direction)
    state.field = field
    cancel.check("validate_nodes")
    ctx.report("validate_nodes", 0.5, "validating the estimated field")
    with recorder.stage("validate_nodes"):
        passed = _stage_validate_nodes(job, ctx, state)
    state.measure = shape_measure(
        stl, index, lambda: state.tolerance, h, lambda: cancel.check("deviation")
    )
    return ctx, passed


def run_mode2(job: Job, ctx: RunContext) -> RunResult:
    """Run Mode 2 in-process; never raises for a failed run."""
    if job.mesh_file is None:
        raise ValueError("a Mode 2 job needs mesh_file")
    return run_pipeline(job, ctx, _front_mode2, "mode2")


__all__ = ["run_mode2"]
