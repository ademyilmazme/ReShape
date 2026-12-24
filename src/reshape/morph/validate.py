"""Consistency checks of a nodal field against the reference CAD (all lengths in mm).

Promoted from ``benchmarks/rsbench/deform/validate.py`` (Phase 2, E8 inputs), changes:

- thresholds come from ``NodalThresholds`` (configuration, defaults unchanged except the
  subset limit); results are a ``NodalValidationReport`` plus ``Issue`` records, and the
  Phase 2 check names and numbers are preserved;
- unit and coordinate-system mismatch is a **fatal** ``UNITS.*`` issue; far nodes above the
  fail fraction and face coverage below the fail level are **fatal** ``NODAL.*`` issues;
- the exact kernel sample uses the face-based ``BRepDistance``. The prototype called
  ``BRepExtrema_DistShapeShape`` on the *solid*, which returns 0 for a node inside the
  material instead of the distance to the surface;
- bulk node-to-CAD distances use the face-labelled tessellation of ``kernel`` and the exact
  ``mesh.TriangleIndex`` instead of trimesh; the reference is tessellated on a copy;
- declared units (``# units:``) are compared with the unit factor actually applied, not with a
  fixed expectation of ``mm``; a unit-ratio hint suggests the factor to declare, never applies
  it;
- the translation estimate (diagnostic ICP) runs only when the median offset is above the pass
  level, on at most 1000 nodes;
- where the chords of the check mesh could decide whether the nodes are offset, the exact
  distances of 200 nodes do;
- new checks: displacement outliers (median + k scaled MADs), all-zero displacement, a note
  when the proximity check used a random subset; nodes may be checked with either spatial
  index method (E9).

Nothing is repaired or rescaled; a suspected unit or coordinate-system problem is reported.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict

import numpy as np

from ..core.config import NodalThresholds
from ..core.issues import Severity
from ..kernel.queries import BoundingBox, BRepDistance, bounding_box
from ..kernel.shapes import ShapeHandle
from ..kernel.tessellate import FaceMesh, tessellate
from ..mesh.spatial import TriangleIndex, count_within
from .coverage import BARE_SPACINGS, bare_faces, describe
from .nodal_io import NodalField, declared_unit
from .nodal_report import FAIL, PASS, SKIPPED, WARN, NodalValidationReport, ReportBuilder

# Candidate unit ratios node_extent / cad_extent and the interpretation they suggest.
_UNIT_HINTS = {
    1000.0: "nodes in mm but CAD in m (or nodes in um, CAD in mm)",
    1 / 1000.0: "nodes look like metres while the CAD is in mm",
    25.4: "nodes in mm but CAD in inch",
    1 / 25.4: "nodes look like inches while the CAD is in mm",
    10.0: "nodes in mm but CAD in cm",
    0.1: "nodes look like centimetres while the CAD is in mm",
}
_ICP_POINTS = 1000
_ICP_ITERATIONS = 6
_DECIDING_NODES = 200  # measured exactly where the check mesh is too coarse to decide

Cancel = Callable[[], None] | None


def validate_nodal(
    field: NodalField,
    reference: ShapeHandle,
    thresholds: NodalThresholds | None = None,
    *,
    cancel_check: Cancel = None,
    connectivity: np.ndarray | None = None,
) -> NodalValidationReport:
    """Run every check. ``connectivity`` ((m, 2) node-array index pairs) enables the
    neighbour-jump check. ``cancel_check`` may raise ``Cancelled``."""
    th = thresholds or NodalThresholds()
    rb = ReportBuilder()
    _check_columns(rb, field)
    _check_ids(rb, field)
    if not _check_finite(rb, field):
        rb.add("remaining", WARN, "geometry checks skipped because of non-finite values")
        return rb.build(asdict(th), field.n)
    _check_declared_units(rb, field)
    box = bounding_box(reference)
    _check_units(rb, field, box, th)
    if cancel_check:
        cancel_check()
    if box.diagonal > 0:
        scale_mismatch = any(i.code == "UNITS.SCALE_MISMATCH" for i in rb.issues)
        _check_geometry(rb, field, reference, box, th, cancel_check, scale_mismatch)
    _check_displacement(rb, field, box, th, connectivity)
    return rb.build(asdict(th), field.n)


# -- individual checks ------------------------------------------------------------------


def _check_columns(rb: ReportBuilder, field: NodalField) -> None:
    src = field.source
    rb.add(
        "columns",
        PASS,
        f"{src.n_columns} columns, header {'present' if src.has_header else 'absent'}, "
        f"{src.delimiter} delimiter",
        n_columns=src.n_columns,
        has_header=src.has_header,
        delimiter=src.delimiter,
        ignored_columns=list(src.ignored_columns),
    )


def _check_ids(rb: ReportBuilder, field: NodalField) -> None:
    ids = field.node_ids
    uniq, counts = np.unique(ids, return_counts=True)
    dup = uniq[counts > 1]
    if len(dup):
        rb.add(
            "duplicate_ids",
            FAIL,
            f"{len(dup)} node IDs occur more than once",
            issue=("NODAL.DUPLICATE_IDS", Severity.FATAL),
            measured=float(len(dup)),
            n_duplicate_ids=len(dup),
            examples=dup[:10],
        )
    else:
        rb.add("duplicate_ids", PASS, "all node IDs are unique", n=len(ids))
    if len(uniq):
        span = int(uniq[-1] - uniq[0] + 1)
        gaps = span - len(uniq)
        rb.add(
            "missing_ids",
            PASS if gaps == 0 else WARN,
            "IDs contiguous" if gaps == 0 else f"{gaps} IDs missing inside [{uniq[0]}, {uniq[-1]}]",
            issue=("NODAL.ID_GAPS", Severity.INFO) if gaps else None,
            measured=float(gaps),
            n_missing=gaps,
            id_min=int(uniq[0]),
            id_max=int(uniq[-1]),
            note="gaps are normal when the node file is a subset of an FE model",
        )
    nonpos = int(np.sum(ids <= 0))
    if nonpos:
        rb.add(
            "positive_ids",
            WARN,
            f"{nonpos} IDs are <= 0",
            issue=("NODAL.NONPOSITIVE_IDS", Severity.WARNING),
            measured=float(nonpos),
            n_nonpositive=nonpos,
        )


def _check_finite(rb: ReportBuilder, field: NodalField) -> bool:
    bad_x = ~np.isfinite(field.X).all(axis=1)
    bad_u = ~np.isfinite(field.U).all(axis=1)
    n_nan = int(np.isnan(field.X).sum() + np.isnan(field.U).sum())
    n_inf = int(np.isinf(field.X).sum() + np.isinf(field.U).sum())
    ok = not (bad_x.any() or bad_u.any())
    rb.add(
        "finite",
        PASS if ok else FAIL,
        "all values finite" if ok else f"{n_nan} NaN and {n_inf} inf values",
        issue=None if ok else ("INPUT.NON_FINITE", Severity.FATAL),
        measured=None if ok else float(n_nan + n_inf),
        n_nan=n_nan,
        n_inf=n_inf,
        rows_bad=int((bad_x | bad_u).sum()),
    )
    return ok


def _check_declared_units(rb: ReportBuilder, field: NodalField) -> None:
    label, factor = declared_unit(field.source.metadata)
    applied = field.unit_factor
    if applied != 1.0:
        rb.note(
            "UNITS.FACTOR_APPLIED",
            Severity.INFO,
            f"declared unit factor {applied:g} was applied to coordinates and displacements",
            measured=applied,
        )
    if label is None:
        rb.add(
            "declared_units",
            WARN,
            "no units declared in the file header; "
            + ("the declared factor was applied" if applied != 1.0 else "mm is assumed"),
            issue=("UNITS.UNDECLARED", Severity.WARNING),
            applied_factor=applied,
        )
    elif factor is None or abs(factor - applied) > 1e-9 * max(factor, applied):
        reason = "unrecognised unit" if factor is None else f"implies factor {factor:g}"
        rb.add(
            "declared_units",
            FAIL,
            f"file declares units {label!r} ({reason}) but the applied unit factor is {applied:g}",
            issue=("UNITS.DECLARED_MISMATCH", Severity.FATAL),
            measured=applied,
            limit=factor,
            declared=label,
            implied_factor=factor,
            applied_factor=applied,
        )
    else:
        rb.add("declared_units", PASS, f"declared units {label!r}", declared=label)


def _check_units(
    rb: ReportBuilder, field: NodalField, box: BoundingBox, th: NodalThresholds
) -> None:
    diag = box.diagonal
    nlo, nhi = field.X.min(axis=0), field.X.max(axis=0)
    ratio = float(np.linalg.norm(nhi - nlo) / diag) if diag > 0 else float("nan")
    extent = box.hi - box.lo
    axis_ratio = (nhi - nlo) / np.where(extent > 0, extent, np.nan)
    a, b = th.unit_ratio_pass
    if a <= ratio <= b:
        rb.add("units", PASS, f"node/CAD bbox diagonal ratio {ratio:.4g}", ratio=ratio,
               axis_ratios=axis_ratio)  # fmt: skip
        return
    hint = None
    if np.isfinite(ratio) and ratio > 0:
        hint = next(
            (
                (f, txt)
                for f, txt in _UNIT_HINTS.items()
                if abs(np.log(ratio / f)) < np.log1p(th.unit_hint_rel_tol)
            ),
            None,
        )
    if hint:
        factor, text = hint
        suggested = field.unit_factor / factor
        rb.add(
            "units",
            FAIL,
            f"ratio {ratio:.4g}: {text}; the file would need a declared unit factor of "
            f"{suggested:g} (not applied)",
            issue=("UNITS.SCALE_MISMATCH", Severity.FATAL),
            measured=ratio,
            limit=1.0,
            ratio=ratio,
            axis_ratios=axis_ratio,
            suggested_unit_factor=suggested,
            hint=text,
        )
    else:
        rb.add(
            "units",
            WARN,
            f"ratio {ratio:.4g} matches no common unit factor; partial node coverage or scale "
            "mismatch",
            issue=("UNITS.SCALE_SUSPECT", Severity.WARNING),
            measured=ratio,
            limit=1.0,
            ratio=ratio,
            axis_ratios=axis_ratio,
        )


def _principal_axes_angle(nodes: np.ndarray, cad_pts: np.ndarray) -> float | None:
    """Largest angle between matching principal axes (deg); None if eigenvalues are not distinct."""
    w1, v1 = np.linalg.eigh(np.cov(nodes.T))
    w2, v2 = np.linalg.eigh(np.cov(cad_pts.T))
    if min(np.diff(w1).min(), np.diff(w2).min()) < 0.05 * max(w1.max(), w2.max()):
        return None
    cosines = np.clip(np.abs(np.sum(v1 * v2, axis=0)), 0, 1)
    return float(np.degrees(np.arccos(cosines.min())))


def _translation_estimate(
    nearest: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
    pts: np.ndarray,
    start: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Translation-only ICP onto the CAD from the bbox-centre shift (diagnostic); ``nearest`` gives
    the points of the CAD nearest to some points, and their distances.

    Returns ``t`` such that ``nodes - t`` lie on the CAD, and the median distance after it.
    """
    t = np.asarray(start, dtype=np.float64).copy()
    for _ in range(_ICP_ITERATIONS):
        moved = pts - t
        t = t - np.mean(nearest(moved)[0] - moved, axis=0)
    return t, float(np.median(nearest(pts - t)[1]))


def _face_node_counts(
    mesh: FaceMesh, pts: np.ndarray, tol: float, method: str, cancel_check: Cancel
) -> np.ndarray:
    """Nodes within ``tol`` of each face, that is of one of its triangles (a node on a shared edge
    counts for every face). ``method`` is kept for the signature: the answer does not depend on
    the index used to find candidates."""
    del method
    counts = np.zeros(mesh.n_faces, dtype=np.int64)
    if not len(pts):
        return counts
    axis = int(np.argmax(np.ptp(pts, axis=0)))
    pts = pts[np.argsort(pts[:, axis])]
    order = np.argsort(mesh.face_index, kind="stable")
    start = np.searchsorted(mesh.face_index[order], np.arange(mesh.n_faces + 1))
    for fi in range(mesh.n_faces):
        if cancel_check:
            cancel_check()
        t = mesh.vertices[mesh.triangles[order[start[fi] : start[fi + 1]]]]  # (m, 3, 3)
        if not len(t):
            continue
        lo, hi = t.min(axis=(0, 1)) - tol, t.max(axis=(0, 1)) + tol
        first, last = np.searchsorted(pts[:, axis], (lo[axis], np.nextafter(hi[axis], np.inf)))
        near = pts[first:last]
        near = near[np.all((near >= lo) & (near <= hi), axis=1)]
        counts[fi] = count_within(near, t, tol)
    return counts


def _check_geometry(
    rb: ReportBuilder,
    field: NodalField,
    reference: ShapeHandle,
    box: BoundingBox,
    th: NodalThresholds,
    cancel_check: Cancel,
    scale_mismatch: bool = False,
) -> None:
    diag = box.diagonal
    deflection = th.cad_deflection_rel * diag
    mesh = tessellate(reference, deflection, 0.2)
    if mesh.angular_deflection_rad != mesh.requested_angular_rad:
        rb.note(
            "KERNEL.TESSELLATION_FALLBACK",
            Severity.WARNING,
            f"the mesher left face(s) {[f + 1 for f in mesh.fallback_faces][:10] or 'unknown'} "
            f"without triangulation at the angular deflection "
            f"{mesh.requested_angular_rad:g} rad; the nodal proximity check used "
            f"{mesh.angular_deflection_rad:g} rad with the same linear deflection "
            f"{deflection:.3g} mm",
            measured=mesh.angular_deflection_rad,
            limit=mesh.requested_angular_rad,
        )
    index = TriangleIndex(mesh.vertices, mesh.triangles, th.proximity_method)
    X = field.X
    if len(X) > th.max_check_nodes:
        chosen = np.sort(np.random.default_rng(th.seed).choice(len(X), th.max_check_nodes, False))
        pts = X[chosen]
        rb.note(
            "NODAL.SUBSET_CHECKED",
            Severity.INFO,
            f"proximity checks used a random subset of {len(pts)} of {len(X)} nodes",
            measured=float(len(pts)),
            limit=float(len(X)),
        )
    else:
        pts = X
    dist = index.nearest(pts, cancel_check=cancel_check).distance
    med, p95, mx = float(np.median(dist)), float(np.percentile(dist, 95)), float(dist.max())
    pass_tol = max(th.offset_pass_mm, th.offset_pass_rel * diag)
    fail_tol = max(th.offset_fail_mm, th.offset_fail_rel * diag)
    far_tol = max(th.node_far_mm, th.node_far_rel * diag)

    # rigid offset diagnostics (never applied). The kernel's box holds the poles of spline faces
    # too (SimJEB 220: 48 mm below the part), the vertices of the check mesh lie on the CAD
    middle = mesh.vertices.min(axis=0) / 2 + mesh.vertices.max(axis=0) / 2
    centre_shift = X.min(axis=0) / 2 + X.max(axis=0) / 2 - middle
    centre_rel = float(np.linalg.norm(centre_shift) / diag)
    angle = _principal_axes_angle(X, mesh.vertices)
    # the chords of a bent sheet all lie on one side of it, by more than the pass level: near the
    # CAD exact distances decide
    close = (med > pass_tol or centre_rel > th.centre_offset_warn_rel) and (
        med <= fail_tol + deflection and not scale_mismatch
    )

    # exact kernel distances on a sample (face-based: valid for nodes inside the material)
    engine = BRepDistance(reference)
    rng = np.random.default_rng(th.seed)
    wanted = max(th.exact_sample, _DECIDING_NODES) if close else th.exact_sample
    sample = np.sort(rng.choice(len(pts), min(wanted, len(pts)), replace=False))
    exact = engine.distance(pts[sample], cancel_check=cancel_check).distance
    exact_med = float(np.median(exact)) if len(exact) else 0.0
    exact_max = float(exact.max()) if len(exact) else 0.0
    mesh_err = float(np.max(np.abs(dist[sample] - exact))) if len(sample) else 0.0

    judged, largest = (exact_med, max(exact_max, mx)) if close else (med, mx)
    if close and mx <= far_tol:  # those farthest from the check mesh: the largest exact distance
        last = pts[np.argsort(dist)[-_DECIDING_NODES:]]
        exact_max = max(
            exact_max, float(engine.distance(last, cancel_check=cancel_check).distance.max())
        )
        largest = exact_max

    def nearest(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if close:
            on_cad = engine.distance(p, cancel_check=cancel_check)
            return on_cad.foot, on_cad.distance
        on_mesh = index.nearest(p, cancel_check=cancel_check)
        return on_mesh.point, on_mesh.distance

    t_est, med_after = (None, None)
    if judged > pass_tol:
        some = pts[sample] if close else pts[:: max(1, len(pts) // _ICP_POINTS)]
        t_est, med_after = _translation_estimate(nearest, some, centre_shift)

    if judged <= pass_tol:
        st, sev, msg = PASS, None, f"median node-to-CAD distance {judged:.3g} mm"
    elif judged <= fail_tol:
        st, sev = WARN, Severity.WARNING
        msg = f"median node-to-CAD distance {judged:.3g} mm exceeds {pass_tol:.3g} mm"
    else:
        st, sev = FAIL, Severity.ERROR
        msg = f"median node-to-CAD distance {judged:.3g} mm exceeds {fail_tol:.3g} mm"
    rb.add(
        "node_to_cad_distance",
        st,
        msg,
        issue=None if sev is None else ("NODAL.OFFSET_ABOVE_TOLERANCE", sev),
        measured=judged,
        limit=pass_tol if st == WARN else fail_tol,
        unit="mm",
        median_mm=med,
        p95_mm=p95,
        max_mm=mx,
        exact_sample_n=len(sample),
        exact_median_mm=exact_med,
        exact_max_mm=exact_max,
        mesh_vs_exact_max_diff_mm=mesh_err,
        check_deflection_mm=deflection,
        pass_tol_mm=pass_tol,
        fail_tol_mm=fail_tol,
    )

    counts = _face_node_counts(mesh, pts, far_tol, th.proximity_method, cancel_check)
    covered = counts >= th.face_min_nodes
    # nodes that lie on the CAD and on all of its faces are not offset, wherever the centre of their
    # box is: those of a coarse mesh stop short of a bent end
    amiss = largest > pass_tol or not covered.all()
    rigid = (centre_rel > th.centre_offset_warn_rel and amiss) or (
        angle is not None and angle > th.axes_angle_warn_deg and judged > pass_tol
    )
    explained = med_after is not None and med_after < 0.5 * judged
    if scale_mismatch:
        # a bbox-centre shift is meaningless when the node set has the wrong scale (VS1 fix)
        rb.add(
            "coordinate_system",
            SKIPPED,
            "not evaluated: scale mismatch",
            reason="UNITS.SCALE_MISMATCH",
        )
        rigid = explained = False
    elif rigid or explained:
        fatal = judged > fail_tol or explained
        rb.add(
            "coordinate_system",
            FAIL if fatal else WARN,
            "nodes look rigidly offset/rotated against the CAD frame "
            f"(bbox-centre shift {np.round(centre_shift, 6).tolist()} mm)",
            issue=("UNITS.COORDINATE_SYSTEM", Severity.FATAL if fatal else Severity.WARNING),
            measured=float(np.linalg.norm(centre_shift)),
            unit="mm",
            bbox_centre_shift_mm=centre_shift,
            bbox_centre_shift_rel_diag=centre_rel,
            principal_axes_angle_deg=angle,
            translation_estimate_mm=t_est,
            median_after_translation_mm=med_after,
            note="diagnostic only; coordinates were not changed",
        )
    else:
        rb.add(
            "coordinate_system",
            PASS,
            "no rigid offset detected",
            bbox_centre_shift_rel_diag=centre_rel,
            principal_axes_angle_deg=angle,
        )

    far = dist > far_tol
    far_frac = float(far.mean())
    if far_frac > th.far_fraction_fail:
        st, sev = FAIL, Severity.FATAL
    elif far_frac > th.far_fraction_warn:
        st, sev = WARN, Severity.WARNING
    else:
        st, sev = PASS, None
    rb.add(
        "nodes_far_from_cad",
        st,
        f"{int(far.sum())} of {len(pts)} nodes farther than {far_tol:.3g} mm from any CAD face",
        issue=None if sev is None else ("NODAL.FAR_NODES", sev),
        measured=far_frac,
        limit=th.far_fraction_fail if sev is Severity.FATAL else th.far_fraction_warn,
        n_far=int(far.sum()),
        fraction=far_frac,
        tol_mm=far_tol,
    )

    cov = float(covered.mean()) if mesh.n_faces else 1.0
    if cov < th.face_coverage_fail:
        st, sev = FAIL, Severity.FATAL
    elif cov < th.face_coverage_warn:
        st, sev = WARN, Severity.WARNING
    else:
        st, sev = PASS, None
    uncovered = [reference.index.faces[i] for i in np.nonzero(~covered)[0]]
    msg = (
        f"{int(covered.sum())} of {mesh.n_faces} CAD faces have >= {th.face_min_nodes} node(s) "
        f"within {far_tol:.3g} mm"
    )
    spacings = BARE_SPACINGS * (1.0 if pts is X else 1.5)  # a random subset has larger gaps
    bare = bare_faces(
        reference, mesh, index, pts[~far], dist[~far], spacings=spacings, cancel_check=cancel_check
    )
    if bare:
        msg += "; " + describe(bare, spacings)
    rb.add(
        "face_coverage",
        st,
        msg,
        issue=None if sev is None else ("NODAL.UNCOVERED_FACES", sev),
        measured=cov,
        limit=th.face_coverage_fail if sev is Severity.FATAL else th.face_coverage_warn,
        fraction=cov,
        uncovered_faces=uncovered[:50],
        n_uncovered=len(uncovered),
        nodes_per_face_min=int(counts.min(initial=0)) if mesh.n_faces else 0,
        faces_far_from_nodes=[b.to_dict() for b in bare[:50]],
        n_far_from_nodes=len(bare),
    )


def _check_displacement(
    rb: ReportBuilder,
    field: NodalField,
    box: BoundingBox,
    th: NodalThresholds,
    connectivity: np.ndarray | None,
) -> None:
    mag = np.linalg.norm(field.U, axis=1)
    diag = box.diagonal if box.diagonal > 0 else float(np.linalg.norm(np.ptp(field.X, axis=0)))
    mx = float(mag.max()) if len(mag) else 0.0
    rel = mx / diag if diag > 0 else float("nan")
    if mx == 0:
        st, sev, code = WARN, Severity.WARNING, "NODAL.ZERO_DISPLACEMENT"
        msg = "all displacements are zero"
    elif rel > th.disp_fail_rel:
        st, sev, code = FAIL, Severity.ERROR, "NODAL.DISPLACEMENT_TOO_LARGE"
        msg = f"max |U| = {mx:.4g} mm is {rel:.3g} of the model diagonal"
    elif rel > th.disp_warn_rel:
        st, sev, code = WARN, Severity.WARNING, "NODAL.DISPLACEMENT_LARGE"
        msg = f"max |U| = {mx:.4g} mm is {rel:.3g} of the model diagonal"
    else:
        st, sev, code = PASS, None, ""
        msg = f"max |U| = {mx:.4g} mm ({rel:.3g} of the model diagonal)"
    rb.add(
        "displacement_magnitude",
        st,
        msg,
        issue=None if sev is None else (code, sev),
        measured=rel,
        limit=th.disp_fail_rel if sev is Severity.ERROR else th.disp_warn_rel,
        max_mm=mx,
        mean_mm=float(mag.mean()) if len(mag) else 0.0,
        relative_to_diagonal=rel,
        diagonal_mm=diag,
    )

    med = float(np.median(mag))
    spread = np.abs(mag - med)
    mad = 1.4826 * float(np.median(spread))
    if mad == 0:  # more than half of the magnitudes are equal: use the mean absolute deviation
        mad = 1.2533 * float(spread.mean())
    is_outlier = mag > med + th.disp_outlier_mads * mad if mad > 0 else np.zeros(len(mag), bool)
    n_out = int(is_outlier.sum())
    rb.add(
        "displacement_outliers",
        WARN if n_out else PASS,
        f"{n_out} displacement magnitudes beyond median + {th.disp_outlier_mads:g} scaled MADs"
        if n_out
        else "no displacement outliers",
        issue=("NODAL.DISPLACEMENT_OUTLIERS", Severity.WARNING) if n_out else None,
        measured=float(n_out),
        n_outliers=n_out,
        median_mm=med,
        scaled_mad_mm=mad,
        node_ids=field.node_ids[is_outlier][:20] if n_out else [],
    )

    if connectivity is not None:
        e = np.asarray(connectivity, dtype=np.int64)
        length = np.linalg.norm(field.X[e[:, 0]] - field.X[e[:, 1]], axis=1)
        jump = np.linalg.norm(field.U[e[:, 0]] - field.U[e[:, 1]], axis=1)
        ratio = jump / np.where(length > 0, length, np.nan)
        worst = float(np.nanmax(ratio)) if len(ratio) else 0.0
        bad = worst > th.neighbour_jump_warn
        rb.add(
            "neighbour_jump",
            WARN if bad else PASS,
            f"max |dU| / edge length = {worst:.3g} over {len(e)} edges",
            issue=("NODAL.NEIGHBOUR_JUMP", Severity.WARNING) if bad else None,
            measured=worst,
            limit=th.neighbour_jump_warn,
            max_ratio=worst,
            n_edges=len(e),
            n_above=int(np.sum(ratio > th.neighbour_jump_warn)),
        )
