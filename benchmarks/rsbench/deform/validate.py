"""Consistency checks for Mode 3 nodal data against a reference CAD (millimetres).

Every check returns pass / warn / fail with the numbers behind it. Nothing is repaired or
rescaled; a suspected unit or coordinate-system problem is reported, not corrected.
Thresholds are parameters (``Thresholds``); defaults are documented there.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopoDS import TopoDS_Shape

from ..occ_utils import bounding_box, face_map, tessellate
from .nodal_io import NodalData, NodalFormatError, read_nodal_file

PASS, WARN, FAIL = "pass", "warn", "fail"
_RANK = {PASS: 0, WARN: 1, FAIL: 2}

# Candidate unit ratios node_extent / cad_extent and the interpretation they suggest.
_UNIT_HINTS = {
    1000.0: "nodes in mm but CAD in m (or nodes in um, CAD in mm)",
    1 / 1000.0: "nodes look like metres while the CAD is in mm",
    25.4: "nodes in mm but CAD in inch",
    1 / 25.4: "nodes look like inches while the CAD is in mm",
    10.0: "nodes in mm but CAD in cm",
    0.1: "nodes look like centimetres while the CAD is in mm",
}


@dataclass
class Thresholds:
    """Defaults, all in mm unless stated. ``diag`` is the CAD bounding-box diagonal."""

    unit_ratio_pass: tuple[float, float] = (
        0.8,
        1.25,
    )  # node/CAD bbox diagonal accepted as same units
    unit_hint_rel_tol: float = 0.15  # relative tolerance when matching a known unit factor
    offset_pass_mm: float = 0.01  # median node-to-CAD distance: pass at or below
    offset_pass_rel: float = 1e-4  # ... or this fraction of diag, whichever is larger
    offset_fail_mm: float = 0.5  # fail above max(this, offset_fail_rel * diag)
    offset_fail_rel: float = 5e-3
    centre_offset_warn_rel: float = 1e-3  # bbox-centre shift as a fraction of diag
    axes_angle_warn_deg: float = (
        5.0  # principal-axis rotation; only counts if the median offset is not small
    )
    node_far_mm: float = 0.5  # a node farther than max(this, node_far_rel * diag) is "far"
    node_far_rel: float = 5e-3
    far_fraction_warn: float = 0.0  # any far node warns
    far_fraction_fail: float = 0.05
    face_min_nodes: int = 1  # nodes needed within tolerance for a face to count as covered
    face_coverage_warn: float = 1.0  # warn below full coverage
    face_coverage_fail: float = 0.5
    disp_warn_rel: float = 0.05  # max |U| / diag
    disp_fail_rel: float = 0.5
    neighbour_jump_warn: float = 0.5  # |dU| / edge length across connectivity edges
    cad_deflection_rel: float = 5e-4  # check tessellation deflection as fraction of diag
    exact_sample: int = 20  # points for the exact kernel distance check
    max_check_nodes: int = 200_000  # beyond this the proximity check uses a random subset
    seed: int = 0


@dataclass
class Check:
    name: str
    status: str
    message: str
    values: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationReport:
    checks: list[Check] = field(default_factory=list)
    thresholds: dict[str, Any] = field(default_factory=dict)

    @property
    def status(self) -> str:
        return max((c.status for c in self.checks), key=_RANK.__getitem__, default=PASS)

    def get(self, name: str) -> Check:
        return next(c for c in self.checks if c.name == name)

    def by_status(self, status: str) -> list[Check]:
        return [c for c in self.checks if c.status == status]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "checks": [asdict(c) for c in self.checks],
            "thresholds": self.thresholds,
        }

    def summary(self) -> str:
        return "\n".join(f"[{c.status.upper():4}] {c.name}: {c.message}" for c in self.checks)

    def add(self, name, status, message, **values) -> Check:
        c = Check(name, status, message, _clean(values))
        self.checks.append(c)
        return c


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _diag(lo: np.ndarray, hi: np.ndarray) -> float:
    return float(np.linalg.norm(hi - lo))


def validate_nodal_file(
    path: str | Path, cad: TopoDS_Shape | None = None, **kw
) -> ValidationReport:
    """Parse ``path`` and validate it. A parse error becomes a failed ``columns`` check."""
    try:
        data = read_nodal_file(path)
    except NodalFormatError as exc:
        rep = ValidationReport()
        rep.add("columns", FAIL, f"file cannot be parsed: {exc}")
        return rep
    return validate_nodal(data, cad, **kw)


def validate_nodal(
    data: NodalData,
    cad: TopoDS_Shape | None = None,
    *,
    thresholds: Thresholds | None = None,
    connectivity: np.ndarray | None = None,
    expected_units: str = "mm",
) -> ValidationReport:
    """Run all checks. ``cad`` enables unit, coordinate-system and correspondence checks;
    ``connectivity`` (m, 2) node-index pairs (indices into the arrays) enables the jump check."""
    th = thresholds or Thresholds()
    rep = ValidationReport(thresholds=asdict(th))
    _check_columns(rep, data)
    _check_ids(rep, data)
    finite = _check_finite(rep, data)
    if not finite:
        rep.add("remaining", WARN, "geometry checks skipped because of non-finite values")
        return rep
    _check_declared_units(rep, data, expected_units)
    cad_info = None
    if cad is not None:
        lo, hi = bounding_box(cad)
        cad_info = (lo, hi, _diag(lo, hi))
        _check_units(rep, data, cad_info, th)
        _check_geometry(rep, data, cad, cad_info, th)
    _check_displacement(rep, data, cad_info, th, connectivity)
    return rep


# -- individual checks ------------------------------------------------------------------


def _check_columns(rep: ValidationReport, data: NodalData) -> None:
    ok = data.n_columns == 7
    rep.add(
        "columns",
        PASS if ok else FAIL,
        f"{data.n_columns} columns" + ("" if ok else " (expected 7)"),
        n_columns=data.n_columns,
        has_header=data.has_header,
        delimiter=data.delimiter,
    )


def _check_ids(rep: ValidationReport, data: NodalData) -> None:
    ids = data.ids
    uniq, counts = np.unique(ids, return_counts=True)
    dup = uniq[counts > 1]
    if len(dup):
        rep.add(
            "duplicate_ids",
            FAIL,
            f"{len(dup)} node IDs occur more than once",
            n_duplicate_ids=len(dup),
            examples=dup[:10],
        )
    else:
        rep.add("duplicate_ids", PASS, "all node IDs are unique", n=len(ids))
    if len(uniq):
        span = int(uniq[-1] - uniq[0] + 1)
        gaps = span - len(uniq)
        rep.add(
            "missing_ids",
            PASS if gaps == 0 else WARN,
            "IDs contiguous" if gaps == 0 else f"{gaps} IDs missing inside [{uniq[0]}, {uniq[-1]}]",
            n_missing=gaps,
            id_min=int(uniq[0]),
            id_max=int(uniq[-1]),
            note="gaps are normal when the node file is a subset of an FE model",
        )
    nonpos = int(np.sum(ids <= 0))
    if nonpos:
        rep.add("positive_ids", WARN, f"{nonpos} IDs are <= 0", n_nonpositive=nonpos)


def _check_finite(rep: ValidationReport, data: NodalData) -> bool:
    bad_x = ~np.isfinite(data.X).all(axis=1)
    bad_u = ~np.isfinite(data.U).all(axis=1)
    n_nan = int(np.isnan(data.X).sum() + np.isnan(data.U).sum())
    n_inf = int(np.isinf(data.X).sum() + np.isinf(data.U).sum())
    ok = not (bad_x.any() or bad_u.any())
    rep.add(
        "finite",
        PASS if ok else FAIL,
        "all values finite" if ok else f"{n_nan} NaN and {n_inf} inf values",
        n_nan=n_nan,
        n_inf=n_inf,
        rows_bad=int((bad_x | bad_u).sum()),
    )
    return ok


def _check_declared_units(rep: ValidationReport, data: NodalData, expected: str) -> None:
    declared = data.metadata.get("units")
    if declared is None:
        rep.add("declared_units", WARN, "no units declared in the file header", expected=expected)
    elif declared.strip().lower() != expected.lower():
        rep.add(
            "declared_units",
            FAIL,
            f"file declares units {declared!r}, benchmark expects {expected!r}",
            declared=declared,
            expected=expected,
        )
    else:
        rep.add("declared_units", PASS, f"declared units {declared!r}", declared=declared)


def _check_units(rep: ValidationReport, data: NodalData, cad_info, th: Thresholds) -> None:
    lo, hi, diag = cad_info
    nlo, nhi = data.X.min(axis=0), data.X.max(axis=0)
    ratio = _diag(nlo, nhi) / diag if diag > 0 else float("nan")
    ext_ratio = (nhi - nlo) / np.where(hi - lo > 0, hi - lo, np.nan)
    a, b = th.unit_ratio_pass
    if a <= ratio <= b:
        rep.add("units", PASS, f"node/CAD bbox diagonal ratio {ratio:.4g}", ratio=ratio,
                axis_ratios=ext_ratio)  # fmt: skip
        return
    hint = next(
        (
            txt
            for f, txt in _UNIT_HINTS.items()
            if abs(np.log(ratio / f)) < np.log1p(th.unit_hint_rel_tol)
        ),
        None,
    )
    if hint:
        rep.add("units", FAIL, f"ratio {ratio:.4g}: {hint}", ratio=ratio, axis_ratios=ext_ratio,
                suggested_factor=1.0 / ratio, hint=hint)  # fmt: skip
    else:
        rep.add("units", WARN, f"ratio {ratio:.4g} matches no common unit factor; partial node "
                "coverage or scale mismatch", ratio=ratio, axis_ratios=ext_ratio)  # fmt: skip


def _check_geometry(rep, data, cad, cad_info, th: Thresholds) -> None:
    lo, hi, diag = cad_info
    if diag <= 0:
        return
    deflection = th.cad_deflection_rel * diag
    mesh_gt = tessellate(cad, deflection, 0.2)
    mesh = trimesh.Trimesh(mesh_gt.vertices, mesh_gt.triangles, process=False)
    X = data.X
    idx_all = np.arange(len(X))
    if len(X) > th.max_check_nodes:
        idx_all = np.random.default_rng(th.seed).choice(len(X), th.max_check_nodes, replace=False)
    pts = X[idx_all]
    closest, dist, _ = trimesh.proximity.closest_point(mesh, pts)
    med, p95, mx = float(np.median(dist)), float(np.percentile(dist, 95)), float(dist.max())

    # exact kernel distances on a sample
    rng = np.random.default_rng(th.seed)
    sample = rng.choice(len(pts), min(th.exact_sample, len(pts)), replace=False)
    exact = np.array([_exact_distance(cad, pts[i]) for i in sample])
    exact_med, exact_max = float(np.median(exact)), float(exact.max())
    mesh_err = float(np.max(np.abs(dist[sample] - exact))) if len(sample) else 0.0

    # rigid offset diagnostics (not applied)
    centre_shift = X.min(axis=0) / 2 + X.max(axis=0) / 2 - (lo + hi) / 2
    centre_rel = float(np.linalg.norm(centre_shift) / diag)
    angle = _principal_axes_angle(X, mesh_gt.vertices)
    t_est, med_after = _translation_estimate(mesh, pts, centre_shift)

    pass_tol = max(th.offset_pass_mm, th.offset_pass_rel * diag)
    fail_tol = max(th.offset_fail_mm, th.offset_fail_rel * diag)
    if med <= pass_tol:
        st, msg = PASS, f"median node-to-CAD distance {med:.3g} mm"
    elif med <= fail_tol:
        st, msg = WARN, f"median node-to-CAD distance {med:.3g} mm exceeds {pass_tol:.3g} mm"
    else:
        st, msg = FAIL, f"median node-to-CAD distance {med:.3g} mm exceeds {fail_tol:.3g} mm"
    rep.add(
        "node_to_cad_distance",
        st,
        msg,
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

    rigid = centre_rel > th.centre_offset_warn_rel or (
        angle is not None and angle > th.axes_angle_warn_deg and med > pass_tol
    )
    explained = med > pass_tol and med_after < 0.5 * med
    if rigid or explained:
        rep.add(
            "coordinate_system",
            FAIL if (med > fail_tol or explained) else WARN,
            "nodes look rigidly offset/rotated against the CAD frame "
            f"(bbox-centre shift {np.round(centre_shift, 6).tolist()} mm)",
            bbox_centre_shift_mm=centre_shift,
            bbox_centre_shift_rel_diag=centre_rel,
            principal_axes_angle_deg=angle,
            translation_estimate_mm=t_est,
            median_after_translation_mm=med_after,
            note="diagnostic only; coordinates were not changed",
        )
    else:
        rep.add(
            "coordinate_system",
            PASS,
            "no rigid offset detected",
            bbox_centre_shift_rel_diag=centre_rel,
            principal_axes_angle_deg=angle,
        )

    # geometric correspondence
    far_tol = max(th.node_far_mm, th.node_far_rel * diag)
    far = dist > far_tol
    far_frac = float(far.mean())
    st = (
        FAIL
        if far_frac > th.far_fraction_fail
        else WARN
        if far_frac > th.far_fraction_warn
        else PASS
    )
    rep.add(
        "nodes_far_from_cad",
        st,
        f"{int(far.sum())} of {len(pts)} nodes farther than {far_tol:.3g} mm from any CAD face",
        n_far=int(far.sum()),
        fraction=far_frac,
        tol_mm=far_tol,
    )
    n_faces = face_map(cad).Size()
    counts = _face_node_counts(mesh_gt, pts, far_tol, n_faces)
    covered = counts >= th.face_min_nodes
    cov = float(covered.mean())
    st = FAIL if cov < th.face_coverage_fail else WARN if cov < th.face_coverage_warn else PASS
    rep.add(
        "face_coverage",
        st,
        f"{int(covered.sum())} of {n_faces} CAD faces have >= {th.face_min_nodes} node(s) "
        f"within {far_tol:.3g} mm",
        fraction=cov,
        uncovered_faces=(np.nonzero(~covered)[0] + 1)[:50],
        nodes_per_face_min=int(counts.min(initial=0)) if n_faces else 0,
    )


def _face_node_counts(mesh_gt, pts: np.ndarray, tol: float, n_faces: int) -> np.ndarray:
    """Nodes within ``tol`` of each face (a node on a shared edge counts for every face)."""
    counts = np.zeros(n_faces, dtype=np.int64)
    for fi in range(1, n_faces + 1):
        tri = mesh_gt.triangles[mesh_gt.face_ids == fi]
        if len(tri) == 0:
            continue
        verts = mesh_gt.vertices[tri]
        lo, hi = verts.reshape(-1, 3).min(axis=0) - tol, verts.reshape(-1, 3).max(axis=0) + tol
        near = np.all((pts >= lo) & (pts <= hi), axis=1)
        if not near.any():
            continue
        sub = trimesh.Trimesh(mesh_gt.vertices, tri, process=False)
        _, d, _ = trimesh.proximity.closest_point(sub, pts[near])
        counts[fi - 1] = int(np.sum(d <= tol))
    return counts


def _exact_distance(shape: TopoDS_Shape, p: np.ndarray) -> float:
    vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(*[float(c) for c in p])).Vertex()
    d = BRepExtrema_DistShapeShape(vertex, shape)
    d.Perform()
    return float(d.Value())


def _principal_axes_angle(nodes: np.ndarray, cad_pts: np.ndarray) -> float | None:
    """Largest angle between matching principal axes (deg); None if eigenvalues are not distinct."""

    def axes(P):
        w, v = np.linalg.eigh(np.cov(P.T))
        return w, v

    w1, v1 = axes(nodes)
    w2, v2 = axes(cad_pts)
    if min(np.diff(w1).min(), np.diff(w2).min()) < 0.05 * max(w1.max(), w2.max()):
        return None
    cosines = np.clip(np.abs(np.sum(v1 * v2, axis=0)), 0, 1)
    return float(np.degrees(np.arccos(cosines.min())))


def _translation_estimate(mesh, pts, start, iterations: int = 8):
    """Translation-only ICP onto the CAD mesh, starting at the bbox-centre shift (diagnostic)."""
    t = np.asarray(start, dtype=np.float64).copy()
    sub = pts if len(pts) <= 5000 else pts[:: len(pts) // 5000]
    for _ in range(iterations):
        closest, _, _ = trimesh.proximity.closest_point(mesh, sub - t)
        t = t - np.mean(closest - (sub - t), axis=0)
        t = t.copy()
    _, d, _ = trimesh.proximity.closest_point(mesh, sub - t)
    # t above is the estimated shift of the nodes relative to the CAD: nodes - t lie on the CAD
    return t, float(np.median(d))


def _check_displacement(rep, data, cad_info, th: Thresholds, connectivity) -> None:
    mag = np.linalg.norm(data.U, axis=1)
    if cad_info is not None:
        diag = cad_info[2]
    else:
        diag = _diag(data.X.min(axis=0), data.X.max(axis=0))
    mx = float(mag.max()) if len(mag) else 0.0
    rel = mx / diag if diag > 0 else float("nan")
    if mx == 0:
        st, msg = WARN, "all displacements are zero"
    elif rel > th.disp_fail_rel:
        st, msg = FAIL, f"max |U| = {mx:.4g} mm is {rel:.3g} of the model diagonal"
    elif rel > th.disp_warn_rel:
        st, msg = WARN, f"max |U| = {mx:.4g} mm is {rel:.3g} of the model diagonal"
    else:
        st, msg = PASS, f"max |U| = {mx:.4g} mm ({rel:.3g} of the model diagonal)"
    rep.add(
        "displacement_magnitude",
        st,
        msg,
        max_mm=mx,
        mean_mm=float(mag.mean()) if len(mag) else 0.0,
        relative_to_diagonal=rel,
        diagonal_mm=diag,
    )
    if connectivity is not None:
        e = np.asarray(connectivity, dtype=np.int64)
        length = np.linalg.norm(data.X[e[:, 0]] - data.X[e[:, 1]], axis=1)
        jump = np.linalg.norm(data.U[e[:, 0]] - data.U[e[:, 1]], axis=1)
        ratio = jump / np.where(length > 0, length, np.nan)
        worst = float(np.nanmax(ratio)) if len(ratio) else 0.0
        rep.add(
            "neighbour_jump",
            WARN if worst > th.neighbour_jump_warn else PASS,
            f"max |dU| / edge length = {worst:.3g} over {len(e)} edges",
            max_ratio=worst,
            n_edges=len(e),
            n_above=int(np.sum(ratio > th.neighbour_jump_warn)),
        )
