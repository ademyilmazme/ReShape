"""Topology-preserving geometry replacement on a copy of the converted reference (VS2).

Three steps, kept apart since report 39:

1. **prediction**: the new surface of every face (a morphed patch, or the refit of a face kept
   analytic). They come from the caller;
2. **shared entities**: one point per vertex and one 3D curve per edge. The morph solves them for
   the whole network (``surfnet.Skeleton``, argument ``skeleton``) and its faces follow them.
   Without a skeleton (a caller that only has surfaces) they are read off the surfaces
   (``averaged_skeleton``): the mean of the adjacent new surfaces along their fixed pcurves,
   moved onto the kept refits, the ends tapered onto the vertices;
3. **realization** (``kernel.realize``): the kernel shape with exactly this geometry, tolerances
   measured, read back. It does not solve another approximation.

What VS2 and VS3 established stays: the working shape is a ``BRepBuilderAPI_Copy`` of the
``NurbsConvert`` result (never the reference) with the entity map verified; geometry is replaced in
place with ``BRep_Builder``; seam pcurve pairs in stored order; degenerate edges keep their
pcurves; tolerances are the measured deviations (``ShapeAnalysis_Edge.CheckSameParameter`` at
23/47/101/257 points, vertex distances) times 1.02; faces keep ``Precision::Confusion``; a kept
analytic face gets the refitted ``Geom_*`` surface and pcurves derived in closed form from the
final 3D edges. Nothing is raised to make a check pass: the pipeline reverts a kept face whose
adjacent edge or vertex measures above its share.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from OCC.Core.GeomAPI import GeomAPI_Interpolate
from OCC.Core.gp import gp_Pnt
from OCC.Core.TColgp import TColgp_HArray1OfPnt
from OCC.Core.TColStd import TColStd_HArray1OfReal

from ..core.errors import KernelError
from ..geometry.bspline import Patch
from ..geometry.primitives import AnalyticFace, pole_point, snap_to_primitives
from ..surfnet import Skeleton
from ..surfnet.skeleton import graded
from .convert import NurbsModel
from .guard import check_done, occ_guard
from .realize import (
    MARGIN,
    MIN_TOL,
    Working,
    curve_to_geom,
    fail,
    invalid_faces,
    realize,
    working_copy,
)
from .shapes import ShapeHandle

N_FINE = 257  # samples per edge (material points)
# Gauss-Newton stop of the snap onto kept surfaces (P5.2): the default 1e-12 mm is below the
# rounding of coordinates of 100 mm, so every snap ran all 60 iterations (SimJEB 417: 82 % of
# the update); 1e-9 mm is 5e4 x below the edge-curve fit tolerance at tau = 0.05 mm
SNAP_CONVERGENCE_MM = 1e-9


@dataclass(frozen=True, slots=True, eq=False)
class UpdateResult:
    handle: ShapeHandle
    edge_tolerance: dict[int, float]  # 0-based edge index -> measured tolerance set
    vertex_tolerance: np.ndarray
    vertex_faces: tuple[frozenset[int], ...] = ()  # per vertex: 0-based faces meeting there
    report: dict[str, Any] = field(default_factory=dict)


def _interp(T: np.ndarray, Q: np.ndarray, step: int):
    idx = np.arange(0, len(T), step)
    if idx[-1] != len(T) - 1:
        idx = np.r_[idx, len(T) - 1]
    pts = TColgp_HArray1OfPnt(1, len(idx))
    prm = TColStd_HArray1OfReal(1, len(idx))
    for k, j in enumerate(idx):
        pts.SetValue(k + 1, gp_Pnt(*map(float, Q[j])))
        prm.SetValue(k + 1, float(T[j]))
    try:  # the constructor itself raises Standard_ConstructionError for coincident points
        it = GeomAPI_Interpolate(pts, prm, False, 1e-9)
        it.Perform()
    except RuntimeError as exc:
        raise fail(f"edge interpolation through {len(idx)} samples: {exc}") from exc
    check_done(it, "edge_interpolation")
    return it.Curve()


def fit_edge_curve(T: np.ndarray, Q: np.ndarray, tol_fit: float):
    """B-spline curve through ``Q`` at parameters ``T`` (subset 4, 2, 1 until within
    ``tol_fit`` at every sample). Returns ``(curve, max deviation at the samples, note)``.

    ``note`` is empty unless the full-resolution fits all failed (VS5: SimJEB 183, edge ``E982``,
    0.028 mm long: ``GeomAPI_Interpolate`` raises when two consecutive interpolation points
    are closer than its tolerance, which the tapering of the ends onto the vertices can cause on
    a very short edge). The fallback is a fit through fewer samples (every 8th, 16th, ... up to
    the two end points); its deviation from the samples is returned and is part of the
    measured edge tolerance (``CheckSameParameter`` against the faces), so S6 judges it like
    any other edge."""
    best = None
    for step in (4, 2, 1):
        try:
            c = _interp(T, Q, step)
        except KernelError:
            continue
        dev = float(max(np.linalg.norm(np.array(c.Value(float(t)).Coord()) - q)
                        for t, q in zip(T, Q, strict=True)))  # fmt: skip
        best = (c, dev)
        if dev <= tol_fit:
            break
    if best is not None:
        return best[0], best[1], ""
    for step in (8, 16, 32, 64, 128, len(T) - 1):
        try:
            c = _interp(T, Q, step)
        except KernelError:
            continue
        dev = float(max(np.linalg.norm(np.array(c.Value(float(t)).Coord()) - q)
                        for t, q in zip(T, Q, strict=True)))  # fmt: skip
        return c, dev, f"interpolation through every {step}th of {len(T)} samples"
    raise fail("no interpolating edge curve could be built")


def averaged_skeleton(
    model: NurbsModel,
    work: Working,
    morphed: tuple[Patch, ...],
    A: Mapping[int, AnalyticFace],
    fit_tol_mm: float,
    snap_tol_mm: float,
    slip_mm: Mapping[int, float] | None,
) -> tuple[np.ndarray, dict[int, Any], dict[str, Any]]:
    """Vertices and edge curves read off the surfaces along the fixed pcurves (module docstring,
    step 2 without a solved skeleton): ``(vertices, curves, report)``."""

    def cap(fks) -> float:
        """Largest move accepted when snapping a point of these faces. On an edge or vertex of
        kept faces only, the material points carry no tangential slip, so the allowance grows by
        the slip evidence of those faces; next to a morphed face it is ``snap_tol_mm``."""
        if slip_mm and set(fks) <= set(A):
            return snap_tol_mm + max((slip_mm.get(k, 0.0) for k in fks), default=0.0)
        return snap_tol_mm

    idx = work.handle.index
    nv = len(idx.vertices)
    acc, cnt = np.zeros((nv, 3)), np.zeros(nv)  # morphed-face evaluations (all faces if none)
    acc_a, cnt_a = np.zeros((nv, 3)), np.zeros(nv)  # kept-face evaluations
    v_faces = vertex_faces(work)
    v_pole: dict[int, int] = {}  # vertex -> kept analytic face with a degenerate edge there
    traces: dict[tuple[int, int], list[np.ndarray]] = {}
    for r in work.records:
        for ent in r.entries:
            for uv in ent.uv:
                if ent.fk in A:
                    P = model.patches[ent.fk].evaluate(uv[:, 0], uv[:, 1])
                    G = A[ent.fk].map_points(P)
                else:
                    G = morphed[ent.fk].evaluate(uv[:, 0], uv[:, 1])
                traces.setdefault((r.e, ent.fk), []).append(G)
                tgt, n = (acc_a, cnt_a) if ent.fk in A else (acc, cnt)
                tgt[r.v0] += G[0]
                tgt[r.v1] += G[-1]
                n[r.v0] += 1
                n[r.v1] += 1
            if r.degenerate and ent.fk in A:
                v_pole[r.v0] = v_pole[r.v1] = ent.fk
    if (cnt + cnt_a == 0).any():
        raise fail("a vertex has no incident face evaluation")
    V = np.where(
        cnt[:, None] > 0, acc / np.maximum(cnt, 1)[:, None], acc_a / np.maximum(cnt_a, 1)[:, None]
    )  # morphed faces carry the slip
    n_snapped_v = 0
    for v in range(nv):
        fks = v_faces[v]
        if v in v_pole:  # pole / apex of a kept face: the exact point of the refit
            p = pole_point(A[v_pole[v]].kind, A[v_pole[v]].kernel_frame(), V[v])
            if p is not None:
                V[v] = p
            continue
        sv = [(A[k].kind, A[k].kernel_frame()) for k in sorted(fks) if k in A]
        if sv:
            S = snap_to_primitives(V[v][None], sv, tol=SNAP_CONVERGENCE_MM)[0]
            if np.abs(S - V[v]).max() <= cap(fks):
                V[v] = S
                n_snapped_v += 1
    curves: dict[int, Any] = {}
    fit_dev: dict[int, float] = {}
    fit_fallback: dict[str, dict[str, Any]] = {}
    n_snapped_e = 0
    for r in work.records:
        if r.degenerate:
            continue
        fks = {ent.fk for ent in r.entries}
        by_face = [(ent.fk, G) for ent in r.entries for G in traces[(r.e, ent.fk)]]
        free = [G for k, G in by_face if k not in A]
        Q = np.mean(free or [G for _, G in by_face], axis=0)
        if fks & set(A):
            sv = [(A[k].kind, A[k].kernel_frame()) for k in sorted(fks & set(A))]
            S = snap_to_primitives(Q, sv, tol=SNAP_CONVERGENCE_MM)
            if np.abs(S - Q).max() <= cap(fks):  # shallow angles amplify the move
                Q = S
                n_snapped_e += 1
        m = len(Q)
        n_t = max(3, m // 10)
        w = np.zeros(m)
        w[:n_t] = 0.5 * (1 + np.cos(np.pi * np.arange(n_t) / n_t))
        Q = Q + w[:, None] * (V[r.v0] - Q[0]) + w[::-1][:, None] * (V[r.v1] - Q[-1])
        with occ_guard("edge_curve", entities=(idx.edges[r.e],)):
            curves[r.e], fit_dev[r.e], note = fit_edge_curve(r.t, Q, fit_tol_mm)
            if note:
                dev = {"note": note, "deviation_at_samples_mm": fit_dev[r.e]}
                fit_fallback[idx.edges[r.e]] = dev
    return (
        V,
        curves,
        {
            "source": "mean of the adjacent surfaces along their pcurves",
            "edge_curve_fit_dev_max_mm": max(fit_dev.values(), default=0.0),
            "edge_fit_fallbacks": fit_fallback,
            "snapped_edges": n_snapped_e,
            "snapped_vertices": n_snapped_v,
        },
    )


def vertex_faces(work: Working) -> tuple[frozenset[int], ...]:
    out: list[set[int]] = [set() for _ in work.handle.index.vertices]
    for r in work.records:
        for ent in r.entries:
            out[r.v0].add(ent.fk)
            out[r.v1].add(ent.fk)
    return tuple(frozenset(f) for f in out)


def update_geometry(
    model: NurbsModel,
    morphed: tuple[Patch, ...],
    *,
    fit_tol_mm: float,
    analytic: Mapping[int, AnalyticFace] | None = None,
    snap_tol_mm: float = 0.0,
    slip_mm: Mapping[int, float] | None = None,
    skeleton: Skeleton | None = None,
) -> UpdateResult:
    """Replace every face surface of a copy of ``model.handle`` by ``morphed[k]`` (or, for the
    faces in ``analytic``, by the refitted analytic surface) and its edges and vertices by those of
    ``skeleton`` (module docstring). Topology and entity order are unchanged. Raises
    ``AnalyticFaceError`` if a kept face cannot be given consistent pcurves."""
    t0 = time.perf_counter()
    A: Mapping[int, AnalyticFace] = analytic or {}

    def params(e: int, a: float, b: float) -> np.ndarray:
        if skeleton is None or e not in skeleton.edges:
            return np.linspace(a, b, N_FINE)
        P = skeleton.points(e, np.linspace(a, b, 65))
        return graded(a, b, N_FINE, float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()))

    work = working_copy(model, morphed, params)
    if skeleton is None:
        V, curves, shared = averaged_skeleton(model, work, morphed, A, fit_tol_mm, snap_tol_mm,
                                              slip_mm)  # fmt: skip
        slip = {k + 1: v for k, v in (slip_mm or {}).items()}
        shared.update(snap_tol_mm=snap_tol_mm, snap_slip_allowance_mm=slip)
    else:
        V = skeleton.vertices
        curves = {e: curve_to_geom(s.curve) for e, s in skeleton.edges.items()}
        missing = [r.e + 1 for r in work.records if not r.degenerate and r.e not in curves]
        if missing:
            raise fail(f"the solved skeleton has no curve for the edges {missing[:10]}")
        coarse = {work.handle.index.edges[e]: s for e, s in skeleton.edges.items()
                  if s.interpolation_mm > fit_tol_mm}  # fmt: skip
        shared = {"source": "solved skeleton of the surface network",
                  "edge_curve_fit_dev_max_mm": max(
                      (s.interpolation_mm for s in skeleton.edges.values()), default=0.0),
                  "edge_fit_fallbacks": {
                      name: {"note": f"interpolation with {s.curve.n} poles",
                             "deviation_at_samples_mm": s.interpolation_mm}
                      for name, s in coarse.items()}}  # fmt: skip
    # pcurve evaluation agrees with the 3D samples within the edge fit tolerance
    edge_tol, v_tol, back = realize(work, morphed, A, V, curves, fit_tol_mm)
    conv = model.handle
    result = ShapeHandle.from_shape(work.handle.shape, f"morph:{conv.origin}",
                                    prefix=conv.index.prefix)  # fmt: skip
    report = {
        "method": "topology-preserving update of a copy of the NurbsConvert result "
                  "(Phase 3 probe); tolerances measured, never raised to pass a check",
        "shared_entities": shared.pop("source"),
        "edge_curve_fit_tol_mm": fit_tol_mm,
        "edge_tolerance_max_mm": max(edge_tol.values(), default=MIN_TOL),
        "vertex_tolerance_max_mm": float(v_tol.max()) if len(v_tol) else MIN_TOL,
        "face_tolerance_mm": MIN_TOL,
        "analytic_faces_kept": sorted(k + 1 for k in A),
        **shared,
        "readback": back,
        "margin": MARGIN,
        "seconds": time.perf_counter() - t0,
    }  # fmt: skip
    return UpdateResult(result, edge_tol, v_tol, vertex_faces(work), report)


__all__ = [
    "UpdateResult",
    "averaged_skeleton",
    "fit_edge_curve",
    "invalid_faces",
    "update_geometry",
]
