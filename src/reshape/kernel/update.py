"""Topology-preserving geometry replacement on a copy of the converted reference (VS2).

Promoted from ``research/prototypes/brep_update/update.py`` (Phase 3 probe: 24/24 valid closed
solids with the reference topology), reviewed. What is kept: the working shape is a
``BRepBuilderAPI_Copy`` of the ``NurbsConvert`` result (never the reference) with the entity map
verified; geometry is replaced in place with ``BRep_Builder`` (``UpdateFace``, ``UpdateEdge``,
``UpdateVertex``); one 3D curve per edge = the mean of the adjacent new surfaces along their
fixed pcurves, interpolated over the original edge range with the ends tapered onto the
vertices; seam pcurve pairs in stored order with the orientation compensation for REVERSED
faces; degenerate edges keep their pcurves; tolerances are the measured deviations
(``ShapeAnalysis_Edge.CheckSameParameter`` at 23/47/101/257 points, vertex distances) times
1.02; ``breptools.RemoveUnusedPCurves``.

VS3 adds kept analytic faces (``analytic``: face index -> ``AnalyticFace``): the face gets the
refitted ``Geom_*`` surface; its material points are the refit at the nominal (u, v); the
pcurves are re-derived in closed form from the final 3D edge curves (``kernel.analytic``);
edges and vertices whose faces are all kept analytic are snapped to the intersection of the
refitted surfaces (damped Gauss-Newton) if the move is within ``snap_tol_mm`` (plus the slip
allowance ``slip_mm`` where only kept faces meet); poles and apexes
are exact. Nothing is raised to make a check pass: the pipeline reverts a kept face whose
adjacent edge or vertex measures above its share.

Changes: the probe's ``settle_si`` step, which raised face
tolerances for the kernel self-interference check, is **not** ported: no tolerance is ever
raised to pass a check, faces keep ``Precision::Confusion``; failures raise ``KernelError``
instead of a private exception; the fit tolerance of the edge curves is ``1e-3`` of the target
(the probe: ``1e-3 tau``).
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepTools import breptools
from OCC.Core.Geom2d import Geom2d_Curve
from OCC.Core.GeomAPI import GeomAPI_Interpolate
from OCC.Core.gp import gp_Pnt, gp_Vec2d
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Edge
from OCC.Core.TColgp import TColgp_HArray1OfPnt
from OCC.Core.TColStd import TColStd_HArray1OfReal
from OCC.Core.TopAbs import TopAbs_FORWARD
from OCC.Core.TopExp import topexp
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import topods

from ..core.errors import KernelError
from ..geometry.bspline import Patch
from ..geometry.primitives import AnalyticFace, pole_point, snap_to_primitives
from .analytic import degenerate_pcurves, derive_pcurves, to_geom
from .convert import NurbsModel, box_shift, patch_to_geom, set_tolerance, stored_pcurves
from .guard import check_done, occ_guard
from .shapes import ShapeHandle

MIN_TOL = 1e-7  # Precision::Confusion
MARGIN = 1.02  # 2 % above the measured deviation (BRepCheck samples differently)
N_FINE = 257  # samples per edge (material points)
# Gauss-Newton stop of the snap onto kept surfaces (P5.2): the default 1e-12 mm is below the
# rounding of coordinates of 100 mm, so every snap ran all 60 iterations (SimJEB 417: 82 % of
# the update); 1e-9 mm is 5e4 x below the edge-curve fit tolerance at tau = 0.05 mm
SNAP_CONVERGENCE_MM = 1e-9
TOL_GRID_MM = 1e-9  # measured tolerances are rounded up to this grid (``_up``)


@dataclass(frozen=True, slots=True, eq=False)
class UpdateResult:
    handle: ShapeHandle
    edge_tolerance: dict[int, float]  # 0-based edge index -> measured tolerance set
    vertex_tolerance: np.ndarray
    vertex_faces: tuple[frozenset[int], ...] = ()  # per vertex: 0-based faces meeting there
    report: dict[str, Any] = field(default_factory=dict)


def _fail(msg: str) -> KernelError:
    return KernelError.create("KERNEL.BAD_STATUS", f"topology-preserving update: {msg}")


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
        raise _fail(f"edge interpolation through {len(idx)} samples: {exc}") from exc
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
    raise _fail("no interpolating edge curve could be built")


class _Entry:
    __slots__ = ("face", "fk", "pcs", "uv", "G")

    def __init__(self, fk: int, face, pcs: list) -> None:
        self.fk, self.face, self.pcs = fk, face, pcs
        self.uv: list[np.ndarray] = []
        self.G: list[np.ndarray] = []


def update_geometry(
    model: NurbsModel,
    morphed: tuple[Patch, ...],
    *,
    fit_tol_mm: float,
    analytic: Mapping[int, AnalyticFace] | None = None,
    snap_tol_mm: float = 0.0,
    slip_mm: Mapping[int, float] | None = None,
) -> UpdateResult:
    """Replace every face surface of a copy of ``model.handle`` by ``morphed[k]`` (or, for the
    faces in ``analytic``, by the refitted analytic surface) and rebuild edges and vertices
    consistently. Topology and entity order are unchanged. Raises ``AnalyticFaceError`` if a
    kept face cannot be given consistent pcurves."""
    t0 = time.perf_counter()
    A: Mapping[int, AnalyticFace] = analytic or {}

    def cap(fks) -> float:
        """Largest move accepted when snapping a point of these faces. On an edge or vertex of
        kept faces only, the material points carry no tangential slip, so the allowance grows by
        the slip evidence of those faces; next to a morphed face it is ``snap_tol_mm``."""
        if slip_mm and set(fks) <= set(A):
            return snap_tol_mm + max((slip_mm.get(k, 0.0) for k in fks), default=0.0)
        return snap_tol_mm

    conv = model.handle
    with occ_guard("brep_update_copy"):
        cp = BRepBuilderAPI_Copy(conv.shape, True, False)
        check_done(cp, "brep_update_copy")
        W = ShapeHandle.from_shape(cp.Shape(), f"update:{conv.origin}", prefix=conv.index.prefix)
    idx = W.index
    if idx.counts != conv.index.counts or idx.edge_faces != conv.index.edge_faces:
        raise _fail("the working copy differs from the converted shape")
    if not W.shape.Location().IsIdentity():
        raise _fail("shape carries a non-identity location")
    if len(morphed) != len(idx.faces):
        raise _fail("one morphed patch per face is required")
    for k, (p0, p1) in enumerate(zip(model.patches, morphed, strict=True)):
        # the morph may extend a face's box to cover its trimming curves (same surface inside)
        (a0, a1), (b0, b1) = p0.u_range, p0.v_range
        (c0, c1), (d0, d1) = p1.u_range, p1.v_range
        if c0 > a0 + 1e-9 or c1 < a1 - 1e-9 or d0 > b0 + 1e-9 or d1 < b1 - 1e-9:
            raise _fail(f"face {k + 1}: morphed patch box does not contain the converted face's")
    vmap_index = idx._maps["V"]
    nv = len(idx.vertices)
    records = []
    acc, cnt = np.zeros((nv, 3)), np.zeros(nv)  # morphed-face evaluations (all faces if none)
    acc_a, cnt_a = np.zeros((nv, 3)), np.zeros(nv)  # kept-face evaluations
    v_faces: list[set[int]] = [set() for _ in range(nv)]
    v_pole: dict[int, int] = {}  # vertex -> kept analytic face with a degenerate edge there
    with occ_guard("brep_update_collect"):
        for e in range(len(idx.edges)):
            ef = topods.Edge(idx.edge(idx.edges[e]).Oriented(TopAbs_FORWARD))
            deg = bool(BRep_Tool.Degenerated(ef))
            a, b = BRep_Tool.Range(ef)
            v0 = vmap_index.FindIndex(topexp.FirstVertex(ef)) - 1
            v1 = vmap_index.FindIndex(topexp.LastVertex(ef)) - 1
            if v0 < 0 or v1 < 0:  # index -1 would silently name the last vertex
                raise _fail(f"edge {e + 1}: an end vertex is missing")
            T = np.linspace(a, b, N_FINE)
            entries = []
            for fk in idx.edge_faces[e]:
                face = idx.face(idx.faces[fk])
                pcs, (f1, l1) = stored_pcurves(ef, face)
                if abs(f1 - a) > 1e-9 or abs(l1 - b) > 1e-9:
                    raise _fail(f"edge {e + 1}: pcurve range differs from the edge range")
                ent = _Entry(fk, face, [])
                for pc in pcs:
                    uv = np.array([pc.Value(float(t)).Coord() for t in T])
                    shift = box_shift(uv, model.patches[fk], model.periods[fk])
                    if shift.any():
                        pc = Geom2d_Curve.DownCast(pc.Copy())
                        pc.Translate(gp_Vec2d(float(shift[0]), float(shift[1])))
                        uv = uv + shift
                    ent.pcs.append(pc)
                    ent.uv.append(uv)
                    if fk in A:
                        G = A[fk].map_points(model.patches[fk].evaluate(uv[:, 0], uv[:, 1]))
                    else:
                        G = morphed[fk].evaluate(uv[:, 0], uv[:, 1])
                    ent.G.append(G)
                    tgt, tc_ = (acc_a, cnt_a) if fk in A else (acc, cnt)
                    tgt[v0] += G[0]
                    tgt[v1] += G[-1]
                    tc_[v0] += 1
                    tc_[v1] += 1
                for v in (v0, v1):
                    v_faces[v].add(fk)
                    if deg and fk in A:
                        v_pole[v] = fk
                entries.append(ent)
            records.append((e, ef, deg, a, b, v0, v1, T, entries))
    if (cnt + cnt_a == 0).any():
        raise _fail("a vertex has no incident face evaluation")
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
    for e, _ef, deg, _a, _b, v0, v1, T, entries in records:
        if deg:
            continue
        fks = {ent.fk for ent in entries}
        free = [G for ent in entries if ent.fk not in A for G in ent.G]
        Q = np.mean(free or [G for ent in entries for G in ent.G], axis=0)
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
        w2 = w[::-1].copy()
        Q = Q + w[:, None] * (V[v0] - Q[0]) + w2[:, None] * (V[v1] - Q[-1])
        with occ_guard("edge_curve", entities=(idx.edges[e],)):
            curves[e], fit_dev[e], note = fit_edge_curve(T, Q, fit_tol_mm)
            if note:
                fit_fallback[idx.edges[e]] = {"note": note, "deviation_at_samples_mm": fit_dev[e]}
    # pcurves of kept analytic faces from the final 3D edge curves
    new_pcs: dict[tuple[int, int], list] = {}
    corners: dict[int, list] = {}
    tol_pc = fit_tol_mm  # pcurve evaluation agrees with the 3D samples within the edge fit tol
    with occ_guard("analytic_pcurves"):
        for e, _ef, deg, _a, _b, _v0, _v1, T, entries in records:
            if deg:
                continue
            pts = np.array([curves[e].Value(float(t)).Coord() for t in T])
            for ent in entries:
                if ent.fk not in A:
                    continue
                pcs, uvs = derive_pcurves(ent.fk, A[ent.fk], T, pts, ent.uv, ent.pcs, tol_pc)
                new_pcs[(e, ent.fk)] = pcs
                for old, new in zip(ent.uv, uvs, strict=True):
                    corners.setdefault(ent.fk, []).extend(
                        [(old[0].copy(), new[0].copy()), (old[-1].copy(), new[-1].copy())]
                    )
        for e, _ef, deg, a, b, _v0, _v1, _T, entries in records:
            if not deg:
                continue
            for ent in entries:
                if ent.fk in A:
                    ends = [np.array([uv[0], uv[-1]]) for uv in ent.uv]
                    new_pcs[(e, ent.fk)] = degenerate_pcurves(
                        ent.fk, A[ent.fk], a, b, ends, corners.get(ent.fk, [])
                    )
    bld = BRep_Builder()
    loc = TopLoc_Location()
    with occ_guard("brep_update_mutate"):
        surfaces = [to_geom(A[k]) if k in A else patch_to_geom(p) for k, p in enumerate(morphed)]
        for v in range(nv):
            bld.UpdateVertex(idx.vertex(idx.vertices[v]), gp_Pnt(*map(float, V[v])), MIN_TOL)
        for k in range(len(idx.faces)):
            bld.UpdateFace(idx.face(idx.faces[k]), surfaces[k], loc, MIN_TOL)
        for e, ef, deg, a, b, _v0, _v1, _T, entries in records:
            if not deg:
                bld.UpdateEdge(ef, curves[e], loc, MIN_TOL)
            for ent in entries:
                pcs = new_pcs.get((e, ent.fk), ent.pcs)
                if len(pcs) == 2:
                    bld.UpdateEdge(ef, pcs[0], pcs[1], surfaces[ent.fk], loc, MIN_TOL)
                else:
                    bld.UpdateEdge(ef, pcs[0], surfaces[ent.fk], loc, MIN_TOL)
            bld.Range(ef, a, b)
            bld.SameRange(ef, True)
            bld.SameParameter(ef, True)
        breptools.RemoveUnusedPCurves(W.shape)
    edge_tol, v_tol = _set_tolerances(W, records, V)
    result = ShapeHandle.from_shape(W.shape, f"morph:{conv.origin}", prefix=conv.index.prefix)
    report = {
        "method": "topology-preserving update of a copy of the NurbsConvert result "
                  "(Phase 3 probe); tolerances measured, never raised to pass a check",
        "edge_curve_fit_tol_mm": fit_tol_mm,
        "edge_curve_fit_dev_max_mm": max(fit_dev.values(), default=0.0),
        "edge_fit_fallbacks": fit_fallback,
        "edge_tolerance_max_mm": max(edge_tol.values(), default=MIN_TOL),
        "vertex_tolerance_max_mm": float(v_tol.max()) if len(v_tol) else MIN_TOL,
        "face_tolerance_mm": MIN_TOL,
        "analytic_faces_kept": sorted(k + 1 for k in A),
        "snapped_edges": n_snapped_e,
        "snapped_vertices": n_snapped_v,
        "snap_tol_mm": snap_tol_mm,
        "snap_slip_allowance_mm": {k + 1: v for k, v in (slip_mm or {}).items()},
        "margin": MARGIN,
        "seconds": time.perf_counter() - t0,
    }  # fmt: skip
    return UpdateResult(result, edge_tol, v_tol, tuple(frozenset(f) for f in v_faces), report)


def _up(tol: float) -> float:
    """A measured tolerance rounded *up* to ``TOL_GRID_MM`` (P5.2, determinism): the threaded
    BLAS leaves last-digit noise in the morph, so two symmetric edges with the same deviation
    swapped places as the "worst entity" between identical runs; on the grid they tie exactly."""
    return float(np.ceil(tol / TOL_GRID_MM) * TOL_GRID_MM)


def _set_tolerances(W: ShapeHandle, records, V: np.ndarray) -> tuple[dict[int, float], np.ndarray]:
    idx = W.index
    sae = ShapeAnalysis_Edge()
    edge_tol: dict[int, float] = {}
    v_tol = np.full(len(idx.vertices), MIN_TOL)
    with occ_guard("brep_update_tolerances"):
        for e, ef, deg, a, b, v0, v1, _T, entries in records:
            dev = 0.0
            if deg:
                for ent in entries:
                    S = BRep_Tool.Surface(ent.face)
                    for pc in stored_pcurves(ef, ent.face)[0]:
                        for t in np.linspace(a, b, 17):
                            uv = pc.Value(float(t))
                            q = np.array(S.Value(uv.X(), uv.Y()).Coord())
                            dev = max(dev, float(np.linalg.norm(q - V[v0])))
            else:
                for ent in entries:
                    for n_ctrl in (23, 47, 101, 257):  # BRepCheck samples 23 points
                        dev = max(dev, float(sae.CheckSameParameter(ef, ent.face, n_ctrl)[1]))
            tol = _up(max(MIN_TOL, dev * MARGIN + 1e-8))
            set_tolerance(ef, tol)  # measured: set, not only raised
            edge_tol[e] = tol
            for v, t in ((v0, a), (v1, b)):
                d = 0.0
                if not deg:
                    c = BRep_Tool.Curve(ef)[0]
                    d = float(np.linalg.norm(np.array(c.Value(float(t)).Coord()) - V[v]))
                for ent in entries:
                    S = BRep_Tool.Surface(ent.face)
                    for pc in stored_pcurves(ef, ent.face)[0]:
                        uv = pc.Value(float(t))
                        q = np.array(S.Value(uv.X(), uv.Y()).Coord())
                        d = max(d, float(np.linalg.norm(q - V[v])))
                v_tol[v] = max(v_tol[v], _up(d * MARGIN + 1e-8))
        for v in range(len(idx.vertices)):
            set_tolerance(idx.vertex(idx.vertices[v]), float(v_tol[v]))
    return edge_tol, v_tol


def invalid_faces(handle: ShapeHandle, faces) -> list[int]:
    """The listed faces (0-based) that ``BRepCheck_Analyzer`` rejects on their own, with their
    wires in the face's context (P5.2, SimJEB 192: the pcurves re-derived on a kept analytic
    face crossed in the parameter plane, ``SelfIntersectingWire``). The pipeline reverts such
    a kept face; nothing is relaxed."""
    idx = handle.index
    out = []
    with occ_guard("kept_face_check"):
        for k in sorted(faces):
            if not BRepCheck_Analyzer(idx.face(idx.faces[k])).IsValid():
                out.append(int(k))
    return out


__all__ = ["UpdateResult", "fit_edge_curve", "invalid_faces", "update_geometry"]
