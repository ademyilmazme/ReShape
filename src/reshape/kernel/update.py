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

Changes: the analytic refit, snapping and pcurve re-derivation are not ported (VS3: the per-face
plan of ``morph.transfer`` is the hook); the probe's ``settle_si`` step, which raised face
tolerances for the kernel self-interference check, is **not** ported: no tolerance is ever
raised to pass a check, faces keep ``Precision::Confusion``; failures raise ``KernelError``
instead of a private exception; the fit tolerance of the edge curves is ``1e-3`` of the target
(the probe: ``1e-3 tau``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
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
from .convert import NurbsModel, box_shift, patch_to_geom, stored_pcurves
from .guard import check_done, occ_guard
from .shapes import ShapeHandle

MIN_TOL = 1e-7  # Precision::Confusion
MARGIN = 1.02  # 2 % above the measured deviation (BRepCheck samples differently)
N_FINE = 129  # samples per edge (material points)


@dataclass(frozen=True, slots=True, eq=False)
class UpdateResult:
    handle: ShapeHandle
    edge_tolerance: dict[int, float]  # 0-based edge index -> measured tolerance set
    vertex_tolerance: np.ndarray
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
    it = GeomAPI_Interpolate(pts, prm, False, 1e-9)
    it.Perform()
    check_done(it, "edge_interpolation")
    return it.Curve()


def fit_edge_curve(T: np.ndarray, Q: np.ndarray, tol_fit: float):
    """B-spline curve through ``Q`` at parameters ``T`` (subset 4, 2, 1 until within
    ``tol_fit`` at every sample). Returns ``(curve, max deviation at the samples)``."""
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
    if best is None:
        raise _fail("no interpolating edge curve could be built")
    return best


class _Entry:
    __slots__ = ("face", "fk", "pcs", "uv", "G")

    def __init__(self, fk: int, face, pcs: list) -> None:
        self.fk, self.face, self.pcs = fk, face, pcs
        self.uv: list[np.ndarray] = []
        self.G: list[np.ndarray] = []


def update_geometry(
    model: NurbsModel, morphed: tuple[Patch, ...], *, fit_tol_mm: float
) -> UpdateResult:
    """Replace every face surface of a copy of ``model.handle`` by ``morphed[k]`` and rebuild
    edges and vertices consistently. Topology and entity order are unchanged."""
    t0 = time.perf_counter()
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
        if (
            max(
                abs(a - b)
                for a, b in zip((*p0.u_range, *p0.v_range), (*p1.u_range, *p1.v_range), strict=True)
            )
            > 1e-9
        ):
            raise _fail(f"face {k + 1}: morphed patch box differs from the converted face")
    vmap_index = idx._maps["V"]
    nv = len(idx.vertices)
    records = []
    acc, cnt = np.zeros((nv, 3)), np.zeros(nv)
    with occ_guard("brep_update_collect"):
        for e in range(len(idx.edges)):
            ef = topods.Edge(idx.edge(idx.edges[e]).Oriented(TopAbs_FORWARD))
            deg = bool(BRep_Tool.Degenerated(ef))
            a, b = BRep_Tool.Range(ef)
            v0 = vmap_index.FindIndex(topexp.FirstVertex(ef)) - 1
            v1 = vmap_index.FindIndex(topexp.LastVertex(ef)) - 1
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
                    G = morphed[fk].evaluate(uv[:, 0], uv[:, 1])
                    ent.G.append(G)
                    acc[v0] += G[0]
                    acc[v1] += G[-1]
                    cnt[v0] += 1
                    cnt[v1] += 1
                entries.append(ent)
            records.append((e, ef, deg, a, b, v0, v1, T, entries))
    if (cnt == 0).any():
        raise _fail("a vertex has no incident face evaluation")
    V = acc / cnt[:, None]
    curves: dict[int, Any] = {}
    fit_dev: dict[int, float] = {}
    for e, _ef, deg, _a, _b, v0, v1, T, entries in records:
        if deg:
            continue
        Q = np.mean([G for ent in entries for G in ent.G], axis=0)
        m = len(Q)
        n_t = max(3, m // 10)
        w = np.zeros(m)
        w[:n_t] = 0.5 * (1 + np.cos(np.pi * np.arange(n_t) / n_t))
        w2 = w[::-1].copy()
        Q = Q + w[:, None] * (V[v0] - Q[0]) + w2[:, None] * (V[v1] - Q[-1])
        with occ_guard("edge_curve", entities=(idx.edges[e],)):
            curves[e], fit_dev[e] = fit_edge_curve(T, Q, fit_tol_mm)
    bld = BRep_Builder()
    loc = TopLoc_Location()
    with occ_guard("brep_update_mutate"):
        surfaces = [patch_to_geom(p) for p in morphed]
        for v in range(nv):
            bld.UpdateVertex(idx.vertex(idx.vertices[v]), gp_Pnt(*map(float, V[v])), MIN_TOL)
        for k in range(len(idx.faces)):
            bld.UpdateFace(idx.face(idx.faces[k]), surfaces[k], loc, MIN_TOL)
        for e, ef, deg, a, b, _v0, _v1, _T, entries in records:
            if not deg:
                bld.UpdateEdge(ef, curves[e], loc, MIN_TOL)
            for ent in entries:
                if len(ent.pcs) == 2:
                    bld.UpdateEdge(ef, ent.pcs[0], ent.pcs[1], surfaces[ent.fk], loc, MIN_TOL)
                else:
                    bld.UpdateEdge(ef, ent.pcs[0], surfaces[ent.fk], loc, MIN_TOL)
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
        "edge_tolerance_max_mm": max(edge_tol.values(), default=MIN_TOL),
        "vertex_tolerance_max_mm": float(v_tol.max()) if len(v_tol) else MIN_TOL,
        "face_tolerance_mm": MIN_TOL,
        "margin": MARGIN,
        "seconds": time.perf_counter() - t0,
    }  # fmt: skip
    return UpdateResult(result, edge_tol, v_tol, report)


def _set_tolerances(W: ShapeHandle, records, V: np.ndarray) -> tuple[dict[int, float], np.ndarray]:
    idx = W.index
    bld = BRep_Builder()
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
            tol = max(MIN_TOL, dev * MARGIN + 1e-8)
            bld.UpdateEdge(ef, tol)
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
                v_tol[v] = max(v_tol[v], d * MARGIN + 1e-8)
        for v in range(len(idx.vertices)):
            bld.UpdateVertex(idx.vertex(idx.vertices[v]), float(v_tol[v]))
    return edge_tol, v_tol


__all__ = ["UpdateResult", "fit_edge_curve", "update_geometry"]
