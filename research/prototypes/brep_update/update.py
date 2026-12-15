"""Topology-preserving geometry update of a reference B-Rep.

The reference topology (every vertex, edge, wire, face and shell) is kept as it is: the working
shape is a ``BRepBuilderAPI_Copy`` of the ``NurbsConvert`` result that ``morphing.morph`` already
produced, and only geometry is replaced in place with ``BRep_Builder``:

* ``UpdateFace``   new surface (B-spline from the morph, or a refitted analytic primitive);
* ``UpdateEdge``   ONE new 3D curve per edge plus the pcurve(s) on each adjacent face;
* ``UpdateVertex`` new point and tolerance.

Geometry source ``G``: the morph run with ``analytic='convert'`` (all faces B-spline, joint edge
coupling). Edge curves and vertices are the mean of ``G`` over all adjacent faces along the fixed
nominal pcurves (material points), so they are consistent with every B-spline face without
re-trimming. Faces of originally analytic type are replaced by the refitted primitive only if the
refit meets the reconstruction tolerance (nodes, mesh, every incident edge and vertex); their
pcurves are re-derived by closed-form projection of the final 3D edge curves, and edges between
two analytic faces are snapped to the intersection by alternating projection. Tolerances are the
measured deviations (``ShapeAnalysis_Edge.CheckSameParameter`` and vertex distances).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from morphing.analytic import fit_primitive
from morphing.nurbs import patch_to_geom
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepTools import breptools
from OCC.Core.Geom2d import Geom2d_Curve
from OCC.Core.Geom2dAPI import Geom2dAPI_Interpolate
from OCC.Core.GeomAPI import GeomAPI_Interpolate
from OCC.Core.gp import gp_Pnt, gp_Pnt2d, gp_Vec2d
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Edge
from OCC.Core.TColgp import TColgp_HArray1OfPnt, TColgp_HArray1OfPnt2d
from OCC.Core.TColStd import TColStd_HArray1OfReal
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_VERTEX
from OCC.Core.TopExp import topexp
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape
from rsbench.occ_utils import edge_map, face_map

from .primitives import (
    PERIODIC_U,
    PERIODIC_V,
    evaluate_primitive_uv,
    normalize_cone,
    primitive_distance,
    primitive_uv,
    snap_to_primitives,
    to_geom,
)

TWO_PI = 2.0 * np.pi
MIN_TOL = 1e-7  # Precision::Confusion
MARGIN = 1.02  # 2 % above the measured deviation (sampling of the check differs from ours)


@dataclass
class UpdateOptions:
    tau: float = 0.01  # reconstruction tolerance (mm): keep decisions and success criterion
    keep_analytic: bool = True  # keep an analytic type when the free refit meets ``tau``
    n_fine: int = 129  # samples per edge (material points)
    snap: bool = True  # snap edges / vertices whose faces are all analytic to the intersection
    edge_keep: float = 0.5  # keep an analytic face only if edges/vertices are within this x tau
    settle_si: bool = True  # reported step: raise face tolerances (<= tau) the SI check needs


class UpdateError(RuntimeError):
    """Topology could not be mapped or a geometry step failed (reported, never hidden)."""


@dataclass
class _Entry:
    """One (edge, face) incidence: pcurve(s) of the working shape and their samples."""

    fk: int  # 0-based face index
    face: object
    pcs: list  # Geom2d_Curve (1, or 2 for a seam)
    uv: list = field(default_factory=list)  # (M, 2) per pcurve
    G: list = field(default_factory=list)  # (M, 3) per pcurve


@dataclass
class _Edge:
    i: int
    edge: object  # FORWARD oriented TopoDS_Edge
    degenerate: bool
    a: float
    b: float
    v0: int
    v1: int
    entries: list
    T: np.ndarray = None  # type: ignore[assignment]
    Q: np.ndarray | None = None  # (M, 3) mean over faces (material points)
    curve: object = None
    ref_pcs: dict = field(default_factory=dict)  # fk -> [Geom2d_Curve] of the reference edge
    ref_range: tuple = (0.0, 1.0)


def vertex_map(shape) -> TopTools_IndexedMapOfShape:
    m = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_VERTEX, m)
    return m


def _pnt(p) -> np.ndarray:
    return np.array([p.X(), p.Y(), p.Z()])


def _fwd_edge(shape):
    return topods.Edge(shape.Oriented(TopAbs_FORWARD))


def _normalize_pcurve(pc, uv: np.ndarray, patch, eps: float = 1e-9):
    """Translate a pcurve by whole periods so that it lies in the non-periodic parameter box."""
    shift = np.zeros(2)
    for c, rng, per in ((0, patch.u_range, patch.u_periodic), (1, patch.v_range, patch.v_periodic)):
        if not per:
            continue
        lo, hi = rng
        P = hi - lo
        mn, mx = uv[:, c].min(), uv[:, c].max()
        if mn < lo - eps:
            shift[c] = np.ceil((lo - eps - mn) / P) * P
        elif mx > hi + eps:
            shift[c] = -np.ceil((mx - hi - eps) / P) * P
    if not shift.any():
        return pc, uv
    pc2 = Geom2d_Curve.DownCast(pc.Copy())
    pc2.Translate(gp_Vec2d(float(shift[0]), float(shift[1])))
    return pc2, uv + shift


def _sample_pc(pc, T: np.ndarray) -> np.ndarray:
    return np.array([pc.Value(float(t)).Coord() for t in T])


def _interp_curve3d(T: np.ndarray, Q: np.ndarray, step: int):
    idx = np.arange(0, len(T), step)
    if idx[-1] != len(T) - 1:
        idx = np.r_[idx, len(T) - 1]
    pts = TColgp_HArray1OfPnt(1, len(idx))
    prm = TColStd_HArray1OfReal(1, len(idx))
    for k, j in enumerate(idx):
        pts.SetValue(k + 1, gp_Pnt(*Q[j].tolist()))
        prm.SetValue(k + 1, float(T[j]))
    it = GeomAPI_Interpolate(pts, prm, False, 1e-9)
    it.Perform()
    if not it.IsDone():
        raise UpdateError("interpolation failed")
    return it.Curve()


def fit_edge_curve(T: np.ndarray, Q: np.ndarray, tol_fit: float):
    """B-spline through samples ``Q`` at parameters ``T``; densest subset used if needed.

    Returns ``(curve, max deviation at all samples)``."""
    best = None
    for step in (4, 2, 1):
        try:
            c = _interp_curve3d(T, Q, step)
        except Exception:  # noqa: BLE001 - too-close points etc.; try a denser/sparser subset
            continue
        dev = float(
            max(np.linalg.norm(_pnt(c.Value(float(t))) - q) for t, q in zip(T, Q, strict=True))
        )
        best = (c, dev)
        if dev <= tol_fit:
            break
    if best is None:
        raise UpdateError("no interpolating curve could be built")
    return best


def _interp_pcurve(T: np.ndarray, uv: np.ndarray, step: int = 1):
    idx = np.arange(0, len(T), step)
    if idx[-1] != len(T) - 1:
        idx = np.r_[idx, len(T) - 1]
    pts = TColgp_HArray1OfPnt2d(1, len(idx))
    prm = TColStd_HArray1OfReal(1, len(idx))
    for k, j in enumerate(idx):
        pts.SetValue(k + 1, gp_Pnt2d(float(uv[j, 0]), float(uv[j, 1])))
        prm.SetValue(k + 1, float(T[j]))
    it = Geom2dAPI_Interpolate(pts, prm, False, 1e-12)
    it.Perform()
    if not it.IsDone():
        raise UpdateError("2D interpolation failed")
    return it.Curve()


def fit_pcurve(kind: str, prm: dict, T: np.ndarray, uv: np.ndarray, tol_fit: float):
    """2D B-spline through ``uv`` at ``T`` (densest subset only if needed). The deviation is
    measured in 3D on the primitive at every sample of ``T``."""
    ref = evaluate_primitive_uv(kind, prm, uv)
    best = None
    for step in (4, 2, 1):
        try:
            pc = _interp_pcurve(T, uv, step)
        except Exception:  # noqa: BLE001
            continue
        uvf = np.array([pc.Value(float(t)).Coord() for t in T])
        dev = float(np.linalg.norm(evaluate_primitive_uv(kind, prm, uvf) - ref, axis=1).max())
        best = (pc, dev)
        if dev <= tol_fit:
            break
    if best is None:
        raise UpdateError("no interpolating pcurve could be built")
    return best


def _fill_nan(a: np.ndarray) -> np.ndarray:
    a = a.copy()
    bad = np.isnan(a)
    if bad.all():
        raise UpdateError("coordinate undefined along the whole edge")
    if bad.any():
        good = np.flatnonzero(~bad)
        a[bad] = np.interp(np.flatnonzero(bad), good, a[good])
    return a


def _pole_vertex(kind: str, prm: dict, p: np.ndarray) -> np.ndarray | None:
    """Exact pole / apex of a primitive nearest to ``p`` (sphere, cone), else ``None``."""
    if kind == "sphere":
        cands = [prm["O"] + prm["R"] * prm["z"], prm["O"] - prm["R"] * prm["z"]]
    elif kind == "cone":
        cands = [prm["O"] - (prm["R"] / np.tan(prm["alpha"])) * prm["z"]]
    else:
        return None
    return min(cands, key=lambda c: float(np.linalg.norm(c - p)))


class Updater:
    """One update of a reference shape with a ``MorphResult``; see module docstring."""

    def __init__(self, ref_shape, res, X: np.ndarray, U: np.ndarray, opts: UpdateOptions):
        self.ref = ref_shape
        self.res = res
        self.X = np.asarray(X, float)
        self.U = np.asarray(U, float)
        self.o = opts
        self.rep: dict = {"notes": []}
        self._fits: dict = {}
        self.excluded: set[int] = set()
        if any(f.kind == "analytic" for f in res.faces):
            raise UpdateError("morph must be run with analytic='convert' (geometry source G)")

    # ---------------------------------------------------------------- collect ----
    def _collect(self):
        res = self.res
        W = BRepBuilderAPI_Copy(res.conv, True, False).Shape()
        if not W.Location().IsIdentity():
            raise UpdateError("shape carries a non-identity location (not supported)")
        self.W = W
        self.fm, self.em, self.vm = face_map(W), edge_map(W), vertex_map(W)
        fmR, emR = face_map(self.ref), edge_map(self.ref)
        if (self.fm.Size(), self.em.Size()) != (fmR.Size(), emR.Size()) or self.fm.Size() != len(
            res.faces
        ):
            raise UpdateError("working shape and reference differ in face/edge count")
        self.fmR, self.emR = fmR, emR
        anc = TopTools_IndexedDataMapOfShapeListOfShape()
        topexp.MapShapesAndAncestors(W, TopAbs_EDGE, TopAbs_FACE, anc)
        # face parameter boxes must agree with the morph patches
        for k, fs in enumerate(res.faces):
            s = BRep_Tool.Surface(topods.Face(self.fm.FindKey(k + 1)))
            u0, u1, v0, v1 = s.Bounds()
            pu, pv = fs.patch0.u_range, fs.patch0.v_range
            if max(abs(u0 - pu[0]), abs(u1 - pu[1]), abs(v0 - pv[0]), abs(v1 - pv[1])) > 1e-7:
                raise UpdateError(f"face {k + 1}: parameter box differs from the morph patch")
        M = self.o.n_fine
        self.edges: list[_Edge] = []
        for i in range(1, self.em.Size() + 1):
            e = topods.Edge(self.em.FindKey(i))
            ef = _fwd_edge(e)
            deg = bool(BRep_Tool.Degenerated(ef))
            a, b = BRep_Tool.Range(ef)
            v0 = self.vm.FindIndex(topexp.FirstVertex(ef))
            v1 = self.vm.FindIndex(topexp.LastVertex(ef))
            # reference edge (analytic pcurves for anchors)
            er = _fwd_edge(self.emR.FindKey(i))
            rec = _Edge(i, ef, deg, a, b, v0, v1, [])
            rec.T = np.linspace(a, b, M)
            rec.ref_range = tuple(BRep_Tool.Range(er))
            seen = set()
            for fsh in anc.FindFromKey(e):
                F = topods.Face(fsh)
                fk = self.fm.FindIndex(F) - 1
                if fk in seen:
                    continue
                seen.add(fk)
                rF = topods.Face(self.fmR.FindKey(fk + 1))
                pcs, (f1, l1) = _stored_pcurves(ef, F)
                if abs(f1 - a) > 1e-9 or abs(l1 - b) > 1e-9:
                    raise UpdateError(f"edge {i}: pcurve range differs from the edge range")
                rec.ref_pcs[fk] = _stored_pcurves(er, rF)[0]
                ent = _Entry(fk, F, pcs)
                patch = res.faces[fk].patch0
                for j in range(len(pcs)):
                    uv = _sample_pc(pcs[j], rec.T)
                    pcs[j], uv = _normalize_pcurve(pcs[j], uv, patch)
                    ent.uv.append(uv)
                    fs = res.faces[fk]
                    ent.G.append(fs.patch0.evaluate(uv[:, 0], uv[:, 1], fs.poles1))
                rec.entries.append(ent)
            self.edges.append(rec)
        # vertex positions from the material points (mean over all incident face evaluations)
        nv = self.vm.Size()
        acc = np.zeros((nv + 1, 3))
        cnt = np.zeros(nv + 1)
        self.v_faces: dict[int, set] = {v: set() for v in range(1, nv + 1)}
        self.v_deg: dict[int, list] = {v: [] for v in range(1, nv + 1)}
        for r in self.edges:
            for ent in r.entries:
                for G in ent.G:
                    acc[r.v0] += G[0]
                    cnt[r.v0] += 1
                    acc[r.v1] += G[-1]
                    cnt[r.v1] += 1
                self.v_faces[r.v0].add(ent.fk)
                self.v_faces[r.v1].add(ent.fk)
                if r.degenerate:
                    self.v_deg[r.v0].append((r.i, ent.fk))
                    self.v_deg[r.v1].append((r.i, ent.fk))
        self.V0 = acc[1:] / np.maximum(cnt[1:], 1)[:, None]
        for r in self.edges:
            if not r.degenerate:
                r.Q = np.mean([G for ent in r.entries for G in ent.G], axis=0)
        # the reference (nominal) vertex positions, for the mapping check
        for r in self.edges:
            pv = _pnt(BRep_Tool.Pnt(topexp.FirstVertex(r.edge)))
            rv = _pnt(BRep_Tool.Pnt(topexp.FirstVertex(_fwd_edge(self.emR.FindKey(r.i)))))
            if np.linalg.norm(pv - rv) > 1e-5:
                raise UpdateError(f"edge {r.i}: reference and working vertices differ")

    # ---------------------------------------------------------------- analytic ----
    def _fit(self, fs):
        if fs.idx not in self._fits:
            kind, prm = fs.prim
            nodes = self.res.assoc.node[fs.rows]
            self._fits[fs.idx] = fit_primitive(kind, prm, self.X[nodes], fs.Ud)
        return self._fits[fs.idx]

    def _decide_analytic(self) -> dict[int, tuple[str, dict]]:
        """Faces that keep an analytic type: refit within tau for nodes and mesh, and every
        incident edge sample and vertex within ``edge_keep * tau`` of the refitted primitive."""
        res, tau = self.res, self.o.tau
        cand: dict[int, tuple[str, dict]] = {}
        info: dict[int, dict] = {}
        if not self.o.keep_analytic:
            self.rep["analytic_info"] = {}
            return cand
        for fs in res.faces:
            if fs.prim is None or fs.kind != "nurbs":
                continue
            kind = fs.prim[0]
            fit = self._fit(fs)
            d = {"kind": kind, "fit_max": None, "mesh_dev": None, "reject": None}
            info[fs.idx] = d
            if fs.idx in self.excluded:
                d["reject"] = "tolerance_after_update"
                continue
            if fit is None or not fit.converged:
                d["reject"] = "fit_failed"
                continue
            d["fit_max"] = float(fit.max_error)
            new = dict(fit.refit)
            if kind == "cone":
                new = normalize_cone(new)
            m = res.meshes[fs.idx]
            Y = fs.patch0.evaluate(m.UV[:, 0], m.UV[:, 1], fs.poles1)
            d["mesh_dev"] = float(np.abs(primitive_distance(kind, new, Y)).max())
            if fit.max_error > tau:
                d["reject"] = "fit_error"
            elif d["mesh_dev"] > tau:
                d["reject"] = "mesh_deviation"
            else:
                cand[fs.idx] = (kind, new)
        for r in self.edges:
            for ent in r.entries:
                if ent.fk not in cand:
                    continue
                kind, prm = cand[ent.fk]
                pts = [self.V0[r.v0 - 1], self.V0[r.v1 - 1]]
                if not r.degenerate:
                    pts += list(r.Q)
                dmax = float(np.abs(primitive_distance(kind, prm, np.array(pts))).max())
                info[ent.fk]["edge_dev"] = max(info[ent.fk].get("edge_dev", 0.0), dmax)
        for fk in list(cand):
            if info[fk].get("edge_dev", 0.0) > self.o.edge_keep * tau:
                info[fk]["reject"] = "edge_deviation"
                del cand[fk]
        self.rep["analytic_info"] = {str(k): v for k, v in info.items()}
        return cand

    def _surfaces_of(self, fks, A):
        return [A[k] for k in sorted(fks) if k in A]

    # ---------------------------------------------------------------- geometry ----
    def _geometry(self, A: dict):
        """Vertex points, edge curves and analytic pcurves for the analytic face set ``A``."""
        o = self.o
        V = self.V0.copy()
        for v in range(1, self.vm.Size() + 1):
            fks = self.v_faces[v]
            if not fks:
                continue
            if self.v_deg[v]:  # pole / apex of an analytic face: exact point
                fk = self.v_deg[v][0][1]
                if fk in A:
                    p = _pole_vertex(A[fk][0], A[fk][1], V[v - 1])
                    if p is not None:
                        V[v - 1] = p
                continue
            sv = self._surfaces_of(fks, A)
            if o.snap and (len(sv) >= 2 or (sv and fks <= set(A))):
                S = snap_to_primitives(V[v - 1][None], sv)[0]
                if np.abs(S - V[v - 1]).max() <= o.edge_keep * o.tau:
                    V[v - 1] = S
        curves: dict[int, object] = {}
        edge_dev_fit: dict[int, float] = {}
        for r in self.edges:
            if r.degenerate:
                continue
            Q = r.Q.copy()
            fks = {ent.fk for ent in r.entries}
            if o.snap and fks <= set(A):
                S = snap_to_primitives(Q, self._surfaces_of(fks, A))
                if np.abs(S - Q).max() <= o.edge_keep * o.tau:  # shallow angles amplify the move
                    Q = S
            M = len(Q)
            w = np.zeros(M)
            n_t = max(3, M // 10)
            w[:n_t] = 0.5 * (1 + np.cos(np.pi * np.arange(n_t) / n_t))
            w2 = np.zeros(M)
            w2[M - n_t :] = w[:n_t][::-1]
            Q += w[:, None] * (V[r.v0 - 1] - Q[0]) + w2[:, None] * (V[r.v1 - 1] - Q[-1])
            c, dev = fit_edge_curve(r.T, Q, 1e-3 * o.tau)
            curves[r.i] = c
            edge_dev_fit[r.i] = dev
        pcs_new: dict[tuple[int, int], list] = {}
        corners: dict[int, list] = {}
        for r in self.edges:
            if r.degenerate:
                continue
            for ent in r.entries:
                if ent.fk not in A:
                    continue
                kind, prm = A[ent.fk]
                pcs_new[(r.i, ent.fk)] = self._analytic_pcurves(r, ent, kind, prm, curves[r.i])
                refs, news = r.ref_pcs[ent.fk], pcs_new[(r.i, ent.fk)]
                for rp, npc in zip(refs, news, strict=True):
                    for t_ref, t_new in ((r.ref_range[0], r.a), (r.ref_range[1], r.b)):
                        corners.setdefault(ent.fk, []).append(
                            (np.array(rp.Value(t_ref).Coord()), np.array(npc.Value(t_new).Coord()))
                        )
        for r in self.edges:
            if not r.degenerate:
                continue
            for ent in r.entries:
                if ent.fk in A:
                    pcs_new[(r.i, ent.fk)] = self._degenerate_pcurve(
                        r, ent, A[ent.fk], corners.get(ent.fk, [])
                    )
        return V, curves, edge_dev_fit, pcs_new

    def _analytic_pcurves(self, r: _Edge, ent: _Entry, kind: str, prm: dict, curve) -> list:
        T = r.T
        Y = np.array([_pnt(curve.Value(float(t))) for t in T])
        uv = primitive_uv(kind, prm, Y)
        if np.isnan(uv[:, 0]).any():
            uv[:, 0] = _fill_nan(uv[:, 0])
        rp = r.ref_pcs[ent.fk][0]
        anchor0 = np.array(rp.Value(r.ref_range[0]).Coord())
        anchor1 = np.array(rp.Value(r.ref_range[1]).Coord())
        for c, per in ((0, PERIODIC_U[kind]), (1, PERIODIC_V[kind])):
            if not per:
                continue
            arr = np.unwrap(uv[:, c])
            arr += TWO_PI * np.round((anchor0[c] - arr[0]) / TWO_PI)
            uv[:, c] = arr
        if np.abs(uv[-1] - anchor1).max() > 3.0:  # slide of more than 3 rad: branch not trusted
            raise UpdateError(f"edge {r.i}: parameter branch mismatch at the end")
        pc, dev = fit_pcurve(kind, prm, T, uv, 1e-3 * self.o.tau)
        pcs = [pc]
        if len(r.ref_pcs[ent.fk]) == 2:
            r1 = np.array(r.ref_pcs[ent.fk][0].Value(r.ref_range[0]).Coord())
            r2 = np.array(r.ref_pcs[ent.fk][1].Value(r.ref_range[0]).Coord())
            pc2 = Geom2d_Curve.DownCast(pc.Copy())
            pc2.Translate(gp_Vec2d(float(r2[0] - r1[0]), float(r2[1] - r1[1])))
            pcs.append(pc2)
        return pcs

    def _degenerate_pcurve(self, r: _Edge, ent: _Entry, surf, corners) -> list:
        kind, prm = surf
        pcs = []
        for rp in r.ref_pcs[ent.fk]:
            ends = []
            for t_ref in r.ref_range:
                p_ref = np.array(rp.Value(t_ref).Coord())
                if not corners:
                    raise UpdateError("degenerate edge without neighbouring pcurves")
                dist = [np.abs(c[0] - p_ref).max() for c in corners]
                j = int(np.argmin(dist))
                if dist[j] > 1e-6 * max(1.0, np.abs(p_ref).max()):
                    raise UpdateError("degenerate edge end does not match a neighbouring pcurve")
                p_new = corners[j][1].copy()
                if kind == "sphere":
                    p_new[1] = p_ref[1]  # pole latitude is +-pi/2 exactly
                elif kind == "cone":
                    p_new[1] = -prm["R"] / np.sin(prm["alpha"])
                ends.append(p_new)
            T = np.array([r.a, 0.5 * (r.a + r.b), r.b])
            uv = np.array([ends[0], 0.5 * (ends[0] + ends[1]), ends[1]])
            pcs.append(_interp_pcurve(T, uv))
        return pcs

    # ---------------------------------------------------------------- mutate ----
    def _mutate(self, A, V, curves, pcs_new):
        res = self.res
        bld = BRep_Builder()
        loc = TopLoc_Location()
        for v in range(1, self.vm.Size() + 1):
            bld.UpdateVertex(topods.Vertex(self.vm.FindKey(v)), gp_Pnt(*V[v - 1].tolist()), MIN_TOL)
        surf_of: dict[int, object] = {}
        for k, fs in enumerate(res.faces):
            F = topods.Face(self.fm.FindKey(k + 1))
            if k in A:
                surf_of[k] = to_geom(*A[k])
            elif fs.kind == "nurbs":
                surf_of[k] = patch_to_geom(fs.patch0, fs.poles1)
            else:
                continue  # face without nodes: geometry untouched
            bld.UpdateFace(F, surf_of[k], loc, MIN_TOL)
        for r in self.edges:
            E = r.edge
            if not r.degenerate:
                bld.UpdateEdge(E, curves[r.i], loc, MIN_TOL)
            for ent in r.entries:
                if ent.fk not in surf_of:
                    continue
                pcs = pcs_new[(r.i, ent.fk)] if ent.fk in A else ent.pcs
                if len(pcs) == 2:
                    bld.UpdateEdge(E, pcs[0], pcs[1], surf_of[ent.fk], loc, MIN_TOL)
                else:
                    bld.UpdateEdge(E, pcs[0], surf_of[ent.fk], loc, MIN_TOL)
            bld.Range(E, r.a, r.b)
            bld.SameRange(E, True)
            bld.SameParameter(E, True)
        breptools.RemoveUnusedPCurves(self.W)

    # ---------------------------------------------------------------- tolerances ----
    def _set_tolerances(self, V):
        bld = BRep_Builder()
        sae = ShapeAnalysis_Edge()
        edge_tol: dict[int, float] = {}
        for r in self.edges:
            E = r.edge
            dev = 0.0
            if r.degenerate:
                for ent in r.entries:
                    S = BRep_Tool.Surface(ent.face)
                    for pc in _pcs_on(E, ent.face):
                        for t in np.linspace(r.a, r.b, 17):
                            uv = pc.Value(float(t))
                            dev = max(
                                dev, float(np.linalg.norm(_pnt(S.Value(*uv.Coord())) - V[r.v0 - 1]))
                            )
            else:
                for ent in r.entries:
                    for n_ctrl in (23, 47, 101, 257):  # BRepCheck samples 23 points
                        dev = max(dev, float(sae.CheckSameParameter(E, ent.face, n_ctrl)[1]))
            tol = max(MIN_TOL, dev * MARGIN + 1e-8)
            bld.UpdateEdge(E, tol)
            edge_tol[r.i] = tol
        v_tol = np.full(self.vm.Size(), MIN_TOL)
        for r in self.edges:
            for v, t in ((r.v0, r.a), (r.v1, r.b)):
                P = V[v - 1]
                d = 0.0
                if not r.degenerate:
                    c = BRep_Tool.Curve(r.edge)[0]
                    d = max(d, float(np.linalg.norm(_pnt(c.Value(float(t))) - P)))
                for ent in r.entries:
                    S = BRep_Tool.Surface(ent.face)
                    for pc in _pcs_on(r.edge, ent.face):
                        d = max(
                            d, float(np.linalg.norm(_pnt(S.Value(*pc.Value(float(t)).Coord())) - P))
                        )
                v_tol[v - 1] = max(v_tol[v - 1], d)
        for v in range(1, self.vm.Size() + 1):
            bld.UpdateVertex(topods.Vertex(self.vm.FindKey(v)), float(v_tol[v - 1] * MARGIN + 1e-8))
        return edge_tol, v_tol

    # ---------------------------------------------------------------- run ----
    def _attempt(self):
        self._collect()
        A = self._decide_analytic()
        rejected_late: list[int] = []
        for _ in range(len(A) + 1):
            try:
                V, curves, fit_dev, pcs_new = self._geometry(A)
                break
            except UpdateError as exc:
                bad = _bad_face(str(exc), self.edges, A)
                if bad is None:
                    raise
                self.rep["notes"].append(f"analytic face {bad + 1} reverted to B-spline: {exc}")
                rejected_late.append(bad)
                del A[bad]
        self._mutate(A, V, curves, pcs_new)
        edge_tol, v_tol = self._set_tolerances(V)
        return A, V, fit_dev, edge_tol, v_tol, rejected_late

    def _violators(self, A, edge_tol, v_tol) -> set[int]:
        """Analytic faces next to an edge or vertex whose measured tolerance exceeds tau."""
        out: set[int] = set()
        for r in self.edges:
            if edge_tol[r.i] > self.o.tau:
                out |= {ent.fk for ent in r.entries} & set(A)
        for v in range(1, self.vm.Size() + 1):
            if v_tol[v - 1] > self.o.tau:
                out |= self.v_faces[v] & set(A)
        return out

    def run(self):
        t0 = time.perf_counter()
        for attempt in range(8):
            A, V, fit_dev, edge_tol, v_tol, rejected_late = self._attempt()
            bad = self._violators(A, edge_tol, v_tol)
            if not bad:
                break
            self.excluded |= bad
            self.rep.setdefault("attempts", []).append(
                {
                    "edges_over_tau": [
                        {
                            "edge": r.i,
                            "tol": float(edge_tol[r.i]),
                            "faces": [
                                (ent.fk + 1, "analytic" if ent.fk in A else "bspline")
                                for ent in r.entries
                            ],
                        }
                        for r in self.edges
                        if edge_tol[r.i] > self.o.tau
                    ][:6],
                    "n_vertices_over_tau": int((v_tol > self.o.tau).sum()),
                }
            )
            self.rep["notes"].append(
                f"attempt {attempt + 1}: analytic faces {sorted(k + 1 for k in bad)} reverted to "
                f"B-spline (measured tolerance above tau)"
            )
        self.rep.update(
            analytic_faces_kept=sorted(k + 1 for k in A),
            analytic_late_rejects=[k + 1 for k in rejected_late],
            analytic_reverted_by_tolerance=sorted(k + 1 for k in self.excluded),
            n_attempts=attempt + 1,
            curve_fit_dev_max=float(max(fit_dev.values())) if fit_dev else 0.0,
            edge_tol_max=float(max(edge_tol.values())) if edge_tol else 0.0,
            vertex_tol_max=float(v_tol.max()) if len(v_tol) else 0.0,
            time_update_s=time.perf_counter() - t0,
        )
        return self.W, self.rep


def _er_rev(e):
    return topods.Edge(e.Oriented(TopAbs_REVERSED))


def _stored_pcurves(edge_fwd, face) -> tuple[list, tuple[float, float]]:
    """Pcurves of ``edge_fwd`` on ``face`` in the order ``BRep_Builder.UpdateEdge(E, C1, C2)``
    expects (stored C1 first). ``BRep_Tool.CurveOnSurface(E, F)`` reverses the edge for a REVERSED
    face, so the lookup orientation has to compensate (a seam pcurve pair is otherwise swapped)."""
    first = _er_rev(edge_fwd) if face.Orientation() == TopAbs_REVERSED else edge_fwd
    second = edge_fwd if face.Orientation() == TopAbs_REVERSED else _er_rev(edge_fwd)
    pc1, f, last = BRep_Tool.CurveOnSurface(first, face)
    out = [pc1]
    if BRep_Tool.IsClosed(edge_fwd, face):
        out.append(BRep_Tool.CurveOnSurface(second, face)[0])
    return out, (f, last)


def _pcs_on(edge, face) -> list:
    """The pcurve(s) of ``edge`` on ``face`` (two for a seam), any order."""
    return _stored_pcurves(edge, face)[0]


def _bad_face(msg: str, edges, A) -> int | None:
    """Analytic face to revert after a failed pcurve construction (parsed from the edge id)."""
    import re

    m = re.match(r"edge (\d+):", msg)
    if not m:
        return None
    ei = int(m.group(1))
    for r in edges:
        if r.i == ei:
            for ent in r.entries:
                if ent.fk in A:
                    return ent.fk
    return None


def update_topology(ref_shape, res, X, U, opts: UpdateOptions | None = None):
    """Topology-preserving update of ``ref_shape`` by the morph result ``res``.

    ``res`` must come from ``morphing.morph.morph(ref_shape, X, U, Options(analytic='convert'))``.
    Returns ``(new_shape, report)``."""
    return Updater(ref_shape, res, X, U, opts or UpdateOptions()).run()
