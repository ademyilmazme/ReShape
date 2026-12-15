"""Mode 3 morphing prototype: displaced nodes + nominal CAD -> deformed face geometry.

Pipeline (Gaun, Bestle, Huppertz 2014, extended):

1. every face is converted to a B-spline surface (``BRepBuilderAPI_NurbsConvert``);
2. nodes are associated with faces by exact projection (distance <= tolerance), giving fixed
   ``(u, v)`` and the node displacement as data;
3. analytic faces (plane, cylinder, cone, sphere, torus) are refitted freely to the displaced
   nodes and kept analytic if the max reconstruction error is <= ``tau_rec``; otherwise they
   are morphed as B-splines;
4. B-spline faces: linear least squares for control-point displacements with fixed weights,
   truncated SVD or lsmr, optional knot refinement and artificial samples for empty knot cells;
5. edges: ``none`` (independent faces), ``S`` (sequential: shared edge rows fitted once and
   fixed, faces re-solved, second-row G1 repair) or ``J`` (joint least squares with G0 and
   G1 penalty rows across shared edges, in the spirit of Baumgaertner 2020).

No code path reverses a displacement vector. Direction labels are metadata only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
import trimesh
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert
from OCC.Core.BRepTools import breptools
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Pnt, gp_Vec
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
from rsbench.occ_utils import bounding_box, edge_map, face_map

from .analytic import AnalyticFit, fit_primitive, read_primitive
from .assoc import Association, FaceMesh, associate, face_meshes, project_points
from .nurbs import Patch, geom_to_patch, patch_to_geom, refine_geom
from .solve import (
    artificial_samples,
    lstsq_tsvd,
    pole_ties,
    smoothing_rows,
    solve_ls,
    tie_matrix,
)


@dataclass
class Options:
    analytic: str = "refit"  # "refit" (keep analytic if error <= tau_rec) | "convert"
    tau_rec: float = 0.005  # mm, max reconstruction error of the analytic refit
    edge: str = "none"  # "none" | "S" | "J"
    solver: str = "tsvd"  # "tsvd" | "lsmr"
    rcond: float = 1e-8  # TSVD cut relative to sigma_max
    damp: float = 1e-6  # lsmr damping (relative to the largest column norm)
    refine: str = "density"  # "none" | "density" | "fixed"
    rho: float = 3.0  # target nodes per control point (density mode)
    fixed_spans: int = 8
    max_spans: int = 40
    min_degree: int = 3
    artificial: bool = True
    smooth: float = 0.0  # weight of the control-net second-difference penalty (0 = Gaun)
    assoc_tol: float = 1e-6  # mm
    lam0: float = 100.0  # J: G0 penalty row weight
    lam1: float = 10.0  # J: G1 penalty row weight (times the edge sample spacing)
    g1_deg: float = 0.5  # nominal edges below this normal angle count as G1
    n_edge_samples: int = 25
    mesh_lin_mm: float | None = None  # association tessellation; default from bbox diagonal


@dataclass
class FaceState:
    idx: int  # 0-based
    sign: float  # +1 / -1 face orientation sign for outward normals
    kind: str = "none"  # "nurbs" | "analytic" | "none"
    prim: tuple[str, dict] | None = None
    patch0: Patch | None = None  # nominal patch (refined for NURBS faces)
    raw: Geom_BSplineSurface | None = None  # non-periodic nominal surface used for projection
    src: Geom_BSplineSurface | None = None  # surface that refinement starts from
    rows: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))  # assoc rows
    uv: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    Ud: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    art_uv: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    art_U: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    red: np.ndarray | None = None
    M: sp.csr_array | None = None
    dP: np.ndarray | None = None  # (nu, nv, 3)
    fit: AnalyticFit | None = None
    info: dict = field(default_factory=dict)

    @property
    def poles1(self) -> np.ndarray:
        return self.patch0.poles + self.dP


@dataclass
class EdgeRec:
    eidx: int  # 1-based edge index in edge_map(conv)
    f0: int
    f1: int
    seam: bool
    P: np.ndarray  # (M, 3) nominal samples
    t: np.ndarray  # (M, 3) unit tangent
    uv0: np.ndarray
    uv1: np.ndarray
    c0: np.ndarray  # (M, 3) inward in-surface directions
    c1: np.ndarray
    n0: np.ndarray  # nominal outward normals
    n1: np.ndarray
    angle_deg: float  # max nominal normal angle
    g1: bool
    length: float


@dataclass
class MorphResult:
    faces: list[FaceState]
    edges: list[EdgeRec]
    assoc: Association
    conv: TopoDS_Shape
    opts: Options
    timings: dict
    stats: dict
    meshes: list = field(default_factory=list)

    def face_kinds(self) -> list[str]:
        return [f.kind for f in self.faces]

    def associate_nodes(self, X: np.ndarray) -> Association:
        """Associate other nodes (e.g. held out) with the faces of this result."""
        return associate(
            X,
            [f.raw for f in self.faces],
            [(f.patch0.u_range, f.patch0.v_range) for f in self.faces],
            self.meshes,
            self.opts.assoc_tol,
            2.0 * self.stats["mesh_lin_mm"],
        )

    # -- prediction ----------------------------------------------------------------
    def predict(self, f: int, X: np.ndarray, uv: np.ndarray | None = None) -> np.ndarray:
        """Deformed positions of nominal points ``X`` lying on face ``f``."""
        fs = self.faces[f]
        if fs.kind == "analytic":
            return fs.fit.map_points(X)
        if fs.kind == "none":
            return X.copy()
        if uv is None:
            uv = self.project(f, X)
        return fs.patch0.evaluate(uv[:, 0], uv[:, 1], fs.poles1)

    def project(self, f: int, X: np.ndarray) -> np.ndarray:
        fs = self.faces[f]
        u, v, _ = project_points(fs.raw, X, fs.patch0.u_range, fs.patch0.v_range)
        return np.c_[u, v]

    def predict_normals(self, f: int, X: np.ndarray, uv: np.ndarray | None = None) -> np.ndarray:
        fs = self.faces[f]
        if uv is None:
            uv = self.project(f, X)
        if fs.kind == "nurbs":
            return fs.sign * fs.patch0.normals(uv[:, 0], uv[:, 1], fs.poles1)
        # analytic or untouched: finite differences of the point map along nominal tangents
        _, du, dv = fs.patch0.derivatives(uv[:, 0], uv[:, 1])
        h = 1e-3
        du = du / np.maximum(np.linalg.norm(du, axis=1, keepdims=True), 1e-300)
        dv = dv / np.maximum(np.linalg.norm(dv, axis=1, keepdims=True), 1e-300)
        if fs.kind == "none":
            n = np.cross(du, dv)
        else:
            a = fs.fit.map_points(X + h * du) - fs.fit.map_points(X - h * du)
            b = fs.fit.map_points(X + h * dv) - fs.fit.map_points(X - h * dv)
            n = np.cross(a, b)
        return fs.sign * n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)


# -- helpers ---------------------------------------------------------------------------------


def _bspline_of(face) -> Geom_BSplineSurface:
    surf = BRep_Tool.Surface(face)
    sg = Geom_BSplineSurface.DownCast(surf)
    if sg is None:  # trimmed / Bezier wrappers: convert explicitly
        sg = geomconvert.SurfaceToBSplineSurface(surf)
    return Geom_BSplineSurface.DownCast(sg.Copy())  # own copy: the face keeps its surface


def _spans(k: np.ndarray, lo: float, hi: float) -> int:
    k = k[(k >= lo - 1e-12) & (k <= hi + 1e-12)]
    return len(np.unique(np.round(k, 13))) - 1


def _lengths(patch: Patch) -> tuple[float, float]:
    P = patch.poles
    Lu = np.linalg.norm(np.diff(P, axis=0), axis=2).sum(axis=0).max() if patch.nu > 1 else 0.0
    Lv = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(axis=1).max() if patch.nv > 1 else 0.0
    return float(max(Lu, 1e-9)), float(max(Lv, 1e-9))


def _target_spans(patch: Patch, n_nodes: int, o: Options) -> tuple[int, int]:
    su = _spans(patch.uknots, *patch.u_range)
    sv = _spans(patch.vknots, *patch.v_range)
    if o.refine == "none":
        return su, sv
    if o.refine == "fixed":
        return max(su, o.fixed_spans), max(sv, o.fixed_spans)
    Lu, Lv = _lengths(patch)
    T = max(n_nodes / o.rho, 4.0)
    nu_t = np.sqrt(T * Lu / Lv)
    nv_t = T / nu_t
    tu = int(np.clip(round(nu_t) - patch.p, su, max(su, o.max_spans)))
    tv = int(np.clip(round(nv_t) - patch.q, sv, max(sv, o.max_spans)))
    return tu, tv


def _design_reduced(f: FaceState, uv: np.ndarray):
    return f.patch0.design(uv[:, 0], uv[:, 1]) @ f.M


def _solve_face(f: FaceState, o: Options, fixed: np.ndarray | None = None, vals=None):
    """Solve one face; ``fixed`` bool over full poles with values ``vals (n_poles, 3)``."""
    uv = np.vstack([f.uv, f.art_uv])
    Ud = np.vstack([f.Ud, f.art_U])
    n_red = f.M.shape[1]
    if len(uv) == 0:
        f.dP = np.zeros_like(f.patch0.poles)
        return {"rank": 0, "n": n_red, "rows": 0}
    A = _design_reduced(f, uv)
    if o.smooth > 0:
        A = sp.vstack([A, o.smooth * (smoothing_rows(f.patch0) @ f.M)], format="csr")
        Ud = np.vstack([Ud, np.zeros((A.shape[0] - len(Ud), 3))])
    gfix = np.zeros(n_red, bool)
    gval = np.zeros((n_red, 3))
    if fixed is not None:
        idx = np.flatnonzero(fixed.ravel())
        gfix[f.red[idx]] = True
        gval[f.red[idx]] = vals.reshape(-1, 3)[idx]
    free = ~gfix
    B = Ud - (A[:, np.flatnonzero(gfix)] @ gval[gfix] if gfix.any() else 0.0)
    x = gval.copy()
    info: dict = {"rows": len(uv), "n": int(free.sum())}
    if free.any():
        sol, i2 = solve_ls(A[:, np.flatnonzero(free)], B, o.solver, o.rcond, o.damp)
        x[free] = sol
        info.update(i2)
    full = f.M @ x
    f.dP = full.reshape(f.patch0.nu, f.patch0.nv, 3)
    return info


def _side(patch: Patch, uv: np.ndarray, tol: float = 1e-7, coverage: float = 0.9):
    """('u0'|'u1'|'v0'|'v1') if the samples lie on one clamped boundary line and cover (nearly)
    all of it, else None. A partial edge must not fix a whole boundary row of poles."""
    u0, u1 = patch.u_range
    v0, v1 = patch.v_range
    du, dv = u1 - u0, v1 - v0
    clamped_u0 = np.ptp(patch.uknots[: patch.p + 1]) < 1e-14
    clamped_u1 = np.ptp(patch.uknots[-patch.p - 1 :]) < 1e-14
    clamped_v0 = np.ptp(patch.vknots[: patch.q + 1]) < 1e-14
    clamped_v1 = np.ptp(patch.vknots[-patch.q - 1 :]) < 1e-14
    along_u = np.ptp(uv[:, 0]) >= coverage * du
    along_v = np.ptp(uv[:, 1]) >= coverage * dv
    if clamped_v0 and along_u and np.all(np.abs(uv[:, 1] - v0) < tol * dv):
        return "v0"
    if clamped_v1 and along_u and np.all(np.abs(uv[:, 1] - v1) < tol * dv):
        return "v1"
    if clamped_u0 and along_v and np.all(np.abs(uv[:, 0] - u0) < tol * du):
        return "u0"
    if clamped_u1 and along_v and np.all(np.abs(uv[:, 0] - u1) < tol * du):
        return "u1"
    return None


def _row_indices(patch: Patch, side: str, row: int = 0) -> np.ndarray:
    """Flat pole indices of boundary row ``row`` (0 = boundary, 1 = second row)."""
    nu, nv = patch.nu, patch.nv
    ii, jj = np.meshgrid(np.arange(nu), np.arange(nv), indexing="ij")
    if side == "v0":
        sel = jj == row
    elif side == "v1":
        sel = jj == nv - 1 - row
    elif side == "u0":
        sel = ii == row
    else:
        sel = ii == nu - 1 - row
    return np.flatnonzero(sel.ravel())


# -- edges ---------------------------------------------------------------------------------


def _edge_frame(fs, mesh, tms, f, uv, P, T, seam):
    """Outward normals and in-surface inward directions (perpendicular to the edge) on one
    side of an edge at the sample points ``P`` with tangents ``T``."""
    _, du, dv = fs.patch0.derivatives(uv[:, 0], uv[:, 1])
    n = np.cross(du, dv)
    n = fs.sign * n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    if seam:
        # both sides lie on the same face: inward = along +/- the parameter that is at its
        # range limit
        p0 = fs.patch0
        dist = np.stack(
            [
                np.abs(uv[:, 0] - p0.u_range[0]),
                np.abs(uv[:, 0] - p0.u_range[1]),
                np.abs(uv[:, 1] - p0.v_range[0]),
                np.abs(uv[:, 1] - p0.v_range[1]),
            ]
        )
        which = int(np.median(dist, axis=1).argmin())
        tang = du if which < 2 else dv
        w = tang * (1.0 if which in (0, 2) else -1.0)
    else:
        if f not in tms:
            tms[f] = trimesh.Trimesh(mesh.V, mesh.T, process=False)
        _, _, tid = trimesh.proximity.closest_point(tms[f], P)
        w = mesh.V[mesh.T[tid]].mean(axis=1) - P
    w = w - np.einsum("ij,ij->i", w, n)[:, None] * n
    w -= np.einsum("ij,ij->i", w, T)[:, None] * T
    return w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-300), n


def _rebase_edges(base: MorphResult, faces, meshes, o: Options) -> list[EdgeRec]:
    """Edge records on the deformed geometry of ``base`` (same topology and (u, v))."""
    out, tms = [], {}
    for e in base.edges:
        P = base.predict(e.f0, e.P, e.uv0)
        T = np.gradient(P, axis=0)
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-300)
        cs, ns = [], []
        for f, uv in ((e.f0, e.uv0), (e.f1, e.uv1)):
            c_, n_ = _edge_frame(faces[f], meshes[f], tms, f, uv, P, T, e.seam)
            cs.append(c_)
            ns.append(n_)
        ang = float(
            np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", ns[0], ns[1]), -1, 1))).max()
        )
        length = (
            float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) * len(P) / max(len(P) - 1, 1)
        )
        out.append(
            EdgeRec(
                e.eidx,
                e.f0,
                e.f1,
                e.seam,
                P,
                T,
                e.uv0,
                e.uv1,
                cs[0],
                cs[1],
                ns[0],
                ns[1],
                ang,
                ang < o.g1_deg,
                length,
            )
        )
    return out


def _rebase(base: MorphResult):
    """Faces and meshes whose nominal geometry is the deformed geometry of ``base``.

    Used to chain morphs (hot/cold loops): the (u, v) parameters of material points do not
    change, so the topology, the tessellation parameters and the edge sample parameters carry
    over. Faces refitted as analytic primitives cannot be rebased (use ``analytic='convert'``).
    """
    faces, surfaces, ranges, meshes = [], [], [], []
    for f in base.faces:
        if f.kind == "analytic":
            raise ValueError("cannot chain after an analytic refit; use analytic='convert'")
        patch1 = f.patch0.with_poles(f.poles1)
        geom = patch_to_geom(patch1)
        raw = Geom_BSplineSurface.DownCast(geom.Copy())
        p0 = geom_to_patch(raw)
        p0.u_periodic, p0.v_periodic = f.patch0.u_periodic, f.patch0.v_periodic
        fs = FaceState(f.idx, f.sign)
        fs.raw, fs.patch0, fs.src = raw, p0, geom
        faces.append(fs)
        surfaces.append(raw)
        ranges.append((p0.u_range, p0.v_range))
        m = base.meshes[f.idx]
        meshes.append(FaceMesh(p0.evaluate(m.UV[:, 0], m.UV[:, 1]), m.UV, m.T))
    return faces, surfaces, ranges, meshes


def _build_edges(conv, faces: list[FaceState], meshes, o: Options) -> list[EdgeRec]:
    anc = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(conv, TopAbs_EDGE, TopAbs_FACE, anc)
    em = edge_map(conv)
    fm = face_map(conv)
    tms: dict[int, trimesh.Trimesh] = {}
    out: list[EdgeRec] = []
    for ei in range(1, em.Size() + 1):
        edge = topods.Edge(em.FindKey(ei))
        if BRep_Tool.Degenerated(edge):
            continue
        fl = [topods.Face(x) for x in anc.FindFromKey(edge)]
        fidx = []
        for fc in fl:
            k = fm.FindIndex(fc) - 1
            fidx.append(k)
        if len(fidx) == 1:
            if not BRep_Tool.IsClosed(edge, fl[0]):
                continue  # free edge
            fidx = [fidx[0], fidx[0]]
        if len(fidx) != 2:
            continue
        f0, f1 = fidx
        seam = f0 == f1
        c = BRepAdaptor_Curve(edge)
        t0, t1 = c.FirstParameter(), c.LastParameter()
        M = o.n_edge_samples
        ts = t0 + (np.arange(M) + 0.5) / M * (t1 - t0)
        P = np.zeros((M, 3))
        T = np.zeros((M, 3))
        for k, tt in enumerate(ts):
            p, v = gp_Pnt(), gp_Vec()
            c.D1(float(tt), p, v)
            P[k] = (p.X(), p.Y(), p.Z())
            T[k] = (v.X(), v.Y(), v.Z())
        T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-300)
        length = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()) * M / max(M - 1, 1)
        uvs = []
        for s, f in enumerate((f0, f1)):
            fs = faces[f]
            if seam:
                e2 = edge if s == 0 else topods.Edge(edge.Reversed())
                crv, a, b = BRep_Tool.CurveOnSurface(e2, fl[0])
                tt = a + (ts - t0) / (t1 - t0) * (b - a)
                uv = np.array([crv.Value(float(x)).Coord() for x in tt])
                u, v = fs.patch0.clamp_uv(uv[:, 0], uv[:, 1])
                uvs.append(np.c_[u, v])
            else:
                u, v, d = project_points(fs.raw, P, fs.patch0.u_range, fs.patch0.v_range)
                uvs.append(np.c_[u, v])
        cs, ns = [], []
        for s, f in enumerate((f0, f1)):
            c_, n_ = _edge_frame(faces[f], meshes[f], tms, f, uvs[s], P, T, seam)
            cs.append(c_)
            ns.append(n_)
        cosang = np.clip(np.einsum("ij,ij->i", ns[0], ns[1]), -1, 1)
        ang = float(np.degrees(np.arccos(cosang)).max())
        out.append(
            EdgeRec(
                ei,
                f0,
                f1,
                seam,
                P,
                T,
                uvs[0],
                uvs[1],
                cs[0],
                cs[1],
                ns[0],
                ns[1],
                ang,
                ang < o.g1_deg,
                length,
            )
        )
    return out


# -- main --------------------------------------------------------------------------------------


def morph(
    shape: TopoDS_Shape | None,
    X: np.ndarray,
    U: np.ndarray,
    o: Options | None = None,
    base: MorphResult | None = None,
) -> MorphResult:
    """Morph ``shape`` with the nodal displacement field ``(X, U)`` (X nominal, mm).

    With ``base`` (a previous result) the nominal geometry is the deformed geometry of that
    result instead: chained morphing without rebuilding a B-Rep in between. ``X`` are then the
    node positions on the base's deformed surface.
    """
    o = o or Options()
    X = np.asarray(X, float)
    U = np.asarray(U, float)
    tm: dict[str, float] = {}
    t_start = time.perf_counter()

    def tick(name, t0):
        tm[name] = time.perf_counter() - t0

    t0 = time.perf_counter()
    if base is None:
        lo, hi = bounding_box(shape)
        diag = float(np.linalg.norm(hi - lo))
        lin = o.mesh_lin_mm or float(np.clip(2e-4 * diag, 2e-3, 0.05))
        breptools.Clean(shape)  # stale triangulations make NurbsConvert drop some surfaces
        conv = BRepBuilderAPI_NurbsConvert(shape, True).Shape()
        fm_o, fm_c = face_map(shape), face_map(conv)
        nf = fm_c.Size()
        if nf != fm_o.Size():
            raise RuntimeError("NurbsConvert changed the face count")
        faces: list[FaceState] = []
        surfaces, ranges = [], []
        for i in range(nf):
            fc = topods.Face(fm_c.FindKey(i + 1))
            fo = topods.Face(fm_o.FindKey(i + 1))
            sg = _bspline_of(fc)
            raw = Geom_BSplineSurface.DownCast(sg.Copy())
            p0 = geom_to_patch(raw)  # makes ``raw`` non-periodic
            fs = FaceState(i, -1.0 if fc.Orientation() == TopAbs_REVERSED else 1.0)
            fs.raw, fs.patch0, fs.src = raw, p0, sg
            fs.prim = read_primitive(fo)
            faces.append(fs)
            surfaces.append(raw)
            ranges.append((p0.u_range, p0.v_range))
        meshes = face_meshes(conv, lin)
    else:
        lin = base.stats["mesh_lin_mm"]
        conv = None
        faces, surfaces, ranges, meshes = _rebase(base)
        nf = len(faces)
    tick("convert_mesh", t0)

    t0 = time.perf_counter()
    assoc = associate(X, surfaces, ranges, meshes, o.assoc_tol, 2.0 * lin)
    tick("associate", t0)

    # -- decide per face and prepare data ---
    t0 = time.perf_counter()
    for fs in faces:
        fs.rows = assoc.for_face(fs.idx)
        fs.uv = np.c_[assoc.u[fs.rows], assoc.v[fs.rows]]
        nodes = assoc.node[fs.rows]
        fs.Ud = U[nodes]
        if len(nodes) == 0:
            fs.kind = "none"
            fs.dP = np.zeros_like(fs.patch0.poles)
            fs.info["note"] = "no nodes"
            continue
        if fs.prim is not None and o.analytic == "refit":
            fit = fit_primitive(fs.prim[0], fs.prim[1], X[nodes], fs.Ud)
            if fit is not None:
                fs.info["analytic_max_error"] = fit.max_error
                fs.info["analytic_rms_error"] = fit.rms_error
                if fit.converged and fit.max_error <= o.tau_rec:
                    fs.kind, fs.fit = "analytic", fit
                    continue
        fs.kind = "nurbs"
        sg = Geom_BSplineSurface.DownCast(fs.src.Copy())
        tu, tv = _target_spans(fs.patch0, len(nodes), o)
        refine_geom(sg, tu, tv, o.min_degree)
        fs.patch0 = geom_to_patch(sg)
        fs.red = pole_ties(fs.patch0)
        fs.M = tie_matrix(fs.red)
        fs.info.update(nu=fs.patch0.nu, nv=fs.patch0.nv, n_nodes=len(nodes))
        if o.artificial:
            lens = _lengths(fs.patch0)
            fs.art_uv, fs.art_U = artificial_samples(fs.patch0, fs.uv, fs.Ud, lens)
            fs.info["n_artificial"] = len(fs.art_uv)
    tick("prepare", t0)

    nurbs = [f for f in faces if f.kind == "nurbs"]
    t0 = time.perf_counter()
    # edge records use the nominal geometry of every face (also needed for the edge metrics)
    edges = (
        _build_edges(conv, faces, meshes, o)
        if base is None
        else _rebase_edges(base, faces, meshes, o)
    )
    tick("edges_build", t0)

    t0 = time.perf_counter()
    stats_extra: dict = {}
    if o.edge == "J":
        _solve_joint(nurbs, edges, o)
    else:
        for f in nurbs:
            f.info.update(_solve_face(f, o))
        if o.edge == "S":
            stats_extra["S_edges_treated"] = _sequential(nurbs, edges, o, X, assoc)
    for f in faces:
        if f.kind == "analytic":
            f.dP = np.zeros_like(f.patch0.poles)
    tick("solve", t0)
    tm["total"] = time.perf_counter() - t_start
    stats = {
        "n_faces": nf,
        "n_nodes": int(len(X)),
        "n_assoc": int(len(assoc.node)),
        "nodes_unassigned": int(len(X) - len(np.unique(assoc.node))),
        "n_analytic_kept": sum(f.kind == "analytic" for f in faces),
        "n_nurbs": len(nurbs),
        "n_none": sum(f.kind == "none" for f in faces),
        "assoc_dist_max_mm": float(assoc.dist.max()) if len(assoc.dist) else 0.0,
        "n_unknowns": int(sum(f.patch0.n_poles for f in nurbs)),
        "mesh_lin_mm": lin,
        "n_edges": len(edges),
        **stats_extra,
    }
    return MorphResult(faces, edges, assoc, conv, o, tm, stats, meshes)


# -- S: sequential edges --------------------------------------------------------------------


def _sequential(nurbs: list[FaceState], edges: list[EdgeRec], o: Options, X, assoc) -> None:
    if not nurbs:
        return 0
    by_idx = {f.idx: f for f in nurbs}
    fixed = {f.idx: np.zeros(f.patch0.n_poles, bool) for f in nurbs}
    vals = {f.idx: np.zeros((f.patch0.n_poles, 3)) for f in nurbs}
    free_dP = {f.idx: f.dP.copy() for f in nurbs}
    fnodes = {f.idx: assoc.node[f.rows] for f in nurbs}

    def free_disp(f: FaceState, uv):
        cols, R = f.patch0.basis(uv[:, 0], uv[:, 1], 0)
        return np.einsum("mk,mkc->mc", R, free_dP[f.idx].reshape(-1, 3)[cols])

    # vertex (corner) displacements: a node sitting on the corner gives it exactly, otherwise
    # the mean of the free-fit displacements of all patch corners at that location
    corners = []
    for f in nurbs:
        p = f.patch0
        for iu, iv in ((0, 0), (0, p.nv - 1), (p.nu - 1, 0), (p.nu - 1, p.nv - 1)):
            pos = p.poles[iu, iv]
            node_u = None
            if len(f.rows):
                d = np.linalg.norm(X[fnodes[f.idx]] - pos, axis=1)
                if d.min() < 1e-6:
                    node_u = f.Ud[int(d.argmin())]
            corners.append((f.idx, iu * p.nv + iv, pos, free_dP[f.idx][iu, iv], node_u))
    pos = np.array([c[2] for c in corners])
    rounded = np.round(pos / 1e-6).astype(np.int64)
    _, cl = np.unique(rounded, axis=0, return_inverse=True)
    cl = cl.ravel()
    cmean = np.zeros((cl.max() + 1, 3))
    cnt = np.bincount(cl)
    for k in range(3):
        cmean[:, k] = np.bincount(cl, weights=[c[3][k] for c in corners]) / cnt
    for i, c in enumerate(corners):
        if c[4] is not None:
            cmean[cl[i]] = c[4]
    corner_val = {(c[0], c[1]): cmean[cl[i]] for i, c in enumerate(corners)}

    treated = []
    for e in edges:
        if e.seam or e.f0 not in by_idx or e.f1 not in by_idx:
            continue
        f0, f1 = by_idx[e.f0], by_idx[e.f1]
        s0, s1 = _side(f0.patch0, e.uv0), _side(f1.patch0, e.uv1)
        if s0 is None or s1 is None:
            continue
        virtual = 0.5 * (free_disp(f0, e.uv0) + free_disp(f1, e.uv1))
        common = np.intersect1d(fnodes[f0.idx], fnodes[f1.idx])
        for f, s, uv in ((f0, s0, e.uv0), (f1, s1, e.uv1)):
            idx = _row_indices(f.patch0, s)
            fixed[f.idx][idx] = True
            Av = f.patch0.design(uv[:, 0], uv[:, 1])[:, idx].toarray()
            # real edge nodes (weight 1) fix the row; virtual samples (weight 0.1) only
            # stabilise it where nodes are missing
            rows_n = np.flatnonzero(np.isin(fnodes[f.idx], common))
            An = f.patch0.design(f.uv[rows_n, 0], f.uv[rows_n, 1])[:, idx].toarray()
            A = np.vstack([An, 0.1 * Av])
            rhs_all = np.vstack([f.Ud[rows_n], 0.1 * virtual])
            if o.smooth > 0 and len(idx) > 2:
                n_row = len(idx)
                D2 = np.zeros((n_row - 2, n_row))
                for k in range(n_row - 2):
                    D2[k, k : k + 3] = (1.0, -2.0, 1.0)
                A = np.vstack([A, o.smooth * D2])
                rhs_all = np.vstack([rhs_all, np.zeros((n_row - 2, 3))])
            ends = [i for i in range(len(idx)) if (f.idx, idx[i]) in corner_val]
            row_vals = np.zeros((len(idx), 3))
            for i in ends:
                row_vals[i] = corner_val[(f.idx, idx[i])]
            inner = np.array([i for i in range(len(idx)) if i not in ends], int)
            if len(inner):
                rhs = rhs_all - A[:, ends] @ row_vals[ends] if ends else rhs_all
                sol, _ = lstsq_tsvd(A[:, inner], rhs, o.rcond)
                row_vals[inner] = sol
            vals[f.idx][idx] = row_vals
        treated.append((e, s0, s1))
    for f in nurbs:
        if fixed[f.idx].any():
            f.info.update(_solve_face(f, o, fixed[f.idx], vals[f.idx]))
            f.info["rows_fixed"] = int(fixed[f.idx].sum())
    n_rep = 0
    for e, s0, s1 in treated:
        if e.g1:
            _g1_repair(by_idx[e.f0], by_idx[e.f1], e, s0, s1, o)
            n_rep += 1
    for f in nurbs:
        f.info["g1_repairs_total"] = n_rep
    return len(treated)


def _g1_repair(f0, f1, e: EdgeRec, s0: str, s1: str, o: Options) -> None:
    """Second-row repair (Gaun Eqs. 56-75), applied symmetrically to both faces."""
    n = []
    pre = []
    for f, uv in ((f0, e.uv0), (f1, e.uv1)):
        _, du, dv = f.patch0.derivatives(uv[:, 0], uv[:, 1], f.poles1)
        nn = np.cross(du, dv)
        n.append(f.sign * nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-300))
        pre.append((du, dv))
    nT = n[0] + n[1]
    nT /= np.maximum(np.linalg.norm(nT, axis=1, keepdims=True), 1e-300)
    for f, uv, side, (du, dv) in ((f0, e.uv0, s0, pre[0]), (f1, e.uv1, s1, pre[1])):
        t = dv if side in ("v0", "v1") else du
        dt = -np.einsum("ij,ij->i", t, nT)[:, None] * nT
        cols, R, Ru, Rv = f.patch0.basis(uv[:, 0], uv[:, 1], 1)
        D = Rv if side in ("v0", "v1") else Ru
        m = len(uv)
        rows = np.repeat(np.arange(m), cols.shape[1])
        Dm = sp.csr_array((D.ravel(), (rows, cols.ravel())), shape=(m, f.patch0.n_poles))
        idx2 = _row_indices(f.patch0, side, 1)
        A = Dm[:, idx2].toarray()
        sol, _ = lstsq_tsvd(A, dt, o.rcond)
        d = f.dP.reshape(-1, 3).copy()
        d[idx2] += sol
        f.dP = d.reshape(f.patch0.nu, f.patch0.nv, 3)


# -- J: joint penalty ---------------------------------------------------------------------


def _solve_joint(nurbs: list[FaceState], edges: list[EdgeRec], o: Options) -> None:
    if not nurbs:
        return
    off = {}
    n_tot = 0
    for f in nurbs:
        off[f.idx] = n_tot
        n_tot += f.M.shape[1]
    blocks_A, blocks_B = [], []
    for f in nurbs:
        uv = np.vstack([f.uv, f.art_uv])
        Ud = np.vstack([f.Ud, f.art_U])
        if len(uv) == 0:
            continue
        A = _design_reduced(f, uv)
        if o.smooth > 0:
            A = sp.vstack([A, o.smooth * (smoothing_rows(f.patch0) @ f.M)], format="csr")
            Ud = np.vstack([Ud, np.zeros((A.shape[0] - len(Ud), 3))])
        left = sp.csr_array((A.shape[0], off[f.idx]))
        right = sp.csr_array((A.shape[0], n_tot - off[f.idx] - A.shape[1]))
        blocks_A.append(sp.hstack([left, A, right], format="csr"))
        blocks_B.append(Ud)
    by_idx = {f.idx: f for f in nurbs}
    n_pen = 0
    for e in edges:
        if e.f0 not in by_idx or e.f1 not in by_idx:
            continue
        f0, f1 = by_idx[e.f0], by_idx[e.f1]
        M = len(e.P)
        A0 = _design_reduced(f0, e.uv0)
        A1 = _design_reduced(f1, e.uv1)
        gap0 = f0.patch0.evaluate(e.uv0[:, 0], e.uv0[:, 1]) - f1.patch0.evaluate(
            e.uv1[:, 0], e.uv1[:, 1]
        )

        def place(a, f, M=M):
            left = sp.csr_array((M, off[f.idx]))
            right = sp.csr_array((M, n_tot - off[f.idx] - a.shape[1]))
            return sp.hstack([left, a, right], format="csr")

        blocks_A.append(o.lam0 * (place(A0, f0) - place(A1, f1)))
        blocks_B.append(-o.lam0 * gap0)
        n_pen += M
        if e.g1:
            h = e.length / M
            G = []
            for f, uv, c in ((f0, e.uv0, e.c0), (f1, e.uv1, e.c1)):
                _, du, dv = f.patch0.derivatives(uv[:, 0], uv[:, 1])
                a = np.zeros((M, 2))
                for k in range(M):
                    a[k] = np.linalg.lstsq(np.c_[du[k], dv[k]], c[k], rcond=None)[0]
                cols, R, Ru, Rv = f.patch0.basis(uv[:, 0], uv[:, 1], 1)
                D = a[:, 0:1] * Ru + a[:, 1:2] * Rv
                rows = np.repeat(np.arange(M), cols.shape[1])
                Dm = sp.csr_array((D.ravel(), (rows, cols.ravel())), shape=(M, f.patch0.n_poles))
                G.append(place(Dm @ f.M, f))
            blocks_A.append(o.lam1 * h * (G[0] + G[1]))
            blocks_B.append(np.zeros((M, 3)))
            n_pen += M
    A = sp.vstack(blocks_A, format="csr")
    B = np.vstack(blocks_B)
    if o.solver == "tsvd" and n_tot <= 1200 and A.shape[0] * n_tot < 1e8:
        x, info = lstsq_tsvd(A.toarray(), B, o.rcond)
        info["solver"] = "tsvd"
    elif o.solver == "lsmr":
        x, info = solve_ls(A, B, "lsmr", o.rcond, o.damp)
        info["solver"] = "lsmr"
    else:  # large joint systems: regularised sparse normal equations
        x, info = solve_ls(A, B, "normal", o.rcond, o.damp)
        info["solver"] = "normal"
    info["penalty_rows"] = n_pen
    for f in nurbs:
        xr = x[off[f.idx] : off[f.idx] + f.M.shape[1]]
        f.dP = (f.M @ xr).reshape(f.patch0.nu, f.patch0.nv, 3)
        f.info["joint"] = info
