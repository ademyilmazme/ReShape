"""Independent geometric self-intersection check (criterion S4) with a three-valued answer.

``check_shape(shape, params, reference=None)`` returns ``clear`` / ``intersecting`` /
``inconclusive`` with the measured margins. Rules of the verdict:

* ``intersecting`` only with a **witness** that is verified by exact evaluation: two faces whose
  exact minimum distance is <= ``touch`` (non-adjacent faces); a point of a face at distance
  >= rho from the shared edge that lies on (or whose neighbours change side of) an adjacent face;
  two surface points of one face that coincide within ``touch`` and are far apart in the
  face's own parametrisation (Newton-verified).
* ``clear`` only when every component states a positive margin >= ``clear_margin``:
  non-adjacent faces separated by the exact distance (cross-checked by sample clouds);
  adjacent faces separated away from the shared edges and opening with a positive wedge angle;
  every non-analytic face locally graph-like (neighbouring normals within ``smooth_deg``) with
  all far-in-parameter sample pairs separated by more than twice the sample cover radius.
* anything else, after refining the sampling ``refine_levels`` times, is ``inconclusive``.

Sampling assumption (stated, not proved): the cover radius of a face is the largest triangle
circumradius plus twice the largest measured sagitta; the surface is C1 at the scale of the
sampling away from the (reported) normal-angle bound.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.Extrema import Extrema_ExtFlag_MIN
from OCC.Core.GeomAbs import (
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)
from OCC.Core.gp import gp_Pnt, gp_Vec
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_REVERSED, TopAbs_VERTEX
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .common import bbox_diag, edges_of, faces_of
from .meshing import tessellate

CLEAR, INTERSECTING, INCONCLUSIVE = "clear", "intersecting", "inconclusive"


@dataclass
class Params:
    h_rel: float = 0.02  # sample spacing / bbox diagonal at refinement level 0
    refine_levels: int = 2  # halvings of the spacing before giving up (inconclusive)
    touch: float = 1e-5  # mm: distance at or below which surfaces touch/cross
    clear_margin: float = 1e-3  # mm: minimum separation that may be called clear
    rho_h: float = 3.0  # near-edge band of an adjacent pair, in cover radii
    smooth_deg: float = 50.0  # neighbouring normals of a face must stay within this angle
    wedge_min_deg: float = 0.5  # minimum observed opening angle of adjacent faces
    max_pts_face: int = 60000
    max_exact_pairs: int = 400
    use_reference: bool = False  # additional displacement-gradient test against a reference


@dataclass
class FS:  # face samples
    k: int
    face: object
    analytic_ok: bool
    pts: np.ndarray
    nrm: np.ndarray
    uv: np.ndarray
    tri: np.ndarray
    h_cov: float
    tree: cKDTree
    ad: object
    flip: float
    ref_nrm: np.ndarray | None = None
    ref_area: np.ndarray | None = None
    met: np.ndarray | None = None
    poles: np.ndarray | None = None
    period: tuple | None = None


# ---------------------------------------------------------------------------- sampling
def _analytic_embedded(ad) -> bool:
    t = ad.GetType()
    tp = (
        2 * math.pi * (1 + 5e-3)
    )  # seam pcurves of refits are slanted: the bounds exceed one period
    du = ad.LastUParameter() - ad.FirstUParameter()
    dv = ad.LastVParameter() - ad.FirstVParameter()
    if t == GeomAbs_Plane:
        return True
    if t == GeomAbs_Cylinder:
        return du <= tp and ad.Cylinder().Radius() > 1e-9
    if t == GeomAbs_Cone:
        c = ad.Cone()
        r0, sa = c.RefRadius(), c.SemiAngle()
        v0, v1 = ad.FirstVParameter(), ad.LastVParameter()
        radii = (r0 + v0 * math.sin(sa), r0 + v1 * math.sin(sa))
        return du <= tp and min(radii) >= -1e-9 and max(radii) > 1e-9 and abs(sa) > 1e-9
    if t == GeomAbs_Sphere:
        return du <= tp and ad.Sphere().Radius() > 1e-9
    if t == GeomAbs_Torus:
        tor = ad.Torus()
        return du <= tp and dv <= tp and tor.MajorRadius() > tor.MinorRadius() > 1e-9
    return False


def _eval(ad, uv: np.ndarray, flip: float, with_metric: bool = False):
    n = len(uv)
    pts = np.empty((n, 3))
    nrm = np.full((n, 3), np.nan)
    met = np.zeros((n, 2))
    P, A, B = gp_Pnt(), gp_Vec(), gp_Vec()
    sq = math.sqrt
    for i in range(n):
        ad.D1(float(uv[i, 0]), float(uv[i, 1]), P, A, B)
        pts[i] = (P.X(), P.Y(), P.Z())
        ax, ay, az = A.X(), A.Y(), A.Z()
        bx, by, bz = B.X(), B.Y(), B.Z()
        cx, cy, cz = ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx
        m = sq(cx * cx + cy * cy + cz * cz)
        na = sq(ax * ax + ay * ay + az * az)
        nb = sq(bx * bx + by * by + bz * bz)
        met[i] = (na, nb)
        if m > 1e-9 * na * nb and m > 1e-300:
            nrm[i] = (flip * cx / m, flip * cy / m, flip * cz / m)
    if with_metric:
        return pts, nrm, met
    return pts, nrm


def _refine_mesh(ad, uv, tri, pts, h: float, cap: int, flip: float):
    """Red refinement until every triangle has edges <= h and a centroid sagitta <= 0.15 h."""
    for _ in range(10):
        e = np.linalg.norm(pts[tri] - pts[np.roll(tri, 1, axis=1)], axis=2)
        big = e.max(axis=1) > h
        small = np.flatnonzero(~big)
        if len(small):
            cp, _ = _eval(ad, uv[tri[small]].mean(axis=1), flip)
            sag = np.linalg.norm(cp - pts[tri[small]].mean(axis=1), axis=1)
            big[small[sag > 0.15 * h]] = True
        if not big.any():
            break
        T = tri[big]
        ed = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        ed.sort(axis=1)
        ue, inv = np.unique(ed, axis=0, return_inverse=True)
        if len(pts) + len(ue) > cap:
            break
        mid_uv = 0.5 * (uv[ue[:, 0]] + uv[ue[:, 1]])
        mp, _ = _eval(ad, mid_uv, flip)
        base = len(pts)
        uv = np.vstack([uv, mid_uv])
        pts = np.vstack([pts, mp])
        m = inv.reshape(3, -1).T + base  # (nb,3): mid of edges 01,12,20
        a, b, c = T[:, 0], T[:, 1], T[:, 2]
        m01, m12, m20 = m[:, 0], m[:, 1], m[:, 2]
        new = np.concatenate(
            [
                np.stack([a, m01, m20], 1),
                np.stack([m01, b, m12], 1),
                np.stack([m20, m12, c], 1),
                np.stack([m01, m12, m20], 1),
            ]
        )
        tri = np.concatenate([tri[~big], new])
    return uv, tri, pts


def _cover_radius(ad, uv, tri, pts, flip) -> float:
    P = pts[tri]
    a = np.linalg.norm(P[:, 1] - P[:, 2], axis=1)
    b = np.linalg.norm(P[:, 0] - P[:, 2], axis=1)
    c = np.linalg.norm(P[:, 0] - P[:, 1], axis=1)
    area2 = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    longest = np.maximum(np.maximum(a, b), c)
    with np.errstate(divide="ignore", invalid="ignore"):
        circ = a * b * c / (2.0 * area2)
    circ = np.where(np.isfinite(circ), circ, longest)
    srt = np.sort(np.stack([a, b, c]), axis=0)
    acute = srt[0] ** 2 + srt[1] ** 2 > srt[2] ** 2
    r = np.where(acute, np.minimum(circ, longest), 0.5 * longest)  # farthest point from vertices
    sel = np.argsort(-longest)[:750]
    rest = np.random.default_rng(0).choice(len(tri), size=min(750, len(tri)), replace=False)
    idx = np.unique(np.concatenate([sel, rest]))
    cuv = uv[tri[idx]].mean(axis=1)
    cp, _ = _eval(ad, cuv, flip)
    sag = np.linalg.norm(cp - P[idx].mean(axis=1), axis=1)
    return float(r.max() + 2.0 * sag.max())


def _poles(face) -> np.ndarray:
    """3D points of the degenerate edges (sphere poles, cone apexes) of a face."""
    pts = []
    for e in edges_of(face):
        if BRep_Tool.Degenerated(e):
            for v in (topexp.FirstVertex(e), topexp.LastVertex(e)):
                q = BRep_Tool.Pnt(v)
                pts.append((q.X(), q.Y(), q.Z()))
    return np.array(pts).reshape(-1, 3)


def _closed(ad, d: int) -> bool:
    """True if the (restricted) surface closes on itself in direction ``d`` (seam)."""
    u0, u1, v0, v1 = (
        ad.FirstUParameter(),
        ad.LastUParameter(),
        ad.FirstVParameter(),
        ad.LastVParameter(),
    )
    if d == 0:
        a = [ad.Value(u0, v) for v in np.linspace(v0, v1, 5)]
        b = [ad.Value(u1, v) for v in np.linspace(v0, v1, 5)]
    else:
        a = [ad.Value(u, v0) for u in np.linspace(u0, u1, 5)]
        b = [ad.Value(u, v1) for u in np.linspace(u0, u1, 5)]
    return max(x.Distance(y) for x, y in zip(a, b, strict=True)) < 1e-7


def _make_samples(shape, meshes, p: Params, h_global: float, reference=None) -> list[FS]:
    out = []
    ref_faces = faces_of(reference) if reference is not None else None
    for k, m in enumerate(meshes):
        face = m["face"]
        ad = BRepAdaptor_Surface(face, True)
        flip = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0
        uv, tri = m["uv"], m["tri"]
        if len(tri) == 0:
            raise RuntimeError(f"face {k + 1}: no triangulation")
        pts, _ = _eval(ad, uv, flip)
        fd = float(np.ptp(pts, axis=0).max()) if len(pts) else h_global
        h = min(h_global, max(0.1 * math.sqrt(3) * fd, 1e-6))
        uv, tri, pts = _refine_mesh(ad, uv, tri, pts, h, p.max_pts_face, flip)
        pts, nrm, met = _eval(ad, uv, flip, True)
        h_cov = _cover_radius(ad, uv, tri, pts, flip)
        fs = FS(
            k + 1, face, _analytic_embedded(ad), pts, nrm, uv, tri, h_cov, cKDTree(pts), ad, flip
        )
        fs.met = met
        fs.poles = _poles(face)
        fs.period = (
            ad.UPeriod()
            if ad.IsUPeriodic()
            else ((ad.LastUParameter() - ad.FirstUParameter()) if _closed(ad, 0) else None),
            ad.VPeriod()
            if ad.IsVPeriodic()
            else ((ad.LastVParameter() - ad.FirstVParameter()) if _closed(ad, 1) else None),
        )
        if ref_faces is not None:
            rad = BRepAdaptor_Surface(ref_faces[k], True)
            rflip = -1.0 if ref_faces[k].Orientation() == TopAbs_REVERSED else 1.0
            ru = np.clip(uv[:, 0], rad.FirstUParameter(), rad.LastUParameter())
            rv = np.clip(uv[:, 1], rad.FirstVParameter(), rad.LastVParameter())
            _, rn = _eval(rad, np.column_stack([ru, rv]), rflip)
            fs.ref_nrm = rn
        out.append(fs)
    return out


# --------------------------------------------------------------------------- topology
def _adjacency(shape):
    ef = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, ef)
    vf = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(shape, TopAbs_VERTEX, TopAbs_FACE, vf)
    fm = {}
    fl = faces_of(shape)
    for i, f in enumerate(fl):
        fm[f.__hash__()] = i

    def idx(f):
        for i, g in enumerate(fl):
            if g.IsSame(f):
                return i
        return -1

    cache: dict = {}

    def fidx(f):
        h = f.__hash__()
        if h not in cache:
            cache[h] = idx(f)
        return cache[h]

    pair_edges: dict = {}
    for i in range(1, ef.Size() + 1):
        e = topods.Edge(ef.FindKey(i))
        fs = sorted({fidx(topods.Face(f)) for f in ef.FindFromIndex(i)})
        if len(fs) == 2 and not BRep_Tool.Degenerated(e):
            pair_edges.setdefault((fs[0], fs[1]), []).append(e)
    pair_vertices: dict = {}
    for i in range(1, vf.Size() + 1):
        v = topods.Vertex(vf.FindKey(i))
        fs = sorted({fidx(topods.Face(f)) for f in vf.FindFromIndex(i)})
        for a in range(len(fs)):
            for b in range(a + 1, len(fs)):
                pair_vertices.setdefault((fs[a], fs[b]), []).append(v)
    return fl, pair_edges, pair_vertices


def _edge_points(e, spacing: float) -> np.ndarray:
    c = BRepAdaptor_Curve(e)
    t0, t1 = c.FirstParameter(), c.LastParameter()
    t = np.linspace(t0, t1, 400)
    pts = np.array([(c.Value(x).X(), c.Value(x).Y(), c.Value(x).Z()) for x in t])
    length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    n = int(min(5000, max(8, math.ceil(length / max(spacing, 1e-9)) + 1)))
    t = np.linspace(t0, t1, n)
    return np.array([(c.Value(x).X(), c.Value(x).Y(), c.Value(x).Z()) for x in t])


# ---------------------------------------------------------------- component: pairs
def _exact(sa, sb):
    d = BRepExtrema_DistShapeShape(sa, sb, 1e-7, Extrema_ExtFlag_MIN)
    if not d.IsDone() or d.NbSolution() == 0:
        return None
    return float(d.Value()), d


def _pair_nonadjacent(a: FS, b: FS, p: Params, ctr: dict) -> dict:
    ca, cb = a.pts, b.pts
    # box prefilter on the clouds, enlarged by the cover radii
    lo = np.maximum(ca.min(0), cb.min(0))
    hi = np.minimum(ca.max(0), cb.max(0))
    gap = float(np.linalg.norm(np.maximum(np.maximum(lo - hi, 0), 0)))
    gap_lb = gap - a.h_cov - b.h_cov
    if gap_lb >= p.clear_margin and (lo > hi).any():
        return {"status": CLEAR, "margin": gap_lb, "how": "box"}
    d_cloud, _ = a.tree.query(cb)
    ub = float(d_cloud.min())
    lb = ub - a.h_cov - b.h_cov
    if lb >= p.clear_margin:
        return {"status": CLEAR, "margin": lb, "how": "cloud"}
    ctr["exact"] += 1
    ex = _exact(a.face, b.face)
    if ex is None:
        return {"status": INCONCLUSIVE, "margin": None, "how": "extrema failed"}
    dist, d = ex
    dist = min(dist, ub)  # the sample cloud is an upper bound of the true minimum distance
    if dist <= p.touch:
        pa = d.PointOnShape1(1)
        return {
            "status": INTERSECTING,
            "margin": dist,
            "how": "exact distance",
            "witness": [pa.X(), pa.Y(), pa.Z()],
        }
    if dist >= p.clear_margin:
        return {"status": CLEAR, "margin": dist, "how": "exact"}
    return {"status": INCONCLUSIVE, "margin": dist, "how": "gap below clear margin"}


# -------------------------------------------------------------- component: adjacent
def _edge_samples_for(pair_edges, pair_vertices, key, spacing) -> tuple[np.ndarray, np.ndarray]:
    pts, tang = [], []
    for e in pair_edges.get(key, []):
        q = _edge_points(e, spacing)
        t = np.gradient(q, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-300
        pts.append(q)
        tang.append(t)
    if not pts:
        for v in pair_vertices.get(key, []):
            q = BRep_Tool.Pnt(v)
            pts.append(np.array([[q.X(), q.Y(), q.Z()]]))
            tang.append(np.array([[np.nan, np.nan, np.nan]]))
    return np.vstack(pts), np.vstack(tang)


def _foot(face, pnt):
    v = BRepBuilderAPI_MakeVertex(gp_Pnt(*[float(x) for x in pnt])).Vertex()
    d = BRepExtrema_DistShapeShape(v, face, 1e-7, Extrema_ExtFlag_MIN)
    if not d.IsDone() or d.NbSolution() == 0:
        return None
    q = d.PointOnShape2(1)
    return float(d.Value()), np.array([q.X(), q.Y(), q.Z()]), int(d.SupportTypeShape2(1))


def _face_normal_at(fs: FS, q: np.ndarray) -> np.ndarray:
    i = int(fs.tree.query(q)[1])
    return fs.nrm[i]


def _pair_adjacent(a: FS, b: FS, edge_pts, edge_tan, p: Params, ctr: dict) -> dict:
    rho = p.rho_h * max(a.h_cov, b.h_cov)
    et = cKDTree(edge_pts)
    status, margin, notes = CLEAR, math.inf, []
    sides = []
    wedge = _wedge_min(a, b, edge_pts, edge_tan, rho)
    q_min = 0.25 * math.sin(math.radians(min(max(wedge if wedge is not None else 90.0, 0.0), 90.0)))
    for s, o in ((a, b), (b, a)):
        r, _ = et.query(s.pts)
        far = r >= rho + s.h_cov
        sides.append((s, o, r, far))
        if not far.any():
            continue
        dcl, _ = o.tree.query(s.pts[far])
        far_idx = np.flatnonzero(far)
        order = np.argsort(dcl)
        lb = float(dcl.min()) - o.h_cov - s.h_cov
        margin = min(margin, lb)
        if lb >= p.clear_margin:
            continue
        # exact feet of the closest samples: crossing witness or exact separation
        sign = {}
        all_d: list = []
        k_ex = 0
        for oi in order[: min(len(order), 60)]:
            i = int(far_idx[oi])
            ctr["exact"] += 1
            k_ex += 1
            ft = _foot(o.face, s.pts[i])
            if ft is None:
                continue
            d, q, support = ft
            all_d.append((d, float(r[i])))
            if d <= p.touch:
                return {
                    "status": INTERSECTING,
                    "margin": d,
                    "how": "point of one face on the other",
                    "witness": s.pts[i].tolist(),
                }
            if support == TopAbs_FACE:
                n = _face_normal_at(o, q)
                sg = float(np.dot(s.pts[i] - q, n)) if np.isfinite(n).all() else 0.0
                sign[i] = (sg, d)
        # sign change between mesh-neighbours with interior feet: a crossing
        if sign:
            T = s.tri
            for ia, ib in ((0, 1), (1, 2), (2, 0)):
                u, v = T[:, ia], T[:, ib]
                for x, y in zip(u.tolist(), v.tolist(), strict=True):
                    if x in sign and y in sign and sign[x][0] * sign[y][0] < 0:
                        return {
                            "status": INTERSECTING,
                            "margin": 0.0,
                            "how": "side change across the adjacent face",
                            "witness": s.pts[x].tolist(),
                        }
        if all_d:
            ex_min = min(d for d, _ in all_d)
            ratio = min(d / max(rr, 1e-12) for d, rr in all_d)
            margin = min(margin, ex_min)
            # no side change among neighbouring exact feet, every closest far sample at least
            # the clear margin and a quarter of the wedge-expected distance from the other face
            if ex_min >= p.clear_margin and ratio >= q_min:
                continue
        status = INCONCLUSIVE
        notes.append("far samples closer than the clear margin")
    # wedge: observed opening angle of the two faces at the shared edge
    if wedge is not None and wedge < p.wedge_min_deg:
        status = INCONCLUSIVE if status == CLEAR else status
        notes.append(f"wedge {wedge:.2f} deg")
    if status == CLEAR and not math.isfinite(margin):
        margin = rho  # nothing farther than rho from the edge: the whole pair lies in the band
        notes.append("whole pair within the near-edge band")
        status = INCONCLUSIVE
    return {
        "status": status,
        "margin": margin if math.isfinite(margin) else None,
        "wedge_deg": wedge,
        "notes": notes,
    }


def _wedge_min(a: FS, b: FS, edge_pts, edge_tan, rho) -> float | None:
    """Smallest opening angle (deg) of the two faces at the shared edge, from the outward
    normals of the samples nearest to the edge: opening = 180 - angle(n_a, n_b), so tangent
    continuation gives 180, a right-angle edge 90 and a folded-back sliver 0."""
    step = max(1, len(edge_pts) // 80)
    q = edge_pts[::step]
    ia = a.tree.query(q)[1]
    ib = b.tree.query(q)[1]
    na, nb = a.nrm[ia], b.nrm[ib]
    ok = np.isfinite(na).all(axis=1) & np.isfinite(nb).all(axis=1)
    if not ok.any():
        return None
    ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", na[ok], nb[ok]), -1.0, 1.0)))
    return float((180.0 - ang).min())


# ------------------------------------------------------------------ component: faces
def _newton_witness(fs: FS, i: int, j: int, p: Params):
    ad = fs.ad
    u0, u1, v0, v1 = (
        ad.FirstUParameter(),
        ad.LastUParameter(),
        ad.FirstVParameter(),
        ad.LastVParameter(),
    )

    def res(x):
        a = ad.Value(float(x[0]), float(x[1]))
        b = ad.Value(float(x[2]), float(x[3]))
        return np.array([a.X() - b.X(), a.Y() - b.Y(), a.Z() - b.Z()])

    x0 = np.concatenate([fs.uv[i], fs.uv[j]])
    lo = np.array([u0, v0, u0, v0])
    hi = np.array([u1, v1, u1, v1])
    try:
        r = least_squares(
            res,
            np.clip(x0, lo, hi),
            bounds=(lo, hi),
            xtol=1e-12,
            ftol=1e-14,
            gtol=1e-14,
            max_nfev=80,
        )
    except Exception:  # noqa: BLE001
        return None
    return r.x, float(np.linalg.norm(r.fun))


def _face_self(fs: FS, p: Params, ctr: dict) -> dict:
    out: dict = {"face": fs.k, "analytic": fs.analytic_ok}
    if fs.analytic_ok:
        out.update(status=CLEAR, margin=None, how="analytic surface embedded by type")
        return out
    # local smoothness of the sampling (graph-like patches)
    T = fs.tri
    nrm = fs.nrm
    bad_normal = ~np.isfinite(nrm).all(axis=1)
    near_pole = np.zeros(len(fs.pts), dtype=bool)
    exact_pole = np.zeros(len(fs.pts), dtype=bool)
    if fs.poles is not None and len(fs.poles):
        dp = cKDTree(fs.poles).query(fs.pts)[0]
        near_pole = dp < 3.0 * fs.h_cov
        exact_pole = dp < 1e-7
    skip = bad_normal | near_pole
    cmin = 1.0
    for ia, ib in ((0, 1), (1, 2), (2, 0)):
        x, y = T[:, ia], T[:, ib]
        ok = ~(skip[x] | skip[y])
        if ok.any():
            cmin = min(cmin, float(np.einsum("ij,ij->i", nrm[x[ok]], nrm[y[ok]]).min()))
    angle = math.degrees(math.acos(max(-1.0, min(1.0, cmin))))
    out["max_normal_step_deg"] = angle
    out["singular_nodes"] = int((bad_normal & ~exact_pole).sum())
    if ctr.get("ref") and fs.ref_nrm is not None:
        both = ~(bad_normal | ~np.isfinite(fs.ref_nrm).all(axis=1))
        if both.any():
            cosr = np.einsum("ij,ij->i", nrm[both], fs.ref_nrm[both])
            out["ref_normal_dev_deg"] = math.degrees(math.acos(max(-1.0, float(cosr.min()))))
    radius = 2.2 * fs.h_cov + p.clear_margin
    far_d = math.inf
    far_pair = None
    far_list: list = []
    n_pairs = 0
    chunk = 2000
    for lo in range(0, len(fs.pts), chunk):
        hi = min(lo + chunk, len(fs.pts))
        lst = fs.tree.query_ball_point(fs.pts[lo:hi], radius)
        cnt = np.fromiter((len(x) for x in lst), dtype=int, count=len(lst))
        i_ = np.repeat(np.arange(lo, hi), cnt)
        j_ = np.concatenate([np.asarray(x, dtype=int) for x in lst]) if cnt.sum() else i_
        keep = (j_ > i_) & ~exact_pole[np.minimum(j_, len(fs.pts) - 1)]
        keep &= ~exact_pole[i_]
        i_, j_ = i_[keep], j_[keep]
        n_pairs += len(i_)
        if n_pairs > 60_000_000:
            out.update(status=INCONCLUSIVE, margin=None, how="too many sample pairs")
            return out
        if not len(i_):
            continue
        du = np.abs(fs.uv[i_, 0] - fs.uv[j_, 0])
        dv = np.abs(fs.uv[i_, 1] - fs.uv[j_, 1])
        if fs.period and fs.period[0]:
            du = np.minimum(du, fs.period[0] - du)
        if fs.period and fs.period[1]:
            dv = np.minimum(dv, fs.period[1] - dv)
        su = 0.5 * (fs.met[i_, 0] + fs.met[j_, 0])
        sv = 0.5 * (fs.met[i_, 1] + fs.met[j_, 1])
        uvd = np.hypot(du * su, dv * sv)
        d3 = np.linalg.norm(fs.pts[i_] - fs.pts[j_], axis=1)
        isfar = uvd > 2.0 * d3 + 2.0 * fs.h_cov
        if isfar.any():
            sel = np.flatnonzero(isfar)
            order = sel[np.argsort(d3[sel])[:6]]
            far_list += [(float(d3[k]), int(i_[k]), int(j_[k])) for k in order]
    far_list.sort()
    far_list = far_list[:6]
    if far_list:
        far_d, fi, fj = far_list[0]
        far_pair = (fi, fj)
    margin = (far_d if math.isfinite(far_d) else radius) - 2.0 * fs.h_cov
    out["margin"] = margin
    out["far_min_dist"] = far_d if math.isfinite(far_d) else None
    if far_pair is not None and far_d <= 2.0 * fs.h_cov + p.clear_margin:
        # candidate self-contact: verify by Newton on the surface
        for _d, i, j in far_list:
            nw = _newton_witness(fs, i, j, p)
            ctr["newton"] += 1
            if nw is None:
                continue
            x, r = nw
            if r <= p.touch:
                a = fs.ad.Value(float(x[0]), float(x[1]))
                pa = np.array([a.X(), a.Y(), a.Z()])
                dpar = np.abs(x[:2] - x[2:])
                if fs.period and fs.period[0]:
                    dpar[0] = min(dpar[0], fs.period[0] - dpar[0])
                if fs.period and fs.period[1]:
                    dpar[1] = min(dpar[1], fs.period[1] - dpar[1])
                sc = fs.met[int(fs.tree.query(pa)[1])]
                if math.hypot(dpar[0] * sc[0], dpar[1] * sc[1]) > 3.0 * fs.h_cov + 10 * p.touch:
                    out.update(
                        status=INTERSECTING,
                        how="two far-apart parameter points coincide",
                        witness=pa.tolist(),
                        margin=r,
                    )
                    return out
        out.update(status=INCONCLUSIVE, how="far sample pairs closer than twice the cover radius")
        return out
    if angle > p.smooth_deg:
        out.update(status=INCONCLUSIVE, how=f"normals change by {angle:.0f} deg between samples")
        return out
    if (bad_normal & ~near_pole).any():
        out.update(status=INCONCLUSIVE, how="singular parametrisation (zero normal) in the face")
        return out
    if margin < p.clear_margin:
        out.update(status=INCONCLUSIVE, how="far-pair margin below the clear margin")
        return out
    out.update(status=CLEAR, how="graph-like patches, far pairs separated")
    return out


# ----------------------------------------------------------------------------- driver
def _run_level(shape, p: Params, h_global: float, reference, rec: dict) -> dict:
    meshes = tessellate(shape, lin=h_global / 8.0, ang=0.35)
    samples = _make_samples(shape, meshes, p, h_global, reference if p.use_reference else None)
    fl, pair_edges, pair_vertices = _adjacency(shape)
    ctr = {"exact": 0, "newton": 0, "ref": p.use_reference}
    comp: dict = {"faces": [], "nonadjacent": [], "adjacent": []}
    witnesses = []
    reasons = []
    margins = []
    for fs in samples:
        r = _face_self(fs, p, ctr)
        comp["faces"].append(r)
    n = len(samples)
    for i in range(n):
        for j in range(i + 1, n):
            key = (i, j)
            if key in pair_edges or key in pair_vertices:
                spacing = 0.25 * min(samples[i].h_cov, samples[j].h_cov)
                ep, et = _edge_samples_for(pair_edges, pair_vertices, key, spacing)
                r = _pair_adjacent(samples[i], samples[j], ep, et, p, ctr)
                r["pair"] = (i + 1, j + 1)
                comp["adjacent"].append(r)
            else:
                r = _pair_nonadjacent(samples[i], samples[j], p, ctr)
                r["pair"] = (i + 1, j + 1)
                comp["nonadjacent"].append(r)
    allr = comp["faces"] + comp["nonadjacent"] + comp["adjacent"]
    for r in allr:
        if r["status"] == INTERSECTING:
            witnesses.append({k: r.get(k) for k in ("face", "pair", "how", "witness", "margin")})
        elif r["status"] == INCONCLUSIVE:
            reasons.append({k: r.get(k) for k in ("face", "pair", "how", "notes", "margin")})
        elif r.get("margin") is not None:
            margins.append(float(r["margin"]))
    if witnesses:
        verdict = INTERSECTING
    elif reasons:
        verdict = INCONCLUSIVE
    else:
        verdict = CLEAR
    rec.update(counters=ctr)
    return {
        "verdict": verdict,
        "margin_mm": (min(margins) if margins and verdict == CLEAR else None),
        "witnesses": witnesses[:5],
        "reasons": reasons[:8],
        "n_faces": n,
        "n_points": int(sum(len(s.pts) for s in samples)),
        "h_global": h_global,
        "max_normal_step_deg": max(
            [r.get("max_normal_step_deg", 0.0) for r in comp["faces"]] or [0.0]
        ),
        "ref_normal_dev_deg": max(
            [r.get("ref_normal_dev_deg", 0.0) for r in comp["faces"]] or [0.0]
        ),
        "components": comp,
    }


def check_shape(shape, params: Params | None = None, reference=None) -> dict:
    """Three-valued independent self-intersection check. ``reference`` (same face order) is only
    used when ``params.use_reference``."""
    p = params or Params()
    t0 = time.perf_counter()
    diag = bbox_diag(shape)
    rec: dict = {}
    res = None
    for level in range(p.refine_levels + 1):
        h = p.h_rel * diag / (2**level)
        try:
            res = _run_level(shape, p, h, reference, rec)
        except RuntimeError as exc:
            res = {
                "verdict": INCONCLUSIVE,
                "margin_mm": None,
                "witnesses": [],
                "reasons": [{"how": str(exc)}],
                "components": {},
            }
        res["level"] = level
        if res["verdict"] != INCONCLUSIVE:
            break
    res["seconds"] = time.perf_counter() - t0
    res["params"] = {k: getattr(p, k) for k in p.__dataclass_fields__}
    return res
