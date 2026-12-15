"""Constant-radius fillet test geometry (OpenCascade) and radius estimators for E5.

Estimators (inputs: fillet-face vertices, fitted or exact primaries, mesh orientation):
  maxball        per-vertex maximum ball of Kos (2000), filter 1/rho <= d1/d2 <= rho
  tangent_line   vertices on a tangent line (d_i ~ 0): R = d_other / (1 - cos t)   (plane-plane)
  eq6            Mesh2Brep Eq. 6 with the corrected convention alpha = t/2
  circle_axis    Pratt circle fit of vertices projected along n1 x n2 (plane-plane)
  cylinder_free  free orthogonal-distance cylinder fit to the fillet vertices
  meridian       Pratt circle fit in the (rho, z) half plane about the boss axis (plane-cylinder)
"""

from __future__ import annotations

import math

import numpy as np
import trimesh
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
)
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
)
from OCC.Core.gp import gp_Pnt, gp_Vec
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_REVERSED
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods
from rsbench.occ_utils import face_map, surface_type, tessellate
from scipy.optimize import least_squares

from . import fit as F
from . import geom as G

# ----------------------------------------------------------------------------- geometry -------


def _edges(shape):
    exp = TopExp_Explorer(shape, TopAbs_EDGE)
    while exp.More():
        yield topods.Edge(exp.Current())
        exp.Next()


def build_plane_plane(phi_deg: float, radius: float, side: float = 10.0, length: float = 20.0):
    """Prism over a polygon with interior angle phi at the origin, edge at O filleted."""
    phi = math.radians(phi_deg)
    a = (side, 0.0)
    p2 = (side * math.cos(phi), side * math.sin(phi))
    pts = [(0.0, 0.0), a]
    if phi > math.pi:
        mid = phi / 2
        pts.append((2.0 * side * math.cos(mid), 2.0 * side * math.sin(mid)))
    pts.append(p2)
    poly = BRepBuilderAPI_MakePolygon()
    for x, y in pts:
        poly.Add(gp_Pnt(x, y, 0.0))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    solid = BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, length)).Shape()
    target = None
    for e in _edges(solid):
        c = BRepAdaptor_Curve(e)
        p0, p1 = c.Value(c.FirstParameter()), c.Value(c.LastParameter())
        if all(abs(p.X()) < 1e-9 and abs(p.Y()) < 1e-9 for p in (p0, p1)):
            target = e
    mk = BRepFilletAPI_MakeFillet(solid)
    mk.Add(radius, target)
    mk.Build()
    return mk.Shape()


def build_boss(
    radius: float, boss_r: float = 10.0, plate: float = 40.0, h: float = 8.0, t: float = 5.0
):
    """Cylindrical boss on a plate, concave fillet (torus) of the given radius at the base."""
    box = BRepPrimAPI_MakeBox(gp_Pnt(-plate / 2, -plate / 2, 0), plate, plate, t).Shape()
    cyl = BRepPrimAPI_MakeCylinder(boss_r, h + t).Shape()
    fused = BRepAlgoAPI_Fuse(box, cyl).Shape()
    target = None
    for e in _edges(fused):
        c = BRepAdaptor_Curve(e)
        p = c.Value(0.5 * (c.FirstParameter() + c.LastParameter()))
        if abs(p.Z() - t) < 1e-6 and abs(math.hypot(p.X(), p.Y()) - boss_r) < 1e-6:
            target = e
            break
    mk = BRepFilletAPI_MakeFillet(fused)
    mk.Add(radius, target)
    mk.Build()
    return mk.Shape()


def _outward_plane(face):
    s = BRepAdaptor_Surface(topods.Face(face))
    pln = s.Plane()
    d = pln.Axis().Direction()
    n = np.array([d.X(), d.Y(), d.Z()])
    if face.Orientation() == TopAbs_REVERSED:
        n = -n
    loc = pln.Location()
    return n, np.array([loc.X(), loc.Y(), loc.Z()])


def tessellate_case(shape, ang: float, lin: float = 1.0):
    mesh = tessellate(shape, lin, ang)
    fm = face_map(shape)
    info = {"mesh": mesh, "faces": {}}
    for i in range(1, fm.Size() + 1):
        info["faces"][i] = surface_type(fm.FindKey(i))
    return info, fm


def face_vertices(mesh, face_id: int):
    tri = mesh.triangles[mesh.face_ids == face_id]
    idx = np.unique(tri)
    return idx, tri


def facets_across(vertices_f: np.ndarray, centre2d_fn) -> int:
    ang = np.round(centre2d_fn(vertices_f), 5)
    return len(np.unique(ang)) - 1


# ------------------------------------------------------------------------- estimators --------
def plane_from_points(p: np.ndarray):
    c = p.mean(axis=0)
    n = np.linalg.svd(p - c, full_matrices=False)[2][-1]
    return n, float(n @ c)


def maxball_planes(b, u1, e1, u2, e2, ratio: float):
    """Maximum ball for two planes. u_i unit ball-side normals, e_i offsets: d_i = u_i.b - e_i."""
    d1 = b @ u1 - e1
    d2 = b @ u2 - e2
    g = float(u1 @ u2)
    qa = (1 - g) ** 2
    qb = -2 * (1 - g) * (d1 + d2)
    qc = d1**2 + d2**2 - 2 * g * d1 * d2
    disc = np.maximum(qb**2 - 4 * qa * qc, 0.0)
    r = (-qb + np.sqrt(disc)) / (2 * qa)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = d1 / d2
    keep = (d1 > 0) & (d2 > 0) & (q >= 1.0 / ratio) & (q <= ratio)
    return r, keep, d1, d2


def estimate_plane_plane(case: dict, fitted: bool, ratio: float, tangent_tol: float):
    """All estimators for a plane-plane fillet. ``case`` comes from ``extract_plane_plane``."""
    out = {}
    pl = case["planes_fit"] if fitted else case["planes_exact"]
    (n1, d1o), (n2, d2o) = pl  # unit normals oriented outward from the material, offsets
    vf = case["fillet_v"]
    # convexity from the mesh
    t = np.cross(n1, n2)
    t /= np.linalg.norm(t)
    a_mat = np.array([n1, n2, t])
    e0 = np.linalg.solve(a_mat, np.array([d1o, d2o, t @ vf.mean(axis=0)]))
    convex = float((e0 - vf.mean(axis=0)) @ case["fillet_normal"]) > 0
    s = -1.0 if convex else 1.0
    u1, u2 = s * n1, s * n2
    e1, e2 = s * d1o, s * d2o
    cos_turn = float(np.clip(n1 @ n2, -1, 1))
    turn = math.acos(cos_turn)
    out["convex_detected"] = convex
    out["turn_deg"] = math.degrees(turn)
    r, keep, dd1, dd2 = maxball_planes(vf, u1, e1, u2, e2, ratio)
    out["maxball_n_admissible"] = int(keep.sum())
    out["maxball"] = float(np.median(r[keep])) if keep.any() else None
    r_all, _, _, _ = maxball_planes(vf, u1, e1, u2, e2, 1e12)
    out["maxball_unfiltered"] = float(np.median(r_all)) if len(r_all) else None
    # tangent-contact vertices: on one primary, distance to the other gives R (1 - cos t) = d
    g = float(u1 @ u2)
    est = []
    for da, db in ((dd1, dd2), (dd2, dd1)):
        on = np.abs(da) <= tangent_tol
        if on.any():
            est.extend((db[on] / (1 - g)).tolist())
    out["tangent_line"] = float(np.median(est)) if est else None
    # Eq. 6 with alpha = t/2 (corrected convention), mean distance from the sharp edge to mesh
    ts = vf @ t
    ee = np.linspace(ts.min(), ts.max(), 25)
    pts = e0[None, :] + (ee - (e0 @ t))[:, None] * t[None, :]
    cp = trimesh.proximity.closest_point(case["local_mesh"], pts)
    eps = float(np.mean(cp[1]))
    al = turn / 2
    out["eq6"] = eps * math.cos(al) / (1 - math.cos(al)) if al > 1e-9 else None
    # circle fit along n1 x n2
    e1v = np.cross(t, [1.0, 0, 0] if abs(t[0]) < 0.9 else [0, 1.0, 0])
    e1v /= np.linalg.norm(e1v)
    e2v = np.cross(t, e1v)
    uv = np.c_[vf @ e1v, vf @ e2v]
    uniq = np.unique(np.round(uv, 9), axis=0)
    r_c = F.pratt(uv) if len(uniq) >= 3 else None
    out["circle_axis"] = r_c[1] if r_c is not None else None
    out["n_distinct_section_points"] = int(len(uniq))
    return out


def estimate_free_cylinder(case: dict):
    vf = case["fillet_v"]
    nrm = case["fillet_vertex_normals"]
    try:
        f = F.fit_surface("cylinder", "odf", vf, nrm)
        return f.geom["R"] if f.geom is not None and np.isfinite(f.geom["R"]) else None
    except ValueError, np.linalg.LinAlgError, FloatingPointError:
        return None


# ----------------------------------------------------------------------------- boss ----------
def maxball_plane_cylinder(vf, bn, plane_u, plane_e, cyl, ratio: float):
    """Maximum ball per vertex for a plane and a cylinder primary (ball outside both)."""
    p0, a, rb = cyl["p0"], cyl["a"], cyl["R"]
    rs, d1s, d2s = [], [], []
    for b, nb in zip(vf, bn, strict=True):

        def d_plane(c):
            return c @ plane_u - plane_e

        def d_cyl(c):
            q = c - p0
            return float(np.linalg.norm(q - (q @ a) * a) - rb)

        def v_cyl(c):
            q = c - p0
            r = q - (q @ a) * a
            return r / max(np.linalg.norm(r), 1e-12)

        def fun(y, b=b):
            c, rr = y[:3], y[3]
            det = np.linalg.det(np.array([plane_u, v_cyl(c), (c - b) / max(rr, 1e-9)]))
            return np.array([d_plane(c) - rr, d_cyl(c) - rr, np.linalg.norm(c - b) - rr, det])

        sols = []
        for r0 in (0.5, 1.0, 2.0, 5.0):
            y0 = np.r_[b + r0 * nb, r0]
            try:
                res = least_squares(fun, y0, method="lm", xtol=1e-14, ftol=1e-14, gtol=1e-14)
            except ValueError:
                continue
            if res.x[3] > 1e-6 and np.max(np.abs(res.fun)) < 1e-7:
                sols.append(res.x[3])
        if sols:
            rs.append(max(sols))
            d1s.append(d_plane(b))
            d2s.append(d_cyl(b))
        else:
            rs.append(np.nan)
            d1s.append(d_plane(b))
            d2s.append(d_cyl(b))
    rs, d1s, d2s = map(np.array, (rs, d1s, d2s))
    with np.errstate(divide="ignore", invalid="ignore"):
        q = d1s / d2s
    keep = np.isfinite(rs) & (d1s > 0) & (d2s > 0) & (q >= 1 / ratio) & (q <= ratio)
    return rs, keep


def estimate_boss(case: dict, fitted: bool, ratio: float):
    out = {}
    plane_n, plane_d = case["plane_fit"] if fitted else case["plane_exact"]
    cyl = case["cyl_fit"] if fitted else case["cyl_exact"]
    vf = case["fillet_v"]
    bn = case["fillet_vertex_normals"]
    # ball side = outward side of both primaries (concave fillet)
    u = plane_n
    e = plane_d
    rs, keep = maxball_plane_cylinder(vf, bn, u, e, cyl, ratio)
    out["maxball_n_admissible"] = int(keep.sum())
    out["maxball"] = float(np.median(rs[keep])) if keep.any() else None
    q = vf - cyl["p0"]
    z = q @ cyl["a"]
    rho = np.linalg.norm(q - z[:, None] * cyl["a"], axis=1)
    uv = np.c_[rho, z]
    uniq = np.unique(np.round(uv, 9), axis=0)
    r_c = F.pratt(uv) if len(uniq) >= 3 else None
    out["meridian"] = r_c[1] if r_c is not None else None
    out["n_distinct_section_points"] = int(len(uniq))
    return out


# ------------------------------------------------------------------ exact sampling + cases ----
def _uv_bounds(face):
    from OCC.Core.BRepTools import breptools

    return breptools.UVBounds(face)


def sample_fillet_face(face, kind: str, n_across: int, n_ring: int = 24):
    """Exact vertices of the fillet face at uniform parameters; ``n_across`` facets across.

    The kernel tessellator never produced fewer than 3 facets across (checked), so the 1-2 facet
    cases are generated from the exact surface evaluation, which is what a coarse exporter gives.
    """
    f = topods.Face(face)
    u0, u1, v0, v1 = _uv_bounds(f)
    surf = BRepAdaptor_Surface(f)
    if kind == "cylinder":  # across = u, along = v (two end rings)
        us = np.linspace(u0, u1, n_across + 1)
        vs = np.array([v0, v1])
        periodic = False
    else:  # torus: across = v (minor), ring = u (major)
        vs = np.linspace(v0, v1, n_across + 1)
        full = abs((u1 - u0) - 2 * math.pi) < 1e-9
        us = np.linspace(u0, u1, n_ring + 1)[:-1] if full else np.linspace(u0, u1, n_ring + 1)
        periodic = full
    pts = np.zeros((len(us), len(vs), 3))
    nrm = np.zeros_like(pts)
    for i, u in enumerate(us):
        for j, v in enumerate(vs):
            p = surf.Value(u, v)
            pts[i, j] = (p.X(), p.Y(), p.Z())
            pu, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
            surf.D1(u, v, pu, du, dv)
            nn = np.cross([du.X(), du.Y(), du.Z()], [dv.X(), dv.Y(), dv.Z()])
            nn = nn / np.linalg.norm(nn)
            nrm[i, j] = -nn if f.Orientation() == TopAbs_REVERSED else nn
    ni, nj = len(us), len(vs)
    idx = np.arange(ni * nj).reshape(ni, nj)
    tris = []
    rng_i = range(ni) if periodic else range(ni - 1)
    for i in rng_i:
        i2 = (i + 1) % ni
        for j in range(nj - 1):
            a, b, c, d = idx[i, j], idx[i2, j], idx[i2, j + 1], idx[i, j + 1]
            tris.append((a, b, c))
            tris.append((a, c, d))
    tris = np.array(tris)
    v = pts.reshape(-1, 3)
    tn = np.cross(v[tris[:, 1]] - v[tris[:, 0]], v[tris[:, 2]] - v[tris[:, 0]])
    if np.sum(tn * nrm.reshape(-1, 3)[tris[:, 0]]) < 0:
        tris = tris[:, [0, 2, 1]]
    return v, tris


def _plane_info(face):
    n, loc = _outward_plane(face)
    return n, float(n @ loc)


def _tess_face(mesh, fid):
    tri = mesh.triangles[mesh.face_ids == fid]
    idx = np.unique(tri)
    remap = {int(k): i for i, k in enumerate(idx)}
    return mesh.vertices[idx], np.vectorize(remap.get)(tri)


def make_case_plane_plane(
    phi: float, radius: float, n_across: int | None, ang: float | None = None
):
    """Raw case. ``n_across`` given -> exact sampling; else the kernel tessellation with ``ang``."""
    shape = build_plane_plane(phi, radius)
    fm = face_map(shape)
    types = {i: surface_type(fm.FindKey(i)) for i in range(1, fm.Size() + 1)}
    fid = next(i for i, t in types.items() if t == "cylinder")
    mesh = tessellate(shape, 1.0, 0.5 if ang is None else ang)
    prim = []
    for i, t in types.items():
        if t != "plane":
            continue
        n, d = _plane_info(fm.FindKey(i))
        if abs(n[2]) < 1e-9 and abs(d) < 1e-9:  # contains the origin edge
            prim.append((i, n, d))
    assert len(prim) == 2, prim
    if n_across is not None:
        fv, ftri = sample_fillet_face(fm.FindKey(fid), "cylinder", n_across)
        realised = n_across
    else:
        fv, ftri = _tess_face(mesh, fid)
        cyl = BRepAdaptor_Surface(topods.Face(fm.FindKey(fid))).Cylinder()
        loc, ax = cyl.Location(), cyl.Axis().Direction()
        c0 = np.array([loc.X(), loc.Y(), loc.Z()])
        q = fv - c0
        q = q - np.outer(q @ np.array([ax.X(), ax.Y(), ax.Z()]), np.array([ax.X(), ax.Y(), ax.Z()]))
        ang_u = np.arctan2(q[:, 1], q[:, 0])
        realised = len(np.unique(np.round(ang_u, 5))) - 1
    prims = []
    for i, n, d in prim:
        pv, ptri = _tess_face(mesh, i)
        prims.append({"v": pv, "tri": ptri, "n": n, "d": d})
    return {
        "kind": "plane_plane",
        "phi": phi,
        "R": radius,
        "n_across": realised,
        "fillet": {"v": fv, "tri": ftri},
        "prims": prims,
    }


def make_case_boss(radius: float, n_across: int, boss_r: float = 10.0, t: float = 5.0):
    shape = build_boss(radius, boss_r=boss_r, t=t)
    fm = face_map(shape)
    types = {i: surface_type(fm.FindKey(i)) for i in range(1, fm.Size() + 1)}
    fid = next(i for i, ty in types.items() if ty == "torus")
    mesh = tessellate(shape, 0.5, 0.3)
    fv, ftri = sample_fillet_face(fm.FindKey(fid), "torus", n_across)
    prims = []
    for i, ty in types.items():
        if ty == "plane":
            n, d = _plane_info(fm.FindKey(i))
            if abs(n[2] - 1) < 1e-9 and abs(d - t) < 1e-9:
                pv, ptri = _tess_face(mesh, i)
                prims.append({"v": pv, "tri": ptri, "n": n, "d": d, "type": "plane"})
        if ty == "cylinder":
            s = BRepAdaptor_Surface(topods.Face(fm.FindKey(i))).Cylinder()
            if abs(s.Radius() - boss_r) < 1e-9:
                pv, ptri = _tess_face(mesh, i)
                loc = s.Location()
                prims.append(
                    {
                        "v": pv,
                        "tri": ptri,
                        "type": "cylinder",
                        "p0": np.array([loc.X(), loc.Y(), loc.Z()]),
                        "a": np.array([0.0, 0.0, 1.0]),
                        "R": boss_r,
                    }
                )
    assert len(prims) == 2
    return {
        "kind": "boss",
        "R": radius,
        "n_across": n_across,
        "fillet": {"v": fv, "tri": ftri},
        "prims": prims,
    }


def perturb(case: dict, rng: np.random.Generator, sigma: float, float32: bool) -> dict:
    """Copy with vertex noise / float32 rounding applied consistently to shared vertices."""
    pieces = [case["fillet"]] + case["prims"]
    allv = np.concatenate([p["v"] for p in pieces])
    uniq, inv = np.unique(np.round(allv, 7), axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    noise = rng.standard_normal(uniq.shape) * sigma
    pv = allv + noise[inv]
    if float32:
        pv = pv.astype(np.float32).astype(np.float64)
    out = dict(case)
    k = 0
    new = []
    for p in pieces:
        n = len(p["v"])
        q = dict(p)
        q["v"] = pv[k : k + n]
        k += n
        new.append(q)
    out["fillet"], out["prims"] = new[0], new[1:]
    return out


def prepare_estimation(case: dict) -> dict:
    """Fit the primaries from the (perturbed) vertices and assemble the estimator input."""
    fv, ftri = case["fillet"]["v"], case["fillet"]["tri"]
    tn = np.cross(fv[ftri[:, 1]] - fv[ftri[:, 0]], fv[ftri[:, 2]] - fv[ftri[:, 0]])
    fnorm = tn.sum(axis=0)
    fnorm = fnorm / np.linalg.norm(fnorm)
    vn = G.vertex_normals(fv, ftri)
    pieces = [case["fillet"]] + case["prims"]
    allv = np.concatenate([p["v"] for p in pieces])
    off = 0
    alltri = []
    for p in pieces:
        alltri.append(p["tri"] + off)
        off += len(p["v"])
    local_mesh = trimesh.Trimesh(allv, np.concatenate(alltri), process=False)
    out = {
        "fillet_v": fv,
        "fillet_tri": ftri,
        "fillet_normal": fnorm,
        "fillet_vertex_normals": vn,
        "local_mesh": local_mesh,
    }
    if case["kind"] == "plane_plane":
        fitted, exact = [], []
        for p in case["prims"]:
            n, d = plane_from_points(p["v"])
            ptn = np.cross(
                p["v"][p["tri"][:, 1]] - p["v"][p["tri"][:, 0]],
                p["v"][p["tri"][:, 2]] - p["v"][p["tri"][:, 0]],
            ).sum(axis=0)
            if n @ ptn < 0:
                n, d = -n, -d
            fitted.append((n, d))
            exact.append((p["n"], p["d"]))
        out["planes_fit"], out["planes_exact"] = tuple(fitted), tuple(exact)
    else:
        pl = next(p for p in case["prims"] if p["type"] == "plane")
        cy = next(p for p in case["prims"] if p["type"] == "cylinder")
        n, d = plane_from_points(pl["v"])
        if n[2] < 0:
            n, d = -n, -d
        out["plane_fit"], out["plane_exact"] = (n, d), (pl["n"], pl["d"])
        ncy = G.vertex_normals(cy["v"], cy["tri"])
        f = F.fit_surface("cylinder", "odf", cy["v"], ncy)
        out["cyl_fit"] = f.geom
        out["cyl_exact"] = {"p0": cy["p0"], "a": cy["a"], "R": cy["R"]}
    return out
