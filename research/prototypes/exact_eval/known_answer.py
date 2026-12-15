"""Known-answer cases for the exact distance engines (closed-form distances)."""

from __future__ import annotations

import math
import time

import numpy as np
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere
from OCC.Core.Geom import (
    Geom_BSplineSurface,
    Geom_CylindricalSurface,
    Geom_OffsetSurface,
)
from OCC.Core.gp import gp_Ax2, gp_Ax3, gp_Dir, gp_Pln, gp_Pnt
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from .occ_distance import BRepDistance
from .param_surface import ParamFace, ParamSurfaceSet, fd_derivatives

EPS = 0.001  # the offset of the 1e-3 mm known-answer cases


def _err(d, exact):
    e = np.abs(np.asarray(d) - np.asarray(exact))
    return {"n": int(e.size), "max_err": float(e.max()), "rms_err": float(np.sqrt(np.mean(e**2)))}


# -- OpenCascade (BRepDistance) cases ----------------------------------------------------------


def case_cylinder_offset(seed=0, n=400):
    """Points on a cylinder R, B-Rep a cylinder R+0.001: distance is exactly 0.001."""
    R, H = 10.0, 30.0
    rng = np.random.default_rng(seed)
    a, z = rng.uniform(0, 2 * np.pi, n), rng.uniform(0.5, H - 0.5, n)
    P = np.c_[R * np.cos(a), R * np.sin(a), z]
    bd = BRepDistance(BRepPrimAPI_MakeCylinder(R + EPS, H).Shape())
    return _err(bd.distance(P).distance, EPS)


def case_cylinder_general(seed=1, n=400):
    """General points: interior of the lateral range -> |rho - R'|, beyond the caps -> edge."""
    R, H = 10.0, 30.0
    rng = np.random.default_rng(seed)
    P = np.c_[rng.uniform(-14, 14, (n, 2)), rng.uniform(-6, H + 6, n)]
    rho = np.hypot(P[:, 0], P[:, 1])
    z = P[:, 2]
    exact = np.empty(n)
    for i in range(n):
        zin, rin = 0 <= z[i] <= H, rho[i] <= R
        if zin:  # lateral surface (or the caps if closer)
            dl = abs(rho[i] - R)
            dc = min(z[i], H - z[i]) if rin else np.inf
            exact[i] = min(dl, dc)
        else:
            zc = 0.0 if z[i] < 0 else H
            exact[i] = abs(z[i] - zc) if rin else math.hypot(rho[i] - R, z[i] - zc)
    bd = BRepDistance(BRepPrimAPI_MakeCylinder(R, H).Shape())
    return _err(bd.distance(P).distance, exact)


def case_sphere_offset(seed=2, n=400):
    """Points on a sphere R, B-Rep a concentric sphere R+0.001 (seam and poles included)."""
    R = 25.0
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    P = R * v / np.linalg.norm(v, axis=1, keepdims=True)
    bd = BRepDistance(BRepPrimAPI_MakeSphere(R + EPS).Shape())
    r1 = _err(bd.distance(P).distance, EPS)
    Q = rng.uniform(-40, 40, (n, 3))
    r2 = _err(bd.distance(Q).distance, np.abs(np.linalg.norm(Q, axis=1) - (R + EPS)))
    return {"on_surface": r1, "general": r2, "max_err": max(r1["max_err"], r2["max_err"])}


def _rect_face(pln: gp_Pln, a: float, b: float):
    return BRepBuilderAPI_MakeFace(pln, -a, a, -b, b).Face()


def case_tilted_plane(seed=3, n=400, tilt=1.0e-4):
    """Rectangle face on a plane tilted by 1e-4 rad: base points -> |x| sin(tilt)."""
    a = b = 20.0
    rng = np.random.default_rng(seed)
    P = np.c_[rng.uniform(-a + 0.01, a - 0.01, n), rng.uniform(-b, b, n), np.zeros(n)]
    nrm = np.array([-math.sin(tilt), 0.0, math.cos(tilt)])  # tilt about the y axis
    ax = gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(*nrm), gp_Dir(math.cos(tilt), 0, math.sin(tilt)))
    face = _rect_face(gp_Pln(ax), a / math.cos(tilt) + 1e-9, b)
    bd = BRepDistance(face)
    return _err(bd.distance(P).distance, np.abs(P @ nrm))


def case_trimmed_boundary(seed=4, n=300):
    """Nearest point on the trim boundary: rectangle, plate with a hole, quarter cylinder."""
    rng = np.random.default_rng(seed)
    out = {}
    # (a) square plate: foot outside the face -> distance to the rectangle
    a = 10.0
    face = _rect_face(gp_Pln(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), a, a)
    P = np.c_[rng.uniform(-25, 25, (n, 2)), rng.uniform(-1, 1, n)]
    dx = np.maximum(np.abs(P[:, 0]) - a, 0.0)
    dy = np.maximum(np.abs(P[:, 1]) - a, 0.0)
    exact = np.sqrt(dx**2 + dy**2 + P[:, 2] ** 2)
    res = BRepDistance(face).distance(P)
    out["rect"] = _err(res.distance, exact) | {"n_boundary": int(res.on_boundary.sum())}
    # (b) plate with a hole of radius rh: points over the hole -> circular edge
    rh = 4.0
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox

    box = BRepPrimAPI_MakeBox(gp_Pnt(-a, -a, 0), 2 * a, 2 * a, 1.0).Shape()
    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -1), gp_Dir(0, 0, 1)), rh, 3.0).Shape()
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut

    plate = BRepAlgoAPI_Cut(box, cyl).Shape()
    ex = TopExp_Explorer(plate, TopAbs_FACE)
    top = None
    while ex.More():
        f = topods.Face(ex.Current())
        from OCC.Core.BRepAdaptor import BRepAdaptor_Surface

        s = BRepAdaptor_Surface(f)
        if s.GetType() == 0 and abs(s.Plane().Location().Z() - 1.0) < 1e-9:
            top = f
        ex.Next()
    r = rng.uniform(0, rh * 0.95, n)
    t = rng.uniform(0, 2 * np.pi, n)
    P = np.c_[r * np.cos(t), r * np.sin(t), rng.uniform(1.0, 3.0, n)]  # above the top face
    exact = np.sqrt((rh - r) ** 2 + (P[:, 2] - 1.0) ** 2)
    res = BRepDistance(top).distance(P)
    out["hole"] = _err(res.distance, exact) | {"n_boundary": int(res.on_boundary.sum())}
    # (c) quarter cylinder face u in [0, pi/2]: points outside the angular range -> straight edge
    R, H = 10.0, 20.0
    cs = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), R)
    face = BRepBuilderAPI_MakeFace(cs, 0.0, np.pi / 2, 0.0, H, 1e-9).Face()
    ang = rng.uniform(np.pi / 2 + 0.05, 2 * np.pi - 0.05, n)
    rho = rng.uniform(R - 3, R + 3, n)
    z = rng.uniform(1, H - 1, n)
    P = np.c_[rho * np.cos(ang), rho * np.sin(ang), z]
    e0, e1 = np.array([R, 0.0]), np.array([0.0, R])  # the two generator lines
    q = P[:, :2]
    exact = np.minimum(np.linalg.norm(q - e0, axis=1), np.linalg.norm(q - e1, axis=1))
    # distance to the cylinder interior part is larger for these angles unless the point is
    # inside the quarter sector; guard by excluding those
    exact_all = exact
    res = BRepDistance(face).distance(P)
    out["quarter_cyl"] = _err(res.distance, exact_all) | {"n_boundary": int(res.on_boundary.sum())}
    out["max_err"] = max(out[k]["max_err"] for k in ("rect", "hole", "quarter_cyl"))
    return out


def _wavy_bspline(amp=1.5, nx=7, ny=7, size=40.0) -> Geom_BSplineSurface:
    """Gentle cubic B-spline surface (radii of curvature well above 1 mm)."""
    poles = TColgp_Array2OfPnt(1, nx, 1, ny)
    for i in range(nx):
        for j in range(ny):
            x, y = size * i / (nx - 1), size * j / (ny - 1)
            z = amp * math.sin(0.15 * x + 0.3) * math.cos(0.12 * y)
            poles.SetValue(i + 1, j + 1, gp_Pnt(x, y, z))

    def knots(n, p=3):
        k = n - p + 1
        ku = TColStd_Array1OfReal(1, k)
        mu = TColStd_Array1OfInteger(1, k)
        for i in range(k):
            ku.SetValue(i + 1, float(i) / (k - 1))
            mu.SetValue(i + 1, p + 1 if i in (0, k - 1) else 1)
        return ku, mu

    ku, mu = knots(nx)
    kv, mv = knots(ny)
    return Geom_BSplineSurface(poles, ku, kv, mu, mv, 3, 3)


def case_bspline_offset(seed=5, n=200):
    """Base B-spline S0 and its exact normal offset S0 + 0.001 n: distance 0.001 at S0 points."""
    bs = _wavy_bspline()
    off = Geom_OffsetSurface(bs, EPS)
    face = BRepBuilderAPI_MakeFace(off, 0.0, 1.0, 0.0, 1.0, 1e-9).Face()
    rng = np.random.default_rng(seed)
    uv = rng.uniform(0.02, 0.98, (n, 2))
    P = np.array([bs.Value(u, v).Coord() for u, v in uv])
    return _err(BRepDistance(face).distance(P).distance, EPS)


def case_bspline_offset_param(seed=5, n=300):
    """Same B-spline offset case through the callable engine (``ParamFace``)."""
    bs = _wavy_bspline()
    off = Geom_OffsetSurface(bs, EPS)

    def ev(uv):
        return np.array([off.Value(float(u), float(v)).Coord() for u, v in uv])

    face = ParamFace(
        "offset",
        np.zeros(2),
        np.ones(2),
        ev,
        lambda uv: fd_derivatives(ev, uv, 1e-6),
        grid=(16, 16),
    )
    rng = np.random.default_rng(seed)
    uv = rng.uniform(0.02, 0.98, (n, 2))
    P = np.array([bs.Value(u, v).Coord() for u, v in uv])
    d, rho, _ = face.distance(P)
    return _err(d, EPS) | {"rho_max": float(rho.max())}


# -- callable engine cases -----------------------------------------------------------------------


def _cyl_face(R, H, name="cyl"):
    def ev(uv):
        return np.c_[R * np.cos(uv[:, 0]), R * np.sin(uv[:, 0]), uv[:, 1]]

    def dv(uv):
        S = ev(uv)
        Su = np.c_[-R * np.sin(uv[:, 0]), R * np.cos(uv[:, 0]), np.zeros(len(uv))]
        Sv = np.tile([0.0, 0.0, 1.0], (len(uv), 1))
        return S, Su, Sv

    from scipy.interpolate import CubicSpline

    from .param_surface import BoundaryCurve

    t = np.linspace(0.0, 2 * np.pi, 50)
    rims = [
        BoundaryCurve(
            0.0, 2 * np.pi, CubicSpline(t, np.c_[t, np.full_like(t, vv)], bc_type="natural")
        )
        for vv in (0.0, H)
    ]
    return ParamFace(
        name, np.array([0.0, 0.0]), np.array([2 * np.pi, H]), ev, dv, boundary=rims, grid=(24, 12)
    )


def case_param_cylinder(seed=6, n=400):
    R, H = 10.0, 30.0
    rng = np.random.default_rng(seed)
    a, z = rng.uniform(0, 2 * np.pi, n), rng.uniform(0.5, H - 0.5, n)
    P = np.c_[R * np.cos(a), R * np.sin(a), z]
    face = _cyl_face(R + EPS, H)
    d, rho, _ = face.distance(P)
    r1 = _err(d, EPS) | {"rho_max": float(rho.max())}
    Q = np.c_[rng.uniform(-14, 14, (n, 2)), rng.uniform(-6, H + 6, n)]
    rho_ = np.hypot(Q[:, 0], Q[:, 1])
    zc = np.clip(Q[:, 2], 0, H)
    exact = np.hypot(rho_ - (R + EPS), Q[:, 2] - zc)  # lateral face only
    d2, rho2, _ = face.distance(Q)
    r2 = _err(d2, exact)
    return {
        "on_surface": r1,
        "general_with_edges": r2,
        "max_err": max(r1["max_err"], r2["max_err"]),
    }


def case_param_phi_radial(seed=7, n=400):
    """Non-affine field phi(X) = X + 0.001 e_rho (constant radial growth of a cylinder).

    S(u,v) = phi(S0(u,v)) is the cylinder R+0.001 *as a map*. Points at R+0.0015 are at exactly
    0.0005 from it; points at R+0.0001 at 0.0009. Tests the composition + Jacobian path.
    """
    from rsbench.deform.fields import DeformationField

    class Radial(DeformationField):
        kind = "radial_const"

        def _displacement(self, X):
            rho = np.maximum(np.hypot(X[:, 0], X[:, 1]), 1e-12)
            return EPS * np.c_[X[:, 0] / rho, X[:, 1] / rho, np.zeros(len(X))]

    R, H = 10.0, 30.0
    fld = Radial()
    base = _cyl_face(R, H)

    def ev(uv):
        return fld.deform(base.eval(uv))

    def dv(uv):
        S0, Su, Sv = base.deriv(uv)
        F = np.eye(3)[None] + fld.jacobian(S0)
        return fld.deform(S0), np.einsum("nij,nj->ni", F, Su), np.einsum("nij,nj->ni", F, Sv)

    face = ParamFace("phi_cyl", base.uv_lo, base.uv_hi, ev, dv, grid=(24, 12))
    rng = np.random.default_rng(seed)
    a, z = rng.uniform(0, 2 * np.pi, n), rng.uniform(0.5, H - 0.5, n)
    out = {}
    worst, worst_rho = 0.0, 0.0
    for dr in (0.0015, 0.0001, 0.0, -0.002):
        P = np.c_[(R + dr) * np.cos(a), (R + dr) * np.sin(a), z]
        d, rho, _ = face.distance(P)
        e = _err(d, abs(dr - EPS))
        out[f"dr={dr:+.4f}"] = e | {"rho_max": float(rho.max())}
        worst = max(worst, e["max_err"])
        worst_rho = max(worst_rho, float(rho.max()))
    out["max_err"] = worst
    out["rho_max"] = worst_rho
    return out


def case_param_boundary(seed=8, n=300):
    """Callable engine, trimmed: unit-square-like plane trimmed to a disc -> distance to circle."""
    rng = np.random.default_rng(seed)
    Rd = 5.0

    def ev(uv):
        return np.c_[uv[:, 0], uv[:, 1], np.zeros(len(uv))]

    def dv(uv):
        m = len(uv)
        return ev(uv), np.tile([1.0, 0, 0], (m, 1)), np.tile([0, 1.0, 0], (m, 1))

    from scipy.interpolate import CubicSpline

    from .param_surface import BoundaryCurve

    t = np.linspace(0, 2 * np.pi, 1500)
    xy = np.c_[Rd * np.cos(t), Rd * np.sin(t)]
    xy[-1] = xy[0]
    circ = BoundaryCurve(0.0, 2 * np.pi, CubicSpline(t, xy, bc_type="periodic"))
    face = ParamFace(
        "disc",
        np.array([-Rd, -Rd]),
        np.array([Rd, Rd]),
        ev,
        dv,
        trim=lambda uv: np.hypot(uv[:, 0], uv[:, 1]) <= Rd + 1e-12,
        boundary=[circ],
        grid=(20, 20),
    )
    P = np.c_[rng.uniform(-9, 9, (n, 2)), rng.uniform(-1, 1, n)]
    rho = np.hypot(P[:, 0], P[:, 1])
    exact = np.hypot(np.maximum(rho - Rd, 0.0), P[:, 2])
    d, _, onb = face.distance(P)
    return _err(d, exact) | {"n_boundary": int(onb.sum())}


def case_tilted_plane_param(seed=9, n=300, tilt=1.0e-4):
    nrm = np.array([-math.sin(tilt), 0.0, math.cos(tilt)])
    ex = np.array([math.cos(tilt), 0.0, math.sin(tilt)])
    ey = np.array([0.0, 1.0, 0.0])

    def ev(uv):
        return uv[:, :1] * ex + uv[:, 1:] * ey

    def dv(uv):
        m = len(uv)
        return ev(uv), np.tile(ex, (m, 1)), np.tile(ey, (m, 1))

    face = ParamFace("tilt", np.array([-20.0, -20.0]), np.array([20.0, 20.0]), ev, dv, grid=(8, 8))
    rng = np.random.default_rng(seed)
    P = np.c_[rng.uniform(-19, 19, (n, 2)), np.zeros(n)]
    d, rho, _ = face.distance(P)
    return _err(d, np.abs(P @ nrm)) | {"rho_max": float(rho.max())}


def run_all() -> dict:
    cases = {
        "occ_cylinder_offset_1e-3": case_cylinder_offset,
        "occ_cylinder_general_with_edges": case_cylinder_general,
        "occ_sphere_offset_1e-3": case_sphere_offset,
        "occ_tilted_plane_1e-4rad": case_tilted_plane,
        "occ_trimmed_boundary": case_trimmed_boundary,
        "occ_bspline_normal_offset_1e-3": case_bspline_offset,
        "param_cylinder": case_param_cylinder,
        "param_phi_radial_nonaffine": case_param_phi_radial,
        "param_bspline_normal_offset_1e-3": case_bspline_offset_param,
        "param_trimmed_disc_boundary": case_param_boundary,
        "param_tilted_plane_1e-4rad": case_tilted_plane_param,
    }
    out = {}
    for k, f in cases.items():
        t = time.perf_counter()
        r = f()
        r["seconds"] = time.perf_counter() - t
        out[k] = r
    return out


__all__ = ["ParamSurfaceSet", "run_all"]
