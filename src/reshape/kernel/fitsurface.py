"""The kernel's surfaces of fitted regions: planes, cylinders, cones, spheres and tori by their
parameters (``recon.fits`` conventions), freeform ones by their B-spline."""

from __future__ import annotations

import numpy as np
from OCC.Core.Geom import (
    Geom_BSplineSurface,
    Geom_Circle,
    Geom_ConicalSurface,
    Geom_CylindricalSurface,
    Geom_Plane,
    Geom_SphericalSurface,
    Geom_SurfaceOfRevolution,
    Geom_ToroidalSurface,
    Geom_TrimmedCurve,
)
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Ax3, gp_Dir, gp_Pnt
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

from .seam import surface_axis


def _pnt(p) -> gp_Pnt:
    return gp_Pnt(float(p[0]), float(p[1]), float(p[2]))


def bspline_surface(fs, u_range: tuple[float, float] | None = None, begin: float | None = None
                    ) -> Geom_BSplineSurface:  # fmt: skip
    """OCC surface of a fitted freeform surface (``recon.bsurface.FreeformSurface``),
    restricted to ``u_range`` (a segment of it: the same geometry on a smaller domain). A
    periodic one is periodic in u; so is a c0 one, its seam knot of full multiplicity. A periodic
    one may ``begin`` at another parameter of ``fs``, which is 0 then: the same geometry."""
    periodic = getattr(fs, "closure", "") == "periodic"
    pp, uknots = fs.periodic_data() if periodic else (fs.poles, fs.uknots)
    nu, nv = pp.shape[0], pp.shape[1]
    poles = TColgp_Array2OfPnt(1, nu, 1, nv)
    for i in range(nu):
        for j in range(nv):
            poles.SetValue(i + 1, j + 1, _pnt(pp[i, j]))

    def arrays(full):
        k, m = fs.knots_mults(full)
        ka, ma = TColStd_Array1OfReal(1, len(k)), TColStd_Array1OfInteger(1, len(m))
        for i, (x, y) in enumerate(zip(k, m, strict=True)):
            ka.SetValue(i + 1, x)
            ma.SetValue(i + 1, y)
        return ka, ma

    uk, um = arrays(uknots)
    vk, vm = arrays(fs.vknots)
    surf = Geom_BSplineSurface(poles, uk, vk, um, vm, fs.p, fs.q, periodic, False)
    if getattr(fs, "closure", "") == "c0" and u_range is None and surf.IsUClosed():
        surf.SetUPeriodic()
    if begin is not None:
        surf.InsertUKnot(float(begin), 1, 1e-9, False)  # (one that is there stays as it is)
        knots = np.array([surf.UKnot(i) for i in range(1, surf.NbUKnots())])
        off = np.abs((knots - begin + 0.5) % 1.0 - 0.5)  # (its end is its beginning)
        surf.SetUOrigin(int(off.argmin()) + 1)
        own = TColStd_Array1OfReal(1, surf.NbUKnots())
        for i in range(1, surf.NbUKnots() + 1):
            own.SetValue(i, surf.UKnot(i) - surf.UKnot(1))
        surf.SetUKnots(own)
    if u_range is not None and (u_range[0] > 0.0 or u_range[1] < 1.0):
        surf.Segment(float(u_range[0]), float(u_range[1]), 0.0, 1.0)
    return surf


def _ax3(origin, axis, xdir=None) -> gp_Ax3:
    if xdir is None:
        return gp_Ax3(_pnt(origin), gp_Dir(*axis))
    return gp_Ax3(_pnt(origin), gp_Dir(*axis), gp_Dir(*xdir))


def _spindle_torus(g: dict, xdir: np.ndarray | None) -> Geom_SurfaceOfRevolution:
    """The outer part of a spindle torus (major radius below the minor one: the tube outside
    the axis, minor angles ``|v| <= psi = arccos(-R / r)``) as the surface of revolution of
    that arc of the tube circle (an exact rational B-spline). It is the part the fit describes
    (``recon.fits.dist_torus`` measures to the tube circle on the point's side of the axis).
    The natural bounds of a toroidal surface would add the inner part of the tube, which
    crosses the outer one: a self-intersecting solid (9.7 mm off on the benchmark lemon).
    STEP has no toroidal surface
    with ``R < r``: the writer turns one into a surface of revolution, so a torus face changed
    its type in the round trip; a revolution of the circle itself (periodic) came back from
    STEP as a different face. This one is read back unchanged, and its natural bounds are the
    outer part."""
    c, a = np.asarray(g["c"], float), np.asarray(g["a"], float)
    a = a / np.linalg.norm(a)
    ax = _ax3(c, a, xdir)
    e = np.array(ax.XDirection().Coord())
    R, r = float(g["R"]), float(g["r"])
    psi = float(np.arccos(-R / r))
    circle = Geom_Circle(gp_Ax2(_pnt(c + R * e), gp_Dir(*np.cross(e, a)), gp_Dir(*e)), r)
    arc = geomconvert.CurveToBSplineCurve(Geom_TrimmedCurve(circle, -psi, psi))
    return Geom_SurfaceOfRevolution(arc, gp_Ax1(_pnt(c), gp_Dir(*a)))


def make_surface(kind: str, g: dict, P: np.ndarray, xdir: np.ndarray | None = None):
    """OCC surface of a fitted primitive (``recon.fits`` conventions); ``P`` are region points
    (they place the cone's reference circle); ``xdir`` turns the seam of a periodic surface."""
    if kind == "bspline":
        return bspline_surface(g["surface"], g.get("u_range"), g.get("begin"))
    if kind == "plane":
        n = np.asarray(g["n"], float)
        return Geom_Plane(_pnt(n * g["d"]), gp_Dir(*n))
    if kind == "cylinder":
        return Geom_CylindricalSurface(_ax3(g["p0"], g["a"], xdir), float(g["R"]))
    if kind == "sphere":
        axis = surface_axis("sphere", g, P)[1]  # the poles away from the region
        return Geom_SphericalSurface(_ax3(g["c"], axis, xdir), float(g["R"]))
    if kind == "torus":
        if abs(float(g["R"])) < float(g["r"]):  # a negative R: the lemon inside the spindle
            return _spindle_torus(g, xdir)
        ax = _ax3(g["c"], g["a"], xdir)
        return Geom_ToroidalSurface(ax, float(g["R"]), float(g["r"]))
    if kind == "cone":
        a, beta = np.asarray(g["a"], float), float(g["beta"])
        # the zero set of r cos b - h sin b is unchanged by b -> b - pi and by (a, b) -> (-a, -b)
        beta = float(np.arctan(np.tan(beta)))
        if beta < 0:
            a, beta = -a, -beta
        h0 = float(np.mean((P - g["apex"]) @ a))
        if h0 < 0:  # the region lies on the other nappe: not a valid single cone face
            raise ValueError("cone region behind the apex")
        loc = np.asarray(g["apex"], float) + h0 * a
        return Geom_ConicalSurface(_ax3(loc, a, xdir), beta, abs(h0 * np.tan(beta)))
    raise ValueError(f"no surface for {kind!r}")


__all__ = ["bspline_surface", "make_surface"]
