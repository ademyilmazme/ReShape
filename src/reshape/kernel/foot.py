"""Nearest points on one surface (report 39).

OpenCascade's projection searches a grid of the whole surface for every point: on a fitted
B-spline of a hundred by a hundred poles that took most of a Mode 1 reconstruction. The points
asked for come one after the other along an edge or towards a corner, so on a spline the
foot is found by Newton's method from the last one, and by the search only where that does
not converge inside the surface or the point is not close to the last. A foot that is not
``SURE_MM`` from its point may be on the other side of a thin trailing edge (report 39: whole
edges of a blade 0.4 mm thick there): the search is asked too, and the nearer foot taken.

Where a sheet ends, at the border of the surface or at a crease, its nearest point is no foot
at all, and beside that the search misses feet: the other side of a sharp trailing edge. So the
points of these lines nearest to the one asked for are found as well (``_ends``), and Newton's
method starts from those that are nearer than any foot. The nearer of the two is taken, however
far from the surface the point is.

All feet of a point ``x`` are known then. When the second one is ``b`` away, and so is the
end of every other sheet, only the sheet of the first comes closer to ``x`` than that, and
only it comes closer than ``b - s`` to a point ``s`` from ``x``. So around ``x`` a foot that
close (and within ``BEND_MM``) is the nearest one without another search.

On a plane, cylinder, cone, sphere or ring torus the foot is written down (``_closed``); the kernel
is asked only where that is not defined (on an axis, at an apex, at the middle of a tube)."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from OCC.Core.Geom import (
    Geom_BezierSurface,
    Geom_BSplineSurface,
    Geom_ConicalSurface,
    Geom_CylindricalSurface,
    Geom_Plane,
    Geom_SphericalSurface,
    Geom_ToroidalSurface,
)
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnCurve, GeomAPI_ProjectPointOnSurf
from OCC.Core.GeomLProp import GeomLProp_SLProps
from OCC.Core.gp import gp_Dir, gp_Pnt, gp_Vec
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Surface

_FORMS = {c.__name__: c for c in (Geom_Plane, Geom_CylindricalSurface, Geom_ConicalSurface,
                                  Geom_SphericalSurface, Geom_ToroidalSurface)}  # fmt: skip
_SPLINES = {c.__name__: c for c in (Geom_BSplineSurface, Geom_BezierSurface)}
NEAR_MM = 0.5  # a point this close to the last one projected starts from its foot
SURE_MM = 1e-3  # a foot this close to its point is taken without a search for a nearer one
BEND_MM = 0.05  # no sheet bends with a smaller radius: a point closer to it has one foot there
APART_MM = 1e-3  # two feet of one point this far apart are two feet
WAY = tuple(np.linspace(0.0, 1.0, 10).tolist())  # of the straight line between two parameters
LONG = 2.0  # times the distance of its ends: a way on the surface to another sheet of it
CREASE_DEG = 1.0  # the normal of a surface jumps by more than this where a sheet ends
NEWTON_STEPS = 12
FOOT_MM = 1e-11  # last Newton step along the surface
UPRIGHT = 1e-6  # of the product of the two tangents' lengths: a normal this long is one
CLEAR = 1e-6  # of the radius (at least mm): nearer to an axis or an apex the kernel is asked


def _closed(surf):
    """``f(x, y, z) -> (foot, normal) | None``: the nearest point of a plane, cylinder, cone, sphere
    or ring torus, and its normal ``S_u x S_v`` there; ``None`` for any other surface."""
    kind = surf.DynamicType().Name()
    if kind not in _FORMS:
        return None
    own = _FORMS[kind].DownCast(surf)
    at = own.Position()
    o, X, Y, Z = (np.array(q.Coord()) for q in (at.Location(), at.XDirection(), at.YDirection(),
                                                at.Direction()))  # fmt: skip
    side = 1.0 if np.cross(X, Y) @ Z > 0.0 else -1.0
    ox, oy, oz = o.tolist()
    ax, ay, az = Z.tolist()
    if kind == "Geom_Plane":
        n = side * Z

        def plane(x, y, z):
            h = (x - ox) * ax + (y - oy) * ay + (z - oz) * az
            return np.array((x - h * ax, y - h * ay, z - h * az)), n.copy()

        return plane
    if kind == "Geom_SphericalSurface":
        R = own.Radius()

        def sphere(x, y, z):
            dx, dy, dz = x - ox, y - oy, z - oz
            m = math.sqrt(dx * dx + dy * dy + dz * dz)
            if m <= CLEAR * max(1.0, R):
                return None
            s = R / m
            foot = np.array((ox + s * dx, oy + s * dy, oz + s * dz))
            return foot, np.array((dx, dy, dz)) * (side / m)

        return sphere
    # the others are turned: a point has a height ``h`` and a distance ``r`` from the axis along
    # the unit vector ``e``; ``(p, q)`` are the radius and the height of its foot, ``(a, b)`` the
    # parts of the normal along ``e`` and the axis
    if kind == "Geom_CylindricalSurface":
        R = own.Radius()

        def meridian(r, h):
            return R, h, 1.0, 0.0

    elif kind == "Geom_ConicalSurface":
        R, sn, cs = own.RefRadius(), math.sin(own.SemiAngle()), math.cos(own.SemiAngle())

        def meridian(r, h):
            # the two lines the plane of the axis and the point cuts from the cone (both nappes)
            near, far = (r - R) * cs - h * sn, (r + R) * cs + h * sn
            if abs(near) <= abs(far):
                v, turn = (r - R) * sn + h * cs, 1.0
            else:
                v, turn = -(r + R) * sn + h * cs, -1.0
            p = R + v * sn  # its sign: before or beyond the apex
            if abs(p) <= CLEAR * max(1.0, R):
                return None
            up = 1.0 if p > 0.0 else -1.0
            return turn * p, v * cs, turn * up * cs, -up * sn

    else:
        R, tube = own.MajorRadius(), own.MinorRadius()
        if not R > tube > 0.0:  # a spindle has two sheets
            return None

        def meridian(r, h):
            m = math.hypot(r - R, h)
            if m <= CLEAR * max(1.0, tube):
                return None
            a, b = (r - R) / m, h / m
            return R + tube * a, tube * b, a, b

    def turned(x, y, z):
        dx, dy, dz = x - ox, y - oy, z - oz
        h = dx * ax + dy * ay + dz * az
        dx, dy, dz = dx - h * ax, dy - h * ay, dz - h * az
        r = math.sqrt(dx * dx + dy * dy + dz * dz)
        if r <= CLEAR * max(1.0, abs(R)):
            return None
        got = meridian(r, h)
        if got is None:
            return None
        p, q, a, b = got
        s = p / r
        foot = np.array((ox + s * dx + q * ax, oy + s * dy + q * ay, oz + s * dz + q * az))
        a, b = side * a / r, side * b
        return foot, np.array((a * dx + b * ax, a * dy + b * ay, a * dz + b * az))

    return turned


class Foot:
    """Nearest points on one surface (which is not changed any more; module notes)."""

    def __init__(self, surf) -> None:
        kind = surf.DynamicType().Name()
        if kind in _SPLINES:  # (that of a face comes without the methods of its kind)
            surf = _SPLINES[kind].DownCast(surf)
        self.surf = surf
        self.search = GeomAPI_ProjectPointOnSurf()
        self.search.Init(surf, *surf.Bounds())
        self.local = kind in _SPLINES
        self.last: tuple[np.ndarray, float, float] | None = None
        self.clear: tuple[np.ndarray, float] | None = None  # a point searched, its second foot
        self.sides: list[tuple] = []  # where sheets end: a curve, its search, its parameter
        self.round = [0.0, 0.0]  # the period of a direction in which the surface goes on smoothly
        self.bounds = surf.Bounds()
        self.at, self.by = gp_Pnt(), [gp_Vec() for _ in range(5)]  # a point and derivatives
        self.closed = _closed(surf)
        if self.local:
            self._borders()

    def _newton(self, p: np.ndarray, u: float, v: float):
        """``(distance, u, v, foot, normal)`` of the foot found from ``(u, v)``, or ``None``.
        (Plain numbers: this runs a million times in the assembly of a large part.)"""
        u0, u1, v0, v1 = self.bounds
        px, py, pz = p.tolist()
        q, (su, sv, suu, svv, suv) = self.at, self.by
        for _ in range(NEWTON_STEPS):
            self.surf.D2(u, v, q, su, sv, suu, svv, suv)
            (x, y, z), (ax, ay, az), (bx, by, bz) = q.Coord(), su.Coord(), sv.Coord()
            (ex, ey, ez), (fx, fy, fz), (gx, gy, gz) = suu.Coord(), svv.Coord(), suv.Coord()
            dx, dy, dz = x - px, y - py, z - pz
            uu, vv = ax * ax + ay * ay + az * az, bx * bx + by * by + bz * bz
            a = uu + dx * ex + dy * ey + dz * ez
            b = ax * bx + ay * by + az * bz + dx * gx + dy * gy + dz * gz
            c = vv + dx * fx + dy * fy + dz * fz
            det = a * c - b * b
            if not (a > 0.0 and det > 1e-12 * a * abs(c)):  # not a strict minimum
                return None
            gu, gv = dx * ax + dy * ay + dz * az, dx * bx + dy * by + dz * bz
            du, dv = (b * gv - c * gu) / det, (b * gu - a * gv) / det
            if abs(du) * math.sqrt(uu) + abs(dv) * math.sqrt(vv) < FOOT_MM:
                n = np.array((ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx))
                off = math.sqrt(dx * dx + dy * dy + dz * dz)
                return off, u, v, np.array((x, y, z)), n / math.sqrt(n @ n)
            u, v = u + du, v + dv
            if self.round[0]:
                u = u0 + (u - u0) % self.round[0]
            if self.round[1]:
                v = v0 + (v - v0) % self.round[1]
            if not (u0 <= u <= u1 and v0 <= v <= v1):
                return None
        return None

    def _borders(self) -> None:
        """The lines at which sheets of the surface end: its sides, unless it goes on there, and
        the knots at which its normal jumps."""
        s, (u0, u1, v0, v1) = self.surf, self.surf.Bounds()
        spline = s.DynamicType().Name() == "Geom_BSplineSurface"
        p, su, sv = gp_Pnt(), gp_Vec(), gp_Vec()

        def turned(way: int, a: float, b: float, other: np.ndarray) -> bool:
            """Does the normal jump from the parameter ``a`` of one direction to ``b``?"""
            for w in other.tolist():
                n = []
                for x in (a, b):
                    s.D1(*((x, w) if way == 0 else (w, x)), p, su, sv)
                    n.append(np.array(su.Crossed(sv).Coord()))
                size = np.linalg.norm(n[0]) * np.linalg.norm(n[1])
                if n[0] @ n[1] < np.cos(np.radians(CREASE_DEG)) * size:
                    return True
            return False

        for way, (a, b), (c, d) in ((0, (u0, u1), (v0, v1)), (1, (v0, v1), (u0, u1))):
            iso = s.UIso if way == 0 else s.VIso
            other, beside = np.linspace(c, d, 7)[1:-1], 1e-9 * (b - a)
            at = [a, b]
            if (s.IsVPeriodic if way else s.IsUPeriodic)() and not turned(
                    way, b - beside, a + beside, other):  # fmt: skip
                at, self.round[way] = [], b - a
            if spline:
                n, p_ = (s.NbVKnots(), s.VDegree()) if way else (s.NbUKnots(), s.UDegree())
                knot, often = (s.VKnot, s.VMultiplicity) if way else (s.UKnot, s.UMultiplicity)
                at += [w for w in (knot(i) for i in range(2, n) if often(i) >= p_)
                       if turned(way, w - beside, w + beside, other)]  # fmt: skip
            for w in at:
                curve, search = iso(w), GeomAPI_ProjectPointOnCurve()
                search.Init(curve, curve.FirstParameter(), curve.LastParameter())
                self.sides.append((curve, search, w, way == 0))

    def _ends(self, p: gp_Pnt) -> list[tuple[float, float, float]]:
        """Distances and parameters of the points where a sheet ends that are nearer to ``p`` than
        those beside them."""
        out = []
        for c, search, w, along_v in self.sides:
            search.Perform(p)
            feet = [search.Parameter(i) for i in range(1, search.NbPoints() + 1)]
            for t in (c.FirstParameter(), c.LastParameter(), *feet):
                d = c.Value(t).Distance(p)
                out.append((d, w, t) if along_v else (d, t, w))
        return out

    def _second(self, u: float, v: float, feet, ends) -> float:
        """How far the nearest point is that is not on the sheet of the foot at ``(u, v)``:
        another foot, or an end the way to which on the surface is far longer than the line."""
        value = self.surf.Value
        here = value(u, v)
        for d, k, a, b in sorted((d, k, a, b) for k, (d, a, b) in enumerate([*feet, *ends])):
            step = [a - u, b - v]
            for c, period in enumerate(self.round):
                if period:
                    step[c] -= period * round(step[c] / period)
            there = value(u + step[0], v + step[1])
            line = here.Distance(there)
            if k < len(feet) and line > APART_MM:
                return d
            way = [here, *(value(u + s * step[0], v + s * step[1]) for s in WAY[1:-1]), there]
            if sum(map(gp_Pnt.Distance, way[:-1], way[1:], strict=True)) > LONG * line + APART_MM:
                return d
        return math.inf

    def _alone(self, p: np.ndarray, off: float) -> bool:
        """No other sheet is closer to ``p`` than ``off``, by the last search."""
        if self.clear is None:
            return False
        x, second = self.clear
        step = float(np.linalg.norm(p - x))
        return step <= NEAR_MM and off < second - step

    def __call__(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p, at = np.array(p, float), None
        if self.closed is not None and (got := self.closed(*p.tolist())) is not None:
            return got
        if self.local and self.last is not None and math.dist(p, self.last[0]) <= NEAR_MM:
            at = self._newton(p, *self.last[1:])
        if at and (at[0] <= SURE_MM or (at[0] <= BEND_MM and self._alone(p, at[0]))):
            self.last = p, *at[1:3]
            return at[3:]
        x = gp_Pnt(*p.tolist())
        self.search.Perform(x)
        feet = [(self.search.Distance(i), *self.search.Parameters(i))
                for i in range(1, self.search.NbPoints() + 1)]  # fmt: skip
        if self.local:
            ends = self._ends(x)
            feet += [at[:3]] if at else []
            least = min(feet)[0] if feet else np.inf
            for end in ends:
                if end[0] < least:
                    near = self._newton(p, *end[1:])
                    feet.append(min(near[:3], end) if near else end)
            ends = [x for x in ends if x[0] < NEAR_MM + BEND_MM]  # as far as ``_alone`` looks
        if feet:
            _, u, v = min(feet)
            self.last = p, u, v
            self.clear = (p, self._second(u, v, feet, ends)) if self.local else None
        else:
            uv = ShapeAnalysis_Surface(self.surf).ValueOfUV(x, 1e-9)
            u, v = uv.X(), uv.Y()
            self.last = self.clear = None
        q, su, sv = self.at, *self.by[:2]
        self.surf.D1(u, v, q, su, sv)
        n = su.Crossed(sv)
        if (size := n.Magnitude()) > UPRIGHT * max(1.0, su.Magnitude() * sv.Magnitude()):
            return np.array(q.Coord()), np.array(n.Coord()) / size
        props = GeomLProp_SLProps(self.surf, u, v, 1, 1e-9)
        if not props.IsNormalDefined() and not feet:
            raise ValueError("projection failed")
        n = props.Normal() if props.IsNormalDefined() else gp_Dir(0, 0, 1)
        return np.array(self.surf.Value(u, v).Coord()), np.array(n.Coord())


@lru_cache(maxsize=128)
def _foot(surf) -> Foot:
    return Foot(surf)


def project_point(surf, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest point on ``surf`` and the unit normal there. On a spline that is a foot, or a point
    of its border or of a crease where that is nearer. On another surface the border counts only
    where there is no foot at all (``ShapeAnalysis_Surface``)."""
    return _foot(surf)(p)


__all__ = ["Foot", "project_point"]
