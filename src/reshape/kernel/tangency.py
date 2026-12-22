"""Edge points between tangent (G1) surfaces: a fillet meeting the face it rolls on.

Where two surfaces cross at an angle, the edge points are well defined by the two signed
distances (``on_surfaces``, Gauss-Newton). Where they meet tangentially, the normals are
parallel and the intersection is ill-conditioned: fitted within the tolerance, the two
surfaces either miss each other by a hair or cross along two nearby curves (a plane 0.3 um
below the top of a fillet torus of radius 4 cuts it in two circles 0.1 mm apart), and the
Gauss-Newton points land on either, or between: the interpolated edge zigzags across that
band and the wires of the face intersect. The edge of a tangent junction is where the surfaces
are parallel: the extremum of the signed distance from one to the other along the first (the
contact curve when they touch, the middle of the lens when they cross, the closest approach
when they miss), which is well conditioned. ``refine_tangent`` finds it by parabola fits of
that distance along its gradient, within the first surface, and returns the point midway
between the surfaces (off each by half their gap there, far below the sewing tolerance).

A corner where a third surface crosses a tangent pair has the same defect: the three signed
distances vanish along a valley across the junction, and Gauss-Newton stops anywhere in it (a
corner 1.2 mm beside the contact of a fillet refitted tangent to its plane, measured: 8.9 deg
between the faces along the edge to it). ``tangent_corner`` puts it on the crossing surface
and the first of the pair, where the distance to the second is extremal along their
intersection (parabola fits as above, along the intersection curve).

Two surfaces that nearly coincide where the mesh changes from one to the other (pieces of one
freeform face, 1 degree apart) do cross, but anywhere: a fit error ``d`` moves the crossing by
``d / sin(angle)``, 5 to 15 mm on an ABC part whose surfaces lie 0.05 mm from the mesh, and a
third surface of the corner is left behind (0.37 mm on a Fusion part). ``least_move`` bounds the
gap instead of closing it (report 39): the point nearest to the mesh vertex that is within
``eps`` of every surface, with the smallest ``eps`` for which it is within ``REACH_MM``. The
mesh vertex itself is one within the fit tolerance, so there always is one, and the edge's
tolerance states what is left.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from itertools import product

import numpy as np
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCC.Core.GeomLProp import GeomLProp_SLProps
from OCC.Core.gp import gp_Dir, gp_Pnt, gp_Vec
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Surface

TANGENT_DEG = 10.0  # normals within this angle (either sign): the surfaces meet tangentially
SEARCH_MM = 0.75  # largest move across the contact curve
STEPS_MM = (0.2, 0.05, 0.01, 0.002)  # sample spacing of the successive parabola fits
TANGENT_GAP_MM = 1e-3  # the point found is used when it is this close to both surfaces
REACH_MM = 0.75  # a point moves at most this far from its mesh vertex to lie on its surfaces
GAPS_MM = (1e-3, 2e-3, 5e-3, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.075, 0.1)  # tried in turn
NEAR_MM = 0.5  # a point this close to the last one projected starts from its foot
FOOT_GAP_MM = 1e-6
MAX_CORNER = 6  # surfaces at a corner whose bounds are enumerated
NEWTON_STEPS = 12
FOOT_MM = 1e-11  # last Newton step along the surface


def is_tangent(n1: np.ndarray, n2: np.ndarray) -> bool:
    return abs(float(n1 @ n2)) >= np.cos(np.radians(TANGENT_DEG))


def refine_tangent(surfs, p: np.ndarray, project: Callable) -> np.ndarray:
    """The edge point of two tangent surfaces near ``p``: where their signed distance is
    extremal, midway between them (``p`` when no extremum is found within ``SEARCH_MM``).
    ``project(surface, point) -> (foot, unit normal)``."""
    s1, s2 = surfs
    if all(s.DynamicType().Name() == "Geom_Plane" for s in surfs):
        return p  # planes do not meet tangentially: parallel, or one plane

    def on1(q: np.ndarray) -> np.ndarray:
        return project(s1, q)[0]

    n2_ref = project(s2, p)[1]

    def gap(q: np.ndarray) -> float:
        foot, n = project(s2, q)
        return float((q - foot) @ (n if n @ n2_ref >= 0 else -n))  # one sign along the junction

    x = on1(p)
    for h in STEPS_MM:
        _q, n = project(s1, x)
        e1 = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        g = np.array([gap(on1(x + 1e-3 * h * e)) - gap(on1(x - 1e-3 * h * e)) for e in (e1, e2)])
        if not np.isfinite(g).all() or np.linalg.norm(g) < 1e-15:
            continue
        d = (g[0] * e1 + g[1] * e2) / np.linalg.norm(g)  # across the junction
        gm, g0, gp = (gap(on1(x + s * h * d)) for s in (-1.0, 0.0, 1.0))
        curv = gp - 2.0 * g0 + gm
        if abs(curv) < 1e-15:
            continue
        s = float(np.clip(-0.5 * h * (gp - gm) / curv, -4.0 * h, 4.0 * h))
        x = on1(x + s * d)
    if not np.isfinite(x).all() or np.linalg.norm(x - p) > SEARCH_MM:
        return p
    return 0.5 * (x + project(s2, x)[0])


def tangent_corner(surfs, p: np.ndarray, project: Callable, settle: Callable
                   ) -> np.ndarray | None:  # fmt: skip
    """The corner near ``p`` of three surfaces of which exactly two meet tangentially there
    (module notes), or ``None`` (no such pair, or no extremum within ``SEARCH_MM`` that lies
    within ``TANGENT_GAP_MM`` of the second surface). ``project(surface, point) -> (foot, unit
    normal)``; ``settle(surfaces, point)``: the point moved onto all of them."""
    if len(surfs) != 3:
        return None
    normals = [project(s, p)[1] for s in surfs]
    pairs = [(i, j) for i in range(3) for j in range(i + 1, 3) if is_tangent(normals[i],
                                                                           normals[j])]  # fmt: skip
    if len(pairs) != 1:
        return None
    i, j = pairs[0]
    s1, s2, s3 = surfs[i], surfs[j], surfs[3 - i - j]
    if s1.DynamicType().Name() == s2.DynamicType().Name() == "Geom_Plane":
        return None
    x = settle([s1, s3], p)
    n2_ref = project(s2, x)[1]

    def gap(q: np.ndarray) -> float:
        foot, n = project(s2, q)
        return float((q - foot) @ (n if n @ n2_ref >= 0 else -n))

    for h in STEPS_MM:
        d = np.cross(project(s1, x)[1], project(s3, x)[1])  # along the intersection of s1, s3
        if np.linalg.norm(d) < 1e-9:
            return None
        d /= np.linalg.norm(d)
        gm, g0, gp = (gap(settle([s1, s3], x + s * h * d)) for s in (-1.0, 0.0, 1.0))
        curv = gp - 2.0 * g0 + gm
        if abs(curv) < 1e-15:
            continue
        s = float(np.clip(-0.5 * h * (gp - gm) / curv, -4.0 * h, 4.0 * h))
        x = settle([s1, s3], x + s * d)
    if not np.isfinite(x).all() or np.linalg.norm(x - p) > SEARCH_MM:
        return None
    # the distance itself, not its part along the normal: beside the end of a bounded surface
    # (a B-spline's domain) that part is zero at any distance
    off = max(float(np.linalg.norm(x - project(s, x)[0])) for s in surfs)
    return x if off <= TANGENT_GAP_MM else None


class _Foot:
    """Nearest points on one surface (which is not changed any more).

    OpenCascade's projection searches a grid of the whole surface for every point: on a fitted
    B-spline of a hundred by a hundred poles that took most of a Mode 1 reconstruction. The points
    asked for come one after the other along an edge or towards a corner, so on a spline the
    foot is found by Newton's method from the last one, and by the search only where that does
    not converge inside the surface or the point is not close to the last."""

    def __init__(self, surf) -> None:
        self.surf = surf
        self.search = GeomAPI_ProjectPointOnSurf()
        self.search.Init(surf, *surf.Bounds())
        self.local = surf.DynamicType().Name() in ("Geom_BSplineSurface", "Geom_BezierSurface")
        self.last: tuple[np.ndarray, float, float] | None = None

    def _frame(self, u: float, v: float) -> list[np.ndarray]:
        p, d = gp_Pnt(), [gp_Vec() for _ in range(5)]
        self.surf.D2(u, v, p, *d)
        return [np.array(x.Coord()) for x in (p, *d)]

    def _newton(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Foot and normal from the last foot, or ``None``."""
        if self.last is None or np.linalg.norm(p - self.last[0]) > NEAR_MM:
            return None
        u, v = self.last[1:]
        u0, u1, v0, v1 = self.surf.Bounds()
        for _ in range(NEWTON_STEPS):
            q, su, sv, suu, svv, suv = self._frame(u, v)
            d = q - p
            a, b, c = su @ su + d @ suu, su @ sv + d @ suv, sv @ sv + d @ svv
            det = a * c - b * b
            if not (a > 0.0 and det > 1e-12 * a * abs(c)):  # not a strict minimum
                return None
            gu, gv = d @ su, d @ sv
            du, dv = (b * gv - c * gu) / det, (b * gu - a * gv) / det
            if abs(du) * np.linalg.norm(su) + abs(dv) * np.linalg.norm(sv) < FOOT_MM:
                n = np.cross(su, sv)
                self.last = p, u, v
                return q, n / np.linalg.norm(n)
            u, v = u + du, v + dv
            if not (u0 <= u <= u1 and v0 <= v <= v1):
                return None
        return None

    def __call__(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        p = np.asarray(p, float).copy()
        at = self._newton(p) if self.local else None
        if at is not None:
            return at
        self.search.Perform(gp_Pnt(*p))
        if self.search.NbPoints() > 0:
            u, v = self.search.LowerDistanceParameters()
            q, found = self.search.NearestPoint(), True
        else:
            uv = ShapeAnalysis_Surface(self.surf).ValueOfUV(gp_Pnt(*p), 1e-9)
            u, v = uv.X(), uv.Y()
            q, found = self.surf.Value(u, v), False
        self.last = (p, u, v) if found else None
        props = GeomLProp_SLProps(self.surf, u, v, 1, 1e-9)
        if not props.IsNormalDefined() and not found:
            raise ValueError("projection failed")
        n = props.Normal() if props.IsNormalDefined() else gp_Dir(0, 0, 1)
        return np.array(q.Coord()), np.array(n.Coord())


@lru_cache(maxsize=128)
def _foot(surf) -> _Foot:
    return _Foot(surf)


def project_point(surf, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest point on ``surf`` and the unit normal there. Where no orthogonal projection
    exists (the nearest point is on the boundary of a bounded surface, e.g. a B-spline's
    domain edge), ``ShapeAnalysis_Surface`` gives the nearest point including the boundary."""
    return _foot(surf)(p)


def on_surfaces(surfs, p0: np.ndarray, iterations: int = 30) -> np.ndarray:
    """Point near ``p0`` on all ``surfs`` (2: on their intersection curve; 3+: the corner),
    by Gauss-Newton on the signed distances with minimal-norm steps; where two of them meet
    tangentially, where they are parallel (``tangency``)."""
    p = np.asarray(p0, float).copy()
    if len(surfs) == 2 and is_tangent(*(project_point(sf, p)[1] for sf in surfs)):
        # a G1 edge: the point where the surfaces are parallel (``tangency``), if it is on both
        q = refine_tangent(surfs, p, project_point)
        gap = max(float(np.linalg.norm(q - project_point(sf, q)[0])) for sf in surfs)
        if q is not p and gap <= TANGENT_GAP_MM:
            return q
    if len(surfs) == 3:  # a corner of a G1 edge
        q = tangent_corner(surfs, p, project_point, lambda ss, x: _settle(ss, x, iterations))
        if q is not None:
            return q
    x = _settle(surfs, p, iterations)
    if np.linalg.norm(x - p) <= REACH_MM and _gap(surfs, x) <= max(_gap(surfs, p), FOOT_GAP_MM):
        return x
    return least_move(surfs, p)


class Moved:
    """``on_surfaces`` and the edge curves (``curve``) kept over the attempts to build one
    network: an attempt changes a few regions, and the points and curves on the others' surfaces
    are the same (on SimJEB 205 the curves were half of the assembly). A surface is known by the
    parameters it was made from (``fits``: region -> (kind, parameters); the objects are held,
    so that no other gets their identity). ``plain``: regions whose edges keep the mesh vertices
    as their only points (``build.analytic_solid``)."""

    def __init__(self) -> None:
        self._plain: set[int] = set()
        self._held: dict[int, object] = {}
        self._points: dict[tuple, np.ndarray] = {}
        self._name: dict[int, int] = {}
        self._curves: dict[tuple, object] = {}

    def network(self, fits: dict[int, tuple[str, dict]]) -> None:
        """The regions' surfaces of the attempt that begins."""
        self._held.update((id(g), g) for _k, g in fits.values())
        self._name = {r: id(g) for r, (_k, g) in fits.items()}

    def plain(self, regions) -> bool:
        return any(self._name[r] in self._plain for r in regions)

    def make_plain(self, regions) -> bool:
        """``False``: they all were already."""
        new = {self._name[r] for r in regions} - self._plain
        self._plain |= new
        return bool(new)

    def curve(self, regions, pts: np.ndarray, how: tuple, make: Callable) -> object:
        """``make()``, the curve between two regions through ``pts``: computed once for the same
        surfaces, points and options (``how``)."""
        key = (tuple(self._name[r] for r in regions), self.plain(regions), how, pts.tobytes())
        if key not in self._curves:
            self._curves[key] = make()
        return self._curves[key]

    def __call__(self, surf: dict[int, object], regions, p: np.ndarray) -> np.ndarray:
        """``on_surfaces([surf[r] for r in regions], p)``."""
        key = (tuple(self._name[r] for r in regions), np.asarray(p, float).tobytes())
        if key not in self._points:
            self._points[key] = on_surfaces([surf[r] for r in regions], p)
        return self._points[key].copy()


def _gap(surfs, p: np.ndarray) -> float:
    """The largest distance of ``p`` from the surfaces."""
    return max(float(np.linalg.norm(p - project_point(s, p)[0])) for s in surfs)


def _nearest_within(N: np.ndarray, r: np.ndarray, eps: float) -> np.ndarray | None:
    """The shortest ``y`` with ``|N y - r| <= eps`` in every row, ``None`` when there is none:
    each row is free or at one of its two bounds (at most three at a bound), all tried."""
    best = None
    for side in product((0.0, -1.0, 1.0), repeat=len(r)):
        on = np.flatnonzero(side)
        if len(on) > 3:
            continue
        y = (np.linalg.lstsq(N[on], (r + eps * np.array(side))[on], rcond=1e-9)[0]
             if len(on) else np.zeros(3))  # fmt: skip
        if (np.abs(N @ y - r) <= eps * (1.0 + 1e-6) + 1e-12).all() and (
            best is None or y @ y < best @ best
        ):
            best = y
    return best


def least_move(surfs, p0: np.ndarray, iterations: int = 12) -> np.ndarray:
    """The point nearest to ``p0`` within ``eps`` of all ``surfs`` (module notes): ``p0`` itself
    when none of ``GAPS_MM`` brings it closer to them within ``REACH_MM``."""
    p0 = np.asarray(p0, float)
    start = _gap(surfs, p0)
    if len(surfs) > MAX_CORNER:
        return p0
    for eps in GAPS_MM:
        if eps >= start:
            break
        p = p0.copy()
        for _ in range(iterations):
            feet = [project_point(s, p) for s in surfs]
            N = np.array([n for _q, n in feet])
            r = np.array([n @ (q - p0) for q, n in feet])
            y = _nearest_within(N, r, eps)
            if y is None or np.linalg.norm(y) > REACH_MM:
                break
            step = float(np.linalg.norm(p0 + y - p))
            p = p0 + y
            if step < 1e-9:
                break
        else:
            y = None if _gap(surfs, p) > 1.05 * eps else p - p0
        if y is not None and np.linalg.norm(p - p0) <= REACH_MM and _gap(surfs, p) <= 1.05 * eps:
            return p
    return p0.copy()


def _settle(surfs, p0: np.ndarray, iterations: int) -> np.ndarray:
    """Gauss-Newton of ``on_surfaces``."""
    p = np.asarray(p0, float).copy()
    for _ in range(iterations):
        rows, r = [], []
        for s in surfs:
            q, n = project_point(s, p)
            rows.append(n)
            r.append(float(n @ (q - p)))
        N, r = np.asarray(rows), np.asarray(r)
        step = np.linalg.lstsq(N, r, rcond=None)[0]
        p += step
        if np.linalg.norm(step) < 1e-12:
            break
    return p


def ordered_points(pts: np.ndarray, closed: bool) -> np.ndarray:
    """The edge points without the ones that step back along the edge or nearly repeat the
    previous one (their ends kept). Moved onto a contact curve, the vertices of a mesh boundary
    that zigzags across a tangent junction keep their zigzag along the curve, and an exact
    interpolation through them makes loops."""
    pts = np.asarray(pts, float)
    if len(pts) < 3:
        return pts
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    tiny = 1e-3 * max(float(seg.sum()) / len(seg), 1e-9)
    keep = [0]
    for i in range(1, len(pts) - 1):
        step = pts[i] - pts[keep[-1]]
        if np.linalg.norm(step) <= tiny:
            continue
        ahead = pts[i + 1] - pts[i]
        if len(keep) > 1:
            back = pts[keep[-1]] - pts[keep[-2]]
            if step @ back <= 0.0:
                continue
        if step @ ahead < 0.0 and np.linalg.norm(pts[i + 1] - pts[keep[-1]]) > tiny:
            continue  # this one sticks out: the next one is further along from the last kept
        keep.append(i)
    keep.append(len(pts) - 1)
    out = pts[keep]
    if closed and len(out) < 4 or len(out) < 2:
        return pts
    return out


__all__ = ["TANGENT_DEG", "TANGENT_GAP_MM", "is_tangent", "on_surfaces", "ordered_points",
           "project_point", "refine_tangent", "tangent_corner"]
