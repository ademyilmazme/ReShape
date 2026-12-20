"""Untrim Face for the CAD repair workspace (report 33, item 40): a four-sided trimmed face
rebuilt on a surface whose natural boundary is the face's own outline, its edges kept.

1. **Sides**: the outer wire's vertices where its direction turns by ``CORNER_DEG`` or more are
   its corners; exactly four, every other vertex smooth (``SMOOTH_DEG``), no seam, else the face
   is not four-sided. Each side's edges are joined into one B-spline curve exactly
   (``GeomConvert_CompCurveToBSplineCurve``), a rational one approximated polynomially within
   ``RATIONAL_TOL`` (the Coons filling takes polynomial curves); the sides meet at one point per
   corner (their ends differ by the vertex tolerances).
2. **Coons patch** of the four sides (``GeomFill_BSplineCurves``, Coons style): its boundary pole
   rows are the sides, so the face's edges lie on its natural boundary.
3. **Interior**: raised to bicubic, uniform interior knots inserted, the interior poles fitted to
   the feet of a grid of its points on the old surface (``geometry.untrim``: least squares, the
   boundary held, exact thin-plate rows as a light regularisation).
4. **Measured** both ways on a finer grid (new surface to old, points of the old face to new);
   the spans are halved and the interior fitted again while either exceeds the budget.

Analysis Situs' UNTRIM (``asiAlgo_UntrimSurf``) builds the same kind of surface from fixed sample
counts and only reports its deviation (report 33, area 1 B6); here the budget drives it.
"""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepTools import BRepTools_WireExplorer, breptools
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.Geom import Geom_BSplineCurve, Geom_BSplineSurface, Geom_TrimmedCurve
from OCC.Core.GeomAbs import GeomAbs_C2
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCC.Core.GeomConvert import (
    GeomConvert_ApproxCurve,
    GeomConvert_CompCurveToBSplineCurve,
    geomconvert,
)
from OCC.Core.GeomFill import GeomFill_BSplineCurves, GeomFill_CoonsStyle
from OCC.Core.gp import gp_Pnt, gp_Pnt2d, gp_Vec
from OCC.Core.TopAbs import TopAbs_FORWARD, TopAbs_IN, TopAbs_REVERSED
from OCC.Core.TopoDS import topods

from ..geometry.untrim import fit_interior
from .guard import occ_guard
from .shapes import ShapeHandle

CORNER_DEG = 30.0  # a vertex where the outline turns this much is a corner
SMOOTH_DEG = 10.0  # every other vertex of the outline turns less
FIT = 25  # fit grid per direction on the new surface
CHECK = 41  # measuring grid per direction
START_SPANS = 4  # interior spans per direction before refinement
MAX_ROUNDS = 4  # span halvings at most


def _oriented_bspline(edge, orientation) -> tuple[Geom_BSplineCurve, np.ndarray, np.ndarray]:
    """The edge's curve as a B-spline in the wire's direction, and its unit end tangents."""
    c, a, b = BRep_Tool.Curve(edge)
    bs = geomconvert.CurveToBSplineCurve(Geom_TrimmedCurve(c, a, b))
    bs = Geom_BSplineCurve.DownCast(bs.Copy())
    if orientation == TopAbs_REVERSED:
        bs.Reverse()
    p, v = gp_Pnt(), gp_Vec()
    tans = []
    for t in (bs.FirstParameter(), bs.LastParameter()):
        bs.D1(t, p, v)
        d = np.array(v.Coord())
        tans.append(d / max(float(np.linalg.norm(d)), 1e-300))
    return bs, tans[0], tans[1]


RATIONAL_TOL = 1e-6  # a rational side (a conic) approximated polynomially within this (mm)


def _polynomial(c: Geom_BSplineCurve) -> Geom_BSplineCurve | None:
    """``c``, or for a rational curve its polynomial approximation within ``RATIONAL_TOL`` (the
    Coons filling takes polynomial curves only)."""
    if not c.IsRational():
        return c
    ap = GeomConvert_ApproxCurve(c, RATIONAL_TOL, GeomAbs_C2, 64, 9)
    return ap.Curve() if ap.IsDone() and ap.HasResult() else None


def _sides(face) -> list[Geom_BSplineCurve] | None:
    """The face's outline as four side curves in loop order, or ``None``."""
    wire = breptools.OuterWire(face)
    ex = BRepTools_WireExplorer(wire, face)
    parts = []
    while ex.More():
        e = topods.Edge(ex.Current())
        if BRep_Tool.IsClosed(e, face):  # a seam: the face wraps round, it has no four sides
            return None
        if not BRep_Tool.Degenerated(e):
            parts.append(_oriented_bspline(e, ex.Orientation()))
        ex.Next()
    n = len(parts)
    if n < 4:
        return None
    turn = np.array([np.degrees(np.arccos(np.clip(parts[i][2] @ parts[(i + 1) % n][1], -1, 1)))
                     for i in range(n)])  # fmt: skip
    corners = np.flatnonzero(turn >= CORNER_DEG)
    if len(corners) != 4 or (np.delete(turn, corners) >= SMOOTH_DEG).any():
        return None
    start = (corners[0] + 1) % n  # the edge after a corner starts a side
    order = [(start + i) % n for i in range(n)]
    ends = {int((c + 1) % n) for c in corners}
    sides, cur = [], None
    for i in order:
        if i in ends and cur is not None:
            sides.append(cur.BSplineCurve())
            cur = None
        if cur is None:
            cur = GeomConvert_CompCurveToBSplineCurve(parts[i][0])
        elif not cur.Add(parts[i][0], 1e-6, True):
            return None
    sides.append(cur.BSplineCurve())
    if len(sides) != 4:
        return None
    sides = [_polynomial(c) for c in sides]
    if any(c is None for c in sides):
        return None
    for i in range(4):  # one corner point where two sides meet (their ends differ by tolerances)
        a, b = sides[i], sides[(i + 1) % 4]
        q = 0.5 * (np.array(a.EndPoint().Coord()) + np.array(b.StartPoint().Coord()))
        a.SetPole(a.NbPoles(), gp_Pnt(*map(float, q)))
        b.SetPole(1, gp_Pnt(*map(float, q)))
    return sides


def _grid(s, n: int) -> tuple[np.ndarray, np.ndarray]:
    u0, u1, v0, v1 = s.Bounds()
    g = np.stack(np.meshgrid(np.linspace(u0, u1, n), np.linspace(v0, v1, n), indexing="ij"), -1)
    uv = g.reshape(-1, 2)
    return uv, np.array([s.Value(float(u), float(v)).Coord() for u, v in uv])


def _feet(proj, X: np.ndarray) -> tuple[np.ndarray, float]:
    out, worst = [], 0.0
    for x in X:
        proj.Perform(gp_Pnt(*map(float, x)))
        if not proj.NbPoints():
            return out, np.inf
        out.append(proj.NearestPoint().Coord())
        worst = max(worst, proj.LowerDistance())
    return np.array(out), worst


def _knots(s, u: bool) -> np.ndarray:
    n = s.NbUKnots() if u else s.NbVKnots()
    k, m = (s.UKnot, s.UMultiplicity) if u else (s.VKnot, s.VMultiplicity)
    return np.repeat([k(i) for i in range(1, n + 1)], [m(i) for i in range(1, n + 1)]).astype(float)


def _halve(s) -> None:
    for u in (True, False):
        k = np.unique(_knots(s, u))
        for t in 0.5 * (k[:-1] + k[1:]):
            (s.InsertUKnot if u else s.InsertVKnot)(float(t), 1, 1e-12, True)


def untrimmed_surface(handle: ShapeHandle, k: int, budget_mm: float):
    """``(surface, info)`` for face ``k`` (0-based; see the module notes) within ``budget_mm``
    both ways, or ``(None, info)`` with the reason."""
    with occ_guard("untrim_face"):
        face = topods.Face(handle.index.face(handle.index.faces[k]).Oriented(TopAbs_FORWARD))
        sides = _sides(face)
        if sides is None:
            return None, {"reason": "the face is not four-sided (four corners, smooth sides)"}
        try:
            s = GeomFill_BSplineCurves(*sides, GeomFill_CoonsStyle).Surface()
        except RuntimeError:
            return None, {"reason": "no Coons patch through the four sides"}
        s = Geom_BSplineSurface.DownCast(s.Copy())
        s.IncreaseDegree(max(3, s.UDegree()), max(3, s.VDegree()))
        u0, u1, v0, v1 = s.Bounds()
        for t in np.linspace(u0, u1, START_SPANS + 1)[1:-1]:
            s.InsertUKnot(float(t), 1, 1e-12, True)
        for t in np.linspace(v0, v1, START_SPANS + 1)[1:-1]:
            s.InsertVKnot(float(t), 1, 1e-12, True)
        old = BRep_Tool.Surface(face)
        to_old = GeomAPI_ProjectPointOnSurf()
        to_old.Init(old, *old.Bounds())
        a0, a1, b0, b1 = breptools.UVBounds(face)
        cls = BRepTopAdaptor_FClass2d(face, 1e-9)
        g = np.stack(np.meshgrid(np.linspace(a0, a1, CHECK), np.linspace(b0, b1, CHECK),
                                 indexing="ij"), -1).reshape(-1, 2)  # fmt: skip
        inside = [old.Value(float(u), float(v)).Coord() for u, v in g
                  if cls.Perform(gp_Pnt2d(float(u), float(v)), True) == TopAbs_IN]  # fmt: skip
        ext = (float(np.linalg.norm(np.diff(_grid(s, 9)[1].reshape(9, 9, 3)[:, 4], axis=0),
                                    axis=1).sum()),
               float(np.linalg.norm(np.diff(_grid(s, 9)[1].reshape(9, 9, 3)[4], axis=0),
                                    axis=1).sum()))  # fmt: skip
        info = {"reason": f"not within {budget_mm:g} mm after {MAX_ROUNDS} refinements"}
        for rnd in range(MAX_ROUNDS + 1):
            uv, X = _grid(s, FIT)
            Y, _ = _feet(to_old, X)
            if len(Y) != len(X):
                return None, {"reason": "the Coons patch leaves the old surface"}
            nu, nv = s.NbUPoles(), s.NbVPoles()
            P = np.array([[s.Pole(i, j).Coord() for j in range(1, nv + 1)]
                          for i in range(1, nu + 1)])  # fmt: skip
            P = fit_interior(P, _knots(s, True), _knots(s, False), s.UDegree(), s.VDegree(),
                             uv, Y, ext)  # fmt: skip
            for i in range(1, nu - 1):
                for j in range(1, nv - 1):
                    s.SetPole(i + 1, j + 1, gp_Pnt(*map(float, P[i, j])))
            _, Xc = _grid(s, CHECK)
            _, dev_new = _feet(to_old, Xc)
            to_new = GeomAPI_ProjectPointOnSurf()
            to_new.Init(s, *s.Bounds())
            _, dev_old = _feet(to_new, np.array(inside)) if inside else (None, 0.0)
            info = {"deviation_mm": max(dev_new, dev_old), "poles": [nu, nv], "rounds": rnd}
            if max(dev_new, dev_old) <= budget_mm:
                return s, info
            if rnd < MAX_ROUNDS:
                _halve(s)
    return None, {**info, "reason": f"not within {budget_mm:g} mm after {MAX_ROUNDS} refinements"}


__all__ = ["untrimmed_surface"]
