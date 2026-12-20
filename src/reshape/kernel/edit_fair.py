"""Fair Face for the CAD repair workspace (report 33, item 42): a B-spline face smoothed within
the tolerance, its trimming edges held. This module reads the face (its surface, points along its
parameter curves, a grid inside it, its extents) and measures the change of shape with a
projector built once; the numerics are ``geometry.fairing`` (least displacement plus a weighted
exact thin-plate energy, the largest weight within the budget). Mobius' ``geom_FairBSurf`` fairs
natural pole rows only and has no tolerance (report 33, area 1 B3); the functional is the one of
Weiss et al. (2002), the idea reimplemented (BSD-3 reference, no code taken).
"""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve2d
from OCC.Core.BRepTools import breptools
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCC.Core.gp import gp_Pnt, gp_Pnt2d
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FORWARD, TopAbs_IN
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from ..geometry.fairing import fair_poles
from .guard import occ_guard
from .shapes import ShapeHandle

EDGE_SAMPLES = 24  # collocation points per trimming edge where the surface is held
GRID = 48  # inside samples per direction of the face's parameter box (kept where inside)


def _flat(s, u: bool) -> np.ndarray:
    n = s.NbUKnots() if u else s.NbVKnots()
    k, m = (s.UKnot, s.UMultiplicity) if u else (s.VKnot, s.VMultiplicity)
    return np.repeat([k(i) for i in range(1, n + 1)], [m(i) for i in range(1, n + 1)]).astype(float)


def _length(points) -> float:
    return float(np.linalg.norm(np.diff(np.array(points), axis=0), axis=1).sum())


def _gap(proj, X: np.ndarray) -> float:
    """Largest distance from the points ``X`` to the projector's surface."""
    worst = 0.0
    with occ_guard("fair_face_gap"):
        for x in X:
            proj.Perform(gp_Pnt(*map(float, x)))
            worst = max(worst, proj.LowerDistance() if proj.NbPoints() else np.inf)
    return worst


def faired_surfaces(handle: ShapeHandle, k: int, budget_mm: float):
    """``(surface, info)``: the fairest surface of face ``k`` (0-based) whose displacement inside
    the face stays within ``budget_mm`` (see the module notes), or ``(None, info)`` with the
    reason. ``info``: energy before and after, displacement, boundary residual, weight."""
    with occ_guard("fair_face"):
        face = topods.Face(handle.index.face(handle.index.faces[k]).Oriented(TopAbs_FORWARD))
        surf = Geom_BSplineSurface.DownCast(BRep_Tool.Surface(face))
        if surf is None or surf.IsURational() or surf.IsVRational():
            return None, {"reason": "not a non-rational B-spline face"}
        if surf.IsUPeriodic() or surf.IsVPeriodic():
            return None, {"reason": "periodic B-spline faces are not faired"}
        p, q = surf.UDegree(), surf.VDegree()
        U, V = _flat(surf, True), _flat(surf, False)
        nu, nv = surf.NbUPoles(), surf.NbVPoles()
        P = np.array([[surf.Pole(i, j).Coord() for j in range(1, nv + 1)]
                      for i in range(1, nu + 1)]).reshape(-1, 3)  # fmt: skip
        u0, u1, v0, v1 = breptools.UVBounds(face)
        bnd = []
        ex = TopExp_Explorer(face, TopAbs_EDGE)
        while ex.More():
            c2 = BRepAdaptor_Curve2d(topods.Edge(ex.Current()), face)
            for t in np.linspace(c2.FirstParameter(), c2.LastParameter(), EDGE_SAMPLES):
                bnd.append(c2.Value(float(t)).Coord())
            ex.Next()
        cls = BRepTopAdaptor_FClass2d(face, 1e-9)
        gu, gv = np.meshgrid(np.linspace(u0, u1, GRID), np.linspace(v0, v1, GRID), indexing="ij")
        grid = np.c_[gu.ravel(), gv.ravel()]
        inside = grid[[cls.Perform(gp_Pnt2d(*map(float, x)), True) == TopAbs_IN for x in grid]]
        ext_u = _length([surf.Value(float(u), 0.5 * (v0 + v1)).Coord()
                         for u in np.linspace(u0, u1, 17)])  # fmt: skip
        ext_v = _length([surf.Value(0.5 * (u0 + u1), float(v)).Coord()
                         for v in np.linspace(v0, v1, 17)])  # fmt: skip
    with occ_guard("fair_face_projector"):
        proj = GeomAPI_ProjectPointOnSurf()
        proj.Init(surf, *surf.Bounds())
    poles, info = fair_poles(P, U, V, p, q, nv, np.array(bnd), inside, ext_u, ext_v,
                             (u0, u1, v0, v1), budget_mm, lambda X: _gap(proj, X))  # fmt: skip
    if poles is None:
        return None, info
    with occ_guard("fair_face_surface"):
        arr = TColgp_Array2OfPnt(1, nu, 1, nv)
        grid_p = poles.reshape(nu, nv, 3)
        for i in range(nu):
            for j in range(nv):
                arr.SetValue(i + 1, j + 1, gp_Pnt(*map(float, grid_p[i, j])))
        out = Geom_BSplineSurface.DownCast(surf.Copy())
        for i in range(nu):
            for j in range(nv):
                out.SetPole(i + 1, j + 1, arr.Value(i + 1, j + 1))
    return out, info


__all__ = ["faired_surfaces"]
