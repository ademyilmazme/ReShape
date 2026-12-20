"""One curve for a run of edges (Remove Extra Edges, the seam of a two-sided merge; report 33
items 18 and 19). Two routes, tried in this order by ``kernel.edit_ops._chain_curve``:

- **exact**: a run whose joints are tangent within ``JOIN_DEG`` and that is not all straight
  segments (a faceted polyline keeps the fit) is concatenated as it is
  (``GeomConvert_CompCurveToBSplineCurve``, parameters scaled for a C1 junction where the
  tangents allow), and the junction knots are lowered with ``Geom_BSplineCurve.RemoveKnot``
  within a small share of the tolerance. The geometry is unchanged up to that share; the
  deviation is measured over the whole curve, both ways (``exact_chain_curve``);
- **fit**: otherwise, a B-spline through the run's points within the tolerance
  (``kernel.edit_ops._chain_curve``).
"""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.Geom import Geom_BSplineCurve, Geom_TrimmedCurve
from OCC.Core.GeomAbs import GeomAbs_BezierCurve, GeomAbs_BSplineCurve, GeomAbs_Line
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnCurve
from OCC.Core.GeomConvert import GeomConvert_CompCurveToBSplineCurve, geomconvert
from OCC.Core.gp import gp_Pnt, gp_Vec

from .shapes import ShapeHandle

JOIN_DEG = 0.5  # joints tangent within this angle are concatenated exactly
JOIN_SHARE = 0.1  # exact route: joint gaps and the knot-removal error, share of the tolerance
CHECK_POINTS = 24  # exact route: points per edge where the deviation is measured


def _edges(handle: ShapeHandle, chain) -> list:
    idx = handle.index
    return [idx.edge(idx.edges[int(j)]) for j in chain]


def _faceted(edge) -> bool:
    """A straight segment (a line, or a B-spline or Bezier curve of degree 1)."""
    c = BRepAdaptor_Curve(edge)
    kind = c.GetType()
    if kind == GeomAbs_Line:
        return True
    if kind in (GeomAbs_BSplineCurve, GeomAbs_BezierCurve):
        return c.Degree() == 1
    return False


def _end_tangent(edge, fwd: bool, at_end: bool) -> np.ndarray | None:
    """Unit tangent along the run (``fwd``: the edge runs along it) at the run-wise start or
    end of the edge."""
    c = BRepAdaptor_Curve(edge)
    t = (c.LastParameter() if fwd else c.FirstParameter()) if at_end else (
        c.FirstParameter() if fwd else c.LastParameter())  # fmt: skip
    p, d = gp_Pnt(), gp_Vec()
    c.D1(t, p, d)
    v = np.array(d.Coord()) * (1.0 if fwd else -1.0)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else None


def tangent_joints(handle: ShapeHandle, chain, forward, max_deg: float | None = None) -> bool:
    """Every joint of the run turns by at most ``max_deg`` (default ``JOIN_DEG``; open joints
    only: the closing vertex of a closed run stays a vertex of the curve)."""
    max_deg = JOIN_DEG if max_deg is None else max_deg
    edges = _edges(handle, chain)
    for k in range(len(edges) - 1):
        a = _end_tangent(edges[k], bool(forward[k]), True)
        b = _end_tangent(edges[k + 1], bool(forward[k + 1]), False)
        if a is None or b is None:
            return False
        if np.degrees(np.arccos(np.clip(float(a @ b), -1.0, 1.0))) > max_deg:
            return False
    return True


def _piece(edge, fwd: bool) -> Geom_BSplineCurve | None:
    """The edge's 3D curve over its range as a B-spline running along the run."""
    curve, first, last = BRep_Tool.Curve(edge)
    if curve is None:
        return None
    bs = geomconvert.CurveToBSplineCurve(Geom_TrimmedCurve(curve, first, last))
    if bs is None:
        return None
    bs = Geom_BSplineCurve.DownCast(bs.Copy())
    if not fwd:
        bs.Reverse()
    return bs


def _project_max(curve, P: np.ndarray) -> float:
    dev = 0.0
    for p in P:
        pr = GeomAPI_ProjectPointOnCurve(gp_Pnt(*map(float, p)), curve)
        dev = max(dev, pr.LowerDistance() if pr.NbPoints() else float("inf"))
    return dev


def _remove_joint_knots(bs: Geom_BSplineCurve, joints: list[float], step_tol: float) -> None:
    """Lower each junction knot's multiplicity as far as ``RemoveKnot`` allows within
    ``step_tol`` per step (from the last junction, so that indices stay valid)."""
    for u in sorted(joints, reverse=True):
        knots = [bs.Knot(i) for i in range(1, bs.NbKnots() + 1)]
        i = int(np.argmin(np.abs(np.asarray(knots) - u))) + 1
        if i in (1, bs.NbKnots()):
            continue
        m = bs.Multiplicity(i)
        while m > 0 and bs.RemoveKnot(i, m - 1, step_tol):
            m -= 1
            if m == 0:
                break


def exact_chain_curve(handle: ShapeHandle, chain, forward, tol_mm: float, ends=None):
    """``(curve, deviation)`` of the run joined exactly (module notes), or ``(None, inf)``
    when the route does not apply: a faceted run, a joint turning by more than ``JOIN_DEG``,
    a gap or a removal error above ``JOIN_SHARE`` of the tolerance. ``ends``: the run's end
    vertices (the end poles are put on them)."""
    edges = _edges(handle, chain)
    if len(edges) < 2 or all(_faceted(e) for e in edges):
        return None, float("inf")
    if not tangent_joints(handle, chain, forward):
        return None, float("inf")
    limit = JOIN_SHARE * float(tol_mm)
    pieces = [_piece(e, bool(f)) for e, f in zip(edges, forward, strict=True)]
    if any(p is None for p in pieces):
        return None, float("inf")
    deg = max(p.Degree() for p in pieces)
    comp = GeomConvert_CompCurveToBSplineCurve(pieces[0])
    joints, spans = [], [(pieces[0].FirstParameter(), pieces[0].LastParameter())]
    for p in pieces[1:]:
        u0 = comp.BSplineCurve().LastParameter()
        # no knot reduction here (MinM above any multiplicity): it is done below, measured
        if not comp.Add(p, limit, True, True, deg + 1):
            return None, float("inf")
        joints.append(u0)
        spans.append((u0, comp.BSplineCurve().LastParameter()))
    out = Geom_BSplineCurve.DownCast(comp.BSplineCurve().Copy())
    _remove_joint_knots(out, joints, 0.25 * limit)
    if ends is not None:
        out.SetPole(1, ends[0])
        out.SetPole(out.NbPoles(), ends[1])
    # both ways: each piece against the joined curve at the same (affinely mapped) parameters,
    # and the edges' own points projected onto it
    dev = 0.0
    for p, (a, b) in zip(pieces, spans, strict=True):
        s = np.linspace(p.FirstParameter(), p.LastParameter(), CHECK_POINTS)
        u = a + (s - s[0]) * (b - a) / max(s[-1] - s[0], 1e-300)
        for x, y in zip(s, u, strict=True):
            dev = max(dev, p.Value(float(x)).Distance(out.Value(float(y))))
    pts = []
    for e in edges:
        c = BRepAdaptor_Curve(e)
        for x in np.linspace(c.FirstParameter(), c.LastParameter(), CHECK_POINTS):
            pts.append(c.Value(float(x)).Coord())
    dev = max(dev, _project_max(out, np.asarray(pts)))
    return (out if dev <= limit else None), dev


__all__ = [
    "JOIN_DEG",
    "exact_chain_curve",
    "tangent_joints",
]
