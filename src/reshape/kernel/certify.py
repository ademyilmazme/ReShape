"""Every edge of a finished shape against its own tolerance, over its complete length (report 39).

``boundary_spans`` reads the curves, pcurves and surfaces back from the shape (what a CAD system
gets, not what the solver intended) and bounds the distance of each edge from each of its faces
with ``surfnet.span``: *within* and *exceeds* are proven, *unresolved* is neither, *estimated*
stands for a form the bound does not cover and is never counted as proven. A degenerate edge has no
curve; its image on the face has to stay at its vertex, over its complete length as well: where
the side of a patch that is collapsed to a point has opened, the face has a hole. It changes
nothing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.Geom import (
    Geom_BezierCurve,
    Geom_BezierSurface,
    Geom_BSplineCurve,
    Geom_BSplineSurface,
    Geom_Circle,
    Geom_ConicalSurface,
    Geom_CylindricalSurface,
    Geom_Ellipse,
    Geom_Hyperbola,
    Geom_Line,
    Geom_OffsetSurface,
    Geom_Parabola,
    Geom_Plane,
    Geom_RectangularTrimmedSurface,
    Geom_SphericalSurface,
    Geom_SurfaceOfLinearExtrusion,
    Geom_SurfaceOfRevolution,
    Geom_ToroidalSurface,
    Geom_TrimmedCurve,
)
from OCC.Core.Geom2d import (
    Geom2d_BezierCurve,
    Geom2d_BSplineCurve,
    Geom2d_Circle,
    Geom2d_Ellipse,
    Geom2d_Hyperbola,
    Geom2d_Line,
    Geom2d_Parabola,
    Geom2d_TrimmedCurve,
)
from OCC.Core.Geom2dConvert import geom2dconvert
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.TopExp import topexp

from ..geometry.bspline import clamp_and_elevate
from ..surfnet.span import CurveForm, SpanBound, SpanStatus, SurfaceForm, span_bound
from . import splines
from .convert import geom_to_patch, stored_pcurves
from .guard import occ_guard
from .shapes import ShapeHandle

N_ESTIMATE = 65
MAX_PIECES = 1_000_000  # 100 s (SimJEB 9, 371 faces: 250 000; SimJEB 394, 2808 faces: 670 000)
SAME_RANGE = 1e-9  # share of an edge's range its curves may state differently


@dataclass(frozen=True, slots=True)
class EdgeUse:
    edge: str
    face: str
    tolerance_mm: float
    bound: SpanBound


def _xyz(p) -> np.ndarray:
    return np.array(p.Coord(), float)


def _splined(c, dim: int) -> CurveForm:
    period = float(c.Period()) if c.IsPeriodic() else None
    if period:
        c = (Geom_BSplineCurve if dim == 3 else Geom2d_BSplineCurve).DownCast(c.Copy())
        c.SetNotPeriodic()
    return CurveForm("bspline", poles=splines.poles(c), weights=splines.weights(c),
                     knots=splines.knots(c), p=c.Degree(), period=period)  # fmt: skip


def _conic(c, kind: str) -> CurveForm:
    """A hyperbola or parabola of the kernel (3D or in the parameter plane)."""
    if kind == "parabola":
        a, b = 0.25 / c.Focal(), 1.0
    else:
        a, b = c.MajorRadius(), c.MinorRadius()
    ax = c.Position()
    return CurveForm(kind, _xyz(ax.Location()), a * _xyz(ax.XDirection()),
                     b * _xyz(ax.YDirection()))  # fmt: skip


def curve_form(curve) -> CurveForm | None:
    """A 3D curve as ``surfnet.span`` takes it; ``None`` for another kind."""
    name = curve.DynamicType().Name()
    if name == "Geom_TrimmedCurve":
        return curve_form(Geom_TrimmedCurve.DownCast(curve).BasisCurve())
    if name == "Geom_Line":
        ax = Geom_Line.DownCast(curve).Position()
        return CurveForm("line", _xyz(ax.Location()), _xyz(ax.Direction()))
    if name in ("Geom_Circle", "Geom_Ellipse"):
        c = (Geom_Circle if name == "Geom_Circle" else Geom_Ellipse).DownCast(curve)
        a, b = (c.Radius(),) * 2 if name == "Geom_Circle" else (c.MajorRadius(), c.MinorRadius())
        ax = c.Position()
        return CurveForm("conic", _xyz(ax.Location()), a * _xyz(ax.XDirection()),
                         b * _xyz(ax.YDirection()))  # fmt: skip
    if name in ("Geom_Hyperbola", "Geom_Parabola"):
        cls = Geom_Hyperbola if name == "Geom_Hyperbola" else Geom_Parabola
        return _conic(cls.DownCast(curve), name[5:].lower())
    if name == "Geom_BSplineCurve":
        return _splined(Geom_BSplineCurve.DownCast(curve), 3)
    if name == "Geom_BezierCurve":
        return _splined(geomconvert.CurveToBSplineCurve(Geom_BezierCurve.DownCast(curve)), 3)
    return None


def pcurve_form(curve) -> CurveForm | None:
    """A pcurve as ``surfnet.span`` takes it; ``None`` for another kind."""
    name = curve.DynamicType().Name()
    if name == "Geom2d_TrimmedCurve":
        return pcurve_form(Geom2d_TrimmedCurve.DownCast(curve).BasisCurve())
    if name == "Geom2d_Line":
        ax = Geom2d_Line.DownCast(curve).Position()
        return CurveForm("line", _xyz(ax.Location()), _xyz(ax.Direction()))
    if name in ("Geom2d_Circle", "Geom2d_Ellipse"):
        c = (Geom2d_Circle if name == "Geom2d_Circle" else Geom2d_Ellipse).DownCast(curve)
        a, b = (c.Radius(),) * 2 if name == "Geom2d_Circle" else (c.MajorRadius(), c.MinorRadius())
        ax = c.Position()
        return CurveForm("conic", _xyz(ax.Location()), a * _xyz(ax.XDirection()),
                         b * _xyz(ax.YDirection()))  # fmt: skip
    if name in ("Geom2d_Hyperbola", "Geom2d_Parabola"):
        cls = Geom2d_Hyperbola if name == "Geom2d_Hyperbola" else Geom2d_Parabola
        return _conic(cls.DownCast(curve), name[7:].lower())
    if name == "Geom2d_BSplineCurve":
        return _splined(Geom2d_BSplineCurve.DownCast(curve), 2)
    if name == "Geom2d_BezierCurve":
        return _splined(geom2dconvert.CurveToBSplineCurve(Geom2d_BezierCurve.DownCast(curve)), 2)
    return None


_ELEMENTARY = {
    "Geom_Plane": (Geom_Plane, "plane"),
    "Geom_CylindricalSurface": (Geom_CylindricalSurface, "cylinder"),
    "Geom_ConicalSurface": (Geom_ConicalSurface, "cone"),
    "Geom_SphericalSurface": (Geom_SphericalSurface, "sphere"),
    "Geom_ToroidalSurface": (Geom_ToroidalSurface, "torus"),
}


def surface_form(surface) -> SurfaceForm | None:
    """A surface as ``surfnet.span`` takes it; ``None`` for another kind."""
    name = surface.DynamicType().Name()
    if name == "Geom_RectangularTrimmedSurface":
        return surface_form(Geom_RectangularTrimmedSurface.DownCast(surface).BasisSurface())
    if name in _ELEMENTARY:
        cls, kind = _ELEMENTARY[name]
        s = cls.DownCast(surface)
        ax = s.Position()
        r1 = r2 = angle = 0.0
        if kind in ("cylinder", "sphere"):
            r1 = s.Radius()
        elif kind == "cone":
            r1, angle = s.RefRadius(), s.SemiAngle()
        elif kind == "torus":
            r1, r2 = s.MajorRadius(), s.MinorRadius()
        axes = (_xyz(d) for d in (ax.XDirection(), ax.YDirection(), ax.Direction()))
        return SurfaceForm(kind, _xyz(ax.Location()), *axes, r1, r2, angle)
    if name == "Geom_BSplineSurface":
        patch, periods = geom_to_patch(Geom_BSplineSurface.DownCast(surface))
        return SurfaceForm("bspline", patch=clamp_and_elevate(patch), periods=periods)
    if name == "Geom_BezierSurface":
        s = geomconvert.SurfaceToBSplineSurface(Geom_BezierSurface.DownCast(surface))
        return SurfaceForm("bspline", patch=geom_to_patch(s)[0])
    if name == "Geom_SurfaceOfLinearExtrusion":
        s = Geom_SurfaceOfLinearExtrusion.DownCast(surface)
        c = curve_form(s.BasisCurve())
        return c and SurfaceForm("extrusion", z=_xyz(s.Direction()), curve=c)
    if name == "Geom_SurfaceOfRevolution":
        s = Geom_SurfaceOfRevolution.DownCast(surface)
        c, ax = curve_form(s.BasisCurve()), s.Axis()
        return c and SurfaceForm("revolution", o=_xyz(ax.Location()), z=_xyz(ax.Direction()),
                                 curve=c)  # fmt: skip
    if name == "Geom_OffsetSurface":  # of a plane, cylinder ...: another one
        same = Geom_OffsetSurface.DownCast(surface).Surface()
        return None if same is None else surface_form(same)
    return None


def _estimate(surface, pc, at, t0: float, t1: float, why: str) -> SpanBound:
    worst = 0.0
    for t in np.linspace(t0, t1, N_ESTIMATE).tolist():
        uv = pc.Value(t)
        worst = max(worst, surface.Value(uv.X(), uv.Y()).Distance(at(t)))
    return SpanBound(SpanStatus.ESTIMATED, worst, math.inf, 0, why)


def _edge_curve(edge):
    """Per edge: ``(form, point at t, range, tolerance)`` of what its images are compared with, its
    3D curve or the vertex of a degenerate one; ``None`` without either."""
    if BRep_Tool.Degenerated(edge):
        v = topexp.FirstVertex(edge)
        if v.IsNull():
            return None
        p = BRep_Tool.Pnt(v)
        return (CurveForm("line", _xyz(p), np.zeros(3)), lambda _t: p, None,
                float(BRep_Tool.Tolerance(v)))  # fmt: skip
    got = BRep_Tool.Curve(edge)
    if len(got) != 3 or got[0] is None:
        return None
    return curve_form(got[0]), got[0].Value, got[1:], float(BRep_Tool.Tolerance(edge))


def _use(surface, S: SurfaceForm | None, pc, edge) -> SpanBound:
    """The bound of one pcurve ``pc = (curve, t0, t1)`` of an edge (``_edge_curve``)."""
    if edge is None or pc[0] is None:
        return SpanBound(SpanStatus.ESTIMATED, 0.0, math.inf, 0, "a curve is missing")
    (C, at, span, tol), (curve, t0, t1) = edge, pc
    q = pcurve_form(curve)
    if S is None or C is None or q is None:
        return _estimate(surface, curve, at, t0, t1, "a form without a bound")
    if span and max(abs(span[0] - t0), abs(span[1] - t1)) > SAME_RANGE * max(t1 - t0, 1e-300):
        return _estimate(surface, curve, at, t0, t1, "its curves state different ranges")
    b = span_bound(S, q, C, t0, t1, tol)
    if b.status is SpanStatus.ESTIMATED:
        return _estimate(surface, curve, at, t0, t1, b.note)
    return b


def boundary_spans(
    handle: ShapeHandle, *, max_pieces: int = MAX_PIECES
) -> tuple[list[EdgeUse], int]:
    """The bound of every edge on every face it bounds (a seam twice), and the number of uses
    left out once ``max_pieces`` polynomial pieces were examined (a fixed amount of work, not of
    time). A degenerate edge is bounded against its vertex and that one's tolerance; an edge
    without a 3D curve is estimated as infinitely far."""
    idx = handle.index
    out: list[EdgeUse] = []
    left = done = 0
    surfaces: dict[int, tuple] = {}
    with occ_guard("boundary_spans"):
        for e, faces in enumerate(idx.edge_faces):
            edge = idx.edge(idx.edges[e])
            of = _edge_curve(edge)
            tol = float(BRep_Tool.Tolerance(edge)) if of is None else of[3]
            for f in dict.fromkeys(faces):
                if done > max_pieces:
                    left += 1
                    continue
                for b in _on_face(idx, edge, of, f, surfaces):
                    done += b.pieces
                    out.append(EdgeUse(str(idx.edges[e]), str(idx.faces[f]), tol, b))
    return out, left


def _on_face(idx, edge, of, f: int, surfaces: dict[int, tuple]) -> list[SpanBound]:
    face = idx.face(idx.faces[f])
    if f not in surfaces:
        g = BRep_Tool.Surface(face)
        surfaces[f] = (g, surface_form(g))
    pcs, (t0, t1) = stored_pcurves(edge, face)
    return [_use(*surfaces[f], (pc, t0, t1), of) for pc in pcs]


def proven_gap(idx, e: int, surfaces: dict[int, tuple]) -> float | None:
    """The proven distance of one edge (0-based) from its images on all its faces, over its whole
    length; ``None`` without a proof. ``surfaces`` keeps the forms of the faces between calls."""
    edge = idx.edge(idx.edges[e])
    of = _edge_curve(edge)
    got = [b.upper_mm for f in dict.fromkeys(idx.edge_faces[e])
           for b in _on_face(idx, edge, of, f, surfaces)]  # fmt: skip
    return max(got) if got and all(map(math.isfinite, got)) else None


def span_verdict(section: dict[str, Any], limit_mm: float) -> str:
    """``pass``: every edge is proven to lie within ``limit_mm`` of all its faces; ``fail``: one
    is proven not to; else ``inconclusive``."""
    d = section["max_deviation_mm"]
    if d["at_least"] > limit_mm:
        return "fail"
    proven = d["of"] == section["edge_uses"] and not section["not_examined"]
    return "pass" if proven and d["at_most"] <= limit_mm else "inconclusive"


def span_summary(uses: list[EdgeUse], left: int = 0, show: int = 10) -> dict[str, Any]:
    """The report's section: counts, the largest proven deviation and the uses that are not
    proven to be within their tolerance (the worst ``show``)."""
    count = {str(s): sum(u.bound.status is s for u in uses) for s in SpanStatus}
    proven = [u for u in uses if math.isfinite(u.bound.upper_mm)]
    open_ = sorted((u for u in uses if u.bound.status is not SpanStatus.WITHIN),
                   key=lambda u: u.bound.lower_mm - u.tolerance_mm, reverse=True)  # fmt: skip
    return {
        "edge_uses": len(uses),
        **count,
        "not_examined": left,
        "max_deviation_mm": {
            "at_least": max((u.bound.lower_mm for u in uses), default=0.0),
            "at_most": max((u.bound.upper_mm for u in proven), default=0.0),
            "of": len(proven),
        },
        "tolerance_too_small": sum(u.bound.status is SpanStatus.EXCEEDS for u in uses),
        "max_edge_tolerance_mm": max((u.tolerance_mm for u in uses), default=0.0),
        "not_within": [
            {"edge": u.edge, "face": u.face, "status": str(u.bound.status),
             "tolerance_mm": u.tolerance_mm, "at_least_mm": u.bound.lower_mm,
             "at_most_mm": u.bound.upper_mm if math.isfinite(u.bound.upper_mm) else None,
             "note": u.bound.note} for u in open_[:show]
        ],
        "statement": "Largest distance between each edge's curve and its image on each of its "
        "faces over the complete edge, read back from the result; 'within' and 'exceeds' are "
        "proven (up to rounding), 'estimated' is sampled only",
    }  # fmt: skip


def edge_gap(handle: ShapeHandle, *, max_pieces: int = MAX_PIECES) -> float:
    """The largest distance (mm) an edge of ``handle`` can have from one of its faces, proven over
    the whole length of every edge; infinite when that could not be bounded."""
    uses, left = boundary_spans(handle, max_pieces=max_pieces)
    return math.inf if left else max((u.bound.upper_mm for u in uses), default=0.0)


__all__ = ["EdgeUse", "boundary_spans", "curve_form", "edge_gap", "pcurve_form", "proven_gap",
           "span_summary", "span_verdict", "surface_form"]  # fmt: skip
