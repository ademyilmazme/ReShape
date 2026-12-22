"""Every edge of a finished shape against its own tolerance, over its complete length (report 39).

``boundary_spans`` reads the curves, pcurves and surfaces back from the shape (what a CAD system
gets, not what the solver intended) and bounds the distance of each edge from each of its faces
with ``surfnet.span``: *within* and *exceeds* are proven, *unresolved* is neither, *estimated*
stands for a form the bound does not cover and is never counted as proven. It changes nothing."""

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
    Geom_Line,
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
    Geom2d_Line,
    Geom2d_TrimmedCurve,
)
from OCC.Core.Geom2dConvert import geom2dconvert
from OCC.Core.GeomConvert import geomconvert

from ..geometry.bspline import Patch, extend_domain
from ..surfnet.span import CurveForm, SpanBound, SpanStatus, SurfaceForm, span_bound
from .convert import geom_to_patch, stored_pcurves
from .guard import occ_guard
from .shapes import ShapeHandle

N_ESTIMATE = 65
MAX_PIECES = 600_000  # about two minutes (SimJEB 9, 371 faces: 250 000)
OVERSHOOT = 0.02  # share of the parameter range


@dataclass(frozen=True, slots=True)
class EdgeUse:
    edge: str
    face: str
    tolerance_mm: float
    bound: SpanBound


def _xyz(p) -> np.ndarray:
    return np.array(p.Coord(), float)


def _splined(c, dim: int) -> CurveForm:
    if c.IsPeriodic():
        c = (Geom_BSplineCurve if dim == 3 else Geom2d_BSplineCurve).DownCast(c.Copy())
        c.SetNotPeriodic()
    n = range(1, c.NbPoles() + 1)
    knots = np.repeat([c.Knot(i) for i in range(1, c.NbKnots() + 1)],
                      [c.Multiplicity(i) for i in range(1, c.NbKnots() + 1)])  # fmt: skip
    return CurveForm("bspline", poles=np.array([_xyz(c.Pole(i)) for i in n]),
                     weights=np.array([c.Weight(i) for i in n]),
                     knots=knots, p=c.Degree())  # fmt: skip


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


def surface_form(surface) -> tuple[SurfaceForm | None, tuple[float | None, float | None]]:
    """A surface as ``surfnet.span`` takes it (``None`` for another kind) and the periods of a
    periodic B-spline, whose pcurves may lie whole periods off its knots."""
    name = surface.DynamicType().Name()
    off = (None, None)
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
        return SurfaceForm(kind, _xyz(ax.Location()), *axes, r1, r2, angle), off
    if name == "Geom_BSplineSurface":
        s = Geom_BSplineSurface.DownCast(surface.Copy())
        patch, periods = geom_to_patch(s)
        return SurfaceForm("bspline", patch=patch), periods
    if name == "Geom_BezierSurface":
        s = geomconvert.SurfaceToBSplineSurface(Geom_BezierSurface.DownCast(surface))
        return SurfaceForm("bspline", patch=geom_to_patch(s)[0]), off
    if name == "Geom_SurfaceOfLinearExtrusion":
        s = Geom_SurfaceOfLinearExtrusion.DownCast(surface)
        c = curve_form(s.BasisCurve())
        return c and SurfaceForm("extrusion", z=_xyz(s.Direction()), curve=c), off
    if name == "Geom_SurfaceOfRevolution":
        s = Geom_SurfaceOfRevolution.DownCast(surface)
        c, ax = curve_form(s.BasisCurve()), s.Axis()
        return c and SurfaceForm("revolution", o=_xyz(ax.Location()), z=_xyz(ax.Direction()),
                                 curve=c), off  # fmt: skip
    return None, off


def _unrolled(
    q: CurveForm, S: SurfaceForm, periods, t0: float, t1: float
) -> tuple[CurveForm, SurfaceForm]:
    """On a periodic B-spline surface: ``q`` moved by whole periods to start on its knots, and
    the surface repeated once more where ``q`` runs across the seam (the kernel wraps the
    parameter there)."""
    if S.kind != "bspline" or not any(periods):
        return q, S
    uv = q.at(np.unique(np.clip(np.r_[np.linspace(t0, t1, N_ESTIMATE), q.breaks()], t0, t1)))[0]
    shift, patch = np.zeros(2), S.patch
    for i, (rng, per) in enumerate(zip((patch.u_range, patch.v_range), periods, strict=True)):
        if per:
            lo, hi = float(uv[:, i].min()), float(uv[:, i].max())
            slack = 1e-6 * per  # a pcurve along the seam stays on it
            shift[i] = -per * math.floor((lo - rng[0] + slack) / per)
            if hi + shift[i] > rng[1] + slack:
                patch = repeated(patch, i, per)
    if shift.any():
        q = (CurveForm("bspline", poles=q.poles + shift, weights=q.weights, knots=q.knots, p=q.p)
             if q.kind == "bspline" else CurveForm(q.kind, q.o + shift, q.x, q.y))  # fmt: skip
    return q, S if patch is S.patch else SurfaceForm("bspline", patch=patch)


def repeated(patch: Patch, axis: int, period: float) -> Patch:
    """A closed patch (clamped) followed by itself along ``axis``: over two periods."""
    P, W = (patch.poles, patch.weights) if axis == 0 else (
        patch.poles.swapaxes(0, 1), patch.weights.T)  # fmt: skip
    k, p = (patch.uknots, patch.p) if axis == 0 else (patch.vknots, patch.q)
    P, W = np.concatenate([P, P[1:]]), np.concatenate([W, W[1:]])
    k = np.concatenate([k[:-1], k[p + 1 :] + period])
    if axis == 0:
        return Patch(P, W, k, patch.vknots, patch.p, patch.q)
    return Patch(P.swapaxes(0, 1), W.T, patch.uknots, k, patch.p, patch.q)


def _covering(q: CurveForm, S: SurfaceForm, t0: float, t1: float) -> SurfaceForm | None:
    """``S`` with its end polynomials continued to all of ``q``, as the kernel evaluates a pcurve
    that overshoots the knots (by up to ``OVERSHOOT`` of them; ``None`` beyond)."""
    if S.kind != "bspline":
        return S
    (u0, u1), (v0, v1) = S.patch.u_range, S.patch.v_range
    a, b = np.array([u0, v0]), np.array([u1, v1])
    if q.kind == "bspline" and (q.poles >= a).all() and (q.poles <= b).all():
        return S
    cuts = np.unique(np.clip(np.r_[t0, q.breaks(), t1], t0, t1))
    at = np.linspace(0.0, 1.0, 9)
    box = q.at((cuts[:-1, None] + np.diff(cuts)[:, None] * at).ravel())[0]
    lo, hi = box.min(axis=0), box.max(axis=0)
    lo, hi = np.where(lo < a, lo - 0.25 * (a - lo), lo), np.where(hi > b, hi + 0.25 * (hi - b), hi)
    if (lo >= a).all() and (hi <= b).all():
        return S
    if (np.maximum(a - lo, hi - b) > OVERSHOOT * (b - a)).any():
        return None
    lo, hi = np.minimum(lo, a), np.maximum(hi, b)
    return SurfaceForm("bspline", patch=extend_domain(S.patch, lo[0], hi[0], lo[1], hi[1]))


def _estimate(surface, pc, curve, t0: float, t1: float, why: str) -> SpanBound:
    worst = 0.0
    for t in np.linspace(t0, t1, N_ESTIMATE).tolist():
        uv = pc.Value(t)
        worst = max(worst, surface.Value(uv.X(), uv.Y()).Distance(curve.Value(t)))
    return SpanBound(SpanStatus.ESTIMATED, worst, math.inf, 0, why)


def boundary_spans(
    handle: ShapeHandle, *, max_pieces: int = MAX_PIECES
) -> tuple[list[EdgeUse], int]:
    """The bound of every edge on every face it bounds (a seam twice), and the number of uses
    left out once ``max_pieces`` polynomial pieces were examined (a fixed amount of work, not of
    time). Degenerate edges have no curve and are left to the vertices; edges without a 3D curve
    are estimated as infinitely far."""
    idx = handle.index
    out: list[EdgeUse] = []
    left = done = 0
    surfaces: dict[int, tuple] = {}
    with occ_guard("boundary_spans"):
        for e, faces in enumerate(idx.edge_faces):
            edge = idx.edge(idx.edges[e])
            if BRep_Tool.Degenerated(edge):
                continue
            got = BRep_Tool.Curve(edge)
            curve = got[0] if len(got) == 3 else None
            tol = float(BRep_Tool.Tolerance(edge))
            C = None if curve is None else curve_form(curve)
            for f in dict.fromkeys(faces):
                if done > max_pieces:
                    left += 1
                    continue
                face = idx.face(idx.faces[f])
                if f not in surfaces:
                    g = BRep_Tool.Surface(face)
                    surfaces[f] = (g, *surface_form(g))
                g, S, periods = surfaces[f]
                pcs, (t0, t1) = stored_pcurves(edge, face)
                for pc in pcs:
                    if curve is None or pc is None:
                        b = SpanBound(SpanStatus.ESTIMATED, 0.0, math.inf, 0, "a curve is missing")
                    else:
                        q = pcurve_form(pc)
                        if S is None or C is None or q is None:
                            b = _estimate(g, pc, curve, t0, t1, "a form without a bound")
                        else:
                            q, on = _unrolled(q, S, periods, t0, t1)
                            on = _covering(q, on, t0, t1)
                            b = None if on is None else span_bound(on, q, C, t0, t1, tol)
                            if b is None or b.status is SpanStatus.ESTIMATED:
                                b = _estimate(g, pc, curve, t0, t1,
                                              "outside the surface's knots" if b is None
                                              else b.note)  # fmt: skip
                    done += b.pieces
                    out.append(EdgeUse(str(idx.edges[e]), str(idx.faces[f]), tol, b))
    return out, left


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


__all__ = ["EdgeUse", "boundary_spans", "curve_form", "edge_gap", "pcurve_form", "span_summary",
           "span_verdict", "surface_form"]  # fmt: skip
