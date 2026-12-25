"""Faces swept from a spline or offset from one, on a B-spline surface with the same parameters
(report 40).

OpenCascade integrates over a surface of extrusion or of revolution as if it were smooth: its
profile's knots are not asked for. A prism over a spline of 40 spans had a volume 15 to 32 % off and
an area 2 % off, one of 90 graded spans an area 10 % off, and nothing said so; turned faces were up
to 1.3e-3 off. A B-spline surface is integrated from knot to knot. So the face is put on the one
that is the same:

- **along a line**: the profile's poles, twice; exact;
- **about an axis**: the profile's poles turned by the cosine and the sine, which are polynomials of
  degree 9 on arcs of at most a quarter turn here (within 5e-11 of the true ones);
- **offset**: an approximation within ``OFFSET_OFF`` (two such walls of an ABC part had made its
  volume 4 % too small, or 10 % too large at another accuracy).

The parameters stay the same, and with them the trimming curves of the face. The integral then is
off by no more than the distance of the two surfaces times the area.
"""

from __future__ import annotations

import math

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepTools import breptools
from OCC.Core.Geom import (
    Geom_BezierCurve,
    Geom_BSplineCurve,
    Geom_BSplineSurface,
    Geom_OffsetSurface,
    Geom_RectangularTrimmedSurface,
    Geom_SurfaceOfLinearExtrusion,
    Geom_SurfaceOfRevolution,
)
from OCC.Core.GeomAbs import GeomAbs_C0
from OCC.Core.GeomConvert import GeomConvert_ApproxSurface, geomconvert
from OCC.Core.gp import gp_Pnt
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal, TColStd_Array2OfReal
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FORWARD, TopAbs_REVERSED
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_MapOfShape

from .splines import knots, poles, untrimmed, weights

TURN_DEGREE = 9
SAME = 1e-9  # of the size: the new surface has to be this close to the old one
OFFSET_MM = 1e-6  # how close an approximation is asked for
OFFSET_OFF = 1e-4  # ... and how close it has to be, mm
OFFSET_PIECES = 400  # the most of an approximation
SWEPT = {
    "Geom_SurfaceOfLinearExtrusion": Geom_SurfaceOfLinearExtrusion,
    "Geom_SurfaceOfRevolution": Geom_SurfaceOfRevolution,
}


def _profile(curve) -> Geom_BSplineCurve | None:
    """The spline a face was swept from, as a curve of its own; ``None`` for any other kind."""
    c = untrimmed(curve)
    kind = c.DynamicType().Name()
    if kind == "Geom_BezierCurve":
        return geomconvert.CurveToBSplineCurve(Geom_BezierCurve.DownCast(c))
    if kind != "Geom_BSplineCurve":
        return None
    return Geom_BSplineCurve.DownCast(Geom_BSplineCurve.DownCast(c).Copy())


def _turning(lo: float, hi: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Coefficients of the cosine and of the sine between two angles, with knots and
    multiplicities."""
    n = TURN_DEGREE
    ends = np.linspace(lo, hi, max(1, math.ceil((hi - lo) / (0.5 * math.pi) - 1e-9)) + 1)
    t = 0.5 - 0.5 * np.cos((np.arange(n + 1) + 0.5) * np.pi / (n + 1))
    basis = np.ones((n + 1, n + 1))  # Bernstein polynomials at t, built up degree by degree
    basis[:, 1:] = 0.0
    for d in range(1, n + 1):
        old = basis.copy()
        basis[:, 0] = (1.0 - t) * old[:, 0]
        for k in range(1, d + 1):
            basis[:, k] = (1.0 - t) * old[:, k] + t * old[:, k - 1]
    spans, out = list(zip(ends[:-1], ends[1:], strict=True)), []
    for f in (np.cos, np.sin):
        parts = [np.linalg.solve(basis, f(a + t * (b - a))) for a, b in spans]
        for part, (a, b) in zip(parts, spans, strict=True):
            part[0], part[-1] = f(a), f(b)  # neighbours share their end
        out.append(np.concatenate([parts[0][:1], *(p[1:] for p in parts)]))
    counts = np.full(len(ends), n)
    counts[[0, -1]] = n + 1
    return out[0], out[1], ends, counts


def _spline_surface(P, W, ku, mu, kv, mv, du: int, dv: int) -> Geom_BSplineSurface:
    """The surface of the poles ``P[i, j]`` with weights ``W[j]`` along v."""
    nu, nv = P.shape[:2]
    net, wt = TColgp_Array2OfPnt(1, nu, 1, nv), TColStd_Array2OfReal(1, nu, 1, nv)
    for i in range(nu):
        for j in range(nv):
            net.SetValue(i + 1, j + 1, gp_Pnt(*map(float, P[i, j])))
            wt.SetValue(i + 1, j + 1, float(W[i, j]))

    def reals(v):
        a = TColStd_Array1OfReal(1, len(v))
        for i, x in enumerate(v, 1):
            a.SetValue(i, float(x))
        return a

    def counts(v):
        a = TColStd_Array1OfInteger(1, len(v))
        for i, x in enumerate(v, 1):
            a.SetValue(i, int(x))
        return a

    return Geom_BSplineSurface(net, wt, reals(ku), reals(kv), counts(mu), counts(mv), du, dv)


def _begun(c: Geom_BSplineCurve, at: float) -> Geom_BSplineCurve:
    """A closed profile opened at the parameter where the face begins."""
    from .ownperiod import begin

    if c.IsPeriodic():
        first, last = c.FirstParameter(), c.LastParameter()
        begin(c, "", first, last, at)
        c.SetNotPeriodic()
    return c


def _apart(s, out, box) -> float:
    """How far two surfaces lie apart at the same parameters."""
    u0, u1, v0, v1 = box
    places = [(u0 + x * (u1 - u0), v0 + y * (v1 - v0))
              for x in np.linspace(0.0, 1.0, 5) for y in np.linspace(0.0, 1.0, 5)]  # fmt: skip
    return max(s.Value(u, v).Distance(out.Value(u, v)) for u, v in places)


def _near(s: Geom_OffsetSurface, box) -> Geom_BSplineSurface | None:
    """A B-spline surface close to the offset of another surface, if that has knots."""
    base = untrimmed(s.BasisSurface())
    kind = base.DynamicType().Name()
    swept = kind in SWEPT and _profile(SWEPT[kind].DownCast(base).BasisCurve()) is not None
    if kind != "Geom_BSplineSurface" and not swept:
        return None
    try:
        found = GeomConvert_ApproxSurface(
            Geom_RectangularTrimmedSurface(s, *box), OFFSET_MM, GeomAbs_C0, GeomAbs_C0,
            TURN_DEGREE, TURN_DEGREE, OFFSET_PIECES, 1,
        )  # fmt: skip
    except RuntimeError:  # the kernel does not trim every one across the end of its period
        return None
    if not found.HasResult() or found.MaxError() > OFFSET_OFF:
        return None
    out = found.Surface()  # trimming may have moved it on by a period
    return out if _apart(s, out, box) <= OFFSET_OFF else None


def _same_as(face, box) -> Geom_BSplineSurface | None:
    """The B-spline surface that is the surface of ``face``, a swept spline or the offset of one,
    with its parameters."""
    s = untrimmed(BRep_Tool.Surface(face, TopLoc_Location()))
    kind = s.DynamicType().Name()
    u0, u1, v0, v1 = box
    if kind == "Geom_OffsetSurface":
        return _near(Geom_OffsetSurface.DownCast(s), box)
    if kind == "Geom_SurfaceOfLinearExtrusion":
        s = Geom_SurfaceOfLinearExtrusion.DownCast(s)
        if (c := _profile(s.BasisCurve())) is None:
            return None
        c = _begun(c, u0)
        p, w = poles(c), weights(c)
        d = np.array(s.Direction().Coord())
        net = np.stack([p + v0 * d, p + v1 * d], axis=1)
        k, m = np.unique(knots(c), return_counts=True)
        out = _spline_surface(net, np.stack([w, w], axis=1), k, m, [v0, v1], [2, 2], c.Degree(), 1)
    elif kind == "Geom_SurfaceOfRevolution":
        s = Geom_SurfaceOfRevolution.DownCast(s)
        if (c := _profile(s.BasisCurve())) is None:
            return None
        c = _begun(c, v0)
        p, w = poles(c), weights(c)
        axis = s.Axis()
        o, a = np.array(axis.Location().Coord()), np.array(axis.Direction().Coord())
        on = o + np.outer((p - o) @ a, a)
        out_of, across = p - on, np.cross(a, p - on)
        cos, sin, ends, counts = _turning(u0, u1)
        net = on[None] + cos[:, None, None] * out_of[None] + sin[:, None, None] * across[None]
        k, m = np.unique(knots(c), return_counts=True)
        even = np.tile(w, (len(cos), 1))
        out = _spline_surface(net, even, ends, counts, k, m, TURN_DEGREE, c.Degree())
    else:
        return None
    size = max(float(np.ptp(p, axis=0).max()), float(np.abs(p).max()), abs(v1 - v0))
    return out if _apart(s, out, box) <= SAME * size else None


def put_on(face, surface) -> None:
    """``face`` itself is changed: it lies on ``surface``, which is the same as its own one with the
    same parameters (in the face's own frame). The trimming curves and the tolerances stay what
    they are."""
    build, both = BRep_Builder(), (TopAbs_FORWARD, TopAbs_REVERSED)
    # from behind, a seam's two curves come the other way round
    front = topods.Face(face.Oriented(TopAbs_FORWARD))
    todo, seen, ex = [], TopTools_MapOfShape(), TopExp_Explorer(face, TopAbs_EDGE)
    while ex.More():
        e = topods.Edge(ex.Current())
        ex.Next()
        if not seen.Add(e):
            continue
        ways = both if BRep_Tool.IsClosed(e, face) else both[:1]
        got = [BRep_Tool.CurveOnSurface(topods.Edge(e.Oriented(w)), front) for w in ways]
        todo.append((e, [g[0] for g in got], got[0][1], got[0][2]))
    loc = TopLoc_Location()
    BRep_Tool.Surface(face, loc)
    build.UpdateFace(face, surface, loc, BRep_Tool.Tolerance(face))
    for e, curves, first, last in todo:
        build.UpdateEdge(e, *curves, surface, loc, BRep_Tool.Tolerance(e))
        build.Range(e, surface, loc, first, last)


def on_splines(face):
    """``face`` itself, or a copy of it on the B-spline surface that is the same when it is swept
    from a spline or offset from one."""
    surface = _same_as(face, breptools.UVBounds(face))
    if surface is None:
        return face
    out = topods.Face(BRepBuilderAPI_Copy(face).Shape())
    put_on(out, surface)
    return out


__all__ = ["on_splines", "put_on"]
