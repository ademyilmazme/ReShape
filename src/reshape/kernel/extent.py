"""Boxes that contain a face or an edge: geometry, never a mesh.

What is farther away than the best foot so far is not looked at, and that is only right when the
box holds the whole face. The kernel's tight box does not hold a wavy one: it searches for the
extremes from a few starting points, and on random spline surfaces of nine poles each way the face
was up to 2 mm outside. Its other box holds every pole, trimmed away or not, and with that twice
as many faces are asked.

Here a coordinate of a face is extreme on its border, or where the surface is level in it. A
spline is level only in a cell where the differences of the poles change their sign: the poles of
those cells and the boxes of the edges make the box. An offset surface is level where its basis is
and also where it folds, past the radius of curvature of the basis: there all poles count. An
extrusion is level along whole lines, which end on its border: its edges make the box. A surface
of revolution and a torus that goes through itself lie in the hull of their exact patches."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
from OCC.Core.BRepTools import breptools
from OCC.Core.Geom import (
    Geom_BSplineSurface,
    Geom_OffsetSurface,
    Geom_Parabola,
    Geom_ToroidalSurface,
    Geom_TrimmedCurve,
)
from OCC.Core.GeomAbs import GeomAbs_OffsetCurve, GeomAbs_Parabola
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import topexp
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from ..core.errors import KernelError
from ..geometry.bernstein import restricted
from ..geometry.unroll import window
from . import splines
from .bezier import face_patches
from .shapes import ShapeHandle

CELLS = 16  # a surface is cut into at least so many pieces each way: with 8, a tenth more faces of
# ABC 1964 are asked
PIECES = 8  # ... and a patch into so many: their poles are 64 times nearer to it than its own


def boxes(faces: list, edges: list, gap_mm: float) -> tuple[np.ndarray, np.ndarray]:
    """``(n, 2, 3)`` boxes (lo, hi) of the ``faces`` and of the ``edges``, ``gap_mm`` larger. The
    edges are all that bound a face, but for the ones without a length."""
    of_edge, place = np.empty((len(edges), 2, 3)), TopTools_IndexedMapOfShape()
    beside = np.zeros(len(edges))  # how far the face may go past its edge
    for j, edge in enumerate(edges):
        of_edge[j] = _of_edge(edge, gap_mm)
        beside[j] = BRep_Tool.Tolerance(edge)
        place.Add(edge)
    of_face = np.empty((len(faces), 2, 3))
    for k, face in enumerate(faces):
        inner = _inner(face, gap_mm)
        if inner is None:
            inner = _kernels(face, gap_mm)
        own = TopTools_IndexedMapOfShape()
        topexp.MapShapes(face, TopAbs_EDGE, own)
        at = [place.FindIndex(own.FindKey(i + 1)) - 1 for i in range(own.Size())]
        at = [j for j in at if j >= 0]
        lo = np.vstack([inner[:1], of_edge[at, 0] - beside[at, None]])
        hi = np.vstack([inner[1:], of_edge[at, 1] + beside[at, None]])
        of_face[k] = lo.min(0), hi.max(0)
    return of_face, of_edge


def _corners(box: Bnd_Box) -> np.ndarray:
    return np.array(box.Get()).reshape(2, 3)


def _tight(shape, gap_mm: float, tolerances: bool = False) -> np.ndarray:
    box = Bnd_Box()
    box.SetGap(gap_mm)
    brepbndlib.AddOptimal(shape, box, False, tolerances)
    return _corners(box)


def _safe(shape, gap_mm: float) -> np.ndarray:
    box = Bnd_Box()
    box.SetGap(gap_mm)
    brepbndlib.Add(shape, box, False)
    return _corners(box)


def parabola(edge):
    """An edge on a parabola as the spline it is, ``None`` for another edge. Of a parabola the
    kernel's boxes know no extreme but the apex: up to 2 mm too little on arcs of 20 mm."""
    curve = BRepAdaptor_Curve(edge)
    if curve.GetType() != GeomAbs_Parabola:
        return None
    ends = curve.FirstParameter(), curve.LastParameter()
    arc = Geom_TrimmedCurve(Geom_Parabola(curve.Parabola()), *ends)
    return BRepBuilderAPI_MakeEdge(geomconvert.CurveToBSplineCurve(arc)).Edge()


def _of_edge(edge, gap_mm: float) -> np.ndarray:
    """The kernel's tight box of an edge. It misses the folds of an offset curve, so the safe one is
    taken there."""
    if BRepAdaptor_Curve(edge).GetType() == GeomAbs_OffsetCurve:
        return _safe(edge, gap_mm)
    return _tight(parabola(edge) or edge, gap_mm)


def _hull(face, gap_mm: float) -> np.ndarray | None:
    """The box of the poles of the face's exact patches; ``None`` where they do not hold it."""
    try:
        C = face_patches(ShapeHandle.from_shape(face, "extent"), 0).ctrl
    except KernelError:
        return None
    if not (C[..., 3] > 0.0).all():
        return None
    cut = np.linspace(0.0, 1.0, PIECES + 1)
    for axis in (1, 2):
        a, b = (np.tile(x, len(C)) for x in (cut[:-1], cut[1:]))
        C = restricted(np.repeat(C, PIECES, axis=0), axis, a, b)
    X = (C[..., :3] / C[..., 3:]).reshape(-1, 3)
    return np.array([X.min(0) - gap_mm, X.max(0) + gap_mm])


def _kernels(face, gap_mm: float) -> np.ndarray:
    """The kernel's own box of a face that is not on a spline: the tight one for the elementary
    surfaces, with the tolerances of the edges it takes it from, and the safe one for the others.
    Neither holds every surface of revolution or every torus with a tube larger than its ring (up
    to 0.46 and 2.3 mm outside on parts of 20 mm): of those the hull is taken."""
    surface = splines.untrimmed(BRep_Tool.Surface(face))
    if surface.IsKind("Geom_SurfaceOfRevolution") or _through_itself(surface):
        hull = _hull(face, gap_mm)
        if hull is not None:
            return hull
    if surface.IsKind("Geom_ElementarySurface") or surface.IsKind("Geom_BSplineSurface"):
        return _tight(face, gap_mm, True)
    return _safe(face, gap_mm)


def _through_itself(surface) -> bool:
    if not surface.IsKind("Geom_ToroidalSurface"):
        return False
    torus = Geom_ToroidalSurface.DownCast(surface)
    return torus.MinorRadius() > torus.MajorRadius()


def _inner(face, gap_mm: float) -> np.ndarray | None:
    """The box of the poles of all cells in which a spline or a Bezier surface, or an offset of one,
    can be level (reversed and infinite where there is none, as for an extrusion or an offset of
    one), or ``None`` for another surface."""
    surface, away = splines.untrimmed(BRep_Tool.Surface(face)), gap_mm
    folds = surface.IsKind("Geom_OffsetSurface")
    if folds:
        offset = Geom_OffsetSurface.DownCast(surface)
        surface, away = splines.untrimmed(offset.BasisSurface()), away + abs(offset.Offset())
    if surface.IsKind("Geom_SurfaceOfLinearExtrusion"):
        return np.array([[np.inf] * 3, [-np.inf] * 3])
    if surface.IsKind("Geom_BezierSurface"):  # of a trimmed one the kernel boxes a few points only
        surface = geomconvert.SurfaceToBSplineSurface(surface)
    if not surface.IsKind("Geom_BSplineSurface"):
        return None
    net = _net(Geom_BSplineSurface.DownCast(surface), breptools.UVBounds(face))
    if net is None:
        return None
    out = np.array([[np.inf] * 3, [-np.inf] * 3])
    pw, size = net
    for x in range(3):
        cell = sliding_window_view(pw[..., x] / pw[..., 3], size)
        lo, hi = cell.min((-1, -2)), cell.max((-1, -2))
        level = folds | _level(pw[..., [x, 3]], size, lo, hi)
        if level.any():
            out[:, x] = lo[level].min() - away, hi[level].max() + away
    return out


def _net(s: Geom_BSplineSurface, bounds) -> tuple[np.ndarray, tuple[int, int]] | None:
    """Homogeneous poles of the surface on exactly the parameter ``bounds`` of the face, cut into
    ``CELLS`` pieces or more each way, and how many of them make a cell. ``None`` for a surface of
    four poles, which has its extremes on the border: the kernel's box is right there."""
    period = (s.UPeriod() if s.IsUPeriodic() else None, s.VPeriod() if s.IsVPeriodic() else None)
    if any(period):
        s = Geom_BSplineSurface.DownCast(s.Copy())
        s.SetUNotPeriodic()
        s.SetVNotPeriodic()
    P, w = splines.poles(s), splines.weights(s)[..., None]
    if P.shape[:2] == (2, 2):
        return None
    pw, degree = np.concatenate([P * w, w], -1), (s.UDegree(), s.VDegree())
    for c, way in enumerate("UV"):
        got = window(np.swapaxes(pw, 0, c), splines.knots(s, way), degree[c],
                     *bounds[2 * c : 2 * c + 2], period[c], CELLS)  # fmt: skip
        if got is None:
            return None
        pw = np.swapaxes(got[0], 0, c)
    return (pw, (degree[0] + 1, degree[1] + 1)) if (pw[..., 3] > 0.0).all() else None


def _level(pw: np.ndarray, size: tuple[int, int], lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """In which cells a coordinate, given as poles times weights and weights, can be level both
    ways or have a crease that is higher or lower than both sides: ``N / w`` rises where ``N - f w``
    does, ``f`` its value there, which is between ``lo`` and ``hi`` of the cell."""
    out = np.ones(lo.shape, bool)
    for c in (0, 1):
        wide, pad = list(size), [(0, 0)] * 2  # one more difference on either side: of the next cell
        wide[c], pad[c] = size[c] + 1, (1, 1)
        d = np.diff(pw, axis=c)
        N, w = (sliding_window_view(np.pad(d[..., i], pad, mode="edge"), wide) for i in (0, 1))
        a, b = N - lo[..., None, None] * w, N - hi[..., None, None] * w
        rises, falls = (np.minimum(a, b) > 0.0), (np.maximum(a, b) < 0.0)
        out &= ~(rises.all((-1, -2)) | falls.all((-1, -2)))
    return out


__all__ = ["boxes"]
