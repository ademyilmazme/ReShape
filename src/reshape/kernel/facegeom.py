"""Per-face geometry queries of the relative S4 check (P5.1).

- ``face_boxes``: an axis-aligned box per face that **contains** the face. It is computed from
  the geometry, never from a triangulation (``BRepBndLib.Add`` with ``useTriangulation=False``:
  closed-form boxes of analytic surfaces over the face's (u, v) bounds, the convex hull of the
  poles of a B-spline segment), enlarged by the face tolerance;
- ``face_distances``: ``BRepExtrema_DistShapeShape`` between two faces (the query the frozen
  rule of the S4 study uses as its "exact distance"; a numerical global minimisation);
- ``edge_points``: 3D points of edges at given edge parameters (the morph keeps edge ranges);
- ``surface_deviation``: per face, how far the surface of one shape lies from the same face's
  surface in another shape with the same entity order (STEP round trip): the maximum pole
  difference when both are B-splines with equal knots, degrees and weights (exact by the convex
  hull property), else the maximum over a grid of the face's (u, v) box (sampled).
"""

from __future__ import annotations

import numpy as np
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.BRepTools import breptools
from OCC.Core.Extrema import Extrema_ExtFlag_MIN
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.GeomAbs import GeomAbs_BSplineSurface, GeomAbs_Plane

from .guard import occ_guard
from .shapes import ShapeHandle


def face_boxes(handle: ShapeHandle) -> np.ndarray:
    """``(n_faces, 2, 3)`` boxes (lo, hi) that contain each face (geometry, not mesh)."""
    idx = handle.index
    out = np.zeros((len(idx.faces), 2, 3))
    with occ_guard("face_boxes"):
        for k, fid in enumerate(idx.faces):
            box = Bnd_Box()
            brepbndlib.Add(idx.face(fid), box, False)
            x0, y0, z0, x1, y1, z1 = box.Get()
            out[k] = ((x0, y0, z0), (x1, y1, z1))
    return out


def face_uv_bounds(handle: ShapeHandle) -> np.ndarray:
    """``(n_faces, 4)``: ``u0, u1, v0, v1`` of each face's trimming domain (``UVBounds``)."""
    idx = handle.index
    with occ_guard("face_uv_bounds"):
        return np.array([breptools.UVBounds(idx.face(f)) for f in idx.faces], float).reshape(-1, 4)


def face_is_plane(handle: ShapeHandle) -> np.ndarray:
    idx = handle.index
    with occ_guard("face_types"):
        return np.array([BRepAdaptor_Surface(idx.face(f), True).GetType() == GeomAbs_Plane
                         for f in idx.faces])  # fmt: skip


def face_distance(handle: ShapeHandle, i: int, j: int) -> float | None:
    """``BRepExtrema_DistShapeShape`` between faces ``i`` and ``j`` (``None`` if not done)."""
    idx = handle.index
    with occ_guard("selfint_exact_distance"):
        d = BRepExtrema_DistShapeShape(idx.face(idx.faces[i]), idx.face(idx.faces[j]), 1e-7,
                                       Extrema_ExtFlag_MIN)  # fmt: skip
        if not d.IsDone() or d.NbSolution() == 0:
            return None
        return float(d.Value())


def edge_points(handle: ShapeHandle, e: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Edge parameters ``t`` (``n`` evenly spaced over the range) and the 3D points there."""
    idx = handle.index
    with occ_guard("edge_points"):
        c = BRepAdaptor_Curve(idx.edge(idx.edges[e]))
        t = np.linspace(c.FirstParameter(), c.LastParameter(), n)
        return t, np.array([c.Value(float(x)).Coord() for x in t])


def edge_points_at(handle: ShapeHandle, e: int, t: np.ndarray) -> np.ndarray:
    idx = handle.index
    with occ_guard("edge_points"):
        c = BRepAdaptor_Curve(idx.edge(idx.edges[e]))
        return np.array([c.Value(float(x)).Coord() for x in t])


def _bspline(face) -> Geom_BSplineSurface | None:
    if BRepAdaptor_Surface(face, False).GetType() != GeomAbs_BSplineSurface:
        return None
    return Geom_BSplineSurface.DownCast(BRep_Tool.Surface(face))


def _same_structure(a: Geom_BSplineSurface, b: Geom_BSplineSurface) -> bool:
    if (a.NbUPoles(), a.NbVPoles(), a.UDegree(), a.VDegree()) != (
        b.NbUPoles(), b.NbVPoles(), b.UDegree(), b.VDegree()
    ):  # fmt: skip
        return False
    ka = np.r_[list(a.UKnots()), list(a.VKnots())]
    kb = np.r_[list(b.UKnots()), list(b.VKnots())]
    if ka.shape != kb.shape or np.abs(ka - kb).max() > 1e-12:
        return False
    ma = list(a.UMultiplicities()) + list(a.VMultiplicities())
    mb = list(b.UMultiplicities()) + list(b.VMultiplicities())
    if ma != mb:
        return False
    for i in range(1, a.NbUPoles() + 1):
        for j in range(1, a.NbVPoles() + 1):
            if abs(a.Weight(i, j) - b.Weight(i, j)) > 1e-14 or a.Weight(i, j) <= 0:
                return False
    return True


def surface_deviation(a: ShapeHandle, b: ShapeHandle, n_grid: int = 9) -> list[tuple[float, str]]:
    """Per face ``(deviation mm, basis)`` of the surface of ``b`` from that of ``a`` (same entity
    order). ``basis`` is ``exact`` (pole difference of identical B-spline structures) or
    ``sampled`` (grid over the face's (u, v) box, both evaluated at the same (u, v))."""
    out: list[tuple[float, str]] = []
    ia, ib = a.index, b.index
    with occ_guard("surface_deviation"):
        for fa_id, fb_id in zip(ia.faces, ib.faces, strict=True):
            fa, fb = ia.face(fa_id), ib.face(fb_id)
            sa, sb = _bspline(fa), _bspline(fb)
            if sa is not None and sb is not None and _same_structure(sa, sb):
                d = max(sa.Pole(i, j).Distance(sb.Pole(i, j))
                        for i in range(1, sa.NbUPoles() + 1)
                        for j in range(1, sa.NbVPoles() + 1))  # fmt: skip
                out.append((float(d), "exact"))
                continue
            u0, u1, v0, v1 = breptools.UVBounds(fa)
            Sa, Sb = BRep_Tool.Surface(fa), BRep_Tool.Surface(fb)
            d = 0.0
            for u in np.linspace(u0, u1, n_grid):
                for v in np.linspace(v0, v1, n_grid):
                    d = max(d, Sa.Value(float(u), float(v)).Distance(Sb.Value(float(u), float(v))))
            out.append((float(d), "sampled"))
    return out


__all__ = [
    "edge_points",
    "edge_points_at",
    "face_boxes",
    "face_distance",
    "face_is_plane",
    "face_uv_bounds",
    "surface_deviation",
]
