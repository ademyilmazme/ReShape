"""Exact point-to-B-Rep distance by face projection, trim classification and edge fallback.

For a trimmed face F the distance of a point p is

    d(p, F) = min( min over critical points (foot) of |S(u,v) - p| that lie inside the trim,
                   min over the boundary edges of F )

because the minimum of a continuous function on the closed trimmed domain is attained either
in its interior (a critical point of the distance function) or on its boundary. The foot
points come from ``GeomAPI_ProjectPointOnSurf`` (all extrema, not only the lowest), the trim
test from ``BRepTopAdaptor_FClass2d`` (precomputed wire classifier), and the boundary from
``Extrema_ExtPC`` on every edge curve plus the edge end points.

A bounding-box lower bound prunes faces and edges: a candidate is evaluated only while its
box distance is below the best distance found so far.

No tessellation is involved anywhere. Accuracy is that of the OpenCascade extrema solvers
(about 1e-10 to 1e-12 mm on well-conditioned geometry) and is verified by known-answer tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.Extrema import Extrema_ExtPC
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCC.Core.gp import gp_Pnt, gp_Pnt2d
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_ON
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape


def _box(shape, gap: float) -> tuple[np.ndarray, np.ndarray]:
    b = Bnd_Box()
    b.SetGap(gap)
    brepbndlib.AddOptimal(shape, b, True, False)  # exact (not triangulation) box
    x0, y0, z0, x1, y1, z1 = b.Get()
    return np.array([x0, y0, z0]), np.array([x1, y1, z1])


def _box_lb(p: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Distance from point ``p`` to every box (lo/hi: (m, 3))."""
    d = np.maximum(np.maximum(lo - p, p - hi), 0.0)
    return np.sqrt((d * d).sum(axis=1))


@dataclass
class QueryResult:
    distance: np.ndarray  # (n,)
    face: np.ndarray  # (n,) 0-based face index of the nearest face (-1 if edge-only)
    on_boundary: np.ndarray  # (n,) bool, nearest point is on a face boundary edge
    foot: np.ndarray  # (n, 3) nearest point
    n_faces_tested: int = 0
    n_edges_tested: int = 0


class BRepDistance:
    """Exact unsigned distance from points to a B-Rep shell/solid/compound of faces."""

    def __init__(self, shape: TopoDS_Shape, box_gap_mm: float = 1e-6, trim_tol: float = 1e-9):
        self.shape = shape
        self.faces: list = []
        self.surfs: list = []
        self.fclass: list = []
        fm = TopTools_IndexedMapOfShape()
        ex = TopExp_Explorer(shape, TopAbs_FACE)
        while ex.More():
            fm.Add(ex.Current())
            ex.Next()
        lo, hi = [], []
        for i in range(1, fm.Size() + 1):
            f = topods.Face(fm.FindKey(i))
            self.faces.append(f)
            self.surfs.append(BRep_Tool.Surface(f))
            self.fclass.append(BRepTopAdaptor_FClass2d(f, trim_tol))
            a, b = _box(f, box_gap_mm)
            lo.append(a)
            hi.append(b)
        self.f_lo, self.f_hi = np.array(lo), np.array(hi)
        em = TopTools_IndexedMapOfShape()
        ex = TopExp_Explorer(shape, TopAbs_EDGE)
        while ex.More():
            em.Add(ex.Current())
            ex.Next()
        self.edges: list = []
        elo, ehi = [], []
        for i in range(1, em.Size() + 1):
            e = topods.Edge(em.FindKey(i))
            if BRep_Tool.Degenerated(e):
                continue
            ad = BRepAdaptor_Curve(e)
            self.edges.append((ad, ad.FirstParameter(), ad.LastParameter()))
            a, b = _box(e, box_gap_mm)
            elo.append(a)
            ehi.append(b)
        self.e_lo, self.e_hi = np.array(elo).reshape(-1, 3), np.array(ehi).reshape(-1, 3)
        self._proj = GeomAPI_ProjectPointOnSurf()
        self._pc = Extrema_ExtPC()

    # -- single-entity distances ---------------------------------------------------------
    def face_interior(self, k: int, p: np.ndarray):
        """Best (distance, foot) over critical points inside the trim of face ``k``."""
        proj = self._proj
        proj.Init(gp_Pnt(*p), self.surfs[k])
        best, foot = np.inf, None
        surf = self.surfs[k]
        for i in range(1, proj.NbPoints() + 1):
            d = proj.Distance(i)
            if d >= best:
                continue
            u, v = proj.Parameters(i)
            st = self.fclass[k].Perform(gp_Pnt2d(u, v))
            if st == TopAbs_IN or st == TopAbs_ON:
                best, foot = d, np.array(surf.Value(u, v).Coord())
        return best, foot

    def edge_distance(self, j: int, p: np.ndarray):
        ad, a, b = self.edges[j]
        P = gp_Pnt(*p)
        best, foot = np.inf, None
        for t in (a, b):
            q = ad.Value(t)
            d = q.Distance(P)
            if d < best:
                best, foot = d, np.array(q.Coord())
        ext = self._pc
        ext.Initialize(ad, a, b, 1e-12)
        ext.Perform(P)
        if ext.IsDone():
            for i in range(1, ext.NbExt() + 1):
                d = np.sqrt(ext.SquareDistance(i))
                if d < best:
                    best, foot = d, np.array(ext.Point(i).Value().Coord())
        return best, foot

    # -- batch query ---------------------------------------------------------------------
    def distance(self, points: np.ndarray) -> QueryResult:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        n = len(pts)
        dist = np.full(n, np.inf)
        face = np.full(n, -1, dtype=np.int64)
        onb = np.zeros(n, dtype=bool)
        foot = np.zeros((n, 3))
        nf = ne = 0
        for i, p in enumerate(pts):
            lbf = _box_lb(p, self.f_lo, self.f_hi)
            for k in np.argsort(lbf):
                if lbf[k] >= dist[i]:
                    break
                nf += 1
                d, q = self.face_interior(int(k), p)
                if d < dist[i]:
                    dist[i], foot[i], face[i], onb[i] = d, q, k, False
            lbe = _box_lb(p, self.e_lo, self.e_hi)
            for j in np.argsort(lbe):
                if lbe[j] >= dist[i]:
                    break
                ne += 1
                d, q = self.edge_distance(int(j), p)
                if d < dist[i]:
                    dist[i], foot[i], onb[i] = d, q, True
        return QueryResult(dist, face, onb, foot, nf, ne)


def reference_distance(shape: TopoDS_Shape, points: np.ndarray) -> np.ndarray:
    """``BRepExtrema_DistShapeShape`` per point (the existing rsbench B-Rep distance), as a
    cross-check; it is exact on trimmed faces but slower."""
    from OCC.Core.BRep import BRep_Builder
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
    from OCC.Core.TopoDS import TopoDS_Compound

    # a compound of faces: for a solid, DistShapeShape reports 0 for points inside
    comp, bld = TopoDS_Compound(), BRep_Builder()
    bld.MakeCompound(comp)
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        bld.Add(comp, ex.Current())
        ex.Next()
    shape = comp
    out = np.empty(len(points))
    for i, p in enumerate(np.asarray(points, float).reshape(-1, 3)):
        v = BRepBuilderAPI_MakeVertex(gp_Pnt(*p)).Vertex()
        d = BRepExtrema_DistShapeShape(v, shape)
        d.Perform()
        out[i] = d.Value()
    return out
