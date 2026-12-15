"""Exact point-to-B-Rep distance for the independent benchmark evaluator.

Reviewed promotion of ``research/prototypes/exact_eval/occ_distance.py`` (Phase 3 probe). It
stays inside ``rsbench``: the benchmark must not import ``reshape`` (ADR-020). Changes against
the prototype:

- prefilter boxes use ``AddOptimal(shape, box, False, False)``: the prototype passed ``True`` for
  *useTriangulation*, which gives inscribed boxes on a tessellated shape and can make the box
  prefilter skip the nearest face;
- faces and edges are enumerated with ``TopExp.MapShapes`` so indices equal the face and edge
  maps of ``rsbench.occ_utils``;
- the trim classifier is built from the face with forward orientation and re-frames periodic
  parameters (``Perform(pnt, True)``).

For a trimmed face ``F``: ``d(p, F) = min(interior critical points of |S(u,v)-p| inside the trim,
min over the boundary edges)``. Only the unsigned distance to the faces is computed (a
``BRepExtrema_DistShapeShape`` against a solid returns 0 inside the material).

``face_points`` gives exact surface points on a (u, v) grid inside the trim of each face. The
maximum of exact distances over such samples is a *lower* bound of the true maximum; no upper
bound is claimed (``basis="estimated"``, ``upper=None``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepTools import breptools
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.Extrema import Extrema_ExtPC
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCC.Core.gp import gp_Pnt, gp_Pnt2d
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_IN, TopAbs_ON
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape


def _box(shape: TopoDS_Shape, gap: float) -> tuple[np.ndarray, np.ndarray]:
    b = Bnd_Box()
    b.SetGap(gap)
    brepbndlib.AddOptimal(shape, b, False, False)  # geometry, never the triangulation
    x0, y0, z0, x1, y1, z1 = b.Get()
    return np.array([x0, y0, z0]), np.array([x1, y1, z1])


def _box_lb(p: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    d = np.maximum(np.maximum(lo - p, p - hi), 0.0)
    return np.sqrt((d * d).sum(axis=1))


@dataclass(frozen=True)
class QueryResult:
    distance: np.ndarray  # (n,) mm
    face: np.ndarray  # (n,) 0-based nearest face when the foot is interior, else -1
    foot: np.ndarray  # (n, 3)


class BRepDistance:
    """Exact unsigned distance from points to the faces of a shell, solid or compound."""

    def __init__(self, shape: TopoDS_Shape, box_gap_mm: float = 1e-6, trim_tol: float = 1e-9):
        self.surfs, self.fclass = [], []
        fm = TopTools_IndexedMapOfShape()
        topexp.MapShapes(shape, TopAbs_FACE, fm)
        lo, hi = [], []
        for i in range(1, fm.Size() + 1):
            f = topods.Face(fm.FindKey(i))
            self.surfs.append(BRep_Tool.Surface(f))
            self.fclass.append(
                BRepTopAdaptor_FClass2d(topods.Face(f.Oriented(TopAbs_FORWARD)), trim_tol)
            )
            a, b = _box(f, box_gap_mm)
            lo.append(a)
            hi.append(b)
        self.f_lo, self.f_hi = np.array(lo).reshape(-1, 3), np.array(hi).reshape(-1, 3)
        em = TopTools_IndexedMapOfShape()
        topexp.MapShapes(shape, TopAbs_EDGE, em)
        self.edges = []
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

    def _face(self, k: int, p: np.ndarray):
        proj, surf = self._proj, self.surfs[k]
        proj.Init(gp_Pnt(*map(float, p)), surf)
        best, foot = np.inf, None
        for i in range(1, proj.NbPoints() + 1):
            d = proj.Distance(i)
            if d >= best:
                continue
            u, v = proj.Parameters(i)
            if self.fclass[k].Perform(gp_Pnt2d(u, v), True) in (TopAbs_IN, TopAbs_ON):
                best, foot = d, np.array(surf.Value(u, v).Coord())
        return best, foot

    def _edge(self, j: int, p: np.ndarray):
        ad, a, b = self.edges[j]
        pt = gp_Pnt(*map(float, p))
        best, foot = np.inf, None
        for t in (a, b):
            q = ad.Value(t)
            if q.Distance(pt) < best:
                best, foot = q.Distance(pt), np.array(q.Coord())
        self._pc.Initialize(ad, a, b, 1e-12)
        self._pc.Perform(pt)
        if self._pc.IsDone():
            for i in range(1, self._pc.NbExt() + 1):
                d = float(np.sqrt(self._pc.SquareDistance(i)))
                if d < best:
                    best, foot = d, np.array(self._pc.Point(i).Value().Coord())
        return best, foot

    def distance(self, points: np.ndarray) -> QueryResult:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        dist = np.full(len(pts), np.inf)
        face = np.full(len(pts), -1, dtype=np.int64)
        foot = np.zeros((len(pts), 3))
        for i, p in enumerate(pts):
            lbf = _box_lb(p, self.f_lo, self.f_hi)
            for k in np.argsort(lbf, kind="stable"):
                if lbf[k] >= dist[i]:
                    break
                d, q = self._face(int(k), p)
                if d < dist[i]:
                    dist[i], foot[i], face[i] = d, q, k
            lbe = _box_lb(p, self.e_lo, self.e_hi)
            for j in np.argsort(lbe, kind="stable"):
                if lbe[j] >= dist[i]:
                    break
                d, q = self._edge(int(j), p)
                if d < dist[i]:
                    dist[i], foot[i], face[i] = d, q, -1
        return QueryResult(dist, face, foot)


def face_points(shape: TopoDS_Shape, n: int = 5) -> np.ndarray:
    """Exact surface points on an ``n`` x ``n`` interior (u, v) grid inside every face's trim."""
    fm = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_FACE, fm)
    out = []
    for i in range(1, fm.Size() + 1):
        f = topods.Face(fm.FindKey(i))
        s = BRepAdaptor_Surface(f)
        u0, u1, v0, v1 = breptools.UVBounds(f)
        clf = BRepTopAdaptor_FClass2d(topods.Face(f.Oriented(TopAbs_FORWARD)), 1e-9)
        for u in np.linspace(u0, u1, n + 2)[1:-1]:
            for v in np.linspace(v0, v1, n + 2)[1:-1]:
                if clf.Perform(gp_Pnt2d(float(u), float(v)), True) in (TopAbs_IN, TopAbs_ON):
                    out.append(s.Value(float(u), float(v)).Coord())
    return np.array(out).reshape(-1, 3)


def two_sided_sample_distance(a: TopoDS_Shape, b: TopoDS_Shape, n: int = 5) -> dict:
    """Sampled two-sided distance. ``lower_mm`` is the maximum of exact projections at the
    samples (a lower bound of the true maximum); no upper bound is known: ``upper_mm`` is None
    and the basis is ``estimated``."""
    da = BRepDistance(b).distance(face_points(a, n)).distance
    db = BRepDistance(a).distance(face_points(b, n)).distance
    return {
        "lower_mm": float(max(da.max(initial=0.0), db.max(initial=0.0))),
        "a_to_b_max_mm": float(da.max(initial=0.0)),
        "b_to_a_max_mm": float(db.max(initial=0.0)),
        "rms_mm": float(np.sqrt(0.5 * (np.mean(da**2) + np.mean(db**2)))) if len(da) else 0.0,
        "upper_mm": None,
        "basis": "estimated",
        "n_samples": int(len(da) + len(db)),
    }
