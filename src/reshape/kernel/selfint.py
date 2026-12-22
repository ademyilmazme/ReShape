"""S4 kernel parts: the kernel self-interference analysis and the exact queries of the
independent check.

``check_self_interference`` runs ``BOPAlgo_ArgumentAnalyzer`` with *only* the self-interference
mode switched on, every mode set through its **setter method** (assigning the wrapper's
properties silently does nothing). It is reported next to the independent verdict; it is not
the S4 decision: on closed B-spline faces it flags valid shapes (study: 41/168 false positives),
and ``BOPAlgo_CheckerSI.HasErrors()`` misses constructed defects (23/23), so neither is used alone.

``SIGeometry`` holds the OpenCascade side of the independent three-valued check (promoted from
``research/prototypes/si_study/sicheck.py``, frozen rule v3; the verdict logic lives in
``reshape.validation.selfint``). Changes: it works on a deep copy (the prototype meshed the
shape in place), faces/edges/vertices are indexed in ``TopologyIndex`` order through
``MapShapes`` (the prototype matched faces by Python hash and ``IsSame`` loops), the Newton
refinement of a candidate self-contact is a bounded Gauss-Newton in NumPy (``kernel`` may not
import SciPy; the prototype used ``scipy.optimize.least_squares`` with the same tolerances),
and OCC failures become ``KernelError`` (the verdict is then ``inconclusive``, never ``clear``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from OCC.Core.BOPAlgo import BOPAlgo_ArgumentAnalyzer
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy, BRepBuilderAPI_MakeVertex
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.Extrema import Extrema_ExtFlag_MIN
from OCC.Core.GeomAbs import (
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)
from OCC.Core.gp import gp_Pnt, gp_Vec
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_REVERSED, TopAbs_VERTEX
from OCC.Core.TopExp import topexp
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape

from ..core.errors import KernelError
from .guard import check_done, occ_guard
from .queries import bounding_box
from .shapes import ShapeHandle

_MODES_OFF = (
    "SetArgumentTypeMode",
    "SetSmallEdgeMode",
    "SetRebuildFaceMode",
    "SetTangentMode",
    "SetMergeVertexMode",
    "SetMergeEdgeMode",
    "SetContinuityMode",
    "SetCurveOnSurfaceMode",
)


@dataclass(frozen=True, slots=True)
class SelfInterferenceResult:
    state: Literal["clear", "flagged", "error"]
    n_reports: int = 0
    flagged_faces: tuple[str, ...] = ()
    method: str = "BOPAlgo_ArgumentAnalyzer (self-interference mode only, setter methods)"
    detail: str = ""


def check_self_interference(handle: ShapeHandle) -> SelfInterferenceResult:
    """Run the kernel self-interference analysis on ``handle`` (reported next to S4)."""
    try:
        with occ_guard("self_interference"):
            an = BOPAlgo_ArgumentAnalyzer()
            an.SetShape1(handle.shape)
            for name in _MODES_OFF:
                getattr(an, name)(False)
            an.SetSelfInterMode(True)
            an.SetRunParallel(True)  # OCC's parallel mode: same interferences
            an.Perform()
            results = list(an.GetCheckResult())
            faces: set[str] = set()
            for r in results:
                for s in list(r.GetFaultyShapes1()) + list(r.GetFaultyShapes2()):
                    if s.ShapeType() == TopAbs_FACE:
                        try:
                            faces.add(handle.index.id_of(s))
                        except KeyError:
                            continue
    except KernelError as exc:
        return SelfInterferenceResult("error", detail=exc.issue.message)
    if results:
        return SelfInterferenceResult("flagged", len(results), tuple(sorted(faces)))
    return SelfInterferenceResult("clear")


# -- independent check: exact queries ------------------------------------------------------


def _analytic_embedded(ad) -> bool:
    """Plane, cylinder, cone, sphere, torus restricted to at most one period are embedded."""
    t = ad.GetType()
    tp = 2 * math.pi * (1 + 5e-3)  # seam pcurves of refits are slanted (study v3)
    du = ad.LastUParameter() - ad.FirstUParameter()
    dv = ad.LastVParameter() - ad.FirstVParameter()
    if t == GeomAbs_Plane:
        return True
    if t == GeomAbs_Cylinder:
        return du <= tp and ad.Cylinder().Radius() > 1e-9
    if t == GeomAbs_Cone:
        c = ad.Cone()
        r0, sa = c.RefRadius(), c.SemiAngle()
        v0, v1 = ad.FirstVParameter(), ad.LastVParameter()
        radii = (r0 + v0 * math.sin(sa), r0 + v1 * math.sin(sa))
        return du <= tp and min(radii) >= -1e-9 and max(radii) > 1e-9 and abs(sa) > 1e-9
    if t == GeomAbs_Sphere:
        return du <= tp and ad.Sphere().Radius() > 1e-9
    if t == GeomAbs_Torus:
        tor = ad.Torus()
        return du <= tp and dv <= tp and tor.MajorRadius() > tor.MinorRadius() > 1e-9
    return False


class SIGeometry:
    """Exact evaluations and distances on a deep copy of a shape (independent S4 check)."""

    def __init__(self, handle: ShapeHandle) -> None:
        with occ_guard("selfint_sampling"):
            cp = BRepBuilderAPI_Copy(handle.shape, True, False)
            check_done(cp, "selfint_sampling")
            self.h = ShapeHandle.from_shape(cp.Shape(), "selfint", prefix=handle.index.prefix)
            idx = self.h.index
            self.faces = [idx.face(f) for f in idx.faces]
            self.ad = [BRepAdaptor_Surface(f, True) for f in self.faces]
            self.flip = [-1.0 if f.Orientation() == TopAbs_REVERSED else 1.0 for f in self.faces]
            self.diag = bounding_box(self.h).diagonal

    @property
    def n_faces(self) -> int:
        return len(self.faces)

    def tessellate(self, lin: float, ang: float = 0.35) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per face ``(uv, tri)`` of a fresh tessellation (triangles flipped on REVERSED faces).

        If the mesher leaves a face without triangulation the angular deflection is raised
        (0.5, then 1.0 rad; the linear deflection is not relaxed) and the value used is kept in
        ``tessellation_angle_rad`` (reported in the S4 details by the caller).
        """
        self.tessellation_angle_rad = ang
        for a in (ang, *(x for x in (0.5, 1.0) if x > ang)):
            out = self._tessellate_once(lin, a)
            if out is not None:
                self.tessellation_angle_rad = a
                return out
        raise KernelError.create(
            "KERNEL.TESSELLATION_FAILED", f"selfint: a face has no triangulation at {lin:.3g} mm"
        )

    def _tessellate_once(self, lin: float, ang: float):
        out = []
        with occ_guard("selfint_sampling"):
            from OCC.Core.BRepTools import breptools

            breptools.Clean(self.h.shape)
            BRepMesh_IncrementalMesh(self.h.shape, float(lin), False, float(ang), False)
            for k, f in enumerate(self.faces):
                tri = BRep_Tool.Triangulation(f, TopLoc_Location())
                if tri is None or not tri.HasUVNodes():
                    return None
                uv = np.array([tri.UVNode(i).Coord() for i in range(1, tri.NbNodes() + 1)])
                t = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)],
                             dtype=np.int64).reshape(-1, 3) - 1  # fmt: skip
                if self.flip[k] < 0:
                    t = t[:, ::-1]
                out.append((uv.reshape(-1, 2), t))
        return out

    def evaluate(self, k: int, uv: np.ndarray):
        """Points, oriented unit normals (NaN where degenerate) and |Su|, |Sv| at ``uv``."""
        ad, flip = self.ad[k], self.flip[k]
        n = len(uv)
        raw = np.empty((n, 9))
        P, A, B = gp_Pnt(), gp_Vec(), gp_Vec()
        with occ_guard("selfint_sampling"):
            for i, (u, v) in enumerate(np.asarray(uv, float).tolist()):
                ad.D1(u, v, P, A, B)
                raw[i] = (*P.Coord(), *A.Coord(), *B.Coord())
        pts, a, b = raw[:, :3], raw[:, 3:6], raw[:, 6:]
        c = np.cross(a, b)
        m = np.linalg.norm(c, axis=1)
        met = np.column_stack([np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)])
        ok = (m > 1e-9 * met[:, 0] * met[:, 1]) & (m > 1e-300)
        nrm = np.full((n, 3), np.nan)
        nrm[ok] = flip * c[ok] / m[ok, None]
        return pts, nrm, met

    def bounds(self, k: int) -> tuple[float, float, float, float]:
        ad = self.ad[k]
        return (ad.FirstUParameter(), ad.LastUParameter(), ad.FirstVParameter(),
                ad.LastVParameter())  # fmt: skip

    def analytic_embedded(self, k: int) -> bool:
        return _analytic_embedded(self.ad[k])

    def _closed(self, k: int, d: int) -> bool:
        u0, u1, v0, v1 = self.bounds(k)
        ad = self.ad[k]
        if d == 0:
            pairs = [(ad.Value(u0, v), ad.Value(u1, v)) for v in np.linspace(v0, v1, 5)]
        else:
            pairs = [(ad.Value(u, v0), ad.Value(u, v1)) for u in np.linspace(u0, u1, 5)]
        return max(a.Distance(b) for a, b in pairs) < 1e-7

    def period(self, k: int) -> tuple[float | None, float | None]:
        ad = self.ad[k]
        u0, u1, v0, v1 = self.bounds(k)
        pu = ad.UPeriod() if ad.IsUPeriodic() else ((u1 - u0) if self._closed(k, 0) else None)
        pv = ad.VPeriod() if ad.IsVPeriodic() else ((v1 - v0) if self._closed(k, 1) else None)
        return pu, pv

    def poles(self, k: int) -> np.ndarray:
        """3D points of the degenerate edges of face ``k`` (sphere poles, cone apexes)."""
        idx, pts = self.h.index, []
        for e, faces in enumerate(idx.edge_faces):
            if k in faces and idx.flags[(e, k)].degenerate:
                ed = idx.edge(idx.edges[e])
                for v in (topexp.FirstVertex(ed), topexp.LastVertex(ed)):
                    pts.append(BRep_Tool.Pnt(v).Coord())
        return np.array(pts, float).reshape(-1, 3)

    def adjacency(self) -> tuple[dict[tuple[int, int], list[int]], dict[tuple[int, int], list]]:
        """Face pairs sharing a non-degenerate edge (edge indices) or a vertex (points)."""
        idx = self.h.index
        pair_edges: dict[tuple[int, int], list[int]] = {}
        for e, faces in enumerate(idx.edge_faces):
            if len(faces) == 2 and not any(idx.flags[(e, f)].degenerate for f in faces):
                pair_edges.setdefault((faces[0], faces[1]), []).append(e)
        vf = TopTools_IndexedDataMapOfShapeListOfShape()
        pair_vertices: dict[tuple[int, int], list] = {}
        with occ_guard("selfint_adjacency"):
            topexp.MapShapesAndAncestors(self.h.shape, TopAbs_VERTEX, TopAbs_FACE, vf)
            for i in range(1, vf.Size() + 1):
                p = np.array(BRep_Tool.Pnt(vf.FindKey(i)).Coord())
                fs = sorted({idx.face_index(f) for f in vf.FindFromIndex(i)})
                for a in range(len(fs)):
                    for b in range(a + 1, len(fs)):
                        pair_vertices.setdefault((fs[a], fs[b]), []).append(p)
        return pair_edges, pair_vertices

    def edge_points(self, e: int, spacing: float) -> np.ndarray:
        with occ_guard("selfint_edge_points"):
            c = BRepAdaptor_Curve(self.h.index.edge(self.h.index.edges[e]))
            t0, t1 = c.FirstParameter(), c.LastParameter()
            coarse = np.array([c.Value(float(x)).Coord() for x in np.linspace(t0, t1, 400)])
            length = float(np.linalg.norm(np.diff(coarse, axis=0), axis=1).sum())
            n = int(min(5000, max(8, math.ceil(length / max(spacing, 1e-9)) + 1)))
            return np.array([c.Value(float(x)).Coord() for x in np.linspace(t0, t1, n)])

    def face_distance(self, i: int, j: int) -> tuple[float, np.ndarray] | None:
        """Exact minimum distance between faces ``i`` and ``j`` and a point on face ``i``."""
        with occ_guard("selfint_exact_distance"):
            d = BRepExtrema_DistShapeShape(self.faces[i], self.faces[j], 1e-7, Extrema_ExtFlag_MIN)
            if not d.IsDone() or d.NbSolution() == 0:
                return None
            return float(d.Value()), np.array(d.PointOnShape1(1).Coord())

    def foot(self, k: int, p: np.ndarray) -> tuple[float, np.ndarray, bool] | None:
        """Exact distance from ``p`` to face ``k``, the foot, and whether it is interior."""
        with occ_guard("selfint_exact_distance"):
            v = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, p))).Vertex()
            d = BRepExtrema_DistShapeShape(v, self.faces[k], 1e-7, Extrema_ExtFlag_MIN)
            if not d.IsDone() or d.NbSolution() == 0:
                return None
            q = np.array(d.PointOnShape2(1).Coord())
            return float(d.Value()), q, int(d.SupportTypeShape2(1)) == 2  # BRepExtrema_IsInFace

    def foot_uv(self, k: int, p: np.ndarray) -> tuple[float, float] | None:
        """The parameters of ``foot`` on face ``k``, when it is interior."""
        with occ_guard("selfint_exact_distance"):
            v = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, p))).Vertex()
            d = BRepExtrema_DistShapeShape(v, self.faces[k], 1e-7, Extrema_ExtFlag_MIN)
            if not d.IsDone() or d.NbSolution() == 0 or int(d.SupportTypeShape2(1)) != 2:
                return None
            u, w = d.ParOnFaceS2(1)[-2:]
            return float(u), float(w)

    def value(self, k: int, u: float, v: float) -> np.ndarray:
        return np.array(self.ad[k].Value(float(u), float(v)).Coord())

    def newton_pair(self, k: int, x0: np.ndarray, iters: int = 80):
        """Bounded Gauss-Newton on ``S(a) - S(b) = 0`` from ``x0 = (ua, va, ub, vb)``.
        Returns ``(x, |S(a) - S(b)|)``."""
        u0, u1, v0, v1 = self.bounds(k)
        lo, hi = np.array([u0, v0, u0, v0]), np.array([u1, v1, u1, v1])
        x = np.clip(np.asarray(x0, float), lo, hi)
        ad = self.ad[k]
        P, A, B = gp_Pnt(), gp_Vec(), gp_Vec()
        Q, C, D = gp_Pnt(), gp_Vec(), gp_Vec()
        with occ_guard("selfint_newton"):
            for _ in range(iters):
                ad.D1(float(x[0]), float(x[1]), P, A, B)
                ad.D1(float(x[2]), float(x[3]), Q, C, D)
                r = np.array(P.Coord()) - np.array(Q.Coord())
                J = np.column_stack([A.Coord(), B.Coord(), -np.array(C.Coord()),
                                     -np.array(D.Coord())])  # fmt: skip
                step = np.linalg.lstsq(J, -r, rcond=None)[0]
                xn = np.clip(x + step, lo, hi)
                if np.abs(xn - x).max() <= 1e-12 * max(1.0, np.abs(x).max()):
                    x = xn
                    break
                x = xn
            a = self.value(k, x[0], x[1])
            b = self.value(k, x[2], x[3])
        return x, float(np.linalg.norm(a - b))


__all__ = ["SIGeometry", "SelfInterferenceResult", "check_self_interference"]
