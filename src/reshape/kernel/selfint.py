"""S4 kernel parts: the kernel self-interference analysis and the queries of the independent
check on the exact geometry.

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
from itertools import combinations
from typing import Literal, NamedTuple

import numpy as np
from OCC.Core.BOPAlgo import BOPAlgo_ArgumentAnalyzer
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy, BRepBuilderAPI_MakeVertex
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.Extrema import Extrema_ExtFlag_MIN
from OCC.Core.GeomAbs import (
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)
from OCC.Core.gp import gp_Pnt, gp_Pnt2d, gp_Vec
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_FORWARD, TopAbs_IN, TopAbs_REVERSED, TopAbs_VERTEX
from OCC.Core.TopExp import topexp
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape

from ..core.errors import KernelError
from .bezier import face_patches
from .checks import corners
from .guard import check_done, occ_guard
from .queries import bounding_box
from .seams import TURN_REL
from .shapes import ShapeHandle
from .tessellate import LINEAR_FALLBACKS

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


# -- independent check: queries on the exact geometry ----------------------------------------


def _analytic_embedded(ad, once: tuple[bool, bool]) -> bool:
    """Plane, cylinder, cone, sphere, torus are embedded where they go round their periods at most
    ``once`` (in u, in v)."""
    t = ad.GetType()
    if t == GeomAbs_Plane:
        return True
    if t == GeomAbs_Cylinder:
        return once[0] and ad.Cylinder().Radius() > 1e-9
    if t == GeomAbs_Cone:
        c = ad.Cone()
        r0, sa = c.RefRadius(), c.SemiAngle()
        v0, v1 = ad.FirstVParameter(), ad.LastVParameter()
        radii = (r0 + v0 * math.sin(sa), r0 + v1 * math.sin(sa))
        return once[0] and min(radii) >= -1e-9 and max(radii) > 1e-9 and abs(sa) > 1e-9
    if t == GeomAbs_Sphere:
        return once[0] and ad.Sphere().Radius() > 1e-9
    if t == GeomAbs_Torus:
        tor = ad.Torus()
        return all(once) and tor.MajorRadius() > tor.MinorRadius() > 1e-9
    return False


class Foot(NamedTuple):
    """The point of a face nearest to another one."""

    dist: float
    point: np.ndarray
    interior: bool  # inside the face, not on one of its edges, and
    uv: tuple[float, float] | None  # the parameters there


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
            self._trims: dict[int, BRepTopAdaptor_FClass2d] = {}

    @property
    def n_faces(self) -> int:
        return len(self.faces)

    def tessellate(self, lin: float, ang: float = 0.35) -> list[tuple[np.ndarray, np.ndarray]]:
        """Per face ``(uv, tri)`` of a fresh tessellation (triangles flipped on REVERSED faces).

        If the mesher leaves a face without triangulation the angular deflection is raised
        (0.5, then 1.0 rad; the linear deflection is not relaxed) and the value used is kept in
        ``tessellation_angle_rad`` (reported in the S4 details by the caller). When that does not
        help either, the linear deflection is made finer (``tessellate``).
        """
        self.tessellation_angle_rad = ang
        tries = [(lin, a) for a in (ang, *(x for x in (0.5, 1.0) if x > ang))]
        for d, a in (*tries, *((part * lin, ang) for part in LINEAR_FALLBACKS)):
            out = self._tessellate_once(d, a)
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
        return _analytic_embedded(self.ad[k], (self._once(k, 0), self._once(k, 1)))

    def _once(self, k: int, d: int) -> bool:
        """Does face ``k`` go round its surface at most once in the direction ``d`` (0: u, 1: v)? By
        its range, that of the poles of its borders, then its outline's; or, where that is longer
        than a turn too, by its seams (``seams.surplus``)."""
        ad = self.ad[k]
        if not (ad.IsVPeriodic if d else ad.IsUPeriodic)():
            return True
        most = (1.0 + TURN_REL) * float((ad.VPeriod if d else ad.UPeriod)())
        first, last = self.bounds(k)[2 * d : 2 * d + 2]
        if last - first <= most:
            return True
        try:
            fp = face_patches(self.h, k)
        except KernelError:
            return False
        first, last = fp.bounds[2 * d : 2 * d + 2]
        return last - first <= most or not math.isnan(fp.surplus[d])

    def _closed(self, k: int, d: int) -> bool:
        u0, u1, v0, v1 = self.bounds(k)
        ad = self.ad[k]
        if d == 0:
            pairs = [(ad.Value(u0, v), ad.Value(u1, v)) for v in np.linspace(v0, v1, 5)]
        else:
            pairs = [(ad.Value(u, v0), ad.Value(u, v1)) for u in np.linspace(u0, u1, 5)]
        return max(a.Distance(b) for a, b in pairs) < 1e-7

    def once(self, k: int) -> bool:
        """Does face ``k`` go round its surface at most once, in u and in v (``_once``)?"""
        return self._once(k, 0) and self._once(k, 1)

    def turns(self, k: int) -> tuple[float, float]:
        """In u and in v the period of the surface where face ``k`` may go round it more than once
        (0: it does not)."""
        ad = self.ad[k]
        return (0.0 if self._once(k, 0) else float(ad.UPeriod()),
                0.0 if self._once(k, 1) else float(ad.VPeriod()))  # fmt: skip

    def period(self, k: int) -> tuple[float | None, float | None]:
        """After how much of ``u`` and of ``v`` the same point of the surface comes again (``None``:
        never)."""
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
        """Face pairs sharing a non-degenerate edge (edge indices) or a corner (points), where an
        edge that is no more than a point (``checks.corners``) is a corner."""
        idx, (of, points) = self.h.index, corners(self.h)
        pair_edges: dict[tuple[int, int], list[int]] = {}
        for e, faces in enumerate(idx.edge_faces):
            if (len(faces) == 2 and e not in points
                    and not any(idx.flags[(e, f)].degenerate for f in faces)):  # fmt: skip
                pair_edges.setdefault((faces[0], faces[1]), []).append(e)
        vf = TopTools_IndexedDataMapOfShapeListOfShape()
        around: dict[int, tuple[np.ndarray, set[int]]] = {}
        with occ_guard("selfint_adjacency"):
            topexp.MapShapesAndAncestors(self.h.shape, TopAbs_VERTEX, TopAbs_FACE, vf)
            for i in range(1, vf.Size() + 1):
                (v,), p = idx.vertices_of(vf.FindKey(i)), BRep_Tool.Pnt(vf.FindKey(i)).Coord()
                _, faces = around.setdefault(int(of[v]), (np.array(p), set()))
                faces.update(idx.face_index(f) for f in vf.FindFromIndex(i))
        pair_vertices: dict[tuple[int, int], list] = {}
        for p, faces in around.values():
            for ij in combinations(sorted(faces), 2):
                pair_vertices.setdefault(ij, []).append(p)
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
        """The distance between faces ``i`` and ``j`` as the kernel finds it and a point on face
        ``i``. It belongs to two points of the faces, so it is never too small; about one in 130
        was a local minimum. Nothing may be called apart by it."""
        with occ_guard("selfint_exact_distance"):
            d = BRepExtrema_DistShapeShape(self.faces[i], self.faces[j], 1e-7, Extrema_ExtFlag_MIN)
            if not d.IsDone() or d.NbSolution() == 0:
                return None
            return float(d.Value()), np.array(d.PointOnShape1(1).Coord())

    def foot(self, k: int, p: np.ndarray, near=None) -> Foot | None:
        """The point of face ``k`` nearest to ``p`` and its distance. The kernel searches a grid of
        the surface and misses a foot on a narrow bump: for a point on the face it gave one
        0.015 mm away. So a foot is looked for from the parameters ``near`` too (``None``: of no
        known point), and taken when it is nearer."""
        with occ_guard("selfint_exact_distance"):
            v = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, p))).Vertex()
            d = BRepExtrema_DistShapeShape(v, self.faces[k], 1e-7, Extrema_ExtFlag_MIN)
            out = None
            if d.IsDone() and d.NbSolution():
                on = int(d.SupportTypeShape2(1)) == 2  # BRepExtrema_IsInFace
                uv = tuple(map(float, d.ParOnFaceS2(1)[-2:])) if on else None
                out = Foot(float(d.Value()), np.array(d.PointOnShape2(1).Coord()), on, uv)
            other = None if near is None else self._foot_from(k, np.asarray(p, float), near)
        return other if other is not None and (out is None or other.dist < out.dist) else out

    def _foot_from(self, k: int, p: np.ndarray, uv) -> Foot | None:
        """The foot on face ``k`` that Newton's method finds from ``uv``, when it is inside."""
        (u0, u1, v0, v1), ad = self.bounds(k), self.ad[k]
        q, d = gp_Pnt(), [gp_Vec() for _ in range(5)]
        u, v = map(float, uv)
        for _ in range(12):
            ad.D2(u, v, q, *d)
            r = np.array(q.Coord()) - p
            su, sv, suu, svv, suv = (np.array(x.Coord()) for x in d)
            a, b, c = su @ su + r @ suu, su @ sv + r @ suv, sv @ sv + r @ svv
            det = a * c - b * b
            if not (a > 0.0 and det > 1e-12 * a * abs(c)):  # no strict minimum
                return None
            gu, gv = r @ su, r @ sv
            du, dv = (b * gv - c * gu) / det, (b * gu - a * gv) / det
            if abs(du) * np.linalg.norm(su) + abs(dv) * np.linalg.norm(sv) < 1e-11:
                if not self.inside(k, u, v):
                    return None
                return Foot(float(np.linalg.norm(r)), np.array(q.Coord()), True, (u, v))
            u, v = u + du, v + dv
            if not (u0 <= u <= u1 and v0 <= v <= v1):
                return None
        return None

    def inside(self, k: int, u: float, v: float) -> bool:
        """Are the parameters inside the trimmed face ``k`` and on none of its trimming curves?"""
        if k not in self._trims:
            f = topods.Face(self.faces[k].Oriented(TopAbs_FORWARD))
            self._trims[k] = BRepTopAdaptor_FClass2d(f, 1e-9)
        return self._trims[k].Perform(gp_Pnt2d(u, v), True) == TopAbs_IN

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
