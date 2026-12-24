"""Exact node-to-face projection with parameters, and exact evaluations on result faces.

``FaceProjector`` is the association engine of the Mode 3 morph (promoted from
``research/prototypes/morphing/assoc.py``, reviewed). Changes: the prototype accepted a node
for a face when it was within a tolerance of the face *tessellation* and of the untrimmed
surface; here the trim test is ``BRepTopAdaptor_FClass2d`` on the exact face (no tessellation),
the boundary is handled exactly by the edge curves (``Extrema_ExtPC``), and a node on an edge
or a vertex receives the (u, v) of every incident face from the pcurves at the foot parameter
(material point), so it belongs to all of them. Box lower bounds prune faces and edges.

The evaluations (``surface_points``, ``edge_curve_deviation``, ``normal_jump``) read the faces
of a result shape: they are exact at the evaluated parameters and say nothing between them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnCurve
from OCC.Core.gp import gp_Pnt, gp_Pnt2d, gp_Vec
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Edge
from OCC.Core.TopAbs import TopAbs_FORWARD, TopAbs_IN, TopAbs_ON, TopAbs_REVERSED
from OCC.Core.TopoDS import topods

from ..geometry.boxes import Near, neighbours
from ..geometry.bspline import Patch
from .convert import NurbsModel, pcurve_uv, stored_pcurves
from .extent import boxes
from .guard import occ_guard
from .queries import Projectors
from .shapes import ShapeHandle

FLAT = 1e-12  # of its sides: how far a patch of four poles may be from a parallelogram
BESIDE = 1e-9  # of its box: a foot may be outside by that much
_INSIDE = (TopAbs_IN, TopAbs_ON)


@dataclass(frozen=True, slots=True, eq=False)
class Projection:
    """Association rows: node ``node[i]`` lies on face ``face[i]`` at ``(u[i], v[i])``."""

    node: np.ndarray  # (m,) int64
    face: np.ndarray  # (m,) int64, 0-based
    uv: np.ndarray  # (m, 2) in the patch box of the face
    distance: np.ndarray  # (m,) exact distance node -> face (interior foot or boundary)
    on_boundary: np.ndarray  # (m,) bool: the foot lies on an edge or vertex
    nearest: np.ndarray  # (n,) exact distance node -> nearest face or edge (inf if none)
    # edge feet (Gaun Eq. 4): every edge within the association limit of a node, whether or not
    # its faces also took the node as an interior (trim-ON) foot
    e_node: np.ndarray  # (r,) int64 node
    e_edge: np.ndarray  # (r,) int64 0-based edge
    e_t: np.ndarray  # (r,) foot parameter on the edge


@dataclass(frozen=True, slots=True, eq=False)
class _Flat:
    """A patch that maps its box linearly onto a plane."""

    origin: np.ndarray  # at the lower corner of the box
    lo: np.ndarray
    size: np.ndarray
    along: np.ndarray  # (3, 2): derivatives by u and v
    speed: np.ndarray  # their lengths
    back: np.ndarray  # (2, 3): its pseudo-inverse

    def foot(self, x, room_mm: float) -> tuple[float, tuple[float, float] | None]:
        """Distance and parameters of the foot of ``x``; ``None`` where it is outside the box by
        more than ``room_mm``."""
        d = np.asarray(x) - self.origin
        at = self.back @ d
        room = BESIDE * self.size + room_mm / self.speed
        if (np.abs(at - 0.5 * self.size) > 0.5 * self.size + room).any():
            return np.inf, None
        at = np.clip(at, 0.0, self.size)
        u, v = (self.lo + at).tolist()
        return float(np.linalg.norm(d - self.along @ at)), (u, v)


def _flat(p: Patch) -> _Flat | None:
    if (p.p, p.q) != (1, 1) or p.poles.shape[:2] != (2, 2) or np.ptp(p.weights) > 0.0:
        return None
    (a, b), (c, d) = p.poles
    if np.abs(a - b - c + d).max() > FLAT * max(np.linalg.norm(c - a), np.linalg.norm(b - a)):
        return None
    lo, hi = np.array([p.u_range, p.v_range]).T
    along = np.column_stack([c - a, b - a]) / (hi - lo)
    speed = np.linalg.norm(along, axis=0)
    return _Flat(a, lo, hi - lo, along, speed, np.linalg.pinv(along))


class FaceProjector:
    """Exact projection of points onto the faces of a ``NurbsModel``."""

    def __init__(self, model: NurbsModel, box_gap_mm: float = 1e-6) -> None:
        self.model = model
        idx = model.handle.index
        self._surf, self._cls = [], []
        with occ_guard("projector_init"):
            faces = [model.face(k) for k in range(len(idx.faces))]
            for face in faces:
                self._surf.append(BRep_Tool.Surface(face))
                fwd = topods.Face(face.Oriented(TopAbs_FORWARD))
                self._cls.append(BRepTopAdaptor_FClass2d(fwd, 1e-9))
            self._edges, edges = [], []
            for e, sides in enumerate(idx.edge_faces):
                if not sides or any(idx.flags[(e, f)].degenerate for f in sides):
                    continue
                edge = model.edge(e)
                ad = BRepAdaptor_Curve(edge)
                self._edges.append((e, ad, ad.FirstParameter(), ad.LastParameter(), sides))
                edges.append(edge)
            of_face, of_edge = boxes(faces, edges, box_gap_mm)
        both = np.concatenate([of_edge, of_face])  # of the edges, then of the faces
        self._lo, self._hi = both[:, 0], both[:, 1]
        self._proj = Projectors(faces, self._surf, [x[1:4] for x in self._edges])
        self._flat = {k: f for k, p in enumerate(model.patches) if (f := _flat(p)) is not None}

    def _interior(
        self, k: int, p: gp_Pnt, most: float, border_mm: float
    ) -> tuple[float, tuple[float, float] | None]:
        """Distance and parameters of the nearest foot inside face ``k``, if not above ``most``.
        A point closer than ``border_mm`` to the border of the face has its foot there: the trim
        test would say so too, but is slow just there (2.7 ms in a face with 170 edges)."""

        def inside(u: float, v: float) -> bool:
            return border_mm > 0.0 or self._cls[k].Perform(gp_Pnt2d(u, v), True) in _INSIDE

        if k in self._flat:
            d, uv = self._flat[k].foot(p.Coord(), border_mm)
            return (d, uv) if uv is not None and d <= most and inside(*uv) else (np.inf, None)
        proj = self._proj.surface(k, p)
        best, uv = np.inf, None
        for i in range(1, proj.NbPoints() + 1):
            d = proj.Distance(i)
            if d >= best or d > most:
                continue
            u, v = proj.Parameters(i)
            if inside(u, v):
                best, uv = d, (u, v)
        return best, uv

    def _edge(self, j: int, p: gp_Pnt) -> tuple[float, float]:
        _, ad, a, b = self._edges[j][:4]
        best, tb = np.inf, a
        for t in (a, b):
            d = ad.Value(t).Distance(p)
            if d < best:
                best, tb = d, t
        ext = self._proj.edge(j, p)
        if ext.IsDone():
            for i in range(1, ext.NbExt() + 1):
                d = float(np.sqrt(ext.SquareDistance(i)))
                if d < best:
                    best, tb = d, ext.Point(i).Parameter()
        return best, tb

    def _feet(self, x: np.ndarray, near: Near, tie_mm: float):
        """The distance of ``x`` from the nearest face or edge, and the feet on all that are
        less than twice as far: ``{face: (distance, (u, v))}`` and ``{edge: (distance, t)}``."""
        p = gp_Pnt(*map(float, x))
        on_faces: dict[int, tuple[float, tuple[float, float]]] = {}
        on_edges: dict[int, tuple[float, float]] = {}
        beside: set[int] = set()  # the faces of the edges it lies on
        best = np.inf

        def limit() -> float:
            return 2.0 * best + tie_mm

        for i in near.first(x, limit):
            k = i - len(self._edges)
            if k < 0:
                on_edges[i] = d, _ = self._edge(i, p)
                if d <= tie_mm:
                    beside.update(self._edges[i][4])
            else:
                d, uv = self._interior(k, p, limit(), tie_mm if k in beside else 0.0)
                if uv is not None:
                    on_faces[k] = (d, uv)
            best = min(best, d)
        return best, on_faces, on_edges

    def _box_uv(self, k: int, uv: np.ndarray) -> np.ndarray:
        from .convert import box_shift

        patch = self.model.patches[k]
        uv = uv + box_shift(uv, patch, self.model.periods[k])
        return np.c_[np.clip(uv[:, 0], *patch.u_range), np.clip(uv[:, 1], *patch.v_range)]

    def project(
        self,
        points: np.ndarray,
        *,
        tie_mm: float = 1e-6,
        max_mm: float = np.inf,
        cancel_check: Callable[[], None] | None = None,
    ) -> Projection:
        """Associate every point with each face whose exact distance is within
        ``d_min + max(tie_mm, d_min)`` (``d_min`` = distance to the nearest face or edge).
        Points farther than ``max_mm`` from every face stay unassociated. The rows come in the
        order of the points."""
        pts = np.asarray(points, float).reshape(-1, 3)
        found: dict[int, tuple[Any, ...]] = {}
        nearest = np.full(len(pts), np.inf)
        with occ_guard("node_projection"):
            for group in neighbours(pts):
                if cancel_check is not None:
                    cancel_check()
                near = Near(self._lo, self._hi, pts[group])
                for i in group.tolist():
                    nearest[i], *found[i] = self._feet(pts[i], near, tie_mm)
            rows: list[tuple[int, int, float, float, float, bool]] = []
            efeet: list[tuple[int, int, float]] = []
            for i in range(len(pts)):
                best = nearest[i]
                if not np.isfinite(best) or best > max_mm:
                    continue
                lim = best + max(tie_mm, best)
                on_faces, on_edges = found[i]
                taken: set[int] = set()
                for k, (d, uv) in on_faces.items():
                    if d <= lim:
                        rows.append((i, k, uv[0], uv[1], d, False))
                        taken.add(k)
                for j, (d, t) in on_edges.items():
                    if d > lim:
                        continue
                    e, faces = self._edges[j][0], self._edges[j][4]
                    efeet.append((i, e, t))
                    for k in faces:
                        if k in taken:
                            continue
                        uv = pcurve_uv(self.model, e, k, np.array([t]))[0][0]
                        rows.append((i, k, uv[0], uv[1], d, True))
                        taken.add(k)
        if not rows:
            z = np.zeros(0)
            return Projection(z.astype(np.int64), z.astype(np.int64), np.zeros((0, 2)), z,
                              z.astype(bool), nearest, z.astype(np.int64), z.astype(np.int64),
                              z)  # fmt: skip
        a = np.array([r[:5] for r in rows], float)
        face = a[:, 1].astype(np.int64)
        uv = a[:, 2:4].copy()
        for k in np.unique(face):
            sel = face == k
            uv[sel] = self._box_uv(int(k), uv[sel])
        return Projection(a[:, 0].astype(np.int64), face, uv, a[:, 4],
                          np.array([r[5] for r in rows], bool), nearest,
                          np.array([f[0] for f in efeet], np.int64),
                          np.array([f[1] for f in efeet], np.int64),
                          np.array([f[2] for f in efeet], float))  # fmt: skip


# -- evaluations on a result shape ---------------------------------------------------------


def surface_points(handle: ShapeHandle, face: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """``S_f(u, v)`` of the result faces (exact evaluation of the stored surfaces)."""
    out = np.zeros((len(face), 3))
    with occ_guard("surface_points"):
        surfs = {}
        for i, (k, (u, v)) in enumerate(zip(face.tolist(), uv.tolist(), strict=True)):
            if k not in surfs:
                surfs[k] = BRep_Tool.Surface(handle.index.face(handle.index.faces[k]))
            out[i] = surfs[k].Value(u, v).Coord()
    return out


def inside_faces(handle: ShapeHandle, face: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Per point: does ``(u, v)`` lie inside (or on) the trimmed face ``face[i]`` of a result
    shape (``BRepTopAdaptor_FClass2d`` on the exact face)? Used to make a point of a face's
    surface an upper bound of a distance to the B-Rep (``morph.associate.node_targets``).
    Parameters that are not finite are outside: the kernel moves them into the period of the
    surface in a loop that never ends."""
    out = np.zeros(len(face), bool)
    finite = np.isfinite(uv).all(axis=1).tolist()
    with occ_guard("inside_faces"):
        cls: dict[int, Any] = {}
        for i, (k, (u, v)) in enumerate(zip(face.tolist(), uv.tolist(), strict=True)):
            if not finite[i]:
                continue
            if k not in cls:
                f = handle.index.face(handle.index.faces[k])
                cls[k] = BRepTopAdaptor_FClass2d(topods.Face(f.Oriented(TopAbs_FORWARD)), 1e-9)
            out[i] = cls[k].Perform(gp_Pnt2d(float(u), float(v)), True) in _INSIDE
    return out


def edge_curve_deviation(handle: ShapeHandle, n_ctrl=(23, 47, 101, 257)) -> dict[int, float]:
    """Per non-degenerate edge: max over adjacent faces of the distance between the edge's 3D
    curve and its pcurve on the face (``ShapeAnalysis_Edge.CheckSameParameter``), i.e. the
    tolerance the edge needs. Exact at the control points, no claim between them."""
    idx = handle.index
    sae = ShapeAnalysis_Edge()
    out: dict[int, float] = {}
    with occ_guard("edge_curve_deviation"):
        for e, faces in enumerate(idx.edge_faces):
            if not faces or any(idx.flags[(e, f)].degenerate for f in faces):
                continue
            edge = idx.edge(idx.edges[e])
            dev = 0.0
            for f in faces:
                face = idx.face(idx.faces[f])
                for n in n_ctrl:
                    dev = max(dev, float(sae.CheckSameParameter(edge, face, n)[1]))
            out[e] = dev
    return out


def _edge_sides(idx, e: int, n: int) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """The two sides of edge ``e`` (its two faces, or a seam's two sides of one face): per side
    the points and outward unit normals of the face at ``n`` interior edge parameters,
    evaluated through the pcurves (``None`` for an edge without two sides)."""
    faces = idx.edge_faces[e]
    if len(faces) == 1:
        faces = (faces[0], faces[0])
    if len(faces) != 2:
        return None
    edge = idx.edge(idx.edges[e])
    sides = []
    for s, f in enumerate(faces):
        face = idx.face(idx.faces[f])
        surf = BRep_Tool.Surface(face)
        pcs, (a, b) = stored_pcurves(edge, face)
        pc = pcs[min(s, len(pcs) - 1)] if faces[0] == faces[1] else pcs[0]
        sign = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0
        t = a + (np.arange(n) + 0.5) / n * (b - a)
        nn, pp = np.zeros((n, 3)), np.zeros((n, 3))
        for i, x in enumerate(t):
            uv = pc.Value(float(x))
            p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
            surf.D1(uv.X(), uv.Y(), p, du, dv)
            c = du.Crossed(dv)
            m = c.Magnitude()
            nn[i] = sign * np.array(c.Coord()) / m if m > 1e-300 else np.nan
            pp[i] = p.Coord()
        sides.append((pp, nn))
    return sides


def _max_angle(n0: np.ndarray, n1: np.ndarray) -> float:
    # atan2(|n0 x n1|, n0 . n1): well conditioned near 0 deg, where arccos turns the last-digit
    # noise of the normals into 1e-6 deg differences between identical runs
    sin = np.linalg.norm(np.cross(n0, n1), axis=1)
    cos = np.einsum("ij,ij->i", n0, n1)
    ok = np.isfinite(sin) & np.isfinite(cos)
    ang = np.degrees(np.arctan2(sin[ok], cos[ok]))
    return float(ang.max()) if ok.any() else float("nan")


def normal_jump(handle: ShapeHandle, edges: list[int], n: int = 25) -> dict[int, float]:
    """Max angle (deg) between the outward normals of the two faces of each listed edge (or a
    seam's two sides) at ``n`` interior edge parameters, evaluated through the pcurves."""
    idx = handle.index
    out: dict[int, float] = {}
    with occ_guard("normal_jump"):
        for e in edges:
            sides = _edge_sides(idx, e, n)
            if sides is not None:
                out[e] = _max_angle(sides[0][1], sides[1][1])
    return out


def _to_curve(curve, first: float, last: float, P: np.ndarray) -> np.ndarray:
    """Distance of each point to the curve on ``[first, last]`` (its nearest extremum or an
    end)."""
    ends = np.array([curve.Value(first).Coord(), curve.Value(last).Coord()])
    out = np.linalg.norm(P[:, None, :] - ends[None], axis=2).min(axis=1)
    for i, p in enumerate(P):
        if not np.isfinite(p).all():
            out[i] = np.nan
            continue
        pr = GeomAPI_ProjectPointOnCurve(gp_Pnt(*p), curve, first, last)
        if pr.NbPoints():
            out[i] = min(out[i], pr.LowerDistance())
    return out


def edge_continuity(handle: ShapeHandle, edges: list[int], n: int = 25) -> dict[int, dict]:
    """Per listed edge with two sides, at ``n`` interior edge parameters through the pcurves
    (exact there, nothing claimed between them):

    - ``gap_mm``: how far apart the two faces' boundaries are (G0): the largest sum of the
      distances of the two sides' points from the edge's 3D curve;
    - ``parameter_mm``: the largest distance between a side's point and the 3D curve's point
      at the same parameter (the same-parameter property every face's pcurve must keep within
      the edge's tolerance; a mismatch along the curve is not a gap);
    - ``angle_deg``: the largest angle between the faces' outward normals (G1, ``normal_jump``).
    """
    idx = handle.index
    out: dict[int, dict] = {}
    with occ_guard("edge_continuity"):
        for e in edges:
            sides = _edge_sides(idx, e, n)
            if sides is None:
                continue
            curve, first, last = BRep_Tool.Curve(idx.edge(idx.edges[e]))
            if curve is None:
                continue
            t = first + (np.arange(n) + 0.5) / n * (last - first)
            C = np.array([curve.Value(float(x)).Coord() for x in t])
            off = [_to_curve(curve, first, last, pp) for pp, _nn in sides]
            par = np.concatenate([np.linalg.norm(pp - C, axis=1) for pp, _nn in sides])
            gap = off[0] + off[1]

            def top(x: np.ndarray) -> float:
                return float(x[np.isfinite(x)].max()) if np.isfinite(x).any() else float("nan")

            out[e] = {"gap_mm": top(gap), "parameter_mm": top(par),
                      "angle_deg": _max_angle(sides[0][1], sides[1][1])}  # fmt: skip
    return out


__all__ = ["FaceProjector", "Projection", "edge_continuity", "edge_curve_deviation",
           "inside_faces", "normal_jump", "surface_points"]  # fmt: skip
