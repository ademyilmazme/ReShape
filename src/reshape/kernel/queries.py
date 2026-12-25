"""Exact kernel queries: bounding box, volume, area, tolerances and point-to-B-Rep distance.

``BRepDistance`` is promoted from ``research/prototypes/exact_eval/occ_distance.py`` (Phase 3
probe, ``exact_eval``), reviewed, changes:

- the prefilter boxes are those of ``extent``, which contain each face. The prototype's came from
  the (inscribed) triangulation of a shape that had been tessellated, which can be smaller than
  the surface and make the box prefilter skip the nearest face. Regression test:
  ``test_kernel_queries``.
- sub-shapes are enumerated with ``TopExp.MapShapes``, so face and edge indices equal the
  ``TopologyIndex`` order (the prototype used an explorer plus a map, which only coincided);
- the trim classifier is built from the face with forward orientation and the foot parameters
  are re-framed on periodic surfaces (``BRepTopAdaptor_FClass2d.Perform(..., True)``);
- results carry the nearest edge index, batch queries check a cancellation callback, OCC
  failures become ``KernelError``, and a surface that cannot be projected is skipped instead
  of aborting the batch (its boundary edges still bound the distance);
- ``faces_compound`` + ``reference_distance`` give the ``BRepExtrema_DistShapeShape`` cross
  check on a compound of the solid's faces: on a solid itself ``BRepExtrema_DistShapeShape``
  returns 0 for a point inside, which is not the distance to the surface.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.Extrema import Extrema_ExtPC
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCC.Core.gp import gp_Pnt, gp_Pnt2d
from OCC.Core.GProp import GProp_GProps
from OCC.Core.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_FORWARD,
    TopAbs_IN,
    TopAbs_ON,
    TopAbs_VERTEX,
)
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import TopoDS_Compound, TopoDS_Shape, topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from ..core.errors import KernelError
from ..geometry.boxes import Near, neighbours
from .extent import boxes
from .guard import check_status, occ_guard
from .ownperiod import measurable, uv_bounds
from .shapes import ShapeHandle
from .splines import untrimmed


def _shape(obj: ShapeHandle | TopoDS_Shape) -> TopoDS_Shape:
    return obj.shape if isinstance(obj, ShapeHandle) else obj


@dataclass(frozen=True, slots=True)
class BoundingBox:
    lo: np.ndarray  # (3,) mm
    hi: np.ndarray  # (3,) mm

    @property
    def diagonal(self) -> float:
        return float(np.linalg.norm(self.hi - self.lo))

    @property
    def centre(self) -> np.ndarray:
        return (self.lo + self.hi) / 2.0

    @property
    def max_abs_coordinate(self) -> float:
        return float(max(np.abs(self.lo).max(), np.abs(self.hi).max()))


def bounding_box(
    shape: ShapeHandle | TopoDS_Shape, *, gap_mm: float = 0.0, use_shape_tolerance: bool = False
) -> BoundingBox:
    """Axis-aligned bounding box (geometry, not triangulation) in mm, as OpenCascade finds it. A
    wavy face can reach out of it, and an edge on a parabola, of which only the ends and the apex
    are seen: ``extent`` has boxes that hold these."""
    box = Bnd_Box()
    with occ_guard("bounding_box"):
        if gap_mm:
            box.SetGap(gap_mm)
        brepbndlib.AddOptimal(_shape(shape), box, False, use_shape_tolerance)
        if box.IsVoid():
            raise KernelError.create("KERNEL.NOT_DONE", "bounding_box: the shape has no extent")
        x0, y0, z0, x1, y1, z1 = box.Get()
    return BoundingBox(np.array([x0, y0, z0]), np.array([x1, y1, z1]))


def volume(shape: ShapeHandle | TopoDS_Shape, eps: float = 1e-9) -> float:
    """Volume in mm^3 by adaptive Gauss integration to relative accuracy ``eps``."""
    props = GProp_GProps()
    with occ_guard("volume"):
        brepgprop.VolumeProperties(measurable(_shape(shape)), props, eps, False, False)
    return float(props.Mass())


def area(shape: ShapeHandle | TopoDS_Shape, eps: float = 1e-9) -> float:
    """Surface area in mm^2 by adaptive Gauss integration to relative accuracy ``eps``."""
    props = GProp_GProps()
    with occ_guard("area"):
        brepgprop.SurfaceProperties(measurable(_shape(shape)), props, eps, False)
    return float(props.Mass())


def quick_size(shape: ShapeHandle | TopoDS_Shape) -> tuple[float, float]:
    """Volume and area by Gauss integration of a fixed order, three to six times as fast as
    ``volume`` and ``area``. Mostly a part in a million off, but a part in ten thousand where two
    cylinders cross."""
    v, a = GProp_GProps(), GProp_GProps()
    with occ_guard("quick_size"):
        whole = measurable(_shape(shape))
        brepgprop.VolumeProperties(whole, v, False, False, False)
        brepgprop.SurfaceProperties(whole, a, False, False)
    return float(v.Mass()), float(a.Mass())


def edge_length(shape: ShapeHandle | TopoDS_Shape) -> float:
    """Total length (mm) of the edges of ``shape`` (each edge once)."""
    comp, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(comp)
    emap = TopTools_IndexedMapOfShape()
    topexp.MapShapes(_shape(shape), TopAbs_EDGE, emap)
    for i in range(1, emap.Size() + 1):
        builder.Add(comp, emap.FindKey(i))
    props = GProp_GProps()
    with occ_guard("edge_length"):
        brepgprop.LinearProperties(comp, props, False, False)
    return float(props.Mass())


def max_entity_tolerance(shape: ShapeHandle | TopoDS_Shape) -> float:
    """Largest tolerance (mm) of any face, edge or vertex: the ``shape_tol`` of the floor."""
    shp = _shape(shape)
    best = 0.0
    with occ_guard("max_entity_tolerance"):
        for kind, cast in ((TopAbs_FACE, topods.Face), (TopAbs_EDGE, topods.Edge),
                           (TopAbs_VERTEX, topods.Vertex)):  # fmt: skip
            ex = TopExp_Explorer(shp, kind)
            while ex.More():
                best = max(best, float(BRep_Tool.Tolerance(cast(ex.Current()))))
                ex.Next()
    return best


def faces_compound(shape: ShapeHandle | TopoDS_Shape) -> TopoDS_Compound:
    """A compound holding only the faces of ``shape`` (distance to the surface of a solid)."""
    comp, builder = TopoDS_Compound(), BRep_Builder()
    builder.MakeCompound(comp)
    fmap = TopTools_IndexedMapOfShape()
    topexp.MapShapes(_shape(shape), TopAbs_FACE, fmap)
    for i in range(1, fmap.Size() + 1):
        builder.Add(comp, fmap.FindKey(i))
    return comp


def reference_distance(shape: ShapeHandle | TopoDS_Shape, points: np.ndarray) -> np.ndarray:
    """``BRepExtrema_DistShapeShape`` per point against the compound of faces: slower
    cross-check of ``BRepDistance``."""
    comp = faces_compound(shape)
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    out = np.empty(len(pts))
    with occ_guard("distance_reference"):
        for i, p in enumerate(pts):
            vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, p))).Vertex()
            dss = BRepExtrema_DistShapeShape(vertex, comp)
            dss.Perform()
            check_status(dss.IsDone(), (True,), "distance_reference")
            out[i] = dss.Value()
    return out


# -- exact point-to-B-Rep distance -----------------------------------------------------------


FINITE = 1e99  # surface parameter bounds beyond this are infinite (planes, cylinders, ...)


class Projectors:
    """Point projection onto faces and edges with OpenCascade's search structures built once
    per entity: a surface with finite bounds gets its own ``GeomAPI_ProjectPointOnSurf``,
    initialised on its bounds and then ``Perform``-ed per point (the sample grid of the general
    extrema is built for the first point and reused; ``Init(point, surface)`` per point rebuilt
    it every time, the same bounds and tolerance); an unbounded elementary surface, solved in
    closed form without a grid, keeps one shared projector re-initialised per point. A swept
    surface without an end gets that of its face: the kernel looks for feet from samples of the
    whole range it is given, and in an endless one it missed all feet on a turned hyperbola. Each
    edge gets its own ``Extrema_ExtPC``, initialised once on its range (report 33, item 6)."""

    def __init__(self, faces: list, surfaces: list, edges: list) -> None:
        self._faces = faces
        self._surfaces = surfaces
        self._edges = edges  # (adaptor, first, last)
        self._own: dict[int, GeomAPI_ProjectPointOnSurf | None] = {}
        self._shared = GeomAPI_ProjectPointOnSurf()
        self._ext: dict[int, Extrema_ExtPC] = {}

    def surface(self, k: int, point: gp_Pnt) -> GeomAPI_ProjectPointOnSurf:
        """The projector of face ``k`` after projecting ``point``."""
        if k not in self._own:
            own, bounds = None, self._bounds(k)
            if bounds is not None:
                own = GeomAPI_ProjectPointOnSurf()
                own.Init(self._surfaces[k], *bounds)
            self._own[k] = own
        own = self._own[k]
        if own is not None:
            own.Perform(point)
            return own
        self._shared.Init(point, self._surfaces[k])
        return self._shared

    def _bounds(self, k: int) -> tuple[float, ...] | None:
        """The parameters between which feet on face ``k`` are looked for, or ``None``."""
        surface = self._surfaces[k]
        bounds = surface.Bounds()
        if all(abs(b) < FINITE for b in bounds):
            return bounds
        if surface.IsKind("Geom_ElementarySurface"):
            return None
        own = uv_bounds(self._faces[k])
        return tuple(b if abs(b) < FINITE else c for b, c in zip(bounds, own, strict=True))

    def edge(self, j: int, point: gp_Pnt) -> Extrema_ExtPC:
        """The extrema of edge ``j`` (list position) after projecting ``point``."""
        ext = self._ext.get(j)
        if ext is None:
            adaptor, a, b = self._edges[j][:3]
            ext = Extrema_ExtPC()
            ext.Initialize(adaptor, a, b, 1e-12)
            self._ext[j] = ext
        ext.Perform(point)
        return ext


@dataclass(frozen=True, slots=True)
class DistanceResult:
    """Unsigned distances of n points to the faces of a shape (``BRepDistance``)."""

    distance: np.ndarray  # (n,) mm
    face: np.ndarray  # (n,) 0-based index of the nearest face when the foot is interior, else -1
    edge: np.ndarray  # (n,) 0-based index of the nearest edge when the foot is on a boundary
    foot: np.ndarray  # (n, 3) nearest point on the surface
    n_faces_tested: int
    n_edges_tested: int


def _under(face):
    """The surface of ``face``. The kernel's own cutting of closed faces leaves some on a trimmed
    surface that ends before they do, and no foot is found beyond: these get it untrimmed."""
    surface = BRep_Tool.Surface(face)
    if surface.DynamicType().Name() == "Geom_RectangularTrimmedSurface":
        (a, b, c, d), (u0, u1, v0, v1) = surface.Bounds(), uv_bounds(face)
        near_u, near_v = 1e-9 * (b - a), 1e-9 * (d - c)
        if u0 < a - near_u or u1 > b + near_u or v0 < c - near_v or v1 > d + near_v:
            return untrimmed(surface)
    return surface


class BRepDistance:
    """Unsigned distance from points to the faces of a shell, solid or compound: the nearest foot
    on the exact geometry that OpenCascade finds.

    For a trimmed face F, ``d(p, F) = min(interior critical points of |S(u,v) - p| inside the
    trim, min over the boundary edges)``: the minimum of a continuous function on the closed
    trimmed domain is attained in the interior (a critical point) or on the boundary. Foot
    points come from ``GeomAPI_ProjectPointOnSurf``, the trim test from
    ``BRepTopAdaptor_FClass2d``, the boundary from ``Extrema_ExtPC`` on every edge curve plus
    its end points. Bounding-box lower bounds prune faces and edges. No tessellation is used.
    Faces and edges are indexed in ``TopExp.MapShapes`` order (the ``TopologyIndex`` order).

    The feet are searched from samples of the surface. On planes, cylinders, cones, spheres and tori
    all are found; on a very wavy swept or spline surface one is missed now and then, and the
    distance is then too large, never too small.
    """

    def __init__(
        self,
        shape: ShapeHandle | TopoDS_Shape,
        *,
        box_gap_mm: float = 1e-6,
        trim_tol_mm: float = 1e-9,
    ) -> None:
        shp = _shape(shape)
        self._faces: list = []
        self._surfaces: list = []
        self._classifiers: list = []
        self._edges: list = []  # (adaptor, first, last)
        self._edge_ids: list[int] = []
        with occ_guard("distance_engine_init"):
            fmap = TopTools_IndexedMapOfShape()
            topexp.MapShapes(shp, TopAbs_FACE, fmap)
            for i in range(1, fmap.Size() + 1):
                face = topods.Face(fmap.FindKey(i))
                self._faces.append(face)
                self._surfaces.append(_under(face))
                self._classifiers.append(
                    BRepTopAdaptor_FClass2d(topods.Face(face.Oriented(TopAbs_FORWARD)), trim_tol_mm)
                )
            emap, edges = TopTools_IndexedMapOfShape(), []
            topexp.MapShapes(shp, TopAbs_EDGE, emap)
            for i in range(1, emap.Size() + 1):
                edge = topods.Edge(emap.FindKey(i))
                if BRep_Tool.Degenerated(edge):
                    continue
                adaptor = BRepAdaptor_Curve(edge)
                self._edges.append((adaptor, adaptor.FirstParameter(), adaptor.LastParameter()))
                self._edge_ids.append(i - 1)
                edges.append(edge)
            of_face, of_edge = boxes(self._faces, edges, box_gap_mm)
            self._f_lo, self._f_hi = of_face[:, 0], of_face[:, 1]
            self._e_lo, self._e_hi = of_edge[:, 0], of_edge[:, 1]
            self._proj = Projectors(self._faces, self._surfaces, self._edges)

    @property
    def n_faces(self) -> int:
        return len(self._faces)

    # -- single-entity distances ----------------------------------------------------------
    def face_interior(
        self, k: int, p: np.ndarray, below: float = np.inf
    ) -> tuple[float, np.ndarray | None]:
        """Best (distance, foot) over critical points inside the trim of face ``k``, if it is
        ``below`` this distance."""
        surface = self._surfaces[k]
        if surface is None:
            return np.inf, None
        proj = self._proj.surface(k, gp_Pnt(*map(float, p)))
        best, foot = below, None
        for i in range(1, proj.NbPoints() + 1):
            d = proj.Distance(i)
            if d >= best:
                continue
            u, v = proj.Parameters(i)
            state = self._classifiers[k].Perform(gp_Pnt2d(u, v), True)
            if state == TopAbs_IN or state == TopAbs_ON:
                best, foot = d, np.array(surface.Value(u, v).Coord())
        return (np.inf if foot is None else best), foot

    def edge_distance(self, j: int, p: np.ndarray) -> tuple[float, np.ndarray | None]:
        """Best (distance, foot) on non-degenerate edge ``j`` (end points included)."""
        adaptor, a, b = self._edges[j]
        point = gp_Pnt(*map(float, p))
        best, foot = np.inf, None
        for t in (a, b):
            q = adaptor.Value(t)
            d = q.Distance(point)
            if d < best:
                best, foot = d, np.array(q.Coord())
        ext = self._proj.edge(j, point)
        if ext.IsDone():
            for i in range(1, ext.NbExt() + 1):
                d = float(np.sqrt(ext.SquareDistance(i)))
                if d < best:
                    best, foot = d, np.array(ext.Point(i).Value().Coord())
        return best, foot

    # -- batch query -----------------------------------------------------------------------
    def distance(
        self, points: np.ndarray, *, cancel_check: Callable[[], None] | None = None
    ) -> DistanceResult:
        """Distance of every point (infinite for one that is not finite). ``cancel_check``
        is called every 32 points and may raise ``Cancelled``."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        n = len(pts)
        dist = np.full(n, np.inf)
        face = np.full(n, -1, dtype=np.int64)
        edge = np.full(n, -1, dtype=np.int64)
        foot = np.zeros((n, 3))
        n_faces = n_edges = 0
        with occ_guard("distance_query"):
            for rows in neighbours(pts):
                if cancel_check is not None:
                    cancel_check()
                faces = Near(self._f_lo, self._f_hi, pts[rows])
                edges = Near(self._e_lo, self._e_hi, pts[rows])
                for i in rows:
                    dist[i], q, face[i], edge[i], nf, ne = self._nearest(pts[i], faces, edges)
                    foot[i] = 0.0 if q is None else q
                    n_faces, n_edges = n_faces + nf, n_edges + ne
        return DistanceResult(dist, face, edge, foot, n_faces, n_edges)

    def _nearest(self, p: np.ndarray, faces: Near, edges: Near):
        """Distance and foot of ``p``, the nearest face or edge (the other one is -1), and how
        many of both were asked."""
        best, foot, face, edge, nf, ne = np.inf, None, -1, -1, 0, 0

        def limit() -> float:
            return best

        for k in faces.first(p, limit):
            nf += 1
            d, q = self.face_interior(k, p, best)
            if d < best:
                best, foot, face = d, q, k
        for j in edges.first(p, limit):
            ne += 1
            d, q = self.edge_distance(j, p)
            if d < best:
                best, foot, face, edge = d, q, -1, self._edge_ids[j]
        return best, foot, face, edge, nf, ne


@dataclass(frozen=True, slots=True)
class MassProperty:
    value: float
    eps: float  # relative precision requested from the integrator, not the one reached
    # what OpenCascade returns for it, no upper limit: on spline faces the error was 2e-7 of the
    # value where 1e-9 was asked for and the estimate was below 1e-13
    error_estimate: float


MASS_EPS = 1e-6  # the relative precision that reports and checks ask for. 1e-9 takes three times as
# long on a part of many spline faces and is no better there: where a surface is folded in the hole
# of a ring, both are 8e-4 off (SimJEB 220; ``facearea``)
MASS_FINE_EPS = 1e-9  # ... and where the values are compared with what is known exactly. Analytic
# faces are right to 1e-12 then, spline faces to 2e-7 of the value (with 1e-6: to 3e-6)
_MASS_MEMOS: list[dict] = []  # the active ``mass_memo`` block's values


@contextmanager
def mass_memo() -> Iterator[None]:
    """Within the block, ``volume_precision`` and ``area_precision`` of the same object (the
    same ``ShapeHandle`` or ``TopoDS_Shape`` instance) and ``eps`` are integrated once. Only
    for blocks that do not modify the shapes they measure (export and deviation). A block within
    another one goes on with the values of that."""
    _MASS_MEMOS.append(_MASS_MEMOS[-1] if _MASS_MEMOS else {})
    try:
        yield
    finally:
        _MASS_MEMOS.pop()


def _memoised(kind: str, shape, eps: float, compute: Callable[[], MassProperty]) -> MassProperty:
    if not _MASS_MEMOS:
        return compute()
    memo, key = _MASS_MEMOS[-1], (kind, id(shape), eps)
    hit = memo.get(key)
    if hit is not None and hit[0] is shape:  # the held reference keeps the id from being reused
        return hit[1]
    value = compute()
    memo[key] = (shape, value)
    return value


def volume_precision(shape: ShapeHandle | TopoDS_Shape, eps: float = 1e-9) -> MassProperty:
    """Volume (mm^3) with the requested ``eps`` and the error estimate the integrator returns."""

    def compute() -> MassProperty:
        props = GProp_GProps()
        with occ_guard("volume"):
            err = brepgprop.VolumeProperties(measurable(_shape(shape)), props, eps, False, False)
        return MassProperty(float(props.Mass()), eps, float(err))

    return _memoised("volume", shape, eps, compute)


def area_precision(shape: ShapeHandle | TopoDS_Shape, eps: float = 1e-9) -> MassProperty:
    """Surface area (mm^2) with the requested ``eps`` and the returned error estimate."""

    def compute() -> MassProperty:
        props = GProp_GProps()
        with occ_guard("area"):
            err = brepgprop.SurfaceProperties(measurable(_shape(shape)), props, eps, False)
        return MassProperty(float(props.Mass()), eps, float(err))

    return _memoised("area", shape, eps, compute)
