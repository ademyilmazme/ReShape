"""Replay of a ``FeatureHistory`` with OpenCascade, and the solid-to-solid comparison.

- ``extrude``: the sketch face (``BRepBuilderAPI_MakeFace`` on the sketch plane, wires fixed
  by ``ShapeFix_Face``) swept by ``BRepPrimAPI_MakePrism``;
- ``revolve``: the sketch face turned by ``BRepPrimAPI_MakeRevol``;
- either of them as ``add`` or ``cut``: united with the body or cut from it, faces that then lie
  on one surface merged;
- ``imported_body``: the solid given by the caller;
- ``hole``: a cylinder from ``entry - margin * direction``, if it goes through to ``beyond`` past
  its exit, cut with ``BRepAlgoAPI_Cut``;
- ``pattern_circular``: the seed's tool rotated ``count - 1`` times and cut;
- ``fillet``: the edges found geometrically (distance of the recorded mid point and end points
  to the body's edges) and rounded by ``BRepFilletAPI_MakeFillet``;
- ``replace_face``: the walls around a flat face led on beyond the surface given by the caller, and
  the body cut there (``BRepAlgoAPI_Splitter``).

``compare_solids`` measures two solids against each other: area samples of each, exact
distance to the other's faces (``BRepDistance``), volumes and areas.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse, BRepAlgoAPI_Splitter
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_Copy,
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeVertex,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Transform,
)
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepClass3d import BRepClass3d_SolidClassifier
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeRevol,
)
from OCC.Core.GC import GC_MakeArcOfCircle
from OCC.Core.GeomAbs import GeomAbs_Plane
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Circ, gp_Dir, gp_Pln, gp_Pnt, gp_Trsf, gp_Vec
from OCC.Core.ShapeFix import ShapeFix_Face
from OCC.Core.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_IN, TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.TopTools import TopTools_ListOfShape

from ..ir.history import FeatureHistory, HistoryFeature, Sketch
from .booleans import boolean
from .checks import analyzer_report
from .edit_chains import bspline_curve
from .facepoints import solid_points
from .guard import occ_guard
from .pinch import filleted
from .queries import BRepDistance, area, bounding_box, quick_size, volume
from .shapes import ShapeHandle

NEAR_MM = (0.0, 1e-6, 1e-5, 1e-4)  # what is as near as this touches, tried in this order
NO_CHANGE = 1e-6  # of the volume of a tool


class ReplayError(Exception):
    """A history step could not be built; ``feature`` is its id."""

    def __init__(self, feature: str, message: str) -> None:
        super().__init__(f"{feature}: {message}")
        self.feature = feature


def _pnt(p) -> gp_Pnt:
    return gp_Pnt(*map(float, p))


def _dir(d) -> gp_Dir:
    return gp_Dir(*map(float, d))


def sketch_face(sketch: Sketch):
    """The planar face bounded by the sketch's loops (first loop outer)."""
    pl = sketch.plane
    wires = []
    for loop in sketch.loops:
        mw = BRepBuilderAPI_MakeWire()
        for s in loop:
            if s.kind == "line":
                e = BRepBuilderAPI_MakeEdge(_pnt(pl.point(s.start)), _pnt(pl.point(s.end))).Edge()
            elif s.kind == "arc":
                arc = GC_MakeArcOfCircle(
                    _pnt(pl.point(s.start)), _pnt(pl.point(s.mid)), _pnt(pl.point(s.end))
                ).Value()
                e = BRepBuilderAPI_MakeEdge(arc).Edge()
            elif s.kind == "spline":
                flat = np.repeat(np.asarray(s.knots, float), s.multiplicities)
                poles = np.array([pl.point(q) for q in s.poles])
                e = BRepBuilderAPI_MakeEdge(bspline_curve(poles, flat, s.degree)).Edge()
            else:
                c = gp_Circ(gp_Ax2(_pnt(pl.point(s.center)), _dir(pl.normal)), float(s.radius))
                e = BRepBuilderAPI_MakeEdge(c).Edge()
            mw.Add(e)
        if not mw.IsDone():
            raise ValueError("sketch loop is not a connected wire")
        wires.append(mw.Wire())
    mf = BRepBuilderAPI_MakeFace(gp_Pln(_pnt(pl.origin), _dir(pl.normal)), wires[0], True)
    for w in wires[1:]:
        mf.Add(w)
    if not mf.IsDone():
        raise ValueError("sketch face could not be built")
    fix = ShapeFix_Face(mf.Face())
    fix.FixOrientation()
    fix.Perform()
    return fix.Face()


def _parts(shape, kind) -> list[TopoDS_Shape]:
    exp, out = TopExp_Explorer(shape, kind), []
    while exp.More():
        out.append(exp.Current())
        exp.Next()
    return out


def _one_solid(shape, fid: str):
    solids = _parts(shape, TopAbs_SOLID)
    if len(solids) != 1:
        raise ReplayError(fid, f"{len(solids)} solids instead of one")
    return topods.Solid(solids[0])


def _combined(kind, body, tool, fid: str):
    """The body without the tool, or united with it. Where an edge of one lies on a face of the
    other but for a hair, OpenCascade now and then changes nothing or gives pieces, and no error:
    it is asked again with such edges and faces as touching. A tool that then changes nothing
    either does lie where there is nothing to change."""
    before, size = (quick_size(s)[0] for s in (body, tool))
    unchanged, wrong = None, ""
    for near in NEAR_MM:
        out = boolean(kind, body, tool, near)
        solids = [] if out is None else _parts(out, TopAbs_SOLID)
        if len(solids) != 1:
            wrong = wrong or f"{len(solids)} solids instead of one"
        elif abs(quick_size(solids[0])[0] - before) > NO_CHANGE * size:
            return topods.Solid(solids[0])
        else:
            unchanged = unchanged or topods.Solid(solids[0])
    if unchanged is None:
        raise ReplayError(fid, wrong)
    return unchanged


def _cut(body, tool, fid: str):
    return _combined(BRepAlgoAPI_Cut, body, tool, fid)


def _merged(shape):
    """``shape`` with the faces on one surface joined; as it is where that fails. Joined faces have
    come out with edges that have no curve on them, and whoever reads such an edge is ended. The
    joining writes new curves on to the edges that it is given, also with its safe mode on, and
    a solid that shares them lost 0.8 % of its volume; so it is given a copy."""
    try:
        own = BRepBuilderAPI_Copy(shape).Shape()
        joining = ShapeUpgrade_UnifySameDomain(own, True, True, False)
        joining.Build()
        joined = joining.Shape()
        return joined if BRepCheck_Analyzer(joined, True, False).IsValid() else shape
    except RuntimeError:
        return shape


def _swept(f: HistoryFeature):
    """The prism of an ``extrude`` (of a cut with its margins) or the turned ``revolve``."""
    face, p = sketch_face(f.sketch), f.params
    if f.kind == "revolve":
        ax = gp_Ax1(_pnt(p["axis_point"]), _dir(p["axis_direction"]))
        return BRepPrimAPI_MakeRevol(face, ax, math.radians(float(p["angle_deg"]))).Shape()
    d, length = np.asarray(p["direction"], float), float(p["distance"])
    if p.get("operation") == "cut" and p.get("margin"):
        m = float(p["margin"])
        back = gp_Trsf()
        back.SetTranslation(gp_Vec(*map(float, -m * d)))
        face = BRepBuilderAPI_Transform(face, back, True).Shape()
        length += m + _past_the_exit(p)
    return BRepPrimAPI_MakePrism(face, gp_Vec(*map(float, length * d))).Shape()


def _past_the_exit(p: dict[str, Any]) -> float:
    """How far a cut goes on where it is open at its end."""
    return float(p.get("beyond", p["margin"])) if p.get("through") else 0.0


def _extended(body, f: HistoryFeature):
    """The body after an ``extrude`` or ``revolve``: a new one, or united with it or cut."""
    tool, operation = _one_solid(_swept(f), f.id), f.params.get("operation", "new")
    if operation == "new":
        return tool
    if body is None:
        raise ReplayError(f.id, "no base body before this feature")
    if operation not in ("add", "cut"):
        raise ReplayError(f.id, f"unknown operation {operation!r}")
    kind = BRepAlgoAPI_Fuse if operation == "add" else BRepAlgoAPI_Cut
    return _one_solid(_merged(_combined(kind, body, tool, f.id)), f.id)


def hole_tool(p: dict[str, Any]):
    """The cutting cylinder of a ``hole`` feature."""
    d = np.asarray(p["direction"], float)
    m = float(p["margin"])
    start = np.asarray(p["entry"], float) - m * d
    length = float(p["depth"]) + m + _past_the_exit(p)
    return BRepPrimAPI_MakeCylinder(
        gp_Ax2(_pnt(start), _dir(d)), 0.5 * float(p["diameter"]), length
    ).Shape()


def _rotated(shape, axis_point, axis_dir, angle_rad: float):
    t = gp_Trsf()
    t.SetRotation(gp_Ax1(_pnt(axis_point), _dir(axis_dir)), angle_rad)
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


def _point_edge(p, edge) -> float:
    ds = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(_pnt(p)).Vertex(), edge)
    return ds.Value() if ds.IsDone() else math.inf


def find_edge(body, rec: dict[str, Any], tol: float):
    """The edge of ``body`` recorded as ``rec`` (``mid``, ``start``, ``end``, ``closed``,
    ``points``): every recorded point within ``tol`` of it and, for an open edge, its ends
    within ``tol`` of ``start`` and ``end`` (any order); a closed edge (a full circle) must be
    closed, its seam vertex may lie anywhere. ``None`` if there is none."""
    best, best_d = None, math.inf
    exp = TopExp_Explorer(body, TopAbs_EDGE)
    s, e = np.asarray(rec["start"], float), np.asarray(rec["end"], float)
    closed = bool(rec.get("closed", False))
    pts = [rec["mid"], *rec.get("points", [])]
    while exp.More():
        edge = topods.Edge(exp.Current())
        exp.Next()
        if BRep_Tool.Degenerated(edge):
            continue
        a = np.array(BRep_Tool.Pnt(topexp.FirstVertex(edge)).Coord())
        b = np.array(BRep_Tool.Pnt(topexp.LastVertex(edge)).Coord())
        if closed:
            ends = 0.0 if np.linalg.norm(a - b) <= tol else math.inf
        else:
            ends = min(
                max(np.linalg.norm(a - s), np.linalg.norm(b - e)),
                max(np.linalg.norm(a - e), np.linalg.norm(b - s)),
            )
        if ends > tol:
            continue
        d = max(_point_edge(p, edge) for p in pts)
        if d <= tol and d + ends < best_d:
            best, best_d = edge, d + ends
    return best


def _fillet(body, f: HistoryFeature, tol: float):
    mk = BRepFilletAPI_MakeFillet(body)
    for e in f.params["edges"]:
        edge = find_edge(body, e, tol)
        if edge is None:
            raise ReplayError(f.id, f"edge through {np.round(e['mid'], 3).tolist()} not found")
        mk.Add(float(f.params["radius"]), edge)
    out, why = filleted(mk, body)
    if out is None:
        raise ReplayError(f.id, f"no fillet: {why}")
    return _one_solid(out, f.id)


def _flat_face(body, point: np.ndarray, normal: np.ndarray, tol: float):
    """The flat face of ``body`` that looks along ``normal`` (to 1e-3 rad) and holds ``point``
    within ``tol``: (it, the point on it, its own normal)."""
    at = BRepBuilderAPI_MakeVertex(_pnt(point)).Vertex()
    for shape in _parts(body, TopAbs_FACE):
        ad = BRepAdaptor_Surface(topods.Face(shape))
        if ad.GetType() != GeomAbs_Plane:
            continue
        n = np.array(ad.Plane().Axis().Direction().Coord())
        n *= 1.0 if n @ normal > 0.0 else -1.0
        if np.linalg.norm(n - normal) > 1e-3:
            continue
        near = BRepExtrema_DistShapeShape(at, shape)
        if near.IsDone() and near.Value() <= tol:
            return shape, np.array(near.PointOnShape2(1).Coord()), n
    return None


def _replaced(body, f: HistoryFeature, sheet, tol: float):
    """The flat face at ``point`` gives way to ``sheet``, a surface that reaches beyond it: its
    walls are led on past the surface, and what then lies on the far side is taken away."""
    found = _flat_face(body, *(np.asarray(f.params[k], float) for k in ("point", "normal")), tol)
    if found is None:
        raise ReplayError(f.id, f"no flat face at {np.round(f.params['point'], 3).tolist()}")
    face, point, normal = found
    box = bounding_box(ShapeHandle.from_shape(sheet, f.id))
    corners = np.array([[x, y, z] for x in (box.lo[0], box.hi[0]) for y in (box.lo[1], box.hi[1])
                        for z in (box.lo[2], box.hi[2])])  # fmt: skip
    size = float(np.linalg.norm(np.subtract(box.hi, box.lo)))
    length = float(max(((corners - point) @ normal).max(), 0.0)) + 0.1 * size
    more = BRepPrimAPI_MakePrism(face, gp_Vec(*map(float, length * normal))).Shape()
    taller = boolean(BRepAlgoAPI_Fuse, body, more)
    if taller is None:
        raise ReplayError(f.id, "the walls could not be led on")
    split, whole, tool = BRepAlgoAPI_Splitter(), TopTools_ListOfShape(), TopTools_ListOfShape()
    whole.Append(_merged(taller))
    tool.Append(sheet)
    split.SetArguments(whole)
    split.SetTools(tool)
    split.SetNonDestructive(True)
    split.Build()
    below, kept = _pnt(point - min(1e-3 * size, 0.1 * length) * normal), []
    for piece in _parts(split.Shape(), TopAbs_SOLID):
        if BRepClass3d_SolidClassifier(topods.Solid(piece), below, 1e-7).State() == TopAbs_IN:
            kept.append(piece)
    if len(kept) != 1 or len(_parts(split.Shape(), TopAbs_SOLID)) < 2:
        raise ReplayError(f.id, "the surface does not close the walls")
    return _one_solid(_merged(kept[0]), f.id)


def flat_face_at(handle: ShapeHandle, point, normal, tolerance_mm: float
                 ) -> tuple[np.ndarray, np.ndarray] | None:  # fmt: skip
    """The point on the flat face of a solid nearest to ``point``, and the outward normal there."""
    found = _flat_face(handle.shape, np.asarray(point, float), np.asarray(normal, float),
                       tolerance_mm)  # fmt: skip
    return None if found is None else found[1:]


def replay(
    history: FeatureHistory,
    bodies: dict[str, ShapeHandle] | None = None,
    *,
    edge_tol_mm: float = 1e-3,
    volumes: dict[str, float] | None = None,
    steps: dict[str, ShapeHandle] | None = None,
) -> ShapeHandle:
    """The solid of ``history``; ``bodies`` maps the ids of ``imported_body`` features to solids
    and those of ``replace_face`` features to the surface, one face. ``steps`` receives the body
    after each feature, by its id, ``volumes`` its volume. Raises ``ReplayError`` naming the
    feature that failed."""
    body = None
    tools: dict[str, Any] = {}
    for f in history.features:
        p = f.params
        try:
            with occ_guard("history_replay", entities=(f.id,)):
                if f.kind in ("extrude", "revolve"):
                    body = _extended(body, f)
                elif f.kind == "imported_body":
                    if not bodies or f.id not in bodies:
                        raise ReplayError(f.id, "imported body not supplied")
                    body = bodies[f.id].shape
                elif body is None:
                    raise ReplayError(f.id, "no base body before this feature")
                elif f.kind == "pocket":
                    face = sketch_face(f.sketch)
                    n = np.asarray(f.sketch.plane.normal, float)
                    m = float(p["margin"])
                    tool = BRepPrimAPI_MakePrism(
                        face, gp_Vec(*((float(p["depth"]) + m) * n))
                    ).Shape()
                    body = _cut(body, tool, f.id)
                elif f.kind == "hole":
                    tools[f.id] = hole_tool(p)
                    body = _cut(body, tools[f.id], f.id)
                elif f.kind == "pattern_circular":
                    seed = tools.get(p["seed"])
                    if seed is None:
                        raise ReplayError(f.id, f"seed {p['seed']} is not a hole")
                    step = math.radians(float(p["angle_step_deg"]))
                    for k in range(1, int(p["count"])):
                        tool = _rotated(seed, p["axis_point"], p["axis_direction"], k * step)
                        body = _cut(body, tool, f.id)
                elif f.kind == "fillet":
                    body = _fillet(body, f, edge_tol_mm)
                elif f.kind == "replace_face":
                    if not bodies or f.id not in bodies:
                        raise ReplayError(f.id, "surface not supplied")
                    body = _replaced(body, f, bodies[f.id].shape, edge_tol_mm)
                else:
                    raise ReplayError(f.id, f"unknown feature kind {f.kind!r}")
                present = ShapeHandle.from_shape(body, f.id)
                if volumes is not None:
                    volumes[f.id] = volume(present)
                if steps is not None:
                    steps[f.id] = present
        except ReplayError:
            raise
        except Exception as exc:  # noqa: BLE001 - any kernel failure names the feature
            raise ReplayError(f.id, f"{type(exc).__name__}: {exc}") from exc
    if body is None:
        raise ReplayError("-", "empty history")
    out = ShapeHandle.from_shape(body, "feature_history")
    if not analyzer_report(out).valid:
        raise ReplayError(history.features[-1].id, "the replayed solid is not valid")
    return out


def solids_of(handle: ShapeHandle) -> tuple[ShapeHandle | None, int]:
    """The single solid of ``handle`` (a solid or a compound) and the number of solids."""
    solids = _parts(handle.shape, TopAbs_SOLID)
    if len(solids) != 1:
        return None, len(solids)
    if handle.shape.ShapeType() == TopAbs_SOLID:
        return handle, 1
    return ShapeHandle.from_shape(topods.Solid(solids[0]), handle.origin), 1


def compare_solids(
    a: ShapeHandle,
    b: ShapeHandle,
    *,
    max_points: int = 4000,
    seed: int = 0,
) -> dict[str, float]:
    """Two-sided sampled distance (exact distance of about ``max_points`` points on the faces and
    edges of each solid to the other, ``facepoints``) and the volumes and areas of both."""
    va, vb, aa, ab = volume(a), volume(b), area(a), area(b)
    pa, pb = (solid_points(s, max_points, seed=seed).all for s in (a, b))
    d_ab = BRepDistance(b).distance(pa).distance if len(pa) else np.zeros(1)
    d_ba = BRepDistance(a).distance(pb).distance if len(pb) else np.zeros(1)
    return {
        "distance_mm": float(max(d_ab.max(), d_ba.max())),
        "distance_a_to_b_mm": float(d_ab.max()),
        "distance_b_to_a_mm": float(d_ba.max()),
        "volume_a_mm3": va,
        "volume_b_mm3": vb,
        "area_a_mm2": aa,
        "area_b_mm2": ab,
        "volume_rel_diff": abs(va - vb) / max(abs(vb), 1e-300),
        "spacing_mm": math.sqrt(max(aa, ab) / max_points),
        "n_samples": int(len(pa) + len(pb)),
    }


__all__ = [
    "ReplayError",
    "compare_solids",
    "find_edge",
    "flat_face_at",
    "hole_tool",
    "replay",
    "sketch_face",
    "solids_of",
]
