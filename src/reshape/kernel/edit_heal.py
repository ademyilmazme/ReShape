"""Healing operators of the CAD repair workspace (``reshape.edit``, report 31), each OpenCascade's
own where it has one:

- ``canonical_surface``: the plane, cylinder, cone, sphere or torus a face's surface is within
  a tolerance (``GeomConvert_SurfToAnaSurf`` on the face's parameter box), for Simplify;
- ``recompute_edge_tolerances``: an edge's tolerance set from its geometry again
  (``breplib.SameParameter`` from a reset tolerance), kept only where it falls; the gap
  between the edge's faces is measured and reported, since no tolerance can go below half of
  it without moving the faces;
- ``drop_short_edges``: edges shorter than a length merged into their neighbours
  (``ShapeFix_Wireframe``);
- ``fill_loops``: faces removed and every open loop of the rest closed by a new face: a plane
  where the loop lies in one (``BRepLib_FindSurface``), else an N-sided patch through the loop's
  edges, tangent to the faces along it (``BRepFill_Filling``); everything sewn into a solid.

Each returns ``(ShapeHandle, "", info)`` only for one valid closed solid per input body
(``edit_ops.finish``), else ``(None, reason, info)``.
"""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_Copy,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeVertex,
    BRepBuilderAPI_Sewing,
)
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.BRepFill import BRepFill_Filling
from OCC.Core.BRepLib import BRepLib_FindSurface, breplib
from OCC.Core.BRepTools import breptools
from OCC.Core.GeomAbs import (
    GeomAbs_BezierSurface,
    GeomAbs_BSplineSurface,
    GeomAbs_C0,
    GeomAbs_G1,
    GeomAbs_OffsetSurface,
    GeomAbs_OtherSurface,
    GeomAbs_SurfaceOfExtrusion,
    GeomAbs_SurfaceOfRevolution,
)
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCC.Core.GeomConvert import GeomConvert_MinGap, GeomConvert_SurfToAnaSurf
from OCC.Core.GeomLProp import GeomLProp_SLProps
from OCC.Core.ShapeAnalysis import ShapeAnalysis_FreeBounds
from OCC.Core.ShapeBuild import ShapeBuild_ReShape
from OCC.Core.ShapeFix import ShapeFix_Face, ShapeFix_ShapeTolerance, ShapeFix_Wireframe
from OCC.Core.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_FORWARD,
    TopAbs_SHAPE,
    TopAbs_VERTEX,
    TopAbs_WIRE,
)
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import TopoDS_Face, topods
from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape

from .build import _solid_from_shell_shape
from .edit_ops import finish
from .guard import occ_guard
from .shapes import ShapeHandle

EXACT_FRACTION = 0.1  # as recon.fits: a fit this far inside the tolerance is the surface
BETTER = 10.0  # as recon.fits: a richer surface wins when this many times closer

FREEFORM = (GeomAbs_BSplineSurface, GeomAbs_BezierSurface, GeomAbs_SurfaceOfRevolution,
            GeomAbs_SurfaceOfExtrusion, GeomAbs_OffsetSurface, GeomAbs_OtherSurface)  # fmt: skip
TRACE_POINTS = 41  # samples per edge for the gap between its faces
FILL_POINTS = 30  # points per boundary edge of a filling patch (OCC's default: 15)


def _map(shape, kind) -> TopTools_IndexedMapOfShape:
    m = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, kind, m)
    return m


def _edge_faces(shape) -> TopTools_IndexedDataMapOfShapeListOfShape:
    m = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, m)
    return m


def _faces_of(efm, edge) -> list:
    if not efm.Contains(edge):
        return []
    out = []
    for f in efm.FindFromKey(edge):
        if not any(f.IsSame(g) for g in out):
            out.append(topods.Face(f))
    return out


# -- Simplify -------------------------------------------------------------------------------------


def is_freeform(handle: ShapeHandle, k: int) -> bool:
    """Face ``k`` (0-based) lies on a surface other than a plane, cylinder, cone, sphere, torus."""
    face = topods.Face(_map(handle.shape, TopAbs_FACE).FindKey(k + 1))
    return BRepAdaptor_Surface(face, False).GetType() in FREEFORM


def _normal(surf, u: float, v: float) -> np.ndarray | None:
    props = GeomLProp_SLProps(surf, u, v, 1, 1e-9)
    if not props.IsNormalDefined():
        return None
    return np.array(props.Normal().Coord())


def canonical_surface(handle: ShapeHandle, k: int, tol_mm: float, points=None):
    """``(surface, gap_mm)``: the analytic surface face ``k`` (0-based) lies on within ``tol_mm``
    (``GeomConvert_SurfToAnaSurf`` on the face's parameter box, else on the whole surface), or
    ``(None, None)``. The gap is OpenCascade's own measure of the conversion and the distance of
    ``points`` (points of the face; default: sampled here) to the new surface. OpenCascade's
    simplest surface is taken, unless it is not within ``EXACT_FRACTION`` of the tolerance and its
    minimum-gap conversion is ``BETTER`` times closer (the rule of Mode 1's ``fits.choose``: a
    large-radius band keeps its radius instead of becoming a plane; report 33, item 21)."""
    from .edit_surface import sample_faces, surface_distance

    with occ_guard("canonical_surface"):
        face = topods.Face(_map(handle.shape, TopAbs_FACE).FindKey(k + 1))
        surf = BRep_Tool.Surface(face)
        u0, u1, v0, v1 = breptools.UVBounds(face)
        out = None
        for bounded in (True, False):
            conv = GeomConvert_SurfToAnaSurf(surf)
            try:
                out = (conv.ConvertToAnalytical(float(tol_mm), u0, u1, v0, v1) if bounded
                       else conv.ConvertToAnalytical(float(tol_mm)))  # fmt: skip
            except RuntimeError:
                out = None
            if out is not None:  # pythonocc returns None for a null handle
                break
        if out is None:
            return None, None
        P = (sample_faces(handle, [k], max(0.1 * tol_mm, 1e-4), max_points=400)
             if points is None else np.asarray(points, float).reshape(-1, 3))  # fmt: skip

        def gap_of(c, s):
            return max(float(c.Gap()), float(surface_distance(s, P).max()) if len(P) else 0.0)

        gap = gap_of(conv, out)
        if gap > EXACT_FRACTION * tol_mm:  # not exact: does the minimum-gap type hold it closer?
            for bounded in (True, False):
                conv2 = GeomConvert_SurfToAnaSurf(surf)
                conv2.SetConvType(GeomConvert_MinGap)
                try:
                    out2 = (conv2.ConvertToAnalytical(float(tol_mm), u0, u1, v0, v1) if bounded
                            else conv2.ConvertToAnalytical(float(tol_mm)))  # fmt: skip
                except RuntimeError:
                    out2 = None
                if out2 is not None:
                    if gap_of(conv2, out2) * BETTER <= gap:
                        out, gap = out2, gap_of(conv2, out2)
                    break
        return (out, gap) if gap <= tol_mm else (None, None)


def _on_surface(face, surface, ctx, max_tol_mm: float):
    """``face`` moved onto ``surface`` with its own wires and orientation (``ShapeFix_Face`` adds
    the edges' parameter curves on it, its changes recorded in ``ctx``), or ``None`` when that
    face is not valid. ``surface`` is turned first so its normal runs as the old one's does at
    the face's parameter centre (a recognised plane comes with either normal)."""
    old = BRep_Tool.Surface(face)
    u0, u1, v0, v1 = breptools.UVBounds(face)
    um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    n_old = _normal(old, um, vm)
    proj = GeomAPI_ProjectPointOnSurf(old.Value(um, vm), surface)
    if n_old is not None and proj.NbPoints():
        a, b = proj.LowerDistanceParameters()
        n_new = _normal(surface, a, b)
        if n_new is not None and float(n_old @ n_new) < 0.0:
            surface = surface.UReversed()
    bld, new = BRep_Builder(), TopoDS_Face()
    bld.MakeFace(new, surface, 1e-7)
    ex = TopExp_Explorer(face.Oriented(TopAbs_FORWARD), TopAbs_WIRE)
    while ex.More():
        bld.Add(new, ex.Current())
        ex.Next()
    new.Orientation(face.Orientation())
    fix = ShapeFix_Face(new)
    fix.SetContext(ctx)
    fix.FixAddNaturalBoundMode = 0
    fix.FixOrientationMode = 0
    fix.SetPrecision(1e-6)
    fix.SetMaxTolerance(float(max_tol_mm))
    fix.Perform()
    return fix.Face() if BRepCheck_Analyzer(fix.Face()).IsValid() else None


def replace_face_surfaces(handle: ShapeHandle, surfaces: dict, max_tol_mm: float
                          ) -> tuple[ShapeHandle | None, str, list[int]]:  # fmt: skip
    """Each face ``k`` (0-based) of ``surfaces`` moved onto ``surfaces[k]`` with its own wires,
    edges and orientation (the edges stay shared with the neighbours), all in one rebuild of the
    solid. Returns the solid (or ``None`` with the reason) and the faces left as they were (their
    face on the new surface was not valid)."""
    with occ_guard("replace_face_surfaces"):
        # on a copy: ShapeFix adds parameter curves to the edges, which the input shares
        work = BRepBuilderAPI_Copy(handle.shape).Shape()
        fmap = _map(work, TopAbs_FACE)
        ctx = ShapeBuild_ReShape()
        kept = []
        for k, surf in surfaces.items():
            face = topods.Face(fmap.FindKey(int(k) + 1))
            new = _on_surface(face, surf, ctx, max_tol_mm)
            if new is None:
                kept.append(int(k))
                continue
            ctx.Replace(face, new)
        if len(kept) == len(surfaces):
            return None, "no face is valid on its new surface", kept
        out = ctx.Apply(work)
    res, why = finish(out, handle, f"simplified:{handle.origin}")
    return res, why, kept


def face_departures(before: ShapeHandle, after: ShapeHandle, faces, tol_mm: float) -> dict:
    """Per face ``k`` of ``faces`` (0-based, the same face in ``after`` as in ``before``: a
    rebuild in place keeps the order): ``(distance, tolerance)``, the largest distance of its
    tessellation vertices in ``after`` from the solid ``before`` and the largest tolerance of its
    edges and vertices. A face whose surface was replaced is judged by both."""
    from .queries import BRepDistance
    from .tessellate import tessellate

    fm = tessellate(after, max(0.1 * tol_mm, 1e-4), 0.2)
    want = np.asarray(sorted({int(k) for k in faces}), np.int64)
    sel = np.isin(fm.face_index, want)
    tri_v = fm.triangles[sel]
    tri_f = np.repeat(fm.face_index[sel], 3)
    vi, first = np.unique(tri_v.ravel(), return_index=True)
    d = BRepDistance(before).distance(fm.vertices[vi]).distance if len(vi) else np.zeros(0)
    owner = tri_f[first]
    out: dict[int, tuple[float, float]] = {}
    fmap = _map(after.shape, TopAbs_FACE)
    with occ_guard("face_departures"):
        for k in want.tolist():
            dist = float(d[owner == k].max()) if (owner == k).any() else 0.0
            face, tol = fmap.FindKey(k + 1), 0.0
            for kind, fn in ((TopAbs_EDGE, topods.Edge), (TopAbs_VERTEX, topods.Vertex)):
                ex = TopExp_Explorer(face, kind)
                while ex.More():
                    tol = max(tol, float(BRep_Tool.Tolerance(fn(ex.Current()))))
                    ex.Next()
            out[k] = (dist, tol)
    return out


# -- Fix Inexact Edges ----------------------------------------------------------------------------


def edge_gap(edge, faces) -> float | None:
    """Largest distance between the traces of ``edge`` on its two faces (its parameter curves on
    their surfaces, at the same parameters): the gap no edge tolerance can close by less than
    half. ``None`` for an edge on fewer than two faces."""
    pts = []
    for f in faces[:2]:
        c2d, a, b = BRep_Tool.CurveOnSurface(edge, f)
        if c2d is None:
            return None
        s = BRepAdaptor_Surface(f)
        uv = [c2d.Value(float(t)) for t in np.linspace(a, b, TRACE_POINTS)]
        pts.append(np.array([s.Value(p.X(), p.Y()).Coord() for p in uv]))
    if len(pts) < 2:
        return None
    return float(np.linalg.norm(pts[0] - pts[1], axis=1).max())


def recompute_edge_tolerances(handle: ShapeHandle, edges=None, min_mm: float = 1e-4
                              ) -> tuple[ShapeHandle | None, str, dict]:  # fmt: skip
    """The tolerance of every edge in ``edges`` (0-based; default: all above ``min_mm``) set
    from its geometry again: reset, its parameter curves made same-parameter with its 3D curve
    (``breplib.SameParameter``), the vertices updated. An edge whose tolerance would rise keeps
    its old one. The dict lists per edge (1-based) the tolerance before and after and the gap
    between its faces."""
    info: dict = {"edges": []}
    with occ_guard("recompute_edge_tolerances"):
        shape = BRepBuilderAPI_Copy(handle.shape).Shape()
        emap = _map(shape, TopAbs_EDGE)
        efm = _edge_faces(shape)
        bld, reset = BRep_Builder(), ShapeFix_ShapeTolerance()
        if edges is None:
            todo = [j for j in range(emap.Size())
                    if BRep_Tool.Tolerance(topods.Edge(emap.FindKey(j + 1))) > min_mm]  # fmt: skip
        else:
            todo = sorted({int(j) for j in edges})
        lowered = 0
        for j in todo:
            e = topods.Edge(emap.FindKey(j + 1))
            old = float(BRep_Tool.Tolerance(e))
            if BRep_Tool.Degenerated(e):
                continue
            # the edge and its vertices set to a minimum (BRep_Builder's updates only raise a
            # tolerance); SameParameter sets the edge's, UpdateTolerances the vertices' to what
            # every edge at them needs
            reset.SetTolerance(e, 1e-7, TopAbs_SHAPE)
            bld.SameParameter(e, False)
            breplib.SameParameter(e, 1e-7)
            new = float(BRep_Tool.Tolerance(e))
            if not BRep_Tool.SameParameter(e) or new > old:
                reset.SetTolerance(e, old, TopAbs_EDGE)  # the old tolerance holds: keep it
                bld.SameParameter(e, True)
                new = old
            lowered += new < old
            info["edges"].append({"edge": j + 1, "before_mm": old, "after_mm": new,
                                  "gap_mm": edge_gap(e, _faces_of(efm, e))})  # fmt: skip
        breplib.UpdateTolerances(shape, False)
        info["lowered"] = int(lowered)
    if not lowered:
        return None, "no edge tolerance could be lowered", info
    out, why = finish(shape, handle, f"tolerances:{handle.origin}")
    return out, why, info


# -- Remove Short Edges ---------------------------------------------------------------------------


def drop_short_edges(
    handle: ShapeHandle, max_len_mm: float
) -> tuple[ShapeHandle | None, str, dict]:
    """Edges shorter than ``max_len_mm`` merged into their neighbours, the faces' wires closed
    again (``ShapeFix_Wireframe``: small edges dropped, wire gaps fixed, tolerances at most the
    length)."""
    with occ_guard("drop_short_edges"):
        before = _map(handle.shape, TopAbs_EDGE).Size()
        sfw = ShapeFix_Wireframe(BRepBuilderAPI_Copy(handle.shape).Shape())
        sfw.SetPrecision(float(max_len_mm))
        sfw.SetMaxTolerance(float(max_len_mm))
        sfw.SetModeDropSmallEdges(True)
        small = bool(sfw.FixSmallEdges())
        sfw.FixWireGaps()
        shape = sfw.Shape()
        after = _map(shape, TopAbs_EDGE).Size()
    info = {"edges_before": before, "edges_after": after}
    if not small or after >= before:
        return None, f"no edge shorter than {max_len_mm:g} mm could be removed", info
    out, why = finish(shape, handle, f"short_edges:{handle.origin}")
    return out, why, info


# -- Fill ------------------------------------------------------------------------------------------


def _midpoint(edge) -> np.ndarray:
    c = BRepAdaptor_Curve(edge)
    return np.array(c.Value(0.5 * (c.FirstParameter() + c.LastParameter())).Coord())


def _loop_face(wire, efm, tol_mm: float, smooth: np.ndarray):
    """A face closing ``wire``: planar when it lies in a plane within ``tol_mm``, else a patch
    through its edges (``BRepFill_Filling``), tangent (G1) to the face along an edge whose
    midpoint is in ``smooth`` (the removed face continued it smoothly there), else only through
    the edge (C0: a sharp edge stays sharp). ``(face, how)`` or ``(None, reason)``."""
    fs = BRepLib_FindSurface(wire, float(tol_mm), True)
    if fs.Found():
        mk = BRepBuilderAPI_MakeFace(fs.Surface(), wire)
        if mk.IsDone():
            return mk.Face(), "plane"
    fill = BRepFill_Filling(3, FILL_POINTS, 3, False, 1e-5, min(1e-4, 0.01 * tol_mm))
    ex = TopExp_Explorer(wire, TopAbs_EDGE)
    while ex.More():
        e = topods.Edge(ex.Current())
        sup = _faces_of(efm, e)
        near = len(smooth) and float(np.linalg.norm(smooth - _midpoint(e), axis=1).min()) <= 1e-4
        if sup and near:
            fill.Add(e, sup[0], GeomAbs_G1, True)
        else:
            fill.Add(e, GeomAbs_C0, True)
        ex.Next()
    try:
        fill.Build()
    except RuntimeError:
        return None, "no patch through the loop"
    if not fill.IsDone():
        return None, "no patch through the loop"
    return fill.Face(), "patch"


GAP_SAMPLES = 16  # points per boundary edge of a new face where its gap to the loop is measured


def _patch_gap(face, wire) -> float:
    """Largest distance from points along the boundary edges of a new face to the loop it
    closes: the gap the sewing has to bridge (0 where the face was built on the loop's edges)."""
    gap = 0.0
    ex = TopExp_Explorer(face, TopAbs_EDGE)
    while ex.More():
        edge = topods.Edge(ex.Current())
        if not BRep_Tool.Degenerated(edge):
            c = BRepAdaptor_Curve(edge)
            for t in np.linspace(c.FirstParameter(), c.LastParameter(), GAP_SAMPLES):
                v = BRepBuilderAPI_MakeVertex(c.Value(float(t))).Vertex()
                d = BRepExtrema_DistShapeShape(v, wire)
                if d.IsDone():
                    gap = max(gap, float(d.Value()))
        ex.Next()
    return gap


def fill_loops(handle: ShapeHandle, remove=(), tol_mm: float = 0.1, smooth=None
               ) -> tuple[ShapeHandle | None, str, dict]:  # fmt: skip
    """Faces ``remove`` (0-based) taken out and every open loop of what is left (the hole they
    leave, and any face already missing) closed by a new face (``_loop_face``; ``smooth``: the
    midpoints of the loop edges along which the new face continues its neighbour tangentially);
    all faces sewn into one solid at twice the largest measured gap between a new face and its
    loop (at least 1e-6 mm, at most ``tol_mm``: a wider sewing tolerance may join edges that
    are only near each other). The dict: loops, planes, patches, gap_mm."""
    smooth = np.zeros((0, 3)) if smooth is None else np.asarray(smooth, float).reshape(-1, 3)
    info = {"loops": 0, "planes": 0, "patches": 0, "gap_mm": 0.0}
    drop = {int(k) for k in remove}
    with occ_guard("fill_loops"):
        fmap = _map(handle.shape, TopAbs_FACE)
        sew = BRepBuilderAPI_Sewing(1e-6)
        kept = []
        for i in range(1, fmap.Size() + 1):
            if i - 1 not in drop:
                kept.append(fmap.FindKey(i))
                sew.Add(fmap.FindKey(i))
        sew.Perform()
        shell = sew.SewedShape()
        bounds = ShapeAnalysis_FreeBounds(shell, float(tol_mm), False, False)
        wires = bounds.GetClosedWires()
        efm = _edge_faces(shell)
        new = []
        ex = TopExp_Explorer(wires, TopAbs_WIRE)
        while ex.More():
            info["loops"] += 1
            face, how = _loop_face(topods.Wire(ex.Current()), efm, tol_mm, smooth)
            if face is None:
                return None, f"loop {info['loops']}: {how}", info
            info["planes" if how == "plane" else "patches"] += 1
            info["gap_mm"] = max(info["gap_mm"], _patch_gap(face, topods.Wire(ex.Current())))
            new.append(face)
            ex.Next()
        if not new:
            return None, "no open loop to fill", info
        if info["gap_mm"] > tol_mm:
            return None, f"a new face leaves a gap of {info['gap_mm']:.3g} mm to its loop", info
        sew2 = BRepBuilderAPI_Sewing(min(float(tol_mm), max(1e-6, 2.0 * info["gap_mm"])))
        ex = TopExp_Explorer(shell, TopAbs_FACE)
        while ex.More():
            sew2.Add(ex.Current())
            ex.Next()
        for f in new:
            sew2.Add(f)
        sew2.Perform()
        solid = _solid_from_shell_shape(sew2.SewedShape())
    if solid is None:
        return None, "the filled faces do not close a shell", info
    out, why = finish(solid, handle, f"filled:{handle.origin}")
    return out, why, info


__all__ = ["canonical_surface", "drop_short_edges", "edge_gap", "face_departures", "fill_loops",
           "is_freeform",
           "recompute_edge_tolerances", "replace_face_surfaces"]  # fmt: skip
