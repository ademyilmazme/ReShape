"""Editing operators of the CAD repair workspace (``reshape.edit``, report 31). OpenCascade's
own operator wherever it has one:

- ``unify_same_domain``: ``ShapeUpgrade_UnifySameDomain`` (faces on one surface merged, edges
  on one curve joined), restricted to a selection by ``KeepShapes``: exact, no new geometry;
- ``rebuild_faces``: faces replaced by one face on a given surface (a refit), bounded by the
  selection's outer edges, which stay shared with the neighbours (``ShapeFix_Face`` adds their
  parameter curves and the seam of a closed surface; its ``ShapeBuild_ReShape`` context carries
  every edge it splits to the neighbouring faces);
- ``merge_edge_chains``: runs of edges each replaced by one B-spline curve (joined exactly
  when the run is tangent at its joints, else fitted within the tolerance:
  ``kernel.edit_chains``), its faces re-bounded (``ShapeFix_Shape``);
- ``sew_shape``: ``BRepBuilderAPI_Sewing`` then ``ShapeFix``; ``split_face_by_plane``:
  ``BRepAlgoAPI_Section`` and ``BRepFeat_SplitShape``; removing faces: ``feature_geom.defeature``
  (``BRepAlgoAPI_Defeaturing``).

Every operator returns ``(ShapeHandle, "")`` only for one valid closed solid per input body, else
``(None, reason)``; nothing is accepted on a weaker check than a run's result. A solid with a
closed B-spline face is normalised through STEP, as Mode 1 does (``build._as_step``).
"""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Section
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_Copy,
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_Sewing,
)
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepFeat import BRepFeat_SplitShape
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.GeomAbs import GeomAbs_C2
from OCC.Core.GeomAPI import GeomAPI_PointsToBSpline, GeomAPI_ProjectPointOnCurve
from OCC.Core.gp import gp_Dir, gp_Pln, gp_Pnt
from OCC.Core.ShapeAnalysis import ShapeAnalysis_FreeBounds
from OCC.Core.ShapeBuild import ShapeBuild_ReShape
from OCC.Core.ShapeFix import ShapeFix_Face, ShapeFix_Shape
from OCC.Core.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCC.Core.TColgp import TColgp_Array1OfPnt
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_FORWARD, TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import TopoDS_Face, topods
from OCC.Core.TopTools import TopTools_HSequenceOfShape, TopTools_MapOfShape

from .build import _as_step, _solid_from_shell_shape
from .buildface import _closed_bspline
from .checks import analyzer_report, closure_report
from .edit_chains import exact_chain_curve
from .guard import occ_guard
from .queries import volume
from .shapes import ShapeHandle
from .tessellate import tessellate

SEW_MM = 1e-4  # sewing of edges that are copies of one another (a rebuilt face's boundary)
CHAIN_POINTS = 24  # points per edge of a chain fitted as one curve (at least)


def _solids(shape) -> list:
    out, ex = [], TopExp_Explorer(shape, TopAbs_SOLID)
    while ex.More():
        out.append(ex.Current())
        ex.Next()
    return out


def _faces(shape) -> list:
    out, ex = [], TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        out.append(ex.Current())
        ex.Next()
    return out


def _sound(shape, n_solids: int) -> bool:
    if shape is None or shape.IsNull() or len(_solids(shape)) != n_solids:
        return False
    if not BRepCheck_Analyzer(shape).IsValid():
        return False
    return not closure_report(ShapeHandle.from_shape(shape, "check")).free_edges


def finish(shape, before: ShapeHandle, origin: str) -> tuple[ShapeHandle | None, str]:
    """The edited shape as a handle, when it is one valid closed solid per body of ``before``:
    as it is, after ``ShapeFix_Shape`` (face orientation), or sewn again (one body). A closed
    B-spline face is normalised through STEP (``build._as_step``)."""
    n = len(before.index.solids) or 1
    with occ_guard("edit_finish"):
        out = shape if _sound(shape, n) else None
        if out is None:
            fix = ShapeFix_Shape(shape)
            fix.Perform()
            out = fix.Shape() if _sound(fix.Shape(), n) else None
        if out is None and n == 1:
            sew = BRepBuilderAPI_Sewing(SEW_MM)
            for f in _faces(shape):
                sew.Add(f)
            sew.Perform()
            solid = _solid_from_shell_shape(sew.SewedShape())
            out = solid if _sound(solid, 1) else None
        if out is None:
            return None, "the edited faces do not close one valid solid"
        handle = ShapeHandle.from_shape(out, origin)
        if any(_closed_bspline(BRep_Tool.Surface(f)) for f in _faces(out)):
            stepped = _as_step(handle, origin)
            if analyzer_report(stepped).valid:
                handle = stepped
            elif not _volume_consistent(handle):
                return None, "the edited solid is not valid through STEP, nor consistent in memory"
    if not analyzer_report(handle).valid:
        return None, "the edited solid is not valid"
    return handle, ""


def _volume_consistent(handle: ShapeHandle, rel: float = 5e-3) -> bool:
    """The exact volume agrees with its tessellation's: the check ``build._as_step`` stands in for
    (a seam round a closed B-spline can make the in-memory volume wrong, report 31)."""
    fm = tessellate(handle, 0.01, 0.2)
    a, b, c = (fm.vertices[fm.triangles[:, k]] for k in range(3))
    mesh = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)
    exact = volume(handle)
    return abs(exact - mesh) <= rel * max(abs(mesh), 1e-12)


# -- exact merging -----------------------------------------------------------------------------


def unify_same_domain(handle: ShapeHandle, *, faces=None, edges=None, linear_mm: float = 1e-6,
                      angular_rad: float = 1e-6) -> tuple[ShapeHandle | None, str]:  # fmt: skip
    """``ShapeUpgrade_UnifySameDomain`` on ``handle``: faces lying on one surface merged across
    the edges between them, within ``linear_mm`` and ``angular_rad`` (exact by default). With
    ``faces`` (0-based) only edges between two selected faces may go; with ``edges`` only those
    edges. Vertices are kept but at the ends of removable edges (two edges on one curve meeting
    there are joined)."""
    idx = handle.index
    removable: set[int] = set()
    if faces is not None:
        sel = set(int(f) for f in faces)
        removable = {j for j, fs in enumerate(idx.edge_faces) if len(fs) == 2 and set(fs) <= sel}
    elif edges is not None:
        removable = {int(j) for j in edges}
    with occ_guard("unify_same_domain"):
        usd = ShapeUpgrade_UnifySameDomain(handle.shape, True, True, False)
        usd.SetLinearTolerance(float(linear_mm))
        usd.SetAngularTolerance(float(angular_rad))
        usd.AllowInternalEdges(False)
        if faces is not None or edges is not None:
            keep = TopTools_MapOfShape()
            free_v = set()
            for j in removable:
                e = idx.edge(idx.edges[j])
                free_v.add(idx._maps["V"].FindIndex(topexp.FirstVertex(e)))
                free_v.add(idx._maps["V"].FindIndex(topexp.LastVertex(e)))
            for j in range(len(idx.edges)):
                if j not in removable:
                    keep.Add(idx.edge(idx.edges[j]))
            for i in range(1, idx._maps["V"].Size() + 1):
                if i not in free_v:
                    keep.Add(idx._maps["V"].FindKey(i))
            usd.KeepShapes(keep)
        usd.Build()
        out = usd.Shape()
    return finish(out, handle, f"unify:{handle.origin}")


# -- faces rebuilt on a new surface --------------------------------------------------------------


def boundary_edges(handle: ShapeHandle, faces) -> list[int]:
    """Edges of the region ``faces`` that it shares with the rest (or that are free)."""
    sel = set(int(f) for f in faces)
    out = []
    for j, fs in enumerate(handle.index.edge_faces):
        inside = [f for f in fs if f in sel]
        if len(inside) == 1 and (len(fs) == 2 or not handle.index.flags[(j, inside[0])].seam):
            out.append(j)
    return out


def _forms(surface) -> list:
    """The surface, and for a B-spline periodic in u the same geometry as a closed, clamped
    one: ``ShapeFix_Face`` closes a tube's two loops with a seam on either, but on a periodic
    airfoil it can leave the face unorientable where the clamped form works (NASA HPT vane 2)."""
    out = [surface]
    bs = Geom_BSplineSurface.DownCast(surface) if surface.IsKind("Geom_BSplineSurface") else None
    if bs is not None and bs.IsUPeriodic():
        clamped = Geom_BSplineSurface.DownCast(bs.Copy())
        clamped.SetUNotPeriodic()
        out.append(clamped)
    return out


def rebuild_faces(handle: ShapeHandle, faces, surface, max_tol_mm: float
                  ) -> tuple[ShapeHandle | None, str]:  # fmt: skip
    """The region ``faces`` (0-based) replaced by one face on the OCC ``surface``, bounded by the
    region's outer edges (kept, shared with the neighbours). The caller checks that ``surface``
    lies within the tolerance of the region; ``max_tol_mm`` bounds the edge tolerances
    ``ShapeFix`` may set."""
    bnd = boundary_edges(handle, faces)
    if not bnd:
        return None, "the selection has no boundary (a whole closed body)"
    with occ_guard("rebuild_faces"):
        # on a copy (the same entity order): ShapeFix adds parameter curves to the boundary
        # edges and may raise their tolerances, and the input shares them
        work = ShapeHandle.from_shape(BRepBuilderAPI_Copy(handle.shape).Shape(), handle.origin)
        idx = work.index
        seq = TopTools_HSequenceOfShape()
        for j in bnd:
            seq.Append(idx.edge(idx.edges[j]))
        wires = ShapeAnalysis_FreeBounds.ConnectEdgesToWires(seq, 1e-6, True)
        loops = [topods.Wire(wires.Value(i)) for i in range(1, wires.Length() + 1)]
        if not all(BRep_Tool.IsClosed(w) for w in loops):
            return None, "the selection's boundary is not closed loops"
        new = ctx = None
        # a fitted surface comes with either normal: its loops then run the wrong way round it
        # (BadOrientationOfSubshape), so each form is tried with the loops reversed too
        for surf, flip in ((f, r) for f in _forms(surface) for r in (False, True)):
            bld, face = BRep_Builder(), TopoDS_Face()
            bld.MakeFace(face, surf, 1e-7)
            for w in loops:
                bld.Add(face, w.Reversed() if flip else w)
            ctx = ShapeBuild_ReShape()
            fix = ShapeFix_Face(face)
            fix.SetContext(ctx)
            fix.FixAddNaturalBoundMode = 0
            fix.SetPrecision(1e-6)
            fix.SetMaxTolerance(float(max_tol_mm))
            fix.Perform()
            if BRepCheck_Analyzer(fix.Face()).IsValid():
                new = fix.Face()
                break
        if new is None:
            return None, "the rebuilt face is not valid"
        old = [idx.face(idx.faces[int(k)]) for k in faces]
        ctx.Replace(old[0], new)
        for f in old[1:]:
            ctx.Remove(f)
        out = ctx.Apply(work.shape)
    return finish(out, handle, f"refit:{handle.origin}")


# -- edge chains -----------------------------------------------------------------------------------


def _chain_points(handle: ShapeHandle, chain: list[int], forward: list[bool]) -> np.ndarray:
    pts = []
    for j, fwd in zip(chain, forward, strict=True):
        c = BRepAdaptor_Curve(handle.index.edge(handle.index.edges[j]))
        t = np.linspace(c.FirstParameter(), c.LastParameter(), CHAIN_POINTS)
        q = np.array([c.Value(float(x)).Coord() for x in t])
        q = q if fwd else q[::-1]
        pts.append(q if not pts else q[1:])
    return np.concatenate(pts)


def _chain_curve(handle: ShapeHandle, chain, forward, tol_mm: float, ends=None):
    """One curve for the chain: its exact concatenation when its joints are tangent and it is
    not a faceted polyline (``kernel.edit_chains``), else one B-spline through its points within
    half of ``tol_mm`` (``GeomAPI_PointsToBSpline``), its end poles on ``ends`` (the chain's end
    vertices). Returns ``(curve or None, largest distance, route)``; ``None`` when no curve
    holds the chain within ``tol_mm``."""
    curve, dev = exact_chain_curve(handle, chain, forward, tol_mm, ends)
    if curve is not None:
        return curve, dev, "exact"
    P = _chain_points(handle, chain, forward)
    arr = TColgp_Array1OfPnt(1, len(P))
    for i, p in enumerate(P):
        arr.SetValue(i + 1, gp_Pnt(*map(float, p)))
    fit = GeomAPI_PointsToBSpline(arr, 3, 8, GeomAbs_C2, 0.5 * float(tol_mm))
    if not fit.IsDone():
        return None, float("inf"), "fit"
    curve = fit.Curve()
    if ends is not None:
        curve.SetPole(1, ends[0])
        curve.SetPole(curve.NbPoles(), ends[1])
    dev = 0.0
    for p in P:
        pr = GeomAPI_ProjectPointOnCurve(gp_Pnt(*map(float, p)), curve)
        dev = max(dev, pr.LowerDistance() if pr.NbPoints() else float("inf"))
    return (curve if dev <= tol_mm else None), dev, "fit"


def merge_edge_chains(handle: ShapeHandle, runs, tol_mm: float
                      ) -> tuple[ShapeHandle | None, str, dict]:  # fmt: skip
    """Each run of edges (``(edges, forward)``: 0-based, in order, each edge running along the
    run or not) replaced by one B-spline curve between its end vertices (``_chain_curve``:
    joined exactly, or fitted within the tolerance); all in one pass (``ShapeBuild_ReShape``),
    then the faces re-bounded (``ShapeFix_Shape`` adds the parameter curves). The dict: runs
    merged (``exact``: of them, joined exactly), runs whose points no curve holds, the largest
    distance of a merged run's points from its curve."""
    idx = handle.index
    info = {"merged": 0, "exact": 0, "not_fitted": 0, "deviation_mm": 0.0}
    with occ_guard("merge_edge_chains"):
        ctx = ShapeBuild_ReShape()
        for chain, forward in runs:
            e0 = idx.edge(idx.edges[chain[0]])
            e1 = idx.edge(idx.edges[chain[-1]])
            # vertices at the curves' own first and last parameters (``face_graph`` order)
            v0 = topexp.FirstVertex(e0, False) if forward[0] else topexp.LastVertex(e0, False)
            v1 = topexp.LastVertex(e1, False) if forward[-1] else topexp.FirstVertex(e1, False)
            ends = (BRep_Tool.Pnt(v0), BRep_Tool.Pnt(v1))
            curve, dev, route = _chain_curve(handle, chain, forward, tol_mm, ends)
            if curve is None:
                info["not_fitted"] += 1
                continue
            # the parameters given: on a closed run both vertices project to one parameter
            mk = BRepBuilderAPI_MakeEdge(curve, v0, v1, curve.FirstParameter(),
                                         curve.LastParameter())  # fmt: skip
            if not mk.IsDone():
                info["not_fitted"] += 1
                continue
            new = mk.Edge()
            # the key forward: the new edge then runs as the old one's curve, reversed if not
            ctx.Replace(e0.Oriented(TopAbs_FORWARD), new if forward[0] else new.Reversed())
            for j in chain[1:]:
                ctx.Remove(idx.edge(idx.edges[j]))
            info["merged"] += 1
            info["exact"] += route == "exact"
            info["deviation_mm"] = max(info["deviation_mm"], dev)
        if not info["merged"]:
            return None, "no run of edges is held by one curve within the tolerance", info
        out = ctx.Apply(handle.shape)
        fix = ShapeFix_Shape(out)
        fix.SetPrecision(1e-6)
        fix.SetMaxTolerance(float(tol_mm))
        fix.Perform()
        out = fix.Shape()
    h, why = finish(out, handle, f"edges:{handle.origin}")
    return h, why, info


# -- sewing and splitting ------------------------------------------------------------------------


def sew_shape(handle: ShapeHandle, tol_mm: float) -> tuple[ShapeHandle | None, str, dict]:
    """All faces sewn within ``tol_mm`` (``BRepBuilderAPI_Sewing``), a solid made of the shell
    and fixed (``ShapeFix``). The dict: free edges before and after, edges sewn."""
    before = len(closure_report(handle).free_edges)
    with occ_guard("sew_shape"):
        sew = BRepBuilderAPI_Sewing(float(tol_mm))
        for f in _faces(handle.shape):
            sew.Add(f)
        sew.Perform()
        info = {"free_edges_before": before, "edges_sewn": int(sew.NbContigousEdges()),
                "multiple_edges": int(sew.NbMultipleEdges())}  # fmt: skip
        solid = _solid_from_shell_shape(sew.SewedShape())
    if solid is None:
        return None, "sewing gave no closed shell", info
    out, why = finish(solid, handle, f"sewn:{handle.origin}")
    info["free_edges_after"] = None if out is None else len(closure_report(out).free_edges)
    return out, why, info


def split_face_by_plane(handle: ShapeHandle, face: int, point, normal
                        ) -> tuple[ShapeHandle | None, str]:  # fmt: skip
    """Face ``face`` split along its section with the plane through ``point`` with ``normal``
    (``BRepAlgoAPI_Section``, ``BRepFeat_SplitShape``); the neighbours keep their faces."""
    idx = handle.index
    f = idx.face(idx.faces[int(face)])
    with occ_guard("split_face"):
        pln = gp_Pln(gp_Pnt(*map(float, point)), gp_Dir(*map(float, normal)))
        sec = BRepAlgoAPI_Section(f, pln, False)
        sec.ComputePCurveOn1(True)
        sec.Approximation(True)
        sec.Build()
        if not sec.IsDone():
            return None, "the plane does not cut the face"
        split = BRepFeat_SplitShape(handle.shape)
        n = 0
        ex = TopExp_Explorer(sec.Shape(), TopAbs_EDGE)
        while ex.More():
            split.Add(topods.Edge(ex.Current()), f)
            n += 1
            ex.Next()
        if not n:
            return None, "the plane does not cut the face"
        split.Build()
        if not split.IsDone():
            return None, "the face could not be split"
        out = split.Shape()
    return finish(out, handle, f"split:{handle.origin}")


__all__ = [
    "boundary_edges",
    "finish",
    "merge_edge_chains",
    "rebuild_faces",
    "sew_shape",
    "split_face_by_plane",
    "unify_same_domain",
]
