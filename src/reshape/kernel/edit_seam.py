"""Two sides of a selection rebuilt as two faces that share new seam edges (``edit.parts``,
``edit.seamfit``; report 33 item 28). Each side's faces are replaced by one face on its
surface, bounded by the side's outer edges that are not seam edges (kept, shared with the
unselected neighbours) and by one new edge per seam path: a B-spline curve between the path's
corner vertices, the same edge in both faces. ``ShapeFix_Face`` adds the parameter curves;
each attempt has its own context, and the accepted ones are applied in turn (to the second
side's edges before it is built, and to the whole solid at the end), so an edge one fix
splits is split in every face that holds it and a refused attempt leaves nothing behind."""

from __future__ import annotations

from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy, BRepBuilderAPI_MakeEdge
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.ShapeAnalysis import ShapeAnalysis_FreeBounds
from OCC.Core.ShapeBuild import ShapeBuild_ReShape
from OCC.Core.ShapeFix import ShapeFix_Face
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Face, topods
from OCC.Core.TopTools import TopTools_HSequenceOfShape

from .edit_chains import bspline_curve
from .edit_ops import _forms, boundary_edges, finish
from .guard import occ_guard
from .shapes import ShapeHandle


def _wire_loops(edges) -> list | None:
    seq = TopTools_HSequenceOfShape()
    for e in edges:
        seq.Append(e)
    wires = ShapeAnalysis_FreeBounds.ConnectEdgesToWires(seq, 1e-6, True)
    loops = [topods.Wire(wires.Value(i)) for i in range(1, wires.Length() + 1)]
    return loops if loops and all(BRep_Tool.IsClosed(w) for w in loops) else None


def _face_on(surface, loops, max_tol_mm: float):
    """A valid face on ``surface`` bounded by ``loops`` (either form of the surface, the loops
    either way round) and the context of its fix, or ``(None, None)``."""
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
            return fix.Face(), ctx
    return None, None


def _applied(ctxs, edges) -> list:
    """The edges as the contexts ``ctxs`` left them (an edge split by one: its pieces)."""
    for ctx in ctxs:
        out = []
        for e in edges:
            ex = TopExp_Explorer(ctx.Apply(e), TopAbs_EDGE)
            while ex.More():
                out.append(topods.Edge(ex.Current()))
                ex.Next()
        edges = out
    return edges


def rebuild_sides(handle: ShapeHandle, parts, surfaces, seams, max_tol_mm: float
                  ) -> tuple[ShapeHandle | None, str]:  # fmt: skip
    """The faces of ``parts`` (two lists of 0-based faces) replaced by one face each on the OCC
    ``surfaces``; ``seams``: per seam path ``(poles, knots, degree, start, end)``, the curve and
    its corner vertices (0-based, ``TopologyIndex`` order), replacing every edge between the
    two parts. ``max_tol_mm`` bounds the edge tolerances ``ShapeFix`` may set."""
    sets = [set(int(k) for k in p) for p in parts]
    with occ_guard("rebuild_sides"):
        work = ShapeHandle.from_shape(BRepBuilderAPI_Copy(handle.shape).Shape(), handle.origin)
        idx = work.index
        vmap = idx._maps["V"]
        new_edges = []
        for poles, knots, degree, v0, v1 in seams:
            curve = bspline_curve(poles, knots, degree)
            a, b = (
                topods.Vertex(vmap.FindKey(int(v0) + 1)),
                topods.Vertex(vmap.FindKey(int(v1) + 1)),
            )
            mk = BRepBuilderAPI_MakeEdge(curve, a, b, curve.FirstParameter(),
                                         curve.LastParameter())  # fmt: skip
            if not mk.IsDone():
                return None, "a seam curve does not end at its corner vertices"
            new_edges.append(mk.Edge())
        seam = {j for j, fs in enumerate(idx.edge_faces) if len(fs) == 2
                and ((fs[0] in sets[0] and fs[1] in sets[1])
                     or (fs[0] in sets[1] and fs[1] in sets[0]))}  # fmt: skip
        made, ctxs = [], []
        for part, surface in zip(parts, surfaces, strict=True):
            kept = [idx.edge(idx.edges[j]) for j in boundary_edges(work, part) if j not in seam]
            loops = _wire_loops(_applied(ctxs, [*kept, *new_edges]))
            if loops is None:
                return None, "a side's boundary with the seam curves is not closed loops"
            face, ctx = _face_on(surface, loops, max_tol_mm)
            if face is None:
                return None, "a rebuilt side is not a valid face"
            made.append(face)
            ctxs.append(ctx)
        swap = ShapeBuild_ReShape()
        for part, face in zip(parts, made, strict=True):
            old = [idx.face(idx.faces[int(k)]) for k in part]
            swap.Replace(old[0], face)
            for f in old[1:]:
                swap.Remove(f)
        out = swap.Apply(work.shape)
        for ctx in ctxs:  # the neighbours' copies of the edges the fixes replaced
            out = ctx.Apply(out)
    return finish(out, handle, f"sides:{handle.origin}")


__all__ = ["rebuild_sides"]
