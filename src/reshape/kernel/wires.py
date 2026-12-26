"""Wires of edges that share their vertices, and faces that share the edges of their wires.

``BRepBuilderAPI_MakeWire`` joins the next edge to a wire at a common vertex, and also at any
vertex of it that lies within a vertex tolerance: that vertex it moves, and the edge it copies.
On the border of a fine mesh this destroys the border. Its edges are 0.005 mm long, and where a
surface stands 0.05 mm off, its vertices have that distance as their tolerance: neighbouring
corners became one point, and the facets beside them had no edges (report 42).

``ShapeFix_Face`` copies all edges of a face that it gives a seam, a wall that closes round itself.
Its neighbours keep the edges themselves, sewing has to join each pair, and there the kernel makes
the trimming curve anew: 544 of the 1964 on the freeform faces of a cooled blade. On edges 0.04 mm
off their wall some of these curves had a loop, the border of the wall crossed itself, and its
triangulation took more than 15 minutes instead of 6 seconds."""

from __future__ import annotations

from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepTools import BRepTools_ReShape
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FORWARD
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Edge, TopoDS_Face, TopoDS_Shape, TopoDS_Wire, topods

SAME_MM = 1e-7  # the middle of a copy is that of its edge


def closed_wire(edges: list) -> TopoDS_Wire | None:
    """The closed wire of ``edges``, in order and each as it is oriented. ``None`` when one does not
    begin at the very vertex where the one before it ends (the first: where the last ends)."""
    first = [topexp.FirstVertex(e, True) for e in edges]
    last = [topexp.LastVertex(e, True) for e in edges]
    if not edges or not all(a.IsSame(b) for a, b in zip(first[1:] + first[:1], last, strict=True)):
        return None
    wire, build = TopoDS_Wire(), BRep_Builder()
    build.MakeWire(wire)
    for e in edges:
        build.Add(wire, e)
    wire.Closed(True)
    return wire


def on_own_edges(face: TopoDS_Face, wires: list) -> TopoDS_Face:
    """``face`` with the edges of the ``wires`` it was made on, where it has copies of them. They
    get the trimming curves of the copies, which run in the turn of the surface that the seam needs.
    (An edge that was cut has no copy: sewing joins its parts.)"""
    own: dict[int, list[TopoDS_Edge]] = {}
    for wire in wires:
        for e in _edges(wire):
            own.setdefault(hash(topexp.FirstVertex(e)), []).append(e)
    change, surface = BRepTools_ReShape(), BRep_Tool.Surface(face)
    build, at = BRep_Builder(), TopLoc_Location()
    for e in _edges(face):
        if BRep_Tool.Degenerated(e) or BRep_Tool.IsClosed(e, face):
            continue
        for o in own.get(hash(topexp.FirstVertex(e)), ()):
            if o.IsSame(e):
                break
            if _is_copy(e, o):
                trim = BRep_Tool.CurveOnSurface(e, face)[0]
                build.UpdateEdge(o, trim, surface, at, max(map(BRep_Tool.Tolerance, (e, o))))
                change.Replace(e, o)
                break
    return topods.Face(change.Apply(face))


def _is_copy(e: TopoDS_Edge, o: TopoDS_Edge) -> bool:
    if not (topexp.FirstVertex(e).IsSame(topexp.FirstVertex(o))
            and topexp.LastVertex(e).IsSame(topexp.LastVertex(o))):  # fmt: skip
        return False
    a, b = (BRepAdaptor_Curve(x) for x in (e, o))
    p, q = (c.Value(0.5 * (c.FirstParameter() + c.LastParameter())) for c in (a, b))
    return p.Distance(q) <= SAME_MM


def _edges(shape: TopoDS_Shape) -> list[TopoDS_Edge]:
    """The edges of a shape, all in the direction of their curves."""
    out, ex = [], TopExp_Explorer(shape, TopAbs_EDGE)
    while ex.More():
        out.append(topods.Edge(ex.Current().Oriented(TopAbs_FORWARD)))
        ex.Next()
    return out


__all__ = ["closed_wire", "on_own_edges"]
