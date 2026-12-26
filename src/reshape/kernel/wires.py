"""Wires of edges that share their vertices.

``BRepBuilderAPI_MakeWire`` joins the next edge to a wire at a common vertex, and also at any
vertex of it that lies within a vertex tolerance: that vertex it moves, and the edge it copies.
On the border of a fine mesh this destroys the border. Its edges are 0.005 mm long, and where a
surface stands 0.05 mm off, its vertices have that distance as their tolerance: neighbouring
corners became one point, and the facets beside them had no edges (report 42)."""

from __future__ import annotations

from OCC.Core.BRep import BRep_Builder
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import TopoDS_Wire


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


__all__ = ["closed_wire"]
