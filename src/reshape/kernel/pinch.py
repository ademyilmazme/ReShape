"""Points where separate corners of a shape touch, and the fillets that must not reach them.

Around an ordinary vertex the faces and edges alternate in one ring. Where two corners of a solid
touch at a point only (two pockets that meet corner to corner) there are two rings, though every
edge still has two faces and ``BRepCheck_Analyzer`` finds nothing wrong. OpenCascade's fillet
builder walks round the end vertices of its edges and does not come back from such a point: it ends
the process with an access violation, which no exception handler catches (found with the noisy
``cover_plate`` of the Mode 1 benchmark, report 36). So the rings are counted first.

It ends the same way at an edge without length. A Boolean leaves one where a plane touches a
cylinder and the two are parallel only to 1e-8 rad (ABC 2238: 1.2e-7 mm long, shorter than the
tolerance of its ends). ``SHORT_MM`` is the length below which no CAD system keeps an edge.
"""

from __future__ import annotations

from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepTools import BRepTools_WireExplorer
from OCC.Core.GCPnts import GCPnts_AbscissaPoint
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX, TopAbs_WIRE
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

SHORT_MM = 1e-5


def _wire_corners(face, edges, vertices):
    """``(vertex, edge, next edge)`` numbers along every wire of ``face``."""
    ex = TopExp_Explorer(face, TopAbs_WIRE)
    while ex.More():
        walk = BRepTools_WireExplorer(topods.Wire(ex.Current()), face)
        run = []
        while walk.More():
            run.append((vertices.FindIndex(walk.CurrentVertex()), edges.FindIndex(walk.Current())))
            walk.Next()
        for k, (v, e) in enumerate(run):
            yield v, run[k - 1][1], e
        ex.Next()


def pinched_vertices(shape) -> TopTools_IndexedMapOfShape:
    """The vertices of ``shape`` whose faces and edges form more than one ring."""
    edges, vertices = TopTools_IndexedMapOfShape(), TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_EDGE, edges)
    topexp.MapShapes(shape, TopAbs_VERTEX, vertices)
    root: dict[tuple[int, int], tuple[int, int]] = {}  # (vertex, edge) -> its ring

    def find(x):
        root.setdefault(x, x)
        while root[x] != x:
            x = root[x]
        return x

    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        for v, a, b in _wire_corners(topods.Face(ex.Current()), edges, vertices):
            root[find((v, a))] = find((v, b))
        ex.Next()
    rings: dict[int, set] = {}
    for x in root:
        rings.setdefault(x[0], set()).add(find(x))
    out = TopTools_IndexedMapOfShape()
    for v, r in sorted(rings.items()):
        if v and len(r) > 1:
            out.Add(vertices.FindKey(v))
    return out


def fillet_ends_process(maker, shape) -> bool:
    """Does a fillet of ``maker`` (``BRepFilletAPI_MakeFillet`` on ``shape``, not built yet) run
    along an edge without length, or end or pass at a pinched vertex? Asked of the whole
    contours: they go on along tangent edges."""
    bad = pinched_vertices(shape)
    for c in range(1, maker.NbContours() + 1):
        for k in range(1, maker.NbEdges(c) + 1):
            e = topods.Edge(maker.Edge(c, k))
            if GCPnts_AbscissaPoint.Length(BRepAdaptor_Curve(e)) <= SHORT_MM:
                return True
            if bad.Contains(topexp.FirstVertex(e)) or bad.Contains(topexp.LastVertex(e)):
                return True
    return False


__all__ = ["fillet_ends_process", "pinched_vertices"]
