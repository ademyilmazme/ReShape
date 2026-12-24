"""Points where separate corners of a shape touch, and the fillets that must not reach them.

Around an ordinary vertex the faces and edges alternate in one ring. Where two corners of a solid
touch at a point only (two pockets that meet corner to corner) there are two rings, though every
edge still has two faces and ``BRepCheck_Analyzer`` finds nothing wrong. OpenCascade's fillet
builder walks round the end vertices of its edges and does not come back from such a point: it ends
the process with an access violation, which no exception handler catches (found with the noisy
``cover_plate`` of the Mode 1 benchmark, report 36). So the rings are counted first.

A ring is the order of the edges round the vertex. The wires give it where every face comes to the
vertex once. A face that comes twice may be described by wires that touch there: the seam of a pipe
and the outline of a branch of the same radius. Read as two corners they make two rings, and a
sound T-joint was reported as pinched. There the edges are put in order by their directions
(``_sectors``). The fillet builder reads the wires, so its guard does as well.

It ends the same way at an edge without length. A Boolean leaves one where a plane touches a
cylinder and the two are parallel only to 1e-8 rad (ABC 2238: 1.2e-7 mm long, shorter than the
tolerance of its ends). ``SHORT_MM`` is the length below which no CAD system keeps an edge.

And it may end the same way where a contour goes on through a point at which its two faces are
tangent (ABC 2556, two equal roundings that cross: 0.1 degrees between their normals at the end of
the edge). A ball that rolls between two faces has no strip between its contacts there, so a fillet
can end at such a point (Fusion 109857) but not pass it: of sixteen that should, the builder gave
up on eleven, ended the process on two and called three done, with a vertex tolerance of 3.2 mm on
a fillet of radius 1.5. ``SMOOTH_DEG`` is the angle below which two faces count as tangent.

These are the reasons that are known. So the builder is also ``guard.announced``: a process that
ends on a fillet can be begun anew without it (``pipeline.history``).
"""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d
from OCC.Core.BRepTools import BRepTools_WireExplorer
from OCC.Core.GCPnts import GCPnts_AbscissaPoint
from OCC.Core.GeomLProp import GeomLProp_SLProps
from OCC.Core.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_REVERSED,
    TopAbs_VERTEX,
    TopAbs_WIRE,
)
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import (
    TopTools_IndexedDataMapOfShapeListOfShape,
    TopTools_IndexedMapOfShape,
)

from .guard import LOST, announced, occ_guard
from .shapes import ShapeHandle

SHORT_MM = 1e-5
SMOOTH_DEG = 0.5
LOOSE_MM = 1e-3  # a fillet may leave a vertex this loose, or as loose as it was
ALONG = 9  # points of an edge at which its two faces are compared


def _wire_corners(face, vertices):
    """``(vertex number, edge, next edge)`` along every wire of ``face``."""
    ex = TopExp_Explorer(face, TopAbs_WIRE)
    while ex.More():
        walk = BRepTools_WireExplorer(topods.Wire(ex.Current()), face)
        run = []
        while walk.More():
            run.append((vertices.FindIndex(walk.CurrentVertex()), walk.Current()))
            walk.Next()
        for k, (v, e) in enumerate(run):
            yield v, run[k - 1][1], e
        ex.Next()


def _from_vertex(edge, leaves: bool, step_mm: float) -> np.ndarray | None:
    """The chord of an oriented ``edge`` from its first (``leaves``) or its last vertex to the
    point about ``step_mm`` along it."""
    if BRep_Tool.Degenerated(edge):
        return None
    c = BRepAdaptor_Curve(edge)
    a, b = c.FirstParameter(), c.LastParameter()
    if (edge.Orientation() == TopAbs_REVERSED) == leaves:
        a, b = b, a
    speed = float(np.linalg.norm(c.DN(a, 1).Coord()))
    if speed <= 0.0:
        return None
    t = a + np.sign(b - a) * min(step_mm / speed, 0.25 * abs(b - a))
    return np.subtract(c.Value(float(t)).Coord(), c.Value(float(a)).Coord())


def _length(edge) -> float:
    return 0.0 if BRep_Tool.Degenerated(edge) else GCPnts_AbscissaPoint.Length(
        BRepAdaptor_Curve(edge))  # fmt: skip


def _sectors(face, corners: list) -> list:
    """``corners``, the pairs ``(edge, next edge)`` of one vertex that ``face`` comes to more than
    once, as the parts of the face round the vertex: with the outside of the shape above, the
    material lies to the left of an edge, so a part reaches from an edge that leaves the vertex
    counterclockwise to the next one that arrives. The pairs as given where that is not clear."""
    step = min(_length(e) for pair in corners for e in pair)
    if step <= SHORT_MM:
        return corners
    ends = []  # the edges as they leave the vertex: direction, does it leave or arrive, edge
    for before, after in corners:
        ends += [(_from_vertex(before, False, 0.01 * step), False, before),
                 (_from_vertex(after, True, 0.01 * step), True, after)]  # fmt: skip
    first = corners[0][1]
    normal = _normals(first, face)[-1 if first.Orientation() == TopAbs_REVERSED else 0]
    if any(d is None for d, _, _ in ends) or np.isnan(normal).any():
        return corners
    x = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
    y = np.cross(normal, x)
    angle = [round(float(np.arctan2(d @ y, d @ x)), 6) for d, _, _ in ends]
    ring = [ends[i] for i in sorted(range(len(ends)), key=lambda i: (angle[i], ends[i][1]))]
    if any(ring[i][1] == ring[i - 1][1] for i in range(len(ring))):
        return corners
    return [(ring[(i + 1) % len(ring)][2], e) for i, (_, leaves, e) in enumerate(ring) if leaves]


def pinched_vertices(shape, *, by_wires: bool = True) -> TopTools_IndexedMapOfShape:
    """The vertices of ``shape`` whose faces and edges form more than one ring, taken from the
    wires alone (what OpenCascade's own algorithms see) or as the edges really lie round them."""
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
        face, corners = topods.Face(ex.Current()), {}
        for v, a, b in _wire_corners(face, vertices):
            corners.setdefault(v, []).append((a, b))
        for v, pairs in corners.items():
            if len(pairs) > 1 and v and not by_wires:
                pairs = _sectors(face, pairs)
            for a, b in pairs:
                root[find((v, edges.FindIndex(a)))] = find((v, edges.FindIndex(b)))
        ex.Next()
    rings: dict[int, set] = {}
    for x in root:
        rings.setdefault(x[0], set()).add(find(x))
    out = TopTools_IndexedMapOfShape()
    for v, r in sorted(rings.items()):
        if v and len(r) > 1:
            out.Add(vertices.FindKey(v))
    return out


def pinched_ids(handle: ShapeHandle) -> tuple[str, ...]:
    """The ids of the pinched vertices of a shape: it is no 2-manifold there, whatever the count
    of faces per edge says."""
    idx = handle.index
    with occ_guard("pinched_vertices"):
        found = pinched_vertices(handle.shape, by_wires=False)
        at = [idx._maps["V"].FindIndex(found.FindKey(k)) for k in range(1, found.Size() + 1)]
    return tuple(idx.vertices[v - 1] for v in sorted(at) if v > 0)


def _normals(edge, face) -> np.ndarray:
    """Outward unit normals of ``face`` along ``edge``, nan where it has none."""
    c, surface = BRepAdaptor_Curve2d(edge, face), BRep_Tool.Surface(face)
    out = np.full((ALONG, 3), np.nan)
    for i, t in enumerate(np.linspace(c.FirstParameter(), c.LastParameter(), ALONG)):
        uv = c.Value(float(t))
        at = GeomLProp_SLProps(surface, uv.X(), uv.Y(), 1, 1e-9)
        if at.IsNormalDefined():
            out[i] = at.Normal().Coord()
    return -out if face.Orientation() == TopAbs_REVERSED else out


def _tangent_at(edge, faces) -> tuple[bool, bool, bool]:
    """Are the two faces of ``edge`` tangent at its first vertex, somewhere between its vertices,
    at its last one?"""
    if faces.Size() != 2:
        return False, False, False
    a, b = (_normals(edge, topods.Face(f)) for f in faces)
    # (the chord between the unit normals: exact also for small angles; nan compares as False)
    flat = np.linalg.norm(a - b, axis=1) < np.radians(SMOOTH_DEG)
    return bool(flat[0]), bool(flat[1:-1].any()), bool(flat[-1])


def fillet_ends_process(maker, shape) -> str:
    """Why OpenCascade could end the process on ``maker`` (``BRepFilletAPI_MakeFillet`` on
    ``shape``, not built yet), or ``""``. Asked of the whole contours: they go on along tangent
    edges."""
    bad, faces = pinched_vertices(shape), TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, faces)
    for c in range(1, maker.NbContours() + 1):
        ends, last = [maker.FirstVertex(c), maker.LastVertex(c)], maker.Closed(c)
        for k in range(1, maker.NbEdges(c) + 1):
            e = topods.Edge(maker.Edge(c, k))
            if GCPnts_AbscissaPoint.Length(BRepAdaptor_Curve(e)) <= SHORT_MM:
                return "it runs along an edge without length"
            corners = topexp.FirstVertex(e), topexp.LastVertex(e)
            if any(bad.Contains(v) for v in corners):
                return "it reaches a point where two corners touch"
            first, passed, second = _tangent_at(e, faces.FindFromKey(e))
            for flat, v in zip((first, second), corners, strict=True):
                passed |= flat and (last or not any(v.IsSame(x) for x in ends))
            if passed:
                return "it goes on through a point where its two faces are tangent"
    return ""


def _loosest(shape) -> float:
    """The largest tolerance of a vertex of ``shape``."""
    found = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_VERTEX, found)
    return max((BRep_Tool.Tolerance(topods.Vertex(found.FindKey(i)))
                for i in range(1, found.Size() + 1)), default=0.0)  # fmt: skip


def _name(maker) -> str:
    """The same for the same fillet in another process: its contours, where they begin, how long and
    how large they are."""
    parts = []
    for c in range(1, maker.NbContours() + 1):
        p = BRep_Tool.Pnt(maker.FirstVertex(c))
        size = (p.X(), p.Y(), p.Z(), maker.Length(c), maker.Radius(c))
        parts.append(f"{maker.NbEdges(c)} " + " ".join(f"{v:.8g}" for v in size))
    return "fillet " + "; ".join(parts)


def filleted(maker, shape) -> tuple[object | None, str]:
    """``shape`` with the fillets of ``maker``, or ``None`` and why there are none.

    The builder also calls done what it could not close: it puts one vertex between the ends that
    should meet and gives it their distance as tolerance, 0.4 mm on a fillet of radius 0.29 where
    two rounded corners run out (Fusion 109857). The shape is valid for the kernel and has a hole;
    a sound fillet leaves every tolerance as it was (measured: to 1e-4 mm)."""
    why = fillet_ends_process(maker, shape)
    if why:
        return None, why
    if not announced(_name(maker), maker.Build):
        return None, LOST
    if not maker.IsDone():
        return None, "the kernel cannot build it"
    out = maker.Shape()
    loose = _loosest(out)
    if loose > max(LOOSE_MM, _loosest(shape)):
        return None, f"its edges end up to {loose:.3g} mm apart"
    return out, ""


__all__ = ["fillet_ends_process", "filleted", "pinched_ids", "pinched_vertices"]
