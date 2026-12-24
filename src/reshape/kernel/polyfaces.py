"""Planar faces bounded by straight edges, with their exact triangulation (report 35, item 2).

A planar face whose edges are all lines is a polygon (holes allowed). Its mesh tiles it
exactly up to rounding: every node is a vertex, a point on a straight edge or a point of the
plane, and every triangle lies in the plane. ``validation.planar_si`` decides pairs of such
faces from these triangles instead of sampling them (Mode 1's faceted and mixed solids).

Nodes are identified through the topology, never by coordinates: the nodes of an edge are the
edge's polygon on each face's triangulation (the same discretisation on both faces), its end
nodes are the edge's vertices, the other nodes belong to one face. Two triangles of different
faces therefore share a node exactly when they meet at a vertex or a point of a shared edge.
Vertices joined by an edge that is no more than a point are one node (``checks.corners``); how far
they may lie apart counts as a tolerance of their faces.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.GeomAbs import GeomAbs_Line, GeomAbs_Plane
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_REVERSED, TopAbs_VERTEX
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import topods

from .checks import POINT_MM, corners
from .guard import check_done, occ_guard
from .queries import bounding_box
from .shapes import ShapeHandle


@dataclass(frozen=True, slots=True)
class PolygonFaces:
    """Exact triangles of the polygonal faces of a shape."""

    points: np.ndarray  # (m, 3) nodes, one row per topological node
    tris: np.ndarray  # (t, 3) node ids, counter-clockwise seen from outside the solid
    face: np.ndarray  # (t,) face index of each triangle
    polygonal: np.ndarray  # (n_faces,) bool: planar, every edge a line, triangulated
    tol: np.ndarray  # (n_faces,) largest tolerance of the face, its edges and its vertices


def _subshapes(shape, kind) -> list:
    out, ex = [], TopExp_Explorer(shape, kind)
    while ex.More():
        out.append(ex.Current())
        ex.Next()
    return out


def _is_polygon(face) -> bool:
    if BRepAdaptor_Surface(face, True).GetType() != GeomAbs_Plane:
        return False
    return all(BRepAdaptor_Curve(topods.Edge(e)).GetType() == GeomAbs_Line
               for e in _subshapes(face, TopAbs_EDGE))  # fmt: skip


def polygon_faces(handle: ShapeHandle) -> PolygonFaces:
    """The polygonal faces of ``handle`` (others: ``polygonal`` False, no triangles)."""
    idx = handle.index
    n = len(idx.faces)
    with occ_guard("polygon_faces"):
        cp = BRepBuilderAPI_Copy(handle.shape, True, False)
        check_done(cp, "polygon_faces")
        h = ShapeHandle.from_shape(cp.Shape(), "polygon_faces", prefix=idx.prefix)
        hidx = h.index
        faces = [hidx.face(f) for f in hidx.faces]
        poly = np.array([_is_polygon(f) for f in faces], bool)
        of = corners(h).of
        many = np.bincount(of, minlength=len(of))[of] > 1  # vertices of a corner with several
        tol = np.zeros(n)
        for k, f in enumerate(faces):
            t = BRep_Tool.Tolerance(f)
            t = max([t] + [BRep_Tool.Tolerance(topods.Edge(e)) for e in _subshapes(f, TopAbs_EDGE)])
            tol[k] = max([t] + [BRep_Tool.Tolerance(topods.Vertex(v))
                                for v in _subshapes(f, TopAbs_VERTEX)])  # fmt: skip
            tol[k] += POINT_MM * bool(many[list(hidx.vertices_of(f))].any())
        if poly.any():  # straight edges and planes: any deflection gives the exact tiling
            BRepMesh_IncrementalMesh(h.shape, float(bounding_box(h).diagonal), False, 0.5, False)
        key_of: dict = {}
        pts: list = []

        def node(key, p) -> int:
            if key not in key_of:
                key_of[key] = len(pts)
                pts.append(p)
            return key_of[key]

        tris, owner = [], []
        for k in np.flatnonzero(poly):
            f = faces[k]
            loc = TopLoc_Location()
            tri = BRep_Tool.Triangulation(f, loc)
            if tri is None or tri.NbTriangles() == 0:
                poly[k] = False
                continue
            trsf = loc.Transformation()
            xyz = [tri.Node(i).Transformed(trsf).Coord() for i in range(1, tri.NbNodes() + 1)]
            ids: list = [None] * len(xyz)
            for e in _subshapes(f, TopAbs_EDGE):
                ed = topods.Edge(e)
                pol = BRep_Tool.PolygonOnTriangulation(ed, tri, loc)
                if pol is None:
                    ids = []
                    break
                eid = hidx.id_of(ed)
                ends = [np.array(BRep_Tool.Pnt(v).Coord())
                        for v in (topexp.FirstVertex(ed), topexp.LastVertex(ed))]  # fmt: skip
                vids = [int(of[hidx.vertices_of(v)[0]])
                        for v in (topexp.FirstVertex(ed), topexp.LastVertex(ed))]  # fmt: skip
                m = pol.NbNodes()
                for j in range(1, m + 1):
                    i = pol.Node(j) - 1
                    if j in (1, m):  # an end node is the edge vertex it lies on
                        d = [np.linalg.norm(np.array(xyz[i]) - q) for q in ends]
                        ids[i] = ("v", vids[int(np.argmin(d))])
                    else:
                        ids[i] = ("e", eid, j)
            if not ids:
                poly[k] = False
                continue
            gid = [node(ids[i] if ids[i] is not None else ("f", int(k), i), xyz[i])
                   for i in range(len(xyz))]  # fmt: skip
            rev = faces[k].Orientation() == TopAbs_REVERSED
            for i in range(1, tri.NbTriangles() + 1):
                a, b, c = tri.Triangle(i).Get()
                t3 = (gid[a - 1], gid[c - 1], gid[b - 1]) if rev else (gid[a - 1], gid[b - 1],
                                                                        gid[c - 1])  # fmt: skip
                if len(set(t3)) == 3:
                    tris.append(t3)
                    owner.append(int(k))
        poly &= np.isin(np.arange(n), owner)  # not a face that is no more than a line
    return PolygonFaces(np.array(pts, float).reshape(-1, 3),
                        np.array(tris, np.int64).reshape(-1, 3), np.array(owner, np.int64), poly,
                        tol)  # fmt: skip


__all__ = ["PolygonFaces", "polygon_faces"]
