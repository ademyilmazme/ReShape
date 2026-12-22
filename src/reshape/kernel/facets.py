"""Planar triangle faces on shared vertices and edges: the faceted solid, and the faceted
regions of a mixed solid.

``faceted_solid``: every triangle becomes a planar face, the shell becomes a solid, coplanar
faces are merged (``ShapeUpgrade_UnifySameDomain``). Valid for a closed, consistently oriented
2-manifold mesh; exact where the part is planar, faceted elsewhere.

``Facets``: the segments and vertices of a mixed solid's faceted regions, keyed by mesh vertex
(pair), so that a fitted face bordering a faceted region and the facets along that border
share the same edges (a polyline on the fitted face's side): nothing is sewn by tolerance.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeSolid,
    BRepBuilderAPI_MakeVertex,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.gp import gp_Pnt
from OCC.Core.ShapeFix import ShapeFix_Shape
from OCC.Core.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCC.Core.TopoDS import TopoDS_Shell, topods

from .guard import occ_guard
from .shapes import ShapeHandle


def _pnt(p) -> gp_Pnt:
    return gp_Pnt(float(p[0]), float(p[1]), float(p[2]))


class Facets:
    """Vertices (``pos``: where each mesh vertex is placed) and straight edges of facets."""

    def __init__(self, V: np.ndarray):
        self.V = V
        self.pos: dict[int, np.ndarray] = {}
        self.vtx: dict[int, Any] = {}
        self.edges: dict[tuple[int, int], Any] = {}

    def vertex(self, v: int, p: np.ndarray | None = None, shape: Any = None):
        """The vertex of mesh vertex ``v`` (first placement wins: at ``p``, else the mesh)."""
        if v not in self.vtx:
            q = self.V[v] if p is None else np.asarray(p, float)
            self.pos[v] = q
            self.vtx[v] = (shape if shape is not None
                           else BRepBuilderAPI_MakeVertex(_pnt(q)).Vertex())  # fmt: skip
        return self.vtx[v]

    def edge(self, a: int, b: int):
        k = (min(a, b), max(a, b))
        if k not in self.edges:
            v0, v1 = self.vertex(k[0]), self.vertex(k[1])
            if k[0] == k[1] or np.linalg.norm(self.pos[k[0]] - self.pos[k[1]]) < 1e-9:
                raise ValueError(f"degenerate facet edge {k}")
            mk = BRepBuilderAPI_MakeEdge(v0, v1)
            if not mk.IsDone():  # ends moved to one point (OpenCascade's 1e-7 mm)
                raise ValueError(f"degenerate facet edge {k}")
            self.edges[k] = mk.Edge()
        e = self.edges[k]
        return e if a < b else e.Reversed()

    def polyline(self, chain: list[int]) -> list:
        """The segments along ``chain`` (mesh vertices, in order; a vertex repeated in a row, as
        a loop's closing vertex, makes no segment)."""
        return [self.edge(int(a), int(b)) for a, b in zip(chain[:-1], chain[1:], strict=True)
                if a != b]  # fmt: skip

    def face(self, a: int, b: int, c: int):
        """The planar face of triangle (a, b, c), or None if it is degenerate."""
        p = np.array([self.pos.get(v, self.V[v]) for v in (a, b, c)])
        if len({a, b, c}) < 3 or np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) < 1e-12:
            return None
        mw = BRepBuilderAPI_MakeWire()
        for x, y in ((a, b), (b, c), (c, a)):
            mw.Add(topods.Edge(self.edge(int(x), int(y))))
        if not mw.IsDone():
            return None
        mf = BRepBuilderAPI_MakeFace(mw.Wire(), True)
        return mf.Face() if mf.IsDone() else None


def faceted_solid(V: np.ndarray, T: np.ndarray, origin: str = "faceted") -> ShapeHandle:
    """A solid of planar triangle faces on shared vertices/edges, coplanar faces merged."""
    with occ_guard("faceted_solid"):
        fc = Facets(V)
        shell = TopoDS_Shell()
        bld = BRep_Builder()
        bld.MakeShell(shell)
        for a, b, c in T:
            f = fc.face(int(a), int(b), int(c))
            if f is not None:  # a degenerate triangle has no face
                bld.Add(shell, f)
        mk = BRepBuilderAPI_MakeSolid(shell)
        solid = mk.Solid()
        uni = ShapeUpgrade_UnifySameDomain(solid, True, True, False)
        uni.Build()
        fix = ShapeFix_Shape(uni.Shape())
        fix.Perform()
        return ShapeHandle.from_shape(fix.Shape(), origin)
