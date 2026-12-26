"""Planar triangle faces on shared vertices and edges: the faceted solid, and the faceted
regions of a mixed solid.

``faceted_solid``: every triangle becomes a planar face, the shell becomes a solid, coplanar
faces are merged (``ShapeUpgrade_UnifySameDomain``). Valid for a closed, consistently oriented
2-manifold mesh; exact where the part is planar, faceted elsewhere.

``Facets``: the segments and vertices of a mixed solid's faceted regions, keyed by mesh vertex
(pair), so that a fitted face bordering a faceted region and the facets along that border
share the same edges (a polyline on the fitted face's side): nothing is sewn by tolerance. Along
a curved face the polyline gets points on the face between the mesh vertices (``bend``), and the
facets beside it become fans over them (``faces``). A triangle without area has no face; the facets
on its two sides are joined along its line all the same (``flatten``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeSolid,
    BRepBuilderAPI_MakeVertex,
)
from OCC.Core.gp import gp_Dir, gp_Pln, gp_Pnt
from OCC.Core.ShapeFix import ShapeFix_Shape
from OCC.Core.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCC.Core.TopoDS import TopoDS_Shell, topods

from .guard import occ_guard
from .shapes import ShapeHandle
from .wires import closed_wire

MOST_FACETS = 200_000  # flat faces of a solid: 0.7 ms and 8 KB each to build, more to check
MAX_BEND = 16  # pieces of one mesh edge along a fitted face
FLAT_MM = 1e-7  # a triangle no higher than this has no area for the kernel (its own confusion)


def _pnt(p) -> gp_Pnt:
    return gp_Pnt(float(p[0]), float(p[1]), float(p[2]))


class Facets:
    """Vertices (``pos``: where each mesh vertex is placed) and straight edges of facets."""

    def __init__(self, V: np.ndarray):
        self.V = V
        self.pos: dict[int, np.ndarray] = {}
        self.vtx: dict[int, Any] = {}
        self.edges: dict[tuple[int, int], Any] = {}
        self.inner: dict[tuple[int, int], list[int]] = {}  # points placed on an edge, in order
        self.same: dict[int, int] = {}  # vertices that are one point: the one that stands for it
        self.flat: set[frozenset[int]] = set()  # the triangles without area
        self._next = len(V)

    def flatten(self, T: np.ndarray) -> None:
        """Join the facets on the two sides of the triangles of ``T`` that have no area. Such a
        triangle (a, c, b) with c on ab is no face, and without it the facet across ab shares no
        edge with those across ac and cb: the shell is open. So the edges of a patch of such
        triangles, all on one line, are divided at the patch's vertices between their ends."""
        T = np.asarray(T, np.int64)
        t = self.V[T]
        e = np.roll(t, -1, axis=1) - t
        long = np.linalg.norm(e, axis=2)
        area2 = np.linalg.norm(np.cross(e[:, 0], e[:, 1]), axis=1)
        flat = area2 <= FLAT_MM * long.max(axis=1)
        for i, k in np.argwhere(flat[:, None] & (long <= FLAT_MM)).tolist():  # ends that are one
            a, b = (self._id(int(T[i, j])) for j in (k, (k + 1) % 3))
            if a != b:
                self.same[max(a, b)] = min(a, b)
        tris = [tri for tri in (tuple(self._id(v) for v in x) for x in T[flat].tolist())
                if len(set(tri)) == 3]  # fmt: skip
        self.flat |= {frozenset(tri) for tri in tris}
        of: dict[tuple[int, int], list[int]] = {}
        for i, (a, b, c) in enumerate(tris):
            for x, y in ((a, b), (b, c), (c, a)):
                of.setdefault((min(x, y), max(x, y)), []).append(i)
        beside: dict[int, set[int]] = {i: set() for i in range(len(tris))}
        for ids in of.values():
            for i in ids:
                beside[i].update(ids)
        left = set(beside)
        while left:
            patch, todo = set(), [min(left)]
            while todo:
                i = todo.pop()
                if i not in patch:
                    patch.add(i)
                    todo += beside[i] - patch
            left -= patch
            ids = np.array(sorted({v for i in patch for v in tris[i]}))
            X = self.V[ids] - self.V[ids].mean(axis=0)
            s = X @ np.linalg.svd(X, full_matrices=False)[2][0]
            order = ids[np.argsort(s, kind="stable")].tolist()
            for (a, b), at in of.items():
                if patch.isdisjoint(at):
                    continue
                i, j = order.index(a), order.index(b)
                self.inner[a, b] = order[i + 1 : j] if i < j else order[j + 1 : i][::-1]

    def _id(self, v: int) -> int:
        while v in self.same:
            v = self.same[v]
        return v

    def vertex(self, v: int, p: np.ndarray | None = None, shape: Any = None):
        """The vertex of mesh vertex ``v`` (first placement wins: at ``p``, else the mesh)."""
        if v not in self.vtx:
            q = self.V[v] if p is None else np.asarray(p, float)
            self.pos[v] = q
            self.vtx[v] = (shape if shape is not None
                           else BRepBuilderAPI_MakeVertex(_pnt(q)).Vertex())  # fmt: skip
        return self.vtx[v]

    def _at(self, v: int) -> np.ndarray:
        return self.pos[v] if v in self.pos else self.V[v]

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

    def bend(self, a: int, b: int, project: Callable, off_mm: float) -> None:
        """Place points on mesh edge ``(a, b)``, on the surface of the fitted face beside it
        (``project``: a point's foot), so that the polyline stays within ``off_mm`` of it. The
        straight edge itself lies off a curved face by the chord error of the mesh, 0.37 mm on a
        Fusion part: a gap that only a large edge tolerance hides (report 39)."""
        k = (min(a, b), max(a, b))
        if k in self.inner or a == b:
            return
        p, q = self._at(k[0]), self._at(k[1])
        mid = 0.5 * (p + q)
        off = float(np.linalg.norm(project(mid) - mid))
        n = min(int(np.ceil(np.sqrt(off / off_mm))), MAX_BEND) if off < 0.5 * np.linalg.norm(
            q - p) else 1  # fmt: skip
        ids = []
        for t in np.arange(1, n) / max(n, 1):
            v, self._next = self._next, self._next + 1
            self.vertex(v, project(p + t * (q - p)))
            ids.append(v)
        self.inner[k] = ids

    def _along(self, a: int, b: int) -> list[int]:
        """``a``, the points placed on edge ``(a, b)``, ``b``."""
        a, b = self._id(a), self._id(b)
        ids = self.inner.get((min(a, b), max(a, b)), [])
        return [a, *(ids if a < b else ids[::-1]), b]

    def polyline(self, chain: list[int]) -> list:
        """The segments along ``chain`` (mesh vertices, in order; a vertex repeated in a row, as
        a loop's closing vertex, makes no segment)."""
        out = []
        for a, b in zip(chain[:-1], chain[1:], strict=True):
            if self._id(int(a)) != self._id(int(b)):
                run = self._along(int(a), int(b))
                out += [self.edge(x, y) for x, y in zip(run[:-1], run[1:], strict=True)]
        return out

    def faces(self, a: int, b: int, c: int) -> list:
        """The planar faces of triangle (a, b, c): itself, or a fan over the points placed on its
        edges (from the corner opposite the one edge that has some, else from its middle);
        without degenerate ones."""
        a, b, c = (self._id(v) for v in (a, b, c))
        if len({a, b, c}) < 3 or frozenset((a, b, c)) in self.flat:
            return []
        ring = [*self._along(a, b)[:-1], *self._along(b, c)[:-1], *self._along(c, a)[:-1]]
        if len(ring) == 3:
            return [f for f in (self.face(a, b, c),) if f is not None]
        bent = [(x, y, z) for x, y, z in ((a, b, c), (b, c, a), (c, a, b))
                if len(self._along(x, y)) > 2]  # fmt: skip
        if len(bent) == 1:
            x, y, tip = bent[0]
            run = self._along(x, y)
        else:
            tip, self._next = self._next, self._next + 1
            self.vertex(tip, np.mean([self._at(v) for v in (a, b, c)], axis=0))
            run = [*ring, ring[0]]
        fan = [self.face(p, q, tip) for p, q in zip(run[:-1], run[1:], strict=True)]
        return [f for f in fan if f is not None]

    def face(self, a: int, b: int, c: int):
        """The planar face of triangle (a, b, c), or None if it is degenerate."""
        p = np.array([self._at(v) for v in (a, b, c)])
        n = np.cross(p[1] - p[0], p[2] - p[0])
        if len({a, b, c}) < 3 or np.linalg.norm(n) < 1e-12:
            return None
        wire = closed_wire([topods.Edge(self.edge(int(x), int(y)))
                            for x, y in ((a, b), (b, c), (c, a))])  # fmt: skip
        if wire is None:
            return None
        mf = BRepBuilderAPI_MakeFace(gp_Pln(_pnt(p[0]), gp_Dir(*n.tolist())), wire, False)
        return mf.Face() if mf.IsDone() else None


def faceted_solid(V: np.ndarray, T: np.ndarray, origin: str = "faceted") -> ShapeHandle:
    """A solid of planar triangle faces on shared vertices/edges, coplanar faces merged."""
    with occ_guard("faceted_solid"):
        fc = Facets(np.asarray(V, float))
        fc.flatten(T)
        shell = TopoDS_Shell()
        bld = BRep_Builder()
        bld.MakeShell(shell)
        for t in T:
            for f in fc.faces(*map(int, t)):  # (none of a triangle without area)
                bld.Add(shell, f)
        mk = BRepBuilderAPI_MakeSolid(shell)
        solid = mk.Solid()
        uni = ShapeUpgrade_UnifySameDomain(solid, True, True, False)
        uni.Build()
        fix = ShapeFix_Shape(uni.Shape())
        fix.Perform()
        return ShapeHandle.from_shape(fix.Shape(), origin)
