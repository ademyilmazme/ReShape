"""Cells of a surface arrangement and their inside / outside labelling (``kernel.arrangement``).

The bounded patches (``arrangement_surfaces``) are intersected by ``BOPAlgo_MakerVolume``: a
complex of cells whose faces lie on the fitted surfaces and whose edges are their exact
intersections.

Labelling uses the mesh as oriented evidence on the arrangement's faces, not a point-in-mesh
test (a probe near a fillet is outside the mesh but inside the sharp solid). Every face is
sampled (about one point per ``spacing**2`` of area, at least one per triangle of its
tessellation); a sample is supported where a
triangle of the face's surface lies within the triangles' chordal deviation (plus twice the
fit tolerance), and the triangle's outward orientation says which of the two cells sharing the
face is inside. A surface's triangles are those of its regions and, for each blend next to one
of them, the blend's triangles moved onto that surface and kept on the side of the blend's
other neighbour where the region is: the strip of the sharp edge the fillet removes is
supported too. The labels minimise (minimum cut) the evidence they contradict plus the
unsupported face area between an inside and an outside cell: a cell without evidence joins
the side its unsupported faces would otherwise separate it from.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np
from OCC.Core.BOPAlgo import BOPAlgo_MakerVolume
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy, BRepBuilderAPI_MakeSolid
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.BRepTools import breptools
from OCC.Core.ShapeFix import ShapeFix_Solid
from OCC.Core.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_FORWARD, TopAbs_REVERSED, TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Shell, topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape, TopTools_ListOfShape

from ..mesh.spatial import TriangleIndex
from .arrangement_surfaces import Surface, bounded_face

MAX_SAMPLES = 60_000  # face samples of the arrangement (the spacing grows beyond)
UNSUPPORTED_WEIGHT = 1.0  # cost of unsupported boundary area relative to contradicted evidence


def _faces(shape):
    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        yield topods.Face(ex.Current())
        ex.Next()


def _solids(shape):
    ex = TopExp_Explorer(shape, TopAbs_SOLID)
    while ex.More():
        yield ex.Current()
        ex.Next()


@dataclass(frozen=True, slots=True)
class Cells:
    """The arrangement: its shape, unique faces (``TopExp.MapShapes`` order, 1-based), the
    surface of each face, and per cell its faces as (face index, +1 if the face's normal points
    out of the cell else -1)."""

    shape: Any
    fmap: Any
    face_surface: np.ndarray
    cells: list
    solids: list


def arrange(surfaces: list[Surface], points: list[np.ndarray], lo, hi, margin: float,
            fuzzy: float, edges: list | None = None) -> tuple[Cells | None, dict]:  # fmt: skip
    """Intersect the bounded patches of ``surfaces`` (``points[i]``, ``edges[i]``: the points
    and mesh edges of surface i's regions). ``(None, info)`` when the Boolean fails or
    encloses no cell."""
    args = TopTools_ListOfShape()
    edges = edges if edges is not None else [None] * len(surfaces)
    patches = [bounded_face(s, P, lo, hi, margin, E)
               for s, P, E in zip(surfaces, points, edges, strict=True)]  # fmt: skip
    for f in patches:
        args.Append(f)
    t0 = time.perf_counter()
    mv = BOPAlgo_MakerVolume()
    mv.SetArguments(args)
    mv.SetRunParallel(False)
    mv.SetAvoidInternalShapes(True)
    mv.SetNonDestructive(True)
    mv.SetFuzzyValue(fuzzy)
    mv.Perform()
    info: dict[str, Any] = {"maker_volume_s": time.perf_counter() - t0}
    if mv.HasErrors():
        return None, {**info, "failed": "MakerVolume error"}
    result = mv.Shape()
    fmap = TopTools_IndexedMapOfShape()
    topexp.MapShapes(result, TopAbs_FACE, fmap)
    face_surface = np.full(fmap.Size() + 1, -1, int)
    for i, f in enumerate(patches):
        for img in list(mv.Modified(f)) or [f]:
            k = fmap.FindIndex(img)
            if k > 0:
                face_surface[k] = i
    solids = list(_solids(result))
    cells = [[(fmap.FindIndex(f), 1 if f.Orientation() == TopAbs_FORWARD else -1)
              for f in _faces(c) if f.Orientation() in (TopAbs_FORWARD, TopAbs_REVERSED)]
             for c in solids]  # fmt: skip
    info["cells"] = len(cells)
    if not cells:
        return None, {**info, "failed": "no cell"}
    for k in np.flatnonzero(face_surface[1:] < 0) + 1:  # not in the history: nearest surface
        face_surface[k] = _nearest_surface(topods.Face(fmap.FindKey(int(k))), surfaces)
    return Cells(result, fmap, face_surface, cells, solids), info


def _nearest_surface(face, surfaces: list[Surface]) -> int:
    u0, u1, v0, v1 = breptools.UVBounds(face)
    ad = BRepAdaptor_Surface(face)
    P = np.array([ad.Value(u0 + a * (u1 - u0), v0 + b * (v1 - v0)).Coord()
                  for a in (0.3, 0.5, 0.7) for b in (0.3, 0.5, 0.7)])  # fmt: skip
    return int(np.argmin([np.median(np.abs(s.distance(P))) for s in surfaces]))


# ------------------------------------------------------------------ evidence -----------------
def _triangles(cells: Cells, deflection: float) -> tuple[np.ndarray, np.ndarray]:
    """Triangles (m, 3, 3) of the arrangement's faces and their face (1-based); a face the
    mesher leaves without triangles gets no samples (no evidence, its area unknown)."""
    work = BRepBuilderAPI_Copy(cells.shape, True, False).Shape()
    BRepMesh_IncrementalMesh(work, float(deflection), False, 0.5, False)
    fmap = TopTools_IndexedMapOfShape()
    topexp.MapShapes(work, TopAbs_FACE, fmap)
    if fmap.Size() != cells.fmap.Size():
        raise ValueError("the copy of the arrangement has other faces")
    tris, owner = [], []
    for k in range(1, fmap.Size() + 1):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation(topods.Face(fmap.FindKey(k)), loc)
        if tri is None or tri.NbTriangles() == 0:
            continue
        trsf = loc.Transformation()
        n = tri.NbNodes()
        nodes = np.array([tri.Node(i).Transformed(trsf).Coord() for i in range(1, n + 1)])
        t = np.array([tri.Triangle(i).Get() for i in range(1, tri.NbTriangles() + 1)]) - 1
        tris.append(nodes[t])
        owner.append(np.full(len(t), k))
    if not tris:
        raise ValueError("no face of the arrangement could be meshed")
    return np.concatenate(tris), np.concatenate(owner)


def _samples(cells: Cells, spacing: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points on the arrangement's faces, about one per ``spacing**2`` of area and at least
    one per triangle of their tessellation (uniform in each triangle, seeded): (points, area,
    face)."""
    tri, owner = _triangles(cells, 0.5 * spacing)
    area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    n = np.clip(np.ceil(area / spacing**2), 1, None).astype(int)
    if n.sum() > MAX_SAMPLES:
        n = np.clip(np.ceil(n * (MAX_SAMPLES / n.sum())), 1, None).astype(int)
    rng = np.random.default_rng(0)
    i = np.repeat(np.arange(len(tri)), n)
    u, v = rng.random(len(i)), rng.random(len(i))
    flip = u + v > 1.0
    u[flip], v[flip] = 1.0 - u[flip], 1.0 - v[flip]
    t = tri[i]
    pts = t[:, 0] + u[:, None] * (t[:, 1] - t[:, 0]) + v[:, None] * (t[:, 2] - t[:, 0])
    return pts, (area / n)[i], owner[i]


@dataclass(frozen=True, slots=True)
class Support:
    """Oriented evidence on one surface: triangles (m, 3, 3) near it, per triangle +1 where
    the outward normal is the surface's OCC normal (else -1), and the distance within which a
    point on the surface is covered by a triangle."""

    triangles: np.ndarray
    sigma: np.ndarray
    reach: float


def face_support(cells: Cells, surfaces: list[Surface], support: list[Support],
                 spacing: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """Per face (1-based): evidence area with outward = OCC normal, with outward = -OCC
    normal, and the face's area."""
    n = cells.fmap.Size() + 1
    plus, minus, area = np.zeros(n), np.zeros(n), np.zeros(n)
    P, w, face = _samples(cells, spacing)
    np.add.at(area, face, w)
    surf_of = cells.face_surface[face]
    for i, sup in enumerate(support):
        sel = np.flatnonzero(surf_of == i)
        if not len(sel) or not len(sup.triangles):
            continue
        X = surfaces[i].project(P[sel])
        lo = sup.triangles.min(axis=(0, 1)) - sup.reach
        hi = sup.triangles.max(axis=(0, 1)) + sup.reach
        near = ((X >= lo) & (X <= hi)).all(axis=1)
        sel, X = sel[near], X[near]
        if not len(sel):
            continue
        V = sup.triangles.reshape(-1, 3)
        res = TriangleIndex(V, np.arange(len(V)).reshape(-1, 3)).within(X, sup.reach)
        cov = res.triangle >= 0
        sig = sup.sigma[res.triangle]
        np.add.at(plus, face[sel[cov & (sig > 0)]], w[sel[cov & (sig > 0)]])
        np.add.at(minus, face[sel[cov & (sig < 0)]], w[sel[cov & (sig < 0)]])
    return plus, minus, area


# ------------------------------------------------------------------ labelling ----------------
class _Flow:
    """Dinic maximum flow on a small graph (float capacities)."""

    def __init__(self, n: int) -> None:
        self.adj: list[list[int]] = [[] for _ in range(n)]
        self.to: list[int] = []
        self.cap: list[float] = []

    def add(self, a: int, b: int, c_ab: float, c_ba: float = 0.0) -> None:
        self.adj[a].append(len(self.to))
        self.to.append(b)
        self.cap.append(c_ab)
        self.adj[b].append(len(self.to))
        self.to.append(a)
        self.cap.append(c_ba)

    def _levels(self, s: int, eps: float) -> list[int]:
        level = [-1] * len(self.adj)
        level[s] = 0
        q = deque([s])
        while q:
            a = q.popleft()
            for e in self.adj[a]:
                if self.cap[e] > eps and level[self.to[e]] < 0:
                    level[self.to[e]] = level[a] + 1
                    q.append(self.to[e])
        return level

    def _augment(self, s: int, t: int, level: list[int], it: list[int], eps: float) -> float:
        """One augmenting path in the level graph (iterators kept between calls)."""
        path: list[int] = []
        a = s
        while a != t:
            while it[a] < len(self.adj[a]):
                e = self.adj[a][it[a]]
                if self.cap[e] > eps and level[self.to[e]] == level[a] + 1:
                    break
                it[a] += 1
            else:  # dead end: prune it and step back
                if a == s:
                    return 0.0
                level[a] = -1
                a = self.to[path.pop() ^ 1]
                it[a] += 1
                continue
            path.append(self.adj[a][it[a]])
            a = self.to[path[-1]]
        push = min(self.cap[e] for e in path)
        for e in path:
            self.cap[e] -= push
            self.cap[e ^ 1] += push
        return push

    def source_side(self, s: int, t: int, eps: float) -> list[bool]:
        """Maximum flow, then the nodes reachable from ``s`` in the residual graph."""
        while True:
            level = self._levels(s, eps)
            if level[t] < 0:
                return [x >= 0 for x in level]
            it = [0] * len(self.adj)
            while self._augment(s, t, level, it, eps) > 0:
                pass


def label_cells(cells: Cells, plus: np.ndarray, minus: np.ndarray,
                area: np.ndarray) -> tuple[np.ndarray, dict]:  # fmt: skip
    """Inside (True) / outside per cell: the minimum cut of the module notes."""
    nc = len(cells.cells)
    s, t = nc, nc + 1
    flow = _Flow(nc + 2)
    owners: dict[int, list[tuple[int, int]]] = {}
    ev_in, ev_out = np.zeros(nc), np.zeros(nc)
    for c, faces in enumerate(cells.cells):
        for k, o in faces:
            owners.setdefault(k, []).append((c, o))
            ev_in[c] += plus[k] if o > 0 else minus[k]
            ev_out[c] += minus[k] if o > 0 else plus[k]
    free = UNSUPPORTED_WEIGHT * np.maximum(area - plus - minus, 0.0)
    for k, own in owners.items():
        if len(own) == 1:  # the outside of the arrangement
            ev_out[own[0][0]] += free[k]
        elif len(own) == 2 and free[k] > 0:
            flow.add(own[0][0], own[1][0], free[k], free[k])
    for c in range(nc):
        flow.add(s, c, ev_in[c])  # cut (paid) when c is outside
        flow.add(c, t, ev_out[c])  # cut when c is inside
    eps = 1e-12 * max(float(area.sum()), 1.0)
    inside = np.array(flow.source_side(s, t, eps)[:nc])
    good = total = 0.0
    for k, own in owners.items():
        total += plus[k] + minus[k]
        ins = [o for c, o in own if inside[c]]
        if len(ins) == 1 and (len(own) == 1 or not all(inside[c] for c, _ in own)):
            good += plus[k] if ins[0] > 0 else minus[k]
    info = {"cells_inside": int(inside.sum()),
            "cells_without_evidence": int(((ev_in + ev_out) <= 0).sum()),
            "evidence_agreement": float(good / total) if total > 0 else 0.0}  # fmt: skip
    return inside, info


def solid_of(cells: Cells, inside: np.ndarray, tol: float):
    """The boundary of the inside cells as one solid, faces on one surface unified."""
    count = np.zeros(cells.fmap.Size() + 1, int)
    for c in np.flatnonzero(inside):
        for k, _o in cells.cells[c]:
            count[k] += 1
    shell = TopoDS_Shell()
    bld = BRep_Builder()
    bld.MakeShell(shell)
    n = 0
    for c in np.flatnonzero(inside):
        for f in _faces(cells.solids[c]):
            if count[cells.fmap.FindIndex(f)] == 1:
                bld.Add(shell, f)
                n += 1
    if n == 0:
        return None
    ms = BRepBuilderAPI_MakeSolid(topods.Shell(shell))
    if not ms.IsDone():
        return None
    fix = ShapeFix_Solid(ms.Solid())
    fix.Perform()
    solid = fix.Solid()
    # a patch that ends inside another face leaves an internal edge on it (a fin of the
    # Boolean): it would split edges there and block their fillets
    breptools.RemoveInternals(solid, True)
    us = ShapeUpgrade_UnifySameDomain(solid, True, True, True)
    us.SetLinearTolerance(tol)
    us.Build()
    return us.Shape()


__all__ = ["Cells", "Support", "arrange", "face_support", "label_cells", "solid_of"]
