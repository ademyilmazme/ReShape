"""Mesh regions, blends and their fillets for ``kernel.arrangement``.

A blend is a cylinder / torus / sphere region tangent (fitted normals within ``TANGENT_DEG``)
to at least two neighbours, a cylinder spanning less than ``BLEND_SPAN_DEG`` around its axis.
It is not a surface of the arrangement: the arrangement builds the sharp edge it replaces and
the blend is rebuilt as a fillet of that edge with its fitted radius (exact G1 edges).

The blend graph: blends tangent to each other with equal radii form a group (a chain along an
edge sequence, the tori round a filleted corner, a vertex blend where filleted edges meet);
a group is filleted in one operation (OCC propagates a fillet along tangent edges and builds
the corner patches where filleted edges meet). A blend tangent to a blend of another group
depends on it: its edge lies on the face that fillet makes (the edge round a vertical corner
fillet of a filleted top face), so groups are filleted by level, all groups of a level at
once, then group by group if that fails. The edges of a group are found on the current solid
from face identity: every face is identified with the primary surface or earlier fillet it
lies on, and an edge between the faces of a blend's two neighbours near the blend's triangles
is one of its edges.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepTools import breptools
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape

from ..mesh.spatial import closest_points_on_triangles
from .arrangement_surfaces import Surface
from .pinch import fillet_ends_process

TANGENT_DEG = 4.0
BLEND_SPAN_DEG = 170.0
BLEND_KINDS = ("cylinder", "torus", "sphere")


@dataclass(frozen=True, slots=True)
class MeshRegions:
    """Triangles per region, outward unit normals and areas, and per pair of adjacent regions
    the vertices on the edges between them."""

    V: np.ndarray
    T: np.ndarray
    labels: np.ndarray
    normals: np.ndarray
    areas: np.ndarray
    boundary: dict

    def tris(self, r: int) -> np.ndarray:
        return np.flatnonzero(self.labels == r)

    def points(self, r: int) -> np.ndarray:
        return self.V[np.unique(self.T[self.labels == r])]

    def neighbours(self, r: int) -> list[int]:
        return sorted({b if a == r else a for a, b in self.boundary if r in (a, b)})

    def between(self, r: int, s: int) -> np.ndarray:
        return self.V[self.boundary.get((min(r, s), max(r, s)), np.zeros(0, int))]


def mesh_regions(V: np.ndarray, T: np.ndarray, labels: np.ndarray) -> MeshRegions:
    V, T, labels = np.asarray(V, float), np.asarray(T, np.int64), np.asarray(labels)
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    areas = 0.5 * np.linalg.norm(n, axis=1)
    if np.einsum("ij,ij->i", V[T[:, 0]], n).sum() < 0:  # inward winding: outward normals
        n = -n
    normals = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    e = np.sort(np.stack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]], axis=1).reshape(-1, 2), 1)
    tri = np.repeat(np.arange(len(T)), 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, tri = e[order], tri[order]
    same = np.flatnonzero((e[1:] == e[:-1]).all(axis=1))
    la, lb = labels[tri[same]], labels[tri[same + 1]]
    cross = la != lb
    keys = np.stack([np.minimum(la, lb), np.maximum(la, lb)], axis=1)[cross]
    edges = e[same][cross]
    boundary = {}
    if len(keys):
        order = np.lexsort((keys[:, 1], keys[:, 0]))
        keys, edges = keys[order], edges[order]
        cut = np.flatnonzero((keys[1:] != keys[:-1]).any(axis=1)) + 1
        for ks, es in zip(np.split(keys, cut), np.split(edges, cut), strict=True):
            boundary[(int(ks[0, 0]), int(ks[0, 1]))] = np.unique(es)
    return MeshRegions(V, T, labels, normals, areas, boundary)


@dataclass(frozen=True, slots=True)
class Blend:
    """A blend region: radius, ``extent`` (its tangent lines' distance to the sharp edge it
    replaces, plus the radius), tangent neighbour regions, group and level."""

    region: int
    radius: float
    extent: float
    tangent: tuple[int, ...]
    group: int
    level: int


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-300)


def _tangent(s1: Surface, s2: Surface, P: np.ndarray) -> bool:
    if not len(P):
        return False
    c = np.abs(np.einsum("ij,ij->i", s1.normal(P), s2.normal(P)))
    return bool(np.median(np.degrees(np.arccos(np.clip(c, 0.0, 1.0)))) <= TANGENT_DEG)


def _span_deg(s: Surface, P: np.ndarray) -> float:
    """Angle a cylinder region spans around its axis."""
    a = s.uv(P)[:, 0]
    a = np.sort(np.mod(a[np.isfinite(a)], 2 * math.pi))
    if len(a) < 2:
        return 0.0
    gaps = np.diff(np.append(a, a[0] + 2 * math.pi))
    return math.degrees(2 * math.pi - gaps.max())


def find_blends(mr: MeshRegions, surf: dict[int, Surface], key: dict[int, int],
                tol: float) -> dict[int, Blend]:  # fmt: skip
    """Blends among the fitted regions (``surf``: region -> surface; ``key``: region -> a
    surface identity, equal for regions on one surface)."""
    cand: dict[int, list[int]] = {}
    for r, s in surf.items():
        if s.kind not in BLEND_KINDS:
            continue
        tangent = [q for q in mr.neighbours(r)
                   if q in surf and _tangent(s, surf[q], mr.between(r, q))]  # fmt: skip
        if len({key[q] for q in tangent}) < 2:
            continue
        if s.kind == "cylinder" and _span_deg(s, mr.points(r)) >= BLEND_SPAN_DEG:
            continue
        cand[r] = tangent
    radius = {r: float(surf[r].prm["r"] if surf[r].kind == "torus" else surf[r].prm["R"])
              for r in cand}  # fmt: skip
    parent = {r: r for r in cand}

    def find(r: int) -> int:
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        return r

    for r, tangent in cand.items():
        for q in tangent:
            if q not in cand:
                continue
            if abs(radius[r] - radius[q]) <= 2 * tol + 0.02 * max(radius[r], radius[q]):
                parent[find(r)] = find(q)
    group = {r: find(r) for r in cand}
    # a member with fewer than two primary neighbours runs along the face of the blends it
    # touches in other groups (the torus round a filleted corner): its group comes after theirs
    deps = {g: set() for g in set(group.values())}
    for r, tangent in cand.items():
        if len({key[q] for q in tangent if q not in cand}) < 2:
            deps[group[r]] |= {group[q] for q in tangent if q in cand and group[q] != group[r]}
    level = dict.fromkeys(deps, 0)
    for _ in range(len(deps)):  # longest dependency path (a cycle stops at len(deps))
        new = {g: 1 + max((level[d] for d in ds), default=-1) for g, ds in deps.items()}
        if new == level:
            break
        level = new
    out = {}
    for r, tangent in cand.items():
        s = surf[r]
        # arc the blend spans: the angle between its normals along its tangent boundaries
        nrm = [_unit(s.normal(mr.between(r, q)).mean(axis=0)) for q in tangent]
        phi = max((math.degrees(math.acos(float(np.clip(a @ b, -1.0, 1.0))))
                   for a, b in combinations(nrm, 2)), default=90.0)  # fmt: skip
        ext = radius[r] * (1.0 + math.tan(math.radians(min(phi, BLEND_SPAN_DEG)) / 2))
        out[r] = Blend(r, radius[r], ext, tuple(tangent), group[r], level[group[r]])
    return out


def blend_support(mr: MeshRegions, surf: dict[int, Surface], blends: dict[int, Blend],
                  orient: dict[int, float]) -> dict[int, list]:  # fmt: skip
    """Per primary region: (triangles (m, 3, 3), sigma) of the strips its blends replace
    (``arrangement_cells`` notes): the blend's triangles moved onto the region's surface, kept
    on the side of the blend's other neighbours where the region is; ``orient[r]``: +1 if
    region r's outward normal is its surface's OCC normal."""
    out: dict[int, list] = {}
    for b, bl in blends.items():
        tri = mr.V[mr.T[mr.tris(b)]]
        for r in bl.tangent:
            if r in blends or r not in orient:
                continue
            others = [q for q in bl.tangent
                      if q != r and not (q in blends and blends[q].group == bl.group)]  # fmt: skip
            X = surf[r].project(tri.reshape(-1, 3)).reshape(-1, 3, 3)
            keep = np.ones(len(X), bool)
            for q in others:
                side = np.sign(np.median(surf[q].distance(mr.between(r, b))))
                keep &= np.sign(surf[q].distance(X.mean(axis=1))) == side
            out.setdefault(r, []).append((X[keep], np.full(int(keep.sum()), orient[r])))
    return out


# ------------------------------------------------------------------ fillets ------------------
def _face_points(face) -> np.ndarray:
    u0, u1, v0, v1 = breptools.UVBounds(face)
    ad = BRepAdaptor_Surface(face)
    return np.array([ad.Value(u0 + a * (u1 - u0), v0 + b * (v1 - v0)).Coord()
                     for a in (0.3, 0.5, 0.7) for b in (0.3, 0.5, 0.7)])  # fmt: skip


def _face_ids(shape, ident: dict, accept: float):
    """Per face of ``shape`` (``TopTools_IndexedMapOfShape`` order, 1-based): the identity of
    the candidate surface it lies on (``ident``: identity -> Surface), None if none is near."""
    fmap = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_FACE, fmap)
    keys = list(ident)
    out = [None]
    for i in range(1, fmap.Size() + 1):
        P = _face_points(topods.Face(fmap.FindKey(i)))
        d = [float(np.median(np.abs(ident[k].distance(P)))) for k in keys]
        j = int(np.argmin(d))
        out.append(keys[j] if d[j] <= accept else None)
    return fmap, out


def _edge_points(edge, n: int = 5) -> np.ndarray:
    c = BRepAdaptor_Curve(edge)
    t = np.linspace(c.FirstParameter(), c.LastParameter(), n)
    return np.array([c.Value(float(x)).Coord() for x in t])


def _near(P: np.ndarray, tri: np.ndarray) -> np.ndarray:
    """Distance of every point of ``P`` to the nearest triangle of ``tri`` (m, 3, 3)."""
    out = np.full(len(P), np.inf)
    for i, p in enumerate(P):
        q = closest_points_on_triangles(np.tile(p, (len(tri), 1)), tri[:, 0], tri[:, 1], tri[:, 2])
        out[i] = float(np.linalg.norm(q - p, axis=1).min())
    return out


def fillet_edges(shape, faces, mr: MeshRegions, members: list[Blend], key: dict) -> list:
    """Edges of ``shape`` to fillet for the blends ``members`` (one group): between the faces
    of two of a member's tangent neighbours outside the group, near the member's triangles.
    ``faces``: ``_face_ids`` of ``shape``."""
    fmap, fid = faces
    emap = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, emap)
    group = {m.region for m in members}
    # one radius per group: a chain or a corner of equal fillets (their fits differ by noise;
    # unequal radii where three fillets meet make the corner patch a free-form approximation)
    radius = float(np.median([m.radius for m in members]))
    out, seen = [], TopTools_IndexedMapOfShape()
    for m in members:
        nbs = {key[q] for q in m.tangent if q not in group}
        if len(nbs) < 2:
            continue
        tri = mr.V[mr.T[mr.tris(m.region)]]
        for i in range(1, emap.Size() + 1):
            adj = list(emap.FindFromIndex(i))
            if len(adj) != 2:
                continue
            ids = {fid[fmap.FindIndex(f)] for f in adj}
            if len(ids) != 2 or not ids <= nbs:
                continue
            e = topods.Edge(emap.FindKey(i))
            if seen.Contains(e):
                continue
            if np.median(_near(_edge_points(e), tri)) <= m.extent:
                seen.Add(e)
                out.append((radius, e))
    return out


def _fillet(shape, items):
    if not items:
        return None
    mk = BRepFilletAPI_MakeFillet(shape)
    try:
        for rad, e in items:
            mk.Add(rad, e)
        if fillet_ends_process(mk, shape):  # OpenCascade would end the process
            return None
        mk.Build()
        if not mk.IsDone():
            return None
        out = mk.Shape()
    except RuntimeError:
        return None
    return out if BRepCheck_Analyzer(out).IsValid() else None


def add_fillets(shape, mr: MeshRegions, blends: dict[int, Blend], ident: dict, key: dict,
                surf: dict[int, Surface], accept: float):  # fmt: skip
    """Fillet the blends level by level (module notes). ``ident``: identity -> Surface of the
    primary surfaces; ``key``: region -> identity (filleted blends join as their own region).
    Returns (shape, info)."""
    ident, key = dict(ident), dict(key)
    groups: dict[int, list[Blend]] = {}
    for b in blends.values():
        groups.setdefault(b.group, []).append(b)
    failed, done = [], 0
    for lvl in sorted({b.level for b in blends.values()}):
        gs = [g for g, ms in groups.items() if ms[0].level == lvl]
        faces = _face_ids(shape, ident, accept)
        plans = {g: fillet_edges(shape, faces, mr, groups[g], key) for g in gs}
        for g in gs:
            if not plans[g]:
                inner = {x.region for x in groups[g]}
                failed += [{"region": m.region, "reason": "no edge"} for m in groups[g]
                           if len({key[q] for q in m.tangent if q not in inner}) >= 2]  # fmt: skip
        out = _fillet(shape, [it for g in gs for it in plans[g]])
        if out is not None:
            shape, done = out, done + sum(len(plans[g]) for g in gs)
        else:
            for g in sorted(gs, key=lambda g: -groups[g][0].radius):
                if not plans[g]:
                    continue
                items = fillet_edges(shape, _face_ids(shape, ident, accept), mr, groups[g], key)
                out = _fillet(shape, items)
                if out is None:
                    failed += [{"region": m.region, "reason": "fillet failed"} for m in groups[g]]
                    continue
                shape, done = out, done + len(items)
        for g in gs:  # the faces these fillets made are neighbours of the next levels
            for m in groups[g]:
                ident[("blend", m.region)] = surf[m.region]
                key[m.region] = ("blend", m.region)
    return shape, {"filleted_edges": done, "fillet_failed": failed}


__all__ = ["Blend", "MeshRegions", "add_fillets", "blend_support", "fillet_edges",
           "find_blends", "mesh_regions"]  # fmt: skip
