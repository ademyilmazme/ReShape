"""Fillet (blend) faces of a solid for the repair workspace (report 31): the curvature test of
Analysis Situs' blend recognition (``asiAlgo_RecognizeBlends``, ``asiAlgo_FindSpringEdges``;
BSD-3, S. Slyadnev), on ReShape's face graph.

A **spring edge** of a curved face is a tangent edge (normals within ``SPRING_DEG``) to another
face. At its middle the face's normal curvature across the edge (``a2``) must exceed the one
along it (``a1``) and ``SPRING_RATIO`` times the neighbour's across it (``b2``): a fillet bends
round the edge it replaced, its neighbours do not (or less). The radius is ``1 / a2``. Spring
edges are counted per neighbour face (a side split into two edges is one side). A face with two
spring neighbours is an **edge blend** (an ordinary fillet, a round when convex), with one a
**cliff blend** (a fillet running into a sharp edge on its other side: kept apart, the Fillets
selection leaves it out unless asked); the neighbours across its spring edges are its
**support faces**. A **vertex blend** (the corner patch where fillets meet) is, as in Analysis
Situs' ``asiAlgo_RecognizeVBF``: curved, not a plane or a cone, not a support face of any
blend, tangent to at least ``VERTEX_MIN`` edge blends, with no sharp edge to an edge blend and
no vertex blend beside it (taken in face order); a face with three or more spring neighbours
that passes is promoted from edge to vertex blend, else it stays an edge blend. Heuristic, as in
Analysis Situs: no fit; convexity comes from the signed curvature (works for B-spline blends,
where theirs is uncertain).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCC.Core.BRepLProp import BRepLProp_SLProps
from OCC.Core.gp import gp_Dir, gp_Pnt, gp_Vec
from OCC.Core.TopAbs import TopAbs_REVERSED

from .edit_graph import FaceGraph
from .guard import occ_guard
from .shapes import ShapeHandle

SPRING_DEG = 5.0  # a tangent edge: outward normals within this angle along it
SPRING_RATIO = 1.5  # the blend's curvature across the edge over the neighbour's (Analysis Situs)
VERTEX_MIN = 3  # edge blends a vertex blend is tangent to
UMBILIC = 1e-6  # across and along curvatures closer than this share are equal (a sphere)


@dataclass(frozen=True, slots=True)
class Blend:
    face: int
    kind: str  # "edge", "cliff" or "vertex"
    radius_mm: float  # 1 / curvature across the spring edges (mean); a vertex blend: smallest
    convex: bool  # a round (bends away from the material), else a fillet


def _curvatures(face, surf, uv, t: np.ndarray):
    """Normal curvatures of ``face`` at ``uv`` along ``t`` and across it (``n x t``), signed
    against the face's outward normal (negative: bends away from it, a convex round), or
    ``None`` where they are not defined."""
    props = BRepLProp_SLProps(surf, uv.X(), uv.Y(), 2, 1e-9)
    if not props.IsNormalDefined() or not props.IsCurvatureDefined():
        return None
    n = np.array(props.Normal().Coord())
    sign = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0
    k1, k2 = props.MaxCurvature(), props.MinCurvature()
    if props.IsUmbilic():
        return sign * k1, sign * k1
    d1, d2 = gp_Dir(), gp_Dir()
    props.CurvatureDirections(d1, d2)
    e1 = np.array(d1.Coord())
    tt = t - (t @ n) * n
    if np.linalg.norm(tt) < 1e-12:
        return None
    tt /= np.linalg.norm(tt)
    w = np.cross(n, tt)

    def along(x: np.ndarray) -> float:  # Euler: k(x) = k1 cos^2 + k2 sin^2 from direction e1
        c = float(np.clip(x @ e1, -1.0, 1.0))
        return k1 * c * c + k2 * (1.0 - c * c)

    return sign * along(tt), sign * along(w)


def blend_faces(handle: ShapeHandle, g: FaceGraph, max_radius_mm: float) -> list[Blend]:
    """The fillets of ``handle`` up to ``max_radius_mm`` (see the module notes)."""
    idx = handle.index
    curved = [k for k in range(g.n_faces) if g.face_type[k] != "plane"]
    if not curved:
        return []
    face_edges: dict[int, list[int]] = {k: [] for k in range(g.n_faces)}
    for j, fs in enumerate(g.edge_faces):
        if len(fs) == 2 and not g.edge_seam[j] and g.edge_angle[j] <= SPRING_DEG:
            face_edges[fs[0]].append(j)
            face_edges[fs[1]].append(j)
    faces, surfs = {}, {}
    edges = {}
    springs: dict[int, list[tuple[int, float, float]]] = {}  # face: (side, radius, signed)
    with occ_guard("blend_faces"):

        def geo(k):
            if k not in faces:
                faces[k] = idx.face(idx.faces[k])
                surfs[k] = BRepAdaptor_Surface(faces[k], True)
            return faces[k], surfs[k]

        def at(j, k, t):
            f, s = geo(k)
            c2 = BRepAdaptor_Curve2d(edges[j], f)
            uv = c2.Value(0.5 * (c2.FirstParameter() + c2.LastParameter()))
            return _curvatures(f, s, uv, t)

        for k in curved:
            for j in face_edges[k]:
                other = g.edge_faces[j][1] if g.edge_faces[j][0] == k else g.edge_faces[j][0]
                if j not in edges:
                    edges[j] = idx.edge(idx.edges[j])
                c = BRepAdaptor_Curve(edges[j])
                p, d = gp_Pnt(), gp_Vec()
                c.D1(0.5 * (c.FirstParameter() + c.LastParameter()), p, d)
                t = np.array(d.Coord())
                if np.linalg.norm(t) == 0.0:
                    continue
                mine = at(j, k, t)
                theirs = (0.0, 0.0) if g.face_type[other] == "plane" else at(j, other, t)
                if mine is None or theirs is None:
                    continue
                a1, a2, b2 = abs(mine[0]), abs(mine[1]), abs(theirs[1])
                if a2 - a1 > UMBILIC * a2 and a2 > SPRING_RATIO * b2 and 1.0 / a2 <= max_radius_mm:
                    springs.setdefault(k, []).append((other, 1.0 / a2, mine[1]))
    out: dict[int, Blend] = {}
    support: set[int] = set()
    for k, sp in springs.items():  # sp: (neighbour, radius, signed across curvature)
        sides = {nb for nb, _, _ in sp}
        r = float(np.mean([x[1] for x in sp]))
        convex = float(np.mean([x[2] for x in sp])) < 0.0
        out[k] = Blend(k, "cliff" if len(sides) == 1 else "edge", r, convex)
        support |= sides
    adj: dict[int, dict[int, list[int]]] = {}  # face: {neighbour: shared edges}
    for j, fs in enumerate(g.edge_faces):
        if len(fs) == 2 and fs[0] != fs[1]:
            adj.setdefault(fs[0], {}).setdefault(fs[1], []).append(j)
            adj.setdefault(fs[1], {}).setdefault(fs[0], []).append(j)
    for k in curved:  # vertex blends, in face order (no vertex blend beside another)
        if g.face_type[k] in ("plane", "cone") or k in support:
            continue
        if k in out and len({nb for nb, _, _ in springs[k]}) < VERTEX_MIN:
            continue
        near = adj.get(k, {})
        tied = [o for o in near if o in out and out[o].kind == "edge"]
        if len(tied) < VERTEX_MIN or any(o in out and out[o].kind == "vertex" for o in near):
            continue
        if any(g.edge_angle[j] > SPRING_DEG for o in tied for j in near[o]):
            continue  # a sharp edge to a fillet: the face ends the fillet, it joins none
        r = min(out[o].radius_mm for o in tied)
        out[k] = Blend(k, "vertex", r, sum(out[o].convex for o in tied) * 2 > len(tied))
    return [out[k] for k in sorted(out)]


def blend_table(handle: ShapeHandle, g: FaceGraph, max_radius_mm: float = float("inf")
                ) -> dict[str, list]:  # fmt: skip
    """Per face, for a front end's graph (``reshape.api.cad_topology``): its fillet radius
    (``None``: no fillet), kind (``"edge"``, ``"vertex"`` or ``None``) and whether it is convex
    (a round)."""
    radius: list[float | None] = [None] * g.n_faces
    kind: list[str | None] = [None] * g.n_faces
    convex: list[bool | None] = [None] * g.n_faces
    for b in blend_faces(handle, g, max_radius_mm):
        radius[b.face], kind[b.face], convex[b.face] = b.radius_mm, b.kind, b.convex
    return {"face_blend_radius": radius, "face_blend_kind": kind, "face_blend_convex": convex}


__all__ = ["Blend", "SPRING_DEG", "blend_faces", "blend_table"]
