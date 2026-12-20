"""Selection helpers of the CAD repair workspace on the face graph (``kernel.edit_graph``, as
the plain dict ``FaceGraph.to_dict`` gives a front end). Pure NumPy: a front end calls them
in its own process (``reshape.api``) on the graph of the version it shows.

- ``tangent_faces``: the faces reached from the seeds across edges whose normals turn by at
  most ``angle_deg`` (a smooth surface, up to its sharp edges);
- ``small_faces``: faces narrower than the tolerance (width ``2 area / perimeter``: a strip's
  width, a disc's radius) or smaller than its square: slivers and specks;
- ``edge_chains``: runs of edges between the same two faces through vertices where only they
  meet, turning by at most ``angle_deg`` there: a boundary cut into pieces (a faceted solid's
  polyline loops), each run one curve after ``Remove Extra Edges``;
- ``smooth_edges``: edges between two faces whose normals turn by at most ``angle_deg``: the
  candidates for merging their faces. Sharp edges (above the angle) are never proposed;
- ``similar_faces`` / ``similar_edges``: faces or edges like the selected ones (same surface
  type, area and perimeter; same length, sharpness and face types): every hole of one size,
  every fillet of one radius and length, every rounded edge of one kind.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

SIMILAR_REL = 0.01  # equal area, perimeter or length within this share
SHARP_DEG = 30.0  # default: an edge whose faces' normals turn more is an intended sharp edge
# (30 degrees: a coarse faceted airfoil's trailing edge turns by 20-30 degrees per facet)


def _graph(g: Any) -> dict:
    return g.to_dict() if hasattr(g, "to_dict") else g


def _angle(g: dict) -> np.ndarray:
    return np.array([np.nan if a is None else a for a in g["edge_angle"]], float)


def tangent_faces(graph: Any, seeds, angle_deg: float = SHARP_DEG) -> list[int]:
    """Faces connected to ``seeds`` across edges turning by at most ``angle_deg``, and the
    islands they enclose: groups of faces surrounded by the selection whose edges to it turn by
    at most twice the angle (a tessellated trailing edge's steeper facets; never a boss or a hole,
    whose walls stand at a sharp edge)."""
    g = _graph(graph)
    ang = _angle(g)
    adj: dict[int, list[tuple[int, float]]] = defaultdict(list)
    for j, fs in enumerate(g["edge_faces"]):
        if len(fs) == 2:
            adj[fs[0]].append((fs[1], ang[j]))
            adj[fs[1]].append((fs[0], ang[j]))
    out, stack = set(int(s) for s in seeds), [int(s) for s in seeds]
    while stack:
        f = stack.pop()
        for h, a in adj[f]:
            if h not in out and a <= angle_deg:
                out.add(h)
                stack.append(h)
    # enclosed islands: components of the other faces whose every edge leads into the selection
    # or the island itself, turning by at most twice the angle where it meets the selection
    seen: set[int] = set()
    for f0 in range(len(g["area"])):
        if f0 in out or f0 in seen:
            continue
        comp, stack, enclosed = {f0}, [f0], True
        while stack:
            f = stack.pop()
            for h, a in adj[f]:
                if h in out:
                    enclosed &= bool(a <= 2.0 * angle_deg)
                elif h not in comp:
                    comp.add(h)
                    stack.append(h)
        seen |= comp
        touches = any(h in out for f in comp for h, _a in adj[f])
        if enclosed and touches and len(comp) < len(out):
            out |= comp
    return sorted(out)


def small_faces(graph: Any, tol_mm: float) -> list[int]:
    """Faces of width ``2 area / perimeter`` at most ``tol_mm`` or area at most ``tol_mm^2``."""
    g = _graph(graph)
    area = np.asarray(g["area"], float)
    per = np.maximum(np.asarray(g["perimeter"], float), 1e-12)
    width = 2.0 * area / per
    return [int(k) for k in np.flatnonzero((width <= tol_mm) | (area <= tol_mm * tol_mm))]


def similar_faces(graph: Any, faces, rel: float = SIMILAR_REL) -> list[int]:
    """``faces`` and every face like one of them: the same surface type, and area and perimeter
    each within ``rel`` of its own."""
    g = _graph(graph)
    kind = np.asarray(g["face_type"])
    area = np.asarray(g["area"], float)
    per = np.asarray(g["perimeter"], float)
    out = {int(k) for k in faces}
    for k in sorted(out):
        ok = (kind == kind[k]) & (np.abs(area - area[k]) <= rel * area[k]) \
            & (np.abs(per - per[k]) <= rel * per[k])  # fmt: skip
        out |= {int(j) for j in np.flatnonzero(ok)}
    return sorted(out)


def fillet_faces(graph: Any, max_radius_mm: float, cliffs: bool = False) -> list[int]:
    """The faces the graph marks as fillets (``face_blend_radius``) up to ``max_radius_mm``:
    edge and vertex blends, and cliff blends (one tangent side) only with ``cliffs``."""
    g = _graph(graph)
    radius = g.get("face_blend_radius") or []
    kind = g.get("face_blend_kind") or [None] * len(radius)
    return [k for k, (r, t) in enumerate(zip(radius, kind, strict=False))
            if r is not None and r <= max_radius_mm and (cliffs or t != "cliff")]  # fmt: skip


def similar_edges(graph: Any, edges, rel: float = SIMILAR_REL, angle_deg: float = SHARP_DEG
                  ) -> list[int]:  # fmt: skip
    """``edges`` and every edge like one of them: length within ``rel``, both sharp or both
    smooth (normals turning by more or at most ``angle_deg``; a free or seam edge is neither),
    and between faces of the same surface types."""
    g = _graph(graph)
    length = np.asarray(g["edge_length"], float)
    ang = _angle(g)
    kind = list(g["face_type"])
    cls = np.where(np.isnan(ang), 0, np.where(ang > angle_deg, 2, 1))
    types = [tuple(sorted(kind[f] for f in fs)) for fs in g["edge_faces"]]
    out = {int(j) for j in edges}
    for j in sorted(out):
        ok = (np.abs(length - length[j]) <= rel * length[j]) & (cls == cls[j])
        out |= {int(i) for i in np.flatnonzero(ok) if types[i] == types[j]}
    return sorted(out)


def smooth_edges(graph: Any, angle_deg: float = SHARP_DEG) -> list[int]:
    """Edges between two faces whose normals turn by at most ``angle_deg``."""
    ang = _angle(_graph(graph))
    return [int(j) for j in np.flatnonzero(ang <= angle_deg)]


def _turn(t_in: np.ndarray, t_out: np.ndarray) -> float:
    c = float(np.clip(t_in @ t_out, -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def edge_chains(graph: Any, edges=None, angle_deg: float = SHARP_DEG, tangents=None
                ) -> list[tuple[list[int], list[bool]]]:  # fmt: skip
    """Runs of at least two edges (of ``edges``, else all) between the same faces, joined at
    vertices of two edges turning by at most ``angle_deg`` (``tangents``: per edge its unit
    tangents at start and end along the curve; without them any turn is accepted). Each run:
    the edges in order and whether each runs along the chain."""
    g = _graph(graph)
    ev = np.asarray(g["edge_vertices"], np.int64)
    pool = set(range(len(ev))) if edges is None else {int(j) for j in edges}
    key = {j: tuple(sorted(g["edge_faces"][j])) for j in pool}
    at: dict[int, list[int]] = defaultdict(list)  # vertex -> all edges there
    for j in range(len(ev)):
        if ev[j, 0] >= 0:
            for v in set(ev[j].tolist()):
                at[v].append(j)

    def joins(v: int, j: int) -> int | None:
        """The other edge of the run at vertex ``v`` after edge ``j``, or ``None``."""
        es = [e for e in at[v] if e != j]
        if len(es) != 1 or es[0] not in pool or key.get(es[0]) != key[j]:
            return None
        k = es[0]
        if ev[k, 0] == ev[k, 1]:
            return None  # a closed edge is a run of its own
        if tangents is not None:
            tj = tangents[j][1] if ev[j, 1] == v else -tangents[j][0]
            tk = tangents[k][0] if ev[k, 0] == v else -tangents[k][1]
            if _turn(tj, tk) > angle_deg:
                return None
        return k

    done: set[int] = set()
    runs = []
    for j0 in sorted(pool):
        if j0 in done or ev[j0, 0] < 0 or ev[j0, 0] == ev[j0, 1]:
            continue
        # walk back to the start of the run (or round a closed loop)
        j, v = j0, int(ev[j0, 0])
        for _ in range(len(pool)):
            k = joins(v, j)
            if k is None or k == j0:
                break
            v = int(ev[k, 0] if ev[k, 1] == v else ev[k, 1])
            j = k
        # from there forward: ``j`` runs away from ``v``
        chain, fwd = [], []
        start_v = v
        while True:
            forward = bool(ev[j, 0] == v)
            chain.append(j)
            fwd.append(forward)
            done.add(j)
            v = int(ev[j, 1] if forward else ev[j, 0])
            if v == start_v:
                break
            k = joins(v, j)
            if k is None or k in done:
                break
            j = k
        if len(chain) >= 2:
            runs.append((chain, fwd))
    return runs


__all__ = ["SHARP_DEG", "SIMILAR_REL", "edge_chains", "similar_edges", "similar_faces",
           "small_faces", "smooth_edges", "tangent_faces"]
