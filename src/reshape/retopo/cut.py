"""Curves drawn on the mesh, projected exactly: the triangles are cut along them (report 34).

A curve drawn through picked points follows the surface between them, not the mesh's edges: each
segment between two picks is the section of the mesh by the plane through the segment that
contains the surface's mean normal at its ends (the projection Analysis Situs'
``asiAlgo_MeshProjectLine`` makes), walked from one pick to the next through the region's
triangles. The mesh is refined so that the curve consists of mesh edges:

- a pick becomes a mesh vertex (an existing vertex when it is one, else a new vertex splitting
  the edge it lies on or the triangle it lies in); the first and last picks of a curve that
  splits a region are moved to the nearest point of the region's boundary;
- every mesh edge the section crosses is split at the crossing, and every triangle with split
  edges is replaced by smaller ones (orientation kept, the mesh stays closed and conforming).

New vertices are appended; a split triangle keeps its index for its first part and the other
parts are appended, so every untouched triangle keeps its index, its vertices and its region:
the fits of untouched regions stay valid (``fit.region_key``). Points inserted lie on the input's
triangles, so the refined mesh is the same surface.
"""

from __future__ import annotations

from collections import deque
from dataclasses import replace

import numpy as np

from ..recon.network import Network, boundary_edges

SPANS = (1e-6, 0.5, np.inf)  # the section's reach beyond the segment, tried in turn
SNAP = 1e-3  # a pick within this share of its triangle's size of a vertex or edge lands on it


def _scale(V: np.ndarray) -> float:
    return float(np.linalg.norm(V.max(axis=0) - V.min(axis=0))) or 1.0


def split_triangles(net: Network, points: np.ndarray, on_edge: dict[tuple[int, int], int],
                    inside: dict[int, int]) -> Network:  # fmt: skip
    """``net`` with ``points`` appended as vertices and the triangles split: at the new
    vertices on edges (``on_edge``: sorted vertex pair -> vertex id) and inside triangles
    (``inside``: triangle -> vertex id). Templates keep the orientation; a triangle with two
    split edges takes the shorter diagonal."""
    V = np.concatenate([net.vertices, np.asarray(points, float).reshape(-1, 3)])
    T = np.array(net.triangles, np.int64, copy=True)
    touched = set(inside) | {int(t) for t in _triangles_of_edges(net, on_edge)}
    extra_t, extra_l = [], []
    for t in sorted(touched):
        a, b, c = (int(x) for x in T[t])
        lab = int(net.labels[t])
        if t in inside:
            p = inside[t]
            parts = [(a, b, p), (b, c, p), (c, a, p)]
        else:
            cut = [on_edge.get((min(u, v), max(u, v))) for u, v in ((a, b), (b, c), (c, a))]
            k = sum(x is not None for x in cut)
            # rotate so that the pattern starts at the first cut edge (two cuts: on ab and bc)
            for _ in range(3):
                first_two = cut[0] is not None and cut[1] is not None
                if k == 3 or (k == 1 and cut[0] is not None) or (k == 2 and first_two):
                    break
                a, b, c = b, c, a
                cut = cut[1:] + cut[:1]
            if k == 1:
                m = cut[0]
                parts = [(a, m, c), (m, b, c)]
            elif k == 2:
                m, n = cut[0], cut[1]
                if np.linalg.norm(V[a] - V[n]) <= np.linalg.norm(V[m] - V[c]):
                    parts = [(m, b, n), (a, m, n), (a, n, c)]
                else:
                    parts = [(m, b, n), (a, m, c), (m, n, c)]
            else:
                m, n, q = cut
                parts = [(a, m, q), (m, b, n), (q, n, c), (m, n, q)]
        T[t] = parts[0]
        extra_t += [list(p) for p in parts[1:]]
        extra_l += [lab] * (len(parts) - 1)
    T2 = np.concatenate([T, np.asarray(extra_t, np.int64).reshape(-1, 3)])
    L2 = np.concatenate([net.labels, np.asarray(extra_l, np.int64)])
    return replace(net, vertices=V, triangles=T2, labels=L2)


def _triangles_of_edges(net: Network, edges: dict[tuple[int, int], int]) -> np.ndarray:
    if not edges:
        return np.zeros(0, np.int64)
    T = np.asarray(net.triangles, np.int64)
    base = len(net.vertices) + 1
    want = np.asarray([u * base + v for u, v in edges], np.int64)
    out = []
    for i, j in ((0, 1), (1, 2), (2, 0)):
        lo, hi = np.minimum(T[:, i], T[:, j]), np.maximum(T[:, i], T[:, j])
        out.append(np.nonzero(np.isin(lo * base + hi, want))[0])
    return np.unique(np.concatenate(out))


def insert_point(net: Network, point, triangle: int) -> tuple[Network, int]:
    """The mesh vertex at ``point`` (a point on ``triangle``): an existing vertex within
    ``SNAP`` of the triangle's size, else a new vertex on the edge it lies on or inside it."""
    t = net.triangles[int(triangle)]
    P = net.vertices[t]
    x = np.asarray(point, float)
    size = max(float(np.linalg.norm(P[1] - P[0])), float(np.linalg.norm(P[2] - P[1])),
               float(np.linalg.norm(P[0] - P[2])), 1e-12)  # fmt: skip
    d = np.linalg.norm(P - x, axis=1)
    if d.min() <= SNAP * size:
        return net, int(t[int(np.argmin(d))])
    # barycentric coordinates of the point's projection on the triangle's plane
    e0, e1, w = P[1] - P[0], P[2] - P[0], x - P[0]
    g = np.array([[e0 @ e0, e0 @ e1], [e0 @ e1, e1 @ e1]])
    try:
        u, v = np.linalg.solve(g, [w @ e0, w @ e1])
    except np.linalg.LinAlgError:
        return net, int(t[int(np.argmin(d))])
    bc = np.clip(np.array([1.0 - u - v, u, v]), 0.0, 1.0)
    bc /= bc.sum()
    x = bc @ P
    k = int(np.argmin(bc))
    if bc[k] <= SNAP:  # on the edge opposite corner k
        a, b = int(t[(k + 1) % 3]), int(t[(k + 2) % 3])
        vid = len(net.vertices)
        return split_triangles(net, x[None], {(min(a, b), max(a, b)): vid}, {}), vid
    vid = len(net.vertices)
    return split_triangles(net, x[None], {}, {int(triangle): vid}), vid


def to_boundary(net: Network, point, region: int) -> tuple[Network, int]:
    """The point of ``region``'s boundary nearest to ``point``, as a mesh vertex (an existing
    vertex or a new one splitting the boundary edge, both triangles of it)."""
    edges, pairs = boundary_edges(net)
    sel = (pairs == int(region)).any(axis=1)
    if not sel.any():
        raise ValueError(f"region {region} has no boundary (it is the whole mesh)")
    E = edges[sel]
    A, B = net.vertices[E[:, 0]], net.vertices[E[:, 1]]
    x = np.asarray(point, float)
    d = B - A
    s = np.clip(np.einsum("ij,ij->i", x - A, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-300),
                0.0, 1.0)  # fmt: skip
    foot = A + s[:, None] * d
    i = int(np.argmin(np.linalg.norm(foot - x, axis=1)))
    a, b = int(E[i, 0]), int(E[i, 1])
    if s[i] <= SNAP:
        return net, a
    if s[i] >= 1.0 - SNAP:
        return net, b
    vid = len(net.vertices)
    return split_triangles(net, foot[i][None], {(min(a, b), max(a, b)): vid}, {}), vid


def _normal_at(net: Network, verts, region: int) -> np.ndarray:
    T = net.triangles[net.labels == int(region)]
    P = net.vertices[T]
    fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    near = np.isin(T, np.asarray(verts)).any(axis=1)
    n = fn[near].sum(axis=0) if near.any() else fn.sum(axis=0)
    return n / (np.linalg.norm(n) or 1.0)


def cut_between(net: Network, a: int, b: int, region: int) -> tuple[Network, list[int]]:
    """``net`` refined so that the section from mesh vertex ``a`` to ``b`` through ``region``
    (module notes) consists of mesh edges, and the chain of its vertices. The section's plane
    holds the surface's mean normal at the two ends, else the normal at either end (a plane
    tangent to the surface at an end does not pass through it); when no section joins them
    (ends on two sides of a thin part), the path on the mesh's edges that follows the segment
    (``curves.path``)."""
    if a == b:
        return net, [a]
    V = net.vertices
    A, d = V[a], V[b] - V[a]
    length = float(np.linalg.norm(d))
    T = net.triangles[net.labels == int(region)]
    eps = 1e-9 * _scale(V)
    tpar = (V - A) @ d / (length * length)
    start, goal = ("v", int(a)), ("v", int(b))
    found = None
    for normal in (_normal_at(net, [a, b], region), _normal_at(net, [a], region),
                   _normal_at(net, [b], region)):  # fmt: skip
        m = np.cross(d, normal)
        if np.linalg.norm(m) < 1e-9 * max(length, 1e-12):
            continue
        m /= np.linalg.norm(m)
        s = (V - A) @ m
        on = np.abs(s) <= eps
        s = np.where(on, 0.0, s)
        for span in SPANS:  # within the segment's span, else wrapping round an edge
            adj, where = _section_graph(T, V, s, on, tpar, A, d, length, span)
            prev = {start: None}
            queue = deque([start])
            while queue and goal not in prev:
                p = queue.popleft()
                for q in adj.get(p, ()):
                    if q not in prev:
                        prev[q] = p
                        queue.append(q)
            if goal in prev:
                found = (prev, where)
                break
        if found is not None:
            break
    if found is None:
        from .curves import path

        try:
            return net, [int(v) for v in path(net, int(a), int(b), int(region))]
        except ValueError as exc:
            raise ValueError("the curve between these points leaves the region; pick points "
                             "inside it") from exc  # fmt: skip
    prev, where = found
    nodes = []
    p = goal
    while p is not None:
        nodes.append(p)
        p = prev[p]
    nodes.reverse()
    new_pts, on_edge, chain = [], {}, []
    for p in nodes:
        if p[0] == "v":
            chain.append(int(p[1]))
        else:
            vid = len(V) + len(new_pts)
            new_pts.append(where[p])
            on_edge[(p[1], p[2])] = vid
            chain.append(vid)
    if not new_pts:
        return net, chain
    return split_triangles(net, np.asarray(new_pts), on_edge, {}), chain


def _section_graph(T, V, s, on, tpar, A, d, length, span):
    """Nodes of the section (on-plane vertices ``("v", id)`` and crossed edges
    ``("e", lo, hi)``) whose parameter along the segment is within ``[-span, 1 + span]``, linked
    through the triangles that hold two of them; and the crossing points of the edges."""
    adj: dict[tuple, set[tuple]] = {}
    where: dict[tuple, np.ndarray] = {}
    for t in T.tolist():
        nodes = []
        for k in range(3):
            u, v = t[k], t[(k + 1) % 3]
            if on[u] and -span <= tpar[u] <= 1 + span:
                nodes.append(("v", u))
            if s[u] * s[v] < 0:
                w = s[u] / (s[u] - s[v])
                x = V[u] + w * (V[v] - V[u])
                tt = (x - A) @ d / (length * length)
                if -span <= tt <= 1 + span:
                    key = ("e", min(u, v), max(u, v))
                    where[key] = x
                    nodes.append(key)
        nodes = list(dict.fromkeys(nodes))
        if len(nodes) == 2:
            p, q = nodes
            adj.setdefault(p, set()).add(q)
            adj.setdefault(q, set()).add(p)
    return adj, where


def cut_curve(net: Network, picks, region: int, *, first_on_boundary: bool = True,
              last_on_boundary: bool = True) -> tuple[Network, list[int]]:  # fmt: skip
    """``net`` refined along the curve through ``picks`` (``(point, triangle)`` pairs on the
    mesh, in order) inside ``region``, and the curve's chain of mesh vertices. The first and
    last picks are moved to the region's boundary when asked (a curve that splits the region);
    a closed curve (first pick repeated last) stays inside."""
    picks = [(np.asarray(p, float), int(t)) for p, t in picks]
    if len(picks) < 2:
        raise ValueError("a curve needs two points")
    closed = len(picks) > 2 and np.allclose(picks[0][0], picks[-1][0])
    if closed:
        picks = picks[:-1]
    ids = []
    for k, (p, t) in enumerate(picks):
        end = (k == 0 and first_on_boundary) or (k == len(picks) - 1 and last_on_boundary)
        if end and not closed:
            net, v = to_boundary(net, p, region)
        else:
            # the pick's triangle may have been split by an earlier insertion: find it again
            t = _triangle_at(net, p, t)
            net, v = insert_point(net, p, t)
        ids.append(v)
    if closed:
        ids.append(ids[0])
    chain = [ids[0]]
    for a, b in zip(ids[:-1], ids[1:], strict=True):
        net, part = cut_between(net, a, b, region)
        chain += part[1:]
    return net, chain


def _triangle_at(net: Network, point, hint: int) -> int:
    """The triangle that holds ``point``: ``hint`` or one of the parts it was split into."""
    T = net.triangles
    cand = [int(hint)] + list(range(len(net.triangles) - 1, -1, -1))[: 3 * 64]
    best, arg = np.inf, int(hint)
    x = np.asarray(point, float)
    for t in cand:
        if t >= len(T):
            continue
        P = net.vertices[T[t]]
        d = _point_triangle(x, P)
        if d < best:
            best, arg = d, t
            if d <= 1e-12:
                break
    return arg


def _point_triangle(x: np.ndarray, P: np.ndarray) -> float:
    e0, e1, w = P[1] - P[0], P[2] - P[0], x - P[0]
    g = np.array([[e0 @ e0, e0 @ e1], [e0 @ e1, e1 @ e1]])
    try:
        u, v = np.linalg.solve(g, [w @ e0, w @ e1])
    except np.linalg.LinAlgError:
        return float(np.linalg.norm(P - x, axis=1).min())
    bc = np.clip(np.array([1.0 - u - v, u, v]), 0.0, 1.0)
    bc /= bc.sum()
    return float(np.linalg.norm(bc @ P - x))


__all__ = ["cut_between", "cut_curve", "insert_point", "split_triangles", "to_boundary"]
