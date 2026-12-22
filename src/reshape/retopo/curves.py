"""Curves on the mesh for the Retopology workspace (report 34 section 4.2): the mesh point under
a view ray (``pick``), a curve between two picked mesh vertices along mesh edges (``path``) and
its smooth display form (``smooth``).

``path`` follows the **projection of the straight segment** between the two picks onto the
mesh, the curve Analysis Situs draws with ``asiAlgo_MeshProjectLine`` (recursive midpoint
subdivision of the segment, each midpoint projected to the closest mesh point; report 33
section 5 B6). A mesh point ``x`` lies on that projection exactly when some point ``p(t)`` of
the segment projects onto it, i.e. ``p(t) - x`` is along the normal ``n`` at ``x``; its distance
from the projection, measured in its tangent plane, is therefore

    delta(x) = min over t in [0, 1] of |(I - n n^T) (p(t) - x)|,

a closed-form clamped line minimum. The path is the shortest path on the mesh's edge graph
(Dijkstra, ``scipy.sparse.csgraph``) for the edge costs ``length * (1 + delta / h)`` (``delta``
at the edge's midpoint, ``h`` the median edge length): among the many equally short staircases
of mesh edges the one hugging the projected segment wins, and where the segment leaves the
region the path still exists (Analysis Situs fails when a midpoint does not project, and stops
on absolute distance thresholds). Restricted to a region it never leaves the region's
triangles. Idea only (BSD-3); no code is taken.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

from ..geometry.curvefit import fit_curve
from ..mesh.spatial import TriangleIndex
from ..recon.network import Network
from .edit import regions_at

SAMPLES_PER_EDGE = 4  # display points per mesh edge of a smoothed chain
MAX_SAMPLES = 4001


def vertex_normals(V: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Area-weighted unit vertex normals of the triangles ``T`` (zero for unused vertices)."""
    P = V[T]
    fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])  # twice the area times the normal
    idx = T.reshape(-1)
    out = np.stack([np.bincount(idx, weights=np.repeat(fn[:, k], 3), minlength=len(V))
                    for k in range(3)], axis=1)  # fmt: skip
    nr = np.linalg.norm(out, axis=1, keepdims=True)
    return np.divide(out, nr, out=np.zeros_like(out), where=nr > 0)


def _vertex(net: Network, v) -> int:
    v = int(v)
    if not 0 <= v < len(net.vertices):
        raise ValueError(f"vertex {v} is not a mesh vertex (0..{len(net.vertices) - 1})")
    return v


# -- picking ----------------------------------------------------------------------------------


def ray_hits(V: np.ndarray, T: np.ndarray, origin, direction) -> tuple[np.ndarray, np.ndarray]:
    """Triangles hit by the ray ``origin + t direction``, ``t > 0`` (both sides), and their
    ``t`` (vectorised Moller-Trumbore; ``direction`` need not be unit)."""
    o = np.asarray(origin, float).reshape(3)
    d = np.asarray(direction, float).reshape(3)
    P = V[T]
    v0 = P[:, 0]
    e1, e2 = P[:, 1] - v0, P[:, 2] - v0
    pvec = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, pvec)
    scale = np.einsum("ij,ij->i", e1, e1) + np.einsum("ij,ij->i", e2, e2)
    ok = np.abs(det) > 1e-14 * scale * float(d @ d) ** 0.5  # not parallel, not degenerate
    inv = np.divide(1.0, det, out=np.zeros_like(det), where=ok)
    s = o - v0
    u = np.einsum("ij,ij->i", s, pvec) * inv
    q = np.cross(s, e1)
    w = (q @ d) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    eps = 1e-9  # a ray through an edge hits both triangles: the nearer t decides
    hit = ok & (u >= -eps) & (w >= -eps) & (u + w <= 1.0 + eps) & (t > 0.0)
    k = np.flatnonzero(hit)
    return k, t[k]


def pick(net: Network, origin, direction) -> dict[str, Any] | None:
    """The nearest mesh point on the view ray, or ``None`` when the ray misses the mesh:
    ``triangle``, ``region``, ``point`` (mm), ``vertex`` (the hit triangle's vertex nearest the
    point), ``boundary_vertex`` (the vertex on a region boundary nearest the point within the
    hit triangle's longest edge, else ``None``) and ``topology_vertex`` (likewise among the
    junctions and corners), and ``distance`` along the ray (in ``direction``'s units)."""
    d = np.asarray(direction, float).reshape(3)
    if not (np.isfinite(d).all() and float(d @ d) > 0):
        raise ValueError("the ray direction must be a finite non-zero vector")
    o = np.asarray(origin, float).reshape(3)
    V, T = np.asarray(net.vertices, float), np.asarray(net.triangles, np.int64)
    k, t = ray_hits(V, T, o, d)
    if len(k) == 0:
        return None
    i = int(np.argmin(t))
    tri, x = int(k[i]), o + t[i] * d
    tv = T[tri]
    vertex = int(tv[np.argmin(np.linalg.norm(V[tv] - x, axis=1))])
    corners = V[tv]
    size = float(np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1).max())
    dist = np.linalg.norm(V - x, axis=1)
    near = np.flatnonzero(dist <= size)
    n_reg = regions_at(net, near)
    on = n_reg >= 2
    topo = on & ((n_reg >= 3) | np.isin(near, np.fromiter(net.corners, np.int64)))

    def nearest(mask: np.ndarray) -> int | None:
        if not mask.any():
            return None
        c = near[mask]
        return int(c[np.argmin(dist[c])])

    return {"triangle": tri, "region": int(net.labels[tri]), "point": [float(c) for c in x],
            "vertex": vertex, "boundary_vertex": nearest(on), "topology_vertex": nearest(topo),
            "distance": float(t[i])}  # fmt: skip


# -- curves along mesh edges ------------------------------------------------------------------


def projection_offset(X: np.ndarray, N: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per point ``X`` with unit normal ``N``: its distance, in its tangent plane, from the
    segment ``ab`` (zero where the segment projects onto it along the normal; module notes)."""
    s0 = a - X
    dvec = np.broadcast_to(b - a, X.shape)
    A = s0 - np.einsum("ij,ij->i", s0, N)[:, None] * N
    B = dvec - np.einsum("ij,ij->i", dvec, N)[:, None] * N
    bb = np.einsum("ij,ij->i", B, B)
    ab = np.einsum("ij,ij->i", A, B)
    t = np.clip(np.divide(-ab, bb, out=np.full_like(bb, 0.5), where=bb > 1e-30), 0.0, 1.0)
    return np.linalg.norm(A + t[:, None] * B, axis=1)


def path(net: Network, a: int, b: int, region: int | None = None) -> np.ndarray:
    """Mesh vertex ids of a curve from vertex ``a`` to vertex ``b`` along mesh edges that
    follows the projection of the segment between them onto the mesh (module notes); with
    ``region`` only along edges of that region's triangles (its interior and boundary).
    Raises ``ValueError`` when the vertices are not on the region or no path joins them."""
    a, b = _vertex(net, a), _vertex(net, b)
    V = np.asarray(net.vertices, float)
    T = np.asarray(net.triangles, np.int64)
    if region is not None:
        T = T[net.labels == int(region)]
        if len(T) == 0:
            raise ValueError(f"no region {int(region)} in the network")
    verts = np.unique(T)
    for v in (a, b):
        j = np.searchsorted(verts, v)
        if j >= len(verts) or verts[j] != v:
            where = "the mesh" if region is None else f"region {int(region)}"
            raise ValueError(f"vertex {v} is not on {where}")
    if a == b:
        return np.array([a], np.int64)
    n = len(V)
    he = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    keys = np.unique(he.min(axis=1) * n + he.max(axis=1))
    u, v = keys // n, keys % n
    N = vertex_normals(V, T)
    ne = N[u] + N[v]
    nr = np.linalg.norm(ne, axis=1, keepdims=True)
    ne = np.divide(ne, nr, out=np.zeros_like(ne), where=nr > 0)
    length = np.linalg.norm(V[v] - V[u], axis=1)
    h = float(np.median(length)) or 1.0
    delta = projection_offset(0.5 * (V[u] + V[v]), ne, V[a], V[b])
    w = np.maximum(length * (1.0 + delta / h), 1e-12 * h)  # explicit zeros are no edges
    lu, lv = np.searchsorted(verts, u), np.searchsorted(verts, v)
    g = sp.csr_matrix((w, (lu, lv)), shape=(len(verts), len(verts)))
    la, lb = int(np.searchsorted(verts, a)), int(np.searchsorted(verts, b))
    dist, pred = dijkstra(g, directed=False, indices=la, return_predecessors=True)
    if not np.isfinite(dist[lb]):
        where = "on the mesh" if region is None else f"inside region {int(region)}"
        raise ValueError(f"no path joins vertices {a} and {b} {where}")
    out = [lb]
    while out[-1] != la:
        out.append(int(pred[out[-1]]))
    return verts[np.asarray(out[::-1], np.int64)]


def smooth(net: Network, chain, tol_mm: float) -> np.ndarray:
    """The chain of mesh vertices as a smooth curve on the mesh for display ``(k, 3)``: a
    constrained least-squares cubic (``geometry.curvefit.fit_curve``, both ends held exactly)
    sampled ``SAMPLES_PER_EDGE`` times per mesh edge and projected back onto the mesh (the
    nearest point of the triangles around the chain). A chain along mesh edges departs from
    the curve it stands for by up to about half an edge (its staircase), so the fit is asked
    for no closer than that, nor closer than ``tol_mm``."""
    c = np.asarray(chain, np.int64).reshape(-1)
    if len(c) == 0:
        raise ValueError("an empty chain")
    if c.min() < 0 or c.max() >= len(net.vertices):
        raise ValueError("the chain names vertices that are not in the mesh")
    if len(c) > 1:
        c = c[np.r_[True, c[1:] != c[:-1]]]
    V = np.asarray(net.vertices, float)
    Q = V[c]
    if len(c) < 3:
        return Q.copy()
    h = float(np.median(np.linalg.norm(np.diff(Q, axis=0), axis=1)))
    fit = fit_curve(Q, max(float(tol_mm), 0.5 * h))
    if fit is None:
        return Q.copy()
    k = min(SAMPLES_PER_EDGE * (len(c) - 1) + 1, MAX_SAMPLES)
    X = fit.evaluate(np.linspace(float(fit.params[0]), float(fit.params[-1]), k))
    T = np.asarray(net.triangles, np.int64)
    ring = np.zeros(len(V), bool)
    ring[c] = True
    for _ in range(2):  # the triangles within two rings of the chain
        ring[T[ring[T].any(axis=1)]] = True
    local = T[ring[T].all(axis=1)]
    X = TriangleIndex(V, local, method="kdtree").nearest(X).point
    X[0], X[-1] = Q[0], Q[-1]
    return X


__all__ = ["path", "pick", "projection_offset", "ray_hits", "smooth", "vertex_normals"]
