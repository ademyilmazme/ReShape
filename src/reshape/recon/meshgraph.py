"""Edge table of a triangle mesh: dihedral angles, convexity, aspect ratio, adjacency."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class EdgeTable:
    """Interior (two-triangle) mesh edges and per-triangle quantities.

    ``alpha`` is the unsigned dihedral angle in radians: the angle between the unit normals
    of the two triangles (0 = coplanar). ``sign`` is +1 for a convex and -1 for a concave
    edge (outward normals; 0 if the triangles are coplanar).
    """

    vertices: np.ndarray
    triangles: np.ndarray
    edges: np.ndarray  # (E, 2) sorted vertex pairs
    tri: np.ndarray  # (E, 2) triangle indices
    tri_normal: np.ndarray  # (m, 3)
    tri_area: np.ndarray  # (m,)
    alpha: np.ndarray  # (E,)
    sign: np.ndarray  # (E,)
    length: np.ndarray  # (E,)
    direction: np.ndarray  # (E, 3) unit
    aspect: np.ndarray  # (E,) larger aspect ratio of the two triangles
    midpoint: np.ndarray  # (E, 3)

    @property
    def n_edges(self) -> int:
        return len(self.edges)


def edges_of(tri: np.ndarray, m: int) -> Callable[[np.ndarray], np.ndarray]:
    """What tells the edges (rows of ``tri``, an ``EdgeTable``'s) of some of the ``m`` triangles,
    one between two of them twice: a question about a few triangles need not go through every edge
    of a large mesh."""
    owner = tri.T.ravel()
    order = np.argsort(owner, kind="stable")
    at = np.searchsorted(owner[order], np.arange(m + 1))

    def of(tris: np.ndarray) -> np.ndarray:
        first, n = at[tris], at[tris + 1] - at[tris]
        step = np.arange(int(n.sum())) - np.repeat(np.cumsum(n) - n, n)
        return order[np.repeat(first, n) + step] % max(len(tri), 1)

    return of


def members(labels: np.ndarray, also: Iterable[int] = ()) -> dict[int, np.ndarray]:
    """The triangles of every region, ascending, and none of those of ``also`` that have none: one
    sort in the place of one pass over the mesh for each of thousands of regions."""
    order = np.argsort(labels, kind="stable")
    regions, first = np.unique(labels[order], return_index=True)
    out = dict(zip(regions.tolist(), np.split(order, first)[1:], strict=True))
    return out | {r: order[:0] for r in also if r not in out}


def triangle_normals(vertices: np.ndarray, triangles: np.ndarray):
    t = vertices[triangles]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    twice_area = np.linalg.norm(n, axis=1)
    unit = np.divide(n, twice_area[:, None], out=np.zeros_like(n), where=twice_area[:, None] > 0)
    return unit, 0.5 * twice_area


def triangle_aspect(vertices: np.ndarray, triangles: np.ndarray, area: np.ndarray) -> np.ndarray:
    """Longest edge over shortest altitude (equilateral: 1.155)."""
    t = vertices[triangles]
    le = np.stack(
        [
            np.linalg.norm(t[:, 1] - t[:, 0], axis=1),
            np.linalg.norm(t[:, 2] - t[:, 1], axis=1),
            np.linalg.norm(t[:, 0] - t[:, 2], axis=1),
        ],
        axis=1,
    ).max(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        asp = le * le / (2.0 * area)
    return np.where(area > 0, asp, np.inf)


def build_edge_table(vertices: np.ndarray, triangles: np.ndarray) -> EdgeTable:
    vertices = np.asarray(vertices, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    m = len(triangles)
    he = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    owner = np.tile(np.arange(m), 3)
    key = np.sort(he, axis=1)
    uniq, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    order = np.argsort(inv, kind="stable")
    inv_s, own_s = inv[order], owner[order]
    first = np.nonzero(cnt[inv_s] == 2)[0][::2]
    tri = np.stack([own_s[first], own_s[first + 1]], axis=1)
    edges = uniq[inv_s[first]]
    nrm, area = triangle_normals(vertices, triangles)
    n0, n1 = nrm[tri[:, 0]], nrm[tri[:, 1]]
    cosang = np.clip(np.einsum("ij,ij->i", n0, n1), -1.0, 1.0)
    # arccos is inaccurate near 1; use the cross product for small angles
    cross = np.linalg.norm(np.cross(n0, n1), axis=1)
    alpha = np.arctan2(cross, cosang)
    cen = vertices[triangles].mean(axis=1)
    side = np.einsum("ij,ij->i", cen[tri[:, 1]] - cen[tri[:, 0]], n0)
    sign = np.where(alpha > 0, np.where(side < 0, 1.0, -1.0), 0.0)
    vec = vertices[edges[:, 1]] - vertices[edges[:, 0]]
    length = np.linalg.norm(vec, axis=1)
    direction = np.divide(vec, length[:, None], out=np.zeros_like(vec), where=length[:, None] > 0)
    asp = triangle_aspect(vertices, triangles, area)
    aspect = np.maximum(asp[tri[:, 0]], asp[tri[:, 1]])
    mid = 0.5 * (vertices[edges[:, 0]] + vertices[edges[:, 1]])
    return EdgeTable(
        vertices, triangles, edges, tri, nrm, area, alpha, sign, length, direction, aspect, mid
    )
