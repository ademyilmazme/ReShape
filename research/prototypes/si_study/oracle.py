"""Independent labelling oracle: triangle-triangle intersections of a fine tessellation.

Used only to *verify* the construction labels of the corpus (a case labelled ``intersecting``
must show crossing triangles that do not share a node; a ``valid`` one must show none). It
uses no OCC distance or interference algorithm, so it is independent of the kernel checkers
and of the geometric check under study. Chord error limits it to features larger than the
tessellation deflection, which is fine for labelling.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .meshing import tessellate


def _seg_tri(p0, p1, a, b, c, eps=1e-9):
    """Vectorised segment (p0,p1) vs triangle (a,b,c) (Moller-Trumbore), strict interior."""
    d = p1 - p0
    e1, e2 = b - a, c - a
    h = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = p0 - a
    u = inv * np.einsum("ij,ij->i", s, h)
    q = np.cross(s, e1)
    v = inv * np.einsum("ij,ij->i", d, q)
    t = inv * np.einsum("ij,ij->i", e2, q)
    return ok & (u > eps) & (v > eps) & (u + v < 1 - eps) & (t > eps) & (t < 1 - eps)


def _subdivide(P, F, max_edge: float):
    """Split triangles with an edge longer than ``max_edge`` (midpoint split) so that large
    planar triangles do not dominate the candidate-pair search."""
    while True:
        e = np.linalg.norm(P - np.roll(P, 1, axis=1), axis=2).max(axis=1)
        big = e > max_edge
        if not big.any() or len(P) > 400_000:
            return P, F
        Q = P[big]
        m01, m12, m20 = (Q[:, 0] + Q[:, 1]) / 2, (Q[:, 1] + Q[:, 2]) / 2, (Q[:, 2] + Q[:, 0]) / 2
        new = np.concatenate(
            [
                np.stack([Q[:, 0], m01, m20], 1),
                np.stack([m01, Q[:, 1], m12], 1),
                np.stack([m20, m12, Q[:, 2]], 1),
                np.stack([m01, m12, m20], 1),
            ]
        )
        P = np.concatenate([P[~big], new])
        F = np.concatenate([F[~big], np.tile(F[big], 4)])


def mesh_intersections(shape, lin: float, ang: float = 0.2, max_edge: float | None = None) -> dict:
    meshes = tessellate(shape, lin, ang)
    max_edge = max_edge or 20.0 * lin
    nodes, tris, face_of = [], [], []
    off = 0
    for k, m in enumerate(meshes):
        if len(m["tri"]) == 0:
            continue
        nodes.append(m["xyz"])
        tris.append(m["tri"] + off)
        face_of.append(np.full(len(m["tri"]), k, dtype=int))
        off += len(m["xyz"])
    if not tris:
        return {"n_pairs": 0, "n_tri": 0}
    X = np.vstack(nodes)
    T = np.vstack(tris)
    F = np.concatenate(face_of)
    P = X[T]  # (nt,3,3)
    P, F = _subdivide(P, F, max_edge)
    scale = float(np.ptp(X, axis=0).max()) or 1.0
    key = np.round(P.reshape(-1, 3) / (1e-7 * scale)).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    W = inv.reshape(-1, 3)
    cen = P.mean(axis=1)
    rad = np.linalg.norm(P - cen[:, None, :], axis=2).max(axis=1)
    tree = cKDTree(cen)
    rmax = float(rad.max())
    hits, example = 0, None
    for lo in range(0, len(P), 4000):
        hi = min(lo + 4000, len(P))
        lst = tree.query_ball_point(cen[lo:hi], 2.0 * rmax)
        ii = np.repeat(np.arange(lo, hi), [len(x) for x in lst])
        jj = np.concatenate([np.asarray(x, dtype=int) for x in lst]) if len(ii) else ii
        keep = jj > ii
        i, j = ii[keep], jj[keep]
        near = np.linalg.norm(cen[i] - cen[j], axis=1) <= rad[i] + rad[j]
        i, j = i[near], j[near]
        share = (W[i][:, :, None] == W[j][:, None, :]).any(axis=(1, 2))
        i, j = i[~share], j[~share]
        hit = np.zeros(len(i), dtype=bool)
        for a_, b_ in ((0, 1), (1, 2), (2, 0)):
            hit |= _seg_tri(P[i, a_], P[i, b_], P[j, 0], P[j, 1], P[j, 2])
            hit |= _seg_tri(P[j, a_], P[j, b_], P[i, 0], P[i, 1], P[i, 2])
        hits += int(hit.sum())
        if hit.any() and example is None:
            k = np.flatnonzero(hit)[0]
            example = {"faces": [int(F[i[k]]) + 1, int(F[j[k]]) + 1]}
    return {"n_pairs": hits, "n_tri": int(len(P)), "example": example}
