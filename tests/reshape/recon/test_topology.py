"""Mesh topology stage (1.4): chains between junctions, closed gaps, pruned dangling lines."""

from __future__ import annotations

import numpy as np
from rsbench import occ_utils as ou
from rsbench.synth.generate import generate_part

from reshape.recon.edges import INTERIOR, SHARP, classify_ta
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.topology import chains_of, extract


def _box(n: int = 6, size=(30.0, 20.0, 10.0)):
    """A box with an n x n grid of quads (two triangles each) on every face, outward wound;
    the face index of every triangle."""
    index: dict[tuple, int] = {}
    V: list = []
    T, F = [], []

    def vid(p):
        key = tuple(np.round(p, 9))
        if key not in index:
            index[key] = len(V)
            V.append(p)
        return index[key]

    size = np.asarray(size, float)
    for f, (axis, side) in enumerate((a, s) for a in range(3) for s in (0, 1)):
        u, v = [k for k in range(3) if k != axis]
        if side == 0:
            u, v = v, u  # outward: (u, v, normal) right-handed
        for i in range(n):
            for j in range(n):
                q = []
                for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    p = np.zeros(3)
                    p[axis] = side * size[axis]
                    p[u] = (i + di) / n * size[u]
                    p[v] = (j + dj) / n * size[v]
                    q.append(vid(p))
                T += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
                F += [f, f]
    V, T = np.array(V), np.array(T)
    n_out = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    c = V[T].mean(axis=1) - size / 2
    flip = (n_out * c).sum(1) < 0
    T[flip] = T[flip][:, [0, 2, 1]]
    return build_edge_table(V, T), np.array(F)


def test_a_box_has_six_regions_twelve_chains_and_eight_junctions():
    table, _ = _box()
    topo = extract(table, tol_mm=0.025)
    assert topo.n_regions == 6
    assert len(topo.chains) == 12
    assert len(topo.junctions) == 8
    assert not topo.open.any()


def test_a_gap_in_a_crease_is_closed():
    table, face = _box(12)  # 12 segments per box edge: both pieces stay crease chains
    labels = np.asarray(classify_ta(table)).copy()
    # remove two consecutive crease edges of one box edge: the two faces would leak into one
    crease = np.flatnonzero(labels == SHARP)
    k = crease[np.argsort(table.midpoint[crease, 0])][len(crease) // 2]
    a = table.edges[k]
    nxt = [e for e in crease if e != k and len(set(table.edges[e]) & set(a)) == 1
           and abs(table.direction[e] @ table.direction[k]) > 0.99][0]  # fmt: skip
    labels[[k, nxt]] = INTERIOR
    topo = extract(table, tol_mm=0.025, labels=labels)
    assert topo.closed_gaps >= 1
    assert topo.n_regions == 6
    # every region lies on one face of the box
    for r in range(topo.n_regions):
        assert len(np.unique(face[topo.regions == r])) == 1


def test_a_dangling_line_inside_a_face_bounds_nothing():
    table, _ = _box()
    labels = np.asarray(classify_ta(table)).copy()
    # a short crease line in the middle of a face (not touching its boundary)
    inner = np.flatnonzero(labels == INTERIOR)
    mid = table.midpoint[inner]
    k = inner[np.argmin(np.linalg.norm(mid - mid.mean(axis=0) - [0, 0, 0], axis=1))]
    labels[k] = SHARP
    topo = extract(table, tol_mm=0.025, labels=labels)
    assert topo.n_regions == 6
    assert topo.open[k] or not topo.cut[k]


def test_chains_of_a_fillet_block_meet_at_junctions():
    m = ou.tessellate(generate_part("block_fillets", 0).shape, 0.05, 0.5)
    table = build_edge_table(np.asarray(m.vertices, float), m.triangles)
    topo = extract(table, tol_mm=0.025)
    assert topo.n_regions == 10  # six planes, four fillets
    deg = np.bincount(table.edges[topo.cut].ravel(), minlength=len(table.vertices))
    for ch in chains_of(table, topo.cut):
        ends = {int(v) for v in table.edges[ch[[0, -1]]].ravel()}
        assert all(deg[v] != 1 for v in ends)  # no chain ends inside a face
