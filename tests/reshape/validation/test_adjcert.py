"""S4-C (report 37): the certificate that two faces meet only on their shared edge."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder

from reshape.kernel import ShapeHandle
from reshape.kernel.trimhull import Derivatives, edge_pieces, restricted, trim_pieces
from reshape.validation.adjcert import Adjacency, separating


def _pair(shape, types):
    """The first two faces of the given surface types that share an edge, and that edge."""
    h = ShapeHandle.from_shape(shape, "t")
    ix = h.index
    for e, fs in enumerate(ix.edge_faces):
        fs = sorted(set(fs))
        if len(fs) == 2 and sorted(ix.surface_types[f] for f in fs) == sorted(types):
            return h, fs[0], fs[1], e
    raise AssertionError("no such pair")


def test_a_separating_vector_is_found_and_refused_correctly():
    g = [np.array([[1.0, 0, 0], [1, 0.2, 0]]), np.array([[0.0, 1, 0]]), np.array([[0.0, 0, 2]])]
    n, low = separating(g)
    assert (low > 0.0).all()
    assert all((x @ n > 0.0).all() for x in g)
    # opposite vectors: the origin is in their hull
    assert separating([np.array([[1.0, 0, 0]]), np.array([[-1.0, 0, 0]])]) is None


def test_a_net_restricted_to_a_part_is_the_same_surface_there():
    rng = np.random.default_rng(3)
    P = rng.normal(size=(4, 3, 4))
    P[..., 3] = 1.0 + 0.3 * rng.random((4, 3))
    Q = restricted(restricted(P, 0, 0.2, 0.7), 1, 0.4, 1.0)

    def at(N, u, v):
        def bern(n, t):
            return np.array([math.comb(n, i) * t**i * (1 - t) ** (n - i) for i in range(n + 1)])

        x = np.einsum("i,j,ijk->k", bern(3, u), bern(2, v), N)
        return x[:3] / x[3]

    for a, b in rng.random((5, 2)):
        assert np.allclose(at(Q, a, b), at(P, 0.2 + 0.5 * a, 0.4 + 0.6 * b), atol=1e-12)


@pytest.mark.parametrize("make", [lambda: BRepPrimAPI_MakeCylinder(5.0, 8.0).Shape()])
def test_the_derivative_hulls_hold_the_derivatives(make):
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.gp import gp_Pnt, gp_Vec

    h = ShapeHandle.from_shape(make(), "t")
    k = h.index.surface_types.index("cylinder")
    gu, gv = Derivatives(h, k).over((0.3, 1.1, 1.0, 4.0))
    s = BRep_Tool.Surface(h.index.face(h.index.faces[k]))
    p, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    rng = np.random.default_rng(1)
    for u, v in zip(rng.uniform(0.3, 1.1, 20), rng.uniform(1.0, 4.0, 20), strict=True):
        s.D1(float(u), float(v), p, du, dv)
        for g, d in ((gu, du), (gv, dv)):
            for n in rng.normal(size=(6, 3)):  # inside the hull: no direction separates it
                assert n @ np.array(d.Coord()) <= (g @ n).max() + 1e-9


def test_the_faces_of_a_box_meet_only_on_their_edge():
    h, i, j, e = _pair(BRepPrimAPI_MakeBox(10.0, 8.0, 6.0).Shape(), ("plane", "plane"))
    assert len(edge_pieces(h, e)) == 1
    assert {p.edge for p in trim_pieces(h, i)} == set(range(12)) & {
        n for n, fs in enumerate(h.index.edge_faces) if i in fs}  # fmt: skip
    adj = Adjacency(h, i, j, [e], [], lambda _e: 1e-7)
    whole = [tuple(s.fp.bounds) for s in adj.sides]
    ok, width = adj.certify(*whole)
    assert ok
    assert width < 1e-6


def test_a_cylinder_and_its_end_disc_meet_only_on_the_circle():
    h, i, j, e = _pair(BRepPrimAPI_MakeCylinder(5.0, 8.0).Shape(), ("plane", "cylinder"))
    adj = Adjacency(h, i, j, [e], [], lambda _e: 1e-7)
    ends = {h.index.surface_types[s.k]: s for s in adj.sides}
    c = np.concatenate([x.q for x in ends["plane"].of_edge(e)])
    p = c[len(c) // 3]  # a cell of the disc at a point of its rim, and the wall beside it
    disc = (p[0] - 0.4, p[0] + 0.4, p[1] - 0.4, p[1] + 0.4)
    t = math.atan2(p[1], p[0]) % (2 * math.pi)
    q = np.concatenate([x.q for x in ends["cylinder"].of_edge(e)])
    v = float(q[0, 1])
    found = []
    for u in (t, 2 * math.pi - t):  # the disc's frame may turn the other way
        lo, hi = sorted((v, v + (0.6 if v < 1.0 else -0.6)))
        wall = (u - 0.1, u + 0.1, lo, hi)
        cells = [disc if h.index.surface_types[s.k] == "plane" else wall for s in adj.sides]
        found.append(adj.certify(*cells))
    ok, width = min(found, key=lambda x: x[1])
    assert ok
    assert width < 1e-6
