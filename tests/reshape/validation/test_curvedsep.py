"""Cells told apart by a surface of second order: thin curved walls (report 37, S4-E)."""

import math

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.Geom import Geom_BezierSurface, Geom_CylindricalSurface
from OCC.Core.gp import gp_Ax3, gp_Pnt
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TopoDS import TopoDS_Compound

from reshape.kernel import ShapeHandle
from reshape.validation import curvedsep
from reshape.validation.hullsep import CLEAR, UNDECIDED, HullSeparation


def _basis(d, t):
    return np.stack([math.comb(d, i) * t**i * (1 - t) ** (d - i) for i in range(d + 1)], 1)


def _on(P, m=15):
    """Points of the cells ``(n, a, b, 4)`` on a grid."""
    t = np.linspace(0.0, 1.0, m)
    H = np.einsum("ai,bj,nijk->nabk", _basis(P.shape[1] - 1, t), _basis(P.shape[2] - 1, t), P)
    return (H[..., :3] / H[..., 3:]).reshape(len(P), -1, 3)


def test_the_gap_is_a_lower_bound_of_the_distance():
    rng = np.random.default_rng(5)
    n = 300
    P = []
    for a, b, lift in ((4, 3, 0.0), (3, 4, 1.0)):
        g = np.stack(np.meshgrid(np.linspace(0, 1, a), np.linspace(0, 1, b), indexing="ij"), -1)
        X = np.concatenate([np.broadcast_to(g, (n, a, b, 2)), rng.normal(0, 0.4, (n, a, b, 1))], 3)
        X = X + rng.uniform(-0.3, 0.3, (n, 1, 1, 3)) + [0, 0, lift]
        w = rng.uniform(0.5, 2.0, (n, a, b, 1))
        P.append(np.concatenate([X * w, w], 3) * 1.0)
    gap = curvedsep.quadric_gap(*P)
    A, B = _on(P[0]), _on(P[1])
    true = np.linalg.norm(A[:, :, None] - B[:, None], axis=3).min((1, 2))
    assert (gap > 0).sum() > n / 4  # it shows something
    assert (gap <= true + 1e-12).all()


def _faces(*surfaces):
    c, bb = TopoDS_Compound(), BRep_Builder()
    bb.MakeCompound(c)
    for s in surfaces:
        bb.Add(c, s)
    return ShapeHandle.from_shape(c, "wall")


def _sheet(z):
    P = TColgp_Array2OfPnt(1, 4, 1, 4)
    for i in range(4):
        for j in range(4):
            x, y = 10 * i / 3, 10 * j / 3
            up = 0.08 * (x - 5) ** 2 + 0.3 * math.sin(i + 2 * j) + z
            P.SetValue(i + 1, j + 1, gp_Pnt(x, y, up))
    return BRepBuilderAPI_MakeFace(Geom_BezierSurface(P), 1e-7).Face()


def _shell(r):
    s = Geom_CylindricalSurface(gp_Ax3(), r)
    return BRepBuilderAPI_MakeFace(s, 0.2, 2.8, 0.0, 30.0, 1e-7).Face()


@pytest.mark.parametrize(("a", "b", "cm", "most"), [
    (_sheet(0.0), _sheet(0.003), 1e-3, 20_000),  # planes alone needed 50 000
    (_shell(5.0), _shell(5.003), 1e-3, 500),
    (_shell(5.0), _shell(5.0001), 1e-5, 2_000),  # ... and left this one open after 100 000
])  # fmt: skip
def test_a_thin_curved_wall_needs_few_cells(a, b, cm, most):
    st, info = HullSeparation(_faces(a, b)).pair(0, 1, cm, time_cap_s=30, work_cap=200_000)
    assert st == CLEAR, info
    assert info["quadrics"] > 0
    assert info["work"] < most


def test_a_wall_thinner_than_the_margin_or_crossed_is_not_clear():
    for h in (_faces(_shell(5.0), _shell(5.0005)), _faces(_sheet(0.0), _sheet(0.0))):
        st, _ = HullSeparation(h).pair(0, 1, 1e-3, time_cap_s=30, work_cap=100_000)
        assert st == UNDECIDED
