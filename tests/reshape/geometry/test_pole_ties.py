"""Ties of a pole net: closed sides, collapsed sides and the smooth knots inside a face."""

import numpy as np
import pytest
import scipy.sparse as sp
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)

from reshape.geometry.bcurve import Curve
from reshape.geometry.bspline import Patch
from reshape.geometry.nets import SUBSTITUTIONS, _resolved, clamped, curve_ties, pole_ties
from reshape.kernel import ShapeHandle
from reshape.kernel.convert import nurbs_convert

SOLIDS = {
    "cylinder": lambda: BRepPrimAPI_MakeCylinder(5.0, 9.0),
    "sphere": lambda: BRepPrimAPI_MakeSphere(6.0),
    "torus": lambda: BRepPrimAPI_MakeTorus(9.0, 3.0),
    "cone": lambda: BRepPrimAPI_MakeCone(5.0, 0.0, 9.0),
}


def _full_knots(knots, p):
    x, times = np.unique(knots, return_counts=True)
    return x[(times >= p) & (x > knots[p]) & (x < knots[-p - 1])]


def _crease_deg(patch: Patch) -> float:
    """Largest turn of the normal across the inner knot lines of full multiplicity and across the
    seam of a closed side."""
    worst = 0.0
    for axis in (0, 1):
        knots, p = ((patch.uknots, patch.p), (patch.vknots, patch.q))[axis]
        lo, hi = (patch.u_range, patch.v_range)[axis]
        a, b = (patch.u_range, patch.v_range)[1 - axis]
        s = np.linspace(a, b, 23)[1:-1]
        h = 1e-7 * (hi - lo)
        sides = [(x - h, x + h) for x in _full_knots(knots, p)]
        first, last = np.take(patch.poles, 0, axis), np.take(patch.poles, -1, axis)
        if np.abs(first - last).max() < 1e-9:
            sides.append((hi - h, lo + h))
        for pair in sides:
            n = [patch.tangent_normals(*((np.full_like(s, x), s) if axis == 0 else
                                         (s, np.full_like(s, x)))) for x in pair]  # fmt: skip
            c = np.clip(np.einsum("ij,ij->i", *n), -1.0, 1.0)
            worst = max(worst, float(np.degrees(np.arccos(np.nanmin(c)))))
    return worst


@pytest.fixture(params=sorted(SOLIDS))
def round_patch(request) -> Patch:
    model = nurbs_convert(ShapeHandle.from_shape(SOLIDS[request.param]().Shape(), "t"))
    return next(p for p in model.patches if p.p == 2)


@pytest.mark.parametrize("degree", [None, 3])
def test_a_smooth_knot_stays_smooth_under_any_move(round_patch, degree):
    patch = round_patch if degree is None else clamped(round_patch, degree, degree)
    ties, rng = pole_ties(patch), np.random.default_rng(3)
    moved = patch.poles + 0.05 * rng.normal(size=patch.poles.shape)
    assert _crease_deg(patch.with_poles(moved)) > 0.5  # poles on their own crease the face
    x = 0.05 * rng.normal(size=(ties.n, 3))
    tied = patch.with_poles(patch.poles + (ties.matrix @ x).reshape(patch.poles.shape))
    assert _crease_deg(tied) < 1e-3


def test_an_affine_map_is_a_move_of_the_unknowns(round_patch):
    patch = clamped(round_patch, 3, 3)
    ties, rng = pole_ties(patch), np.random.default_rng(4)
    A, b = 0.1 * rng.normal(size=(3, 3)), rng.normal(size=3)
    d = patch.poles.reshape(-1, 3) @ A.T + b
    assert np.abs(ties.matrix @ ties.reduce(d) - d).max() < 1e-12
    T = ties.matrix.toarray()
    assert np.abs(T.sum(axis=1) - 1.0).max() < 1e-12
    assert T.min() >= 0.0


def _folded(turn: float) -> Patch:
    """A bilinear-by-arc sheet of two quadratic pieces that meet at ``turn`` radians."""
    x = np.array([[0.0, 0.0], [1.0, 0.3], [2.0, 0.4]])
    d = np.array([1.0, 0.1]) / np.hypot(1.0, 0.1)
    c, s = np.cos(turn), np.sin(turn)
    e = np.array([c * d[0] - s * d[1], s * d[0] + c * d[1]])
    rows = np.array([*x, x[2] + 0.7 * e, x[2] + 1.5 * e + [0.0, 0.2]])
    P = np.stack([np.c_[rows, np.zeros(5)], np.c_[rows, np.full(5, 2.0)]], axis=1)
    k = np.array([0.0, 0, 0, 1, 1, 2, 2, 2])
    return Patch(P, np.ones((5, 2)), k, np.array([0.0, 0, 1, 1]), 2, 1)


def test_a_crease_of_the_reference_stays_free():
    assert pole_ties(_folded(0.0)).n == 8  # the two poles on the knot line follow
    assert pole_ties(_folded(0.05)).n == 10
    assert pole_ties(_folded(np.pi)).n == 10  # in line, and turned back on itself


def test_curves_have_the_same_ties():
    k = np.array([0.0, 0, 0, 1, 1, 2, 2, 2])
    smooth = _folded(0.0).poles[:, 0]
    ties = curve_ties(Curve(smooth, np.ones(5), k, 2))
    x = np.random.default_rng(5).normal(size=(ties.n, 3))
    a, b, c = (smooth + ties.matrix @ x)[1:4]
    assert ties.n == 4
    assert np.linalg.norm(np.cross(b - a, c - b)) < 1e-12
    assert curve_ties(Curve(_folded(0.05).poles[:, 0], np.ones(5), k, 2)).n == 5
    closed = Curve(np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 0]]),
                   np.ones(5), k, 2)  # fmt: skip
    first, last = curve_ties(closed).matrix.toarray()[[0, -1]]
    assert np.array_equal(first, last)


@pytest.mark.parametrize("chain", [1, 2, SUBSTITUTIONS, 40])
def test_poles_between_poles_that_depend_themselves(chain):
    """``chain`` poles in a row, each in the middle of its neighbours' line: where smooth lines
    cross two depend on each other's neighbours, on a net of degree one all of them do. However
    long the row, every pole is the combination of the two free ends that a dense solve gives."""
    n = chain
    a = np.full(n, 0.4)  # the share of the neighbour before
    on_out = sp.csr_array(np.diag(a[1:], -1) + np.diag(1.0 - a[:-1], 1))
    if chain <= SUBSTITUTIONS:  # one way only, as where two lines cross
        on_out = sp.csr_array(np.diag(a[1:], -1))
    on_free = sp.csr_array(
        np.column_stack(
            [np.where(np.arange(n) == 0, a, 0.0), np.where(np.arange(n) == n - 1, 1.0 - a, 0.0)]
        )
    )
    got = _resolved(on_out, on_free).toarray()
    want = np.linalg.solve(np.eye(n) - on_out.toarray(), on_free.toarray())
    assert np.abs(got - want).max() < 1e-12
