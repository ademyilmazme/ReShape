# ruff: noqa: PT018, PT011
"""Gaun et al. (2014) morph on a B-Rep: lexicographic edge-first solve, Gaun's truncation, the
edge-curve morph with refinement on measured error, shared boundaries, Eq. (21) accuracy."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from reshape.core.config import Mode3Options
from reshape.core.tolerance import InputCharacteristics, ToleranceContext, ToleranceSpec
from reshape.geometry.bcurve import Curve
from reshape.geometry.bspline import Patch
from reshape.kernel import ShapeHandle
from reshape.kernel.convert import EdgeCurve, edge_samples, nurbs_convert
from reshape.morph.associate import NodeTargets, associate
from reshape.morph.edges import morph_edge
from reshape.morph.solve import FLT_EPSILON, design, gaun_rcond, lexlsq, lsqi, second_differences
from reshape.morph.transfer import run_transfer
from reshape.validation.morph_accuracy import measure_morph_accuracy

RNG = np.random.default_rng(7)


def test_lexlsq_meets_feasible_boundary_equations_and_fits_the_data_in_their_null_space():
    n = 12
    C = RNG.normal(size=(5, n))
    x_true = RNG.normal(size=(n, 3))
    d = C @ x_true
    A = RNG.normal(size=(40, n))
    B = A @ x_true + 0.01 * RNG.normal(size=(40, 3))
    x, info = lexlsq([(C, d)], A, B)
    assert np.abs(C @ x - d).max() < 1e-10  # the boundary equations come first, exactly
    # among all x with C x = d it is the data's least-squares solution (Gaun Eq. 38)
    _, _, vt = np.linalg.svd(C)
    N = vt[5:].T
    y = np.linalg.lstsq(A @ N, B - A @ x, rcond=None)[0]
    assert np.abs(N @ y).max() < 1e-8 and info["levels"][0]["rank"] == 5


def test_a_pole_the_boundary_barely_sees_is_left_to_the_data():
    """Gaun solves the edge control points from the edges and the rest from the data (Eq. 38).
    A pole whose basis barely touches the boundary (1e-5) is not an edge control point: the
    boundary does not drive it to a large value to remove a 1e-6 mm inconsistency."""
    C = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 1e-5], [0.0, 1.0, 0.0]])
    d = np.array([[0.1, 0, 0], [0.1 + 1e-6, 0, 0], [0.2, 0, 0]])
    R = np.eye(3)
    QB = np.array([[0.1, 0, 0], [0.2, 0, 0], [0.05, 0, 0]])
    x_all, _ = lexlsq([(C, d)], R, QB, rcond=1e-12)  # every pole a boundary pole
    x_b, info = lexlsq([(C, d)], R, QB, rcond=1e-12, cols1=np.array([True, True, False]))
    assert abs(x_all[2, 0] - 0.05) > 1e-3  # pushed away from its data
    assert abs(x_b[2, 0] - 0.05) < 1e-12 and info["levels"][0]["boundary_poles"] == 2


def test_a_prior_fills_the_directions_nothing_determines():
    C = np.array([[1.0, 0.0]])
    d = np.array([[0.3, 0.0, 0.0]])
    R = np.zeros((0, 2))
    x0, _ = lexlsq([(C, d)], R, np.zeros((0, 3)))
    x1, _ = lexlsq([(C, d)], R, np.zeros((0, 3)), prior=np.array([[0.2, 0, 0], [0.25, 0, 0]]))
    assert x0[1, 0] == 0.0 and x1[1, 0] == pytest.approx(0.25) and x1[0, 0] == pytest.approx(0.3)


def test_gaun_truncation_rule():
    assert gaun_rcond(1001) == pytest.approx(1000 * 2.0**-23) and FLT_EPSILON == 2.0**-23
    assert gaun_rcond(1) == 1e-8  # the floor


def _line_edge(n_nodes: int, field) -> tuple[EdgeCurve, np.ndarray, np.ndarray, np.ndarray]:
    c = Curve(np.array([[0.0, 0, 0], [10.0, 0, 0]]), np.ones(2), np.array([0, 0, 10, 10.0]), 1)
    ec = EdgeCurve(0, c, 0.0, 10.0, 0, 1)
    t = np.linspace(0.0, 10.0, n_nodes + 2)[1:-1]
    U = field(c.evaluate(t))
    d_v = field(c.evaluate(np.array([0.0, 10.0])))
    return ec, t, U, d_v


def test_a_line_keeps_its_two_poles_under_a_linear_field():
    ec, t, U, d_v = _line_edge(9, lambda P: 1e-3 * P + [0.01, 0.02, 0.0])
    em = morph_edge(ec, t, U, d_v, None, 0.005, 6)
    assert em.info["rounds"] == 0 and em.nominal.n == 2 and em.info["eq21_max_mm"] < 1e-12


def test_a_line_bends_only_after_the_measured_error_asks_for_it():
    """Gaun keeps the degree and knots; a converted line cannot follow a bending field, so the
    edge is raised to degree 3 (and split) until Eq. (21) is within the fitting budget; the
    vertex displacements stay exact at the ends (Eq. 10)."""
    def bend(P):
        return np.c_[np.zeros(len(P)), np.zeros(len(P)), 0.002 * (P[:, 0] - 5.0) ** 2]

    ec, t, U, d_v = _line_edge(21, bend)
    em = morph_edge(ec, t, U, d_v, None, 0.005, 6)
    assert em.info["rounds"] >= 1 and em.nominal.p == 3
    assert em.info["eq21_max_mm"] <= 0.005
    assert np.abs(em.at(np.array([0.0, 10.0])) - d_v).max() < 1e-12


@pytest.fixture(scope="module")
def bent_part():
    box = BRepPrimAPI_MakeBox(gp_Pnt(-20, -15, -10), 40.0, 30.0, 20.0).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -12), gp_Dir(0, 0, 1)), 6.0, 24.0).Shape()
    model = nurbs_convert(ShapeHandle.from_shape(BRepAlgoAPI_Cut(box, hole).Shape(), "p"))
    rows = []
    for k, p in enumerate(model.patches):  # dense samples of every face as nodes
        uu, vv = np.meshgrid(np.linspace(*p.u_range, 9), np.linspace(*p.v_range, 9))
        rows.append(p.evaluate(uu.ravel(), vv.ravel()))
    X = np.unique(np.round(np.vstack(rows), 9), axis=0)
    on = associate(model, X, holdout_fraction=0.0, seed=0, max_mm=0.5).nearest < 1e-6
    X = X[on]  # grid points inside the hole are not on the part
    U = np.c_[np.zeros(len(X)), np.zeros(len(X)), 1e-4 * X[:, 0] ** 2]  # bending, not affine
    a = associate(model, X, holdout_fraction=0.2, seed=0, max_mm=0.5)
    tr = run_transfer(model, a, U, Mode3Options(), target_mm=0.05)
    return model, a, X, U, tr


def test_faces_meet_on_their_shared_edges_after_a_non_affine_morph(bent_part):
    """Shared boundaries first: both faces of every edge follow the one morphed edge curve, so
    their gap stays within the boundary budget (the reference gap is zero)."""
    model, _, _, _, tr = bent_part
    worst = 0.0
    for es in edge_samples(model, 41):
        p0 = tr.morphed[es.f0].evaluate(es.uv0[:, 0], es.uv0[:, 1])
        p1 = tr.morphed[es.f1].evaluate(es.uv1[:, 0], es.uv1[:, 1])
        worst = max(worst, float(np.linalg.norm(p0 - p1, axis=1).max()))
    assert worst <= 0.25 * 0.05 and tr.info["boundary_residual_max_mm"] <= 0.25 * 0.05


def test_eq21_is_within_the_fitting_budget_at_training_nodes(bent_part):
    _, _, _, _, tr = bent_part
    assert tr.info["eq21_training_max_mm"] <= 0.5 * 0.05
    assert tr.info["edges"]["eq21_max_mm"] <= 0.5 * 0.05


def test_eq21_does_not_count_tangential_sliding():
    """Points slid along the result surface are at distance 0 from it (Eq. 21), while the
    fixed-parameter residual sees the slide; only the first is judged."""
    cyl = ShapeHandle.from_shape(BRepPrimAPI_MakeCylinder(5.0, 10.0).Shape(), "c")
    ang = np.linspace(0.1, 6.0, 30)
    on = np.c_[5.0 * np.cos(ang), 5.0 * np.sin(ang), np.full(30, 5.0)]
    slid = np.c_[5.0 * np.cos(ang + 0.01), 5.0 * np.sin(ang + 0.01), np.full(30, 5.0)]
    slide = np.linalg.norm(slid - on, axis=1)
    t = NodeTargets(slid, slid, slide, slide, slide, np.zeros(30))
    tc = ToleranceContext.from_spec(ToleranceSpec.tier("standard"),
                                    InputCharacteristics(10.0, 20.0))  # fmt: skip
    acc = measure_morph_accuracy(cyl, cyl, t, np.zeros(30, bool), tc)
    assert acc.combined.upper_mm < 1e-9 and acc.verdict.value == "pass"
    assert acc.fixed_residual["training"] == pytest.approx(slide.max())


def test_a_single_node_near_the_end_of_a_quadratic_edge_does_not_blow_it_up():
    """SimJEB 248: a 0.74 mm degree-2 edge with one node near its end set its middle pole by a
    basis value near zero (27.75 mm). The pole the node does not see gets an artificial sample
    from the local field, so the edge stays at the size of the data."""
    c = Curve(np.array([[0.0, 0, 0], [0.37, 0.05, 0], [0.74, 0, 0]]), np.ones(3),
              np.array([0, 0, 0, 0.74, 0.74, 0.74]), 2)  # fmt: skip
    ec = EdgeCurve(0, c, 0.0, 0.74, 0, 1)
    d_v = np.array([[0.1, 0, 0], [0.12, 0, 0]])
    t = np.array([0.003])
    U = np.array([[0.1001, 0.0003, 0.0]])

    def field(P):
        return np.c_[0.1 + 0.02 * P[:, 0] / 0.74, np.zeros(len(P)), np.zeros(len(P))]

    em = morph_edge(ec, t, U, d_v, field, 0.025, 6)
    assert np.linalg.norm(em.at(np.linspace(0, 0.74, 41)), axis=1).max() < 0.2


def test_extending_a_patch_domain_keeps_the_surface():
    from reshape.geometry.bspline import Patch, _collocation_matrix, _homogeneous, extend_domain

    rng = np.random.default_rng(0)
    p = Patch(rng.normal(size=(5, 4, 3)), rng.uniform(0.5, 2, size=(5, 4)),
              np.array([0, 0, 0, 0, 0.4, 1, 1, 1, 1.0]), np.array([0, 0, 0, 0.5, 1, 1, 1.0]), 3, 2)
    e = extend_domain(p, -0.03, 1.0, 0.0, 1.04)
    assert e.u_range == (-0.03, 1.0) and e.v_range == (0.0, 1.04)
    u, v = np.linspace(-0.03, 1, 30), np.linspace(0, 1.04, 30)

    def ev(pt):  # extrapolating evaluation (no clipping)
        h = np.einsum("ai,bj,ijc->abc", _collocation_matrix(pt.uknots, pt.p, u),
                      _collocation_matrix(pt.vknots, pt.q, v), _homogeneous(pt))
        return h[..., :3] / h[..., 3:]

    assert np.abs(ev(p) - ev(e)).max() < 1e-12


def test_an_unreachable_boundary_budget_does_not_sacrifice_the_data():
    """A 3 x 3 net cannot follow a wiggling trimming boundary within the budget. Raising the
    multiplier to its cap spends the net on the boundary it misses anyway and leaves the data
    (SimJEB 148 face 306 at 0.05 mm: 0.77 mm against 0.048 mm at 0.10 mm). The solve keeps the
    multiplier whose worst error in units of the budgets is smallest; a tighter target tries
    the same solutions, so it does no worse."""
    rng = np.random.default_rng(3)
    g = np.linspace(0.0, 1.0, 3)
    X, Y = np.meshgrid(10.0 * g, 10.0 * g, indexing="ij")
    knots = np.r_[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    patch = Patch(np.stack([X, Y, np.zeros((3, 3))], -1), np.ones((3, 3)), knots, knots, 2, 2)

    def field(uv):
        return np.c_[0.1 * uv[:, 0] ** 2, 0.05 * uv[:, 1], 0.1 * uv[:, 0] * uv[:, 1]]

    uv = rng.uniform(0.1, 0.9, (150, 2))
    t = np.linspace(0.0, 1.0, 41)
    buv = np.c_[t, 0.05 + 0.9 * t]  # a trimming curve across the patch
    d = field(buv) + 0.015 * np.sin(10 * np.pi * t)[:, None] * np.array([0.0, 0.0, 1.0])
    A, C, U = design(patch, uv), design(patch, buv).toarray(), field(uv)
    res = {}
    for target in (0.10, 0.05):
        fit, bnd = 0.5 * target, 0.125 * target
        kw = dict(prior=None, fit_sigma=0.5 * fit, bnd_disc=bnd, n_rows=len(uv),
                  S=second_differences(3, 3))  # fmt: skip
        x, info = lsqi(A, U, C, d, **kw, fit_lim=fit, n_fit=len(uv))
        x_cap, _ = lsqi(A, U, C, d, **kw)  # the lexicographic limit
        res[target] = [float(np.linalg.norm(M @ y - V, axis=1).max())
                       for y in (x, x_cap) for M, V in ((A, U), (C, d))]  # fmt: skip
        assert info["boundary_infeasible"]
    data, bnd_res, data_cap, bnd_cap = res[0.10]
    assert data_cap > 0.05 >= data  # the cap left the fitting budget; the selection does not
    assert bnd_res <= bnd_cap + 1e-3  # for no worse boundary
    assert res[0.05][0] <= data + 1e-9  # the tighter target ends no worse


def test_lsqi_reduces_the_multiplier_independent_rows_exactly():
    """Each rung solves [A / sigma; sqrt(lam) C] from the data rows' triangle (factored once)
    and the boundary rows' triangle: the solution is the stacked system's (TSVD, same cut)."""
    import scipy.sparse as sp

    from reshape.morph.solve import lstsq_tsvd

    rng = np.random.default_rng(11)
    n, m, c = 18, 400, 60
    A = sp.random(m, n, density=0.3, random_state=3, format="csr")
    C = rng.normal(size=(c, n))
    x_true = rng.normal(size=(n, 3))
    B = A @ x_true + 0.01 * rng.normal(size=(m, 3))
    d = C @ x_true + 0.05 * rng.normal(size=(c, 3))
    sigma, bnd = 0.01, 0.002
    x, info = lsqi(A, B, C, d, prior=None, fit_sigma=sigma, bnd_disc=bnd, n_rows=m)
    assert info["rounds"] > 2
    s = np.sqrt(info["multiplier"])
    M = np.vstack([A.toarray() / sigma, s * C])
    ref, _ = lstsq_tsvd(M, np.vstack([B / sigma, s * d]), gaun_rcond(m + c))
    assert np.abs(x - ref).max() < 1e-9


def _faces_along_x(field, spacing: float = 1.0):
    """Training nodes of two faces meeting at the x axis (the plane z = 0 on y > 0 and the
    plane y = 0 on z < 0), on a grid of ``spacing`` offset by 0.4 spacing from the edge."""
    x = np.arange(0.0, 10.0 + 1e-9, spacing)
    off = (np.arange(3) + 0.4) * spacing
    a = np.array([[xi, o, 0.0] for xi in x for o in off])
    b = np.array([[xi, 0.0, -o] for xi in x for o in off])
    P = np.vstack([a, b])
    return P, field(P)


def _bulge(P):  # displacement along the edge, zero at its vertices
    return np.c_[np.zeros(len(P)), np.zeros(len(P)), 0.1 * np.sin(np.pi * P[:, 0] / 10.0)]


def test_an_edge_without_nodes_takes_its_displacement_from_the_adjacent_face_nodes():
    """No FE node lies on the edge (the mesh does not resolve it): without the adjacent faces'
    nodes the edge keeps its vertices' displacement (0 here) and the faces, which follow their
    edges, would miss their own nodes next to it by 0.1 mm; with them it follows the field."""
    from reshape.morph.edges import band_samples

    ec, _, _, d_v = _line_edge(1, _bulge)
    P, Up = _faces_along_x(_bulge)
    t0 = np.zeros(0)
    tb, Ub, wb, info = band_samples(ec.curve, ec.a, ec.b, t0, P, Up)
    assert 0.5 < info["band_spacing_mm"] <= 1.0  # the grid, or the nearer pair across the edge
    assert len(tb) and np.abs(Ub - _bulge(ec.curve.evaluate(tb))).max() < 1e-12  # first row only
    s = info["band_spacing_mm"]
    assert wb.max() == 1.0 and np.all(np.minimum(tb, 10.0 - tb) > s)  # none next to a vertex
    bare = morph_edge(ec, t0, np.zeros((0, 3)), d_v, None, 0.005, 6)
    band = morph_edge(ec, t0, np.zeros((0, 3)), d_v, None, 0.005, 6, (P, Up))
    mid = np.array([5.0])
    assert np.abs(bare.at(mid)).max() < 1e-12
    assert np.abs(band.at(mid) - _bulge(ec.curve.evaluate(mid))).max() < 0.005
    assert np.abs(band.at(np.array([0.0, 10.0])) - d_v).max() < 1e-12  # vertices stay exact


def test_an_edge_with_dense_nodes_is_unchanged_by_the_adjacent_face_nodes():
    from reshape.morph.edges import band_samples

    ec, t, U, d_v = _line_edge(39, _bulge)  # a node every 0.25 mm on the edge
    P, Up = _faces_along_x(_bulge)
    assert band_samples(ec.curve, ec.a, ec.b, t, P, Up)[3]["n_band"] == 0
    own = morph_edge(ec, t, U, d_v, None, 0.005, 6)
    both = morph_edge(ec, t, U, d_v, None, 0.005, 6, (P, Up))
    assert both.nominal.n == own.nominal.n and np.array_equal(both.disp, own.disp)


def test_face_node_displacements_are_carried_to_the_edge_by_the_gradient():
    """A field that changes across the edge: a node one row off the edge moves differently
    from the edge; the displacement gradient carries it to its foot on the edge exactly for
    an affine field."""
    from reshape.morph.edges import band_samples

    G = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.02, -0.03]])

    def field(P):
        return P @ G.T

    ec, _, _, _ = _line_edge(1, field)
    P, Up = _faces_along_x(field)
    tb, Ub, _, _ = band_samples(ec.curve, ec.a, ec.b, np.zeros(0), P, Up)
    off = np.abs(Ub - field(ec.curve.evaluate(tb))).max()
    assert off > 1e-3  # zeroth order: the row's own displacement
    tb, Ub, _, _ = band_samples(ec.curve, ec.a, ec.b, np.zeros(0), P, Up,
                                grad=lambda Q: np.broadcast_to(G, (len(Q), 3, 3)))
    assert np.abs(Ub - field(ec.curve.evaluate(tb))).max() < 1e-12


def test_a_large_net_is_solved_sparsely_with_the_same_result(monkeypatch):
    """The sparse normal equations against the dense factorisation on 20 x 20 poles, with a hole
    in the data and a trimming curve inside the face."""
    import reshape.morph.solve as solve
    from reshape.geometry.bspline import Patch
    from reshape.geometry.nets import design, second_differences

    n = 20
    x = np.linspace(0, 50, n)
    poles = np.stack([*np.meshgrid(x, x, indexing="ij"), np.zeros((n, n))], axis=-1)
    knots = np.r_[[0.0] * 3, np.linspace(0, 1, n - 2), [1.0] * 3]
    patch = Patch(poles, np.ones((n, n)), knots, knots, 3, 3)
    uv = np.random.default_rng(0).uniform(size=(1500, 2))
    uv = uv[~((uv[:, 0] > 0.6) & (uv[:, 1] > 0.6))]
    t = np.linspace(0, 2 * np.pi, 201)
    rim = np.c_[0.4 + 0.2 * np.cos(t), 0.5 + 0.2 * np.sin(t)]

    def field(q):
        return 0.2 * np.c_[np.sin(5 * q[:, 0]), q[:, 1] ** 2, np.cos(4 * q[:, 0] * q[:, 1])]

    def run():
        return solve.lsqi(design(patch, uv), field(uv), design(patch, rim).toarray(), field(rim),
                          prior=np.zeros((n * n, 3)), fit_sigma=0.025, bnd_disc=1e-3,
                          n_rows=len(uv), S=second_differences(n, n))  # fmt: skip

    dense, info = run()
    monkeypatch.setattr(solve, "LARGE", 1)
    sparse, info_s = run()
    assert info["multiplier"] == info_s["multiplier"]
    assert info["boundary_max_mm"] <= 1e-3
    assert np.abs(sparse - dense).max() < 1e-5  # mm


def test_the_field_of_the_nodes_and_its_gradient_agree_with_one_weighted_fit_per_point():
    """All points at once against a least-squares fit per point, neighbours along a line (fewer
    directions, more neighbours) included."""
    from reshape.morph.solve import CLAMP_FLOOR_MM, CORRECTIONS, SUPPORT, local_affine_field

    rng = np.random.default_rng(7)
    line = np.c_[np.linspace(0, 30, 60), np.full(60, 40.0), np.zeros(60)]
    P = np.vstack([rng.uniform(0, 20, (300, 3)), line])
    V = 0.05 * np.c_[np.sin(P[:, 0] / 5), P[:, 1] / 20, np.cos(P[:, 2] / 7)]

    def one(q: np.ndarray, W: np.ndarray, slope: bool = False) -> np.ndarray:
        r = np.linalg.norm(P - q, axis=1)
        for n in (16, 64):
            near = np.argsort(r)[:n]
            w = (1.0 - (r[near] / r[near].max()) ** 2 / SUPPORT) ** 2
            c = np.average(P[near], axis=0, weights=w)
            A = np.sqrt(w)[:, None] * (P[near] - c)
            s = np.linalg.svd(A, compute_uv=False)
            if s[1] >= 1e-3 * s[0]:
                break
        mean = np.average(W[near], axis=0, weights=w)
        g = np.linalg.lstsq(A, np.sqrt(w)[:, None] * (W[near] - mean), rcond=1e-3)[0]
        if slope:
            return g.T
        lo, hi = V[near].min(axis=0), V[near].max(axis=0)
        widen = np.maximum(hi - lo, CLAMP_FLOOR_MM)
        return np.clip(mean + (q - c) @ g, lo - widen, hi + widen)

    W = V
    for _ in range(CORRECTIONS):
        W = W + V - np.array([one(p, W) for p in P])
    f = local_affine_field(P, V)
    Q = np.vstack([rng.uniform(0, 20, (40, 3)), line[::7] + [0.0, 0.05, 0.0]])
    assert np.abs(f(Q) - np.array([one(q, W) for q in Q])).max() < 1e-12
    assert np.abs(f.gradient(Q) - np.array([one(q, W, True) for q in Q])).max() < 1e-12


def test_the_field_of_the_nodes_follows_a_wave_between_them():
    """A wave of 3 mm over 20 spacings of the nodes: one equally weighted fit was 0.40 mm off at
    them and 0.22 mm between them."""
    from reshape.morph.solve import local_affine_field

    x, y = np.meshgrid(np.arange(0.0, 60.0), np.arange(0.0, 20.0), indexing="ij")
    P = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]

    def wave(Q: np.ndarray) -> np.ndarray:
        return np.c_[np.zeros((len(Q), 2)), 3.0 * np.sin(2 * np.pi * Q[:, 0] / 20.0)]

    f = local_affine_field(P, wave(P))
    Q = np.c_[np.random.default_rng(1).uniform((4, 4), (55, 15), (500, 2)), np.zeros(500)]
    assert np.abs(f(P) - wave(P)).max() < 0.05
    assert np.abs(f(Q) - wave(Q)).max() < 0.02
