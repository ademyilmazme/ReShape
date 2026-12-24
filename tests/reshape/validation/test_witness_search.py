# ruff: noqa: PT018
"""Exact local motion bounds of S4 (1.5): Bezier cells of morphed faces, the local pairwise bound,
the 3D Lipschitz bound (sphere poles included), the closed form of kept analytic faces, the cell
branch and bound, and the witness search. Every bound is checked against dense samples: it must
never be below what the geometry shows."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.gp import gp_Pnt
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Compound, topods

from reshape.geometry.bspline import Patch, refine_to_spans
from reshape.geometry.primitives import AnalyticFace, eval_primitive
from reshape.kernel import ShapeHandle
from reshape.kernel.selfint import SIGeometry
from reshape.validation.cellmotion import (
    FaceLipschitz,
    cell_delta,
    cell_of,
    dq_boxes,
    face_cells,
)
from reshape.validation.hullsep import CLEAR, UNDECIDED, HullSeparation
from reshape.validation.localbound import LocalBounds
from reshape.validation.motion import FaceMotion, affine_lipschitz
from reshape.validation.witness import _Edges, pair_witnesses, polyline_distance

RNG = np.random.default_rng(7)


def _knots(n: int, p: int) -> np.ndarray:
    return np.concatenate([np.zeros(p + 1), np.linspace(0, 1, n - p + 1)[1:-1], np.ones(p + 1)])


def _wavy(nu=7, nv=6, p=3, z=0.0, size=(20.0, 15.0)) -> Patch:
    X = np.zeros((nu, nv, 3))
    X[..., 0], X[..., 1] = np.meshgrid(np.linspace(0, size[0], nu), np.linspace(0, size[1], nv),
                                       indexing="ij")  # fmt: skip
    X[..., 2] = z + 2.0 * np.sin(X[..., 0] / 6.0) * np.cos(X[..., 1] / 5.0)
    return Patch(X, np.ones((nu, nv)), _knots(nu, p), _knots(nv, p), p, p)


def _sphere_octant(R=5.0) -> Patch:
    """Rational quadratic octant of a sphere (u: latitude to the pole, v: longitude), refined;
    its last u row of poles is the pole (collapsed)."""
    s2 = math.sqrt(0.5)
    lat = [(1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]  # (radius, z) in the meridian plane
    lon = [(1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    w = [1.0, s2, 1.0]
    X, W = np.zeros((3, 3, 3)), np.zeros((3, 3))
    for i, (r, z) in enumerate(lat):
        for j, (cx, cy) in enumerate(lon):
            X[i, j] = R * np.array([r * cx, r * cy, z])
            W[i, j] = w[i] * w[j]
    X[2, :] = (0.0, 0.0, R)
    k = np.array([0, 0, 0, 1, 1, 1], float)
    return refine_to_spans(Patch(X, W, k, k, 2, 2), 3, 3)


def _ratios(P0: Patch, P1: Patch, m=4000, close=False) -> np.ndarray:
    u = RNG.uniform(*P0.u_range, (m, 2))
    v = RNG.uniform(*P0.v_range, (m, 2))
    if close:
        u[:, 1] = np.clip(u[:, 0] + RNG.normal(0, 1e-3, m), *P0.u_range)
        v[:, 1] = np.clip(v[:, 0] + RNG.normal(0, 1e-3, m), *P0.v_range)
    a0, b0 = P0.evaluate(u[:, 0], v[:, 0]), P0.evaluate(u[:, 1], v[:, 1])
    a1, b1 = P1.evaluate(u[:, 0], v[:, 0]), P1.evaluate(u[:, 1], v[:, 1])
    dD = np.linalg.norm((a1 - a0) - (b1 - b0), axis=1)
    return dD / np.maximum(np.linalg.norm(a0 - b0, axis=1), 1e-300)


def _bezier_eval(net: np.ndarray, s: float, t: float) -> np.ndarray:
    """Rational Bezier net ``(a, b, C)`` (homogeneous, w in channel 3) at local (s, t)."""
    from math import comb

    a, b = net.shape[0] - 1, net.shape[1] - 1
    Bu = np.array([comb(a, i) * s**i * (1 - s) ** (a - i) for i in range(a + 1)])
    Bv = np.array([comb(b, j) * t**j * (1 - t) ** (b - j) for j in range(b + 1)])
    h = np.einsum("i,j,ijc->c", Bu, Bv, net)
    return h / h[3]


def test_cells_reproduce_both_patches_and_box_the_displacement():
    P0 = _wavy()
    P1 = P0.with_poles(P0.poles + 0.3 * np.sin(P0.poles[..., ::-1] / 4.0))
    fc = face_cells(P0, P1)
    assert fc is not None and len(fc.P) == fc.ni * fc.nj == 12
    for c in RNG.integers(0, len(fc.P), 6):
        u0, u1, v0, v1 = fc.rect[c]
        s, t = RNG.uniform(0, 1, 2)
        h = _bezier_eval(fc.P[c], s, t)
        u, v = np.array([u0 + s * (u1 - u0)]), np.array([v0 + t * (v1 - v0)])
        assert np.allclose(h[:3], P1.evaluate(u, v)[0], atol=1e-10)
        assert np.allclose(h[4:7], (P1.evaluate(u, v) - P0.evaluate(u, v))[0], atol=1e-10)
    lo, hi = dq_boxes(fc.dQ)
    uv = RNG.uniform(0, 1, (3000, 2))
    D = P1.evaluate(uv[:, 0], uv[:, 1]) - P0.evaluate(uv[:, 0], uv[:, 1])
    c = cell_of(fc, uv)
    assert ((D >= lo[c] - 1e-12) & (D <= hi[c] + 1e-12)).all()
    # the local pairwise bound never undercuts a sampled pair and is below the global range
    a, b = RNG.integers(0, 3000, (2, 3000))
    dl = cell_delta(lo[c[a]], hi[c[a]], lo[c[b]], hi[c[b]])
    assert (np.linalg.norm(D[a] - D[b], axis=1) <= dl + 1e-12).all()
    dP = (P1.poles - P0.poles).reshape(-1, 3)
    assert dl.max() <= np.linalg.norm(dP[:, None] - dP[None], axis=2).max() * math.sqrt(3) + 1e-9


@pytest.mark.parametrize("kind", ["wavy", "sphere_affine", "sphere_smooth"])
def test_exact_lipschitz_bound_holds_on_dense_samples(kind):
    if kind == "wavy":
        P0 = _wavy()
        dP = 0.3 * np.stack([np.sin(P0.poles[..., 1] / 4), np.cos(P0.poles[..., 0] / 5),
                             0.5 * np.sin(P0.poles[..., 0] / 3)], -1)  # fmt: skip
    else:
        P0 = _sphere_octant()
        if kind == "sphere_affine":
            M = np.array([[1.02, 0.03, 0.0], [-0.01, 0.99, 0.02], [0.01, 0.0, 1.01]])
            dP = P0.poles @ M.T + np.array([0.1, -0.2, 0.05]) - P0.poles
        else:
            dP = 0.05 * np.stack([np.sin(P0.poles[..., 1]), np.cos(P0.poles[..., 0]),
                                  np.sin(P0.poles[..., 2] / 2)], -1)  # fmt: skip
            dP[-1, :] = dP[-1, 0]  # the pole moves as one point
    P1 = P0.with_poles(P0.poles + dP)
    fc = face_cells(P0, P1)
    if kind != "wavy":
        assert fc.pole == (False, True, False, False) and fc.closed[1]
    L, info = FaceLipschitz(fc).bound()
    r = np.concatenate([_ratios(P0, P1), _ratios(P0, P1, close=True)])
    assert math.isfinite(L) and L < 1.0, info
    assert L >= r.max() - 1e-9
    assert info["additive_mm"] == 0.0


def test_a_pole_the_morph_opens_carries_its_opening_as_an_additive_error():
    """The parametric metric degenerates at the pole; in 3D the motion stays bounded. If the
    morph moves the pole's poles apart, the face no longer closes there: the bound holds only up
    to the opening (reported, so that callers can refuse it)."""
    P0 = _sphere_octant()
    poles = P0.poles.copy()
    poles[-1, 1] += 0.01
    P1 = P0.with_poles(poles)
    L, info = FaceLipschitz(face_cells(P0, P1)).bound()
    assert math.isfinite(L)
    assert info["additive_mm"] >= 2 * 0.01 * 0.6  # the snap of the opened row (centroid)
    u = RNG.uniform(*P0.u_range, (3000, 2))
    v = RNG.uniform(*P0.v_range, (3000, 2))
    a0, b0 = P0.evaluate(u[:, 0], v[:, 0]), P0.evaluate(u[:, 1], v[:, 1])
    a1, b1 = P1.evaluate(u[:, 0], v[:, 0]), P1.evaluate(u[:, 1], v[:, 1])
    lhs = np.linalg.norm((a1 - a0) - (b1 - b0), axis=1)
    assert (lhs <= L * np.linalg.norm(a0 - b0, axis=1) + info["additive_mm"] + 1e-12).all()


@pytest.mark.parametrize("kind", ["plane", "cylinder", "sphere"])
def test_kept_analytic_faces_have_an_exact_affine_lipschitz_constant(kind):
    """Kept planes, cylinders and spheres: ``map_points`` is affine on the nominal primitive, so
    the ratio |D(x) - D(y)| / |x - y| never exceeds ``affine_lipschitz`` (and reaches it), also
    next to a sphere's pole where the parametric estimate explodes."""

    def frame(o, z, x, **kw):
        z = np.asarray(z, float) / np.linalg.norm(z)
        x = np.asarray(x, float) - (np.asarray(x, float) @ z) * z
        return {"O": np.asarray(o, float), "z": z, "x": x / np.linalg.norm(x), **kw}

    nom = frame((1, 2, 3), (0, 0, 1), (1, 0, 0), R=6.0)
    ref = frame((1.2, 1.9, 3.1), (0.02, -0.01, 1), (1, 0.03, 0), R=6.3)
    A = AnalyticFace(kind, nom, ref)
    n = 3000
    u = RNG.uniform(-10, 10, n) if kind == "plane" else RNG.uniform(0, 2 * np.pi, n)
    # the sphere: next to the pole
    v = {"plane": RNG.uniform(-10, 10, n), "cylinder": RNG.uniform(-5, 5, n),
         "sphere": RNG.uniform(1.55, np.pi / 2, n)}[kind]  # fmt: skip
    P = eval_primitive(kind, nom, u, v)
    D = A.map_points(P) - P
    a, b = RNG.integers(0, n, (2, 20000))
    keep = np.linalg.norm(P[a] - P[b], axis=1) > 1e-9
    r = np.linalg.norm(D[a] - D[b], axis=1)[keep] / np.linalg.norm(P[a] - P[b], axis=1)[keep]
    L = affine_lipschitz(A)
    assert L is not None and r.max() <= L + 1e-9
    assert r.max() >= 0.5 * L
    assert affine_lipschitz(AnalyticFace("torus", {**nom, "r": 1.0}, {**ref, "r": 1.1})) is None


# -- cell branch and bound (non-adjacent pairs) ------------------------------------------------


def _walls(gap: float, push: float, bend: float = 0.0):
    """Two parallel wavy walls ``gap`` apart (the morph pushes the middle of the lower one up by
    ``push``, its ends staying, and bends both together by ``bend``), as a motion with both
    faces' patches."""
    lo, hi = _wavy(z=0.0), _wavy(z=gap)
    ez = np.array([0.0, 0.0, 1.0])
    common = bend * np.sin(lo.poles[..., :1] / 3.0) * ez
    bump = push * np.sin(np.pi * lo.poles[..., :1] / 20.0) * ez
    lo1 = lo.with_poles(lo.poles + common + bump)
    hi1 = hi.with_poles(hi.poles + common)
    delta = np.array([np.linalg.norm((b.poles - a.poles).reshape(-1, 3), axis=1).max()
                      for a, b in ((lo, lo1), (hi, hi1))])  # fmt: skip
    return FaceMotion(delta, ("exact", "exact"), np.zeros(2), refdev=np.zeros(2),
                      patches=((lo, lo1), (hi, hi1)))  # fmt: skip


def test_cell_branch_and_bound_clears_walls_that_move_together_exactly():
    # 0.3 mm apart, bent by 1.5 mm together: the global pole range (1.5 mm) is five times the
    # gap, the relative motion of facing cells is nil
    lb = LocalBounds(_walls(0.3, 0.0, bend=1.5))
    st, info = lb.pair(0, 1, 1e-3)
    assert st == CLEAR and info["extra_closed"] == 0, info
    st, info = lb.pair(0, 1, 1e-3, d_ref=0.3)  # the kernel distance may close pairs too
    assert st == CLEAR


def test_cell_branch_and_bound_never_clears_walls_pushed_through_each_other():
    lb = LocalBounds(_walls(0.3, 0.6))
    for d_ref in (None, 0.3):
        st, info = lb.pair(0, 1, 1e-3, d_ref=d_ref, work_cap=50_000)
        assert st == UNDECIDED, info
        assert "seeds" not in info


# -- witness search ------------------------------------------------------------------------------


def _faces(shape):
    out, exp = [], TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        out.append(topods.Face(exp.Current()))
        exp.Next()
    return out


def _compound(*faces):
    comp, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(comp)
    for f in faces:
        b.Add(comp, f)
    return ShapeHandle.from_shape(comp, "test", prefix="res")


def _top_bottom(h: ShapeHandle, z_top: float, z_bot: float) -> tuple[int, int]:
    geo = SIGeometry(h)
    zs = []
    for k in range(len(h.index.faces)):
        u0, u1, v0, v1 = geo.bounds(k)
        zs.append(geo.evaluate(k, np.array([[0.5 * (u0 + u1), 0.5 * (v0 + v1)]]))[0][0, 2])
    top = int(np.argmin(np.abs(np.array(zs) - z_top)))
    bot = int(np.argmin(np.abs(np.array(zs) - z_bot)))
    return min(top, bot), max(top, bot)


def _search(h, i, j):
    st, info = HullSeparation(h).pair(i, j, 1e-3, time_cap_s=30, work_cap=200_000)
    assert st == UNDECIDED
    p = SimpleNamespace(clear_margin=1e-3, touch=1e-5)
    return pair_witnesses(h, SIGeometry(h), [(i, j)], {(i, j): info["seeds"]}, {}, ({}, {}),
                          p, {}, lambda: None)  # fmt: skip


def test_witness_search_finds_crossing_faces():
    # a thin plate whose top face crosses the inside of a box's top face: they meet inside both
    a = _faces(BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 10, 10, 2).Shape())
    b = _faces(BRepPrimAPI_MakeBox(gp_Pnt(2, 2, 1), 6, 6, 2).Shape())
    h = _compound(*a, *b)
    geo = SIGeometry(h)

    # top face of a (z = 2) and a side face of b (x = 2, z in [1, 3]) cross along z = 2
    def centre(k):
        u0, u1, v0, v1 = geo.bounds(k)
        return geo.evaluate(k, np.array([[0.5 * (u0 + u1), 0.5 * (v0 + v1)]]))[0][0]

    top = next(k for k in range(6) if abs(centre(k)[2] - 2.0) < 1e-9)
    side = next(k for k in range(6, 12) if abs(centre(k)[0] - 2.0) < 1e-9)
    i, j = min(top, side), max(top, side)
    out = _search(h, i, j)
    assert out["witnesses"], out
    w = out["witnesses"][0]
    assert w["margin"] <= 1e-5 and abs(w["witness"][2] - 2.0) < 1e-6


def test_witness_search_certifies_a_near_contact_without_a_witness():
    # two plates 0.5 um apart: closer than the clear margin, never touching
    top = _faces(BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0.0005), 10, 10, 1).Shape())
    bot = _faces(BRepPrimAPI_MakeBox(gp_Pnt(0, 0, -1), 10, 10, 1).Shape())
    h = _compound(*top, *bot)
    i, j = _top_bottom(h, 0.0005, 0.0)
    out = _search(h, i, j)
    assert not out["witnesses"]
    (near,) = out["near"].values()
    assert near["distance_mm"] == pytest.approx(5e-4, abs=1e-9)


def test_witness_edge_distances_use_segments_not_vertices():
    # a gently curved or straight edge is a sparse polyline: a point on the edge can be far
    # from every vertex (0.11 mm on a NACA trailing edge made two adjacent faces that meet on
    # their shared edge look like a crossing beyond the band)
    seg = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    assert polyline_distance([seg], np.array([5.0, 0.0, 0.0])) == pytest.approx(0.0, abs=1e-12)
    assert polyline_distance([seg], np.array([5.0, 3.0, 4.0])) == pytest.approx(5.0)
    assert polyline_distance([seg[:1]], np.array([3.0, 4.0, 0.0])) == pytest.approx(5.0)
    h = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(10, 10, 2).Shape(), "test", prefix="res")
    geo = SIGeometry(h)
    top = next(
        k
        for k in range(len(h.index.faces))
        if abs(geo.evaluate(k, np.array([[0.5 * sum(geo.bounds(k)[:2]),
                                          0.5 * sum(geo.bounds(k)[2:])]]))[0][0, 2] - 2.0) < 1e-9
    )  # fmt: skip
    edges = _Edges(h, {})
    assert edges.beside(top, np.array([5.0, 5e-5, 2.0])) is not None  # by the edge's middle
    assert edges.beside(top, np.array([5.0, 5.0, 2.0])) is None
