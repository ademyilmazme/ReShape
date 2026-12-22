"""Exact within-face S4 (1.2; report 37, S4-D): tangent cones of the Bezier hodographs over
parameter rectangles and hull separation of the others. Clean, trimmed and closed faces, poles
and creases clear; a self-crossing, folded or pinched face never does."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
)
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

from reshape.geometry.bernstein import hodographs
from reshape.kernel import ShapeHandle
from reshape.validation.exact import hull_after_fallback
from reshape.validation.facesep import cones, face_injective
from reshape.validation.hullsep import CLEAR, UNDECIDED

CM = 1e-3


def _handle(shape) -> ShapeHandle:
    return ShapeHandle.from_shape(shape, "test", prefix="res")


def _face_of_type(h: ShapeHandle, kind: str) -> int:
    return next(k for k, t in enumerate(h.index.surface_types) if t == kind)


def _bezier_face(rows_xy, depth: float = 1.0) -> ShapeHandle:
    """A cubic x linear Bezier surface: the planar cubic ``rows_xy`` extruded along z."""
    poles = TColgp_Array2OfPnt(1, 4, 1, 2)
    for i, (x, y) in enumerate(rows_xy, start=1):
        poles.SetValue(i, 1, gp_Pnt(x, y, 0.0))
        poles.SetValue(i, 2, gp_Pnt(x, y, depth))

    def knots(n):
        k = TColStd_Array1OfReal(1, 2)
        k.SetValue(1, 0.0)
        k.SetValue(2, 1.0)
        m = TColStd_Array1OfInteger(1, 2)
        m.SetValue(1, n + 1)
        m.SetValue(2, n + 1)
        return k, m

    (uk, um), (vk, vm) = knots(3), knots(1)
    surface = Geom_BSplineSurface(poles, uk, vk, um, vm, 3, 1)
    return _handle(BRepBuilderAPI_MakeFace(surface, 1e-7).Face())


def test_hodograph_cones_contain_the_sampled_derivative_directions():
    # near-regular rational patches: narrow cones (a circular cone is convex below 90 degrees,
    # which is what the injectivity test requires)
    rng = np.random.default_rng(3)
    gi, gj = np.meshgrid(np.arange(4.0), np.arange(3.0), indexing="ij")
    grid = np.stack([gi, gj, np.zeros_like(gi)], -1)
    P = np.concatenate([grid[None] + 0.1 * rng.normal(size=(5, 4, 3, 3)),
                        rng.uniform(0.7, 1.4, (5, 4, 3, 1))], -1)  # fmt: skip
    P[..., :3] *= P[..., 3:4]  # homogeneous
    Hu, Hv = hodographs(P)
    au, tu = cones(Hu)
    av, tv = cones(Hv)
    assert (tu < math.pi / 2).all()
    assert (tv < math.pi / 2).all()

    def surface(n, u, v):
        bu = np.array([math.comb(3, i) * u**i * (1 - u) ** (3 - i) for i in range(4)])
        bv = np.array([math.comb(2, j) * v**j * (1 - v) ** (2 - j) for j in range(3)])
        q = np.einsum("i,j,ijk->k", bu, bv, P[n])
        return q[:3] / q[3]

    h = 1e-6
    for n in range(len(P)):
        for u, v in rng.uniform(0.02, 0.98, (40, 2)):
            for axis, t, du, dv in ((au, tu, h, 0.0), (av, tv, 0.0, h)):
                d = surface(n, u + du, v + dv) - surface(n, u - du, v - dv)
                d /= np.linalg.norm(d)
                assert math.acos(min(1.0, float(d @ axis[n]))) <= t[n] + 1e-6


def test_trimmed_plane_and_cylinder_faces_are_clear():
    box = BRepPrimAPI_MakeBox(40, 30, 20).Shape()
    cyl = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(20, 15, -1), gp_Dir(0, 0, 1)), 5, 22).Shape()
    h = _handle(BRepAlgoAPI_Cut(box, cyl).Shape())
    for k in range(len(h.index.faces)):
        status, info = face_injective(h, k, CM)
        assert status == CLEAR, (k, h.index.surface_types[k], info)


def test_full_turn_cylinder_wraps_across_its_seam():
    h = _handle(BRepPrimAPI_MakeCylinder(5, 10).Shape())
    k = _face_of_type(h, "cylinder")
    status, info = face_injective(h, k, CM)
    assert status == CLEAR, info
    assert info["wrap_u"] or info["wrap_v"]


def test_a_self_crossing_face_is_never_clear():
    # a cubic loop extruded along z: the face passes through itself along a line
    h = _bezier_face([(0, 0), (6, 4), (-3, 4), (3, 0)])
    status, info = face_injective(h, 0, CM)
    assert status == UNDECIDED, info


def test_a_clean_bezier_face_is_clear():
    h = _bezier_face([(0, 0), (2, 2), (4, 2), (6, 0)])
    status, info = face_injective(h, 0, CM)
    assert status == CLEAR, info


def test_faces_with_poles_are_clear():
    # the parametrisation degenerates at a pole: one-to-one but for the side that is one point
    for shape, kind in ((BRepPrimAPI_MakeSphere(5).Shape(), "sphere"),
                        (BRepPrimAPI_MakeCone(5, 0, 7).Shape(), "cone")):  # fmt: skip
        h = _handle(shape)
        status, info = face_injective(h, _face_of_type(h, kind), CM)
        assert status == CLEAR, info
        assert info["poles"] == (2 if kind == "sphere" else 1)


def _surface_face(poles: np.ndarray, uk, um, vk, vm) -> ShapeHandle:
    """The untrimmed face of a polynomial B-spline surface, poles ``(n, m, 3)``."""
    arr = TColgp_Array2OfPnt(1, poles.shape[0], 1, poles.shape[1])
    for i, row in enumerate(poles, start=1):
        for j, x in enumerate(row, start=1):
            arr.SetValue(i, j, gp_Pnt(*map(float, x)))

    def knots(k, m):
        a, b = TColStd_Array1OfReal(1, len(k)), TColStd_Array1OfInteger(1, len(k))
        for i, (x, n) in enumerate(zip(k, m, strict=True), start=1):
            a.SetValue(i, float(x))
            b.SetValue(i, int(n))
        return a, b

    (uk, um), (vk, vm) = knots(uk, um), knots(vk, vm)
    n, m = poles.shape[0], poles.shape[1]
    du = sum(um.Value(i) for i in range(1, um.Length() + 1)) - n - 1
    dv = sum(vm.Value(i) for i in range(1, vm.Length() + 1)) - m - 1
    return _handle(BRepBuilderAPI_MakeFace(
        Geom_BSplineSurface(arr, uk, vk, um, vm, du, dv), 1e-7).Face())  # fmt: skip


def test_a_pinch_inside_the_face_is_no_pole():
    # two triangles tip to tip: the row v = 1/2 is one point, reached from both sides
    x = np.array([[0.0, 0.0], [10.0, 0.0]])
    rows = [x, np.full((2, 2), 5.0), x + [0.0, 10.0]]
    poles = np.array([[[*rows[j][i], 0.0] for j in range(3)] for i in range(2)])
    h = _surface_face(poles, [0, 1], [2, 2], [0, 0.5, 1], [2, 1, 2])
    assert face_injective(h, 0, CM)[0] == UNDECIDED


def test_a_very_small_loop_in_a_large_face_is_found():
    # a cubic loop of 0.01 mm at the end of a 50 mm sheet
    loop = 2e-3 * np.array([(0, 0), (6, 4), (-3, 4), (3, 0)], float)
    line = np.stack([np.linspace(-50, 0, 4), np.zeros(4)], 1)
    xy = np.concatenate([line, loop[1:]])
    poles = np.array([[[x, y, z] for z in (0.0, 20.0)] for x, y in xy])
    h = _surface_face(poles, [0, 1, 2], [4, 3, 4], [0, 1], [2, 2])
    status, info = face_injective(h, 0, CM)
    assert status == UNDECIDED, info
    assert abs(info["open_box_mm"][0][0]) < 0.05


def test_a_fold_back_onto_itself_is_never_clear():
    # the sheet runs forward, back and forward again in its own plane
    h = _bezier_face([(0, 0), (6, 0), (-3, 0), (3, 0)])
    assert face_injective(h, 0, CM)[0] == UNDECIDED


@pytest.mark.parametrize(("gap", "expected"), [(0.02, CLEAR), (4e-4, UNDECIDED)])
def test_a_hairpin_is_judged_by_the_margin(gap, expected):
    # two walls of 20 mm joined by a half turn: distinct points everywhere, ``gap`` apart.
    # Within the margin of itself everywhere, a face once had 1.3e8 cell pairs (SimJEB 9, 8 GB):
    # one place that cannot be shown is enough to stop
    turn = [(20, 0), (20 + 4 / 3 * gap, 0), (20 + 4 / 3 * gap, gap), (20, gap)]
    xy = [(0, 0), (7, 0), (14, 0), *turn, (14, gap), (7, gap), (0, gap)]
    poles = np.array([[[x, y, z] for z in (0.0, 5.0)] for x, y in xy])
    h = _surface_face(poles, [0, 1, 2, 3], [4, 3, 3, 4], [0, 1], [2, 2])
    status, info = face_injective(h, 0, CM)
    assert status == expected, info
    assert info["work"] < 20_000


def test_a_crease_is_not_a_fold():
    # a roof of 60 degrees: the tangent turns by 120 at the ridge, no two points coincide
    ridge = [(0, 0), (5, 8.66), (10, 0)]
    poles = np.array([[[x, y, z] for z in (0.0, 40.0)] for x, y in ridge])
    h = _surface_face(poles, [0, 1, 2], [2, 1, 2], [0, 1], [2, 2])
    status, info = face_injective(h, 0, CM)
    assert status == CLEAR, info


def test_slanted_parameter_lines_are_clear():
    # u and v lines cross at 8 degrees while the u direction turns by 50 about the v line
    t = np.linspace(-0.45, 0.45, 4)
    c, s = np.cos(np.radians(8)), np.sin(np.radians(8))
    d = np.stack([np.full(4, c), s * np.cos(t), s * np.sin(t)], 1)
    row = np.cumsum(d, axis=0)
    poles = np.array([[p, p + [30.0, 0.0, 0.0]] for p in row])
    h = _surface_face(poles, [0, 1], [4, 4], [0, 1], [2, 2])
    status, info = face_injective(h, 0, CM)
    assert status == CLEAR, info
    assert info["work"] == 1


def test_random_plane_maps_are_clear_only_without_a_fold():
    # a bicubic map of the square into the plane is folded where its Jacobian changes sign
    rng = np.random.default_rng(11)
    g = np.stack(np.meshgrid(np.arange(4.0), np.arange(4.0), indexing="ij"), -1)
    t = np.linspace(0, 1, 61)
    B = np.stack([math.comb(3, i) * t**i * (1 - t) ** (3 - i) for i in range(4)], 1)
    D = np.gradient(B, t, axis=0, edge_order=2)
    seen = {CLEAR: 0, UNDECIDED: 0}
    for n in range(36):
        P = g + (0.15 + 0.04 * (n % 18)) * rng.normal(size=g.shape)
        h = _surface_face(np.concatenate([P, np.zeros((4, 4, 1))], 2), [0, 1], [4, 4],
                          [0, 1], [4, 4])  # fmt: skip
        su = np.einsum("ai,bj,ijc->abc", D, B, P)
        sv = np.einsum("ai,bj,ijc->abc", B, D, P)
        J = su[..., 0] * sv[..., 1] - su[..., 1] * sv[..., 0]
        status, info = face_injective(h, 0, CM)
        seen[status] += 1
        if J.min() * J.max() < 0.0:
            assert status == UNDECIDED, (n, info)
    assert min(seen.values()) >= 5, seen


@pytest.mark.parametrize(("rows", "expected"), [
    ([(0, 0), (2, 2), (4, 2), (6, 0)], CLEAR),
    ([(0, 0), (6, 4), (-3, 4), (3, 0)], "inconclusive"),
])  # fmt: skip
def test_fallback_faces_go_to_the_exact_stage(rows, expected):
    # the base (what the result is an image of) is the clean face: a crossing of the result is
    # not one the reference already has (D2)
    h = _bezier_face(rows)
    fb = {"verdict": "inconclusive", "components": [(("face", 0), "inconclusive", None, "")],
          "n_faces_checked": 1, "n_pairs_checked": 0}  # fmt: skip
    rel = SimpleNamespace(base=_bezier_face([(0, 0), (2, 2), (4, 2), (6, 0)]),
                          cache={"adj": ({}, {})})  # fmt: skip
    p = SimpleNamespace(clear_margin=CM, rho_h=1.0)
    contacts: list = []
    verdict, hull = hull_after_fallback(h, rel, None, fb, set(), p, lambda: None, {},
                                        np.zeros(1), contacts, {})  # fmt: skip
    assert verdict == expected
    assert hull["faces"]["cleared"] == ([0] if expected == CLEAR else [])


def test_a_crossing_the_base_face_has_as_well_is_a_reference_contact():
    h = _bezier_face([(0, 0), (6, 4), (-3, 4), (3, 0)])
    fb = {"verdict": "inconclusive", "components": [(("face", 0), "inconclusive", None, "")],
          "n_faces_checked": 1, "n_pairs_checked": 0}  # fmt: skip
    rel = SimpleNamespace(base=h, cache={"adj": ({}, {})})
    p = SimpleNamespace(clear_margin=CM, rho_h=1.0)
    contacts: list = []
    verdict, hull = hull_after_fallback(h, rel, None, fb, set(), p, lambda: None, {},
                                        np.zeros(1), contacts, {})  # fmt: skip
    assert verdict == CLEAR
    assert [c["faces"] for c in contacts] == [[1, 1]]
    assert contacts[0]["d_ref_mm"] == CM  # read by the S4 warning (SimJEB 275 crashed on it)
