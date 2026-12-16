"""Exact within-face S4 (1.2): tangent cones of the Bezier hodographs and hull separation of
non-touching cells. Clean, trimmed and closed faces clear; a self-crossing face and a pole never
do."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
)
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

from reshape.kernel import ShapeHandle
from reshape.kernel.bezier import face_patches
from reshape.validation.exact import hull_after_fallback
from reshape.validation.facesep import cones, face_injective, hodographs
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


def test_a_face_within_the_margin_of_itself_is_undecided_without_building_its_pairs(monkeypatch):
    # SimJEB 9 (1.2): 32207 cells of a small face within 0.065 mm of each other gave 1.3e8 cell
    # pairs (8 GB); the pairs are counted first and a face above the cap stays undecided
    import reshape.validation.facesep as fs

    monkeypatch.setattr(fs, "MAX_FACE_PAIRS", 10)
    h = _handle(BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 5, 10).Shape())
    k = _face_of_type(h, "cylinder")
    status, info = face_injective(h, k, 100.0)  # a margin larger than the face
    assert status == UNDECIDED
    assert info["candidate_pairs"] > 10
    assert "cap" in info["why"]


def test_a_pole_is_not_cleared():
    # the sphere's parametrisation degenerates at its poles: the cone test cannot pass there
    h = _handle(BRepPrimAPI_MakeSphere(5).Shape())
    k = _face_of_type(h, "sphere")
    assert face_patches(h, k).ctrl.shape[0] > 0
    status, _ = face_injective(h, k, CM)
    assert status == UNDECIDED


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
