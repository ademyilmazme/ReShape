"""Fast tests of the exact-evaluation probe (research/prototypes/exact_eval)."""

from __future__ import annotations

import math

import numpy as np
from exact_eval import bounds_synth, floor_model, known_answer, numerics
from exact_eval.bounds import adaptive_bound, signed_projection
from exact_eval.param_surface import ParamSurfaceSet
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_GTransform
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_GTrsf, gp_Mat, gp_XYZ
from OCC.Core.GProp import GProp_GProps
from rsbench.tolerances import floor

TOL = 1e-9  # mm: exact answers are reproduced to this level


def test_occ_known_answers_cylinder_sphere_plane_bspline():
    assert known_answer.case_cylinder_offset(n=150)["max_err"] < TOL
    assert known_answer.case_cylinder_general(n=150)["max_err"] < TOL
    assert known_answer.case_sphere_offset(n=100)["max_err"] < TOL
    assert known_answer.case_tilted_plane(n=150)["max_err"] < TOL
    assert known_answer.case_bspline_offset(n=60)["max_err"] < TOL


def test_occ_trimmed_boundary_nearest():
    r = known_answer.case_trimmed_boundary(n=120)
    assert r["max_err"] < TOL
    # the nearest point really is on the boundary for most of these points
    assert r["rect"]["n_boundary"] > 50
    assert r["hole"]["n_boundary"] == 120
    assert r["quarter_cyl"]["n_boundary"] == 120


def test_param_engine_known_answers_and_certificate():
    assert known_answer.case_param_cylinder(n=150)["max_err"] < TOL
    assert known_answer.case_tilted_plane_param(n=150)["max_err"] < TOL
    r = known_answer.case_param_phi_radial(n=150)  # non-affine field composed with a face
    assert r["max_err"] < TOL
    assert r["rho_max"] < 1e-9
    b = known_answer.case_bspline_offset_param(n=100)
    assert b["max_err"] < TOL
    assert b["rho_max"] < 1e-9
    assert known_answer.case_param_boundary(n=120)["max_err"] < TOL  # boundary curve minimisation


def test_param_engine_matches_exact_transformed_brep_for_affine_field():
    """phi(S0) engine vs the exact B-Rep of the transformed cylinder (GTransform)."""
    from rsbench.deform import AxialElongation

    fld = AxialElongation(0.5, 15.0, 0.3, (0, 0, 1), (0, 0, 15))
    A, t = fld.matrix
    g = gp_GTrsf()
    g.SetVectorialPart(gp_Mat(*A.reshape(-1).tolist()))
    g.SetTranslationPart(gp_XYZ(*t.tolist()))
    cyl = BRepPrimAPI_MakeCylinder(10.0, 30.0).Shape()
    deformed = BRepBuilderAPI_GTransform(cyl, g, True).Shape()
    from exact_eval.occ_distance import BRepDistance
    from exact_eval.param_surface import ParamFace

    base = known_answer._cyl_face(10.0, 30.0)

    def ev(uv):
        return fld.deform(base.eval(uv))

    def dv(uv):
        S0, Su, Sv = base.deriv(uv)
        F = np.eye(3)[None] + fld.jacobian(S0)
        return fld.deform(S0), np.einsum("nij,nj->ni", F, Su), np.einsum("nij,nj->ni", F, Sv)

    face = ParamFace("def", base.uv_lo, base.uv_hi, ev, dv, boundary=base.boundary, grid=(24, 12))
    rng = np.random.default_rng(0)
    P = np.c_[rng.uniform(-12, 12, (80, 2)), rng.uniform(1, 29, 80)]
    d_occ = BRepDistance(deformed).distance(P).distance  # lateral + caps
    # compare on the lateral face only: use points outside the radius where the lateral face wins
    r = np.hypot(P[:, 0], P[:, 1])
    sel = r > 10.6
    d_par = face.distance(P[sel])[0]
    assert np.abs(d_occ[sel] - d_par).max() < 1e-8


def test_far_from_origin_floor_float64_vs_float32():
    rows = numerics.floor_vs_offset(offsets=(0.0, 1e4), n=80)
    by = {(r["offset_mm"], r["input"]): r for r in rows}
    # the kernel itself resolves 1e-3 mm offsets at 1e4 mm from the origin to rounding level
    assert by[(1e4, "float64")]["err_total_max"] < 1e-8
    assert by[(1e4, "float32")]["err_eval_max"] < 1e-8
    # float32 input quantisation (24 bit significand) swamps a 1e-3 mm target at 1e4 mm
    q = by[(1e4, "float32")]
    assert q["err_total_max"] > 5e-5
    assert q["err_total_max"] <= 4.0 * 2.0**-24 * 1.5e4
    # exact-measurement floor is tiny; the existing floor then reflects the input quantisation
    ch64 = floor_model.characteristics(1e4, 100.0, coordinate_precision="float64")
    ch32 = floor_model.characteristics(1e4, 100.0, coordinate_precision="float32")
    assert floor(ch64).total_mm < 1e-6
    assert floor(ch32).total_mm > 5e-4  # 0.001 mm is barely resolvable from float32 STL at 1e4 mm


def test_verdict_uses_bracket_and_never_below_floor():
    ch = floor_model.characteristics(100.0, 100.0)
    v = floor_model.verdict
    assert v(2e-3, 2.2e-3, 1e-3, ch, ub_rigorous=False)["status"] == "fail"
    assert v(0.4e-3, 0.6e-3, 1e-3, ch, ub_rigorous=True)["status"] == "pass"
    assert v(0.4e-3, 0.6e-3, 1e-3, ch, ub_rigorous=False)["status"] == "pass_heuristic"
    assert v(0.8e-3, 1.2e-3, 1e-3, ch, ub_rigorous=False)["status"] == "inconclusive"
    ch_bad = floor_model.characteristics(1e4, 100.0, coordinate_precision="float32")
    assert v(1e-9, 1e-9, 1e-3, ch_bad, ub_rigorous=True)["status"] in ("pass", "not_resolvable")


def test_bound_brackets_true_maximum_of_gaussian_bump():
    """Unresolved bump between nodes: node max underestimates, the adaptive bracket holds."""
    A, sigma, c = 1.0e-3, 0.6, (7.31, 11.07)
    flat, bump = bounds_synth._flat(), bounds_synth._bump(A, sigma, c)
    GS = ParamSurfaceSet([bump])
    true_max = float(GS.distance(np.array([[*c, 0.0]]))[0][0])
    assert abs(true_max - A) < 1e-8
    ab = adaptive_bound(flat, lambda uv: signed_projection(flat, GS, uv), n0=16, safety=3.0)
    assert ab["lb0"] < 0.95 * true_max  # plain sample maximum misses part of the peak
    assert ab["lb"] <= true_max * (1 + 1e-9)  # a lower bound is an exact evaluation
    assert ab["ub"] >= true_max * (1 - 1e-9)
    assert ab["ub"] < 1.1 * true_max  # tight, unlike the unit Lipschitz bound (~0.9 mm)


def test_volume_area_eps_variant_cylinder():
    cyl = BRepPrimAPI_MakeCylinder(10.0, 30.0).Shape()
    p = GProp_GProps()
    err = brepgprop.VolumeProperties(cyl, p, 1e-9, False, False)
    assert abs(p.Mass() - math.pi * 100 * 30) / (math.pi * 3000) < 1e-12
    assert 0.0 <= err < 1e-6
