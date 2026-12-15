# ruff: noqa: PT018, PT011
"""Per-face plans of the non-affine morph: keep analytic or morph as B-spline (VS3)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from reshape.core.config import Mode3Options
from reshape.kernel import ShapeHandle
from reshape.kernel.convert import nurbs_convert
from reshape.morph.associate import associate
from reshape.morph.plan import KEEP, MORPH, kept, plan_faces, revert

TAU = 0.01


def _cylinder() -> ShapeHandle:
    shape = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 8.0, 30.0).Shape()
    return ShapeHandle.from_shape(shape, "cyl")


def _box() -> ShapeHandle:
    return ShapeHandle.from_shape(BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 20, 16, 10).Shape(), "box")


def _nodes(model) -> np.ndarray:
    """Points on the cylinder of radius 8 and height 30 (side wall and both end discs)."""
    th = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    side = [(8 * np.cos(t), 8 * np.sin(t), z) for t in th for z in np.linspace(0, 30, 31)]
    disc = [(r * np.cos(t), r * np.sin(t), z) for z in (0.0, 30.0) for r in np.linspace(0, 8, 9)
            for t in th]  # fmt: skip
    return np.unique(np.round(np.array(side + disc), 9), axis=0)


def torsion(X: np.ndarray, k: float = 4e-4) -> np.ndarray:
    """Rotation about the z axis by k * z radians: tangential, keeps cylinders cylindrical."""
    a = k * X[:, 2]
    c, s = np.cos(a), np.sin(a)
    return np.c_[c * X[:, 0] - s * X[:, 1] - X[:, 0], s * X[:, 0] + c * X[:, 1] - X[:, 1],
                 np.zeros(len(X))]  # fmt: skip


def bending(X: np.ndarray, amp: float = 0.1) -> np.ndarray:
    u = np.zeros_like(X)
    u[:, 0] = amp * ((X[:, 2] - 15.0) / 15.0) ** 2
    return u


def _plan(handle, field, opts=None):
    model = nurbs_convert(handle)
    X = _nodes(model)
    assoc = associate(model, X, holdout_fraction=0.2, seed=0, max_mm=0.5)
    opts = opts or Mode3Options()
    return model, assoc, X, plan_faces(model, handle, assoc, X, field(X), opts, TAU)


def test_a_plane_under_bending_stays_a_plane_where_its_nodes_allow():
    """The z = 0 and z = 30 end faces are only displaced in x: planes remain planes."""
    ref = _cylinder()
    _, _, _, plans = _plan(ref, bending)
    by_type = {ref.index.surface_types[p.face]: p for p in plans}
    planes = [p for p in plans if ref.index.surface_types[p.face] == "plane"]
    assert len(planes) == 2 and all(p.kind == KEEP for p in planes), [p.reason for p in plans]
    assert all(p.evidence["fit_max_mm"] < 0.5 * TAU for p in planes)
    assert by_type["cylinder"].kind == MORPH


def test_a_cylinder_under_bending_is_rejected_and_goes_to_bspline():
    ref = _cylinder()
    _, _, _, plans = _plan(ref, bending)
    cyl = next(p for p in plans if ref.index.surface_types[p.face] == "cylinder")
    assert cyl.kind == MORPH and cyl.analytic is None
    assert cyl.evidence["fit_max_mm"] > 0.5 * TAU
    assert "exceeds" in cyl.reason


def test_a_cylinder_under_torsion_about_its_axis_is_kept_with_its_slip_reported():
    ref = _cylinder()
    _, assoc, _, plans = _plan(ref, torsion)
    cyl = next(p for p in plans if ref.index.surface_types[p.face] == "cylinder")
    assert cyl.kind == KEEP and cyl.analytic is not None
    assert cyl.evidence["fit_max_mm"] < 1e-9
    assert cyl.evidence["fixed_uv_slip_max_mm"] > 0.01  # tangential motion a refit cannot follow
    assert cyl.evidence["heldout_fit_max_mm"] < 1e-9 and cyl.evidence["n_heldout_nodes"] > 0
    assert set(kept(plans)) == {p.face for p in plans if p.kind == KEEP}
    assert assoc.holdout.any()


def test_held_out_nodes_are_reported_but_never_decide():
    """Corrupting only the held-out nodes changes the evidence but not the plan."""
    ref = _cylinder()
    model = nurbs_convert(ref)
    X = _nodes(model)
    assoc = associate(model, X, holdout_fraction=0.2, seed=0, max_mm=0.5)
    U = torsion(X)
    base = plan_faces(model, ref, assoc, X, U, Mode3Options(), TAU)
    U2 = U.copy()
    U2[assoc.holdout] += np.array([0.5, 0.0, 0.0])
    bad = plan_faces(model, ref, assoc, X, U2, Mode3Options(), TAU)
    ib = next(i for i, p in enumerate(base) if ref.index.surface_types[i] == "cylinder")
    assert base[ib].kind == bad[ib].kind == KEEP
    assert bad[ib].evidence["heldout_fit_max_mm"] > base[ib].evidence["heldout_fit_max_mm"] + 0.1


def test_preserve_parametrisation_forces_bspline_everywhere():
    ref = _cylinder()
    _, _, _, plans = _plan(ref, torsion, Mode3Options(preserve_parametrisation=True))
    assert all(p.kind == MORPH and "preserve_parametrisation" in p.reason for p in plans)
    _, _, _, off = _plan(ref, torsion, Mode3Options(keep_analytic=False))
    assert all(p.kind == MORPH and "keep_analytic" in p.reason for p in off)


def test_default_options_do_not_force_bspline():
    assert Mode3Options().preserve_parametrisation is False and Mode3Options().keep_analytic


def test_a_face_with_too_few_training_nodes_is_not_kept():
    ref = _box()
    model = nurbs_convert(ref)
    X = np.array(
        [
            f
            for p in model.patches
            for f in [p.evaluate(np.array([p.u_range[0]]), np.array([p.v_range[0]]))[0]]
        ]
    )
    X = np.unique(np.round(X, 9), axis=0)  # a handful of corners
    assoc = associate(model, X, holdout_fraction=0.0, seed=0, max_mm=0.5)
    plans = plan_faces(model, ref, assoc, X, np.zeros_like(X), Mode3Options(), TAU)
    assert all(p.kind == MORPH for p in plans)
    assert any("training nodes" in p.reason for p in plans)


def test_revert_changes_only_kept_faces_and_records_the_reason():
    ref = _cylinder()
    _, _, _, plans = _plan(ref, torsion)
    keep = {p.face for p in plans if p.kind == KEEP}
    assert keep
    f = min(keep)
    out = revert(plans, {f, 99}, {f: "edge ref:E1 tolerance 0.01 mm > 0.0025 mm"})
    assert out[f].kind == MORPH and out[f].analytic is None
    assert out[f].history and "ref:E1" in out[f].history[0]
    assert all(out[k].kind == plans[k].kind for k in range(len(plans)) if k != f)
    again = revert(out, {f}, {})
    assert again[f].history == out[f].history  # a reverted face is not reverted twice


@pytest.mark.parametrize("kind", ["plane", "cylinder"])
def test_plan_reports_evidence_for_every_analytic_reference_face(kind):
    ref = _cylinder()
    _, _, _, plans = _plan(ref, torsion)
    for p in plans:
        if ref.index.surface_types[p.face] == kind:
            assert p.evidence["reference_type"] == kind and "n_training_nodes" in p.evidence
            assert p.reason


def test_canonical_refit_and_condition_do_not_depend_on_the_solver_gauge():
    """P5.2 determinism: a cylinder's axis point slides freely in the least-squares refit, and
    BLAS noise moved it between identical runs (identifiability 28.7 vs 12.4). The condition is
    measured at the foot of the node centroid, and the frame is put on a fixed grid."""
    from reshape.geometry.primitives import identifiability
    from reshape.morph.plan import _theta, canonical_cond, canonical_refit

    rng = np.random.default_rng(1)
    th = rng.uniform(0, 2 * np.pi, 300)
    zz = rng.uniform(0, 30, 300)
    Y = np.c_[5 * np.cos(th), 5 * np.sin(th), zz]  # nodes on a cylinder r = 5 along z
    frame = {"O": np.zeros(3), "z": np.array([0, 0, 1.0]), "x": np.array([1.0, 0, 0]), "R": 5.0}
    far = {**frame, "O": np.array([0, 0, -400.0])}  # same axis, other gauge
    c0 = canonical_cond("cylinder", frame, Y, 30.0)
    assert c0 == canonical_cond("cylinder", far, Y, 30.0)
    th_far = {**_theta("cylinder", far, Y), "c": far["O"]}  # the raw gauge: a different number
    assert identifiability("cylinder", th_far, Y, 30.0) > 2 * c0
    noisy = {**frame, "O": frame["O"] + 3e-13, "z": frame["z"] + np.array([2e-13, -1e-13, 0]),
             "R": 5.0 + 4e-13}  # fmt: skip
    a, b = canonical_refit("cylinder", frame), canonical_refit("cylinder", noisy)
    for key in a:
        assert np.array_equal(np.asarray(a[key]), np.asarray(b[key])), key
    assert abs(np.linalg.norm(b["z"]) - 1.0) < 1e-15 and abs(b["x"] @ b["z"]) < 1e-15
