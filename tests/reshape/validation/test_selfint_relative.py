# ruff: noqa: PT018, PT011
"""S4 relative to the reference (P5.1, decision D2): motion bounds, decisions, constructed
interference (morphs that truly create self-intersection must never be ``clear``)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
)
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from reshape.core.tolerance import InputCharacteristics, ToleranceContext, ToleranceSpec
from reshape.geometry.bspline import clamp_and_elevate, refine_to_spans
from reshape.kernel import ShapeHandle
from reshape.kernel.convert import nurbs_convert
from reshape.kernel.update import update_geometry
from reshape.validation import evaluate_strict, independent_check
from reshape.validation.motion import PairBound, morph_motion
from reshape.validation.selfint_rel import RelativeS4, relative_check

TC = ToleranceContext.from_spec(ToleranceSpec.tier("engineering"), InputCharacteristics(30.0, 50.0))


def _box(o=(0, 0, 0), s=(40, 30, 20)):
    return BRepPrimAPI_MakeBox(gp_Pnt(*o), *s).Shape()


def _plate():
    return _box((-20, -15, 0), (40, 30, 1))


def _slot_block():
    return BRepAlgoAPI_Cut(_box((0, 0, 0), (30, 20, 10)), _box((14, -1, 3), (2, 22, 8))).Shape()


def _holed():
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -12), gp_Dir(0, 0, 1)), 5.0, 24.0)
    return BRepAlgoAPI_Cut(_box((-20, -15, -10), (40, 30, 20)), hole.Shape()).Shape()


def _thin_slot():
    """A block with a 0.4 mm slot: walls at x = 14 and x = 14.4, z from 3 to 10."""
    return BRepAlgoAPI_Cut(_box((0, 0, 0), (30, 20, 10)), _box((14, -1, 3), (0.4, 22, 8))).Shape()


def _hemisphere():
    return BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), 5.0, 0.0, 0.5 * np.pi).Shape()


def _bump(R, amp):
    """``amp`` along x times a bump over the slot wall (y in [0, 20], z in [3, 10])."""
    y, z = R.poles[..., 1], R.poles[..., 2]
    b = amp * np.sin(np.pi * np.clip(y, 0, 20) / 20) * np.sin(np.pi * np.clip(z - 3, 0, 7) / 7)
    return np.stack([b, np.zeros_like(b), np.zeros_like(b)], axis=-1)


def _slot_wall(c, x):
    return abs(c[0] - x) < 1e-6 and c[2] > 3


def _centre(model, k):
    P = model.patches[k]
    u = np.mean(P.u_range)
    v = np.mean(P.v_range)
    return P.evaluate(np.array([u]), np.array([v]))[0]


def _morph(shape, move, interior: bool = True):
    """Reference, converted model, morphed result and relative context. ``move(k, centre,
    refined patch)`` returns pole displacements (``None`` = unchanged); only interior poles
    move, so the shared edges keep their position (``interior=False``: every pole, for a field
    that moves shared edges alike)."""
    ref = ShapeHandle.from_shape(shape, "c")
    model = nurbs_convert(ref)
    nominal, morphed = [], []
    for k, P in enumerate(model.patches):
        R = refine_to_spans(clamp_and_elevate(P, 3), 4, 4)
        dp = move(k, _centre(model, k), R)
        nominal.append(R)
        if dp is None:
            morphed.append(R)
            continue
        mask = np.zeros(R.poles.shape[:2], bool)
        mask[1:-1, 1:-1] = True
        mask |= not interior
        morphed.append(R.with_poles(R.poles + np.where(mask[:, :, None], dp, 0.0)))
    up = update_geometry(model, tuple(morphed), fit_tol_mm=1e-5)
    nominal, morphed = tuple(nominal), tuple(morphed)
    rel = RelativeS4("morph", model.handle, ref,
                     motion_fn=lambda: morph_motion(model.handle, model.patches, nominal,
                                                    morphed, {}, up.handle))  # fmt: skip
    return ref, model, up.handle, rel


def _const(vec):
    return lambda R: np.broadcast_to(np.asarray(vec, float), R.poles.shape)


def _face_at(pred, fn):
    return lambda k, c, R: fn(R) if pred(c) else None


# -- constructed interference (dev data: synthetic shapes) -------------------------------------


def _radial(amount):
    def f(R):
        xy = R.poles[:, :, :2]
        n = np.linalg.norm(xy, axis=2, keepdims=True)
        return np.concatenate([amount * xy / np.maximum(n, 1e-9), np.zeros_like(n)], axis=2)

    return f


def _udir(R):
    t = R.poles[-1, 0] - R.poles[0, 0]
    return t / np.linalg.norm(t)


def _loop(R):
    """Pole rows 2 and 4 swapped along u (beyond each other), row 3 lifted: the section curve
    loops over itself (top face, normal +z)."""
    d, t = np.zeros_like(R.poles), _udir(R)
    s = R.poles[:, 0] @ t
    d[2] = (s[4] + 8 - s[2]) * t
    d[4] = (s[2] - 8 - s[4]) * t
    d[3] = (0.0, 0.0, 6.0)
    return d


def _edge_fold(R):
    """The pole row next to the u = max edge pushed outward past the edge and down."""
    d, t = np.zeros_like(R.poles), _udir(R)
    d[-2] = 8.0 * t + np.array([0.0, 0.0, -9.0])
    return d


CONSTRUCTED = {
    # name: (shape, move, truth)
    "plate_top_through_bottom": (_plate, _face_at(lambda c: c[2] > 0.9, _const((0, 0, -3))), 1),
    "plate_both_cross": (
        _plate,
        lambda k, c, R: (
            np.broadcast_to([0, 0, -0.9], R.poles.shape)
            if c[2] > 0.9
            else np.broadcast_to([0, 0, 0.9], R.poles.shape)
            if c[2] < 0.1 and abs(c[0]) < 19
            else None
        ),
        1,
    ),
    "slot_wall_through_wall": (
        _slot_block,
        _face_at(lambda c: abs(c[0] - 14) < 1e-6 and c[2] > 3, _const((4, 0, 0))),
        1,
    ),
    "slot_walls_cross": (
        _slot_block,
        lambda k, c, R: (
            np.broadcast_to([1.6, 0, 0], R.poles.shape)
            if abs(c[0] - 14) < 1e-6 and c[2] > 3
            else np.broadcast_to([-1.6, 0, 0], R.poles.shape)
            if abs(c[0] - 16) < 1e-6 and c[2] > 3
            else None
        ),
        1,
    ),
    "hole_wall_through_side": (
        _holed,
        _face_at(lambda c: 4.5 < np.hypot(c[0], c[1]) < 5.5, _radial(13.0)),
        1,
    ),
    "box_bottom_through_top": (
        lambda: _box((-20, -15, -10)),
        _face_at(lambda c: c[2] < -9.9, _const((0, 0, 28))),
        1,
    ),
    "plate_side_through_side": (_plate, _face_at(lambda c: c[0] > 19.9, _const((-46, 0, 0))), 1),
    "top_face_loop": (lambda: _box((-20, -15, -10)), _face_at(lambda c: c[2] > 9.9, _loop), 1),
    "top_fold_over_edge": (
        lambda: _box((-20, -15, -10)),
        _face_at(lambda c: c[2] > 9.9, _edge_fold),
        1,
    ),
    # 1.5: thin walls (0.4 mm apart) pushed through each other in the middle
    "thin_slot_walls_cross": (
        _thin_slot,
        lambda k, c, R: (_bump(R, 0.35) if _slot_wall(c, 14.0)
                         else _bump(R, -0.35) if _slot_wall(c, 14.4) else None),  # fmt: skip
        1,
    ),
    # controls: large motion, no contact created
    "plate_top_half_thickness": (_plate, _face_at(lambda c: c[2] > 0.9, _const((0, 0, -0.5))), 0),
    "box_top_bump_out": (
        lambda: _box((-20, -15, -10)),
        _face_at(lambda c: c[2] > 9.9, _const((0, 0, 3))),
        0,
    ),
    "hole_wall_small_bulge": (
        _holed,
        _face_at(lambda c: 4.5 < np.hypot(c[0], c[1]) < 5.5, _radial(2.0)),
        0,
    ),
    # 1.5: both thin walls bent together by 1.2 mm (three times their gap): only the local
    # motion bound (facing cells move together) can clear them
    "thin_slot_walls_bend_together": (
        _thin_slot,
        lambda k, c, R: _bump(R, 1.2) if _slot_wall(c, 14.0) or _slot_wall(c, 14.4) else None,
        0,
    ),
}


def _run(name):
    shape, move, truth = CONSTRUCTED[name]
    ref, model, res, rel = _morph(shape(), move)
    rep = evaluate_strict(res, ref, TC, criteria=("S4",), s4_relative=rel).criterion("S4")
    return truth, rep, res


@pytest.mark.slow
@pytest.mark.parametrize("name", [k for k, v in CONSTRUCTED.items() if v[2] == 1])
def test_constructed_interference_is_never_clear(name):
    truth, s4, res = _run(name)
    assert s4.details["semantics"] == "relative"
    assert s4.status in ("fail", "inconclusive"), s4.details["relative"].get("basis_counts")
    assert not s4.passed
    # ground truth: the absolute frozen rule agrees that the result is not clear
    assert independent_check(res)["verdict"] != "clear"


@pytest.mark.slow
@pytest.mark.parametrize("name", [k for k, v in CONSTRUCTED.items() if v[2] == 0])
def test_large_motion_without_contact_is_clear(name):
    _, s4, _ = _run(name)
    assert s4.status == "pass", s4.details["relative"]
    r = s4.details["relative"]
    if name == "thin_slot_walls_bend_together":
        # the facing walls: decided by the cells (exact local bounds), not by an estimate
        na = r["non_adjacent_pairs"]
        assert na["cells_exact"] + na["cells_kernel_distance"] >= 1, na
        assert na["mapped_samples_estimated"] == 0 and na["sample_gap_motion_estimated"] == 0



@pytest.mark.slow
def test_a_sphere_pole_is_bounded_in_3d_not_through_its_parameters():
    """1.5: a hemisphere under an affine (shearing) map of every pole: the sphere face's
    parametric metric degenerates at its pole, but its exact Lipschitz bound (Bezier cells,
    the pole divided out) is small, so both faces are embeddings of the reference's: exact."""
    M = np.array([[1.03, 0.04, 0.0], [0.0, 0.98, 0.02], [0.01, 0.0, 1.02]])

    def move(k, c, R):
        return R.poles @ M.T + np.array([0.2, -0.1, 0.05]) - R.poles

    ref, model, res, rel = _morph(_hemisphere(), move, interior=False)
    m = rel.motion()
    from reshape.validation.cellmotion import FaceLipschitz, face_cells

    k = ref.index.surface_types.index("sphere")
    fc = face_cells(*m.patches[k])
    assert any(fc.pole) and fc.closed == fc.pole
    L, info = FaceLipschitz(fc).bound()
    assert L < 1.0 and info["additive_mm"] < 1e-9, info
    assert L >= np.linalg.norm(M - np.eye(3), 2) - 1e-9  # never below the true constant
    r = relative_check(res, rel)
    assert r["verdict"] == "clear", r["basis_counts"]
    assert r["faces"]["exact_relative"] == 2, r["faces"]


# -- premises and the decision ladder ----------------------------------------------------------


def test_morphed_face_points_stay_within_the_exact_motion_bound():
    """|S'(u, v) - S(u, v)| <= delta_f on the result faces (same pcurves, same (u, v))."""
    ref, model, res, rel = _morph(_holed(), lambda k, c, R: np.broadcast_to(
        np.sin(R.poles * 0.3) * 0.7, R.poles.shape))  # fmt: skip
    m = rel.motion()
    assert set(m.basis) == {"exact"}
    rng = np.random.default_rng(0)
    for k, fid in enumerate(res.index.faces):
        P = model.patches[k]
        u = rng.uniform(*P.u_range, 200)
        v = rng.uniform(*P.v_range, 200)
        surf = BRep_Tool.Surface(res.index.face(fid))
        new = np.array([surf.Value(float(a), float(b)).Coord() for a, b in zip(u, v, strict=True)])
        d = np.linalg.norm(new - P.evaluate(u, v), axis=1).max()
        assert d <= m.delta[k] + 1e-9


def test_pairwise_motion_bound_holds_between_result_faces():
    """P5.1b: |S'_f(x) - S'_g(y)| >= |S_f(x) - S_g(y)| - delta_fg on random sample pairs of the
    result surfaces (identity and Kabsch Q), and delta_fg <= delta_f + delta_g."""
    ref, model, res, rel = _morph(_holed(), lambda k, c, R: np.broadcast_to(
        np.sin(R.poles * 0.3) * 0.7 + np.cos(R.poles[..., ::-1] * 0.2) * 0.4,
        R.poles.shape))  # fmt: skip
    m = rel.motion()
    pb = PairBound(m)
    rng = np.random.default_rng(3)
    pts = []
    for k, fid in enumerate(res.index.faces):
        P = model.patches[k]
        u, v = rng.uniform(*P.u_range, 150), rng.uniform(*P.v_range, 150)
        surf = BRep_Tool.Surface(res.index.face(fid))
        new = np.array([surf.Value(float(a), float(b)).Coord() for a, b in zip(u, v, strict=True)])
        pts.append((P.evaluate(u, v), new))
    worst = np.inf
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            d0 = np.linalg.norm(pts[i][0][:, None] - pts[j][0][None], axis=2)
            d1 = np.linalg.norm(pts[i][1][:, None] - pts[j][1][None], axis=2)
            b_id, b_rig = pb.bound(i, j), pb.bound(i, j, rigid=True)
            assert b_rig <= b_id <= m.delta[i] + m.delta[j] + 1e-8
            worst = min(worst, float((d1 - d0 + b_rig).min()))
    assert worst >= -1e-9


def test_pairwise_motion_bound_removes_a_common_rigid_motion():
    """A rotation and translation of both faces' poles: the Kabsch bound is ~0, the identity
    bound is not; a non-rigid motion keeps a positive bound."""
    from reshape.validation.motion import FaceMotion

    rng = np.random.default_rng(5)
    P = [rng.uniform(-20, 20, (40, 3)), rng.uniform(-20, 20, (30, 3)) + 50.0]
    a = 0.05
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    t = np.array([1.0, -2.0, 0.5])
    moved = [x @ R.T + t for x in P]
    delta = np.array([np.linalg.norm(m - x, axis=1).max() for m, x in zip(moved, P, strict=True)])
    fm = FaceMotion(delta, ("exact", "exact"), np.zeros(2),
                    poles=tuple(zip(P, moved, strict=True)), refdev=np.zeros(2))  # fmt: skip
    pb = PairBound(fm)
    assert pb.bound(0, 1) > 1.0
    assert pb.bound(0, 1, rigid=True) < 1e-8
    bent = [moved[0], moved[1] + rng.normal(0, 0.1, moved[1].shape)]
    fm2 = FaceMotion(delta + 1, ("exact", "exact"), np.zeros(2),
                     poles=tuple(zip(P, bent, strict=True)), refdev=np.zeros(2))  # fmt: skip
    pb2 = PairBound(fm2)
    b_id = pb2.bound(0, 1)  # bound() returns the best one known (rigid cached below)
    assert 0.05 < pb2.bound(0, 1, rigid=True) < b_id


def test_zero_motion_is_clear_and_decided_exactly_for_far_pairs():
    ref, model, res, rel = _morph(_slot_block(), lambda k, c, R: None)
    r = relative_check(res, rel)
    assert r["verdict"] == "clear" and r["basis_counts"]["fallback"] == 0
    assert r["basis_counts"]["exact"] > 0 and r["reference"]["n_contacts"] == 0
    assert float(np.max(rel.motion().delta)) < 1e-9
    # P5.1b: kernel-distance decisions have their own basis, never "exact" (1.5: also those
    # of the cell branch and bound that used the kernel distance)
    na = r["non_adjacent_pairs"]
    assert r["basis_counts"]["kernel_distance"] == (na["kernel_distance_motion_exact"]
                                                    + na["cells_kernel_distance"])  # fmt: skip
    assert r["basis_counts"]["exact"] == (na["box_result"] + na["box_motion_exact"]
                                          + na["cells_exact"])  # fmt: skip


def test_similarity_is_clear_by_construction_and_the_cache_is_reused():
    h = ShapeHandle.from_shape(_box(), "b")
    r = relative_check(h, RelativeS4("similarity", h, h, similarity=2.0 * np.eye(3)))
    assert r["verdict"] == "clear" and r["basis_counts"] == {"exact": 1}
    assert relative_check(h, RelativeS4("similarity", h, h, similarity=-np.eye(3))) is None
    ref, model, res, rel = _morph(_plate(), _face_at(lambda c: c[2] > 0.9, _const((0, 0, -0.2))))
    a = relative_check(res, rel)
    b = relative_check(
        res,
        rel.with_extra(
            np.full(len(res.index.faces), 1e-6), ("estimated",) * len(res.index.faces), "test"
        ),
    )
    assert a["verdict"] == b["verdict"] == "clear"
    assert b["motion"]["extra"]["max_mm"] == pytest.approx(1e-6)
    assert b["seconds_split"]["reference_setup"] == a["seconds_split"]["reference_setup"]


@pytest.mark.parametrize("kind", ["plane", "cylinder", "cone", "sphere", "torus"])
def test_closed_form_frame_bound_covers_the_material_map(kind):
    """Kept analytic faces: |R(u, v) - N(u, v)| <= the closed-form bound over the face box."""
    from reshape.geometry.primitives import AnalyticFace, eval_primitive
    from reshape.validation.motion import _frame_bound

    rng = np.random.default_rng(1)

    def frame(o, z, x, **kw):
        z = np.asarray(z, float) / np.linalg.norm(z)
        x = np.asarray(x, float) - (np.asarray(x, float) @ z) * z
        return {"O": np.asarray(o, float), "z": z, "x": x / np.linalg.norm(x), **kw}

    nom = frame((1, 2, 3), (0, 0, 1), (1, 0, 0), R=20.0, r=4.0, alpha=0.3)
    for _ in range(20):
        ref = frame(nom["O"] + rng.normal(0, 0.3, 3), nom["z"] + rng.normal(0, 0.02, 3),
                    nom["x"] + rng.normal(0, 0.02, 3), R=20.0 + rng.normal(0, 0.2),
                    r=4.0 + rng.normal(0, 0.1), alpha=0.3 + rng.normal(0, 0.01))  # fmt: skip
        u = rng.uniform(-1.0, 1.0, 400) if kind == "plane" else rng.uniform(0, 2 * np.pi, 400)
        v = {"plane": rng.uniform(-30, 30, 400), "cylinder": rng.uniform(-15, 15, 400),
             "cone": rng.uniform(-10, 10, 400), "sphere": rng.uniform(-1.5, 1.5, 400),
             "torus": rng.uniform(0, 2 * np.pi, 400)}[kind]  # fmt: skip
        if kind == "plane":
            u = u * 30
        A = AnalyticFace(kind, nom, ref)
        P = eval_primitive(kind, nom, u, v)
        lo, hi = P.min(0), P.max(0)
        corners = np.array([[a, b, c] for a in (lo[0], hi[0]) for b in (lo[1], hi[1])
                            for c in (lo[2], hi[2])])  # fmt: skip
        moved = np.linalg.norm(A.map_points(P) - P, axis=1).max()
        assert moved <= _frame_bound(A, corners) + 1e-9
