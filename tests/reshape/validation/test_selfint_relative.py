# ruff: noqa: PT018, PT011
"""S4 relative to the reference (P5.1, decision D2): the decisions, and constructed interference
(morphs that truly create self-intersection must never be ``clear``)."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeSphere,
)
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from scipy.interpolate import make_interp_spline

from reshape.core.tolerance import InputCharacteristics, ToleranceContext, ToleranceSpec
from reshape.geometry.bcurve import Curve
from reshape.geometry.bspline import clamp_and_elevate, refine_to_spans
from reshape.kernel import ShapeHandle
from reshape.kernel.convert import nurbs_convert
from reshape.kernel.realize import working_copy
from reshape.kernel.update import update_geometry
from reshape.surfnet import Skeleton
from reshape.surfnet.clearance import Clearance
from reshape.surfnet.skeleton import SolvedEdge
from reshape.validation import evaluate_strict, independent_check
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


def _skeleton(model, patches) -> Skeleton:
    """The vertices and edges of moved surfaces: per edge the mean of its faces along their
    trimming curves (the shapes here move shared edges alike, or not at all)."""
    work = working_copy(model, patches, lambda e, a, b: np.linspace(a, b, 129))
    n = len(model.handle.index.vertices)
    V, count, trace = np.zeros((n, 3)), np.zeros(n), {}
    for r in work.records:
        Q = np.mean([patches[x.fk].evaluate(*uv.T) for x in r.entries for uv in x.uv], axis=0)
        trace[r.e] = Q
        for v, q in ((r.v0, Q[0]), (r.v1, Q[-1])):
            V[v] += q
            count[v] += 1
    V /= count[:, None]
    edges = {}
    for r in work.records:
        if not r.degenerate:
            s = (r.t - r.a)[:, None] / (r.b - r.a)
            Q = trace[r.e]
            Q = Q + (1 - s) * (V[r.v0] - Q[0]) + s * (V[r.v1] - Q[-1])
            c = make_interp_spline(r.t, Q, k=3)
            curve = Curve(np.array(c.c), np.ones(len(c.c)), np.array(c.t), 3)
            faces = tuple(x.fk for x in r.entries)
            edges[r.e] = SolvedEdge(r.e, faces, r.a, r.b, r.v0, r.v1, curve, 0.0, 0.0, {})
    return Skeleton(V, np.zeros(n), ({},) * n, edges, Clearance({}, V), 0.0)


def _morph(shape, move, interior: bool = True):
    """Reference, converted model, morphed result and relative context. ``move(k, centre,
    refined patch)`` returns pole displacements (``None`` = unchanged); only interior poles
    move, so the shared edges keep their position (``interior=False``: every pole, for a field
    that moves shared edges alike)."""
    ref = ShapeHandle.from_shape(shape, "c")
    model = nurbs_convert(ref)
    morphed = []
    for k, P in enumerate(model.patches):
        R = refine_to_spans(clamp_and_elevate(P, 3), 4, 4)
        dp = move(k, _centre(model, k), R)
        if dp is None:
            morphed.append(R)
            continue
        mask = np.zeros(R.poles.shape[:2], bool)
        mask[1:-1, 1:-1] = True
        mask |= not interior
        morphed.append(R.with_poles(R.poles + np.where(mask[:, :, None], dp, 0.0)))
    morphed = tuple(morphed)
    up = update_geometry(model, morphed, _skeleton(model, morphed), fit_tol_mm=1e-5)
    return ref, up.handle, RelativeS4("morph", model.handle, ref)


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
    # 1.5: both thin walls bent together by 1.2 mm (three times their gap)
    "thin_slot_walls_bend_together": (
        _thin_slot,
        lambda k, c, R: _bump(R, 1.2) if _slot_wall(c, 14.0) or _slot_wall(c, 14.4) else None,
        0,
    ),
}


def _run(name):
    shape, move, truth = CONSTRUCTED[name]
    ref, res, rel = _morph(shape(), move)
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
    assert r["sampled_search"]["n_pairs_checked"] == r["sampled_search"]["n_faces_checked"] == 0
    if name == "thin_slot_walls_bend_together":  # the facing walls
        assert r["basis_counts"]["exact_hull"] >= 1


@pytest.mark.slow
def test_a_sheared_hemisphere_is_shown_to_be_one_to_one_also_at_its_pole():
    """An affine map of every pole: the sphere becomes a B-spline surface whose parametrisation
    collapses at a point."""
    M = np.array([[1.03, 0.04, 0.0], [0.0, 0.98, 0.02], [0.01, 0.0, 1.02]])

    def move(k, c, R):
        return R.poles @ M.T + np.array([0.2, -0.1, 0.05]) - R.poles

    _, res, rel = _morph(_hemisphere(), move, interior=False)
    r = relative_check(res, rel)
    assert r["verdict"] == "clear", r["basis_counts"]
    assert r["faces"]["exact_cones"] == 2, r["faces"]


# -- premises and the decision ladder ----------------------------------------------------------


def test_every_face_and_every_pair_is_decided_once_and_exactly():
    _, res, rel = _morph(_slot_block(), lambda k, c, R: None)
    r = relative_check(res, rel)
    assert r["verdict"] == "clear" and r["reference"]["n_contacts"] == 0
    n, by = len(res.index.faces), r["basis_counts"]
    assert by["exact"] == r["non_adjacent_pairs"]["box_result"] > 0
    assert by["exact"] + by["exact_hull"] + by["hull_band"] == n * (n - 1) // 2
    assert by["exact_faces"] + by["exact_cones"] == n
    assert by["open"] == by["shown_before"] == by["excluded_reference_contacts"] == 0


def test_similarity_is_clear_by_construction_and_the_cache_is_reused():
    h = ShapeHandle.from_shape(_box(), "b")
    r = relative_check(h, RelativeS4("similarity", h, h, similarity=2.0 * np.eye(3)))
    assert r["verdict"] == "clear" and r["basis_counts"] == {"exact": 1}
    assert relative_check(h, RelativeS4("similarity", h, h, similarity=-np.eye(3))) is None
    _, res, rel = _morph(_plate(), _face_at(lambda c: c[2] > 0.9, _const((0, 0, -0.2))))
    a = relative_check(res, rel)
    b = relative_check(res, rel.read_again())
    assert a["verdict"] == b["verdict"] == "clear"
    assert b["basis_counts"] == a["basis_counts"]  # no face is known to have come back unchanged
    assert b["seconds_split"]["reference_setup"] == a["seconds_split"]["reference_setup"]
