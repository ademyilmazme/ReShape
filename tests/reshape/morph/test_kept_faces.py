"""Analytic faces that stay what they are in a morph: who is given up, and what moves them."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakePrism
from OCC.Core.GC import GC_MakeArcOfCircle
from OCC.Core.gp import gp_Pnt, gp_Vec

from reshape.core.config import Mode3Options
from reshape.kernel import ShapeHandle
from reshape.kernel.convert import nurbs_convert
from reshape.kernel.sampling import area_samples
from reshape.morph.associate import associate
from reshape.morph.plan import kept, plan_faces
from reshape.morph.transfer import run_transfer
from reshape.pipeline.morph_path import _update_round
from reshape.surfnet import Contact, joint_primitives

TARGET = 0.1  # mm; a kept face may leave its nodes by half of it, its edges by a quarter
WALLS = {0, 1, 2, 3}  # of the box; its bottom and top are 4 and 5


def _transfer(ref, model, assoc, X, U):
    """The faces planned to stay analytic, and the transfer."""
    opts = Mode3Options()
    plans = plan_faces(model, ref, assoc, X, U, opts, TARGET)
    tr = run_transfer(model, assoc, U, opts, target_mm=TARGET, plans=plans)
    return set(kept(plans)), tr


def _given_up(model, tr, plans) -> set[int]:
    """The kept faces the update of the geometry gives up."""
    return _update_round(model, tr, plans, SimpleNamespace(target_mm=TARGET), [])[1]


@pytest.fixture(scope="module")
def box():
    """A box of 20x16x10 mm with 7x7 nodes per face."""
    ref = ShapeHandle.from_shape(BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 20, 16, 10).Shape(), "box")
    model = nurbs_convert(ref)
    P = []
    for p in model.patches:
        u, v = np.meshgrid(np.linspace(*p.u_range, 7), np.linspace(*p.v_range, 7))
        P.append(p.evaluate(u.ravel(), v.ravel()))
    X = np.unique(np.round(np.vstack(P), 9), axis=0)
    return ref, model, associate(model, X, holdout_fraction=0.0, seed=0, max_mm=0.5), X


def _waves(X: np.ndarray, twist: float) -> np.ndarray:
    """Top and bottom rise and fall by 0.3 mm, which no plane follows. Two of the four walls are
    twisted: their corners go ``twist`` in and out."""
    x, y, z = X.T
    out = twist * (x / 10 - 1) * (z / 5 - 1)
    return np.c_[0 * x, out, 0.3 * np.sin(x / 6) * np.cos(y / 7)]


@pytest.fixture(scope="module")
def waved(box):
    """The box in these waves without the twist, before its geometry is updated."""
    planned, tr = _transfer(*box, _waves(box[3], 0.0))
    assert planned == set(kept(tr.plans)) == WALLS
    return box[1], tr


def test_walls_that_fit_their_nodes_stay_planes(box):
    """Twisted by 0.035 mm the walls fit their nodes (limit 0.05 mm), but the predicted edges end
    farther off them than an edge may in the end (0.025 mm). They were given up for that before
    the edges had been put onto them. Planes kept of 4 planned: 2 -> 4."""
    planned, tr = _transfer(*box, _waves(box[3], 0.035))
    assert planned == WALLS
    assert set(kept(tr.plans)) == WALLS


def test_a_wall_is_not_given_up_for_the_free_face_beside_it(waved):
    """The top is put 0.1 mm off its edges, the walls lie on them: walls given up 4 -> 0."""
    model, tr = waved
    top = tr.morphed[5]
    off = (*tr.morphed[:5], top.with_poles(top.poles + [0.0, 0.0, 0.1]))
    moved = SimpleNamespace(morphed=off, skeleton=tr.skeleton, trims={},
                            info={"network": {"faces": {}}})  # fmt: skip
    assert _given_up(model, moved, tr.plans) == set()


def test_only_the_wall_that_left_its_edges_is_given_up(waved):
    """One wall is put 0.05 mm off its edges. Its two neighbours went with it: 3 walls -> 1."""
    model, tr = waved
    af = tr.plans[2].analytic
    af = replace(af, refit={**af.refit, "O": af.refit["O"] + 0.05 * af.refit["z"]})
    plans = tuple(replace(p, analytic=af) if p.face == 2 else p for p in tr.plans)
    assert _given_up(model, tr, plans) == {2}


@pytest.fixture(scope="module")
def step_block():
    """A block of 60x40x20 mm with a step whose wall is a cylinder tangent to the front edge."""
    r, h = 80.0, 10.0
    end = np.arcsin(65.0 / r)

    def on(t: float) -> gp_Pnt:
        return gp_Pnt(float(r * np.sin(t)), float(r * (1 - np.cos(t))), h)

    corners = [on(0.0), gp_Pnt(0, -5, h), gp_Pnt(65, -5, h), on(end)]
    wire = BRepBuilderAPI_MakeWire()
    for p, q in zip(corners, corners[1:], strict=False):
        wire.Add(BRepBuilderAPI_MakeEdge(p, q).Edge())
    arc = GC_MakeArcOfCircle(on(end), on(end / 2), on(0.0)).Value()
    wire.Add(BRepBuilderAPI_MakeEdge(arc).Edge())
    tool = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(wire.Wire()).Face(), gp_Vec(0, 0, 2 * h))
    block = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 60, 40, 2 * h).Shape()
    ref = ShapeHandle.from_shape(BRepAlgoAPI_Cut(block, tool.Shape()).Shape(), "step")
    model = nurbs_convert(ref)
    X = np.unique(np.round(area_samples(ref, 2.0)[0], 9), axis=0)
    return ref, model, associate(model, X, holdout_fraction=0.0, seed=0, max_mm=0.5), X


@pytest.mark.parametrize("seed", [0, 8])
def test_a_step_block_keeps_its_walls_beside_floors_that_struggle(step_block, seed):
    """Vertical waves of up to 3 mm: the walls stay planes and a cylinder, the three floors become
    free and one of them missed its edges by up to 0.12 mm. Analytic faces left of 5 planned:
    1 (seed 0) and 4 (seed 8) -> 5."""
    X = step_block[3]
    rng = np.random.default_rng(seed)
    K, phase = rng.normal(size=(3, 3))[:, :2] / 20.0, rng.uniform(0, 2 * np.pi, 3)
    A = rng.normal(size=3)
    w = np.sin(X[:, :2] @ K.T + phase) @ (3.0 * A / np.abs(A).sum())
    planned, tr = _transfer(*step_block, np.c_[0 * w, 0 * w, w])
    assert len(planned) == 5
    left = set(kept(tr.plans)) - _given_up(step_block[1], tr, tr.plans)
    assert left == planned


# -- the joint adjustment ------------------------------------------------------------------------

R = 3.0


def _frame(o, z, **sizes) -> dict:
    x = np.cross(z, [0.31, 0.52, 0.8])
    return {"O": np.array(o, float), "z": np.array(z), "x": x / np.linalg.norm(x), **sizes}


def _rounded_corner(off: dict[int, np.ndarray]):
    """The ball of a rounded corner (face 3, 3 mm), its three fillets along the axes, and the
    quarter circles where they meet. The surface of face ``k`` lies ``off[k]`` off its data."""
    E, a = np.eye(3), np.linspace(0, np.pi / 2, 5)
    p, q = (g.reshape(-1, 1) for g in np.meshgrid(a, a))
    ball = -np.cos(p) * np.cos(q) * E[0] - np.sin(p) * np.cos(q) * E[1] - np.sin(q) * E[2]
    supports, data, seams = {3: ("sphere", _frame([R, R, R], E[2], R=R))}, {3: R + R * ball}, []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        arc = R - R * np.cos(a)[:, None] * E[j] - R * np.sin(a)[:, None] * E[k]
        along = np.linspace(0, 12, 5)
        data[i] = (arc[None] + along[:, None, None] * E[i]).reshape(-1, 3)
        supports[i] = "cylinder", _frame([R, R, R], E[i], R=R)
        seams.append(Contact((i, 3), arc, np.full(5, 1e-5)))
    for k, d in off.items():
        supports[k][1]["O"] += d
    return supports, data, seams


def test_a_ball_between_fillets_is_moved_and_not_turned():
    """No distance sees a ball turn about its own centre, but the vertex at its pole goes with it.
    The ball is 0.06 mm off three fillets that stay: its pole left by 0.75 -> 0 mm."""
    supports, data, seams = _rounded_corner({3: np.array([0.05, -0.02, 0.03])})
    new, info = joint_primitives(supports, data, seams, kappa_mm=0.0125, fixed=(0, 1, 2),
                                 sigma_mm=dict.fromkeys(supports, 0.02))  # fmt: skip
    assert info["mismatch_after_mm"] < 0.1 * info["mismatch_before_mm"]
    assert R * np.linalg.norm(new[3]["z"] - supports[3][1]["z"]) < 1e-9


def test_fillets_do_not_slide_along_their_axes():
    """The ball and all fillets up to 0.05 mm off: a fillet went 0.51 -> 0 mm along itself."""
    off = 0.05 * np.random.default_rng(0).uniform(-1, 1, (4, 3))
    supports, data, seams = _rounded_corner(dict(enumerate(off)))
    new, info = joint_primitives(supports, data, seams, kappa_mm=0.0125,
                                 sigma_mm=dict.fromkeys(supports, 0.02))  # fmt: skip
    assert info["mismatch_after_mm"] < 0.1 * info["mismatch_before_mm"]
    slid = [(new[k]["O"] - supports[k][1]["O"]) @ new[k]["z"] for k in (0, 1, 2)]
    assert np.abs(slid).max() < 1e-9
