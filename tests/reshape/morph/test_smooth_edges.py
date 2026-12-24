"""An edge that is smooth in the reference stays smooth: what turns the faces beside it."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
from OCC.Core.TopoDS import topods

from reshape.core.config import Mode3Options
from reshape.geometry.bspline import Patch, insert_knots
from reshape.kernel import ShapeHandle
from reshape.kernel.convert import nurbs_convert
from reshape.kernel.projection import normal_jump
from reshape.kernel.sampling import area_samples
from reshape.morph.associate import associate
from reshape.morph.faces import Boundary, solve_face
from reshape.morph.plan import kept, plan_faces
from reshape.morph.transfer import run_transfer
from reshape.pipeline.morph_path import _update_round
from reshape.surfnet import Data, Trace, conform
from reshape.surfnet.correction import Status

FIT, EDGE = 0.05, 0.0125  # mm: budgets of a face at its nodes and at its edges, target 0.1 mm
LONG, RADIUS = 30.0, 1.5  # mm


def _dense(patch: Patch, u: int, v: int) -> Patch:
    """The same surface with ``u`` and ``v`` times as many spans."""
    more = [np.concatenate([np.linspace(a, b, n + 1)[1:-1] for a, b in zip(k, k[1:], strict=False)])
            for k, n in ((np.unique(patch.uknots), u), (np.unique(patch.vknots), v))]  # fmt: skip
    return insert_knots(patch, *more)


def _round() -> Patch:
    """A quarter round along an edge, ``u`` across it from the plane z = 1.5 to the plane y = 1.5,
    on 26 x 2 poles: many more than it needs, as CAD systems write them."""
    arc = RADIUS * np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 1.0, 0.0]])
    P = np.stack([arc, arc + [LONG, 0.0, 0.0]], axis=1)
    W = np.outer([1.0, np.sqrt(0.5), 1.0], [1.0, 1.0])
    return _dense(Patch(P, W, np.r_[0.0, 0, 0, 1, 1, 1], np.r_[0.0, 0, 1, 1], 2, 1), 24, 1)


def _turn(a: Patch, b: Patch) -> float:
    """The largest angle (deg) between the normals of two patches along the long edge u = 0."""
    v = np.linspace(0.0, 1.0, 41)
    n = [p.tangent_normals(np.zeros(41), v) for p in (a, b)]
    return float(np.degrees(np.arcsin(np.linalg.norm(np.cross(*n), axis=1).max())))


T = np.linspace(0.0, 1.0, 65)
SIDES = [
    np.c_[0 * T, T],
    np.c_[0 * T + 1, T],
    np.c_[T, 0 * T],
    np.c_[T, 0 * T + 1],
]  # the arcs last


def test_what_a_round_cannot_follow_does_not_turn_it_beside_its_edge():
    """The long edges bend by 0.015 mm, which two poles along them cannot follow. The corners went
    with the edges and the poles beside them with the arcs: 9.6 -> 0.5 deg along the whole edge."""
    patch = _round()

    def bend(uv: np.ndarray) -> np.ndarray:
        s = 0.015 * np.sin(np.pi * uv[:, 1])
        return np.c_[0 * s, s, s]

    uv = np.random.default_rng(0).uniform(size=(40, 2))
    done = solve_face(0, patch, uv, bend(uv), lambda _: [Boundary(e, T, q, bend(q))
                                                         for e, q in enumerate(SIDES)],
                      None, FIT, EDGE, 0)  # fmt: skip
    assert done.info["boundary_residual_max_mm"] <= EDGE
    assert _turn(patch, done.morphed) < 1.0


def test_a_corner_moved_to_its_vertex_takes_the_poles_beside_it_along():
    """One end of a round is 0.02 mm beside its vertex, and its arc ends there: brought within
    their budget (0.0125 mm), the face was turned by 4.3 deg along the long edge -> 0.2."""
    patch = _round()

    def off(uv: np.ndarray) -> np.ndarray:
        return 0.02 * ((1.0 - uv[:, 0]) * (1.0 - uv[:, 1]))[:, None] * [0.0, 0.0, 1.0]

    traces = [Trace(e, q, patch.evaluate(*q.T) + off(q), np.full(65, EDGE), T * 64 % 2 == 1)
              for e, q in enumerate(SIDES)]  # fmt: skip
    uv = np.random.default_rng(0).uniform(size=(40, 2))
    done = conform(patch, patch, traces, Data(uv, np.zeros((40, 3)), FIT))
    assert done.status == Status.CORRECTED
    assert _turn(patch, done.solved) < 1.0


@pytest.fixture(scope="module")
def rounded():
    """A box with one round, a B-spline on many poles as a CAD system would write it."""
    box = BRepPrimAPI_MakeBox(LONG, 20.0, 10.0).Shape()
    h = ShapeHandle.from_shape(box, "box")
    top = next(e for e, faces in enumerate(h.index.edge_faces) if set(faces) == {3, 5})
    fillet = BRepFilletAPI_MakeFillet(box)
    fillet.Add(RADIUS, topods.Edge(h.index.edge(f"{h.index.prefix}:E{top + 1}")))
    ref = ShapeHandle.from_shape(fillet.Shape(), "round")
    model = nurbs_convert(ref)
    k = next(k for k, p in enumerate(model.patches) if (p.p, p.q) != (1, 1))
    fine = _dense(model.patches[k], *((24, 1) if model.patches[k].p == 2 else (1, 24)))
    model = replace(model, patches=tuple(fine if i == k else p
                                         for i, p in enumerate(model.patches)))  # fmt: skip
    X = np.unique(np.round(area_samples(ref, 1.5)[0], 9), axis=0)
    return ref, model, associate(model, X, holdout_fraction=0.0, seed=0, max_mm=0.5), X, k


def test_a_round_starts_from_the_plane_beside_it_and_not_from_where_their_edge_was(rounded):
    """The top bends by 0.04 mm and stays a plane; the round beside it has to follow its nodes.
    Its long edge was put onto the plane and the ends of its arcs were not, which turned the round
    by 9.8 deg beside the plane -> 1.3."""
    ref, model, assoc, X, k = rounded
    U = np.c_[0 * X[:, 0], 0.3 * np.sin(X[:, 0] / 6.0), 0.04 * np.cos(X[:, 0] / 5.0)]
    opts, tolerances = Mode3Options(), SimpleNamespace(target_mm=0.1)
    plans = plan_faces(model, ref, assoc, X, U, opts, 0.1)
    tr = run_transfer(model, assoc, U, opts, target_mm=0.1, plans=plans)
    top = next(f for f, p in kept(tr.plans).items() if p.refit["O"][2] > 9.0)
    assert k not in kept(tr.plans)
    done, bad, _ = _update_round(model, tr, tr.plans, tolerances, [])
    assert not bad
    beside = [e for e in model.g1_edges if set(model.handle.index.edge_faces[e]) == {k, top}]
    assert len(beside) == 1
    assert normal_jump(done.handle, beside)[beside[0]] < 2.0
