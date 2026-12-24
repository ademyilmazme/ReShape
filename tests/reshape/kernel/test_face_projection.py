"""Nodes projected onto the faces of a model: which faces they belong to, and where on them."""

from __future__ import annotations

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt

from reshape.kernel import BRepDistance, ShapeHandle
from reshape.kernel.convert import edge_curves, nurbs_convert
from reshape.kernel.projection import FaceProjector, surface_points


@pytest.fixture(scope="module")
def model():
    """A block [0, 40] x [0, 30] x [0, 20] with a hole of radius 5 through it along z."""
    block = BRepPrimAPI_MakeBox(40.0, 30.0, 20.0).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(20, 15, -1), gp_Dir(0, 0, 1)), 5.0, 22.0).Shape()
    return nurbs_convert(ShapeHandle.from_shape(BRepAlgoAPI_Cut(block, hole).Shape(), "t"))


def _around(n: int, by: float, seed: int = 5) -> np.ndarray:
    """Points on all sides of the block and inside it, up to ``by`` outside."""
    rng = np.random.default_rng(seed)
    return rng.uniform([-by, -by, -by], [40 + by, 30 + by, 20 + by], (n, 3))


def _rows(p) -> dict[tuple[int, int], tuple]:
    return {(n, k): (*uv, d) for n, k, uv, d in zip(
        p.node.tolist(), p.face.tolist(), p.uv.tolist(), p.distance.tolist(),
        strict=True)}  # fmt: skip


def _faces_of(p, i: int) -> set[int]:
    return set(p.face[p.node == i].tolist())


def test_the_nearest_distance_is_that_of_the_exact_search(model):
    X = np.vstack([_around(300, 3.0), _around(60, 80.0, 6)])
    projector = FaceProjector(model)
    p = projector.project(X)
    assert p.nearest == pytest.approx(BRepDistance(model.handle).distance(X).distance, abs=1e-9)
    foot = surface_points(model.handle, p.face, p.uv)
    assert np.linalg.norm(foot - X[p.node], axis=1) == pytest.approx(p.distance, abs=1e-7)
    walls = (np.isclose(foot, 0, atol=1e-7) | np.isclose(foot, [40, 30, 20], atol=1e-7)).sum(axis=1)
    rim = np.isclose(np.hypot(*(foot[:, :2] - [20, 15]).T), 5.0, atol=1e-7) & (walls > 0)
    border, flat = (walls > 1) | rim, np.isin(p.face, list(projector._flat))
    assert np.array_equal(p.on_boundary[flat], border[flat])
    assert border[p.on_boundary].all()
    assert np.all(np.diff(p.node) >= 0)
    assert set(p.node.tolist()) == set(range(len(X)))


def test_feet_on_flat_faces_are_those_of_the_kernel(model):
    """A rectangle's foot has a closed form; the kernel's search finds the same."""
    fast, slow = FaceProjector(model), FaceProjector(model)
    assert len(fast._flat) == 6
    slow._flat = {}
    X = np.vstack([_around(400, 0.5), [[40, 15, 10], [40, 30, 20], [0, 7, 20 + 5e-7]]])
    a, b = _rows(fast.project(X)), _rows(slow.project(X))
    assert a.keys() == b.keys()
    for key, row in a.items():
        assert row == pytest.approx(b[key], abs=1e-9)


def test_a_node_on_an_edge_belongs_to_all_faces_there(model):
    """On every edge, at a corner, and as far off an edge as counts for on it."""
    h, at = model.handle, []
    for e, c in edge_curves(model).items():
        if c.curve is not None:
            at += [(x, set(h.index.edge_faces[e])) for x in
                   c.curve.evaluate(np.linspace(c.a, c.b, 7)[1:-1])]  # fmt: skip
    assert len(at) > 60
    X = np.array([x for x, _ in at])
    p = FaceProjector(model).project(X)
    assert p.nearest.max() < 1e-7
    for i, (_, faces) in enumerate(at):
        assert _faces_of(p, i) >= faces
    beside = [[40 + 5e-7, 10, 20], [40, 10, 20 + 5e-7], [40, 30, 20]]
    p = FaceProjector(model).project(np.array(beside))
    assert [len(_faces_of(p, i)) for i in range(3)] == [2, 2, 3]


def test_a_node_beyond_a_convex_edge_has_its_foot_on_the_edge(model):
    X = np.array([[40.03, 10.0, 20.04], [41.0, 31.0, 22.0]])
    p = FaceProjector(model).project(X)
    assert p.nearest == pytest.approx([0.05, 6.0**0.5], abs=1e-9)
    assert [len(_faces_of(p, i)) for i in (0, 1)] == [2, 3]
    assert p.on_boundary.all()
    assert p.distance == pytest.approx(p.nearest[p.node], abs=1e-9)
    foot = surface_points(model.handle, p.face, p.uv)
    assert foot[p.node == 0] == pytest.approx(np.tile([40.0, 10.0, 20.0], (2, 1)), abs=1e-7)


def test_above_a_hole_no_foot_lies_in_its_plane(model):
    """The foot in the plane of the top is inside the hole: it is no point of the face."""
    p = FaceProjector(model).project(np.array([[20.0, 15.0, 20.5], [21.0, 15.0, 20.0]]))
    assert p.nearest == pytest.approx([(25 + 0.25) ** 0.5, 4.0], abs=1e-9)
    foot = surface_points(model.handle, p.face, p.uv)
    assert np.linalg.norm(foot[:, :2] - [20, 15], axis=1).min() > 5.0 - 1e-7


def test_points_that_are_not_finite_stay_without_a_face(model):
    X = _around(70, 0.5)
    X[[3, 40]] = [[np.nan, 1.0, 1.0], [np.inf, 0.0, 0.0]]
    p = FaceProjector(model).project(X)
    assert np.isinf(p.nearest[[3, 40]]).all()
    rest = np.setdiff1d(np.arange(70), [3, 40])
    assert np.array_equal(np.unique(p.node), rest)
    alone = FaceProjector(model).project(X[rest])
    assert np.array_equal(p.nearest[rest], alone.nearest)


def test_points_too_far_away_are_left_out(model):
    X = np.array([[20.0, 25.0, 20.4], [20.0, 25.0, 20.6]])
    p = FaceProjector(model).project(X, max_mm=0.5)
    assert p.node.tolist() == [0]
    assert p.nearest == pytest.approx([0.4, 0.6])
