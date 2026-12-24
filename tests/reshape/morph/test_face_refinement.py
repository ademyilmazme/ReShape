"""How a free face gets the net and the start it needs from the field of its nodes."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from reshape.geometry.bspline import Patch
from reshape.morph.faces import Boundary, moved_by_field, solve_face
from reshape.morph.solve import artificial_samples, local_affine_field

FIT, EDGE = 0.05, 0.0125  # mm: budgets of a face at its nodes and at its edges, target 0.1 mm
LINE = np.array([0.0, 0.0, 1.0, 1.0])


def _flat() -> Patch:
    """A face of 60x40 mm as a converted plane: 2x2 poles."""
    P = np.array([[[0.0, 0, 0], [0, 40, 0]], [[60, 0, 0], [60, 40, 0]]])
    return Patch(P, np.ones((2, 2)), LINE, LINE, 1, 1)


def _grid(n: int, m: int) -> np.ndarray:
    u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m))
    return np.c_[u.ravel(), v.ravel()]


def _at(patch: Patch, uv: np.ndarray) -> np.ndarray:
    return patch.evaluate(uv[:, 0], uv[:, 1])


def _sides(field):
    """The four edges of the face, moved by the field."""
    t = np.linspace(0, 1, 65)
    z, o = np.zeros(65), np.ones(65)
    uvs = (np.c_[t, z], np.c_[t, o], np.c_[z, t], np.c_[o, t])
    return lambda patch: [Boundary(e, t, uv, field(_at(patch, uv))) for e, uv in enumerate(uvs)]


def _solved(field) -> dict:
    """The flat face with nodes 2 mm apart in a field, its edges given."""
    patch, uv = _flat(), _grid(31, 21)
    X = _at(patch, uv)
    U = field(X)
    return solve_face(0, patch, uv, U, _sides(field), local_affine_field(X, U), FIT, EDGE, 6).info


def _up(w: np.ndarray) -> np.ndarray:
    return np.c_[0 * w, 0 * w, w]


def _wave(s: np.ndarray, length_mm: float) -> np.ndarray:
    return np.sin(2 * np.pi * s / length_mm)


def test_a_wave_is_followed_although_no_single_step_lowers_the_error():
    """Two waves of 0.3 mm, symmetric about the middle: neither degree 3 nor one split helps in
    either direction, and the face stayed as it was. Eq. 21 0.37 -> 0.005 mm."""
    info = _solved(lambda X: _up(0.3 * _wave(X[:, 0] - 7.5, 30.0)))
    assert info["eq21_max_mm"] <= FIT
    assert info["boundary_residual_max_mm"] <= EDGE
    assert info["poles"][1] == 2  # nothing happens across the wave


def test_a_face_of_a_box_follows_a_field_of_short_waves():
    """Waves of about 1 mm in all, 15 mm and longer, in all directions (box seed 1): one step was
    taken and the next did not help. Eq. 21 0.43 -> 0.009 mm, at the edges 0.42 -> 0.009 mm."""
    rng = np.random.default_rng(1)
    K, phase = rng.normal(size=(3, 3, 3)) / 15.0, rng.uniform(0, 2 * np.pi, (3, 3))
    A = rng.normal(size=(3, 3)) * np.array([[0.2], [0.2], [1.0]])
    A /= np.abs(A).sum()
    info = _solved(
        lambda X: np.einsum("ij,nij->ni", A, np.sin(np.einsum("nk,ijk->nij", X, K) + phase))
    )
    assert info["eq21_max_mm"] <= FIT
    assert info["boundary_residual_max_mm"] <= EDGE


def test_steps_that_do_not_help_are_followed_by_others():
    """Four waves of 0.4 mm without a field to choose the net from: up to 11 poles along them the
    error stays at 0.40 mm, with 33 it is 0.036 mm. The first idle step used to be the last one."""
    patch, uv = _flat(), _grid(31, 21)
    U = _up(0.4 * _wave(_at(patch, uv)[:, 0], 15.0))
    fm = solve_face(0, patch, uv, U, lambda _: [], None, FIT, EDGE, 6)
    assert fm.info["eq21_max_mm"] <= FIT


def _first_net(wave) -> tuple[int, int]:
    """Poles of the net that is chosen for the flat face in waves of 0.4 mm."""
    from reshape.morph.faces import net_for_field

    patch, uv = _flat(), _grid(31, 21)
    X = _at(patch, uv)
    net = net_for_field(patch, uv, local_affine_field(X, _up(0.4 * wave(X))), 0.5 * FIT)
    return net.nu, net.nv


@pytest.mark.parametrize("along", [0, 1])
def test_the_first_net_is_refined_along_a_wave_and_not_across_it(along):
    """Waves over 30 mm along u or v: 2x2 poles become 11x2 or 2x11."""
    poles = _first_net(lambda X: _wave(X[:, along], 30.0))
    assert poles[along] > 6
    assert poles[1 - along] == 2


def test_the_first_net_is_refined_both_ways_for_waves_both_ways():
    """Hills and hollows 15 mm apart: refining one direction lowers no error. 11x11 poles."""
    assert min(_first_net(lambda X: _wave(X[:, 0], 30.0) * _wave(X[:, 1], 30.0))) > 6


def test_an_arc_moved_by_a_rotation_field_stays_an_arc():
    """A quarter circle of 5 mm turned by 0.7 deg. Its middle pole lies 2 mm off it and turns with
    it; it was given the move of the point of the arc beneath it: 0.025 -> 4e-5 mm off."""
    w = np.sqrt(0.5)
    arc = np.array([[5.0, 0, 0], [5, 5, 0], [0, 5, 0]])
    patch = Patch(np.stack([arc, arc + [0, 0, 20]], axis=1), np.array([[1, 1], [w, w], [1, 1]]),
                  np.array([0.0, 0, 0, 1, 1, 1]), LINE, 2, 1)  # fmt: skip
    turn = Rotation.from_rotvec([0.0, 0.0, np.radians(0.7)])
    moved = moved_by_field(patch, lambda X: turn.apply(X) - X)
    exact = turn.apply(patch.poles.reshape(-1, 3)).reshape(patch.poles.shape)
    assert np.linalg.norm(moved.poles - exact, axis=2).max() < 1e-4


def test_samples_in_a_notch_take_the_field_and_not_a_line_across_it():
    """Nodes in the shape of an L in a wave of 3 mm: the poles over its notch see none of them.
    The artificial samples there were interpolated between the two arms, up to 5.2 mm off the
    field that the rest of the part takes there; now they lie on it."""
    uv = _grid(31, 21)
    uv = uv[(uv[:, 0] <= 0.4) | (uv[:, 1] <= 0.4)]
    knots = np.r_[[0.0] * 3, np.linspace(0, 1, 11), [1.0] * 3]
    g = np.convolve(knots[1:-1], np.ones(3) / 3, "valid")  # Greville points: poles of a plane
    x, y = np.meshgrid(60 * g, 40 * g, indexing="ij")
    patch = Patch(np.stack([x, y, 0 * x], axis=2), np.ones(x.shape), knots, knots, 3, 3)

    def field(X: np.ndarray) -> np.ndarray:
        return _up(3.0 * _wave(X[:, 0], 30.0))

    at, value = artificial_samples(patch, uv, field(_at(patch, uv)), field)
    assert (at > 0.5).all(axis=1).sum() > 20
    assert np.linalg.norm(value - field(_at(patch, at)), axis=1).max() < 1e-6
