"""Joint adjustment of analytic surfaces that meet (report 39)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.geometry.primitives import primitive_distance
from reshape.surfnet import Contact, joint_primitives

R = 3.0


def _frame(o, z, **sizes) -> dict:
    z = np.array(z, float) / np.linalg.norm(z)
    x = np.cross(z, [0.31, 0.52, 0.8])
    return {"O": np.array(o, float), "z": z, "x": x / np.linalg.norm(x), **sizes}


def _fillet():
    """Floor z = 0, wall x = 0 and a fillet of radius 3 mm along y between them."""
    y = np.linspace(0, 20, 9)
    a, b = np.meshgrid(np.linspace(R, 15, 6), y)
    floor = np.c_[a.ravel(), b.ravel(), np.zeros(a.size)]
    wall = np.c_[np.zeros(a.size), b.ravel(), a.ravel()]
    th, b = np.meshgrid(np.linspace(np.pi, 1.5 * np.pi, 7), y)
    arc = np.c_[R + R * np.cos(th.ravel()), b.ravel(), R + R * np.sin(th.ravel())]
    seams = [Contact((0, 2), np.c_[np.full(9, R), y, np.zeros(9)], np.full(9, 1e-5)),
             Contact((1, 2), np.c_[np.zeros(9), y, np.full(9, R)], np.full(9, 1e-5))]  # fmt: skip
    data = {0: floor, 1: wall, 2: arc}
    return data, seams


def _far(kind, frame, contact) -> float:
    return float(np.abs(primitive_distance(kind, frame, contact.points)).max())


def test_a_fillet_becomes_tangent_again_to_both_planes():
    """The planes are off by 0.004 mm, the fillet by 0.003 mm: afterwards it touches both, with
    the radius as the rolling ball between them has it."""
    data, seams = _fillet()
    sup = {0: ("plane", _frame([5, 5, 0.004], [0, 0, 1])),
           1: ("plane", _frame([-0.004, 5, 5], [1, 0, 0])),
           2: ("cylinder", _frame([R + 0.003, 4, R - 0.002], [0, 1, 0], R=R))}  # fmt: skip
    noise = np.random.default_rng(0)
    data = {k: d + noise.normal(0, 0.002, d.shape) for k, d in data.items()}
    new, info = joint_primitives(sup, data, seams, kappa_mm=0.0125)
    axis, f = new[2]["O"], new[2]
    for k in (0, 1):  # distance of the cylinder's axis to the plane = radius: tangency
        d = float(np.dot(axis - new[k]["O"], new[k]["z"]))
        assert abs(abs(d) - f["R"]) < 2e-5
        assert abs(np.dot(f["z"], new[k]["z"])) < 1e-6
    assert info["mismatch_after_mm"] < info["mismatch_before_mm"]
    assert info["iterations"] <= 10
    assert info["data_change_max_mm"] < 0.01


def test_the_surface_that_fits_its_data_well_moves_least():
    data, seams = _fillet()
    rng = np.random.default_rng(1)
    data = {0: data[0] + rng.normal(0, 0.02, data[0].shape), 2: data[2]}
    sup = {0: ("plane", _frame([5, 5, 0.01], [0, 0, 1])),
           2: ("cylinder", _frame([R, 4, R], [0, 1, 0], R=R))}  # fmt: skip
    new, _ = joint_primitives(sup, data, seams[:1], kappa_mm=0.0125)
    moved = {k: float(np.abs(primitive_distance(sup[k][0], f, data[k])
                             - primitive_distance(*sup[k], data[k])).max())
             for k, f in new.items()}  # fmt: skip
    assert moved[2] < 0.1 * moved[0]


def test_four_planes_of_one_vertex_become_concurrent():
    n = np.array([[0, 0, 1.0], [1, 0, 0.2], [0, 1, 0.1], [1, 1, 0.5]])
    rng = np.random.default_rng(2)
    sup, data = {}, {}
    for k, z in enumerate(n):
        z = z / np.linalg.norm(z)
        P = rng.normal(size=(60, 3)) * 5
        P -= (P @ z)[:, None] * z
        sup[k] = "plane", _frame(rng.normal(0, 0.004) * z, z)
        data[k] = P + rng.normal(0, 0.003, P.shape)
    c = Contact((0, 1, 2, 3), np.zeros((1, 3)), np.array([1e-5]))
    new, _ = joint_primitives(sup, data, [c], kappa_mm=0.0125)
    A = np.array([new[k]["z"] for k in range(4)])
    b = np.array([new[k]["z"] @ new[k]["O"] for k in range(4)])
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    assert np.abs(A @ x - b).max() < 1e-5
    before = np.array([sup[k][1]["z"] @ sup[k][1]["O"] for k in range(4)])
    y, *_ = np.linalg.lstsq(np.array([sup[k][1]["z"] for k in range(4)]), before, rcond=None)
    assert np.abs(np.array([sup[k][1]["z"] for k in range(4)]) @ y - before).max() > 1e-4


@pytest.mark.parametrize("kind", ["cylinder", "cone", "sphere", "torus"])
def test_the_derivatives_match_finite_differences(kind):
    from reshape.surfnet.joint import SIZES, _Surface

    size = {"cylinder": {"R": 4.0}, "sphere": {"R": 4.0}, "cone": {"R": 4.0, "alpha": 0.3},
            "torus": {"R": 9.0, "r": 2.0}}[kind]  # fmt: skip
    frame = _frame([1, 2, 3], [0.2, 0.3, 0.9], **size)
    X = np.random.default_rng(4).normal(size=(40, 3)) * 6 + [6, 2, 3]

    def make():
        return _Surface(kind, dict(frame), X, np.zeros(40), 1.0, np.array([2.0, 1, 0]), 5.0)

    J = make().terms(X)[2]
    d0 = make().distance(X)
    for i in range(6 + len(SIZES[kind])):
        p = np.zeros(8)
        p[i] = 1e-6
        s = make()
        s.move(p)
        assert (s.distance(X) - d0) / 1e-6 == pytest.approx(J[:, i], abs=1e-4)


def test_a_fixed_surface_stays_and_nothing_happens_without_contacts():
    data, seams = _fillet()
    sup = {0: ("plane", _frame([5, 5, 0.004], [0, 0, 1])),
           2: ("cylinder", _frame([R, 4, R], [0, 1, 0], R=R))}  # fmt: skip
    new, _ = joint_primitives(sup, data, seams[:1], kappa_mm=0.0125, fixed=(0,))
    assert set(new) == {2}
    d = float(np.dot(new[2]["O"] - sup[0][1]["O"], [0, 0, 1]))
    assert abs(d - new[2]["R"]) < 2e-5
    assert joint_primitives(sup, data, [], kappa_mm=0.0125) == ({}, {"surfaces": 0})
    assert _far("plane", sup[0][1], seams[0]) == pytest.approx(0.004)
