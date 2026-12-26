"""What no plane and no cylinder can reach (report 43, sections 10 and 11)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from reshape.native.witness import cylinder_bound, face_witness, plane_bound, told_apart


def _wall(radius, n=600, half=6.0, seed=0, wave=lambda a, z: 0.0 * a, turn=2 * math.pi):
    rng = np.random.default_rng(seed)
    a, z = rng.uniform(0, turn, n), rng.uniform(-half, half, n)
    r = radius + wave(a, z)
    out = np.column_stack([np.cos(a), np.sin(a), 0 * a])
    turned = np.linalg.qr(np.array([[1, 0.2, 0.1], [0, 1, 0.3], [0.1, 0, 1.0]]))[0]
    points = (r[:, None] * out + z[:, None] * [0, 0, 1]) @ turned.T + [7.0, -3.0, 11.0]
    return points, out @ turned.T


def _miss_of(points, c, e, radius):
    q = points - c
    return np.abs(np.linalg.norm(q - np.outer(q @ e, e), axis=1) - radius).max()


@pytest.mark.parametrize("radius", [4.5, 23.0, 60.0])
def test_an_oval_bore_is_out_of_reach_of_every_circle(radius):
    points, normals = _wall(radius, wave=lambda a, z: 0.15 * np.cos(2 * a))
    best, bound, domain, lobes = cylinder_bound(points, normals)
    assert best == pytest.approx(0.15, abs=3e-3)  # the best largest error is the amplitude
    assert 0.10 < bound <= best
    assert lobes[2] == pytest.approx(0.15, abs=1e-3)
    assert max(v for n, v in lobes.items() if n != 2) < 1e-3
    assert "axis within" in domain


@pytest.mark.parametrize("radius", [4.5, 60.0])
def test_no_cylinder_of_the_domain_does_better_than_the_bound(radius):
    """Looked for by brute force around the best one."""
    points, normals = _wall(radius, 200, wave=lambda a, z: 0.1 * np.cos(3 * a) + 0.004 * z)
    _, bound, *_ = cylinder_bound(points, normals)
    c, e = np.array([7.0, -3.0, 11.0]), np.cross(normals[0], normals[1])
    e = np.linalg.svd(normals, full_matrices=False)[2][2]
    rng, least = np.random.default_rng(1), math.inf
    for size in (0.15, 0.05, 0.01):
        for _ in range(1500):
            d = e + rng.normal(0, 0.1 * size, 3)
            least = min(least, _miss_of(points, c + rng.normal(0, size, 3), d / np.linalg.norm(d),
                                        radius + rng.normal(0, size)))  # fmt: skip
    assert bound <= least


def test_a_moved_and_turned_cylinder_is_not_excluded():
    points, normals = _wall(20.0)
    got = face_witness(3, "cylinder", points, normals)
    assert got.best_mm <= 1e-6
    assert not got.excluded(0.1)


def test_part_of_a_turn_has_no_lobes_but_a_bound():
    points, normals = _wall(20.0, wave=lambda a, z: 0.2 * np.cos(9 * a), turn=2.0)
    got = face_witness(3, "cylinder", points, normals)
    assert got.lobes == {}
    assert got.bound_mm > 0.15


def test_a_wavy_face_is_out_of_reach_of_every_plane():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(0, 60, 500), rng.uniform(0, 40, 500)
    points = np.column_stack([x, y, 0.02 * x + 0.2 * np.sin(x / 60 * 4 * math.pi)])
    best, bound, _ = plane_bound(points)
    assert 0.15 < bound <= best <= 0.2
    flat = np.column_stack([x, y, 0.02 * x - 0.01 * y + 5])
    assert not face_witness(0, "plane", flat, np.full((500, 3), np.nan)).excluded(1e-6)


def test_the_words_say_what_is_left_out():
    points, normals = _wall(23.0, wave=lambda a, z: 0.15 * np.cos(2 * a))
    text = face_witness(5, "cylinder", points, normals).said(0.1)
    assert "no cylinder" in text
    assert "2 lobes" in text


def test_other_faces_and_few_places_have_no_witness():
    points, normals = _wall(20.0, 5)
    assert face_witness(0, "cylinder", points, normals) is None
    assert face_witness(0, "bspline", *_wall(20.0)) is None


def test_controls_with_the_same_effect():
    jac = np.array([[1.0, 2.0, 0.0, 0.0], [1.0, 2.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    assert told_apart(jac, ["Ro", "Rb", "Dh", "idle"]) == [("Ro", "Rb")]
