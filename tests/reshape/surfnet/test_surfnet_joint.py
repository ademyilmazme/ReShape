"""Joint adjustment of analytic surfaces that meet (report 39)."""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import combinations_with_replacement

import numpy as np
import pytest

from reshape.geometry.primitives import primitive_distance
from reshape.surfnet import Contact, joint_primitives
from reshape.surfnet.skeleton import onto_supports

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


@pytest.mark.parametrize("mobile", [None, 1e-4])
def test_a_corner_that_may_hardly_move_is_met_where_it_is(mobile):
    """Three planes that pass nearly through one line have their common point 0.1 mm along it for
    0.002 mm of misfit. The corner of SimJEB 169 that sits at the end of an edge of 0.47 mm may
    not go there: told so, the planes come to it."""
    rng = np.random.default_rng(5)
    n = np.array([[0, 0, 1.0], [0, 1, 0], [0.02, 1, 1]])
    n /= np.linalg.norm(n, axis=1)[:, None]
    sup, data = {}, {}
    for k, z in enumerate(n):
        P = rng.normal(size=(80, 3)) * 5
        P -= (P @ z)[:, None] * z
        sup[k] = "plane", _frame((0.002, -0.001, 0.003)[k] * z, z)
        data[k] = P + 0.002 * rng.normal(size=P.shape)
    c = Contact((0, 1, 2), np.zeros((1, 3)), np.array([1e-6]), kappa=mobile)
    new, _ = joint_primitives(sup, data, [c], kappa_mm=0.0125)
    x = onto_supports(np.zeros((1, 3)), [("plane", new[k]) for k in range(3)], cap_mm=1e-3)
    off = max(float(np.abs(primitive_distance("plane", new[k], x)).max()) for k in range(3))
    if mobile:
        assert off < 3e-6  # asked for 1e-6
    else:
        assert off > 2e-5


def _sunk(smooth: bool):
    """A fillet 0.1 mm sideways and 0.0017 mm deep in its floor: they still meet where they should,
    at an angle of 1.9 degrees."""
    data, seams = _fillet()
    off = np.array([0.1, 0, -(0.1**2) / (2 * R)])
    data[2] = data[2] + off
    sup = {0: ("plane", _frame([5, 5, 0], [0, 0, 1])),
           2: ("cylinder", _frame(np.array([R, 4, R]) + off, [0, 1, 0], R=R))}  # fmt: skip
    seam = replace(seams[0], smooth=((0, 2),) if smooth else ())
    return joint_primitives(sup, data, [seam], kappa_mm=0.0125)


def test_a_seam_that_should_be_smooth_loses_its_kink():
    new, info = _sunk(smooth=False)
    assert info["mismatch_after_mm"] < 1e-4
    depth = new[2]["R"] - (new[2]["O"] - new[0]["O"]) @ new[0]["z"]
    assert np.degrees(np.sqrt(2 * depth / R)) > 1.0  # the kink of two that meet at this depth
    new, info = _sunk(smooth=True)
    assert info["angle_before_deg"] == pytest.approx(1.9, abs=0.05)
    assert info["angle_after_deg"] < 0.1
    depth = new[2]["R"] - (new[2]["O"] - new[0]["O"]) @ new[0]["z"]
    assert abs(depth) < 1e-5
    assert info["data_change_max_mm"] < 0.005


KINDS = {"plane": {}, "cylinder": {"R": 4.0}, "sphere": {"R": 4.0},
         "cone": {"R": 4.0, "alpha": 0.3}, "torus": {"R": 9.0, "r": 2.0}}  # fmt: skip


def test_the_derivatives_match_finite_differences():
    """First ones of the distance by the parameters, second ones by the point and the parameters:
    what a step of Newton's method for the contact points needs."""
    from reshape.surfnet.joint import DOF, Surfaces

    rng = np.random.default_rng(4)
    own = [(k, _frame([1, 2, 3], [0.2, 0.3, 0.9], **size)) for k, size in KINDS.items()]
    surf = Surfaces.of(own, rng.normal(size=(5, 3)) + [2, 1, 0], np.full(5, 5.0))
    q, h = np.repeat(np.arange(5), 40), 1e-5
    X = rng.normal(size=(200, 3)) * 6 + [6, 2, 3]
    d, n, seen = surf.look(q, X)
    for i, (kind, f) in enumerate(own):
        assert d[q == i] == pytest.approx(primitive_distance(kind, f, X[q == i]), abs=1e-12)
        assert all(np.allclose(surf.frame(i, own[i])[key], f[key]) for key in f)
    J, H = surf.first(q, X, n, seen), surf.bend(q, n, seen)
    C, P = surf.turn(q, X, n, seen, H)
    for i in range(3):
        e = h * np.eye(3)[i]
        up, down = surf.look(q, X + e), surf.look(q, X - e)
        assert (up[0] - down[0]) / (2 * h) == pytest.approx(n[:, i], abs=1e-6)
        assert (up[1] - down[1]) / (2 * h) == pytest.approx(H[:, i], abs=1e-6)
    for i in range(DOF):
        p = np.zeros((5, DOF))
        p[:, i] = h
        up, down = (s.look(q, X) for s in (surf.moved(p), surf.moved(-p)))
        assert (up[0] - down[0]) / (2 * h) == pytest.approx(J[:, i], abs=1e-6)
        assert (up[1] - down[1]) / (2 * h) == pytest.approx(C[:, :, i], abs=1e-6)
    step = 1e-4
    for i, j in combinations_with_replacement(range(DOF), 2):

        def moved(a, b, i=i, j=j):
            p = np.zeros((5, DOF))
            p[:, i] += a * step
            p[:, j] += b * step
            return surf.moved(p).look(q, X)[0]

        twice = (moved(1, 1) - moved(1, -1) - moved(-1, 1) + moved(-1, -1)) / (4 * step**2)
        assert twice == pytest.approx(P[:, i, j], abs=2e-5), (i, j)
        assert np.allclose(P[:, i, j], P[:, j, i], atol=1e-12)


def test_a_change_of_the_frames_is_found_again():
    from reshape.surfnet.joint import DOF, Surfaces

    own = [(k, _frame([1, 2, 3], [0.2, 0.3, 0.9], **size)) for k, size in KINDS.items()]
    surf = Surfaces.of(own, np.random.default_rng(5).normal(size=(5, 3)), np.full(5, 5.0))
    p = np.random.default_rng(6).normal(scale=0.1, size=(5, DOF))
    p[:, 6:] *= surf.free
    assert surf.moved(p).change(surf) == pytest.approx(p, abs=1e-12)


def _tip(turn: float):
    """The narrow face 0 in z = 0 ends at the origin between the wall 1, y = 0, and the leaning
    cylinder 2: all three contain the x axis there, and its two edges part with the square of x.
    The nodes of face 0 are turned by ``turn`` about y, and so is its own refit."""
    c, s, r = math.cos(0.7), math.sin(0.7), 10.0
    n, along = np.array([0.0, c, s]), np.array([0.0, -s, c])
    a, b = (x.ravel() for x in np.meshgrid(np.linspace(0, 20, 9), np.linspace(0, 8, 6)))
    th, h = (x.ravel() for x in np.meshgrid(np.linspace(0, 1.2, 9), np.linspace(-8, 0, 6)))
    arc = np.outer(r * (1 - np.cos(th)), n) + np.outer(h, along)
    arc[:, 0] += r * np.sin(th)
    data = {0: np.c_[a, b, -math.tan(turn) * a], 1: np.c_[a, 0 * a, -b], 2: arc}
    sup = {0: ("plane", _frame([10, 4, -10 * math.tan(turn)], [math.sin(turn), 0, math.cos(turn)])),
           1: ("plane", _frame([10, 0, -4], [0, 1, 0])),
           2: ("cylinder", _frame(r * n, along, R=r))}  # fmt: skip
    return sup, data, Contact((0, 1, 2), np.zeros((1, 3)), np.array([1e-6]))


def _again(frames) -> float:
    """How far apart the two places are where the three surfaces have a point in common: there the
    edges of the narrow face cross, and between the two its walls run through each other."""
    (n0, o0), (n1, o1), (z, o2) = ((frames[k]["z"], frames[k]["O"]) for k in range(3))
    way = np.cross(n0, n1)
    p = np.linalg.solve([n0, n1, way], [n0 @ o0, n1 @ o1, 0.0]) - o2
    d, p = (v - (v @ z) * z for v in (way, p))  # across the cylinder's axis
    disc = (d @ p) ** 2 - (d @ d) * (p @ p - frames[2]["R"] ** 2)
    return 2.0 * math.sqrt(max(disc, 0.0)) / (d @ d) * float(np.linalg.norm(way))


@pytest.mark.parametrize("turn", [1e-3, -1e-3])
def test_three_faces_at_the_tip_of_a_narrow_one_keep_a_common_line(turn):
    sup, data, corner = _tip(turn)
    own = {k: frame for k, (_, frame) in sup.items()}
    assert _again(own) > 0.01
    new, info = joint_primitives(sup, data, [corner], kappa_mm=0.0125)
    assert info["lines"] == 0
    assert _again(own | new) > 0.005  # one common point is not enough
    corner = replace(corner, lines=((0, 1, 2),))
    new, info = joint_primitives(sup, data, [corner], kappa_mm=0.0125)
    assert info["converged"]
    assert info["lines"] == 1
    assert info["line_before_deg"] == pytest.approx(math.degrees(1e-3 * math.sin(0.7)), rel=0.01)
    assert math.radians(info["line_after_deg"]) < 2e-5
    assert info["mismatch_after_mm"] < 1e-5
    assert _again(new) < 3e-4
    assert info["data_change_max_mm"] < 0.02


def test_the_forces_on_a_common_line_are_those_of_its_volume():
    """Against finite differences of what the contact costs, its points held where they are."""
    from reshape.surfnet.joint import DOF, Surfaces, _Contacts

    rng = np.random.default_rng(8)
    own = [(k, _frame([1 + i, 2, 3 - i], [0.2 * i, 0.3, 0.9 - 0.4 * i], **KINDS[k]))
           for i, k in enumerate(("torus", "cone", "plane"))]  # fmt: skip
    surf = Surfaces.of(own, rng.normal(size=(3, 3)) + [2, 1, 0], np.full(3, 5.0))
    X = rng.normal(size=(4, 3)) * 3 + [6, 2, 3]
    corner = Contact((0, 1, 2), X, np.ones(4), lines=((2, 0, 1),))
    held = _Contacts([corner], {0: 0, 1: 1, 2: 2}, 1e-9)

    def cost(p: np.ndarray) -> float:
        return float(held._cost(X, held._look(surf.moved(p), X)[0]) @ held.share)

    g = held.system(surf, newton=False)[2].reshape(3, DOF)
    h, got = 1e-6, np.zeros((3, DOF))
    for at in np.ndindex(got.shape):
        p = np.zeros((3, DOF))
        p[at] = h
        got[at] = (cost(p) - cost(-p)) / (2 * h)
    assert np.abs(got).max() > 1e6  # the volume's: a distance of 1 mm costs 1
    ok = np.ones(got.shape, bool)
    ok[:, 6:] = surf.free
    assert got[ok] == pytest.approx(2.0 * g[ok], rel=1e-5, abs=1e-5 * np.abs(got).max())


def _strip():
    """A strip of a wall, 20 mm long and 0.04 mm wide, between the rims of two plates; the lower
    one is off by 0.004 mm. The data hardly say how the strip is turned about its long axis."""
    rng = np.random.default_rng(7)
    a, b = np.meshgrid(np.linspace(0, 20, 21), np.linspace(0, 8, 6))
    flat = np.c_[a.ravel(), b.ravel(), np.zeros(a.size)]
    wall = np.c_[a.ravel(), np.zeros(a.size), 0.005 * b.ravel()]
    data = {0: wall, 1: flat, 2: flat + [0, 0, 0.04]}
    data = {k: P + rng.normal(0, 0.002, P.shape) for k, P in data.items()}
    x = np.c_[np.linspace(0, 20, 15), np.zeros(15), np.zeros(15)]
    seams = [Contact((0, 1), x, np.full(15, 1e-5)),
             Contact((0, 2), x + [0, 0, 0.04], np.full(15, 1e-5))]  # fmt: skip
    sup = {0: ("plane", _frame([10, 0, 0.02], [0, 1, 0.02])),
           1: ("plane", _frame([10, 4, -0.004], [0, 0, 1])),
           2: ("plane", _frame([10, 4, 0.04], [0, 0, 1]))}  # fmt: skip
    return sup, data, seams


def test_a_narrow_strip_comes_to_rest():
    """It could turn on and on at next to no cost to its data."""
    sup, data, seams = _strip()
    new, info = joint_primitives(sup, data, seams, kappa_mm=0.0125)
    assert info["converged"]
    assert info["iterations"] <= 6
    assert info["data_change_max_mm"] < 0.02
    again, second = joint_primitives(sup, data, seams, kappa_mm=0.0125, initial=new)
    assert second["iterations"] <= 2
    for k, f in new.items():
        assert primitive_distance("plane", again[k], data[k]) == pytest.approx(
            primitive_distance("plane", f, data[k]), abs=1e-5
        )


@pytest.mark.parametrize("off", [0.002, 0.02])
def test_two_balls_that_touch_slide_along_each_other(off):
    """A ball of radius 5 in a hollow one of radius 6, both off by ``off``: the common point runs
    far when they move, and their normals say nothing about how far."""
    rng = np.random.default_rng(8)
    c = {0: np.array([0, 0, 6.0]), 1: np.array([0, 0, 5.0])}
    data = {}
    for k, size in ((0, 6.0), (1, 5.0)):
        P = rng.normal(size=(80, 3)) * [1, 1, 0.3] - [0, 0, 1.5]
        P *= size / np.linalg.norm(P, axis=1)[:, None]
        data[k] = c[k] + P + rng.normal(0, 0.002, P.shape)
    shift = off * np.array([0.7, -0.5, 0.4])
    sup = {0: ("sphere", _frame(c[0], [0, 0, 1], R=6.0)),
           1: ("sphere", _frame(c[1] + shift, [0, 0, 1], R=5.0))}  # fmt: skip
    seam = Contact((0, 1), np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]]), np.full(3, 1e-6))
    new, info = joint_primitives(sup, data, [seam], kappa_mm=0.0125)
    assert info["converged"]
    assert info["iterations"] <= 12
    assert info["mismatch_after_mm"] < 2e-5
    # they may cross in a small circle about the contact: 0.1 mm sideways are 0.00017 mm in depth
    a, b = (new[k]["O"] for k in (0, 1))
    assert new[0]["R"] - new[1]["R"] - np.linalg.norm(a - b) == pytest.approx(0, abs=3e-4)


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


def _two_fillets():
    """Two fillets, each between a floor and a wall of its own, 100 mm apart: refits with noise."""
    data, seams = _fillet()
    noise, sup, points, contacts = np.random.default_rng(6), {}, {}, []
    for i in (0, 1):
        at = np.array([100.0 * i, 0, 0])
        sup |= {3 * i: ("plane", _frame(at + [5, 5, 0.004], [0, 0, 1])),
                3 * i + 1: ("plane", _frame(at + [-0.004, 5, 5], [1, 0, 0])),
                3 * i + 2: ("cylinder", _frame(at + [3.003, 4, R], [0, 1, 0], R=R))}  # fmt: skip
        points |= {3 * i + k: at + d + noise.normal(0, 0.002, d.shape) for k, d in data.items()}
        contacts += [replace(c, faces=tuple(3 * i + k for k in c.faces), points=at + c.points)
                     for c in seams]  # fmt: skip
    return sup, points, contacts


def test_groups_that_do_not_meet_are_adjusted_on_their_own():
    sup, points, contacts = _two_fillets()
    both, info = joint_primitives(sup, points, contacts, kappa_mm=0.0125)
    assert info["groups"] == 2
    assert info["converged"]
    assert info["contacts"] == 4
    for i in (0, 1):
        one, _ = joint_primitives(sup, points, contacts[2 * i : 2 * i + 2], kappa_mm=0.0125)
        assert set(one) == {3 * i, 3 * i + 1, 3 * i + 2}
        assert all(np.array_equal(one[k][key], both[k][key]) for k in one for key in one[k])


def test_a_group_that_is_still_the_same_is_not_adjusted_again():
    """The second fillet loses its wall between two calls: the first keeps its result, to the last
    bit; and one whose data count more than before is adjusted anew."""
    sup, points, contacts = _two_fillets()
    done, sigma = {}, dict.fromkeys(sup, 0.002)
    opts = {"kappa_mm": 0.0125, "done": done}
    old, _ = joint_primitives(sup, points, contacts, sigma_mm=sigma, **opts)
    new, info = joint_primitives(sup, points, contacts[:3], sigma_mm=sigma, initial=old, **opts)
    assert set(new) == {0, 1, 2, 3, 5}
    assert all(new[k] is old[k] for k in (0, 1, 2))
    assert new[5] is not old[5]
    assert info["groups"] == 2
    assert len(done) == 3
    stiff, _ = joint_primitives(sup, points, contacts[:3], sigma_mm=sigma | {0: 0.0002},
                                initial=new, **opts)  # fmt: skip
    assert stiff[2] is not new[2]
    assert stiff[5] is new[5]
