"""``without_end_slivers``: micron-wide end spans go only where the surface stays the same."""

import numpy as np
import pytest

from reshape.geometry.bspline import Patch, extend_domain, insert_knots, without_end_slivers


def _arc(a0: float, a1: float, r: float) -> tuple[np.ndarray, np.ndarray]:
    """Poles and weights of one rational quadratic arc."""
    h = 0.5 * (a1 - a0)
    m = 0.5 * (a0 + a1)
    P = [[np.cos(a0), np.sin(a0)], [np.cos(m) / np.cos(h), np.sin(m) / np.cos(h)],
         [np.cos(a1), np.sin(a1)]]  # fmt: skip
    return r * np.array(P), np.array([1.0, np.cos(h), 1.0])


def _cylinder(angles, r: float = 8.0, length: float = 40.0) -> Patch:
    """A cylinder face as CAD files hold it: one arc per knot span, joints of multiplicity 2."""
    P, W, k = [], [], [angles[0]] * 3
    for i, (a, b) in enumerate(zip(angles[:-1], angles[1:], strict=True)):
        p, w = _arc(a, b, r)
        P += list(p if i == 0 else p[1:])
        W += list(w if i == 0 else w[1:])
        k += [b, b]
    k += [angles[-1]]
    poles = np.array([[[x, y, z] for z in (0.0, length)] for x, y in P]) + [50.0, -30.0, 10.0]
    return Patch(poles, np.repeat(np.array(W)[:, None], 2, 1), np.array(k),
                 np.array([0.0, 0.0, 1.0, 1.0]), 2, 1)  # fmt: skip


def _far(a: Patch, b: Patch) -> float:
    """Largest distance at equal parameters on a grid that is dense near all four ends."""
    end = np.r_[0.0, np.geomspace(1e-7, 1e-2, 30)]
    s = np.unique(np.r_[end, np.linspace(0, 1, 60), 1 - end])
    (u0, u1), (v0, v1) = a.u_range, a.v_range
    u, v = np.meshgrid(u0 + (u1 - u0) * s, v0 + (v1 - v0) * s)
    return float(np.linalg.norm(a.evaluate(u.ravel(), v.ravel())
                                - b.evaluate(u.ravel(), v.ravel()), axis=1).max())  # fmt: skip


@pytest.mark.parametrize("end", [0, 1])
def test_a_micron_wide_arc_gives_way_to_its_neighbour(end):
    angles = [1.4e-5, 0.126, 0.252, 0.378]
    angles = [0.0, *angles] if end == 0 else [*angles, 0.378 + 1.4e-5]
    p = _cylinder(angles)
    q, change = without_end_slivers(p, "uv", 0.25, 1e-6)
    assert (q.nu, q.nv) == (p.nu - 2, p.nv)
    assert (q.u_range, q.v_range) == (p.u_range, p.v_range)
    # arcs of different length run at slightly different speeds: a shift along the surface of
    # under a thousandth of the strip's width (1.1e-4 mm), and the bound is sharp
    assert change < 1.1e-7
    assert 0.9 * change <= _far(p, q) <= change + 1e-12


def test_both_directions_and_the_domain_grows_from_the_new_span():
    base = _cylinder([0.0, 0.126, 0.252])
    p = extend_domain(base, 0.0, 0.252, -1.8e-5, 1.0)  # one span still
    strip = insert_knots(p, v_new=[0.0])  # and now a strip 7e-4 mm wide
    q, change = without_end_slivers(strip, "uv", 0.25, 1e-6)
    assert q.nv == 2
    assert max(change, _far(strip, q)) < 1e-10
    kept, _ = without_end_slivers(strip, "u", 0.25, 1e-6)
    assert kept.nv == 3  # only the directions asked for


def test_a_strip_that_bends_away_is_kept():
    base = _cylinder([0.0, 0.126, 0.252])
    p = insert_knots(extend_domain(base, 0.0, 0.252, -1e-3, 1.0), v_new=[0.0])
    poles = p.poles.copy()
    poles[:, 0] += [0.0, 0.0, 0.02]  # half of the strip's width of 0.04 mm
    bent = p.with_poles(poles)
    q, change = without_end_slivers(bent, "uv", 0.25, 1e-6)
    assert (q.nv, change) == (bent.nv, 0.0)
    loose, bound = without_end_slivers(bent, "uv", 0.25, 0.1)
    assert loose.nv == 2
    assert 0.0199 < _far(bent, loose) <= bound + 1e-12


def test_a_wide_end_span_and_a_single_span_are_kept():
    p = _cylinder([0.0, 0.126, 0.252])
    q, change = without_end_slivers(p, "uv", 0.25, 1e-6)
    assert (q.nu, change) == (p.nu, 0.0)
    one = _cylinder([0.0, 1e-3])
    assert without_end_slivers(one, "uv", 0.25, 1e-6)[0].nu == one.nu
