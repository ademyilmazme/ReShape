"""The nearest boxes of points that lie together (``geometry.boxes``)."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.geometry.boxes import GROUP, Near, box_distance, neighbours


def _boxes(rng, n: int):
    lo = rng.uniform(0.0, 100.0, (n, 3))
    return lo, lo + rng.exponential(4.0, (n, 3)) * (rng.random((n, 3)) > 0.3)  # some are flat


@pytest.mark.parametrize("size", [1, 7, GROUP])
def test_groups_hold_every_point_once_and_lie_together(size):
    rng = np.random.default_rng(1)
    P = np.vstack([rng.normal(0.0, 1.0, (400, 3)), rng.normal(50.0, 1.0, (300, 3))])
    P[17] = np.nan
    groups = list(neighbours(P, size))
    rows = np.sort(np.concatenate(groups))
    assert rows.tolist() == [i for i in range(700) if i != 17]
    assert max(map(len, groups)) <= size
    both = [g for g in groups if g.min() < 400 <= g.max()]
    assert len(both) <= 1  # the two clouds are 50 mm apart
    assert not list(neighbours(np.zeros((0, 3))))


def test_the_distance_to_a_box_is_the_one_to_its_nearest_point():
    rng = np.random.default_rng(2)
    lo, hi = _boxes(rng, 50)
    for p in rng.uniform(-10.0, 120.0, (20, 3)):
        want = np.linalg.norm(p - np.clip(p, lo, hi), axis=1)
        np.testing.assert_allclose(box_distance(p, lo, hi), want, atol=1e-12)


@pytest.mark.parametrize("spread", [0.0, 0.5, 40.0])
def test_a_point_gets_its_boxes_in_the_order_it_would_get_from_all(spread):
    """The search ends at a limit that shrinks while it runs, as a found foot makes it."""
    rng = np.random.default_rng(3)
    lo, hi = _boxes(rng, 800)
    inside = rng.uniform(lo, hi)  # what the search is after: one point in every box
    n = 0
    for centre in rng.uniform(-20.0, 130.0, (12, 3)):
        P = centre + spread * rng.normal(0.0, 1.0, (9, 3))
        near = Near(lo, hi, P)
        for p in P:
            d = np.linalg.norm(inside - p, axis=1)
            want, best = [], np.inf
            far = box_distance(p, lo, hi)
            for i in np.argsort(far, kind="stable"):
                if far[i] > best:
                    break
                want.append(int(i))
                best = min(best, d[i])
            got, now = [], [np.inf]
            for i in near.first(p, lambda now=now: now[0]):
                got.append(i)
                now[0] = min(now[0], d[i])
            assert got == want
            assert now[0] == d.min()
            n += len(got)
    assert n < 0.25 * 12 * 9 * 800


def test_without_a_limit_all_boxes_come():
    rng = np.random.default_rng(4)
    lo, hi = _boxes(rng, 60)
    p = np.array([500.0, 0.0, 0.0])
    got = list(Near(lo, hi, p[None]).first(p, lambda: np.inf))
    assert got == np.argsort(box_distance(p, lo, hi), kind="stable").tolist()
    none = Near(np.zeros((0, 3)), np.zeros((0, 3)), p[None])
    assert not list(none.first(p, lambda: np.inf))
