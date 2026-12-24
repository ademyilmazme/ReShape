"""Which of many boxes to look into for the nearest thing to a point, nearest box first.

The distance to a box is a lower bound of the distance to what is in it. A part of 2800 faces and
7400 edges has as many boxes, and to compute and sort their distances for one point took 1 ms:
twice the few projections that are left to do (SimJEB 394, 166 000 nodes, three times over). Points
beside each other have the same boxes in reach. The distances are taken once from the box round a
group of points, and each point sorts only those within the group's reach. A point gets its boxes
in the same order as from all of them."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np

GROUP = 32  # points that share a look at all the boxes


def box_distance(p: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Distance from ``p`` to each box (``lo``, ``hi`` are (m, 3)); 0 inside."""
    d = np.maximum(np.maximum(lo - p, p - hi), 0.0)
    return np.sqrt((d * d).sum(axis=1))


def neighbours(points: np.ndarray, size: int = GROUP) -> Iterator[np.ndarray]:
    """The rows of ``points`` (n, 3) in groups of at most ``size`` that lie together. Rows that
    are not finite are in none."""
    stack = [np.flatnonzero(np.isfinite(points).all(axis=1))]
    while stack:
        rows = stack.pop()
        if len(rows) > size:
            P = points[rows]
            half = len(rows) // 2
            order = np.argpartition(P[:, np.argmax(np.ptp(P, axis=0))], half)
            stack += [rows[order[half:]], rows[order[:half]]]
        elif len(rows):
            yield rows


class Near:
    """Boxes seen from a group of points."""

    def __init__(self, lo: np.ndarray, hi: np.ndarray, points: np.ndarray) -> None:
        a, b = points.min(axis=0), points.max(axis=0)
        gap = np.maximum(np.maximum(lo - b, a - hi), 0.0)
        self._bound = np.sqrt((gap * gap).sum(axis=1))  # no point of the group is closer
        self._lo, self._hi = lo, hi
        self._take(max(float(np.linalg.norm(b - a)), float(self._bound.min(initial=0.0))))

    def _take(self, reach: float) -> None:
        near = self._bound <= reach
        self._rows = np.flatnonzero(near)
        self._some = self._lo[self._rows], self._hi[self._rows]
        self._left = float(self._bound[~near].min(initial=np.inf))  # closest one left out

    def first(self, p: np.ndarray, limit: Callable[[], float]) -> Iterator[int]:
        """The boxes in the order of their distance from ``p``, a point of the group, as long as
        that is not above ``limit()``. Boxes at the same distance come in their own order."""
        done = 0
        while True:
            far = box_distance(p, *self._some)
            for i in np.argsort(far, kind="stable")[done:].tolist():
                if far[i] > limit():
                    return
                if far[i] >= self._left:  # one that was left out may be closer
                    break
                done += 1
                yield int(self._rows[i])
            if self._left > (most := limit()) or self._left == np.inf:
                return
            self._take(min(most, 2.0 * self._left))


__all__ = ["GROUP", "Near", "box_distance", "neighbours"]
