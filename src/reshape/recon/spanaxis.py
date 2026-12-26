"""The axis across which planes cut a wall that goes round (``slicing``), from one of its two ends
to the other. No plane across it may meet both.

* ``span_axis``: the direction in which both end loops are flattest.
* ``ruled_axis``: where an end is not flat (a window opens it on one side), the direction all of the
  wall runs along: its normals are perpendicular to it.
* ``round_axis``: where neither is one (a root that changes from a rectangle into the outline of a
  blade, cut slantwise below and by two deep notches above), the direction across which planes hold
  most of the wall, found by a search from the normals of the ends and the other two.
"""

from __future__ import annotations

import numpy as np

RULED = 0.02  # of the squared normals' part along the axis of a wall that runs along it, at most
STATIONS = 20  # planes that tell how much of a wall the sections across an axis hold
SEARCHED = 20_000  # triangles that stand for all of them in the search
TILTS = (0.2, 0.1, 0.05, 0.025, 0.0125)  # rad: steps of the search


def _flattest(loops: list[np.ndarray], size: float) -> np.ndarray:
    """The unit direction in which the loops of points are flattest (least squares over them, each
    about its own centroid), again without the points off by more than thrice the median (a notch
    of a loop up the side). ``size``: of the whole wall (mm)."""
    keep = [np.ones(len(X), bool) for X in loops]
    for _ in range(2):  # each loop about the centroid of its kept points
        S = [X - X[k].mean(axis=0) for X, k in zip(loops, keep, strict=True)]
        axis = np.linalg.svd(np.concatenate([x[k] for x, k in zip(S, keep, strict=True)]),
                             full_matrices=False)[2][2]  # fmt: skip
        r = [np.abs(x @ axis) for x in S]
        lim = 3.0 * float(np.median(np.concatenate(r))) + 1e-12 * size
        keep = [x <= lim for x in r]
    return axis


def _from_a_to_b(axis: np.ndarray, A: np.ndarray, B: np.ndarray) -> np.ndarray | None:
    """The axis turned from the end ``A`` to the end ``B``; ``None`` when they overlap along it (no
    plane across it separates them)."""
    if axis @ (B.mean(axis=0) - A.mean(axis=0)) < 0.0:
        axis = -axis
    return axis if (A @ axis).max() < (B @ axis).min() else None


def span_axis(P: np.ndarray, end_a: np.ndarray, end_b: np.ndarray) -> np.ndarray | None:
    """Unit span axis from end ``a`` to end ``b``: the direction in which both end loops are
    flattest (their common normal for planar parallel ends, the mean normal for tilted ones), or
    ``None`` when they overlap along it."""
    A, B = P[end_a], P[end_b]
    return _from_a_to_b(_flattest([A, B], float(np.ptp(P))), A, B)


def _normals(P: np.ndarray, tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The normals of the triangles, as long as twice their areas, and these lengths."""
    t = P[tri]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return n, np.maximum(np.linalg.norm(n, axis=1), 1e-300)


def ruled_axis(P: np.ndarray, tri: np.ndarray, end_a: np.ndarray, end_b: np.ndarray,
               most: float = RULED) -> np.ndarray | None:  # fmt: skip
    """Unit axis from end ``a`` to end ``b`` that the wall runs along: its normals, by area, are
    perpendicular to it as nearly as to any direction. ``None`` where they are not (``most``),
    or the loops overlap along it."""
    n, w = _normals(P, tri)
    lam, vec = np.linalg.eigh((n / w[:, None]).T @ n)
    if lam[0] > most * lam.sum():
        return None
    return _from_a_to_b(vec[:, 0], P[end_a], P[end_b])


def _held(P: np.ndarray, tri: np.ndarray, n: np.ndarray, w: np.ndarray, axis: np.ndarray) -> float:
    """The mean length (mm) on the wall of the shortest quarter of ``STATIONS`` sections across
    ``axis``, evenly from the lowest to the highest point of the triangles. (The length of the
    section of one is a tent over its heights, the area below it that of the triangle seen along
    the axis.)"""
    s = np.sort((P @ axis)[tri], axis=1)
    lo, hi = float(s[:, 0].min()), float(s[:, 2].max())
    h = lo + (hi - lo) * (np.arange(STATIONS) + 0.5) / STATIONS
    seen = np.sqrt(np.clip(w**2 - (n @ axis) ** 2, 0.0, None))
    low, mid, top = (s[:, k, None] for k in range(3))
    tent = np.minimum((h - low) / np.maximum(mid - low, 1e-300),
                      (top - h) / np.maximum(top - mid, 1e-300))  # fmt: skip
    length = (seen / np.maximum(s[:, 2] - s[:, 0], 1e-300)) @ np.clip(tent, 0.0, 1.0)
    return float(np.sort(length)[: STATIONS // 4].mean())


def round_axis(P: np.ndarray, tri: np.ndarray, end_a: np.ndarray, end_b: np.ndarray
               ) -> np.ndarray | None:  # fmt: skip
    """Unit axis from end ``a`` to end ``b`` across which the sections hold most of the wall: the
    shortest of them are the longest (``_held``). Searched in steps (``TILTS``) from the best of the
    ends' own normals, their common one, the axis the wall most nearly runs along and the line
    between the middles of the ends; ``None`` when the ends overlap along each of these."""
    A, B = P[end_a], P[end_b]
    some = tri[:: max(1, len(tri) // SEARCHED)]
    n, w = _normals(P, some)
    size = float(np.ptp(P))
    first = [_flattest(loops, size) for loops in ([A], [B], [A, B])]
    first.append(B.mean(axis=0) - A.mean(axis=0))
    if (ruled := ruled_axis(P, some, end_a, end_b, most=1.0)) is not None:
        first.append(ruled)
    best, axis = 0.0, None

    def tried(way: np.ndarray) -> bool:
        nonlocal best, axis
        way = _from_a_to_b(way / max(float(np.linalg.norm(way)), 1e-300), A, B)
        long = 0.0 if way is None else _held(P, some, n, w, way)
        if long <= best * (1.0 + 1e-9):
            return False
        best, axis = long, way
        return True

    for way in first:
        tried(way)
    if axis is None:
        return None
    for tilt in TILTS:
        while True:
            at = axis
            e1 = np.cross(at, np.eye(3)[int(np.argmin(np.abs(at)))])
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(at, e1)
            turns = np.arange(8) * 0.25 * np.pi
            better = [tried(at + tilt * (np.cos(t) * e1 + np.sin(t) * e2)) for t in turns]
            if not any(better):
                break
    return axis


__all__ = ["round_axis", "ruled_axis", "span_axis"]
