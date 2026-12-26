"""The ends and corners of planar sections (``slicing``), and the parameters they give.

* **Turning** (``chord_turning``): how much the chords before and after a point of a section turn,
  over a window of one length for the whole section, so that a fine mesh and a coarse one show the
  same ends.
* **Anchor** (``anchor``): the end that turns the most, where the parameter u starts, and whether
  it is a corner of the section or a round that the points resolve.
* **Corners followed** (``followed``, ``shared``): the wall of a cooling passage or a duct has
  several tight corners, and from section to section they are at other shares of the perimeter (at
  the ribs, or where the passage widens). With u by arc length alone a corner then runs across the
  lines of the surface, which needs knots as dense as the corner is tight in both directions: of the
  six passage walls of a turbine blade that are one spline each, four were off by 0.15 to 0.33 mm
  that way with 70 by 70 spans. A corner that is there in most of the sections has one u in all of
  them: they are within 0.05 to 0.09 mm with half as many.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import PchipInterpolator

ANCHOR_SHARE = 1.0 / 16.0  # the anchor's scale: this share of the section's length
CANDIDATES = 12  # ends and corners per section (distinct turning maxima),
ENDS = 4  # of which the first are candidates for the anchor
CORNER_TURN = np.radians(50.0)  # over the anchor's scale: a circle turns by 22.5 degrees
FADED = 0.6  # of that: a corner found in one section may be this much rounder in another
STEP = 0.75 * ANCHOR_SHARE  # a corner moves by at most this share of the section to the next one
SEEN = 0.75  # of the sections: a corner that is shared
APART = 0.02  # shared corners (and the seam) are at least this share of the section apart


def arc(Q: np.ndarray) -> tuple[np.ndarray, float]:
    """The arc length at each point of a closed polyline from its first one, and in all."""
    d = np.linalg.norm(np.roll(Q, -1, axis=0) - Q, axis=1)
    return np.r_[0.0, np.cumsum(d)[:-1]], float(d.sum())


def apart(s: np.ndarray, s0: float, L: float) -> np.ndarray:
    """The distances along a loop of length ``L`` from the place ``s0``, the shorter way."""
    return np.abs((s - s0 + 0.5 * L) % L - 0.5 * L)


def at(Q: np.ndarray, s: np.ndarray, L: float, x: np.ndarray) -> np.ndarray:
    """Points of the closed polyline ``Q`` (arc lengths ``s``, length ``L``) at arc lengths
    ``x`` (any real: taken modulo ``L``)."""
    ext = np.r_[s, L]
    Qe = np.concatenate([Q, Q[:1]])
    x = np.mod(x, L)
    return np.stack([np.interp(x, ext, Qe[:, k]) for k in range(Q.shape[1])], 1)


def chord_turning(Q: np.ndarray, w: float) -> tuple[np.ndarray, np.ndarray]:
    """Per point of the closed 2D polyline ``Q``: the signed turning of the chords over the
    arc length ``w`` before and after it (``theta``, about ``kappa * w`` on a smooth curve)
    and its excess over the mean turning a window further on each side (about the angle of a
    corner at the point: the curvature's part cancels to first order)."""
    s, L = arc(Q)

    def theta(c):
        p0, p1, p2 = at(Q, s, L, c - w), at(Q, s, L, c), at(Q, s, L, c + w)
        a, b = p1 - p0, p2 - p1
        return np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(axis=1))

    th = theta(s)
    return th, th - 0.5 * (theta(s - w) + theta(s + w))


def candidates(Q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """The candidate ends of a counter-clockwise section: points of the largest turning at
    the scale ``ANCHOR_SHARE`` of its length, each the largest within that scale of itself
    (at most ``CANDIDATES``, the first the largest); their turning; the scale (mm)."""
    s, L = arc(Q)
    W = ANCHOR_SHARE * L
    th, _ = chord_turning(Q, W)
    out: list[int] = []
    for i in np.argsort(-th):
        if th[i] <= 0.0 or len(out) == CANDIDATES:
            break
        if all(apart(s[i], s[j], L) > W for j in out):
            out.append(int(i))
    return np.asarray(out, np.int64), th[out], W


def anchor(Q: np.ndarray, i0: int, W: float, noise: np.ndarray,
           target: float) -> tuple[int, bool]:  # fmt: skip
    """The anchor near the candidate ``i0`` of a counter-clockwise section ``Q``: the point
    within ``W`` of it farthest out along the bisector of the chords of length ``W`` before
    and after it; and whether it is a corner. At the spacing ``w`` of the points about it
    (twice their mean within ``W``):

    * its excess turning exceeds what the facet noise can produce, ``8 d / w`` (``d``: the
      facets' sag there, ``noise`` per point); and
    * each side, extrapolated from its points at ``w``, ``2 w`` and ``3 w`` from the anchor
      (a quadratic), reaches it within ``target`` plus that extrapolation's noise (``7 d``):
      the sides of a round that the points do not resolve meet outside it, by about its
      radius, so a blunt trailing edge is no corner, and a smooth surface holds it better than
      a seam would.
    """
    s, L = arc(Q)
    p = at(Q, s, L, np.array([s[i0] - W, s[i0], s[i0] + W]))
    t0 = (p[1] - p[0]) / max(float(np.linalg.norm(p[1] - p[0])), 1e-300)
    t1 = (p[2] - p[1]) / max(float(np.linalg.norm(p[2] - p[1])), 1e-300)
    bis = t0 - t1
    near = np.flatnonzero(apart(s, s[i0], L) <= W)
    i = int(near[np.argmax(Q[near] @ bis)]) if np.linalg.norm(bis) > 0.0 else i0
    w = 4.0 * W / len(near)
    _, excess = chord_turning(Q, w)
    d = float(noise[apart(s, s[i], L) <= 3.0 * w].max())
    if excess[i] <= 8.0 * d / w:
        return i, False
    gap = 0.0
    for side in (-1.0, 1.0):  # p(0) = 3 p(w) - 3 p(2w) + p(3w)
        p1, p2, p3 = at(Q, s, L, s[i] + side * w * np.array([1.0, 2.0, 3.0]))
        gap = max(gap, float(np.linalg.norm(3.0 * p1 - 3.0 * p2 + p3 - Q[i])))
    return i, gap <= target + 7.0 * d


def followed(places: list[np.ndarray], turns: list[np.ndarray], first: int) -> np.ndarray:
    """The corners that most sections share: per section (row) the place of each, as a share of the
    section from its anchor. ``places``, ``turns``: every section's candidate ends (without its
    anchor) and how much they turn. Each corner of the section ``first`` is followed from there to
    both ends, to the nearest one of the next section; where one does not show it (a hole is
    there) its place is interpolated. None (no columns) unless all are apart in every section."""
    n = len(places)
    tracks = []
    for a in places[first][turns[first] >= CORNER_TURN].tolist():
        track = {first: a}
        for step in (1, -1):
            k, last = first + step, a
            while 0 <= k < n:
                here = places[k][turns[k] >= FADED * CORNER_TURN]
                near = here[np.abs(here - last) <= STEP]
                if len(near):
                    last = track[k] = float(near[np.argmin(np.abs(near - last))])
                k += step
        if len(track) >= SEEN * n:
            seen = sorted(track)
            tracks.append(np.interp(np.arange(n), seen, [track[k] for k in seen]))
    if not tracks:
        return np.zeros((n, 0))
    M = np.stack(sorted(tracks, key=lambda t: t[first]), axis=1)
    gaps = np.diff(np.c_[np.zeros(n), M, np.ones(n)], axis=1)
    return M if gaps.min() > APART else np.zeros((n, 0))


def shared(s: np.ndarray, corners: np.ndarray, at_u: np.ndarray) -> np.ndarray:
    """The parameters of the points of a section at the shares ``s`` of its length, which put its
    ``corners`` (shares too) at ``at_u``: monotone, with a continuous derivative all round."""
    x, y = np.r_[0.0, corners, 1.0], np.r_[0.0, at_u, 1.0]

    def round_(v: np.ndarray) -> np.ndarray:
        return np.r_[v[:-1] - 1.0, v, v[1:] + 1.0]

    return np.clip(PchipInterpolator(round_(x), round_(y))(s), 0.0, 1.0)


__all__ = ["ANCHOR_SHARE", "ENDS", "anchor", "apart", "arc", "at", "candidates", "chord_turning",
           "followed", "shared"]  # fmt: skip
