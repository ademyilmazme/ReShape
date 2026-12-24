"""A B-spline on any range of its parameter, as a CAD kernel evaluates it (report 39).

Evaluation here knows one knot vector and clips to it. The kernel does not: a periodic curve or
surface repeats past its last knot, and an open one goes on with the polynomial of its end span.
An edge may run across the seam of its own closed curve, and the pcurve of a kernel-built edge
can overshoot the knots of its surface by a thousandth of their range. Clipped, the rest of such
an edge is compared with a single point: a gap of 1.2 mm passes for none, and an exact prism for
one with a gap of 30 mm. ``covering`` returns poles and knots of the *same* B-spline that hold the
whole range, ``window`` those of exactly this range."""

from __future__ import annotations

import math

import numpy as np

from .bspline import (
    Patch,
    _collocation_matrix,
    _extend_axis0,
    _from_homogeneous,
    _homogeneous,
    _reparam_axis0,
    greville,
    is_clamped,
    knot_tol,
)

OVERSHOOT = 0.1  # share of the knots' range an end polynomial is continued by (SimJEB 466: 0.041)
MAX_PERIODS = 64
CLOSED = 1e-9  # share of a period: a side as near to a whole one as this is closed


def covering(
    pw: np.ndarray, knots: np.ndarray, p: int, lo: float, hi: float, period: float | None = None
) -> tuple[np.ndarray, np.ndarray] | None:
    """Homogeneous poles (axis 0) and knots that hold ``[lo, hi]``, of the B-spline given by
    ``pw``, ``knots`` (one period of a periodic one) and degree ``p``; the given ones where they
    do already. ``None``: the range leaves an open B-spline by more than ``OVERSHOOT``."""
    k = np.asarray(knots, float)
    a, b = float(k[p]), float(k[-p - 1])
    if a <= lo and hi <= b:
        return pw, k
    if not period and max(a - lo, hi - b) > OVERSHOOT * (b - a):
        return None
    if not is_clamped(k, p):  # a smooth seam keeps the knots of the neighbouring periods
        pw, k = _reparam_axis0(pw, k, p, p)
    if period:
        first = math.floor((lo - a) / period)
        n = max(1, math.ceil((hi - a) / period) - first)
        if n > MAX_PERIODS:
            return None
        inner = k[p + 1 : -1]
        k = np.concatenate([k[: p + 1], *(inner + j * period for j in range(n)),
                            k[-1:] + (n - 1) * period])  # fmt: skip
        return np.concatenate([pw, *[pw[1:]] * (n - 1)]), k + first * period
    pw, k = pw.copy(), k.copy()
    if lo < a:  # only the poles of the first span change
        pw[: p + 1], k[: 2 * p + 2] = _extend_axis0(pw[: p + 1], k[: 2 * p + 2], p, lo,
                                                    float(k[p + 1]))  # fmt: skip
    if hi > b:
        i = len(pw) - p - 1
        pw[i:], k[i:] = _extend_axis0(pw[i:], k[i:], p, float(k[i + p]), hi)
    return pw, k


def _rebuilt(patch: Patch, pw: np.ndarray, uk: np.ndarray, vk: np.ndarray) -> Patch | None:
    """``patch`` on other knots. ``None`` when a weight is not positive: beyond the knots the end
    polynomial of the weights can go through zero."""
    if not (pw[..., -1] > 0.0).all():
        return None
    new = _from_homogeneous(pw, uk, vk, patch.p, patch.q)
    if np.ptp(patch.weights) > 0.0:
        return new
    # equal weights stay equal: the solves leave rounding, and that would make it rational
    return Patch(new.poles, np.full_like(new.weights, patch.weights.flat[0]), uk, vk,
                 patch.p, patch.q)  # fmt: skip


def patch_covering(
    patch: Patch, lo: np.ndarray, hi: np.ndarray, periods: tuple[float | None, float | None]
) -> Patch | None:
    """``patch`` on knots that hold the parameter box ``[lo, hi]`` (``covering`` both ways);
    ``None`` too when its weights do not stay positive as far as that."""
    got = covering(_homogeneous(patch), patch.uknots, patch.p, float(lo[0]), float(hi[0]),
                   periods[0])  # fmt: skip
    if got is None:
        return None
    pw, uk = got
    got = covering(np.swapaxes(pw, 0, 1), patch.vknots, patch.q, float(lo[1]), float(hi[1]),
                   periods[1])  # fmt: skip
    if got is None:
        return None
    if uk is patch.uknots and got[1] is patch.vknots:
        return patch
    return _rebuilt(patch, np.swapaxes(got[0], 0, 1), uk, got[1])


def window(
    pw: np.ndarray,
    knots: np.ndarray,
    p: int,
    lo: float,
    hi: float,
    period: float | None = None,
    pieces: int = 1,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Homogeneous poles and clamped knots of the same B-spline on exactly ``[lo, hi]`` (``None``
    as for ``covering``): its inner knots stay, so the new poles are found without an error. Its
    spans are cut evenly until there are ``pieces`` of them, for poles that lie closer to it."""
    got = covering(pw, knots, p, lo, hi, period)
    if got is None:
        return None
    pw, k = got
    near = knot_tol(k)
    inner = k[(k > lo + near) & (k < hi - near)]
    ends = np.unique(np.concatenate([[lo], inner, [hi]]))
    if (n := math.ceil(pieces / (len(ends) - 1))) > 1:
        more = ends[:-1, None] + np.diff(ends)[:, None] * (np.arange(1, n) / n)
        inner = np.sort(np.concatenate([inner, more.ravel()]))
    new = np.concatenate([np.full(p + 1, lo), inner, np.full(p + 1, hi)])
    if len(new) == len(k) and np.array_equal(new, k):
        return pw, k
    g = greville(new, p)
    want = _collocation_matrix(k, p, g) @ pw.reshape(len(pw), -1)
    out = np.linalg.solve(_collocation_matrix(new, p, g), want)
    return out.reshape(len(g), *pw.shape[1:]), new


def patch_window(
    patch: Patch, lo: np.ndarray, hi: np.ndarray, periods: tuple[float | None, float | None]
) -> Patch | None:
    """``patch`` on exactly the parameter box ``[lo, hi]`` (``window`` both ways, ``None`` as for
    ``patch_covering``). A side that is a whole period long starts and ends on the same poles, to
    the last digit."""
    pw, knots = _homogeneous(patch), []
    for c, (k, p) in enumerate(((patch.uknots, patch.p), (patch.vknots, patch.q))):
        got = window(np.swapaxes(pw, 0, c), k, p, float(lo[c]), float(hi[c]), periods[c])
        if got is None:
            return None
        rows = got[0]
        if periods[c] and abs(hi[c] - lo[c] - periods[c]) <= CLOSED * periods[c]:
            rows[-1] = rows[0]
        pw = np.swapaxes(rows, 0, c)
        knots.append(got[1])
    return _rebuilt(patch, pw, *knots)


__all__ = ["OVERSHOOT", "covering", "patch_covering", "patch_window", "window"]
