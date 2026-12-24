"""Larger nets for a face whose poles cannot follow its edges (report 39).

``finer`` splits spans where the budgets are missed, in one direction at a time and down to
``MIN_SPAN_MM``. Step by step that finds a small net that will do, but it can also end on one that
will not although a larger one of the allowed size does. ``densest`` gives nets to try then: about
as many poles as allowed, the knots where they have equally many points of the edges between them,
which lie closest at the corners. Its spans may be narrower: the caller looks at what they do."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from ..geometry.bspline import Patch, insert_knots
from ..geometry.nets import clamped, knot_cells

MIN_DEGREE = 3
MIN_SPAN_MM = 0.25  # no knot span is split below this width: a budget would tilt a narrower strip
# instead of bending the face ...
DENSE_SPAN_MM = 0.1  # ... and none of the densest nets is narrower than this
DENSER = (2.0, 1.0)  # poles per mm along the longer side, of those along the shorter one: a long
# face is bent most along its length, and one like a square in either direction

Nets = tuple[Patch, Patch]  # the reference and the prediction on one net


def _span(patch: Patch, axis: int, mm: float) -> float:
    """``mm`` along ``axis`` as a difference of the parameter (mean speed of the longest row of
    poles)."""
    lo, hi = (patch.u_range, patch.v_range)[axis]
    return mm * (hi - lo) / max(_side_mm(patch, axis), 1e-300)


def _side_mm(patch: Patch, axis: int) -> float:
    P = patch.poles if axis == 0 else np.swapaxes(patch.poles, 0, 1)
    return float(np.linalg.norm(np.diff(P, axis=0), axis=2).sum(axis=0).max())


def _along(axis: int, knots) -> tuple:
    return (knots, ()) if axis == 0 else ((), knots)


def finer(nominal: Patch, patch: Patch, bad: np.ndarray, limit: int) -> Iterator[Nets]:
    """The nets of a face refined in one direction each: degree three first, then the spans that
    hold the points ``bad`` (parameters outside their budget). At most ``limit`` poles."""
    for axis in (0, 1):
        if (patch.p, patch.q)[axis] < MIN_DEGREE:
            degrees = (MIN_DEGREE, 0) if axis == 0 else (0, MIN_DEGREE)
            new = [clamped(p, *degrees) for p in (nominal, patch)]
        else:
            iu, iv, ku, kv = knot_cells(patch, bad)
            cells, K = (np.unique(iu), ku) if axis == 0 else (np.unique(iv), kv)
            cells = cells[np.diff(K)[cells] > 2 * _span(patch, axis, MIN_SPAN_MM)]
            if not len(cells):
                continue
            at = _along(axis, 0.5 * (K[cells] + K[cells + 1]))
            new = [insert_knots(p, *at) for p in (nominal, patch)]
        if new[1].n_poles <= limit:
            yield new[0], new[1]


def densest(nominal: Patch, patch: Patch, uv: np.ndarray, limit: int) -> Iterator[Nets]:
    """The nets of a face with about ``limit`` poles (module docstring), one for each share of
    ``DENSER``; ``uv``: the points of its edges."""
    nominal, patch = (clamped(p, MIN_DEGREE, MIN_DEGREE) for p in (nominal, patch))
    long, seen = _side_mm(patch, 0) / max(_side_mm(patch, 1), 1e-300), {patch.poles.shape}
    for denser in DENSER:
        ratio = long * (denser if long >= 1.0 else 1.0 / denser)
        first = int(ratio < 1.0)  # the direction with more poles is filled first
        size = int(np.sqrt(limit * max(ratio, 1.0 / ratio)))
        new = [nominal, patch]
        for axis in (first, 1 - first):
            shape = new[1].poles.shape
            size = min(size, limit // shape[1 - axis])
            at = _along(axis, _filled(new[1], axis, uv[:, axis], size - shape[axis]))
            new = [insert_knots(p, *at) for p in new]
            size = limit // new[1].poles.shape[axis]
        if new[1].n_poles <= limit and new[1].poles.shape not in seen:
            seen.add(new[1].poles.shape)
            yield new[0], new[1]


def _filled(patch: Patch, axis: int, x: np.ndarray, n: int) -> np.ndarray:
    """Up to ``n`` new knots along ``axis`` between which equally many of ``x`` lie."""
    if n <= 0:
        return np.zeros(0)
    lo, hi = (patch.u_range, patch.v_range)[axis]
    knots = list(np.unique((patch.uknots, patch.vknots)[axis]))
    out, least = [], _span(patch, axis, DENSE_SPAN_MM)
    x = x[(x >= lo + least) & (x <= hi - least)]  # not those of the sides
    for k in np.quantile(x, np.linspace(0.0, 1.0, n + 2)[1:-1]) if len(x) else ():
        if min(abs(k - q) for q in knots) >= least:
            knots.append(k)
            out.append(k)
    return np.array(out)


__all__ = ["densest", "finer"]
