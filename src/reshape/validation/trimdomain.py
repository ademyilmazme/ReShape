"""The trimmed (u, v) domain of a face for the exact S4 stages (moved from ``hullsep``, 1.5):
even-odd point tests against the sampled pcurve polygon and segment-rectangle intersections.
The sampling only selects which patches are examined (conservatively), never a distance."""

from __future__ import annotations

import numpy as np

from ..kernel.bezier import FacePatches

CHUNK = 4_000_000  # pair-matrix entries per broadcast


def _crossings(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per point of ``p``: how many segments ``a -> b`` its ray towards +u crosses."""
    out = np.zeros(len(p), int)
    step = max(1, CHUNK // max(len(a), 1))
    for s in range(0, len(p), step):
        q = p[s : s + step, None, :]
        ya, yb = a[None, :, 1], b[None, :, 1]
        crosses = (ya <= q[..., 1]) != (yb <= q[..., 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (q[..., 1] - ya) / (yb - ya)
            x = a[None, :, 0] + t * (b[None, :, 0] - a[None, :, 0])
        out[s : s + step] = (crosses & (x > q[..., 0])).sum(1)
    return out


def _inside(pts: np.ndarray, segs: np.ndarray) -> np.ndarray:
    """Even-odd rule: is each (u, v) point inside the closed boundary given as segments?

    R7 (speed only, the same arithmetic): a segment can be crossed only by a point whose v lies
    in its v-span, so the segments are binned by v and each point is tested against its bin
    (bins from the same monotone formula for points and span ends, so no segment is missed).
    The brute-force test of every point against every segment was most of the hull stage's
    time (SimJEB 446: 7 of 11 s)."""
    out = np.zeros(len(pts), bool)
    if not len(segs):
        return ~out
    if not len(pts):
        return out
    a, b = segs[:, 0], segs[:, 1]
    lo, hi = np.minimum(a[:, 1], b[:, 1]), np.maximum(a[:, 1], b[:, 1])
    v0, v1 = float(lo.min()), float(hi.max())
    nb = int(np.clip(len(segs) // 4, 1, 4096))
    w = (v1 - v0) / nb
    if not w > 0.0 or nb == 1:
        return _crossings(pts, a, b) % 2 == 1

    def bin_of(v: np.ndarray) -> np.ndarray:
        return np.clip(np.floor((v - v0) / w), 0, nb - 1).astype(np.int64)

    s0, s1 = bin_of(lo), bin_of(hi)
    cnt = s1 - s0 + 1
    seg_ids = np.repeat(np.arange(len(segs)), cnt)
    bins = np.repeat(s0, cnt) + (np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    order = np.argsort(bins, kind="stable")
    seg_ids, bins = seg_ids[order], bins[order]
    start = np.searchsorted(bins, np.arange(nb + 1))
    py = pts[:, 1]
    live = np.flatnonzero((py >= v0) & (py <= v1))  # outside the v-span: no crossing at all
    pb = bin_of(py[live])
    for k in np.unique(pb):
        sel = live[pb == k]
        ids = seg_ids[start[k] : start[k + 1]]
        if len(ids):
            out[sel] = _crossings(pts[sel], a[ids], b[ids]) % 2 == 1
    return out


def _segments_hit(r: np.ndarray, seg: np.ndarray, grow: np.ndarray) -> np.ndarray:
    """Per rectangle: does any segment, grown by its ``grow``, meet it (Liang-Barsky on the
    rectangle inflated by the segment's ``grow``)?"""
    out = np.zeros(len(r), bool)
    lo, hi = seg.min(1) - grow[:, None], seg.max(1) + grow[:, None]
    # the rectangles often lie in one corner of the face: only the segments near any of them
    near = np.flatnonzero((lo[:, 0] <= r[:, 1].max()) & (hi[:, 0] >= r[:, 0].min())
                          & (lo[:, 1] <= r[:, 3].max()) & (hi[:, 1] >= r[:, 2].min()))  # fmt: skip
    lo, hi, seg, grow = lo[near], hi[near], seg[near], grow[near]
    step = max(1, CHUNK // max(len(seg), 1))
    for s0 in range(0, len(r), step):
        rr = r[s0 : s0 + step]
        ci, si = np.nonzero(
            (lo[None, :, 0] <= rr[:, None, 1])
            & (hi[None, :, 0] >= rr[:, None, 0])
            & (lo[None, :, 1] <= rr[:, None, 3])
            & (hi[None, :, 1] >= rr[:, None, 2])
        )
        if not len(ci):
            continue
        g = grow[si]
        x0, x1 = rr[ci, 0] - g, rr[ci, 1] + g
        y0, y1 = rr[ci, 2] - g, rr[ci, 3] + g
        ax, ay = seg[si, 0, 0], seg[si, 0, 1]
        dx, dy = seg[si, 1, 0] - ax, seg[si, 1, 1] - ay
        t0, t1 = np.zeros(len(ci)), np.ones(len(ci))
        ok = np.ones(len(ci), bool)
        for pk, qk in ((-dx, ax - x0), (dx, x1 - ax), (-dy, ay - y0), (dy, y1 - ay)):
            zero = pk == 0
            ok &= ~(zero & (qk < 0))
            with np.errstate(divide="ignore", invalid="ignore"):
                rk = np.where(zero, 0.0, qk / np.where(zero, 1.0, pk))
            t0 = np.where(~zero & (pk < 0), np.maximum(t0, rk), t0)
            t1 = np.where(~zero & (pk > 0), np.minimum(t1, rk), t1)
        hit = ok & (t0 <= t1)
        np.logical_or.at(out, s0 + ci[hit], True)
    return out


def _in_domain(rect: np.ndarray, perr: np.ndarray, fp: FacePatches) -> np.ndarray:
    """Conservative: False only when the rectangle, grown by its position error, has no point
    inside the sampled trimming boundary and no boundary segment (grown by its sag) meets it."""
    return domain_state(rect, perr, fp)[0]


def domain_state(rect: np.ndarray, perr: np.ndarray, fp: FacePatches):
    """``_in_domain`` and, per rectangle, whether no boundary segment meets it: it lies wholly
    inside then, and so does every part of it."""
    if not len(fp.trim) or not len(rect):
        return np.ones(len(rect), bool), np.ones(len(rect), bool)
    r = fp.native(rect) + np.stack([-perr[:, 0], perr[:, 0], -perr[:, 1], perr[:, 1]], 1)
    keep = _segments_hit(r, fp.trim, fp.tsag + 1e-12)
    free = np.zeros(len(r), bool)
    rest = np.flatnonzero(~keep)
    if len(rest):  # the boundary does not pass through: wholly inside or wholly outside
        mid = np.stack([r[rest, 0] + r[rest, 1], r[rest, 2] + r[rest, 3]], 1)
        free[rest] = _inside(0.5 * mid, fp.trim)
    return keep | free, free


__all__ = ["_crossings", "_in_domain", "_inside", "_segments_hit", "domain_state"]
