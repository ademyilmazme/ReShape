"""The trimmed (u, v) domain of a face for the exact S4 stages (moved from ``hullsep``, 1.5):
even-odd point tests against the sampled pcurve polygon and segment-rectangle intersections.
The sampling only selects which patches are examined (conservatively), never a distance.

A subdivision asks about a few small cells at a time, thousands of times per face: the segments of
an outline are sorted into the cells of a grid once (``Outline``), and each rectangle is compared
with those of its own cells only, each point with those of its strip of v. A plate of SimJEB 394
has 1678 edges, and a strip across it meets hundreds of them. The outlines of many faces are put
one after the other (``Outline.of_all``), so that rectangles on all of them are asked about at
once."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..kernel.bezier import FacePatches

CHUNK = 4_000_000  # pairs of a rectangle or point and a segment at once
STRIPS = 4096  # at most
GRID = 1024  # cells in each direction, at most


def _crossings(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per point of ``p``: how many segments ``a -> b`` its ray towards +u crosses."""
    out = np.zeros(len(p), int)
    step = max(1, CHUNK // max(len(a), 1))
    for s in range(0, len(p), step):
        out[s : s + step] = _crosses(p[s : s + step, None, :], a[None], b[None]).sum(1)
    return out


def _crosses(q: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Does the ray from ``q`` towards +u cross the segment ``a -> b`` (all broadcast)?"""
    ya, yb = a[..., 1], b[..., 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (q[..., 1] - ya) / (yb - ya)
        x = a[..., 0] + t * (b[..., 0] - a[..., 0])
        return ((ya <= q[..., 1]) != (yb <= q[..., 1])) & (x > q[..., 0])


class Outline:
    """The closed boundary of a trimmed domain as segments ``(m, 2, 2)``, each with the distance
    ``grow`` it may be off, sorted into strips of v and into the cells of a grid. Of several faces
    (``of_all``) every point and rectangle comes with the number ``of`` its face."""

    __slots__ = ("a", "at_cell", "at_strip", "b", "cell", "first", "g0", "grow", "hi", "lo", "n",
                 "ng", "seg", "start", "there", "v0", "w", "wg")  # fmt: skip

    def __init__(self, segs: np.ndarray, grow: np.ndarray) -> None:
        self.a, self.b, self.grow = segs[:, 0], segs[:, 1], grow
        self.lo = np.minimum(self.a, self.b) - grow[:, None]
        self.hi = np.maximum(self.a, self.b) + grow[:, None]
        # of each face, here one: is there a boundary; where its strips and its grid begin, how
        # many there are, their size, and the place of the first one in ``start`` and ``first``
        self.there = np.ones(1, bool)
        self.at_strip = self.at_cell = np.zeros(1, np.int64)
        v0, v1 = self.lo[:, 1].min(), self.hi[:, 1].max()
        n = int(np.clip(len(segs) // 4, 1, STRIPS)) if v1 > v0 else 1
        self.v0, self.n = np.array([v0]), np.array([n])
        self.w = np.array([(v1 - v0) / n if v1 > v0 else 1.0])
        one = np.zeros(len(segs), np.int64)
        s0, s1 = self._strip(self.lo[:, 1], one), self._strip(self.hi[:, 1], one)
        strip, of = _ranges(s0, s1 + 1)
        order = np.argsort(strip, kind="stable")
        self.seg = of[order]
        self.start = np.searchsorted(strip[order], np.arange(n + 1))
        self._sort()

    @classmethod
    def of_all(cls, parts: Sequence[Outline | None]) -> Outline:
        """The outlines of several faces in one (``None``: a face without a boundary)."""
        some = [x for x in parts if x is not None]
        self = cls.__new__(cls)
        self.there = np.array([x is not None for x in parts], bool)
        if not some:
            return self
        k = np.cumsum(self.there) - 1  # a face without a boundary is never looked up
        for name in ("a", "b", "grow", "lo", "hi"):
            setattr(self, name, np.concatenate([getattr(x, name) for x in some]))
        for name in ("v0", "w", "n", "ng", "g0", "wg"):
            setattr(self, name, np.concatenate([getattr(x, name) for x in some])[k])
        size = np.cumsum([0] + [len(x.a) for x in some])
        for values, first, at in (("seg", "start", "at_strip"), ("cell", "first", "at_cell")):
            many = np.cumsum([0] + [len(getattr(x, values)) for x in some])
            shifted = [getattr(x, values) + n for x, n in zip(some, size, strict=False)]
            setattr(self, values, np.concatenate(shifted))
            shifted = [getattr(x, first) + n for x, n in zip(some, many, strict=False)]
            setattr(self, first, np.concatenate(shifted))
            rows = np.cumsum([0] + [len(getattr(x, first)) for x in some])[:-1]
            setattr(self, at, rows[k])
        return self

    def _sort(self) -> None:
        """The segments of every grid cell, row by row: a segment longer than a cell in pieces, so
        that one across the whole domain is in the cells it passes only."""
        g0 = self.lo.min(axis=0)
        size = self.hi.max(axis=0) - g0
        ng = int(np.clip(np.ceil(2.0 * np.sqrt(len(self.a))), 1, GRID))
        self.g0, self.ng = g0[None], np.array([ng])
        self.wg = (np.where(size > 0.0, size, 1.0) / ng)[None]
        d = self.b - self.a
        parts = np.maximum(np.ceil((np.abs(d) / self.wg).max(axis=1)), 1.0).astype(np.int64)
        part, of = _ranges(np.zeros(len(d), np.int64), parts)
        p = self.a[of] + (part / parts[of])[:, None] * d[of]
        q = self.a[of] + ((part + 1) / parts[of])[:, None] * d[of]
        room = self.grow[of, None] + 1e-12 * size  # and the rounding of the pieces
        lo, hi, piece = np.minimum(p, q) - room, np.maximum(p, q) + room, np.zeros(len(p), np.int64)
        c0, c1 = self._cell(lo, piece), self._cell(hi, piece)
        row, i = _ranges(c0[:, 1], c1[:, 1] + 1)
        col, j = _ranges(c0[i, 0], c1[i, 0] + 1)
        key = row[j] * ng + col
        order = np.argsort(key, kind="stable")
        self.cell = of[i[j[order]]]
        self.first = np.searchsorted(key[order], np.arange(ng**2 + 1))

    def _cell(self, p: np.ndarray, of: np.ndarray) -> np.ndarray:
        """The grid cells ``(n, 2)`` of points: monotone, as ``_strip``."""
        k = np.maximum(np.floor((p - self.g0[of]) / self.wg[of]), 0)
        return np.minimum(k, self.ng[of, None] - 1).astype(np.int64)

    def _strip(self, v: np.ndarray, of: np.ndarray) -> np.ndarray:
        """The strip of each ``v``: monotone, so nothing between two values is missed."""
        k = np.maximum(np.floor((v - self.v0[of]) / self.w[of]), 0)
        return np.minimum(k, self.n[of] - 1).astype(np.int64)

    def _around(self, r: np.ndarray, of: np.ndarray):
        """The segments in the grid cells of each rectangle, in batches: a rectangle and a segment,
        one by one, the same perhaps several times."""
        c0, c1 = self._cell(r[:, ::2], of), self._cell(r[:, 1::2], of)
        row, q = _ranges(c0[:, 1], c1[:, 1] + 1)
        at = self.at_cell[of[q]] + row * self.ng[of[q]]
        s, e = self.first[at + c0[q, 0]], self.first[at + c1[q, 0] + 1]
        for part, k, i in _batches(s, e):
            yield q[part][i], self.cell[k]

    def inside(self, pts: np.ndarray, of: np.ndarray | None = None) -> np.ndarray:
        """Even-odd rule: is each (u, v) point inside the closed boundary?"""
        of = np.zeros(len(pts), np.int64) if of is None else of
        out = np.zeros(len(pts), bool)
        at = self.at_strip[of] + self._strip(pts[:, 1], of)
        for part, k, q in _batches(self.start[at], self.start[at + 1]):
            k = self.seg[k]
            on = q[_crosses(pts[part][q], self.a[k], self.b[k])]
            out[part] = np.bincount(on, minlength=part.stop - part.start) % 2 == 1
        return out

    def meets(self, r: np.ndarray, of: np.ndarray | None = None) -> np.ndarray:
        """Per rectangle: does any segment, grown by its ``grow``, meet it (Liang-Barsky on the
        rectangle inflated by the segment's ``grow``)?"""
        of = np.zeros(len(r), np.int64) if of is None else of
        out = np.zeros(len(r), bool)
        for q, k in self._around(r, of):
            lo, hi, rr = self.lo[k], self.hi[k], r[q]
            near = np.flatnonzero((lo[:, 0] <= rr[:, 1]) & (hi[:, 0] >= rr[:, 0])
                                  & (lo[:, 1] <= rr[:, 3]) & (hi[:, 1] >= rr[:, 2]))  # fmt: skip
            q, k = q[near], k[near]
            out[q[_passes(rr[near], self.a[k], self.b[k], self.grow[k])]] = True
        return out

    def state(self, rect: np.ndarray, perr: np.ndarray, of: np.ndarray | None = None):
        """Per rectangle ``(n, 4)`` in the own parameters of its face: may the face have a point in
        it (``False`` only when the rectangle, grown by its position error, has no point inside
        the boundary and no segment grown by its sag meets it), and does no segment meet it, so
        that it lies wholly inside, and every part of it."""
        of = np.zeros(len(rect), np.int64) if of is None else of
        keep, free = ~self.there[of], ~self.there[of]
        some = np.flatnonzero(self.there[of])
        if len(some):
            r, of = np.array(rect[some], float), of[some]
            r[:, ::2] -= perr[some]
            r[:, 1::2] += perr[some]
            keep[some] = self.meets(r, of)
            rest = np.flatnonzero(~keep[some])  # the boundary does not pass through these
            mid = 0.5 * (r[rest, ::2] + r[rest, 1::2])
            free[some[rest]] = self.inside(mid, of[rest])
        return keep | free, free


def _ranges(s: np.ndarray, e: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The numbers from ``s[i]`` to before ``e[i]`` one after the other, and ``i`` of each."""
    n = e - s
    of = np.repeat(np.arange(len(s)), n)
    return np.arange(len(of)) + np.repeat(s - (np.cumsum(n) - n), n), of


def _batches(s: np.ndarray, e: np.ndarray):
    """``_ranges`` of the queries in batches of about ``CHUNK``: which queries, the numbers, and the
    place of each number's query in the batch."""
    total, first = np.cumsum(e - s), 0
    while first < len(s):
        before = total[first - 1] if first else 0
        last = max(int(np.searchsorted(total, before + CHUNK, side="right")), first + 1)
        yield slice(first, last), *_ranges(s[first:last], e[first:last])
        first = last


def _passes(rr: np.ndarray, a: np.ndarray, b: np.ndarray, g: np.ndarray) -> np.ndarray:
    """Does the segment ``a -> b`` pass through the rectangle ``rr`` grown by ``g`` (one each)?"""
    ax, ay = a[:, 0], a[:, 1]
    dx, dy = b[:, 0] - ax, b[:, 1] - ay
    t0, t1, ok = np.zeros(len(rr)), np.ones(len(rr)), np.ones(len(rr), bool)
    for pk, qk in ((-dx, ax - (rr[:, 0] - g)), (dx, rr[:, 1] + g - ax),
                   (-dy, ay - (rr[:, 2] - g)), (dy, rr[:, 3] + g - ay)):  # fmt: skip
        zero = pk == 0
        ok &= ~(zero & (qk < 0))
        with np.errstate(divide="ignore", invalid="ignore"):
            rk = np.where(zero, 0.0, qk / np.where(zero, 1.0, pk))
        t0 = np.where(~zero & (pk < 0), np.maximum(t0, rk), t0)
        t1 = np.where(~zero & (pk > 0), np.minimum(t1, rk), t1)
    return ok & (t0 <= t1)


def _inside(pts: np.ndarray, segs: np.ndarray) -> np.ndarray:
    """Even-odd rule for points against the closed boundary given as segments."""
    if not len(segs):
        return np.ones(len(pts), bool)
    return Outline(segs, np.zeros(len(segs))).inside(pts)


def _outline(fp: FacePatches) -> Outline | None:
    """The outline of a face, sorted once (``None``: it has none)."""
    if not len(fp.trim):
        return None
    if "outline" not in fp.cache:
        fp.cache["outline"] = Outline(fp.trim, fp.tsag + 1e-12)
    return fp.cache["outline"]


def domain_state(rect: np.ndarray, perr: np.ndarray, fp: FacePatches):
    """``Outline.state`` of rectangles of one face, in the parameters of its patches."""
    line = _outline(fp)
    if line is None or not len(rect):
        return np.ones(len(rect), bool), np.ones(len(rect), bool)
    return line.state(fp.native(rect), perr)


__all__ = ["Outline", "_crossings", "_inside", "domain_state"]
