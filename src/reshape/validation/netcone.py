"""S4: in which cone the derivatives of a face lie over a rectangle of its parameter plane, for
many faces and rectangles at once (used by ``edgebox``).

The derivatives of a rational patch have the directions of polynomials whose Bernstein coefficients
are products of its control points (``facenet``), so they lie in the cone of these coefficients. A
derivative along a direction ``d`` lies in that of ``d_u H_u + d_v H_v``, both raised to one degree.
Nothing is sampled."""

from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np

from ..geometry.bernstein import raised, restricted
from .facenet import ZERO_REL, FaceNet, _hodographs
from .trimdomain import _ranges

PARTS = 20_000  # of patches at once


def listed(of: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Numbers ``x`` in 0 .. 1 of several lists as one that grows from list to list."""
    return 2.0 * of + np.clip(np.nan_to_num(x), 0.0, 1.0)


class Nets:
    """The patches of several faces with nets of one size, all with weights 1 or all rational."""

    def __init__(self, nets: Sequence[FaceNet]) -> None:
        self.rational = nets[0].rational
        self.P = np.concatenate([n.P for n in nets])
        first = np.cumsum([0] + [len(n.P) for n in nets])[:-1]
        self.at = np.concatenate([(n.at + f).ravel() for n, f in zip(nets, first, strict=True)])
        self.row = np.cumsum([0] + [n.at.size for n in nets])[:-1]
        self.nj = np.array([n.nj for n in nets])
        self.arc = np.array([[a is not None for a in n.fp.arcs] for n in nets])
        self.knots, self.start, self.keys = [], [], []
        for ends in ([n.ub for n in nets], [n.vb for n in nets]):
            size = np.array([len(x) for x in ends])
            of = np.repeat(np.arange(len(nets)), size)
            x, lo = np.concatenate(ends), np.array([y[0] for y in ends])
            wide = np.array([y[-1] for y in ends]) - lo
            self.knots.append(x)
            self.start.append((np.cumsum(size) - size, size, lo, wide))
            self.keys.append(listed(of, (x - lo[of]) / wide[of]))

    def _places(self, d: int, face: np.ndarray, x: np.ndarray, side: str):
        """In direction ``d``: the patch that the parameter ``x`` of ``face`` lies in, and where."""
        start, size, lo, wide = (y[face] for y in self.start[d])
        k = np.searchsorted(self.keys[d], listed(face, (x - lo) / wide), side=side) - 1 - start
        k = np.clip(k, 0, size - 2)
        a, b = self.knots[d][start + k], self.knots[d][start + k + 1]
        t, arc = (x - a) / (b - a), self.arc[face, d]
        if arc.any():  # ``FacePatches.linear``
            h, T = 0.5 * (b - a), np.tan(0.5 * (x - a))
            t = np.where(arc, T / (np.sin(h) + T * (1.0 - np.cos(h))), t)
        return k, np.clip(t, 0.0, 1.0)

    def directions(self, face: np.ndarray, rect: np.ndarray, d: np.ndarray) -> Iterator[tuple]:
        """In batches: unit vectors ``(M, K, 3)`` in whose cone the derivatives of ``face`` along
        its directions ``d`` ``(n, m, 2)`` lie, over the parts of its patches in ``rect``; which of
        them are none; and the number of the rectangle of each part."""
        lo = [self._places(c, face, rect[:, 2 * c], "right") for c in (0, 1)]
        hi = [self._places(c, face, rect[:, 2 * c + 1], "left") for c in (0, 1)]
        hi = [(np.maximum(k, k0), t) for (k, t), (k0, _) in zip(hi, lo, strict=True)]
        size = np.stack([hi[c][0] - lo[c][0] + 1 for c in (0, 1)], 1)
        many, first = np.cumsum(size.prod(1)), 0
        while first < len(rect):
            before = many[first - 1] if first else 0
            last = max(int(np.searchsorted(many, before + PARTS, side="right")), first + 1)
            yield self._parts(face, d, np.arange(first, last), lo, hi, size)
            first = last

    def _parts(self, face, d, rects, lo, hi, size):
        part, r = _ranges(np.zeros(len(rects), int), size[rects].prod(1))
        r = rects[r]
        at = lo[0][0][r] + part // size[r, 1], lo[1][0][r] + part % size[r, 1]
        P = self.P[self.at[self.row[face[r]] + at[0] * self.nj[face[r]] + at[1]]]
        rate = []
        for c in (0, 1):
            a = np.where(at[c] == lo[c][0][r], lo[c][1][r], 0.0)
            b = np.where(at[c] == hi[c][0][r], hi[c][1][r], 1.0)
            P = restricted(P, c + 1, a, b)
            rate.append(self._rate(c, face[r], at[c], a, b))
        M, H = len(P), []
        for c, h in enumerate(_hodographs(P, self.rational)):
            H.append(raised(h, c + 1).reshape(M, -1, 3) * (P.shape[c + 1] - 1))
        # where a parameter is an angle its rate varies: the two ends of the ratio span all
        ways = ((0, 1), (1, 0)) if self.arc[face].any() else ((0, 0),)
        V = []
        for e in range(d.shape[1]):
            for u, v in ways:
                x, y = d[r, e, 0] * rate[0][u], d[r, e, 1] * rate[1][v]
                V.append(x[:, None, None] * H[0] + y[:, None, None] * H[1])
        V = np.concatenate(V, axis=1)
        n = np.linalg.norm(V, axis=2)
        none = n <= ZERO_REL * np.maximum(n.max(1, keepdims=True), 1e-300)
        V /= np.where(none, 1.0, n)[..., None]
        V[none] = 0.0
        return V, none, r

    def _rate(self, d: int, face, k, a, b) -> tuple[np.ndarray, np.ndarray]:
        """How fast the parameter of the part ``a .. b`` of a patch runs against the face's own,
        the least and the most: on an arc of opening ``2 h`` it is ``D / (2 sin h)`` with ``D = 1 -
        2 t (1 - t) (1 - cos h)`` (``FacePatches.native``)."""
        at, size = self.start[d][0][face] + k, np.maximum(b - a, 1e-300)
        wide = self.knots[d][at + 1] - self.knots[d][at]
        one, arc = 1.0 / (size * wide), self.arc[face, d]
        if not arc.any():
            return one, one
        h = 0.5 * wide
        D = [1.0 - 2.0 * t * (1.0 - t) * (1.0 - np.cos(h)) for t in (a, b, np.clip(0.5, a, b))]
        f = 1.0 / (size * 2.0 * np.sin(h))
        return np.where(arc, f * np.min(D, 0), one), np.where(arc, f * np.max(D, 0), one)


__all__ = ["Nets", "listed"]
