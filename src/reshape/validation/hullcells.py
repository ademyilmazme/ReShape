"""S4: Bezier patches as cells of the hull separation: their hulls, axes and halves.

A cell is a rational Bezier patch with positive weights: it lies in the convex hull of its control
points. Two cells are apart by ``cm`` when their control points are, projected on any one axis.
Axes tried: the coordinate axes, the line through the centroids, that line without its part along
the longer cell's long side (two strips along one edge are side by side, wherever their middles
lie), and either cell's mean normal (thin walls).

**One cut at a time** (``cut_choice``; report 37, S4-H). The part around a shared edge of length L
takes about L / r cells of size r, at every r down to the tolerance: with cells quartered in u and
v, long edges used up the work budget although nothing was near. What keeps two cells from being
separated is their extent along the axis that separates them best so far; so the cell and the
direction of the largest such extent are halved. Two cells that meet at the shared edge itself
have no such axis (the gap is zero on several): there one of them is cut across the edge until it
is inside the band. Along a straight edge the cells stay long; along a curved one their length
follows the arc's height, as the square root of r. A cell more than ``BALANCE`` times larger than
the other that may reach beyond its face is halved first, across its longest side: as long as it
holds the other, no axis parts them however small that one gets, and what shows them apart is that
the part of the large cell there lies outside the face (SimJEB 220: 30 of 5086 pairs took 39 % of
the work).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from functools import lru_cache

import numpy as np

from ..kernel.bezier import native
from .trimdomain import Outline

PAIR_CHUNK = 100_000  # patch pairs per separation test
CHUNK = 4_000_000  # pair-matrix entries per broadcast
ASPECT = 1024.0  # longest side of a cell, in extents along the axis, before it is halved anyway
THIN = 0.25  # of the distance asked for: extents along the axis below it are not halved
LONG_EVERY = 4  # every so many rounds the longest side is halved: the axis may show nothing
BALANCE = 4.0  # a cell this much larger than the other, not known to lie inside its face, is halved


def _unit(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1)
    return np.where(n[:, None] > 1e-300, x / np.where(n > 1e-300, n, 1.0)[:, None], 0.0)


@dataclass(frozen=True, slots=True)
class _Cells:
    P: np.ndarray  # (n, a, b, 4) homogeneous control points
    rect: np.ndarray  # (n, 4) u0, u1, v0, v1
    perr: np.ndarray  # (n, 2) bound of the rectangle's (u, v) position error
    X: np.ndarray  # (n, a * b, 3) Euclidean control points
    lo: np.ndarray
    hi: np.ndarray
    ctr: np.ndarray
    diag: np.ndarray
    nrm: np.ndarray  # (n, 3) unit mean normal of the control net (zero when degenerate)
    side: np.ndarray  # (n, 2) longest control polygon along u and along v
    run: np.ndarray  # (n, 3) unit direction of the longer side (zero when it closes)
    free: np.ndarray  # (n,) known to lie wholly inside the trimmed domain
    arc: np.ndarray  # (n, 2, 2) the arcs the rectangle lies in (``FacePatches.arc_of``)

    @classmethod
    def of(cls, P: np.ndarray, rect: np.ndarray, perr: np.ndarray, free=None, arc=None) -> _Cells:
        w = P[..., 3]
        if not (w > 0).all():
            raise ValueError("non-positive weight")
        G = P[..., :3] / w[..., None]
        X = G.reshape(len(P), P.shape[1] * P.shape[2], 3)
        lo, hi = X.min(1), X.max(1)
        nrm = np.cross(G[:, -1, -1] - G[:, 0, 0], G[:, -1, 0] - G[:, 0, -1])
        nrm = _unit(nrm)
        side = np.stack([np.linalg.norm(np.diff(G, axis=1), axis=3).sum(1).max(1),
                         np.linalg.norm(np.diff(G, axis=2), axis=3).sum(2).max(1)], 1)  # fmt: skip
        du, dv = (G[:, -1] - G[:, 0]).mean(1), (G[:, :, -1] - G[:, :, 0]).mean(1)
        run = np.where((side[:, 0] >= side[:, 1])[:, None], du, dv)
        diag = np.linalg.norm(hi - lo, axis=1)
        free = np.zeros(len(P), bool) if free is None else free
        arc = np.zeros((len(P), 2, 2)) if arc is None else arc
        return cls(P, rect, perr, X, lo, hi, X.mean(1), diag, nrm, side, _unit(run), free, arc)

    def take(self, k: np.ndarray) -> _Cells:
        return _Cells(*(getattr(self, f.name)[k] for f in fields(self)))

    def join(self, o: _Cells) -> _Cells:
        return _Cells(*(np.concatenate([getattr(self, f.name), getattr(o, f.name)])
                        for f in fields(self)))  # fmt: skip

    def __len__(self) -> int:
        return len(self.P)


@lru_cache(maxsize=32)
def _halves(n: int) -> np.ndarray:
    """de Casteljau at 0.5 for ``n`` control points: ``(2 n, n)``, those of the first half, then
    those of the second."""
    left = np.array([[math.comb(i, j) / 2.0**i for j in range(n)] for i in range(n)])
    return np.concatenate([left, left[::-1, ::-1]])


def _split_axis(P: np.ndarray, axis: int) -> np.ndarray:
    """Both halves ``(n, 2, a, b, 4)`` of homogeneous nets ``(n, a, b, 4)`` cut at 0.5 along
    ``axis`` (1: u, 2: v)."""
    n, a, b, c = P.shape
    if axis == 1:
        return np.einsum("ij,njk->nik", _halves(a), P.reshape(n, a, b * c)).reshape(n, 2, a, b, c)
    Q = np.einsum("ij,njk->nik", _halves(b), P.reshape(n * a, b, c))
    return Q.reshape(n, a, 2, b, c).swapaxes(1, 2)


def gaps(A: _Cells, B: _Cells, ia: np.ndarray, ib: np.ndarray, cm):
    """Per cell pair the largest gap of the control-point hulls along one of the axes (module
    doc), and that axis. Other axes than the coordinates' are tried only where the gap is still
    below ``cm`` (one distance, or one per pair): a pair that stays below it has seen all."""
    best, axis = np.empty(len(ia)), np.empty((len(ia), 3))
    every = np.broadcast_to(np.asarray(cm, float), len(ia))
    for s0 in range(0, len(ia), PAIR_CHUNK):
        a, b = ia[s0 : s0 + PAIR_CHUNK], ib[s0 : s0 + PAIR_CHUNK]
        cm = every[s0 : s0 + PAIR_CHUNK]
        g3 = np.maximum(A.lo[a] - B.hi[b], B.lo[b] - A.hi[a])
        k = g3.argmax(1)
        most, ax = g3[np.arange(len(a)), k], np.eye(3)[k]
        rest = np.flatnonzero(most < cm)
        for way in ("centre", "across", "a", "b"):
            if not len(rest):
                break
            ra, rb = a[rest], b[rest]
            if way in ("centre", "across"):
                n = B.ctr[rb] - A.ctr[ra]
                if way == "across":
                    longer = A.side[ra].max(1) >= B.side[rb].max(1)
                    t = np.where(longer[:, None], A.run[ra], B.run[rb])
                    n = n - np.einsum("nj,nj->n", n, t)[:, None] * t
                n = _unit(n)
            else:
                n = A.nrm[ra] if way == "a" else B.nrm[rb]
            qa = np.einsum("nkj,nj->nk", A.X[ra], n)
            qb = np.einsum("nkj,nj->nk", B.X[rb], n)
            g = np.maximum(qb.min(1) - qa.max(1), qa.min(1) - qb.max(1))
            up = (g > most[rest]) & (np.abs(n).sum(1) > 0)
            most[rest[up]], ax[rest[up]] = g[up], n[up]
            rest = rest[most[rest] < cm[rest]]
        best[s0 : s0 + PAIR_CHUNK], axis[s0 : s0 + PAIR_CHUNK] = most, ax
    return best, axis


def separation(A: _Cells, B: _Cells, ia: np.ndarray, ib: np.ndarray, cm):
    """Per cell pair: are the control-point hulls at least ``cm`` apart (``gaps``), and the axis
    that shows the largest gap of those tried."""
    best, axis = gaps(A, B, ia, ib, cm)
    return best >= cm, axis


def cut_choice(A: _Cells, B: _Cells, ia, ib, axis: np.ndarray, rnd, sides=None,
               cm=0.0) -> np.ndarray:  # fmt: skip
    """What to halve per open pair: 0, 1: A in u, v; 2, 3: B in u, v (module doc). ``rnd``: how
    often it was cut (one number, or one per pair). ``sides``: the cells' places beside a shared
    boundary (``sharedband.Beside`` of A and of B). ``cm``: the distance asked for; two cells
    that are much thinner than it along the axis gain nothing from being made thinner still
    (along a contact that made (cm / thickness)^2 pairs), their longest side is halved; so is that
    of a cell much larger than the other (``BALANCE``)."""
    score = np.empty((len(ia), 4))
    for n, (C, idx) in enumerate(((A, ia), (B, ib))):
        score[:, 2 * n : 2 * n + 2] = C.side[idx]
    longest = score.argmax(1)
    score /= ASPECT
    at = np.zeros(len(ia), bool)
    if sides is not None:
        # one of the two cells has to come within the band (``Boundary.holds``): the one whose
        # lines follow the edge, or the one closer to it, is cut across
        at = sides[0].at[ia] & sides[1].at[ib]
        across = np.maximum(score, np.hstack([sides[0].across[ia], sides[1].across[ib]]))
        size = np.stack([across[:, :2].max(1), across[:, 2:].max(1)], 1)
        size[~np.stack([sides[0].aligned[ia], sides[1].aligned[ib]], 1)] *= 1e3
        b = size[:, 1] < size[:, 0]
        beside = np.where(b, 2 + across[:, 2:].argmax(1), across[:, :2].argmax(1))
        # ... or both into one of the boxes: the one that is in none is halved. As long as neither
        # is in one, or both but not in the same, the larger: a cell the size of a box is in none
        boxed = [x.boxes[i].any(1) for x, i in zip(sides, (ia, ib), strict=True)]
        a, b = (score[:, :2].argmax(1), 2 + score[:, 2:].argmax(1))
        big = np.maximum(sides[0].size[ia], sides[1].size[ib]) > 1.0
        beside = np.where(big | (boxed[0] & boxed[1]), longest, beside)
        beside = np.where(boxed[0] ^ boxed[1], np.where(boxed[0], b, a), beside)
    turn = np.asarray(rnd) % LONG_EVERY == LONG_EVERY - 1
    if turn.all():
        return np.where(at, beside, longest) if at.any() else longest
    for s0 in range(0, len(ia), PAIR_CHUNK):
        part = slice(s0, s0 + PAIR_CHUNK)
        for n, (C, idx) in enumerate(((A, ia[part]), (B, ib[part]))):
            q = np.einsum("nkj,nj->nk", C.X[idx], axis[part]).reshape(len(idx), *C.P.shape[1:3])
            for w in (0, 1):
                got = np.ptp(q, axis=1 + w).max(1)
                score[part, 2 * n + w] = np.maximum(score[part, 2 * n + w], got)
    thin = score.max(1) < THIN * np.asarray(cm)
    a, b = A.diag[ia], B.diag[ib]
    outside = ((a > BALANCE * b) & ~A.free[ia]) | ((b > BALANCE * a) & ~B.free[ib])
    way = np.where(turn | thin | outside, longest, score.argmax(1))
    return np.where(at, beside, way) if at.any() else way


def candidates(A: _Cells, B: _Cells, cm: float) -> tuple[np.ndarray, np.ndarray]:
    """The pairs of cells whose boxes are less than ``cm`` apart."""
    a_lo, a_hi = A.lo.min(0), A.hi.max(0)
    b_lo, b_hi = B.lo.min(0), B.hi.max(0)
    ka = np.flatnonzero(((A.lo <= b_hi + cm) & (A.hi >= b_lo - cm)).all(1))
    kb = np.flatnonzero(((B.lo <= a_hi + cm) & (B.hi >= a_lo - cm)).all(1))
    out_a, out_b = [], []
    step = max(1, CHUNK // max(len(kb), 1))
    for s in range(0, len(ka), step):
        a = ka[s : s + step]
        gap = np.maximum(A.lo[a, None] - B.hi[None, kb], B.lo[None, kb] - A.hi[a, None]).max(2)
        x, y = np.nonzero(gap < cm)
        out_a.append(a[x])
        out_b.append(kb[y])
    if not out_a:
        return np.zeros(0, int), np.zeros(0, int)
    return np.concatenate(out_a), np.concatenate(out_b)


def halve(C: _Cells, trim: Outline | None, idx: np.ndarray, cut: np.ndarray, way: np.ndarray,
          of: np.ndarray | None = None):  # fmt: skip
    """The cells that the pairs still use, those with ``cut`` halved along ``way`` (0: u, 1: v),
    per pair its one or two cells (``-1``: none, or outside the trimmed domain), which of the old
    cells they begin with (the others are halves), and how many cells were halved. ``trim``: the
    outline of their face (``None``: they are kept), or those of several, ``of`` each cell its
    number."""
    whole, there = np.zeros(len(C), bool), np.zeros(2 * len(C), bool)
    whole[idx[~cut]] = True
    asked = 2 * idx[cut] + way[cut]
    there[asked] = True
    stay, used = np.flatnonzero(whole), np.flatnonzero(there)
    out = np.full((len(idx), 2), -1)
    out[~cut, 0] = (np.cumsum(whole) - 1)[idx[~cut]]
    old = C.take(stay)
    if not len(used):
        return old, out, stay, 0
    par, w = used // 2, used % 2
    P = np.empty((len(par), 2, *C.P.shape[1:]))
    rect = np.repeat(C.rect[par][:, None], 2, axis=1)
    for d in (0, 1):
        on = np.flatnonzero(w == d)
        if len(on):
            P[on] = _split_axis(C.P[par[on]], d + 1)
            mid = 0.5 * (rect[on, 0, 2 * d] + rect[on, 0, 2 * d + 1])
            rect[on, 0, 2 * d + 1] = rect[on, 1, 2 * d] = mid
    P, rect, perr = P.reshape(-1, *C.P.shape[1:]), rect.reshape(-1, 4), np.repeat(C.perr[par], 2, 0)
    free, arc = np.repeat(C.free[par], 2), np.repeat(C.arc[par], 2, 0)
    keep, ask = free.copy(), np.flatnonzero(~free)
    if trim is None:
        keep[:] = free[:] = True
    elif len(ask):
        keep[ask], free[ask] = trim.state(native(rect[ask], arc[ask]), perr[ask],
                                          None if of is None else of[par[ask // 2]])  # fmt: skip
    child = np.full(len(P), -1)
    child[keep] = len(stay) + np.arange(int(keep.sum()))
    out[cut] = child.reshape(-1, 2)[(np.cumsum(there) - 1)[asked]]
    if keep.any():
        old = old.join(_Cells.of(P[keep], rect[keep], perr[keep], free[keep], arc[keep]))
    return old, out, stay, len(par)


__all__ = ["candidates", "cut_choice", "gaps", "halve", "separation"]
