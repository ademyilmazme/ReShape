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
follows the arc's height, as the square root of r.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from ..kernel.bezier import FacePatches
from .trimdomain import domain_state

PAIR_CHUNK = 100_000  # patch pairs per separation test
ASPECT = 1024.0  # longest side of a cell, in extents along the axis, before it is halved anyway
THIN = 0.25  # of the distance asked for: extents along the axis below it are not halved
LONG_EVERY = 4  # every so many rounds the longest side is halved: the axis may show nothing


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

    @classmethod
    def of(cls, P: np.ndarray, rect: np.ndarray, perr: np.ndarray, free=None) -> _Cells:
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
        return cls(P, rect, perr, X, lo, hi, X.mean(1), diag, nrm, side, _unit(run), free)

    def take(self, k: np.ndarray) -> _Cells:
        return _Cells(*(getattr(self, f.name)[k] for f in fields(self)))

    def join(self, o: _Cells) -> _Cells:
        return _Cells(*(np.concatenate([getattr(self, f.name), getattr(o, f.name)])
                        for f in fields(self)))  # fmt: skip

    def __len__(self) -> int:
        return len(self.P)


def _split_axis(P: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    """de Casteljau at 0.5 along ``axis`` (1: u, 2: v) of ``(n, a, b, 4)`` homogeneous nets."""
    Q = np.moveaxis(P, axis, 1)
    d = Q.shape[1] - 1
    left, right, cur = [Q[:, 0]], [Q[:, d]], Q
    for _ in range(d):
        cur = 0.5 * (cur[:, :-1] + cur[:, 1:])
        left.append(cur[:, 0])
        right.append(cur[:, -1])
    L, R = np.stack(left, axis=1), np.stack(right[::-1], axis=1)
    return np.moveaxis(L, 1, axis), np.moveaxis(R, 1, axis)


def _children(P: np.ndarray, rect: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Four children per patch, ordered (parent, child): arrays of ``4 n`` patches."""
    L, R = _split_axis(P, 1)
    LL, LR = _split_axis(L, 2)
    RL, RR = _split_axis(R, 2)
    kids = np.stack([LL, LR, RL, RR], axis=1).reshape(-1, *P.shape[1:])
    u0, u1, v0, v1 = rect.T
    um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    r = np.stack(
        [
            np.stack([u0, um, v0, vm], 1),
            np.stack([u0, um, vm, v1], 1),
            np.stack([um, u1, v0, vm], 1),
            np.stack([um, u1, vm, v1], 1),
        ],
        axis=1,
    )
    return kids, r.reshape(-1, 4)


def separation(A: _Cells, B: _Cells, ia: np.ndarray, ib: np.ndarray, cm):
    """Per cell pair: are the control-point hulls at least ``cm`` (one distance, or one per pair)
    apart along one of the axes (module doc), and the axis that shows the largest gap of those
    tried."""
    out, axis = np.empty(len(ia), bool), np.empty((len(ia), 3))
    every = np.broadcast_to(np.asarray(cm, float), len(ia))
    for s0 in range(0, len(ia), PAIR_CHUNK):
        a, b = ia[s0 : s0 + PAIR_CHUNK], ib[s0 : s0 + PAIR_CHUNK]
        cm = every[s0 : s0 + PAIR_CHUNK]
        g3 = np.maximum(A.lo[a] - B.hi[b], B.lo[b] - A.hi[a])
        k = g3.argmax(1)
        best, ax = g3[np.arange(len(a)), k], np.eye(3)[k]
        rest = np.flatnonzero(best < cm)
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
            up = (g > best[rest]) & (np.abs(n).sum(1) > 0)
            best[rest[up]], ax[rest[up]] = g[up], n[up]
            rest = rest[best[rest] < cm[rest]]
        out[s0 : s0 + PAIR_CHUNK], axis[s0 : s0 + PAIR_CHUNK] = best >= cm, ax
    return out, axis


def _separated(A: _Cells, B: _Cells, ia: np.ndarray, ib: np.ndarray, cm) -> np.ndarray:
    return separation(A, B, ia, ib, cm)[0]


def cut_choice(A: _Cells, B: _Cells, ia, ib, axis: np.ndarray, rnd, sides=None,
               cm=0.0) -> np.ndarray:  # fmt: skip
    """What to halve per open pair: 0, 1: A in u, v; 2, 3: B in u, v (module doc). ``rnd``: how
    often it was cut (one number, or one per pair). ``sides``: the cells' places beside a shared
    boundary (``sharedband.Beside`` of A and of B). ``cm``: the distance asked for; two cells
    that are much thinner than it along the axis gain nothing from being made thinner still
    (along a contact that made (cm / thickness)^2 pairs), their longest side is halved."""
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
    way = np.where(turn | thin, longest, score.argmax(1))
    return np.where(at, beside, way) if at.any() else way


def halve(C: _Cells, fp: FacePatches, idx: np.ndarray, cut: np.ndarray, way: np.ndarray):
    """The cells that the pairs still use, those with ``cut`` halved along ``way`` (0: u, 1: v),
    per pair its one or two cells (``-1``: none, or outside the trimmed domain), and how many
    cells were halved."""
    stay = np.unique(idx[~cut])
    used, inv = np.unique(2 * idx[cut] + way[cut], return_inverse=True)
    out = np.full((len(idx), 2), -1)
    out[~cut, 0] = np.searchsorted(stay, idx[~cut])
    old = C.take(stay)
    if not len(used):
        return old, out, 0
    par, w = used // 2, used % 2
    P = np.empty((len(par), 2, *C.P.shape[1:]))
    rect = np.repeat(C.rect[par][:, None], 2, axis=1)
    for d in (0, 1):
        on = np.flatnonzero(w == d)
        P[on, 0], P[on, 1] = _split_axis(C.P[par[on]], d + 1)
        mid = 0.5 * (rect[on, 0, 2 * d] + rect[on, 0, 2 * d + 1])
        rect[on, 0, 2 * d + 1] = rect[on, 1, 2 * d] = mid
    P, rect, perr = P.reshape(-1, *C.P.shape[1:]), rect.reshape(-1, 4), np.repeat(C.perr[par], 2, 0)
    free = np.repeat(C.free[par], 2)
    keep, ask = free.copy(), np.flatnonzero(~free)
    keep[ask], free[ask] = domain_state(rect[ask], perr[ask], fp)
    child = np.full(len(P), -1)
    child[keep] = len(stay) + np.arange(int(keep.sum()))
    out[cut] = child.reshape(-1, 2)[inv]
    if keep.any():
        old = old.join(_Cells.of(P[keep], rect[keep], perr[keep], free[keep]))
    return old, out, len(par)


__all__ = ["cut_choice", "halve", "separation"]
