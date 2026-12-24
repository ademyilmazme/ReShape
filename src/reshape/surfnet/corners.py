"""Faces exactly through their corners (report 39).

A face that follows each of its edges within a budget passes near its corners, not through them.
What it misses them by decides on two things: whether two others cross at the tip of a narrow face,
where they part by 1e-6 mm at 0.01 mm, and how far two faces with a common edge go on crossing past
its end, where both reach round the corner (SimJEB 9: 0.012 mm past it for a miss of 0.004 mm).

``through`` meets points that are nearly met already, ``onto_corners`` as many corners as a face can
meet without harm: no pole moves by more than the budget of an edge, so nor does any point of the
face (it stays in the hull of its poles); no edge is missed anywhere by more than its budget or than
before; the face is not turned visibly along a smooth edge. A corner that costs one of these is
given up: the one that moves the place where the harm is the most, of the nearly met ones only when
no other is left. Places nearly as bad that no pole moves both of are dealt with at once; all of
them where the corners outnumber the poles (SimJEB 394: a plate with 1678 edges on 561 poles gave up
half its corners, one by one in 43 s)."""

from __future__ import annotations

from collections.abc import Collection, Sequence

import numpy as np

from ..geometry.bspline import Patch
from ..geometry.nets import design, pole_ties
from .correction import Trace, turned_by

THROUGH_MM = 1e-5  # points a face passes this close are met exactly without a visible change
TOLD_APART = 0.01  # least singular value (of the largest) of points a net can tell apart
SMOOTH_TURN_DEG = 0.05  # a face is turned by at most this much along a smooth edge ...
TURN_DEG = 1.0  # ... and along any other
MOVED = 0.01  # of the largest move: where a face moves less than that it is not turned either
NEARLY = 0.85  # of the worst harm: places dealt with at the same time
ROUNDING = 1e-9  # of a budget, by which a place may miss it


def through(
    nominal: Patch, patch: Patch, uv: np.ndarray, X: np.ndarray,
    beside: Sequence[tuple[int, np.ndarray, np.ndarray]] = (),
) -> Patch:  # fmt: skip
    """``patch`` exactly through those of the points ``X`` that it passes within ``THROUGH_MM`` at
    ``uv``, by the least change of its poles; what is smooth in ``nominal`` stays so. Points too
    close for the net share what they miss.

    ``beside``: a point ``(i, uv, X)`` next to the ``i``-th one that the patch is to meet square to
    itself, so that it leaves that one in the right direction. At a tip a turn of 1e-3 rad is
    enough for a crossing up to where the faces part by as much as it lifts them."""
    r = X - patch.evaluate(uv[:, 0], uv[:, 1])
    on = np.linalg.norm(r, axis=1) <= THROUGH_MM
    if not on.any():
        return patch
    T = pole_ties(nominal).matrix
    rows, rest = (design(patch, uv[on]) @ T).toarray(), r[on]
    beside = [b for b in beside if on[b[0]]]
    if beside:
        i, p = np.array([b[0] for b in beside]), np.array([b[1] for b in beside])
        S, n = patch.evaluate(p[:, 0], p[:, 1]), patch.normals(p[:, 0], p[:, 1])
        off = np.einsum("ij,ij->i", np.array([b[2] for b in beside]) - S - r[i], n)
        turn = ((design(patch, p) - design(patch, uv[i])) @ T).toarray()
        size = np.linalg.norm(turn, axis=1)
        ok = size > 0.0
        rows = np.vstack([rows, turn[ok] / size[ok, None]])
        rest = np.vstack([rest, (off[ok] / size[ok])[:, None] * n[ok]])
    x = np.linalg.pinv(rows, rcond=TOLD_APART) @ rest
    return patch.with_poles(patch.poles + (T @ x).reshape(patch.poles.shape))


def ratios(patch: Patch, traces: Sequence[Trace]) -> np.ndarray:
    """The distances of a face from its edges at all their points, in budgets."""
    return np.concatenate([np.zeros(1), *(
        np.linalg.norm(patch.evaluate(q.uv[:, 0], q.uv[:, 1]) - q.target, axis=1) / q.budget
        for q in traces)])  # fmt: skip


def over(patch: Patch, traces: Sequence[Trace]) -> float:
    """The largest distance of a face from its edges, in budgets."""
    return float(ratios(patch, traces).max())


def harmless(before: Patch, after: Patch, traces: Sequence[Trace], limit_mm: float) -> bool:
    """Whether a small change of a face moves no pole by more than ``limit_mm`` and leaves no point
    of its edges by more than its budget or than before. The largest distance of all does not tell:
    1e-5 mm more where the budget is that small would allow as many budgets anywhere."""
    if np.linalg.norm(after.poles - before.poles, axis=-1).max() > limit_mm:
        return False
    worst = np.maximum(ratios(before, traces), 1.0)
    return bool(np.all(ratios(after, traces) <= worst * (1.0 + ROUNDING)))


class _Harm:
    """Where a change of a face does harm (module docstring)."""

    def __init__(self, patch: Patch, T, traces: Sequence[Trace], smooth: Collection[int],
                 limit_mm: float) -> None:  # fmt: skip
        self.patch, self.T, self.limit = patch, T, limit_mm
        self.uv = np.vstack([q.uv for q in traces])
        self.D = design(patch, self.uv) @ T
        self.off = patch.evaluate(self.uv[:, 0], self.uv[:, 1]) - np.vstack(
            [q.target for q in traces]
        )
        self.budget = np.concatenate([q.budget for q in traces])
        self.budget = np.maximum(self.budget, np.linalg.norm(self.off, axis=1))
        self.most = np.concatenate([np.full(len(q.uv), SMOOTH_TURN_DEG if q.edge in smooth
                                            else TURN_DEG) for q in traces])  # fmt: skip
        self.edge = np.repeat(np.arange(len(traces)), [len(q.uv) for q in traces])

    def __call__(self, x: np.ndarray, share: float) -> np.ndarray:
        """The weights of the free poles ``x`` at these places, one row each, the worst first: no
        two depend on the same pole, and no harm is less than ``share`` of the worst."""
        moved = np.linalg.norm(self.T @ x, axis=1) / self.limit
        if moved.max() > 1.0:
            return _separate(self.T, moved, np.arange(len(moved)), share)
        d = self.D @ x
        ratio = np.linalg.norm(self.off + d, axis=1) / self.budget
        if ratio.max() > 1.0 + ROUNDING:
            return _separate(self.D, ratio, self.edge, share)
        size = np.linalg.norm(d, axis=1)
        near = np.flatnonzero(size > MOVED * size.max())
        new = self.patch.with_poles(self.patch.poles + (self.T @ x).reshape(self.patch.poles.shape))
        turn = np.zeros(len(size))
        turn[near] = np.nan_to_num(turned_by(self.patch, new, self.uv[near])) / self.most[near]
        return _separate(self.D, turn, self.edge, share)


def _separate(rows, harm: np.ndarray, of: np.ndarray, share: float) -> np.ndarray:
    """Those of the (sparse) ``rows`` with a ``harm`` above one and ``share`` of the largest, at
    most the worst of each group ``of``, that have no column in common with a worse one."""
    worst = np.lexsort((np.arange(len(harm)), -harm, of))
    first = np.r_[True, np.diff(of[worst]) > 0]
    worst = worst[first & (harm[worst] > 1.0) & (harm[worst] >= share * harm.max())]
    used, out = np.zeros(rows.shape[1], bool), []
    for k in worst[np.argsort(-harm[worst], kind="stable")]:
        part = slice(rows.indptr[k], rows.indptr[k + 1])
        on = rows.indices[part]
        if not used[on].any():
            used[on] = True
            out.append(np.zeros(rows.shape[1]))
            out[-1][on] = rows.data[part]
    return np.array(out).reshape(-1, rows.shape[1])


def onto_corners(
    nominal: Patch, patch: Patch, uv: np.ndarray, X: np.ndarray, traces: Sequence[Trace],
    smooth: Collection[int], limit_mm: float,
) -> Patch:  # fmt: skip
    """``patch`` exactly through its corners ``X``, at ``uv``, as far as that does no harm (module
    docstring): ``traces`` its edges with their budgets, ``smooth`` those of them where it goes over
    smoothly into its neighbour, ``limit_mm`` the most a pole may move."""
    r = X - patch.evaluate(uv[:, 0], uv[:, 1])
    miss = np.linalg.norm(r, axis=1)
    on, far = miss <= limit_mm, miss > THROUGH_MM
    if not (on & far).any():
        new = through(nominal, patch, uv, X)
        if harmless(patch, new, traces, limit_mm):
            return new
    T = pole_ties(nominal).matrix
    A = (design(patch, uv) @ T).toarray()
    corner = np.unique(X, axis=0, return_inverse=True)[1].ravel()
    harm = _Harm(patch, T, traces, smooth, limit_mm)
    while on.any():
        some = A[on]
        x, force = _least(some, r[on])
        places = harm(x, NEARLY if len(some) <= A.shape[1] else 0.0)
        if not len(places):
            return patch.with_poles(patch.poles + (T @ x).reshape(patch.poles.shape))
        first = on & far if (on & far).any() else on
        still, given = np.setdiff1d(corner, corner[first]), []
        for by in (some @ places.T).T:  # what each corner moves the place by
            part = [np.bincount(corner[on], by * f, corner.max() + 1) for f in force.T]
            part = np.linalg.norm(part, axis=0)
            part[still] = -1.0
            given.append(int(np.argmax(part)))
        on &= ~np.isin(corner, given)
    return patch


def _least(A: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The least ``x`` with ``A x = r`` and the forces ``f`` that hold it there: ``x = A' f``."""
    wide = len(A) <= A.shape[1]
    w, V = np.linalg.eigh(A @ A.T if wide else A.T @ A)
    ok = w > TOLD_APART**2 * w[-1]
    V, w = V[:, ok], w[ok, None]
    if wide:
        f = V @ ((V.T @ r) / w)
        return A.T @ f, f
    b = V.T @ (A.T @ r)
    return V @ (b / w), A @ (V @ (b / w**2))


__all__ = ["THROUGH_MM", "harmless", "onto_corners", "over", "ratios", "through"]
