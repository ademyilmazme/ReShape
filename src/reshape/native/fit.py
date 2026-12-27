"""The linear problems of the search: which change of the controls moves the shape best (report 43,
sections 7, 9, 11 and 19).

``jac`` (n, m) says how far each observed place moves for a unit of each control, ``r`` how far it
is off now, both in mm. All functions work on scaled controls: one unit moves the place it moves
most by 1 mm, so that a bound on them is a bound on how far the shape can move."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, lsq_linear, milp
from scipy.sparse import csc_matrix, hstack, vstack

RIDGE = 0.003  # a needless motion of 0.1 mm costs as much as 0.0003 mm of rms
FIXED = 1e5  # the weight of a protected value against 1 mm of misfit
HELD = 1e3  # the weight of a place that is held at its bound
ROWS = 4000  # an LP sees at most about so many places at once, the worst first
HOLDING = 8  # so many groups of places are tried as the one that stands against the others


@dataclass(frozen=True, slots=True)
class Linear:
    """The scaled model ``r + a z`` with ``low <= z <= high`` and ``fixed z = due``; ``scale``: the
    control changes by ``z * scale``. ``limit``: how far each place may be off."""

    a: np.ndarray
    r: np.ndarray
    limit: np.ndarray
    scale: np.ndarray
    low: np.ndarray
    high: np.ndarray
    fixed: np.ndarray
    due: np.ndarray

    def change(self, z: np.ndarray) -> np.ndarray:
        return z * self.scale

    def left(self, z: np.ndarray) -> np.ndarray:
        return self.r + self.a @ z

    def worst(self, z: np.ndarray) -> float:
        """The largest miss as a share of what is allowed."""
        left = np.abs(self.left(z)) / self.limit
        return float(left.max()) if len(left) else 0.0


def linear(jac, r, limit, low, high, fixed=None, due=None, radius: float = np.inf) -> Linear:
    """The scaled model; no control moves any place by more than ``radius`` mm. ``fixed`` and
    ``due``: what the changes have to add up to for the protected values."""
    size = np.abs(jac).max(axis=0) if len(jac) else np.zeros(jac.shape[1])
    scale = np.where(size > 0.0, 1.0 / np.maximum(size, 1e-300), 0.0)
    none = np.where(scale > 0.0, scale, 1.0)
    fixed = np.zeros((0, len(scale))) if fixed is None else np.asarray(fixed, float)
    due = np.zeros(len(fixed)) if due is None else np.asarray(due, float)
    return Linear(jac * scale, np.asarray(r, float), np.broadcast_to(limit, len(r)).astype(float),
                  scale, np.maximum(np.asarray(low) / none, -radius),
                  np.minimum(np.asarray(high) / none, radius), fixed * scale, due)  # fmt: skip


def least_squares(m: Linear, smooth: np.ndarray | None = None, bound: np.ndarray | None = None,
                  side: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
    """The change with the least mean square misfit; motions without use are damped, and
    ``smooth`` (rows on the scaled controls) holds back what bends without need. Places with a
    ``side`` (1 or -1) are held to that side of their ``bound``."""
    n, k = m.a.shape
    if k == 0:
        return np.zeros(0)
    w = 1.0 / np.sqrt(max(n, 1))
    rows, right = [w * m.a, RIDGE * np.eye(k)], [-w * m.r, np.zeros(k)]
    if smooth is not None and len(smooth):
        rows.append(smooth)
        right.append(np.zeros(len(smooth)))
    if len(m.fixed):
        rows.append(FIXED * m.fixed)
        right.append(FIXED * m.due)
    if side is not None and side.any():
        on = side != 0.0
        rows.append(HELD * m.a[on])
        right.append(HELD * (side[on] * bound[on] - m.r[on]))
    a, b = np.vstack(rows), np.concatenate(right)
    z = np.linalg.lstsq(a, b, rcond=None)[0]
    if np.all(z >= m.low) and np.all(z <= m.high):
        return z
    wide = np.maximum(m.high, m.low + 1e-12)
    return np.clip(lsq_linear(a, b, (m.low, wide), method="bvls").x, m.low, m.high)


def least_maximum(m: Linear) -> tuple[np.ndarray, float, np.ndarray]:
    """The change with the least largest misfit: (change, that misfit as a share of what is
    allowed, a weight for every place that proves that no change does better, with signs). Places
    that are not among the worst are only looked at when they turn out to matter."""
    n, k = m.a.shape
    if n == 0:
        return np.zeros(k), 0.0, np.zeros(0)
    a, r = m.a / m.limit[:, None], m.r / m.limit
    z, used = np.zeros(k), np.zeros(n, bool)
    v, t = np.zeros(n), float(np.abs(r).max())
    for _ in range(12):
        left = np.abs(r + a @ z)
        worst = np.argsort(-left, kind="stable")[: ROWS // 4]
        new = worst[~used[worst] & (left[worst] >= t - 1e-9)] if used.any() else worst
        if not len(new):
            break
        used[new] = True
        rows = np.flatnonzero(used)
        one = -np.ones((len(rows), 1))
        got = linprog(
            np.append(np.zeros(k), 1.0),
            A_ub=np.vstack([np.hstack([a[rows], one]), np.hstack([-a[rows], one])]),
            b_ub=np.concatenate([-r[rows], r[rows]]),
            A_eq=np.hstack([m.fixed, np.zeros((len(m.fixed), 1))]) if len(m.fixed) else None,
            b_eq=m.due if len(m.fixed) else None,
            bounds=[*zip(m.low, m.high, strict=True), (0.0, None)], method="highs",
        )  # fmt: skip
        if got.x is None:
            break
        z, t = got.x[:k], float(got.x[k])
        up, down = np.split(-got.ineqlin.marginals, 2)
        v = np.zeros(n)
        v[rows] = up - down
    return z, float(np.abs(r + a @ z).max()), v


def certified(m: Linear, v: np.ndarray, open_share: float | np.ndarray = 0.0) -> float:
    """A lower bound of the largest misfit (as a share of what is allowed) that every change within
    the bounds leaves, from the weights ``v`` of ``least_maximum``: plain sums, no solver.

    ``open_share``: how far the linear model may be off at each place. It holds for this model and
    these bounds; what it says of the part itself rests on that allowance."""
    total = np.abs(v).sum()
    if total <= 0.0:
        return 0.0
    v = v / max(total, 1.0) if total > 1.0 else v
    w, given = (m.a / m.limit[:, None]).T @ v, 0.0
    if len(m.fixed):  # fixed z = due holds for every change allowed, so its share is known
        part = np.linalg.lstsq(m.fixed.T, w, rcond=None)[0]
        w, given = w - m.fixed.T @ part, float(part @ m.due)
    reach = np.where(w > 0.0, w * m.low, w * m.high)  # the least of w z over the box
    reach = np.where(np.abs(w) < 1e-12, 0.0, reach)
    return float(v @ (m.r / m.limit) + given + reach.sum()
                 - (np.abs(v) * np.broadcast_to(open_share, len(v))).sum())  # fmt: skip


def misfits(m: Linear, of: np.ndarray, share: float) -> list[int]:
    """Which groups of places (``of``) have to be given up for all others to come within ``share``
    of what is allowed, by the linear model: one after the other, always the one without which the
    rest comes nearest. Only a group with a weight in the proof can be one. What was given up early
    and turns out to be needless is taken back."""
    keep, out = np.ones(len(m.r), bool), []

    def without(rows: np.ndarray) -> tuple[float, np.ndarray]:
        _, level, weights = least_maximum(replace(m, a=m.a[rows], r=m.r[rows],
                                                  limit=m.limit[rows]))  # fmt: skip
        return level, weights

    while keep.any():
        level, weights = without(keep)
        if level <= share:
            break
        share_of = np.bincount(of[keep], np.abs(weights), minlength=int(of.max()) + 1)
        holding = np.argsort(-share_of, kind="stable")[:HOLDING]
        ways = {int(f): without(keep & (of != f))[0] for f in holding if share_of[f] > 1e-9}
        if not ways:
            break
        out.append(best := min(ways, key=lambda f: ways[f]))
        keep &= of != best
    for f in out[:-1]:
        if without(keep | (of == f))[0] <= share:
            keep |= of == f
            out.remove(f)
    return out


def merit(r: np.ndarray, limit: np.ndarray) -> float:
    """What a step has to lower (mm): the mean misfit, a part of the largest, and all that is
    beyond the limits."""
    r = np.abs(r)
    if not len(r):
        return 0.0
    over = float(np.maximum(r - limit, 0.0).max())
    return float(np.sqrt(np.mean(r**2))) + 0.25 * float(r.max()) + over


def solve(m: Linear, share: float, smooth: np.ndarray | None = None) -> np.ndarray:
    """The step of the search: least squares, with every place held within ``share`` of its limit.
    Where no change can do that, within the least that one can: what does not bear on the worst
    places is still fitted as well as it goes."""
    z = least_squares(m, smooth)
    if m.worst(z) <= share:
        return z
    level = least_maximum(m)[1]
    bound = max(share, level * (1.0 + 1e-3) + 1e-6) * m.limit
    side, best = np.zeros(len(m.r)), (merit(m.left(z), m.limit), z)
    for _ in range(40):  # the places at their bound: those beyond it, less those that let go
        left = m.left(z)
        new = np.where(left > bound, 1.0, np.where(left < -bound, -1.0, 0.0))
        stays = (side != 0.0) & (side * left >= bound * (1.0 - 1e-9))
        new = np.where(stays, side, new)
        if np.array_equal(new, side):
            break
        side = new
        z = least_squares(m, smooth, bound, side)
        now = merit(m.left(z), m.limit)
        if now < best[0]:
            best = now, z
    return best[1]


def held(m: Linear, keep: np.ndarray, share: float, smooth: np.ndarray | None) -> np.ndarray:
    """``solve`` with the controls ``keep`` alone."""
    k = np.flatnonzero(keep)
    part = Linear(m.a[:, k], m.r, m.limit, m.scale[k], m.low[k], m.high[k], m.fixed[:, k], m.due)
    z = np.zeros(len(keep))
    z[k] = solve(part, share, None if smooth is None else smooth[:, k])
    return z


def without_idle(m: Linear, z: np.ndarray, share: float, gain_mm: float,
                 smooth: np.ndarray | None = None) -> np.ndarray:  # fmt: skip
    """``z`` without the changes that improve the largest and the mean misfit by less than
    ``gain_mm``: the smallest go first, and the others are fitted again without them."""
    keep = np.abs(z) > 0.0

    def merit(x):
        left = np.abs(m.left(x))
        return float(left.max(initial=0.0)), float(np.sqrt(np.mean(left**2))) if len(left) else 0.0

    best = merit(z)
    for j in np.argsort(np.abs(z), kind="stable"):
        if not keep[j]:
            continue
        trial = keep.copy()
        trial[j] = False
        one = held(m, trial, share, smooth) if trial.any() else np.zeros(len(z))
        now = merit(one)
        if now[0] <= max(best[0] + gain_mm, 0.0) and now[1] <= best[1] + 0.5 * gain_mm:
            keep, z = trial, one
    return z


def fewest(m: Linear, z: np.ndarray, cost: np.ndarray, share: float,
           seconds: float = 20.0) -> tuple[np.ndarray, bool]:  # fmt: skip
    """(the change that touches the fewest controls and meets ``share`` of the limits everywhere,
    whether that number is proven for this model). ``z`` is one that meets them."""
    k = len(z)
    a, r = m.a / m.limit[:, None], m.r / m.limit
    rows = np.argsort(-np.abs(r + a @ z), kind="stable")[: ROWS // 4]
    best, proven = z, False
    top = np.maximum(np.abs(m.low), np.abs(m.high))
    top = np.where(np.isfinite(top), top, 10.0)
    for _ in range(8):
        eye = csc_matrix(np.diag(top))
        one, off = csc_matrix(np.eye(k)), csc_matrix((len(rows), k))
        rules = [LinearConstraint(hstack([csc_matrix(a[rows]), off]), -share - r[rows],
                                  share - r[rows]),
                 LinearConstraint(vstack([hstack([one, -eye]), hstack([-one, -eye])]), -np.inf,
                                  0.0)]  # fmt: skip
        if len(m.fixed):
            rules.append(LinearConstraint(np.hstack([m.fixed, np.zeros_like(m.fixed)]), m.due,
                                          m.due))  # fmt: skip
        got = milp(np.concatenate([np.zeros(k), cost]), constraints=rules,
                   integrality=np.concatenate([np.zeros(k), np.ones(k)]),
                   bounds=Bounds(np.concatenate([np.maximum(m.low, -top), np.zeros(k)]),
                                 np.concatenate([np.minimum(m.high, top), np.ones(k)])),
                   options={"time_limit": seconds})  # fmt: skip
        if got.x is None:
            return best, False
        x = np.where(got.x[k:] > 0.5, got.x[:k], 0.0)
        left = np.abs(r + a @ x)
        if left.max(initial=0.0) <= share * (1.0 + 1e-6):
            return x, got.status == 0
        more = np.argsort(-left, kind="stable")[: ROWS // 8]
        rows, proven = np.union1d(rows, more[left[more] > share]), False
    return best, proven


__all__ = ["Linear", "certified", "fewest", "held", "least_maximum", "least_squares",
           "linear", "merit", "misfits", "solve", "without_idle"]  # fmt: skip
