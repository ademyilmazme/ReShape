"""Faces that follow the authoritative skeleton: the constrained correction of a prediction.

A predicted face meets its edges only as well as its net allows. A face with 4 to 30 poles has
full column rank on its boundary and still leaves 0.002 to 0.3 mm (report 39, section 2), so
raising the weight of the boundary cannot close it. ``conform`` changes only faces that leave a
budget of the skeleton. The first change found that brings them within it is taken; it is small,
but the least one only on demand (``least``). In a morph that would cost next to no time, but it
stops at the very edge of the budgets and leaves larger kinks at smooth edges:

1. **activation**: the trace of the face is compared with the edge at graded parameters; a face
   within every budget is returned unchanged;
2. **correction**: a small change of the face, measured at its data points and by the second
   differences of its poles, that brings every boundary point within its budget and keeps every
   data point within the fit tolerance or, where the edges ask for more, ``DATA_SLACK`` of it
   (``bounded.bounded_fit``, a second-order cone program). No data point is held closer than
   the prediction is to it. Neighbouring poles resist being moved apart by more than a share of
   their distance (``STRETCH``): where two pole rows lie 0.002 mm apart (the thin end of a
   sliver), moving one of them by 0.005 mm folds the surface over. The edges are asked for first,
   at every second point; a net that cannot follow them there is not asked for more. The other
   points and the data follow where they leave their budget;
3. **refinement**: only when the correction does not succeed, and only by the direction whose
   added poles lower the violation most per pole. Spans are split where the violation is, down to
   a least width (``refinement``). A local bump needs several halvings before the first pole feels
   it, so steps without gain are no reason to end. One is a clash: a data point and an edge that
   ask for different things at the same place (``_Problem.clash``), which no poles can give. The
   smallest net that comes as near as the best one is kept. Where none suffices, one or two nets of
   the allowed size are tried if the caller wants them (``dense``), and taken if everything is met
   on them and the face is not tilted for it;
4. **acceptance**: the correction is refused when it leaves a data point by more than that, or
   when it folds: normals that turn by more than ``MAX_TURN_DEG`` beyond the turn of the whole
   face, by a larger total than before. They are looked at along the edges, at the data and in
   every knot cell inside the face (``inside``). The whole face turns as the prediction does in the
   median; a caller that finds this too large to believe gives the face to compare with
   (``expected``: the reference moved by the displacement field). Measured against itself, a
   correction that is turned over altogether has no fold. A point whose tangent plane is lost, or
   where less than ``MIN_AREA`` of the area is left, counts as turned over. The prediction then
   stays and the reason is reported. A prediction that is itself folded is activated for that
   alone.

The outcome of each face is named (``Status``): within its budgets, corrected, in conflict with the
data (a clash, or the edges alone could be met), limited by the net (``reach`` proves up to rounding
that none of the largest nets tried can meet the *edges* either), or not converged. ``info``
describes the face that is returned; what was tried and refused is under ``refused``. A caller that
changes the face afterwards asks for the numbers of the new one (``measured``)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import Any

import numpy as np
from scipy.sparse import identity
from scipy.spatial import cKDTree

from ..geometry.bspline import Patch
from ..geometry.nets import (
    clamped,
    design,
    first_differences,
    knot_cells,
    pole_ties,
    second_differences,
)
from .bounded import INSIDE, PRIMAL_ROUNDS, Metric, bounded_fit, lessen, rank, reach
from .inside import cell_centres
from .refinement import densest, finer

DATA_SIGMA_MM = 0.02  # a data point may move this much at the cost of one budget unit
RIDGE = 1e-4  # of the data weight: poles that neither data nor boundary determine stay
ACTIVATIONS = 4  # rounds of constraint generation on one net
MAX_STEPS = 24  # refinement steps of one face
GROWTH = 6.0  # a face gets at most this many times its poles ...
POLES_FLOOR = 400  # ... or this many, whichever is larger
POLES_PER_EDGE = 8.0  # ... or this many per edge use: every hole of a plate needs its own knots
POLES_CAP = 2400  # and never more than this
SPARSE_POLES = 200  # nets from this size on keep their equations sparse ...
SPARSE_SIZE = 1e6  # ... and smaller ones with this many entries: a plate of 1678 edges and 77 poles
POLISH_ROUNDS = 40  # weight updates on a net that is close, before poles are added
HELPS = 0.95  # of the violation: a step that leaves more did not help
LEAST_STEPS = 4  # refinements for a smaller change
MAX_BEND = 1.0  # mm of change per mm between two points of a face (45 degrees)
N_NEAR = 8  # data points next to an edge point that are compared with it
CLOSE = 3.0  # a net gets more rounds when the points of its equations are within this many budgets
NEAR = 1.5  # ... and is asked for the points between them when these are within this many
DATA_SLACK = 1.5  # tolerances (half the target): a correction within it is still accurate
STRETCH = 0.02  # of the distance of two neighbouring poles: their relative move of unit cost
MIN_POLE_GAP_MM = 1e-3  # poles closer than this count as this far apart
FOLDED = 1e4  # cost per pole: neighbours moved apart by more than their distance, all over the
# face. The corrections of SimJEB 220 and 345 that meet their budgets cost up to 1300
LARGE_TURN_DEG = 30.0  # a face turned by more than this as a whole is compared with ``expected``
MAX_TURN_DEG = 60.0  # a normal turned this much more than the face's usual turn: a fold (> 90)
MIN_AREA = 0.01  # of its area: a strip squeezed evenly to nothing keeps its normals to the end
TILT_DEG = 1.0  # one of the densest nets is not worth a larger turn against the prediction: their
# narrow spans meet every edge of SimJEB 345, F319, with normals turned by 100 degrees at a corner


class Status(StrEnum):
    WITHIN = "within"  # the prediction already meets every budget
    CORRECTED = "corrected"
    NET_LIMIT = "net_limit"  # not even the largest nets tried reach the budgets (lower bound > 1)
    NOT_CONVERGED = "not_converged"  # the iteration stopped above the budgets
    CONFLICT = "data_conflict"  # following the edges would leave the data beyond their tolerance
    FOLD = "fold"  # following the edges would lose local injectivity


@dataclass(frozen=True, slots=True, eq=False)
class Trace:
    """Points of one edge use on a face: where the face is evaluated, where it has to be."""

    edge: int
    uv: np.ndarray  # (n, 2)
    target: np.ndarray  # (n, 3)
    budget: np.ndarray  # (n,)
    check: np.ndarray  # (n,) bool: measured only, not in the equations


@dataclass(frozen=True, slots=True, eq=False)
class Data:
    """The data points of a face, what the prediction misses there, and how much it may miss."""

    uv: np.ndarray  # (n, 2)
    residual: np.ndarray  # (n, 3): data minus prediction
    tol_mm: float | np.ndarray  # of all, or (n,)


@dataclass(frozen=True, slots=True, eq=False)
class Conformed:
    nominal: Patch  # the reference patch on the net of ``solved``
    solved: Patch
    status: Status
    info: dict[str, Any] = field(default_factory=dict)
    # of a correction that was not used: how much of its cost each point of the traces makes, or
    # how much less there would be with a wider budget for it
    pull: np.ndarray | None = None


@dataclass(frozen=True, slots=True, eq=False)
class _Try:
    nominal: Patch
    patch: Patch
    dx: np.ndarray  # (n_poles, 3)
    worst: float
    rms: float
    bad: np.ndarray  # (m, 2) parameters outside their budget
    eps: np.ndarray  # the distances asked for
    w: np.ndarray  # weights of the points (zero: not in the equations), as ``BoundedFit.w``
    x: np.ndarray  # the solution in the metric's own origin
    fit: float  # the violation of the points in the equations
    stuck: bool  # more rounds would not help


class _Problem:
    """The equations of one face for any net of the same surface."""

    def __init__(self, patch: Patch, traces: Sequence[Trace], data: Data) -> None:
        n = len(data.uv)
        uv = np.vstack([t.uv for t in traces])
        target = np.vstack([t.target for t in traces])
        self.uv = np.vstack([uv, data.uv])
        self.r = np.vstack([target - patch.evaluate(uv[:, 0], uv[:, 1]), data.residual])
        # a data point the prediction already misses by more may stay where it is
        own = np.linalg.norm(data.residual, axis=1)
        self.eps, self.limit = (
            np.concatenate([*(t.budget for t in traces), np.maximum(share * data.tol_mm, own)])
            for share in (1.0, DATA_SLACK))  # asked for, and judged by  # fmt: skip
        self.check = np.concatenate([*(t.check for t in traces), np.ones(n, bool)])
        self.edge = np.concatenate([*(np.full(len(t.uv), t.edge) for t in traces),
                                    np.full(n, -1)])  # fmt: skip
        self.data_uv = data.uv
        self.at = patch.evaluate(self.uv[:, 0], self.uv[:, 1])
        self._last: tuple = (None, None, None)

    def report(self, move: np.ndarray, n_poles: int) -> dict[str, Any]:
        """What a face moved by ``move`` at the points still misses."""
        miss = np.linalg.norm(move - self.r, axis=1)
        v, on = miss / self.limit, self.edge >= 0
        worst = int(np.argmax(np.where(on, v, -1.0)))
        return {"violation_after": float(v[on].max()), "gap_after_mm": float(miss[on].max()),
                "data_violation_after": float(v[~on].max(initial=0.0)),
                "data_miss_mm": float(miss[~on].max(initial=0.0)), "poles_after": n_poles,
                "worst_edge": int(self.edge[worst]) + 1}  # fmt: skip

    def rms(self) -> float:
        """Of the violations of the prediction (``_Try.rms`` for a correction)."""
        return float(np.sqrt(np.mean((np.linalg.norm(self.r, axis=1) / self.limit) ** 2)))

    def metric(self, nominal: Patch, patch: Patch, T) -> tuple[Metric, np.ndarray]:
        """The metric of a correction and the correction of least cost without any boundary: it
        is zero unless the prediction pulls close poles apart."""
        _, _, ku, kv = knot_cells(patch, self.uv[:1])
        g = np.array(np.meshgrid(0.5 * (ku[1:] + ku[:-1]), 0.5 * (kv[1:] + kv[:-1]))).reshape(2, -1)
        A = design(patch, np.vstack([self.data_uv, g.T])) @ T
        S = second_differences(patch.nu, patch.nv) @ T
        gram = (A.T @ A + S.T @ S + RIDGE**2 * identity(T.shape[1])) / DATA_SIGMA_MM**2
        F = first_differences(patch.nu, patch.nv)
        apart = np.linalg.norm(F @ nominal.poles.reshape(-1, 3), axis=1)
        w = 1.0 / (STRETCH * np.maximum(apart, MIN_POLE_GAP_MM))
        F = F.multiply(w[:, None]).tocsr()
        done = F @ (patch.poles - nominal.poles).reshape(-1, 3)
        F = F @ T
        metric = Metric(_rows((gram + F.T @ F).tocsr()))
        return metric, metric.solve(-(F.T @ done))

    def equations(self, nominal: Patch, patch: Patch) -> tuple:
        """The ties of a net, the rows of all points, the metric and its origin (``metric``)."""
        if self._last[0] is not nominal or self._last[1] is not patch:
            T = pole_ties(nominal).matrix
            D = _rows(design(patch, self.uv) @ T)
            self._last = nominal, patch, (T, D, *self.metric(nominal, patch, T))
        return self._last[2]

    def solve(self, nominal: Patch, patch: Patch, rounds: int = PRIMAL_ROUNDS,
              after: _Try | None = None) -> _Try:  # fmt: skip
        """The bounded correction on one net. The points between the equations are measured too:
        where these are met, or nearly, one that leaves its budget becomes an equation (constraint
        generation). With the data within their tolerance and, where it is they that hinder,
        within the slack. ``after``: to go on where it ran out of rounds."""
        T, D, metric, x0 = self.equations(nominal, patch)
        r, best = self.r - D @ x0, after
        for eps in (self.eps, self.limit):
            w, left = np.where(self.check, 0.0, 1.0 / eps), rounds
            if after is not None:
                if eps is self.eps and after.eps is not eps:
                    continue
                if after.eps is eps:
                    w, left = after.w, rounds - PRIMAL_ROUNDS
            for _ in range(ACTIVATIONS):
                use = w > 0.0
                fit = bounded_fit(D[use], r[use], eps[use], metric, left, w[use],
                                  FOLDED * D.shape[1])  # fmt: skip
                x, w = x0 + fit.x, np.zeros(len(w))
                w[use] = fit.w
                miss = np.linalg.norm(D @ x - self.r, axis=1)
                new = ~use & (miss > INSIDE * eps)
                if fit.violation > NEAR or not new.any():
                    break
                w, left = np.where(use | new, 1.0 / eps, 0.0), rounds
            v = miss / self.limit
            if best is None or v.max() < best.worst:
                best = _Try(nominal, patch, T @ x, float(v.max()), float(np.sqrt(np.mean(v**2))),
                            self.uv[v > INSIDE], eps, w, fit.x, fit.violation,
                            fit.stuck)  # fmt: skip
            if best.worst <= INSIDE or not w[self.edge < 0].any():
                break
        return best

    def moved(self, t: _Try) -> float:
        """The largest change of the face at its points."""
        return float(np.linalg.norm(design(t.patch, self.uv) @ t.dx, axis=1).max())

    def lessened(self, t: _Try) -> _Try:
        """``t``, which meets every distance, with the least change that does."""
        T, D, metric, x0 = self.equations(t.nominal, t.patch)
        outside = np.linalg.norm(D @ (x0 + t.x) - self.r, axis=1) > INSIDE * t.eps
        eps = self.limit if outside.any() else t.eps
        x = x0 + lessen(D, self.r - D @ x0, eps, metric, t.x, t.w)
        v = np.linalg.norm(D @ x - self.r, axis=1) / self.limit
        return replace(t, dx=T @ x, worst=float(v.max()), rms=float(np.sqrt(np.mean(v**2))))

    def bound(self, t: _Try) -> tuple[float, int]:
        """``(reach, rank)`` of the boundary equations on this net, without the data."""
        on = self.edge >= 0
        C = self.equations(t.nominal, t.patch)[1][on]
        return reach(C, self.r[on], self.eps[on]), rank(C, self.eps[on])

    def clash(self) -> bool:
        """Whether an edge and a data point next to it ask for more than a face can change between
        them (``MAX_BEND``), whatever its net."""
        on = self.edge >= 0
        if on.all():
            return False
        n = min(N_NEAR, int((~on).sum()))
        gap, i = cKDTree(self.at[~on]).query(self.at[on], k=np.arange(1, n + 1))
        change = np.linalg.norm(self.r[on][:, None] - self.r[~on][i], axis=2)
        return bool(np.any(change > self.limit[on][:, None] + self.limit[~on][i] + MAX_BEND * gap))

    def contradiction(self, t: _Try) -> float:
        """``reach`` of the edges and the data together on this net."""
        return reach(self.equations(t.nominal, t.patch)[1], self.r, self.limit)


def _rows(D):
    """The matrix of a small net dense, a large one sparse (``SPARSE_POLES``, ``SPARSE_SIZE``)."""
    n, size = D.shape[1], D.shape[0] * D.shape[1]
    return D.tocsr() if n >= SPARSE_POLES or size >= SPARSE_SIZE else D.toarray()


def _normals(patch: Patch, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``Patch.tangent_normals`` at ``uv`` and the area per unit of the parameters there."""
    du, dv = patch.derivatives(uv[:, 0], uv[:, 1])[1:]
    return patch.normals_from(du, dv), np.linalg.norm(np.cross(du, dv), axis=1)


def _angles(ref: tuple[np.ndarray, np.ndarray], new: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Between two sets of ``_normals`` (degrees), NaN where the first has none."""
    (n0, a0), (n1, a1) = ref, new
    ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", n0, n1), -1.0, 1.0)))
    ang = np.where(np.isfinite(ang) & (a1 > MIN_AREA * a0), ang, 180.0)
    return np.where(np.isfinite(n0[:, 0]), ang, np.nan)


def _median(ang: np.ndarray) -> float:
    ang = ang[np.isfinite(ang)]
    return float(np.median(ang)) if len(ang) else 0.0


def turned_by(nominal: Patch, patch: Patch, uv: np.ndarray) -> np.ndarray:
    """The angles between the normals of the reference and of the new patch at ``uv`` (degrees):
    nan where the reference has none, 180 where only the new patch has none, or next to no area."""
    return _angles(_normals(nominal, uv), _normals(patch, uv))


def normal_angles(nominal: Patch, patch: Patch, uv: np.ndarray) -> np.ndarray:
    """``turned_by`` without the points where the reference has no normal."""
    ang = turned_by(nominal, patch, uv)
    return ang[np.isfinite(ang)]


def _excess(turn: np.ndarray) -> float:
    """How much a face is folded: the sum of the turns beyond ``MAX_TURN_DEG``."""
    return float(np.sum(np.maximum(turn - MAX_TURN_DEG, 0.0)))


class _Judge:
    """What a face is measured by, whichever its net: its edges and data, and how far it is turned
    against ``like``, the reference, or what is ``expected`` where it turns too far for that."""

    def __init__(self, nominal: Patch, predicted: Patch, traces: Sequence[Trace], data: Data,
                 expected: Callable[[], Patch | None] | None) -> None:  # fmt: skip
        self.prob = prob = _Problem(predicted, traces, data)
        self.curves = [t.uv for t in traces]
        self.like, self.base = nominal, _normals(nominal, prob.uv)
        self.predicted, self.normals = predicted, _normals(predicted, prob.uv)
        ang = _angles(self.base, self.normals)
        self.usual = _median(ang)
        if expected is not None and _median(ang[prob.edge >= 0]) > LARGE_TURN_DEG:
            if (like := expected()) is not None:
                self.like, self.base, self.usual = like, _normals(like, prob.uv), 0.0

    def inner(self, patch: Patch) -> np.ndarray:
        """The places looked at besides the points of the equations."""
        return cell_centres(patch, self.curves)

    def turns(self, patch: Patch, inner: np.ndarray) -> tuple[float, float]:
        """The largest turn beyond that of the whole face (degrees), and ``_excess``."""
        own = patch is self.predicted
        here = self.normals if own else _normals(patch, self.prob.uv)
        ang = np.r_[_angles(self.base, here), turned_by(self.like, patch, inner)]
        turn = np.abs(ang[np.isfinite(ang)] - self.usual)
        return float(turn.max(initial=0.0)), _excess(turn)

    def report(self, patch: Patch) -> dict[str, Any]:
        """What a face misses, how it is turned, and how far its data points have moved."""
        prob = self.prob
        move = patch.evaluate(prob.uv[:, 0], prob.uv[:, 1]) - prob.at
        turn, folded = self.turns(patch, self.inner(patch))
        far = np.linalg.norm(move[prob.edge < 0], axis=1).max(initial=0.0)
        return prob.report(move, patch.n_poles) | {
            "turn_after_deg": turn, "folded_after": folded, "data_move_max_mm": float(far),
        }  # fmt: skip

    def more_folded(self, patch: Patch, folded: float) -> bool:
        """Whether ``folded``, of ``report``, is more than the prediction has at the same places."""
        return folded > 0.0 and folded > self.turns(self.predicted, self.inner(patch))[1]

    def tilted(self, patch: Patch) -> bool:
        ang = np.r_[_angles(self.normals, _normals(patch, self.prob.uv)),
                    turned_by(self.predicted, patch, self.inner(patch))]  # fmt: skip
        return bool(np.nanmax(ang, initial=0.0) > TILT_DEG)


def measured(
    c: Conformed, patch: Patch, nominal: Patch, predicted: Patch, traces: Sequence[Trace],
    data: Data, expected: Callable[[], Patch | None] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """The numbers of ``c``, the outcome of ``conform`` for these arguments, for ``patch``, what was
    made of it afterwards; and how far that moved the face (``later_move_mm``)."""
    judge = _Judge(nominal, predicted, traces, data, expected)
    u, v = np.vstack([judge.prob.uv, judge.inner(patch)]).T
    far = np.linalg.norm(patch.evaluate(u, v) - c.solved.evaluate(u, v), axis=1).max()
    return judge.report(patch) | {"later_move_mm": float(far)}


def less_folded(c: Conformed, field: Conformed, data_mm: float) -> Conformed:
    """``field`` (a correction started from the displacement field) instead of ``c`` when it is
    less folded, or no more folded and closer to its edges, and does not pay for that: its edges
    are within their budgets or no farther off than before, its nodes within ``data_mm`` or no
    farther off."""
    if field.status not in (Status.CORRECTED, Status.WITHIN, Status.NOT_CONVERGED):
        return c
    (fold, fold1), (miss, miss1), (data, data1) = (
        [x.info[key] for x in (c, field)]
        for key in ("folded_after", "violation_after", "data_miss_mm")
    )
    better = fold1 < fold or (fold1 <= fold and miss1 < miss)
    if better and miss1 <= max(miss, 1.0) and data1 <= max(data, data_mm):
        field.info["from_field"] = True
        return field
    return c


def _moved(t: _Try) -> Patch:
    return t.patch.with_poles(t.patch.poles + t.dx.reshape(t.patch.poles.shape))


def _dense(judge: _Judge, small: _Try, limit: int) -> tuple[_Try, list[_Try]]:
    """``small``, or the first of the densest nets on which everything is met and the face is not
    tilted for it; and those tried in vain."""
    edges, tried = judge.prob.uv[judge.prob.edge >= 0], []
    for nets in densest(small.nominal, small.patch, edges, limit):
        t = judge.prob.solve(*nets, POLISH_ROUNDS)
        if t.worst <= INSIDE and not judge.tilted(_moved(t)):
            return t, tried
        tried.append(t)
    return small, tried


def _refined(prob: _Problem, start: _Try, limit: int, steps: int) -> tuple[_Try, _Try, int]:
    """``start`` or, where its net does not suffice, one refined in up to ``steps`` steps: ``(best
    try, the one on the largest net, steps)``."""
    tries, best, cur = [start], start, start
    while best.worst > INSIDE and len(tries) <= max(steps, 1):
        if cur.fit < CLOSE and not cur.stuck:
            cur = prob.solve(cur.nominal, cur.patch, POLISH_ROUNDS, cur)
            tries[-1] = cur
            best = min(tries, key=lambda t: t.worst)
            if cur.worst <= INSIDE:
                break
        if not steps:
            break
        trials = [prob.solve(*c) for c in finer(cur.nominal, cur.patch, cur.bad, limit)]
        if not trials:
            break

        def gain(t: _Try, ref: _Try = cur) -> float:
            """Violation removed per added pole: the leverage of the new directions."""
            return np.log(ref.rms / max(t.rms, 1e-12)) / max(t.patch.n_poles - ref.patch.n_poles, 1)

        cur = max(trials, key=gain)
        tries.append(cur)
        best = min(tries, key=lambda t: t.worst)
    if best.worst > INSIDE:  # poles that did not help are not kept
        best = next(t for t in tries if HELPS * t.worst <= best.worst)
    return best, cur, len(tries) - 1


def _least(prob: _Problem, start: _Try, limit: int) -> _Try:
    """``start``, which meets every distance, with the least change that does. A net too coarse for
    what an edge asks of it can do it all the same, by moves of the whole face many times as large
    (0.05 mm for 0.004 mm on ABC 1349, where three vertices in 2 mm of an edge lie on either side
    of the face in turn). So while the face moves farther than it was off, spans are split where it
    was, and the net on which it moves the least is taken."""
    miss = np.linalg.norm(prob.r, axis=1)
    off = prob.uv[miss > INSIDE * prob.limit]
    best = prob.lessened(start)
    size, cur = prob.moved(best), best
    for _ in range(LEAST_STEPS):
        if size <= miss.max():
            break
        nets = finer(cur.nominal, cur.patch, off, limit)
        trials = [prob.solve(*c, POLISH_ROUNDS) for c in nets]
        if not trials:
            break
        good = [prob.lessened(t) for t in trials if t.worst <= INSIDE]
        cur = min(good, key=prob.moved) if good else min(trials, key=lambda t: t.worst)
        if good and prob.moved(cur) < size:
            best, size = cur, prob.moved(cur)
    return best


def conform(
    nominal: Patch,
    predicted: Patch,
    traces: Sequence[Trace],
    data: Data,
    expected: Callable[[], Patch | None] | None = None,
    *,
    least: bool = False,
    grow: bool = True,
    dense: bool = False,
) -> Conformed:
    """``predicted`` corrected to follow ``traces`` (module docstring). ``nominal`` is the
    reference patch on the same net; it is refined alongside, so ``solved - nominal`` stays the
    displacement of the face. ``expected``: gives roughly the result, to tell folds from turns
    where the face is turned by more than ``LARGE_TURN_DEG`` along its edges.
    ``least``: the least change that meets every distance, for a face with few data points; the
    first one found draws the whole boundary towards its edges, and where nothing holds the
    face it follows (0.07 mm for a violation of 0.004 mm on ABC 1349). Without ``grow`` the net
    stays as it is, and a correction that misses a budget is not used. ``dense``: a face that would
    be given up may get one of the ``densest`` nets instead."""
    if not traces:
        return Conformed(nominal, predicted, Status.WITHIN)
    judge = _Judge(nominal, predicted, traces, data, expected)
    prob, kept = judge.prob, judge.report(predicted)
    info: dict[str, Any] = {"violation_before": kept["violation_after"],
                            "gap_before_mm": kept["gap_after_mm"],
                            "data_miss_before_mm": kept["data_miss_mm"],
                            "poles_before": predicted.n_poles,
                            "turn_before_deg": kept["turn_after_deg"],
                            "folded_before": kept["folded_after"]}  # fmt: skip
    if kept["violation_after"] <= INSIDE and not kept["folded_after"]:
        return Conformed(nominal, predicted, Status.WITHIN, info | kept)
    wanted = max(GROWTH * predicted.n_poles, POLES_FLOOR, POLES_PER_EDGE * len(traces))
    limit = max(min(int(wanted), POLES_CAP), predicted.n_poles)
    start = prob.solve(clamped(nominal), clamped(predicted))
    clash = False
    if start.worst > INSIDE and grow:  # the prediction's net does not suffice: could it?
        info["lower_bound_before"], info["rank_before"] = prob.bound(start)
        clash = prob.clash()
    most = 0 if not grow else 1 if clash else MAX_STEPS
    cur, largest, steps = _refined(prob, start, limit, most)
    large = [largest]
    if cur.worst > INSIDE and dense and grow and not clash:
        cur, tried = _dense(judge, cur, limit)
        large += tried
    if least and cur.worst <= INSIDE:
        cur = _least(prob, cur, limit)
    solved = _moved(cur)
    after = judge.report(solved) | {"steps": steps}
    miss = np.linalg.norm(design(cur.patch, prob.uv) @ cur.dx - prob.r, axis=1)
    pull = (miss * cur.w)[prob.edge >= 0] ** 2
    if cur.worst <= INSIDE:
        status = Status.CORRECTED
    elif not grow:
        info |= kept | {"refused": after}
        return Conformed(nominal, predicted, Status.NOT_CONVERGED, info, pull)
    else:
        bounds = [prob.bound(t) for t in large]
        able = int(np.argmin([b for b, _ in bounds]))  # the net that comes nearest to the edges
        after["lower_bound"], after["rank"] = bounds[able]
        after["bound_poles"] = large[able].patch.n_poles
        status = (Status.CONFLICT if clash else
                  Status.NET_LIMIT if after["lower_bound"] > INSIDE else
                  Status.CONFLICT if prob.contradiction(large[able]) > INSIDE else
                  Status.NOT_CONVERGED)  # fmt: skip
    if after["data_violation_after"] > INSIDE:
        status, use = Status.CONFLICT, False
    elif judge.more_folded(solved, after["folded_after"]):
        status, use = Status.FOLD, False
    else:  # one that is no better than the prediction is not used either
        use = status is Status.CORRECTED or cur.rms < prob.rms()
    if use:
        return Conformed(cur.nominal, solved, status, info | after)
    return Conformed(nominal, predicted, status, info | kept | {"refused": after}, pull)


__all__ = [
    "Conformed",
    "Data",
    "Status",
    "Trace",
    "conform",
    "less_folded",
    "measured",
    "normal_angles",
    "turned_by",
]
