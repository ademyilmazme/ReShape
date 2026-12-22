"""Faces that follow the authoritative skeleton: the constrained correction of a prediction.

A predicted face meets its edges only as well as its net allows. A face with 4 to 30 poles has
full column rank on its boundary and still leaves 0.002 to 0.3 mm (report 39, section 3), so
raising the weight of the boundary cannot close it. ``conform`` changes only faces that leave a
budget of the skeleton, and only as much as needed:

1. **activation**: the trace of the face is compared with the edge at graded parameters; a face
   within every budget is returned unchanged;
2. **correction**: the least change of the face, measured at its data points and by the second
   differences of its poles, that brings every boundary point within its budget and keeps every
   data point within the fit tolerance (``bounded.bounded_fit``, a second-order cone program).
   Neighbouring poles resist being moved
   apart by more than a share of their distance (``STRETCH``): where two pole rows lie 0.002 mm
   apart (the thin end of a sliver), moving one of them by 0.005 mm folds the surface over;
3. **refinement**: only when the correction does not succeed, and only by the direction whose
   added poles lower the violation most per pole. Spans are split where the violation is; a span
   never gets narrower than ``MIN_SPAN_MM``, where a budget would tilt the strip instead of
   bending the face;
4. **acceptance**: the correction is refused when it leaves the data by more than ``DATA_SLACK``
   tolerances, or when it folds: normals that turn by more than ``MAX_TURN_DEG`` beyond the turn
   of the whole face, by a larger total than before. The prediction then stays and the reason is
   reported. A prediction that is itself folded is activated for that alone.

The outcome of each face is named (``Status``): within its budgets, corrected, limited by the net
(``reach`` proves up to rounding that no poles of the allowed net suffice), not converged, or in
conflict with the data."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np

from ..geometry.bspline import Patch, insert_knots
from ..geometry.nets import (
    clamped,
    design,
    first_differences,
    knot_cells,
    pole_ties,
    second_differences,
    tie_matrix,
)
from .bounded import INSIDE, Metric, bounded_fit, rank, reach

DATA_SIGMA_MM = 0.02  # a data point may move this much at the cost of one budget unit
RIDGE = 1e-4  # of the data weight: poles that neither data nor boundary determine stay
MIN_DEGREE = 3
MIN_SPAN_MM = 0.25  # no knot span is split below this width
ACTIVATIONS = 4  # rounds of constraint generation on one net
MAX_STEPS = 24  # refinement steps of one face
GROWTH = 6.0  # a face gets at most this many times its poles ...
POLES_FLOOR = 400  # ... or this many, whichever is larger
POLES_PER_EDGE = 8.0  # ... or this many per edge use: every hole of a plate needs its own knots
POLES_CAP = 2400  # and never more than this
SPARSE_POLES = 200  # nets from this size on keep their equations sparse
POLISH_ROUNDS = 40  # weight updates on a net that is close, before poles are added
CLOSE = 3.0  # a net is close when its worst point is within this many budgets
DATA_SLACK = 1.5  # tolerances (half the target): a correction within it is still accurate
STRETCH = 0.25  # of the distance of two neighbouring poles: their relative move of unit cost
MIN_POLE_GAP_MM = 1e-4  # poles closer than this count as this far apart
MAX_TURN_DEG = 60.0  # a normal turned this much more than the face's usual turn: a fold (> 90)
NO_NORMAL = 1e-3  # |Su x Sv| below this share of |Su||Sv|: no tangent plane


class Status(StrEnum):
    WITHIN = "within"  # the prediction already meets every budget
    CORRECTED = "corrected"
    NET_LIMIT = "net_limit"  # no poles of the allowed net reach the budgets (lower bound > 1)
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
    tol_mm: float


@dataclass(frozen=True, slots=True, eq=False)
class Conformed:
    nominal: Patch  # the reference patch on the net of ``solved``
    solved: Patch
    status: Status
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, eq=False)
class _Try:
    nominal: Patch
    patch: Patch
    dx: np.ndarray  # (n_poles, 3)
    worst: float
    rms: float
    bad: np.ndarray  # (m, 2) parameters outside their budget


class _Problem:
    """The equations of one face for any net of the same surface."""

    def __init__(self, patch: Patch, traces: Sequence[Trace], data: Data) -> None:
        n = len(data.uv)
        uv = np.vstack([t.uv for t in traces])
        target = np.vstack([t.target for t in traces])
        self.uv = np.vstack([uv, data.uv])
        self.r = np.vstack([target - patch.evaluate(uv[:, 0], uv[:, 1]), data.residual])
        # a data point the prediction already misses by more may stay where it is
        allowed = np.maximum(data.tol_mm, np.linalg.norm(data.residual, axis=1))
        self.eps = np.concatenate([*(t.budget for t in traces), allowed])
        self.check = np.concatenate([*(t.check for t in traces), np.ones(n, bool)])
        self.edge = np.concatenate([*(np.full(len(t.uv), t.edge) for t in traces),
                                    np.full(n, -1)])  # fmt: skip
        self.data_uv = data.uv

    def violation(self) -> np.ndarray:
        return np.linalg.norm(self.r, axis=1) / self.eps

    def metric(self, nominal: Patch, patch: Patch, T) -> tuple[Metric, np.ndarray]:
        """The metric of a correction and the correction of least cost without any boundary: it
        is zero unless the prediction pulls close poles apart."""
        _, _, ku, kv = knot_cells(patch, self.uv[:1])
        g = np.array(np.meshgrid(0.5 * (ku[1:] + ku[:-1]), 0.5 * (kv[1:] + kv[:-1]))).reshape(2, -1)
        A = design(patch, np.vstack([self.data_uv, g.T])) @ T
        S = second_differences(patch.nu, patch.nv) @ T
        gram = (A.T @ A + S.T @ S).toarray()
        gram[np.diag_indices_from(gram)] += RIDGE**2
        gram /= DATA_SIGMA_MM**2
        F = first_differences(patch.nu, patch.nv)
        apart = np.linalg.norm(F @ nominal.poles.reshape(-1, 3), axis=1)
        w = 1.0 / (STRETCH * np.maximum(apart, MIN_POLE_GAP_MM))
        F = F.multiply(w[:, None]).tocsr()
        done = F @ (patch.poles - nominal.poles).reshape(-1, 3)
        F = F @ T
        metric = Metric(gram + (F.T @ F).toarray())
        return metric, metric.back(metric.forth(-(F.T @ done)))

    def solve(self, nominal: Patch, patch: Patch, polish: bool = False) -> _Try:
        """The bounded correction on one net. The points between the equations are measured too;
        one that leaves its budget becomes an equation (constraint generation)."""
        T = tie_matrix(pole_ties(patch))
        D = _rows(design(patch, self.uv) @ T)
        metric, x0 = self.metric(nominal, patch, T)
        r = self.r - D @ x0
        use = ~self.check
        how = {"rounds": POLISH_ROUNDS, "stall": 0.999} if polish else {}
        for _ in range(ACTIVATIONS):
            x = x0 + bounded_fit(D[use], r[use], self.eps[use], metric, **how).x
            v = np.linalg.norm(D @ x - self.r, axis=1) / self.eps
            new = ~use & (v > INSIDE)
            if not new.any():
                break
            use = use | new
        return _Try(nominal, patch, T @ x, float(v.max()), float(np.sqrt(np.mean(v**2))),
                    self.uv[v > INSIDE])  # fmt: skip

    def bound(self, patch: Patch) -> tuple[float, int]:
        """``(reach, rank)`` of the boundary equations on this net."""
        C = _rows(design(patch, self.uv) @ tie_matrix(pole_ties(patch)))
        return reach(C, self.r, self.eps), rank(C, self.eps)


def _rows(D):
    """Dense rows for a small net, sparse ones from ``SPARSE_POLES`` on."""
    return D.tocsr() if D.shape[1] >= SPARSE_POLES else D.toarray()


def _span_width_mm(patch: Patch, axis: int, knots: np.ndarray) -> np.ndarray:
    """Width of the knot spans along ``axis`` in mm (mean control-polygon speed)."""
    P = patch.poles if axis == 0 else np.swapaxes(patch.poles, 0, 1)
    length = np.linalg.norm(np.diff(P, axis=0), axis=2).sum(axis=0).max()
    return np.diff(knots) * float(length) / max(float(knots[-1] - knots[0]), 1e-300)


def _candidates(t: _Try, limit: int):
    """Refinements of the net in one direction each: degree three first, then the spans that hold
    points outside their budget."""
    for axis in (0, 1):
        if (t.patch.p, t.patch.q)[axis] < MIN_DEGREE:
            deg = (MIN_DEGREE, 0) if axis == 0 else (0, MIN_DEGREE)
            new = [clamped(p, *deg) for p in (t.nominal, t.patch)]
        else:
            iu, iv, ku, kv = knot_cells(t.patch, t.bad)
            cells, K = (np.unique(iu), ku) if axis == 0 else (np.unique(iv), kv)
            cells = cells[_span_width_mm(t.patch, axis, K)[cells] > 2 * MIN_SPAN_MM]
            if not len(cells):
                continue
            at = 0.5 * (K[cells] + K[cells + 1])
            ins = (at, ()) if axis == 0 else ((), at)
            new = [insert_knots(p, *ins) for p in (t.nominal, t.patch)]
        if new[1].n_poles <= limit:
            yield new


def _normals(patch: Patch, uv: np.ndarray) -> np.ndarray:
    _, su, sv = patch.derivatives(uv[:, 0], uv[:, 1])
    n = np.cross(su, sv)
    size = np.linalg.norm(n, axis=1)
    ok = size > NO_NORMAL * np.linalg.norm(su, axis=1) * np.linalg.norm(sv, axis=1)
    return np.where(ok[:, None], n / np.maximum(size, 1e-300)[:, None], np.nan)


def turns_deg(nominal: Patch, patch: Patch, uv: np.ndarray) -> np.ndarray:
    """How far the angle between the normals of the reference and the new patch at ``uv`` is from
    its median (the turn of the face as a whole). Both ways: where most of a strip is turned over,
    it is the rest that stands out. Points without a tangent plane are left out."""
    c = np.einsum("ij,ij->i", _normals(nominal, uv), _normals(patch, uv))
    c = c[np.isfinite(c)]
    if not len(c):
        return np.zeros(1)
    ang = np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))
    return np.abs(ang - np.median(ang))


def _excess(turn: np.ndarray) -> float:
    """How much a face is folded: the sum of the turns beyond ``MAX_TURN_DEG``."""
    return float(np.sum(np.maximum(turn - MAX_TURN_DEG, 0.0)))


def conform(
    nominal: Patch,
    predicted: Patch,
    traces: Sequence[Trace],
    data: Data,
) -> Conformed:
    """``predicted`` corrected to follow ``traces`` (module docstring). ``nominal`` is the
    reference patch on the same net; it is refined alongside, so ``solved - nominal`` stays the
    displacement of the face."""
    if not traces:
        return Conformed(nominal, predicted, Status.WITHIN)
    prob = _Problem(predicted, traces, data)
    v0 = prob.violation()
    turn0 = turns_deg(nominal, predicted, prob.uv)
    folded = _excess(turn0)
    on_edge = prob.edge >= 0
    r0 = float(np.linalg.norm(prob.r[on_edge], axis=1).max())
    info: dict[str, Any] = {"violation_before": float(v0.max()), "gap_before_mm": r0,
                            "poles_before": predicted.n_poles,
                            "turn_before_deg": float(turn0.max()),
                            "folded_before": folded}  # fmt: skip
    if v0.max() <= INSIDE and not folded:
        info.update(violation_after=float(v0.max()), gap_after_mm=r0, poles_after=predicted.n_poles)
        return Conformed(nominal, predicted, Status.WITHIN, info)
    wanted = max(GROWTH * predicted.n_poles, POLES_FLOOR, POLES_PER_EDGE * len(traces))
    limit = min(int(wanted), POLES_CAP)
    limit = max(limit, predicted.n_poles)
    cur = prob.solve(clamped(nominal), clamped(predicted))
    if cur.worst > INSIDE:  # the prediction's own net does not suffice: say whether it could
        info["lower_bound_before"], info["rank_before"] = prob.bound(cur.patch)
    steps = 0
    while cur.worst > INSIDE and steps < MAX_STEPS:
        if cur.worst < CLOSE:
            cur = min(cur, prob.solve(cur.nominal, cur.patch, polish=True), key=lambda t: t.worst)
            if cur.worst <= INSIDE:
                break
        trials = [prob.solve(*c) for c in _candidates(cur, limit)]
        if not trials:
            break

        def gain(t: _Try, ref: _Try = cur) -> float:
            """Violation removed per added pole: the leverage of the new directions."""
            return np.log(ref.rms / max(t.rms, 1e-12)) / max(t.patch.n_poles - ref.patch.n_poles, 1)

        cur = max(trials, key=gain)
        steps += 1
    solved = cur.patch.with_poles(cur.patch.poles + cur.dx.reshape(cur.patch.poles.shape))
    turn = turns_deg(cur.nominal, solved, prob.uv)
    move = design(cur.patch, prob.uv) @ cur.dx
    gap = np.linalg.norm(move - prob.r, axis=1)
    v = gap / prob.eps
    info.update(violation_after=float(v[on_edge].max()), gap_after_mm=float(gap[on_edge].max()),
                data_violation_after=float(v[~on_edge].max(initial=0.0)), steps=steps,
                poles_after=cur.patch.n_poles,
                data_move_max_mm=float(np.linalg.norm(move[~on_edge], axis=1).max(initial=0.0)),
                turn_after_deg=float(turn.max()), folded_after=_excess(turn),
                worst_edge=int(prob.edge[on_edge][int(np.argmax(v[on_edge]))]) + 1)  # fmt: skip
    if info["data_violation_after"] > DATA_SLACK:
        return Conformed(nominal, predicted, Status.CONFLICT, info)
    if info["folded_after"] > folded:
        return Conformed(nominal, predicted, Status.FOLD, info)
    if cur.worst <= INSIDE:
        status = Status.CORRECTED
    elif cur.rms < float(np.sqrt(np.mean(v0**2))):
        info["lower_bound"], info["rank"] = prob.bound(cur.patch)
        status = Status.NET_LIMIT if info["lower_bound"] > INSIDE else Status.NOT_CONVERGED
    else:  # no better than the prediction: keep it
        return Conformed(nominal, predicted, Status.NOT_CONVERGED, info)
    return Conformed(cur.nominal, solved, status, info)


__all__ = ["Conformed", "Data", "Status", "Trace", "conform"]
