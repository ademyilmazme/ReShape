"""Face stage of the Mode 3 morph: Gaun et al. 2014, Sec. 3 (Eqs. 26-38), Sec. 4, Sec. 5.

Per face, the unknowns are the displacements of the face's own control points: same degree,
knots and weights (Eq. 26). The FE displacements are attached to the foot points at fixed
(u, v) (Eqs. 27-28) and fitted by linear least squares, decoupled in x, y, z (Eq. 31). Gaun
first fixes the boundary control rows from the morphed edge curves and solves the inner
control points with them on the right-hand side (Eqs. 32-38), so two faces sharing an edge
share its curve exactly (G0 by construction). Here:

- **Shared boundaries, exact where the representation allows.** Every edge of the face (a
  trimming curve in general, an isoparametric boundary as a special case) contributes the
  equations ``D_f(c_f(t_j)) = delta_e(t_j)`` at collocation points along its pcurve, where
  ``delta_e`` is the displacement of the edge in the shared skeleton (``morph.network``). They are
  solved *before* the data (``solve.lexlsq``: lexicographic, not a penalty). On an untrimmed
  boundary whose control row they determine this is Eq. (38) exactly; on a trimming curve it
  is the least-squares closest the face's spline space comes to the shared edge, and the
  residual is measured at check points between the collocation points. Both faces of an edge
  follow the same ``delta_e``, so their gap stays the reference gap plus these residuals.
  Next to a face kept analytic (VS3 extension) the skeleton lies on the refit, so the B-spline
  face meets the analytic face.
- **Close poles move together** (``_short_legs``). Two poles 0.05 mm apart that take up 0.004 mm of
  a boundary residual between them turn the surface beside their edge by 5 degrees. What a net
  cannot follow is therefore spread over about a millimetre.
- **Collocation density.** Gaun uses "twice as many equations as unknowns" along a boundary
  (Sec. 5). A trimming curve crosses knot cells in no fixed pattern, so the count follows the
  cells it crosses: 4 points per crossed cell plus 4 per edge-curve span (at least 16), with a
  check point between each pair.
- **Artificial samples** (Sec. 4): one per knot cell without a training node, interpolated in
  (u, v) from the face's nodes or, outside their hull, from the local affine field of the
  nearest training nodes in 3D (``solve.artificial_samples``). They keep trimmed-away and
  empty cells well defined; they are reported and carry no accuracy claim.
- **Refinement only on measured error.** The original degree and knots are kept (a native
  B-spline face of SimJEB keeps its net). After each solve the true distance of the displaced
  foot points to the morphed patch (Eq. 21) and the boundary residual at the check points
  are measured. Only where they exceed the budget (fitting: surface share of the target;
  boundary: half the edge share) is the degree raised to 3 (a converted plane is bilinear and
  cannot bend) or the offending cells split (exact knot insertion), up to a bound. A wave needs
  several steps before its error drops at all: a step that does not help is followed by another
  (up to ``PATIENCE`` in a row), and the best net on the way is kept. A finer net starts from the
  solution it refines, which it represents exactly: started from the field each time, it could
  come out worse (0.067 mm on 5 x 11 poles, 0.32 mm on 5 x 17).
- **The first refinement is chosen on the field** (``net_for_field``): how well a net represents
  the field of the nodes is seen without a solve, and in which direction it lacks poles too. A
  face of 60 x 40 mm in a wave of 3 mm went from 4 to 35 poles along the wave in six rounds of
  solves, kept 4 across it and stayed 0.4 mm off.
- **Tangent continuity** (Sec. 5): after all faces are solved, on every nominally G1 edge the
  cross-boundary derivative of each side is projected into the common tangent plane of the
  averaged normal (Eqs. 63-65) by a correction that keeps every boundary of the face fixed
  (Eq. 74 generalised) and changes the data fit least. Applied to *both* faces: one-sided it
  only halves the angle (report 29, P25 derivation 2). Next to a kept analytic face the
  analytic normal is the target and only the B-spline side moves. Several sweeps over all faces
  follow the kinks as far as they still fall; no face moves by more than the fitting budget.

The displacement itself is not smoothed (rows of its second differences biased the fit of an
earlier joint solve): only what a face adds to the field of the nodes is (``solve.lsqi``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp

from ..geometry.bspline import (
    Patch,
    greville,
    insert_knots,
    project_points,
)
from ..geometry.nets import PoleTies, clamped, first_differences, knot_cells
from .large import LARGE, damped_lsq
from .solve import (
    POLE_TIE_MM,
    artificial_samples,
    boundary_poles,
    design,
    lexlsq,
    lsqi,
    pole_prior,
    pole_ties,
    second_differences,
)

MIN_DEGREE = 3
MAX_SPANS = 64  # refinement bound per parameter direction
PATIENCE = 3  # refinement steps in a row that may leave the error where it was
FIELD_ROUNDS = 8  # refinements tried on the field: 256 spans
FIELD_SHARE = 0.5  # of the fitting budget: how closely a net has to represent the field
NEARLY = 1.25  # an error this many times the least one is as good, a gain below it none
TANGENT_WEIGHT = 1e3  # of the tangent condition against the data on a large net ...
TANGENT_RCOND = 1e-5  # ... and the cut of that solve
KINK_RAD = 0.005  # in a correction whose moves have to be limited, a kink of this size weighs as
MISFIT_SHARE = 0.25  # ... much as a misfit of the data of this share of the limit
DAMPING = np.geomspace(1e-5, 10.0, 25)  # shares of the largest singular value tried for it
SWEEPS = 6  # over all faces: each side goes half of the way it still sees
GAIN = 0.9  # a sweep has to bring the sum of the kinks below this share of the last one's
SMOOTH_DEG = 0.05  # nothing left to do
DISC = 0.5  # data stage: RMS within half the fitting budget (discrepancy principle)
TURN_RAD = 0.01  # a correction that turns a leg of the net by this costs as much as a misfit, ...
SHORT_MM = 0.5  # ... on legs shorter than this


@dataclass(frozen=True, slots=True, eq=False)
class Boundary:
    """One pcurve of an edge on a face, the displacement the face must take along it, and
    its check points (odd samples, between the collocation points)."""

    edge: int
    t: np.ndarray  # (M,) edge parameters, M odd
    uv: np.ndarray  # (M, 2) on this face
    target: np.ndarray  # (M, 3) displacement of the face at these points
    g1: bool = False
    other: int | None = None  # face across the edge (None: seam, degenerate or free edge)
    other_kept: bool = False

    @property
    def colloc(self) -> slice:
        return slice(0, None, 2)

    @property
    def check(self) -> slice:
        return slice(1, None, 2)


@dataclass(frozen=True, slots=True, eq=False)
class FaceMorph:
    face: int
    nominal: Patch  # the face's patch (refined only where measured error required it)
    disp: np.ndarray  # (nu, nv, 3)
    info: dict[str, Any] = field(default_factory=dict)
    boundaries: tuple[Boundary, ...] = ()
    data_r: Any = None  # R factor of the data rows, or the sparse rows of a large net (G1)
    ties: PoleTies | None = None

    @property
    def morphed(self) -> Patch:
        return self.nominal.with_poles(self.nominal.poles + self.disp)


def n_samples(patch: Patch, probe_uv: np.ndarray, edge_spans: int) -> int:
    """Odd sample count of a boundary: 4 per crossed knot cell plus 4 per edge-curve span."""
    iu, iv, _, _ = knot_cells(patch, probe_uv)
    cells = len({(int(a), int(b)) for a, b in zip(iu, iv, strict=True)})
    n = int(np.clip(4 * cells + 4 * edge_spans, 16, 1024))
    return 2 * n + 1


def _refine(patch: Patch, uv_bad: np.ndarray, axis: str) -> Patch | None:
    """One refinement step along ``axis`` ("u", "v" or "uv"): degree 3 first in a direction
    below it, else split that direction's spans holding ``uv_bad`` (exact)."""
    du, dv = "u" in axis, "v" in axis
    if (du and patch.p < MIN_DEGREE) or (dv and patch.q < MIN_DEGREE):
        return clamped(patch, MIN_DEGREE if du else 0, MIN_DEGREE if dv else 0)
    if not len(uv_bad):
        return None
    iu, iv, ku, kv = knot_cells(patch, uv_bad)
    su = np.unique(iu) if du else np.zeros(0, int)
    sv = np.unique(iv) if dv else np.zeros(0, int)
    su = su[: max(0, MAX_SPANS - (len(ku) - 1))]
    sv = sv[: max(0, MAX_SPANS - (len(kv) - 1))]
    if not len(su) and not len(sv):
        return None
    return insert_knots(patch, 0.5 * (ku[su] + ku[su + 1]), 0.5 * (kv[sv] + kv[sv + 1]))


def _split(patch: Patch, uv_bad: np.ndarray, c: int) -> np.ndarray:
    """The middles of the spans of direction ``c`` that hold ``uv_bad``."""
    cells = knot_cells(patch, uv_bad)
    i, knots = np.unique(cells[c]), cells[2 + c]
    i = i[: max(0, MAX_SPANS - (len(knots) - 1))]
    return 0.5 * (knots[i] + knots[i + 1])


def net_for_field(
    patch: Patch, uv: np.ndarray, ambient: Callable[[np.ndarray], np.ndarray], lim_mm: float
) -> Patch:
    """``patch`` on the coarsest net found that represents the field of the nodes at ``uv`` to
    ``lim_mm``, or ``patch`` itself where no net with fewer poles than points comes much closer.
    Both directions are refined together, because the error of a wave does not drop before both
    resolve it; once it has dropped, the steps of a direction that did not matter are undone."""
    want = ambient(patch.evaluate(uv[:, 0], uv[:, 1]))
    steps: tuple[list[np.ndarray], list[np.ndarray]] = ([], [])  # the first raises the degree

    def net() -> Patch:
        out = clamped(patch, *(MIN_DEGREE if s else 0 for s in steps))
        return insert_knots(out, *(np.concatenate([[], *s]) for s in steps))

    def miss(n: Patch) -> np.ndarray:
        ties = pole_ties(n)
        x = ties.matrix @ field_moves(n, ties, ambient)
        return np.linalg.norm(design(n, uv) @ x - want, axis=1)

    cur = best = patch
    err = low = miss(patch)
    for _ in range(FIELD_ROUNDS):
        if err.max() <= lim_mm:
            break
        bad = uv[err > lim_mm]
        for c, s in enumerate(steps):
            raised = s or (cur.p, cur.q)[c] >= MIN_DEGREE
            s.append(_split(cur, bad, c) if raised else np.zeros(0))
        cur = net()
        if cur.n_poles > len(uv):
            break
        err = miss(cur)
        if err.max() >= low.max() / NEARLY:
            continue
        for s in steps:
            while s:
                last = s.pop()
                less = net()
                e = miss(less)
                if e.max() > max(lim_mm, NEARLY * err.max()):
                    s.append(last)
                    break
                cur, err = less, e
        best, low = cur, err
    return best


def _short_legs(patch: Patch, sigma_mm: float) -> sp.csr_array:
    """Rows for the turns of the short legs of the net, in units of a misfit of ``sigma_mm``. The
    boundaries and the data are met within a budget, and what a net cannot follow is shared out
    between its poles. A difference of 0.004 mm between two of them 0.05 mm apart is a kink of 5
    degrees along the whole edge beside them: here they have to move together."""
    F = first_differences(patch.nu, patch.nv)
    leg = np.linalg.norm(F @ patch.poles.reshape(-1, 3), axis=1)
    use = (leg > POLE_TIE_MM) & (leg < SHORT_MM)
    w = sigma_mm / TURN_RAD * np.sqrt(1.0 / leg[use] ** 2 - 1.0 / SHORT_MM**2)
    return sp.csr_array(F.tocsr()[np.flatnonzero(use)].multiply(w[:, None]))


@dataclass(frozen=True, slots=True, eq=False)
class _Solve:
    patch: Patch
    disp: np.ndarray
    eq21: float
    bmax: float
    bres: dict[int, float]
    bad_uv: np.ndarray
    sinfo: dict[str, Any]
    n_art: int
    bnds: tuple[Boundary, ...]
    R: np.ndarray
    ties: PoleTies

    def score(self, fit_lim: float, bnd_lim: float) -> float:
        """Worst measured error in units of its budget (<= 1: within budget)."""
        return max(self.eq21 / fit_lim, self.bmax / bnd_lim)


def field_moves(patch: Patch, ties: PoleTies, ambient) -> np.ndarray | None:
    """What the field of the training nodes does to the unknown poles (``solve.pole_prior``)."""
    gu = np.clip(greville(patch.uknots, patch.p), *patch.u_range)
    gv = np.clip(greville(patch.vknots, patch.q), *patch.v_range)
    g = np.array(np.meshgrid(gu, gv, indexing="ij")).reshape(2, -1).T
    return pole_prior(patch.evaluate(g[:, 0], g[:, 1]), design(patch, g), ambient, ties)


def moved_by_field(patch: Patch, ambient) -> Patch | None:
    """``patch`` moved by the field alone: no data fitted, so nothing swings between them."""
    ties = pole_ties(patch)
    x = field_moves(patch, ties, ambient)
    if x is None:
        return None
    return patch.with_poles(patch.poles + (ties.matrix @ x).reshape(patch.poles.shape))


def _refined(s: _Solve, axis: str) -> tuple[Patch, np.ndarray] | None:
    """The next net after ``s`` along ``axis``, and the displacement of ``s`` on it (exact)."""
    net = _refine(s.patch, s.bad_uv, axis)
    if net is None:
        return None
    moved = _refine(s.patch.with_poles(s.patch.poles + s.disp), s.bad_uv, axis)
    return net, moved.poles - net.poles


def _solve(patch: Patch, uv, U, boundaries, ambient, fit_lim, bnd_lim, start=None) -> _Solve:
    """One edge-first solve of a face on a given net, with its measured errors. The solution is a
    smooth correction of ``start`` (a displacement of the poles) or, without one, of what the field
    of the nodes does to them."""
    ties = pole_ties(patch)
    T = ties.matrix
    bnds = tuple(boundaries(patch))
    art_uv, art_U = artificial_samples(patch, uv, U, ambient)
    uv_all = np.vstack([uv, art_uv]) if len(art_uv) else uv
    A = design(patch, uv_all) @ T if len(uv_all) else sp.csr_array((0, T.shape[1]))
    Bv = np.vstack([U, art_U]) if len(art_uv) else U
    if bnds:
        C = sp.vstack([design(patch, b.uv[b.colloc]) @ T for b in bnds]).toarray()
        d = np.vstack([b.target[b.colloc] for b in bnds])
    else:
        C, d = np.zeros((0, T.shape[1])), np.zeros((0, 3))
    prior = (field_moves(patch, ties, ambient) if start is None
             else ties.reduce(start.reshape(-1, 3)))  # fmt: skip
    smooth = [second_differences(patch.nu, patch.nv), _short_legs(patch, DISC * fit_lim)]
    x, sinfo = lsqi(A, Bv, C, d, prior=prior, fit_sigma=DISC * fit_lim,
                    bnd_disc=bnd_lim, n_rows=len(uv_all), S=sp.vstack(smooth, format="csr") @ T,
                    fit_lim=fit_lim, n_fit=len(uv))  # fmt: skip
    R = sinfo.pop("R")
    disp = (T @ x).reshape(patch.poles.shape)
    flat = disp.reshape(-1, 3)
    bres: dict[int, float] = {}
    bad = [np.zeros((0, 2))]
    for b in bnds:
        r = np.linalg.norm(design(patch, b.uv[b.check]) @ flat - b.target[b.check], axis=1)
        if len(r):
            bres[b.edge] = max(bres.get(b.edge, 0.0), float(r.max()))
            bad.append(b.uv[b.check][r > bnd_lim])
    eq21 = 0.0
    if len(uv):
        _, dist = project_points(patch, patch.evaluate(uv[:, 0], uv[:, 1]) + U, uv,
                                 poles=patch.poles + disp)  # fmt: skip
        eq21 = float(dist.max())
        bad.append(uv[dist > fit_lim])
    return _Solve(patch, disp, eq21, max(bres.values(), default=0.0), bres, np.vstack(bad),
                  sinfo, int(len(art_uv)), bnds, R, ties)  # fmt: skip


def solve_face(
    k: int,
    patch0: Patch,
    uv: np.ndarray,
    U: np.ndarray,
    boundaries: Callable[[Patch], Sequence[Boundary]],
    ambient: Callable[[np.ndarray], np.ndarray] | None,
    fit_lim_mm: float,
    bnd_lim_mm: float,
    max_rounds: int,
) -> FaceMorph:
    """Boundaries first, data second (module docstring). Refinement only on measured error,
    one direction at a time: each round solves with the u direction refined and with the v
    direction refined and goes on from the one whose measured error is lower (both together only
    if neither alone lowers it). Refining a direction the data do not need adds poles nothing
    determines (a cone sampled on rulings 9 mm apart: degree 3 around it made the surface
    oscillate between the rulings, 0.038 mm at a held-out node)."""
    args = (uv, U, boundaries, ambient, fit_lim_mm, bnd_lim_mm)

    def score(t: _Solve) -> float:
        return t.score(fit_lim_mm, bnd_lim_mm)

    def helps(t: _Solve) -> bool:  # and does not trade the fit out of budget
        return score(t) < score(best) and t.eq21 <= max(fit_lim_mm, best.eq21)

    def entry(t: _Solve) -> dict[str, Any]:
        return {"degree": [t.patch.p, t.patch.q], "poles": [t.patch.nu, t.patch.nv],
                "eq21_max_mm": t.eq21, "boundary_residual_max_mm": t.bmax}  # fmt: skip

    cur = best = _solve(clamped(patch0), *args)
    history = [entry(cur)]
    used = idle = 0  # rounds up to the best net, rounds since
    if score(best) > 1.0 and ambient is not None and max_rounds > 0:
        points = np.vstack([uv, *(b.uv for b in best.bnds)])
        net = net_for_field(best.patch, points, ambient, FIELD_SHARE * fit_lim_mm)
        if net is not best.patch:
            t = _solve(net, *args)
            history.append(entry(t))
            if helps(t):
                cur = best = t
                used = 1
    while score(best) > 1.0 and used + idle < max_rounds and idle < PATIENCE:
        nets = [_refined(cur, axis) for axis in ("u", "v")]
        trials = [_solve(n[0], *args, start=n[1]) for n in nets if n is not None]
        if not any(helps(t) for t in trials):
            both = _refined(cur, "uv")
            trials += [] if both is None else [_solve(both[0], *args, start=both[1])]
        if not trials:
            break
        better = [t for t in trials if helps(t)]
        cur = min(better or trials, key=lambda t: (score(t), t.patch.n_poles))
        history.append(entry(cur))
        idle += 1
        if better:
            best, used, idle = cur, used + idle, 0
    info = {"face": k + 1, "degree": [best.patch.p, best.patch.q],
            "poles": [best.patch.nu, best.patch.nv], "n_training_rows": int(len(uv)),
            "n_artificial": best.n_art, "n_boundary_points": int(sum(len(b.t) for b in best.bnds)),
            "rounds": used, "eq21_max_mm": best.eq21, "boundary_residual_max_mm": best.bmax,
            "boundary_residual_by_edge_mm": {int(e) + 1: v for e, v in best.bres.items()},
            "solver": best.sinfo, "history": history}  # fmt: skip
    return FaceMorph(k, best.patch, best.disp, info, best.bnds, best.R, best.ties)


# -- tangent continuity (Gaun Sec. 5) -----------------------------------------------------------


def _frame(fm: FaceMorph, b: Boundary, sl: slice):
    """Morphed point, unit normal and across-boundary direction data at ``b.uv[sl]``."""
    uv = b.uv[sl]
    P, Su, Sv = fm.morphed.derivatives(uv[:, 0], uv[:, 1])
    n = fm.morphed.tangent_normals(uv[:, 0], uv[:, 1])
    duv = np.gradient(b.uv, axis=0)[sl]  # pcurve tangent in (u, v)
    w = np.c_[-duv[:, 1], duv[:, 0]]
    w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-300)
    Tw = Su * w[:, :1] + Sv * w[:, 1:]
    return P, n, w, Tw


def _angle(n0: np.ndarray, n1: np.ndarray) -> np.ndarray:
    s = np.linalg.norm(np.cross(n0, n1), axis=1)
    return np.degrees(np.arctan2(s, np.abs(np.einsum("ij,ij->i", n0, n1))))


def _other_normal(faces, b: Boundary, sl: slice, uv_on) -> np.ndarray | None:
    """Unit normal of the morphed face across ``b`` at the same edge parameters."""
    fo = faces.get(b.other)
    if fo is None:
        return None
    uv = uv_on(b.other, b.edge, b.t[sl])
    if uv is None:
        return None
    return fo.morphed.tangent_normals(uv[:, 0], uv[:, 1])


def g1_correct(
    faces: Mapping[int, FaceMorph],
    kept_normal: Callable[[int, np.ndarray], np.ndarray],
    uv_on: Callable[[int, int, np.ndarray], np.ndarray | None],
    move_lim_mm: float = np.inf,
) -> tuple[dict[int, FaceMorph], dict[str, Any]]:
    """Symmetric Gaun Sec. 5 correction on every G1 boundary (module docstring). Returns the
    corrected faces and what was done, with the largest angle before and after (deg).

    A correction moves the face by at most ``move_lim_mm`` anywhere: the largest pole move bounds
    the surface move (the basis is a non-negative partition of unity, so this is exact). Gaun
    corrects the second control row next to an isoparametric edge; on a trimmed face the tangent
    equations may be nearly inconsistent with the null space of the fixed boundaries, and a
    near-singular direction then moves the face far from its data (SimJEB 248 face 33:
    1.3e10 mm). Such a correction is solved again with its moves damped, no more than the limit
    asks for (``_Tangents._limited``): what is well determined is corrected and the rest of the
    jump stays, and is reported. Left out as a whole, it cost edges of 64 mm kinks of 14 deg."""
    systems: dict[int, _Tangents] = {}
    out = dict(faces)
    last: dict[int, float] = {}
    before = after = 0.0
    sweeps = 0
    while True:
        jump: dict[int, float] = {}
        targets: dict[int, list[tuple[Any, ...]]] = {}
        for k, fm in out.items():
            for b in fm.boundaries:
                got = _across(out, fm, b, b.colloc, kept_normal, uv_on)
                if got is None:
                    continue
                n, no, w, Tw, ok = got
                nT = no if b.other_kept else n + no
                nT /= np.maximum(np.linalg.norm(nT, axis=1, keepdims=True), 1e-300)
                kink, most = _kink(n[ok], no[ok])
                jump[b.edge] = max(jump.get(b.edge, 0.0), kink)
                before = before if sweeps else max(before, most)
                delta = -np.einsum("ij,ij->i", Tw, nT)[:, None] * nT  # Gaun Eqs. 64-65
                size = np.maximum(np.linalg.norm(Tw, axis=1), 1e-300)
                targets.setdefault(k, []).append(
                    (b.edge, b.uv[b.colloc][ok], w[ok], delta[ok], size[ok]))
        active = {e for e, v in jump.items() if SMOOTH_DEG < v < GAIN * last.get(e, np.inf)}
        if not active or sweeps == SWEEPS:
            break
        sweeps, last = sweeps + 1, jump
        new = {}
        for k, items in targets.items():
            if any(e in active for e, *_ in items):
                if k not in systems:
                    systems[k] = _Tangents(faces[k], items, move_lim_mm)
                new[k] = systems[k].corrected(np.vstack([d for *_, d, _ in items]))
        out.update(new)
    for fm in out.values():
        for b in fm.boundaries:
            got = _across(out, fm, b, b.check, kept_normal, uv_on)
            if got is not None:
                n, no, *_, ok = got
                after = max(after, _kink(n[ok], no[ok])[1])
    return out, {"edges": len(jump), "sweeps": sweeps,
                 "normal_jump_before_max_deg": before, "normal_jump_after_max_deg": after,
                 "corrections_limited": {int(k) + 1: v.wanted for k, v in systems.items()
                                         if v.wanted > move_lim_mm},
                 "move_limit_mm": move_lim_mm}  # fmt: skip


class _Tangents:
    """The tangent condition of one face: unknown is the whole move of its poles since the solve,
    so that every sweep keeps to the limit and to the data."""

    def __init__(self, fm: FaceMorph, items, limit_mm: float) -> None:
        self.fm, self.limit = fm, limit_mm
        patch, self.T = fm.nominal, fm.ties.matrix
        keep = [design(patch, b.uv[b.colloc]) @ self.T for b in fm.boundaries]
        self.C0 = sp.vstack(keep).toarray() if keep else np.zeros((0, self.T.shape[1]))
        rows = []
        for _, uv, w, *_ in items:
            r, cols, (_, ru, rv) = patch.design_coo(uv[:, 0], uv[:, 1], deriv=1)
            kk = (patch.p + 1) * (patch.q + 1)
            vals = np.repeat(w[:, 0], kk) * ru + np.repeat(w[:, 1], kk) * rv
            rows.append(sp.csr_array((vals, (r, cols)), shape=(len(uv), patch.n_poles)) @ self.T)
        self.C1 = sp.vstack(rows, format="csr")
        self.size = np.concatenate([z for *_, z in items])
        self.R = fm.data_r if fm.data_r is not None else np.zeros((0, self.T.shape[1]))
        # Gaun Eqs. 73-75: the edge control points stay, the poles next to them take the
        # tangent condition (here: every pole that is not an edge control point)
        self.fixed = boundary_poles(patch, fm.ties, self.C0)
        self.x = np.zeros((self.T.shape[1], 3))
        self.wanted = 0.0  # largest move without the limit
        self._held = None

    def corrected(self, missing: np.ndarray) -> FaceMorph:
        """The face with its tangent condition met: ``missing`` is what the across-boundary
        derivatives lack at present."""
        d1 = missing + self.C1 @ self.x
        x = self._free(d1) if self._held is None else None
        if x is not None:
            worst = float(np.linalg.norm(self.T @ x, axis=1).max())
            self.wanted = max(self.wanted, worst if np.isfinite(worst) else np.inf)
        if x is None or not worst <= self.limit:
            x = self._limited(d1)
        self.x, fm = x, self.fm
        move = self.T @ x
        return FaceMorph(fm.face, fm.nominal, fm.disp + move.reshape(fm.disp.shape),
                         {**fm.info, "g1_corrected": True,
                          "g1_move_max_mm": float(np.linalg.norm(move, axis=1).max())},
                         fm.boundaries, fm.data_r, fm.ties)  # fmt: skip

    def _free(self, d1: np.ndarray) -> np.ndarray:
        """Boundaries first, the tangent condition second, the data last."""
        C0, C1, R, fixed = self.C0, self.C1, self.R, self.fixed
        none = np.zeros((R.shape[0], 3))
        if C0.shape[1] < LARGE:
            return lexlsq([(C0, np.zeros((len(C0), 3))), (C1.toarray(), d1)], R, none,
                          cols1=fixed)[0]  # fmt: skip
        x = np.zeros((C0.shape[1], 3))
        x[~fixed] = damped_lsq([(TANGENT_WEIGHT * C1[:, ~fixed], TANGENT_WEIGHT * d1),
                                (sp.csr_array(R)[:, ~fixed], none)], TANGENT_RCOND)  # fmt: skip
        return x

    def _limited(self, d1: np.ndarray) -> np.ndarray:
        """The tangent rows as angles beside the data and the moves themselves, damped by the
        least factor of ``DAMPING`` that keeps every pole within the limit: a direction that needs
        a large move for a small gain is given up first."""
        free = ~self.fixed
        a, b = 1.0 / (KINK_RAD * self.size), 1.0 / (MISFIT_SHARE * self.limit)
        rhs = a[:, None] * d1
        if self._held is None:
            top = sp.csr_array(self.C1[:, free].multiply(a[:, None]))
            low = b * sp.csr_array(self.R)[:, free]
            if free.sum() < LARGE:
                u, s, vt = np.linalg.svd(sp.vstack([top, low]).toarray(), full_matrices=False)
                self._held = (u[: len(rhs)].T, s, vt.T)
            else:
                self._held = [(top, None), (low, np.zeros((low.shape[0], 3)))]
        x = np.zeros_like(self.x)
        for damp in DAMPING:
            if isinstance(self._held, tuple):
                ut, s, v = self._held
                x[free] = v @ ((s / (s**2 + (damp * s[0]) ** 2))[:, None] * (ut @ rhs))
            else:
                x[free] = damped_lsq([(self._held[0][0], rhs), self._held[1]], damp)
            if np.linalg.norm(self.T @ x, axis=1).max() <= self.limit:
                return x
        return self.x


def _kink(n: np.ndarray, no: np.ndarray) -> tuple[float, float]:
    """Root mean square and largest angle (deg) along an edge. The first tells what a sweep has
    gained: at the ends of an edge the others that meet there decide the tangent planes."""
    a = _angle(n, no)
    return float(np.sqrt((a**2).mean())), float(a.max())


def _across(faces, fm: FaceMorph, b: Boundary, sl: slice, kept_normal, uv_on):
    """At a G1 boundary: the normal of the face, that of the face beyond it (turned to the same
    side), the direction across the boundary and the derivative that way, and where both normals
    exist; ``None`` where there is nothing to join (also a parametrisation that is degenerate
    along the whole edge: no tangent plane)."""
    if not b.g1 or b.other is None:
        return None
    P, n, w, Tw = _frame(fm, b, sl)
    no = kept_normal(b.other, P) if b.other_kept else _other_normal(faces, b, sl, uv_on)
    if no is None:
        return None
    ok = np.all(np.isfinite(n), axis=1) & np.all(np.isfinite(no), axis=1)
    if not ok.any():
        return None
    return n, no * np.sign(np.einsum("ij,ij->i", n, no))[:, None], w, Tw, ok


__all__ = ["Boundary", "FaceMorph", "clamped", "g1_correct", "n_samples", "solve_face"]
