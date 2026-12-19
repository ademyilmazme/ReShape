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
  ``delta_e`` is the morphed edge displacement of the edge stage (``morph.edges``). They are
  solved *before* the data (``solve.lexlsq``: lexicographic, not a penalty). On an untrimmed
  boundary whose control row they determine this is Eq. (38) exactly; on a trimming curve it
  is the least-squares closest the face's spline space comes to the shared edge, and the
  residual is measured at check points between the collocation points. Both faces of an edge
  follow the same ``delta_e``, so their gap stays the reference gap plus these residuals.
  Next to a face kept analytic (VS3 extension), the target is the morphed boundary projected
  onto the refit, so the B-spline face meets the analytic face.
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
  cannot bend) or the offending cells split (exact knot insertion), up to a bound.
- **Tangent continuity** (Sec. 5): after all faces are solved, on every nominally G1 edge the
  cross-boundary derivative of each side is projected into the common tangent plane of the
  averaged normal (Eqs. 63-65) by a correction that keeps every boundary of the face fixed
  (Eq. 74 generalised) and changes the data fit least. Applied to *both* faces: one-sided it
  only halves the angle (report 29, P25 derivation 2). Next to a kept analytic face the
  analytic normal is the target and only the B-spline side moves.

No smoothing term: Gaun has none, the truncated SVD and the artificial samples make every
face well posed (the previous joint solve's second-difference rows biased the fit).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp

from ..geometry.bspline import (
    Patch,
    clamp_and_elevate,
    distinct_spans,
    greville,
    insert_knots,
    project_points,
)
from .solve import (
    artificial_samples,
    boundary_poles,
    design,
    lexlsq,
    lsqi,
    pole_prior,
    pole_ties,
    r_factor,
    second_differences,
    tie_matrix,
)

MIN_DEGREE = 3
MAX_SPANS = 64  # refinement bound per parameter direction
DISC = 0.5  # data stage: RMS within half the fitting budget (discrepancy principle)
G1_TOL = 0.5 * np.radians(0.5)  # tangent angle budget: half the G1 threshold of the input
G1_IN_SOLVE = False  # measured: local affine gradients mislead at curved fillets (report 29)
DEGENERATE = 1e-3  # |Su x Sv| below this share of |Su||Sv|: no tangent plane (pole, apex)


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
    w: np.ndarray | None = None  # (M, 2) across-edge direction in (u, v) (G1 boundaries)
    dtarget: np.ndarray | None = None  # (M, 3) derivative of the displacement along w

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
    data_r: np.ndarray | None = None  # R factor of the data rows (G1 correction)
    red: np.ndarray | None = None

    @property
    def morphed(self) -> Patch:
        return self.nominal.with_poles(self.nominal.poles + self.disp)


def _translated(patch: Patch, du: float, dv: float) -> Patch:
    return Patch(patch.poles, patch.weights, patch.uknots - du, patch.vknots - dv, patch.p, patch.q)


def _restore(knots: np.ndarray, shift: float, original: np.ndarray) -> np.ndarray:
    """``knots + shift`` with every value that reproduces an original knot set to it exactly."""
    out = np.asarray(knots, float) + shift
    orig = np.unique(np.asarray(original, float))
    tol = 16.0 * float(np.spacing(max(abs(shift), float(np.abs(orig).max()), 1.0)))
    j = np.clip(np.searchsorted(orig, out), 1, max(len(orig) - 1, 1))
    lo, hi = orig[j - 1], orig[np.minimum(j, len(orig) - 1)]
    near = np.where(np.abs(lo - out) <= np.abs(hi - out), lo, hi)
    return np.where(np.abs(near - out) <= tol, near, out)


def clamped(patch: Patch, degree: int = 0, degree_v: int | None = None) -> Patch:
    """Clamped representation of degree ``max(p, degree)`` in u and ``max(q, degree_v)`` in v
    (``degree`` when not given), exact. Worked in parameters translated to 0: the knot tests
    use absolute tolerances that a face far from the origin defeats (P5.2, SimJEB 192); the
    original knot values are restored exactly."""
    du, dv = float(patch.uknots[0]), float(patch.vknots[0])
    out = clamp_and_elevate(_translated(patch, du, dv), degree, degree_v)
    return Patch(out.poles, out.weights, _restore(out.uknots, du, patch.uknots),
                 _restore(out.vknots, dv, patch.vknots), out.p, out.q)  # fmt: skip


def _cells(patch: Patch, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ku = distinct_spans(patch.uknots, *patch.u_range)
    kv = distinct_spans(patch.vknots, *patch.v_range)
    iu = np.clip(np.searchsorted(ku, uv[:, 0], side="right") - 1, 0, len(ku) - 2)
    iv = np.clip(np.searchsorted(kv, uv[:, 1], side="right") - 1, 0, len(kv) - 2)
    return iu, iv, ku, kv


def n_samples(patch: Patch, probe_uv: np.ndarray, edge_spans: int) -> int:
    """Odd sample count of a boundary: 4 per crossed knot cell plus 4 per edge-curve span."""
    iu, iv, _, _ = _cells(patch, probe_uv)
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
    iu, iv, ku, kv = _cells(patch, uv_bad)
    su = np.unique(iu) if du else np.zeros(0, int)
    sv = np.unique(iv) if dv else np.zeros(0, int)
    su = su[: max(0, MAX_SPANS - (len(ku) - 1))]
    sv = sv[: max(0, MAX_SPANS - (len(kv) - 1))]
    if not len(su) and not len(sv):
        return None
    return insert_knots(patch, 0.5 * (ku[su] + ku[su + 1]), 0.5 * (kv[sv] + kv[sv + 1]))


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
    red: np.ndarray

    def score(self, fit_lim: float, bnd_lim: float) -> float:
        """Worst measured error in units of its budget (<= 1: within budget)."""
        return max(self.eq21 / fit_lim, self.bmax / bnd_lim)


def _solve(patch: Patch, uv, U, boundaries, ambient, fit_lim, bnd_lim) -> _Solve:
    """One edge-first solve of a face on a given net, with its measured errors."""
    red = pole_ties(patch)
    T = tie_matrix(red)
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
    gu = np.clip(greville(patch.uknots, patch.p), *patch.u_range)
    gv = np.clip(greville(patch.vknots, patch.q), *patch.v_range)
    g = np.array(np.meshgrid(gu, gv, indexing="ij")).reshape(2, -1).T
    prior = pole_prior(patch.evaluate(g[:, 0], g[:, 1]), red, ambient)
    G = np.zeros((0, T.shape[1]))
    dg = np.zeros((0, 3))
    gb = [b for b in bnds if b.dtarget is not None] if G1_IN_SOLVE else []
    if gb:  # tangent continuity across nominally G1 edges, as an angle within G1_TOL
        rows, tgt = [], []
        for b in gb:
            buv, bw = b.uv[b.colloc], b.w[b.colloc]
            r, cols, (_, ru, rv) = patch.design_coo(buv[:, 0], buv[:, 1], deriv=1)
            kk = (patch.p + 1) * (patch.q + 1)
            vals = np.repeat(bw[:, 0], kk) * ru + np.repeat(bw[:, 1], kk) * rv
            _, su, sv = patch.derivatives(buv[:, 0], buv[:, 1])
            scale = 1.0 / np.maximum(np.linalg.norm(su * bw[:, :1] + sv * bw[:, 1:], axis=1)
                                     * G1_TOL, 1e-300)  # residual as an angle  # fmt: skip
            m = sp.csr_array((vals, (r, cols)), shape=(len(buv), patch.n_poles)) @ T
            rows.append(sp.diags(scale) @ m)
            tgt.append(b.dtarget[b.colloc] * scale[:, None])
        G, dg = sp.vstack(rows).toarray(), np.vstack(tgt)
    x, sinfo = lsqi(A, Bv, C, d, G, dg, prior=prior, fit_sigma=DISC * fit_lim,
                    bnd_disc=bnd_lim, n_rows=len(uv_all),
                    S=second_differences(patch.nu, patch.nv) @ T, fit_lim=fit_lim,
                    n_fit=len(uv))  # fmt: skip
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
                  sinfo, int(len(art_uv)), bnds, R, red)  # fmt: skip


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
    direction refined and keeps the one whose measured error is lower (both together only if
    neither alone lowers it). Refining a direction the data do not need adds poles nothing
    determines (a cone sampled on rulings 9 mm apart: degree 3 around it made the surface
    oscillate between the rulings, 0.038 mm at a held-out node)."""
    args = (uv, U, boundaries, ambient, fit_lim_mm, bnd_lim_mm)
    cur = _solve(clamped(patch0), *args)
    history = [{"degree": [cur.patch.p, cur.patch.q], "poles": [cur.patch.nu, cur.patch.nv],
                "eq21_max_mm": cur.eq21, "boundary_residual_max_mm": cur.bmax}]  # fmt: skip
    rounds = 0
    while cur.score(fit_lim_mm, bnd_lim_mm) > 1.0 and rounds < max_rounds:
        cands = [c for c in (_refine(cur.patch, cur.bad_uv, ax) for ax in ("u", "v"))
                 if c is not None]  # fmt: skip
        fit_cap = max(fit_lim_mm, cur.eq21)  # a refinement never trades the fit out of budget
        trials = [t for t in (_solve(c, *args) for c in cands) if t.eq21 <= fit_cap]
        best = min(trials, key=lambda t: (t.score(fit_lim_mm, bnd_lim_mm), t.patch.n_poles),
                   default=None)  # fmt: skip
        if best is None or best.score(fit_lim_mm, bnd_lim_mm) >= cur.score(fit_lim_mm, bnd_lim_mm):
            both = _refine(cur.patch, cur.bad_uv, "uv")
            best = _solve(both, *args) if both is not None else None
            if best is not None and best.eq21 > fit_cap:
                best = None
            if best is None or best.score(fit_lim_mm, bnd_lim_mm) >= cur.score(fit_lim_mm,
                                                                            bnd_lim_mm):
                break  # refinement no longer lowers the measured error
        cur = best
        rounds += 1
        history.append({"degree": [cur.patch.p, cur.patch.q],
                        "poles": [cur.patch.nu, cur.patch.nv], "eq21_max_mm": cur.eq21,
                        "boundary_residual_max_mm": cur.bmax})  # fmt: skip
    info = {"face": k + 1, "degree": [cur.patch.p, cur.patch.q],
            "poles": [cur.patch.nu, cur.patch.nv], "n_training_rows": int(len(uv)),
            "n_artificial": cur.n_art, "n_boundary_points": int(sum(len(b.t) for b in cur.bnds)),
            "rounds": rounds, "eq21_max_mm": cur.eq21, "boundary_residual_max_mm": cur.bmax,
            "boundary_residual_by_edge_mm": {int(e) + 1: v for e, v in cur.bres.items()},
            "solver": cur.sinfo, "history": history}  # fmt: skip
    return FaceMorph(k, cur.patch, cur.disp, info, cur.bnds, cur.R, cur.red)


# -- tangent continuity (Gaun Sec. 5) -----------------------------------------------------------


def _frame(fm: FaceMorph, b: Boundary, sl: slice):
    """Morphed point, unit normal and across-boundary direction data at ``b.uv[sl]``."""
    patch = fm.nominal
    uv = b.uv[sl]
    P, Su, Sv = patch.derivatives(uv[:, 0], uv[:, 1], patch.poles + fm.disp)
    n = np.cross(Su, Sv)
    scale = np.linalg.norm(Su, axis=1) * np.linalg.norm(Sv, axis=1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    n[np.linalg.norm(np.cross(Su, Sv), axis=1) <= DEGENERATE * scale] = np.nan  # no normal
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
    _, su, sv = fo.nominal.derivatives(uv[:, 0], uv[:, 1], fo.nominal.poles + fo.disp)
    n = np.cross(su, sv)
    deg = np.linalg.norm(n, axis=1) <= DEGENERATE * np.linalg.norm(su, axis=1) * np.linalg.norm(
        sv, axis=1)
    n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)
    n[deg] = np.nan
    return n


def g1_correct(
    faces: Mapping[int, FaceMorph],
    kept_normal: Callable[[int, np.ndarray], np.ndarray],
    uv_on: Callable[[int, int, np.ndarray], np.ndarray | None],
    move_lim_mm: float = np.inf,
) -> tuple[dict[int, FaceMorph], dict[str, Any]]:
    """Symmetric Gaun Sec. 5 correction on every G1 boundary (module docstring). Returns the
    corrected faces and the max normal jump per edge before and after (deg).

    A correction is kept only if it moves the face by at most ``move_lim_mm`` anywhere: the
    largest pole move bounds the surface move (the basis is a non-negative partition of unity,
    so this is exact). Gaun corrects the second control row next to an isoparametric edge; on
    a trimmed face the tangent equations may be nearly inconsistent with the null space of the
    fixed boundaries, and a near-singular direction then moves the face far from its data
    (SimJEB 248 face 33: 1.3e10 mm). A rejected correction leaves the face as the edge-first
    solve made it; the normal jump stays reported."""
    targets: dict[int, list[tuple[Boundary, np.ndarray, np.ndarray]]] = {}
    before: dict[int, float] = {}
    for k, fm in faces.items():
        for b in fm.boundaries:
            if not b.g1 or b.other is None:
                continue
            sl = b.colloc
            P, n, w, Tw = _frame(fm, b, sl)
            no = kept_normal(b.other, P) if b.other_kept else _other_normal(faces, b, sl, uv_on)
            if no is None:
                continue
            ok = np.all(np.isfinite(n), axis=1) & np.all(np.isfinite(no), axis=1)
            if not ok.any():
                continue  # degenerate parametrisation along the whole edge: no tangent plane
            no = no * np.sign(np.einsum("ij,ij->i", n, no))[:, None]
            nT = no if b.other_kept else n + no
            nT /= np.maximum(np.linalg.norm(nT, axis=1, keepdims=True), 1e-300)
            before[b.edge] = max(before.get(b.edge, 0.0), float(_angle(n[ok], no[ok]).max()))
            delta = -np.einsum("ij,ij->i", Tw, nT)[:, None] * nT  # Gaun Eqs. 64-65
            targets.setdefault(k, []).append((b, w, delta, ok))
    out = dict(faces)
    rejected: dict[int, float] = {}
    for k, items in targets.items():
        fm = faces[k]
        patch, T = fm.nominal, tie_matrix(fm.red)
        keep = [design(patch, b.uv[b.colloc]) @ T for b in fm.boundaries]
        C0 = sp.vstack(keep).toarray() if keep else np.zeros((0, T.shape[1]))
        rows, d1 = [], []
        for b, w, delta, ok in items:
            uv = b.uv[b.colloc][ok]
            w, delta = w[ok], delta[ok]
            r, cols, (_, ru, rv) = patch.design_coo(uv[:, 0], uv[:, 1], deriv=1)
            kk = (patch.p + 1) * (patch.q + 1)
            vals = np.repeat(w[:, 0], kk) * ru + np.repeat(w[:, 1], kk) * rv
            rows.append(sp.csr_array((vals, (r, cols)), shape=(len(uv), patch.n_poles)) @ T)
            d1.append(delta)
        C1 = sp.vstack(rows).toarray()
        R = fm.data_r if fm.data_r is not None else np.zeros((0, T.shape[1]))
        # Gaun Eqs. 73-75: the edge control points stay, the poles next to them take the
        # tangent condition (here: every pole that is not an edge control point)
        x, _ = lexlsq([(C0, np.zeros((len(C0), 3))), (C1, np.vstack(d1))], R,
                      np.zeros((R.shape[0], 3)), cols1=boundary_poles(patch, fm.red, C0))  # fmt: skip
        move = (T @ x).reshape(fm.disp.shape)
        worst = float(np.linalg.norm(move, axis=-1).max()) if move.size else 0.0
        if not np.isfinite(worst) or worst > move_lim_mm:
            rejected[k] = worst
            continue
        out[k] = FaceMorph(k, fm.nominal, fm.disp + move,
                           {**fm.info, "g1_corrected": True, "g1_move_max_mm": worst},
                           fm.boundaries, fm.data_r, fm.red)  # fmt: skip
    after: dict[int, float] = {}
    for k, fm in out.items():
        for b in fm.boundaries:
            if not b.g1 or b.other is None or b.other_kept or b.other not in out:
                continue
            n = _frame(fm, b, b.check)[1]
            no = _other_normal(out, b, b.check, uv_on)
            if no is None:
                continue
            ok = np.all(np.isfinite(n), axis=1) & np.all(np.isfinite(no), axis=1)
            if ok.any():
                after[b.edge] = max(after.get(b.edge, 0.0), float(_angle(n[ok], no[ok]).max()))
    return out, {"edges": len(before),
                 "normal_jump_before_max_deg": max(before.values(), default=0.0),
                 "normal_jump_after_max_deg": max(after.values(), default=0.0),
                 "corrections_rejected": {int(k) + 1: v for k, v in rejected.items()},
                 "move_limit_mm": move_lim_mm}  # fmt: skip


__all__ = ["Boundary", "FaceMorph", "clamped", "g1_correct", "n_samples", "solve_face"]
