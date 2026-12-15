"""Bounds on the maximum of an error field that is only sampled.

Notation. For a predicted face ``S1(u, v)`` and the ground-truth face ``G(u, v) = phi(S0(u, v))``
(same (u, v), same trim) let

    r(u, v) = S1(u, v) - G(u, v)                      material-point error vector (smooth),
    e(u, v) = dist(S1(u, v), ground-truth surface)    projection error (one-sided).

Since ``G(u, v)`` is a point of the ground-truth surface, ``e(u, v) <= |r(u, v)|`` everywhere
(and the same holds for the reverse direction), so any upper bound of ``max |r|`` is an upper
bound of the one-sided Hausdorff distances. Lower bounds come from exact evaluations of ``e``.

Bounds implemented (all return numbers in mm):

``lipschitz_unit``      UB: sample max + covering radius (distance is 1-Lipschitz in 3D).
``lipschitz_field``     UB: max|r| at the nodes + (|r_u| h_u + |r_v| h_v)/2 with the slope of the
                        *error field* instead of 1.
``second_order``        UB: bilinear-interpolation bound  max corner |r| + (M_uu h_u^2 +
                        M_vv h_v^2)/8, with M from second differences of r times a safety factor.
``control_net``         UB (rigorous, affine fields): |r| <= max_i |P1_i - phi(P0_i)|.
``local_ascent``        LB: Nelder-Mead ascent of e from the top-k samples.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class NodeGrid:
    uv: np.ndarray  # (nu+1, nv+1, 2)
    hu: float
    hv: float


def node_grid(face, n: int) -> NodeGrid:
    us = np.linspace(face.uv_lo[0], face.uv_hi[0], n + 1)
    vs = np.linspace(face.uv_lo[1], face.uv_hi[1], n + 1)
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    return NodeGrid(np.stack([uu, vv], axis=-1), us[1] - us[0], vs[1] - vs[0])


def cell_mask(face, grid: NodeGrid, n_sub: int = 3) -> np.ndarray:
    """Cells (n, n) that touch the trimmed face: any of a few probe points inside the trim."""
    nu, nv = grid.uv.shape[0] - 1, grid.uv.shape[1] - 1
    if face.trim is None:
        return np.ones((nu, nv), bool)
    f = (np.arange(n_sub) + 0.5) / n_sub
    probes = []
    for a in np.r_[0.0, f, 1.0]:
        for b in np.r_[0.0, f, 1.0]:
            probes.append(grid.uv[:-1, :-1] + np.array([a * grid.hu, b * grid.hv]))
    pts = np.stack(probes).reshape(-1, 2)
    inside = face.trim(pts).reshape(len(probes), nu, nv).any(axis=0)
    # boundary curves can cross cells whose probes miss the trim
    for c in face.boundary:
        t = np.linspace(c.t0, c.t1, 2000)
        uvb = c.uv(t)
        iu = np.clip(((uvb[:, 0] - face.uv_lo[0]) / grid.hu).astype(int), 0, nu - 1)
        iv = np.clip(((uvb[:, 1] - face.uv_lo[1]) / grid.hv).astype(int), 0, nv - 1)
        inside[iu, iv] = True
    return inside


def error_field(pred, gt, grid: NodeGrid) -> np.ndarray:
    """r at the nodes: (nu+1, nv+1, 3)."""
    shp = grid.uv.shape[:2]
    uv = grid.uv.reshape(-1, 2)
    return (pred.eval(uv) - gt.eval(uv)).reshape(*shp, 3)


def second_order(R: np.ndarray, grid: NodeGrid, cells: np.ndarray, safety: float = 3.0) -> dict:
    """Bilinear-interpolation bound of max|r| over the cells (see module doc). Heuristic: the
    second-derivative bound ``M`` is estimated from second differences times ``safety``."""
    nrm = np.linalg.norm(R, axis=2)
    cmax = np.maximum.reduce([nrm[:-1, :-1], nrm[1:, :-1], nrm[:-1, 1:], nrm[1:, 1:]])
    hu, hv = grid.hu, grid.hv
    d2u = np.linalg.norm(R[2:] - 2 * R[1:-1] + R[:-2], axis=2) / hu**2  # (nu-1, nv+1)
    d2v = np.linalg.norm(R[:, 2:] - 2 * R[:, 1:-1] + R[:, :-2], axis=2) / hv**2
    # cell-wise M: max of the second differences touching the cell
    nu, nv = cmax.shape
    Mu = np.zeros((nu, nv))
    Mv = np.zeros((nu, nv))
    if d2u.shape[0] > 0:
        pad = np.pad(d2u, ((1, 1), (0, 0)), mode="edge")  # (nu+1, nv+1)
        Mu = np.maximum.reduce([pad[:-1, :-1], pad[1:, :-1], pad[:-1, 1:], pad[1:, 1:]])
    if d2v.shape[1] > 0:
        pad = np.pad(d2v, ((0, 0), (1, 1)), mode="edge")
        Mv = np.maximum.reduce([pad[:-1, :-1], pad[1:, :-1], pad[:-1, 1:], pad[1:, 1:]])
    corr = safety * (Mu * hu**2 + Mv * hv**2) / 8.0
    ub = np.where(cells, cmax + corr, 0.0)
    return {
        "ub": float(ub.max()),
        "max_corner": float(np.where(cells, cmax, 0.0).max()),
        "M_max": float(max(Mu[cells].max(), Mv[cells].max())) if cells.any() else 0.0,
        "correction_max": float(np.where(cells, corr, 0.0).max()),
        "safety": safety,
    }


def lipschitz_field(R: np.ndarray, grid: NodeGrid, cells: np.ndarray, safety: float = 2.0) -> dict:
    """First-order bound with the slope of the error field (estimated by differences)."""
    nrm = np.linalg.norm(R, axis=2)
    cmax = np.maximum.reduce([nrm[:-1, :-1], nrm[1:, :-1], nrm[:-1, 1:], nrm[1:, 1:]])
    su = np.linalg.norm(np.diff(R, axis=0), axis=2) / grid.hu  # (nu, nv+1)
    sv = np.linalg.norm(np.diff(R, axis=1), axis=2) / grid.hv  # (nu+1, nv)
    Su = np.maximum(su[:, :-1], su[:, 1:])
    Sv = np.maximum(sv[:-1], sv[1:])
    corr = safety * 0.5 * (Su * grid.hu + Sv * grid.hv)
    ub = np.where(cells, cmax + corr, 0.0)
    return {"ub": float(ub.max()), "slope_max": float(max(Su[cells].max(), Sv[cells].max()))}


def covering_radius(face, grid: NodeGrid, cells: np.ndarray, n_sub: int = 4) -> float:
    """Largest 3D distance from a point of a cell to the nearest cell corner (estimated on a
    ``n_sub`` sub-grid; a rigorous value needs a certified bound of |S_u|, |S_v|)."""
    nu, nv = cells.shape
    P = face.eval(grid.uv.reshape(-1, 2)).reshape(nu + 1, nv + 1, 3)
    f = np.linspace(0, 1, n_sub + 1)
    worst = 0.0
    idx = np.argwhere(cells)
    sub = np.array([[a, b] for a in f for b in f])
    for i, j in idx:
        uv = grid.uv[i, j] + sub * np.array([grid.hu, grid.hv])
        Q = face.eval(uv)
        C = np.stack([P[i, j], P[i + 1, j], P[i, j + 1], P[i + 1, j + 1]])
        d = np.linalg.norm(Q[:, None] - C[None], axis=2).min(axis=1)
        worst = max(worst, float(d.max()))
    return worst


def local_ascent(efun, face, uv_starts: np.ndarray, grid: NodeGrid, maxiter: int = 80):
    """Nelder-Mead ascent of ``efun(uv)`` (scalar) from each start, inside the box and the trim.

    Returns (best value, best uv, number of function evaluations)."""
    lo, hi = face.uv_lo, face.uv_hi
    best, best_uv, nev = -np.inf, None, 0
    scale = np.array([grid.hu, grid.hv])

    def neg(x):
        nonlocal nev
        nev += 1
        u = np.clip(x * scale + lo, lo, hi)
        if face.trim is not None and not face.trim(u[None])[0]:
            return 0.0
        return -efun(u)

    for s in uv_starts:
        x0 = (s - lo) / scale
        sim = np.array([x0, x0 + [0.3, 0.0], x0 + [0.0, 0.3]])
        r = minimize(
            neg,
            x0,
            method="Nelder-Mead",
            options={"maxiter": maxiter, "xatol": 1e-6, "fatol": 1e-14, "initial_simplex": sim},
        )
        if -r.fun > best:
            best, best_uv = -r.fun, np.clip(r.x * scale + lo, lo, hi)
    return best, best_uv, nev


def control_net_bound(res, field) -> dict:
    """Rigorous bound for affine fields: r(u, v) = sum_i R_i(u, v) c_i with the *same* basis
    functions (partition of unity, R_i >= 0), c_i = P1_i - phi(P0_i); hence max|r| <= max|c_i|."""
    if not getattr(field, "is_affine", False):
        return {"applicable": False}
    A, t = field.matrix
    per_face, worst = [], 0.0
    for fs in res.faces:
        if fs.kind != "nurbs":
            per_face.append(None)
            continue
        P0 = fs.patch0.poles.reshape(-1, 3)
        P1 = fs.poles1.reshape(-1, 3)
        c = np.linalg.norm(P1 - (P0 @ A.T + t), axis=1).max()
        per_face.append(float(c))
        worst = max(worst, float(c))
    return {"applicable": True, "ub": worst, "per_face": per_face}


# -- adaptive branch-and-bound on the signed projection error -------------------------------------


def signed_projection(pf, local_set, uv: np.ndarray) -> np.ndarray:
    """Signed exact distance from ``pf(uv)`` to the ground-truth surface (``local_set``).

    The sign is that of ``(foot - P) . n1`` with ``n1`` the normal of the predicted surface at
    ``uv``: positive when the ground truth lies on the +normal side. The signed field is smooth
    through zero crossings (the unsigned one has a kink there that inflates second differences).
    """
    P, Su, Sv = pf.deriv(uv)
    d, _, _, _, foot = local_set.distance_foot(P)
    n1 = np.cross(Su, Sv)
    n1 /= np.maximum(np.linalg.norm(n1, axis=1, keepdims=True), 1e-300)
    s = np.sign(np.einsum("ij,ij->i", foot - P, n1))
    s[s == 0] = 1.0
    return s * d


def adaptive_bound(
    pf,
    efun,
    *,
    n0: int = 12,
    depth: int = 4,
    gap_rel: float = 0.05,
    gap_abs: float = 2.0e-5,
    safety: float = 3.0,
    max_evals: int = 20000,
    target: float | None = None,
) -> dict:
    """Two-sided bound of ``max |e|`` over the trimmed face by cell refinement.

    ``efun(uv) -> signed error`` (exact projections). Cell upper bounds:

    - corners all inside the trim: ``max |corner| + safety * M (h_u^2 + h_v^2) / 8`` (bilinear
      interpolation error), ``M`` = largest second difference of ``e`` over inside node triples
      of the first grid (global per face, so heuristic: an unresolved feature finer than the first
      grid is invisible to it);
    - cells cut by the trim: ``max |inside corner| + safety * L (h_u + h_v) / 2`` with the slope
      ``L`` estimated from first differences (first order, heuristic);
    - cells with no inside corner are refined.

    A cell is refined while its bound exceeds ``LB + gap`` (``LB``: largest |e| evaluated so far).
    With ``target`` (a tolerance), cells are instead pruned once their bound is below the target
    and the search stops as soon as ``LB > target`` (verdict-driven, much cheaper).
    Everything that is evaluated is an exact projection, so ``LB`` is a true lower bound; ``UB``
    is heuristic (see above) and is *not* a proof. Returns LB, UB, number of evaluations and
    whether all cells met the gap at the depth limit.
    """
    lo, hi = pf.uv_lo, pf.uv_hi
    hu0, hv0 = (hi[0] - lo[0]) / n0, (hi[1] - lo[1]) / n0
    cache: dict[tuple[int, int, int], float] = {}
    inside_cache: dict[tuple[int, int, int], bool] = {}
    nev = 0

    def node_uv(L, iu, iv):
        s = 2.0**L
        return np.array([lo[0] + iu * hu0 / s, lo[1] + iv * hv0 / s])

    def ensure(nodes: list[tuple[int, int, int]]):
        nonlocal nev
        need = [k for k in dict.fromkeys(nodes) if k not in inside_cache]
        if not need:
            return
        uv = np.array([node_uv(*k) for k in need])
        ins = pf.trim(uv) if pf.trim is not None else np.ones(len(uv), bool)
        for k, b in zip(need, ins, strict=True):
            inside_cache[k] = bool(b)
        ev = [k for k, b in zip(need, ins, strict=True) if b]
        if ev:
            vals = efun(np.array([node_uv(*k) for k in ev]))
            nev += len(ev)
            for k, v in zip(ev, vals, strict=True):
                cache[k] = float(v)

    n = n0
    ensure([(0, i, j) for i in range(n + 1) for j in range(n + 1)])
    grid = np.full((n + 1, n + 1), np.nan)
    for (_, i, j), v in cache.items():
        grid[i, j] = v
    # global M and L from inside-only differences of the first grid
    d2u = np.abs(grid[2:] - 2 * grid[1:-1] + grid[:-2]) / hu0**2
    d2v = np.abs(grid[:, 2:] - 2 * grid[:, 1:-1] + grid[:, :-2]) / hv0**2
    d2 = np.r_[d2u.ravel(), d2v.ravel()]
    d2 = d2[np.isfinite(d2)]
    M = float(d2.max()) if d2.size else 0.0
    du = np.abs(np.diff(grid, axis=0)).ravel() / hu0
    dv = np.abs(np.diff(grid, axis=1)).ravel() / hv0
    du, dv = du[np.isfinite(du)], dv[np.isfinite(dv)]
    Lu = float(du.max()) if du.size else 0.0
    Lv = float(dv.max()) if dv.size else 0.0
    lb = max((abs(v) for v in cache.values()), default=0.0)
    cells = [(0, i, j) for i in range(n) for j in range(n)]
    cells = [c for c in cells if _cell_touches(pf, c, hu0, hv0, lo)]
    ub_done = 0.0
    converged = True
    ub0_field = 0.0
    ub0_second = 0.0
    lb0 = lb
    for level in range(depth + 1):
        nxt = []
        pending = []
        allk = []
        for L, i, j in cells:
            allk += [(L, i, j), (L, i + 1, j), (L, i, j + 1), (L, i + 1, j + 1)]
        ensure(allk)
        lb = max([lb] + [abs(v) for v in cache.values()])
        for L, i, j in cells:
            hu, hv = hu0 / 2.0**L, hv0 / 2.0**L
            keys = [(L, i, j), (L, i + 1, j), (L, i, j + 1), (L, i + 1, j + 1)]
            ins = [inside_cache[k] for k in keys]
            vals = [abs(cache[k]) for k in keys if inside_cache[k]]
            if all(ins):
                ub = max(vals) + safety * M * (hu * hu + hv * hv) / 8.0
            elif any(ins):
                ub = max(vals) + safety * (Lu * hu + Lv * hv) / 2.0
            else:
                ub = np.inf
            pending.append(((L, i, j), ub))
            if level == 0 and vals:
                ub0_field = max(ub0_field, max(vals) + safety * (Lu * hu + Lv * hv) / 2.0)
        if level == 0:
            fin = [u for _, u in pending if np.isfinite(u)]
            ub0_second = max(fin) if fin else float("inf")
        if target is not None and lb > target:
            ub_done = max(ub_done, lb)
            break
        for c, ub in pending:
            if (ub <= target) if target is not None else (ub <= lb + max(gap_rel * lb, gap_abs)):
                ub_done = max(ub_done, ub)
            elif level < depth and nev < max_evals:
                L, i, j = c
                nxt += [(L + 1, 2 * i + a, 2 * j + b) for a in (0, 1) for b in (0, 1)]
            else:
                ub_done = max(ub_done, ub if np.isfinite(ub) else lb)
                converged = False
        cells = [c for c in nxt if _cell_touches(pf, c, hu0, hv0, lo)]
        if not cells:
            break
    return {
        "lb": float(lb),
        "lb0": float(lb0),
        "ub0_field_lipschitz": float(ub0_field),
        "ub0_second_order": float(ub0_second),
        "ub": float(max(ub_done, lb)),
        "evals": nev,
        "converged": converged,
        "M": M,
        "L": max(Lu, Lv),
        "levels": depth,
    }


def _cell_touches(pf, c, hu0, hv0, lo) -> bool:
    """Cheap test whether a lattice cell may meet the trimmed face (probe points)."""
    if pf.trim is None:
        return True
    L, i, j = c
    s = 2.0**L
    hu, hv = hu0 / s, hv0 / s
    f = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    uv = np.array([[lo[0] + (i + a) * hu, lo[1] + (j + b) * hv] for a in f for b in f])
    if pf.trim(uv).any():
        return True
    for cv in pf.boundary:
        t = np.linspace(cv.t0, cv.t1, 400)
        b = cv.uv(t)
        if np.any(
            (b[:, 0] >= lo[0] + i * hu)
            & (b[:, 0] <= lo[0] + (i + 1) * hu)
            & (b[:, 1] >= lo[1] + j * hv)
            & (b[:, 1] <= lo[1] + (j + 1) * hv)
        ):
            return True
    return False


def control_net_bound_local(res, field, pred) -> dict:
    """Rigorous bound for affine fields restricted to the part of each patch that matters.

    ``r(u, v) = sum_i R_i(u, v) c_i`` with ``c_i = P1_i - phi(P0_i)`` and ``R_i >= 0``, ``sum = 1``.
    On a knot span only the ``(p+1)(q+1)`` supporting poles act, so ``max |r|`` over the span is at
    most the largest of their ``|c_i|``. Only spans that touch the trimmed face are used (the trim
    test uses probe points and boundary samples, so a sliver could in principle be missed).
    """
    if not getattr(field, "is_affine", False):
        return {"applicable": False}
    A, t = field.matrix
    worst, per_face = 0.0, []
    for k, fs in enumerate(res.faces):
        if fs.kind != "nurbs":
            per_face.append(None)
            continue
        pf = pred[k]
        pa = fs.patch0
        nu, nv = pa.poles.shape[:2]
        c = np.linalg.norm(fs.poles1 - (pa.poles @ A.T + t), axis=2)  # (nu, nv)
        ku, kv = pa.uknots, pa.vknots
        fw = 0.0
        for iu in range(pa.p, nu):
            if ku[iu + 1] - ku[iu] <= 0:
                continue
            for iv in range(pa.q, nv):
                if kv[iv + 1] - kv[iv] <= 0:
                    continue
                if _span_touches(pf, ku[iu], ku[iu + 1], kv[iv], kv[iv + 1]):
                    fw = max(fw, float(c[iu - pa.p : iu + 1, iv - pa.q : iv + 1].max()))
        per_face.append(fw)
        worst = max(worst, fw)
    return {"applicable": True, "ub": worst, "per_face": per_face}


def _span_touches(pf, u0, u1, v0, v1) -> bool:
    if pf.trim is None:
        return True
    f = np.linspace(0.0, 1.0, 7)
    uv = np.array([[u0 + a * (u1 - u0), v0 + b * (v1 - v0)] for a in f for b in f])
    if pf.trim(uv).any():
        return True
    for cv in pf.boundary:
        b = cv.uv(np.linspace(cv.t0, cv.t1, 600))
        if np.any((b[:, 0] >= u0) & (b[:, 0] <= u1) & (b[:, 1] >= v0) & (b[:, 1] <= v1)):
            return True
    return False
