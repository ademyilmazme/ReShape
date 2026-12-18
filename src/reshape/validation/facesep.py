"""S4 within one face: exact injectivity by tangent cones and hull separation (1.2).

The relative S4 check leaves a face undecided when its sampled fold tests fail (normals turning
between samples, far samples closer than the cover radius). This module decides such a face on
the **result geometry itself**, without samples:

- **local injectivity** (tangent cones). For a rational Bezier patch ``S = X / w``,
  ``S_u = (X_u w - X w_u) / w^2``: its direction lies in the cone spanned by the Bernstein
  coefficients of the polynomial ``A_u = X_u w - X w_u`` (products of Bernstein polynomials,
  exact), and likewise for ``S_v``. On a parameter rectangle ``R``, if the cones ``K_u``, ``K_v``
  are pointed (every coefficient in an open half-space) and ``K_u`` meets neither ``K_v`` nor
  ``-K_v`` (here: circular cones about the mean direction with ``theta_u + theta_v < phi <
  pi - theta_u - theta_v``, ``phi`` the angle between their axes), then ``S`` is one-to-one on
  ``R``: for ``p != q`` the path from ``p`` along ``u`` then along ``v`` gives
  ``S(q) - S(p) = x + y`` with ``x`` in ``+-K_u``, ``y`` in ``+-K_v``, not both zero, so
  ``x + y != 0``. The test is made on every cell of a uniform grid of the face's Bezier patches
  and on every pair of touching cells (edge neighbours: their union; corner neighbours: the 2 x 2
  block around the shared corner; across a closed seam as well). The grid is refined (all patches
  halved in u and v) until every test passes, up to ``MAX_FACE_CELLS`` cells.
- **non-touching cells** must be apart: control-point hulls separated by ``clear_margin`` (boxes
  or the centroid axis, as in ``hullsep``), else the cone test on the block of cells between
  them (within ``WINDOW`` cells), else exact Bezier subdivision of the pair (``hullsep._refine``).

A face is ``clear`` (basis ``exact_cones``) when every cell, touching pair and non-touching pair
is decided; then no two distinct points of the face coincide and no two regions of it that are
not neighbours come closer than ``clear_margin``. Cells outside the trimmed domain are dropped
(the trim filter of ``hullsep``); the cones of a 2 x 2 block include all four cells, inside the
domain or not (the path may leave the face, never the surface). Everything else stays
``undecided``. Degenerate parametrisations (poles) never pass the cone test.
"""

from __future__ import annotations

import math
import time
from math import comb

import numpy as np
from scipy.spatial import cKDTree

from ..core.errors import KernelError
from ..kernel import ShapeHandle
from ..kernel.bezier import FacePatches, face_patches
from .hullsep import (
    CLEAR,
    UNDECIDED,
    _Cells,
    _children,
    _inside,
    _refine,
    _segments_hit,
    _separated,
)

MAX_FACE_CELLS = 65_536  # cells of the uniform grid of one face (all levels)
MAX_FACE_PAIRS = 2_000_000  # near cell pairs of one face (16 bytes each, and their boxes)
WINDOW = 3  # non-touching cells this close in the grid: cone test of the block between them
# R7: deterministic work budgets (grid cells of every level plus the subdivision work of
# ``hullsep._refine``) decide; the wall clock is a backstop only (1.2: 8 s per face, 40 s per
# check, and a level was skipped when its predicted time passed the face's deadline)
FACE_WORK = 2_000_000  # per face
FACE_STAGE_WORK = 8_000_000  # all faces of one check
FACE_S = 60.0  # wall-clock guard per face
FACE_BUDGET_S = 240.0  # wall-clock guard of the stage
PAIR_CHUNK = 20_000
ANGLE_EPS = 1e-9  # radians, floating-point margin of the cone conditions
WRAP_REL = 1e-9  # closed seam: boundary control points equal to this fraction of the face size


# -- tangent cones -----------------------------------------------------------------------------


def _product(F: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Bernstein coefficients of the product of ``F`` ``(N, m+1, n+1, ...)`` and the scalar
    ``G`` ``(N, p+1, q+1)`` (tensor-product polynomials of degree (m, n) and (p, q))."""
    m, n = F.shape[1] - 1, F.shape[2] - 1
    p, q = G.shape[1] - 1, G.shape[2] - 1
    bu = np.array([comb(m, i) for i in range(m + 1)], float)
    bv = np.array([comb(n, j) for j in range(n + 1)], float)
    cu = np.array([comb(p, r) for r in range(p + 1)], float)
    cv = np.array([comb(q, s) for s in range(q + 1)], float)
    extra = F.shape[3:]
    Fs = F * (bu[:, None] * bv[None, :]).reshape(1, m + 1, n + 1, *([1] * len(extra)))
    Gs = G * (cu[:, None] * cv[None, :])[None]
    H = np.zeros((F.shape[0], m + p + 1, n + q + 1, *extra))
    Gx = Gs.reshape(*Gs.shape, *([1] * len(extra)))
    for i in range(m + 1):
        for j in range(n + 1):
            H[:, i : i + p + 1, j : j + q + 1] += Fs[:, i : i + 1, j : j + 1] * Gx
    du = np.array([comb(m + p, k) for k in range(m + p + 1)], float)
    dv = np.array([comb(n + q, k) for k in range(n + q + 1)], float)
    return H / (du[:, None] * dv[None, :]).reshape(1, m + p + 1, n + q + 1, *([1] * len(extra)))


def hodographs(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients ``(N, K, 3)`` spanning the directions of ``S_u`` and of ``S_v`` of rational
    Bezier patches ``P`` ``(N, a, b, 4)`` (homogeneous: ``w x, w y, w z, w``)."""
    X, w = P[..., :3], P[..., 3]
    a, b = P.shape[1], P.shape[2]
    Xu, wu = (a - 1) * (X[:, 1:] - X[:, :-1]), (a - 1) * (w[:, 1:] - w[:, :-1])
    Xv, wv = (b - 1) * (X[:, :, 1:] - X[:, :, :-1]), (b - 1) * (w[:, :, 1:] - w[:, :, :-1])
    Au = _product(Xu, w) - _product(X, wu)
    Av = _product(Xv, w) - _product(X, wv)
    return Au.reshape(len(P), -1, 3), Av.reshape(len(P), -1, 3)


def cones(V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Circular cones ``(axis (N, 3), half-angle (N,))`` containing the directions of ``V``
    ``(N, K, 3)``: about the normalised sum of the unit vectors; ``inf`` when a vector is zero."""
    norm = np.linalg.norm(V, axis=2)
    scale = np.maximum(norm.max(1, keepdims=True), 1e-300)
    zero = (norm <= 1e-13 * scale).any(1)
    unit = V / np.where(norm > 0, norm, 1.0)[..., None]
    s = unit.sum(1)
    sn = np.linalg.norm(s, axis=1)
    axis = s / np.where(sn > 0, sn, 1.0)[:, None]
    cos = np.einsum("nkj,nj->nk", unit, axis).min(1)
    theta = np.arccos(np.clip(cos, -1.0, 1.0))
    theta[zero | (sn <= 1e-12)] = np.inf
    return axis, theta


def injective(au: np.ndarray, tu: np.ndarray, av: np.ndarray, tv: np.ndarray) -> np.ndarray:
    """Per region: do the cones ``(au, tu)``, ``(av, tv)`` show that ``S`` is one-to-one?"""
    phi = np.arccos(np.clip(np.einsum("nj,nj->n", au, av), -1.0, 1.0))
    half = 0.5 * math.pi - ANGLE_EPS
    return (
        (tu < half)
        & (tv < half)
        & (tu + tv + ANGLE_EPS < phi)
        & (phi < math.pi - tu - tv - ANGLE_EPS)
    )


def _union_ok(Hu: np.ndarray, Hv: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """Cone test on the union of cells: ``groups`` ``(M, g)`` cell indices per region."""
    out = np.empty(len(groups), bool)
    for s0 in range(0, len(groups), PAIR_CHUNK):
        g = groups[s0 : s0 + PAIR_CHUNK]
        au, tu = cones(Hu[g].reshape(len(g), -1, 3))
        av, tv = cones(Hv[g].reshape(len(g), -1, 3))
        out[s0 : s0 + PAIR_CHUNK] = injective(au, tu, av, tv)
    return out


# -- the grid of one face ----------------------------------------------------------------------


def _grid(fp: FacePatches) -> tuple[np.ndarray, np.ndarray, int, int] | None:
    """Column and row of every Bezier patch in the face's patch grid, or ``None`` when the
    patches do not form a grid."""
    u0 = np.round(fp.rect[:, 0], 12)
    v0 = np.round(fp.rect[:, 2], 12)
    cols, GI = np.unique(u0, return_inverse=True)
    rows, GJ = np.unique(v0, return_inverse=True)
    if len(cols) * len(rows) != len(fp.rect) or len(
        set(zip(GI.tolist(), GJ.tolist(), strict=True))
    ) != len(GI):
        return None
    return GI, GJ, len(cols), len(rows)


def _wraps(X: np.ndarray, GI: np.ndarray, GJ: np.ndarray, ni: int, nj: int) -> tuple[bool, bool]:
    """Closed seams: is the first patch column's u = 0 boundary the last column's u = 1 one (and
    likewise in v)? Euclidean control points ``X`` ``(N, a, b, 3)`` of the level-0 patches."""
    size = float(np.linalg.norm(X.reshape(-1, 3).max(0) - X.reshape(-1, 3).min(0))) or 1.0
    tol = WRAP_REL * size
    at = {(int(i), int(j)): k for k, (i, j) in enumerate(zip(GI, GJ, strict=True))}
    wu = ni > 1 and all(
        np.abs(X[at[0, j]][0] - X[at[ni - 1, j]][-1]).max() <= tol for j in range(nj)
    )
    wv = nj > 1 and all(
        np.abs(X[at[i, 0]][:, 0] - X[at[i, nj - 1]][:, -1]).max() <= tol for i in range(ni)
    )
    return bool(wu), bool(wv)


def _domain_state(
    rect: np.ndarray, perr: np.ndarray, fp: FacePatches, parent: np.ndarray | None
) -> np.ndarray:
    """Per cell: 1 inside the trimmed domain, -1 outside, 0 on its boundary (the test of
    ``hullsep._in_domain`` on the rectangle grown by its position error; a cell inside or
    outside passes its state to its children, only boundary cells are tested again)."""
    state = np.zeros(len(rect), int) if parent is None else np.repeat(parent, 4)
    if not len(fp.trim):
        return np.ones(len(rect), int)
    todo = np.flatnonzero(state == 0)
    if not len(todo):
        return state
    r = rect[todo] + np.stack([-perr[todo, 0], perr[todo, 0], -perr[todo, 1], perr[todo, 1]], 1)
    um, vm = 0.5 * (r[:, 0] + r[:, 1]), 0.5 * (r[:, 2] + r[:, 3])
    corners = ((r[:, 0], r[:, 2]), (r[:, 0], r[:, 3]), (r[:, 1], r[:, 2]), (r[:, 1], r[:, 3]))
    pts = np.concatenate([np.stack(c, 1) for c in (*corners, (um, vm))])
    ins = _inside(pts, fp.trim).reshape(5, -1)
    hit = _segments_hit(r, fp.trim, fp.tsag + 1e-12)
    state[todo] = np.where(hit, 0, np.where(ins.all(0), 1, np.where(ins.any(0), 0, -1)))
    return state


class _Level:
    """All patches of a face subdivided ``level`` times: cells, grid indices, cones."""

    def __init__(self, P, rect, perr, GI, GJ, ni, nj, fp: FacePatches, parent=None) -> None:
        self.P, self.rect, self.perr = P, rect, perr
        self.GI, self.GJ, self.ni, self.nj = GI, GJ, ni, nj
        self.grid = np.full((ni, nj), -1)
        self.grid[GI, GJ] = np.arange(len(GI))
        self.state = _domain_state(rect, perr, fp, parent)
        self.inside = self.state >= 0
        self.Hu, self.Hv = hodographs(P)

    def finer(self, fp: FacePatches) -> _Level:
        P, rect = _children(self.P, self.rect)
        perr = np.repeat(self.perr, 4, axis=0)
        GI = (2 * self.GI[:, None] + np.array([0, 0, 1, 1])[None]).ravel()
        GJ = (2 * self.GJ[:, None] + np.array([0, 1, 0, 1])[None]).ravel()
        return _Level(P, rect, perr, GI, GJ, 2 * self.ni, 2 * self.nj, fp, self.state)

    def neighbour(self, di: int, dj: int, wu: bool, wv: bool) -> np.ndarray:
        """Per cell, the cell at grid offset ``(di, dj)`` (``-1`` beyond an open border)."""
        GI, GJ = self.GI + di, self.GJ + dj
        ok = np.ones(len(GI), bool)
        if wu:
            GI = GI % self.ni
        else:
            ok &= (GI >= 0) & (GI < self.ni)
        if wv:
            GJ = GJ % self.nj
        else:
            ok &= (GJ >= 0) & (GJ < self.nj)
        out = np.full(len(GI), -1)
        out[ok] = self.grid[GI[ok], GJ[ok]]
        return out


def _local(lv: _Level, wu: bool, wv: bool) -> np.ndarray:
    """Cells (inside the domain) where local injectivity is not shown: the cell itself, its edge
    neighbours' unions and the 2 x 2 blocks around its corners."""
    bad = np.zeros(len(lv.GI), bool)
    ins = np.flatnonzero(lv.inside)
    bad[ins] = ~_union_ok(lv.Hu, lv.Hv, ins[:, None])
    for di, dj in ((1, 0), (0, 1)):
        nb = lv.neighbour(di, dj, wu, wv)[ins]
        sel = (nb >= 0) & lv.inside[np.maximum(nb, 0)]
        a, b = ins[sel], nb[sel]
        ok = _union_ok(lv.Hu, lv.Hv, np.stack([a, b], 1))
        bad[a[~ok]] = True
        bad[b[~ok]] = True
    # 2 x 2 blocks: the cell, right, top, top-right (corner pairs both ways)
    r, t, rt = (lv.neighbour(1, 0, wu, wv), lv.neighbour(0, 1, wu, wv), lv.neighbour(1, 1, wu, wv))
    blk = np.stack([np.arange(len(lv.GI)), r, t, rt], 1)
    full = (blk >= 0).all(1)
    blk = blk[full]
    diag = (lv.inside[blk[:, 0]] & lv.inside[blk[:, 3]]) | (
        lv.inside[blk[:, 1]] & lv.inside[blk[:, 2]]
    )
    blk = blk[diag]
    ok = _union_ok(lv.Hu, lv.Hv, blk)
    for c in range(4):
        hit = blk[~ok, c]
        bad[hit[lv.inside[hit]]] = True
    return bad


def _touching(lv: _Level, a: np.ndarray, b: np.ndarray, wu: bool, wv: bool) -> np.ndarray:
    di = np.abs(lv.GI[a] - lv.GI[b])
    dj = np.abs(lv.GJ[a] - lv.GJ[b])
    if wu:
        di = np.minimum(di, lv.ni - di)
    if wv:
        dj = np.minimum(dj, lv.nj - dj)
    return (di <= 1) & (dj <= 1)


def _block_ok(lv: _Level, a: np.ndarray, b: np.ndarray, wu: bool, wv: bool) -> np.ndarray:
    """Cone test on the grid block spanned by cells ``a`` and ``b`` (at most ``WINDOW + 1``
    cells a side; the short way round a closed seam)."""
    out = np.zeros(len(a), bool)

    def span(x0, x1, n, wrap):
        d = x1 - x0
        if wrap:
            d = np.where(d > n // 2, d - n, np.where(d < -(n // 2), d + n, d))
        lo = np.where(d >= 0, x0, x0 + d)
        return lo, np.abs(d)

    i0, di = span(lv.GI[a], lv.GI[b], lv.ni, wu)
    j0, dj = span(lv.GJ[a], lv.GJ[b], lv.nj, wv)
    near = (di <= WINDOW) & (dj <= WINDOW)
    for m in np.flatnonzero(near):
        ii = np.arange(i0[m], i0[m] + di[m] + 1)
        jj = np.arange(j0[m], j0[m] + dj[m] + 1)
        ii = ii % lv.ni if wu else ii
        jj = jj % lv.nj if wv else jj
        if ii.min() < 0 or ii.max() >= lv.ni or jj.min() < 0 or jj.max() >= lv.nj:
            continue
        cells = lv.grid[np.ix_(ii, jj)].ravel()
        if (cells < 0).any():
            continue
        out[m] = bool(_union_ok(lv.Hu, lv.Hv, cells[None, :])[0])
    return out


def _global(
    lv: _Level,
    fp: FacePatches,
    cm: float,
    wu: bool,
    wv: bool,
    deadline: float,
    work_cap: float = math.inf,
) -> tuple[str, dict]:
    """Non-touching cells inside the domain: apart, or injective together, or separated by
    subdivision (within ``work_cap`` work units of ``hullsep._refine``, ``info["work"]``)."""
    ins = np.flatnonzero(lv.inside)
    if len(ins) < 2:
        return CLEAR, {}
    C = _Cells.of(lv.P[ins], lv.rect[ins], lv.perr[ins])
    r = 2.0 * float(C.diag.max()) + cm
    tree = cKDTree(C.ctr)
    n_pairs = (int(tree.count_neighbors(tree, r)) - len(C)) // 2  # counted, not built
    if n_pairs > MAX_FACE_PAIRS:  # the face lies within the margin of itself: cannot be cleared
        why = f"{n_pairs} cell pairs within {r:.3g} mm (cap {MAX_FACE_PAIRS}): a small face"
        return UNDECIDED, {"candidate_pairs": n_pairs, "why": why}
    pairs = tree.query_pairs(r, output_type="ndarray")
    info: dict = {"candidate_pairs": int(len(pairs))}
    if not len(pairs):
        return CLEAR, info
    a, b = pairs[:, 0], pairs[:, 1]
    keep = ~_touching(lv, ins[a], ins[b], wu, wv)
    a, b = a[keep], b[keep]
    gap = np.maximum(C.lo[a] - C.hi[b], C.lo[b] - C.hi[a]).max(1)
    keep = gap < cm
    a, b = a[keep], b[keep]
    if len(a):
        keep = ~_separated(C, C, a, b, cm)
        a, b = a[keep], b[keep]
    if len(a):
        keep = ~_block_ok(lv, ins[a], ins[b], wu, wv)
        a, b = a[keep], b[keep]
    info["subdivided_pairs"] = int(len(a))
    info["work"] = 0
    for x, y in zip(a.tolist(), b.tolist(), strict=True):
        A = _Cells.of(C.P[[x]], C.rect[[x]], C.perr[[x]])
        B = _Cells.of(C.P[[y]], C.rect[[y]], C.perr[[y]])
        status, sub = _refine(A, B, fp, fp, cm, None, deadline, work_cap - info["work"])
        info["work"] += int(sub.get("work", 0))
        if status != CLEAR:
            info.update(sub)
            info.update(
                stopped=sub.get("why", ""), why="cells of the face closer than the clear margin"
            )
            return UNDECIDED, info
    return CLEAR, info


def face_injective(
    handle: ShapeHandle,
    k: int,
    cm: float,
    time_cap_s: float = FACE_S,
    work_cap: float = FACE_WORK,
) -> tuple[str, dict]:
    """``clear`` when face ``k`` of ``handle`` is shown one-to-one and free of near
    self-contact (see the module doc); else ``undecided`` with the reason. Levels are refined up
    to ``MAX_FACE_CELLS`` cells and ``work_cap`` work units (cells of every level and the
    subdivision work; ``info["work"]``); ``time_cap_s`` is a wall-clock guard."""
    deadline = time.perf_counter() + time_cap_s
    try:
        fp = face_patches(handle, k)
    except (KernelError, ValueError) as exc:
        return UNDECIDED, {"why": f"no Bezier form: {exc}"}
    if not (fp.ctrl[..., 3] > 0).all():
        return UNDECIDED, {"why": "a non-positive weight"}
    g = _grid(fp)
    if g is None:
        return UNDECIDED, {"why": "the Bezier patches do not form a grid"}
    GI, GJ, ni, nj = g
    X = fp.ctrl[..., :3] / fp.ctrl[..., 3:4]
    wu, wv = _wraps(X, GI, GJ, ni, nj)
    info: dict = {"patches": int(len(GI)), "wrap_u": wu, "wrap_v": wv}
    try:
        lv = _Level(fp.ctrl, fp.rect, fp.perr, GI, GJ, ni, nj, fp)
        work = 0
        while True:
            bad = _local(lv, wu, wv)
            work += int(len(lv.GI))
            info.update(level=int(math.log2(lv.ni // ni)), cells=int(len(lv.GI)),
                        cells_inside=int(lv.inside.sum()), work=work)  # fmt: skip
            if not bad.any():
                break
            late = time.perf_counter() > deadline
            if len(lv.GI) * 4 > MAX_FACE_CELLS or work + 4 * len(lv.GI) > work_cap or late:
                pts = (lv.P[bad][..., :3] / lv.P[bad][..., 3:4]).reshape(-1, 3)
                box = [pts.min(0).round(4).tolist(), pts.max(0).round(4).tolist()]
                info.update(why="local injectivity not shown (tangent cones)",
                            cells_failing=int(bad.sum()), open_box_mm=box)  # fmt: skip
                return UNDECIDED, info
            lv = lv.finer(fp)
        status, sub = _global(lv, fp, cm, wu, wv, deadline, work_cap - work)
    except (ValueError, FloatingPointError, MemoryError) as exc:
        return UNDECIDED, {**info, "why": f"failed: {type(exc).__name__}: {exc}"}
    sub["work"] = work + int(sub.get("work", 0))
    info.update(sub)
    return status, info


def face_stage(result: ShapeHandle, base: ShapeHandle, faces, cm: float, d, cancel) -> dict:
    """``face_injective`` for each face; a face left open by a near self-contact that the base
    face has as well, in the same region, is a reference contact (excluded and warned, D2).
    1.5: likewise a face whose local injectivity is not shown where the base face's is not
    shown either (a singular or folded spot of the reference face, SimJEB 417 face 17): the
    result there is the image of the reference's own defect."""
    t0 = time.perf_counter()
    out: dict = {"cleared": [], "open": [], "reference_contacts": [], "budget_skipped": 0,
                 "work": 0, "work_budget": FACE_STAGE_WORK}  # fmt: skip
    for k in faces:
        cancel()
        left = FACE_BUDGET_S - (time.perf_counter() - t0)
        work_left = FACE_STAGE_WORK - out["work"]
        if left <= 0 or work_left <= 0:
            out["budget_skipped"] += 1
            out["open"].append({"face": k + 1, "why": "face work budget spent" if left > 0
                                else "wall-clock backstop reached"})  # fmt: skip
            continue
        status, info = face_injective(result, k, cm, min(FACE_S, left),
                                      min(FACE_WORK, work_left))  # fmt: skip
        out["work"] += int(info.get("work", 0))
        if status == CLEAR:
            out["cleared"].append(k)
            continue
        why = info.get("why", "")
        if "open_box_mm" in info and why.startswith(("cells of the face", "local injectivity")):
            base_work = min(FACE_WORK, max(FACE_STAGE_WORK - out["work"], 0))
            bst, binf = face_injective(base, k, cm, min(FACE_S, max(left, 1.0)), base_work)
            out["work"] += int(binf.get("work", 0))
            if (
                bst != CLEAR
                and "open_box_mm" in binf
                and binf.get("why", "").startswith(why[:12])
            ):
                grow = float(2.0 * d[k])
                (alo, ahi), (blo, bhi) = (
                    np.asarray(x, float) for x in (info["open_box_mm"], binf["open_box_mm"])
                )
                if bool(((alo <= bhi + grow) & (blo <= ahi + grow)).all()):
                    fid = base.index.faces[k]
                    what = ("near self-contact" if why.startswith("cells") else
                            "unproven local injectivity (tangent cones)")  # fmt: skip
                    out["reference_contacts"].append({
                        "pair": [fid, fid], "faces": [k + 1, k + 1], "adjacent": False,
                        "d_ref_mm": float(cm),  # closer than the clear margin (as ``hullsep``)
                        "how": f"within the face: the base face has the same {what} in the "
                               "same region (exact Bezier subdivision)"})  # fmt: skip
                    continue
        if len(out["open"]) < 40:
            out["open"].append({"face": k + 1, **info})
    out["seconds"] = time.perf_counter() - t0
    return out


__all__ = [
    "FACE_BUDGET_S",
    "MAX_FACE_CELLS",
    "MAX_FACE_PAIRS",
    "cones",
    "face_injective",
    "face_stage",
    "hodographs",
    "injective",
]
