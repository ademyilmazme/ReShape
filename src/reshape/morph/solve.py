"""Least squares for control-point displacements with fixed (u, v) and fixed weights (VS2).

Promoted from ``research/prototypes/morphing/solve.py`` and the joint ``J`` coupling of
``morph.py`` (E8, tuned: smoothing 0.1, about 4 nodes per pole, ``lam0`` 10, ``lam1`` 1),
reviewed. Changes:

- pole ties use only the closing shift ``nu - 1`` (patches are clamped by
  ``geometry.clamp_and_elevate``; the prototype also tried ``nu - p`` for the unrolled periodic
  form, which could tie unrelated coincident poles) plus collapsed rows (poles, apexes);
- the G1 rows take the in-surface direction perpendicular to the edge from the nominal normal
  of face 0 and its negative, projected, on face 1: the row only needs the two one-sided
  directional derivatives of the displacement along one direction across the edge, so no
  inward test (the prototype used the face tessellation) is needed; samples where the
  parametrisation degenerates are dropped instead of solved by ``lstsq``;
- faces without training nodes take part in the joint problem with smoothing and coupling rows
  (the prototype left them untouched, which opens gaps at their edges); they are reported;
- the prototype's ``solve_ls`` had an unreachable branch; the dispatch is explicit;
- cancellation is checked between faces.

No displacement is ever negated or reversed: the data rows are the given ``U``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
from scipy.sparse.linalg import splu

from ..geometry.bspline import Patch, distinct_spans
from ..geometry.primitives import AnalyticFace, primitive_project
from ..kernel.convert import EdgeSamples

RCOND = 1e-8  # TSVD cut relative to sigma_max (E8 tuned)
RIDGE = 1e-6  # normal equations: ridge relative to the mean diagonal (E8 ``damp``)
WEAK_TIE = 0.02  # weight of those ties: they fix the dofs the data leave free, nothing more
SPARSE_FACTOR = 0.5  # a face with fewer training rows than this x its unknowns is data-starved
CLAMP_FLOOR_MM = 1e-3  # least widening of the local affine field's clamp (``local_affine_field``)
IDENTIFY_W = 0.3  # weight of the pole rows of a face the data cannot identify (``solve_joint``)
TSVD_MAX_UNKNOWNS = 1200  # dense TSVD up to this many unknowns (per coordinate), else sparse


def pole_ties(patch: Patch, tol: float = 1e-9) -> np.ndarray:
    """Reduced index per pole: seam rows that coincide and collapsed rows move together."""
    nu, nv = patch.nu, patch.nv
    P = patch.poles
    parent = np.arange(nu * nv)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    if nu > 1 and np.abs(P[0] - P[-1]).max() < tol:
        for j in range(nv):
            union(j, (nu - 1) * nv + j)
    if nv > 1 and np.abs(P[:, 0] - P[:, -1]).max() < tol:
        for i in range(nu):
            union(i * nv, i * nv + nv - 1)
    for i in range(nu):
        if nv > 1 and np.ptp(P[i], axis=0).max() < tol:
            for j in range(1, nv):
                union(i * nv, i * nv + j)
    for j in range(nv):
        if nu > 1 and np.ptp(P[:, j], axis=0).max() < tol:
            for i in range(1, nu):
                union(j, i * nv + j)
    roots = np.array([find(a) for a in range(nu * nv)])
    return np.unique(roots, return_inverse=True)[1].ravel()


def tie_matrix(red: np.ndarray) -> sp.csr_array:
    n = len(red)
    return sp.csr_array((np.ones(n), (np.arange(n), red)), shape=(n, int(red.max()) + 1))


def design(patch: Patch, uv: np.ndarray) -> sp.csr_array:
    rows, cols, (vals,) = patch.design_coo(uv[:, 0], uv[:, 1])
    return sp.csr_array((vals, (rows, cols)), shape=(len(uv), patch.n_poles))


def smoothing_rows(patch: Patch) -> sp.csr_array:
    """Second differences of the pole displacements along both index directions (not in Gaun;
    makes under-determined faces well posed)."""
    nu, nv = patch.nu, patch.nv
    idx = np.arange(nu * nv).reshape(nu, nv)
    blocks = []
    if nu > 2:
        a, b, c = idx[:-2].ravel(), idx[1:-1].ravel(), idx[2:].ravel()
        blocks.append((a, b, c))
    if nv > 2:
        a, b, c = idx[:, :-2].ravel(), idx[:, 1:-1].ravel(), idx[:, 2:].ravel()
        blocks.append((a, b, c))
    if not blocks:
        return sp.csr_array((0, nu * nv))
    a = np.concatenate([x[0] for x in blocks])
    b = np.concatenate([x[1] for x in blocks])
    c = np.concatenate([x[2] for x in blocks])
    r = np.arange(len(a))
    return sp.csr_array(
        (np.r_[np.ones(len(a)), -2.0 * np.ones(len(a)), np.ones(len(a))],
         (np.r_[r, r, r], np.r_[a, b, c])), shape=(len(a), nu * nv),
    )  # fmt: skip


def lengths(patch: Patch) -> tuple[float, float]:
    """Longest control-polygon length along u and along v (mm)."""
    P = patch.poles
    lu = np.linalg.norm(np.diff(P, axis=0), axis=2).sum(axis=0).max() if patch.nu > 1 else 0.0
    lv = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(axis=1).max() if patch.nv > 1 else 0.0
    return float(max(lu, 1e-9)), float(max(lv, 1e-9))


def target_spans(patch: Patch, n_nodes: int, rho: float, max_spans: int = 40) -> tuple[int, int]:
    """Spans per direction for about ``rho`` nodes per pole (E8 density rule, cap 40), as
    validated in E8 and the Phase 3 probe. Known limitation (VS2 log): a direction that already
    has more spans than its share keeps them while the other direction still gets its share
    (aerofoil skin: 43 x 19 poles for 568 nodes); giving the other direction only the remaining
    budget starved planar caps of the poles they need to follow a 40-span boundary (edge
    tolerance 0.053 mm), so the validated rule is kept."""
    su, sv = patch.spans
    lu, lv = lengths(patch)
    t = max(n_nodes / rho, 4.0)
    nu_t = np.sqrt(t * lu / lv)
    nv_t = t / nu_t
    tu = int(np.clip(round(nu_t) - patch.p, su, max(su, max_spans)))
    tv = int(np.clip(round(nv_t) - patch.q, sv, max(sv, max_spans)))
    return tu, tv


def artificial_samples(
    patch: Patch,
    uv: np.ndarray,
    U: np.ndarray,
    ambient: Callable[[np.ndarray], np.ndarray] | None = None,
):
    """Samples at the centres of knot cells without data (simplified Gaun Eqs. 39-55): linear
    interpolation over the Delaunay triangulation of the data in length-scaled (u, v); outside
    the hull the nearest sample, or, if ``ambient`` is given, ``ambient(points)``: the field at
    the nominal 3D centre interpolated from the training nodes around it, whatever their face
    (P5.2, SimJEB 576: a face with 2 training nodes made its empty cells copies of the nearest
    node's displacement and missed a held-out node by 0.065 mm). Flagged in the report: they
    are not data."""
    u0, u1 = patch.u_range
    v0, v1 = patch.v_range
    ku, kv = distinct_spans(patch.uknots, u0, u1), distinct_spans(patch.vknots, v0, v1)
    if len(uv) == 0:
        return np.zeros((0, 2)), np.zeros((0, 3))
    cu = np.clip(np.searchsorted(ku, uv[:, 0], side="right") - 1, 0, len(ku) - 2)
    cv = np.clip(np.searchsorted(kv, uv[:, 1], side="right") - 1, 0, len(kv) - 2)
    occupied = np.zeros((len(ku) - 1, len(kv) - 1), bool)
    occupied[cu, cv] = True
    iu, iv = np.nonzero(~occupied)
    if len(iu) == 0:
        return np.zeros((0, 2)), np.zeros((0, 3))
    cen = np.c_[0.5 * (ku[iu] + ku[iu + 1]), 0.5 * (kv[iv] + kv[iv + 1])]
    lu, lv = lengths(patch)
    sc = np.array([lu / (u1 - u0), lv / (v1 - v0)])
    pts = uv * sc
    vals = NearestNDInterpolator(pts, U)(cen * sc)
    good = np.zeros(len(cen), bool)
    if len(uv) >= 4:
        try:
            lin = LinearNDInterpolator(pts, U)(cen * sc)
            good = np.all(np.isfinite(lin), axis=1)
            vals[good] = lin[good]
        except Exception:  # noqa: BLE001 - collinear samples (qhull); nearest values stay
            pass
    if ambient is not None and not good.all():
        out = ~good
        vals[out] = ambient(patch.evaluate(cen[out, 0], cen[out, 1]))
    return cen, np.asarray(vals, float).reshape(-1, 3)


def local_affine_field(P: np.ndarray, V: np.ndarray, k: int = 16) -> Callable:
    """``f(Q)``: per query point, the value at ``Q`` of the least-squares affine fit of ``V``
    over the ``k`` nearest points ``P``, centred at their centroid (truncated solve: directions
    in which the neighbours spread less than 1e-3 of their extent carry no gradient, so the
    field is constant off a plane of coplanar neighbours; collinear ones are widened to
    ``4 k``), clamped to the neighbours' value range widened by its own width (at
    least ``CLAMP_FLOOR_MM``) on each
    side: an extrapolation to a pole or cell centre beyond the neighbours stays affine, a wild
    one is bounded (an unclamped first version gave 6680 mm on SimJEB 576). Reproduces an affine
    field exactly where the neighbours span it."""
    from scipy.spatial import cKDTree

    tree = cKDTree(P)
    k = int(min(k, len(P)))
    k_wide = int(min(4 * k, len(P)))

    def f(Q: np.ndarray) -> np.ndarray:
        Q = np.asarray(Q, float).reshape(-1, 3)
        if not len(Q):
            return np.zeros((0, 3))
        _, nb = tree.query(Q, k=k)
        nb = np.asarray(nb).reshape(len(Q), k)
        out = np.empty((len(Q), 3))
        for i, q in enumerate(Q):
            idx = nb[i]
            sv = np.linalg.svd(P[idx] - P[idx].mean(axis=0), compute_uv=False)
            if sv[1] < 1e-3 * sv[0] and k_wide > k:  # collinear neighbours (along an edge)
                idx = np.asarray(tree.query(q, k=k_wide)[1]).ravel()
            c = P[idx].mean(axis=0)  # centred: the intercept never mixes with the gradient
            d = P[idx] - c
            scale = max(float(np.abs(d).max()), 1e-12)
            Vn = V[idx]
            g = np.linalg.lstsq(d / scale, Vn - Vn.mean(axis=0), rcond=1e-3)[0]
            val = Vn.mean(axis=0) + ((q - c) / scale) @ g
            lo, hi = Vn.min(axis=0), Vn.max(axis=0)
            w = np.maximum(hi - lo, CLAMP_FLOOR_MM)
            out[i] = np.clip(val, lo - w, hi + w)
        return out

    return f


@dataclass(frozen=True, slots=True, eq=False)
class FaceProblem:
    face: int
    patch: Patch  # refined nominal patch
    red: np.ndarray  # reduced pole index
    uv: np.ndarray  # training data (u, v)
    U: np.ndarray  # training displacements
    art_uv: np.ndarray
    art_U: np.ndarray
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def tie(self) -> sp.csr_array:
        return tie_matrix(self.red)

    @property
    def n_red(self) -> int:
        return int(self.red.max()) + 1


def lstsq_tsvd(A: np.ndarray, B: np.ndarray, rcond: float = RCOND):
    """Truncated-SVD least squares without normal equations (QR first for tall systems)."""
    m, n = A.shape
    if n == 0:
        return np.zeros((0, B.shape[1])), {"rank": 0, "n": 0}
    if m > 2 * n:
        Q, A = sla.qr(A, mode="economic")
        B = Q.T @ B
    us, s, vt = sla.svd(A, full_matrices=False)
    keep = s > rcond * s[0] if s[0] > 0 else np.zeros_like(s, bool)
    x = vt[keep].T @ ((us[:, keep].T @ B) / s[keep, None])
    cond = float(s[0] / s[keep][-1]) if keep.any() else float("inf")
    return x, {"solver": "tsvd", "rank": int(keep.sum()), "n": n, "cond": cond, "rcond": rcond}


def lstsq_normal(A: sp.csr_array, B: np.ndarray, ridge: float = RIDGE):
    """``(A^T A + eps I) x = A^T B`` by sparse LU, ``eps = ridge * mean(diag(A^T A))``."""
    ata = (A.T @ A).tocsc()
    n = ata.shape[0]
    eps = ridge * float(ata.diagonal().mean()) if n else 0.0
    lu = splu(ata + eps * sp.identity(n, format="csc"))
    return lu.solve(A.T @ B), {"solver": "normal_equations", "n": n, "ridge_abs": eps}


def _g1_block(pa: Patch, uva: np.ndarray, pb: Patch, uvb: np.ndarray, tangents: np.ndarray):
    """Directional-derivative rows on both sides along one across-edge direction ``w``:
    ``dU_a/dw - dU_b/dw`` with ``c_a = w``, ``c_b = -w`` projected into face b."""
    _, sua, sva = pa.derivatives(uva[:, 0], uva[:, 1])
    _, sub, svb = pb.derivatives(uvb[:, 0], uvb[:, 1])
    na, nb = np.cross(sua, sva), np.cross(sub, svb)
    w = np.cross(na, tangents)
    w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-300)
    nbu = nb / np.maximum(np.linalg.norm(nb, axis=1, keepdims=True), 1e-300)
    cb = -w - np.einsum("ij,ij->i", -w, nbu)[:, None] * nbu
    cb -= np.einsum("ij,ij->i", cb, tangents)[:, None] * tangents
    cb /= np.maximum(np.linalg.norm(cb, axis=1, keepdims=True), 1e-300)
    rows, ok = [], np.ones(len(uva), bool)
    coeffs = []
    for su, sv, c in ((sua, sva, w), (sub, svb, cb)):
        g11, g12, g22 = (su * su).sum(1), (su * sv).sum(1), (sv * sv).sum(1)
        det = g11 * g22 - g12**2
        ok &= det > 1e-12 * np.maximum(g11 * g22, 1e-300)
        r1, r2 = (su * c).sum(1), (sv * c).sum(1)
        safe = np.where(det > 0, det, 1.0)
        coeffs.append(((g22 * r1 - g12 * r2) / safe, (g11 * r2 - g12 * r1) / safe))
    for patch, uv, (au, av) in ((pa, uva, coeffs[0]), (pb, uvb, coeffs[1])):
        r, cols, (_, ru, rv) = patch.design_coo(uv[:, 0], uv[:, 1], deriv=1)
        k = (patch.p + 1) * (patch.q + 1)
        vals = np.repeat(au, k) * ru + np.repeat(av, k) * rv
        rows.append(sp.csr_array((vals, (r, cols)), shape=(len(uv), patch.n_poles)))
    return rows[0], rows[1], ok


def solve_joint(
    problems: Sequence[FaceProblem],
    edges: Sequence[EdgeSamples],
    *,
    smoothing: float,
    lam0: float,
    lam1: float,
    anchored: Mapping[int, AnalyticFace] | None = None,
    cancel_check: Callable[[], None] | None = None,
    ambient: Callable[[np.ndarray], np.ndarray] | None = None,
    identify_density: float = 0.0,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """One least-squares problem for all faces: data and artificial rows (weight 1), smoothing
    rows, G0 rows on every shared edge and seam, G1 rows on nominally G1 edges. Returns the pole
    displacements per problem, shape (nu, nv, 3), and solver information.

    ``anchored`` (VS3) maps a face kept analytic to its refit. An edge between a morphed face
    and an anchored face gets G0 rows that tie the morphed boundary samples to the refit (weight
    ``lam0``, no G1 rows). A refit carries no tangential displacement, so tying to its *material
    points* would fight the data; the target is the closest point on the refitted surface to the
    boundary the morphed face reaches in a first solve. In that solve a face with little data
    (fewer training rows than ``SPARSE_FACTOR`` x its unknowns) is only weakly tied (weight
    ``WEAK_TIE``, 2 % of a data row) to the material points so that it stays determined; a face
    the data determine is not tied (the tie would pin its tangential position to the material
    point, including its slip). The second solve adds the ``lam0`` ties.

    ``ambient`` (P5.2): the weak ties of a data-starved face pull to the training field at its
    boundary (``transfer.training_field``: local affine interpolation of the training nodes of
    every face, the kept face's included) instead of the refit's material points, which carry
    no tangential displacement: SimJEB 576, face 72 (5 training nodes) next to kept face 74
    took over its slip and missed a held-out node on the shared G1 edge by 0.067 mm, 0.052 mm
    of it along the edge. The second solve still puts the boundary on the refit.

    ``identify_density`` (P5.2, folds): a face with fewer training rows than this x its free
    poles (the density rule, ``nodes_per_pole``) gets one row per pole, weight ``IDENTIFY_W``,
    towards ``ambient`` at the pole. Narrow fillet strips that the reference refines to 40
    spans over 2.5 mm, with 2-15 nodes, folded under the smoothing rows alone (SimJEB 345,
    417, 275: displacement Lipschitz up to 84 on a face, normals reversed)."""
    off, n_tot = {}, 0
    for pr in problems:
        off[pr.face] = n_tot
        n_tot += pr.n_red
    by_face = {pr.face: pr for pr in problems}

    def place(a: sp.csr_array, face: int) -> sp.csr_array:
        m = a.shape[0]
        left = sp.csr_array((m, off[face]))
        right = sp.csr_array((m, n_tot - off[face] - a.shape[1]))
        return sp.hstack([left, a, right], format="csr")

    blocks_a, blocks_b = [], []
    n_rows = {"data": 0, "artificial": 0, "smoothing": 0, "g0": 0, "g1": 0}
    for pr in problems:
        if cancel_check is not None:
            cancel_check()
        tie = pr.tie
        uv = np.vstack([pr.uv, pr.art_uv])
        if len(uv):
            blocks_a.append(place(design(pr.patch, uv) @ tie, pr.face))
            blocks_b.append(np.vstack([pr.U, pr.art_U]))
            n_rows["data"] += len(pr.uv)
            n_rows["artificial"] += len(pr.art_uv)
        if smoothing > 0:
            s = smoothing_rows(pr.patch) @ tie
            if s.shape[0]:
                blocks_a.append(place(smoothing * s, pr.face))
                blocks_b.append(np.zeros((s.shape[0], 3)))
                n_rows["smoothing"] += s.shape[0]
        if ambient is not None and len(pr.uv) < identify_density * pr.n_red:
            # fewer nodes than the density rule asks for its free poles: every pole is also
            # weakly pulled to the training field at it (local affine, so an affine part of the
            # field maps the surface exactly); the poles the data leave free follow a smooth map
            first = np.unique(pr.red, return_index=True)[1]
            P = pr.patch.poles.reshape(-1, 3)[first]
            blocks_a.append(place(IDENTIFY_W * sp.identity(pr.n_red, format="csr"), pr.face))
            blocks_b.append(IDENTIFY_W * ambient(P))
            n_rows["identify"] = n_rows.get("identify", 0) + pr.n_red
            n_rows["identify_faces"] = n_rows.get("identify_faces", 0) + 1
    anchored = anchored or {}
    n_rows["g0_anchored"] = 0
    anchor_edges: list[tuple[int, np.ndarray, int]] = []  # (morphed face, its uv, kept face)
    for e in edges:
        in0, in1 = e.f0 in by_face, e.f1 in by_face
        if in0 != in1:  # one side morphed, the other kept analytic (VS3)
            fm, uvm, fa = (e.f0, e.uv0, e.f1) if in0 else (e.f1, e.uv1, e.f0)
            if fa in anchored:
                anchor_edges.append((fm, uvm, fa))
            continue
        if not in0:
            continue
        pa, pb = by_face[e.f0], by_face[e.f1]
        a0 = design(pa.patch, e.uv0) @ pa.tie
        a1 = design(pb.patch, e.uv1) @ pb.tie
        gap = pa.patch.evaluate(e.uv0[:, 0], e.uv0[:, 1]) - pb.patch.evaluate(
            e.uv1[:, 0], e.uv1[:, 1]
        )
        blocks_a.append(lam0 * (place(a0, e.f0) - place(a1, e.f1)))
        blocks_b.append(-lam0 * gap)
        n_rows["g0"] += len(e.t)
        if e.g1 and lam1 > 0:
            ga, gb, ok = _g1_block(pa.patch, e.uv0, pb.patch, e.uv1, e.tangents)
            if ok.any():
                h = e.length / len(e.t)
                g = place(ga @ pa.tie, e.f0) + place(gb @ pb.tie, e.f1)
                blocks_a.append(lam1 * h * g[np.flatnonzero(ok)])
                blocks_b.append(np.zeros((int(ok.sum()), 3)))
                n_rows["g1"] += int(ok.sum())
    if not blocks_a:
        return [np.zeros_like(pr.patch.poles) for pr in problems], {"rows": n_rows, "n": n_tot}

    def run(ba, bb):
        A_, B_ = sp.vstack(ba, format="csr"), np.vstack(bb)
        if cancel_check is not None:
            cancel_check()
        if n_tot <= TSVD_MAX_UNKNOWNS and A_.shape[0] * n_tot < 1e8:
            x_, info_ = lstsq_tsvd(A_.toarray(), B_)
        else:
            x_, info_ = lstsq_normal(A_, B_)
        return A_, B_, x_, info_

    shifts: list[float] = []
    shift_by_face: dict[int, float] = {}
    if anchor_edges:
        first_a, first_b = list(blocks_a), list(blocks_b)
        for fm, uvm, fa in anchor_edges:  # weak ties to the material points, sparse faces only
            pm = by_face[fm]
            if len(pm.uv) >= SPARSE_FACTOR * pm.n_red:
                continue  # the data determine this face; a tie would pin its tangential position
            p0 = pm.patch.evaluate(uvm[:, 0], uvm[:, 1])
            first_a.append(WEAK_TIE * place(design(pm.patch, uvm) @ pm.tie, fm))
            if ambient is not None:  # the training field there, tangential part included
                first_b.append(WEAK_TIE * ambient(p0))
            else:
                first_b.append(WEAK_TIE * (anchored[fa].map_points(p0) - p0))
        _, _, x1, _ = run(first_a, first_b)
        for fm, uvm, fa in anchor_edges:
            pm = by_face[fm]
            a_m = design(pm.patch, uvm) @ pm.tie
            p0 = pm.patch.evaluate(uvm[:, 0], uvm[:, 1])
            reach = p0 + a_m @ x1[off[fm] : off[fm] + pm.n_red]
            af = anchored[fa]
            target = primitive_project(af.kind, af.refit, reach)
            shifts.append(float(np.linalg.norm(target - reach, axis=1).max()))
            shift_by_face[fa] = max(shift_by_face.get(fa, 0.0), shifts[-1])
            blocks_a.append(lam0 * place(a_m, fm))
            blocks_b.append(lam0 * (target - p0))
            n_rows["g0_anchored"] += len(uvm)
    A, B, x, info = run(blocks_a, blocks_b)
    res = A @ x - B
    info["anchor_shift_max_mm"] = max(shifts, default=0.0)  # move of a boundary onto a refit
    info["anchor_shift_by_face"] = shift_by_face  # per kept face (0-based): data vs refit gap
    info.update(rows=n_rows, n_unknowns=n_tot, n_equations=int(A.shape[0]),
                residual_rms_mm=float(np.sqrt(np.mean(res**2))) if res.size else 0.0)  # fmt: skip
    out = []
    for pr in problems:
        xr = x[off[pr.face] : off[pr.face] + pr.n_red]
        out.append((pr.tie @ xr).reshape(pr.patch.nu, pr.patch.nv, 3))
    return out, info


__all__ = [
    "FaceProblem",
    "artificial_samples",
    "design",
    "lengths",
    "lstsq_normal",
    "lstsq_tsvd",
    "pole_ties",
    "smoothing_rows",
    "solve_joint",
    "target_spans",
    "tie_matrix",
]
