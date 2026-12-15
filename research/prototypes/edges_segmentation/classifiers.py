"""Per-mesh-edge classifiers: dihedral threshold, tessellation-aware (TA), Di Angelo SmI.

All return int8 labels per row of an ``EdgeTable``: 0 interior (smooth), 1 sharp, 2 tangent.
Classifiers without a tangent class never return 2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .meshgraph import EdgeTable

INTERIOR, SHARP, TANGENT = 0, 1, 2
DEG = np.pi / 180.0


# ------------------------------------------------------------------ (a) single threshold ------
def classify_threshold(table: EdgeTable, threshold_deg: float) -> np.ndarray:
    """Sharp iff the dihedral angle exceeds the threshold; otherwise interior (smooth)."""
    return np.where(table.alpha > threshold_deg * DEG, SHARP, INTERIOR).astype(np.int8)


# ------------------------------------------------------------------ (b) tessellation-aware ----
@dataclass(frozen=True)
class TAParams:
    """Rules of the tessellation-aware classifier (see README for the rule list)."""

    alpha_flat_deg: float = 0.25  # R0: below this dihedral the two triangles are coplanar
    beta_deg: float = 20.0  # R2: creases of one strip are parallel within this angle
    rho: float = 0.35  # R3: dihedral values of one run agree within this relative spread
    width_ratio: float = 1.5  # R2: a link wider than this times a neighbour link is dropped
    cap_deg: float = 60.0  # smooth facet angle never exceeds this (R3, R4)
    tang_rel: float = 0.3  # R3: relative tolerance of the theta/2 signature
    tang_abs_deg: float = 0.3  # R3: absolute tolerance of the theta/2 signature
    gauss_deg: float = 2.0  # R3: Gauss-map circle (plane of normals) tolerance
    patch_k: int = 6  # R4: minimum number of creases of an isotropic smooth patch
    patch_cap_deg: float = 20.0  # R4: largest facet angle inside an isotropic patch
    kappa: float = 8.0  # R4: a patch crease is at most kappa times its cluster's median
    max_facet_creases: int = 40  # facets with more creases are never strip facets


STAGE_FLAT, STAGE_RUN, STAGE_TANGENT, STAGE_PATCH, STAGE_SHARP = 0, 1, 2, 3, 4


def _group_start(sorted_keys: np.ndarray):
    change = np.nonzero(np.diff(sorted_keys))[0] + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(sorted_keys)]])
    return starts, ends


def _all_pairs(starts: np.ndarray, ends: np.ndarray):
    """Index pairs (i, j), i < j inside each [start, end) block."""
    ii, jj = [], []
    for k in np.unique(ends - starts):
        if k < 2:
            continue
        blk = np.nonzero(ends - starts == k)[0]
        base = starts[blk][:, None]
        a, b = np.triu_indices(int(k), 1)
        ii.append((base + a[None, :]).ravel())
        jj.append((base + b[None, :]).ravel())
    if not ii:
        return np.empty(0, int), np.empty(0, int)
    return np.concatenate(ii), np.concatenate(jj)


def classify_ta(table: EdgeTable, params: TAParams | None = None, return_stage: bool = False):
    """Tessellation-aware classifier of docs/research/03 section 7.3 (rules R0-R4, README)."""
    p = params or TAParams()
    E = table.n_edges
    tri = table.tri
    m = len(table.triangles)
    alpha = table.alpha
    label = np.full(E, SHARP, dtype=np.int8)
    stage = np.full(E, STAGE_SHARP, dtype=np.int8)
    # R0: coplanar edges are interior; their triangles form one facet
    flat = alpha <= p.alpha_flat_deg * DEG
    g = sp.coo_matrix((np.ones(flat.sum()), (tri[flat, 0], tri[flat, 1])), shape=(m, m))
    n_fac, fid = connected_components(g, directed=False)
    # a facet is one plane: split facets whose triangles drift away from the mean normal
    # (transitive merging across a slowly curving surface)
    wn = table.tri_normal * table.tri_area[:, None]
    fn = np.stack([np.bincount(fid, weights=wn[:, k], minlength=n_fac) for k in range(3)], 1)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-300)
    dev = np.arccos(np.clip(np.einsum("ij,ij->i", table.tri_normal, fn[fid]), -1.0, 1.0))
    worst = np.zeros(n_fac)
    np.maximum.at(worst, fid, dev)
    bad_t = worst[fid] > p.alpha_flat_deg * DEG
    if bad_t.any():
        fid = fid.copy()
        fid[bad_t] = n_fac + np.arange(int(bad_t.sum()))
        _, fid = np.unique(fid, return_inverse=True)
        fid = fid.reshape(-1)
        n_fac = int(fid.max()) + 1
    flat = fid[tri[:, 0]] == fid[tri[:, 1]]
    label[flat] = INTERIOR
    stage[flat] = STAGE_FLAT
    f_area = np.bincount(fid, weights=table.tri_area, minlength=n_fac)
    nrm_w = table.tri_normal * table.tri_area[:, None]
    f_nrm = np.stack([np.bincount(fid, weights=nrm_w[:, k], minlength=n_fac) for k in range(3)], 1)
    f_nrm /= np.maximum(np.linalg.norm(f_nrm, axis=1, keepdims=True), 1e-300)
    ce = np.nonzero(~flat)[0]
    if len(ce) == 0:
        return (label, stage) if return_stage else label
    # creases: mesh edges between the same pair of facets (a polyline edge of the facet graph)
    fa, fb = fid[tri[ce, 0]], fid[tri[ce, 1]]
    lo, hi = np.minimum(fa, fb), np.maximum(fa, fb)
    key = lo.astype(np.int64) * n_fac + hi
    same = fa == fb
    key[same] = n_fac * n_fac + np.arange(same.sum())
    ukey, cid = np.unique(key, return_inverse=True)
    cid = cid.reshape(-1)
    C = len(ukey)
    L = table.length[ce]
    w = np.maximum(L, 1e-300)
    c_len = np.bincount(cid, weights=L, minlength=C)
    c_alpha = np.bincount(cid, weights=alpha[ce] * w, minlength=C) / np.maximum(c_len, 1e-300)
    c_sgn = np.bincount(cid, weights=table.sign[ce] * w, minlength=C) / np.maximum(c_len, 1e-300)
    c_mid = (
        np.stack(
            [np.bincount(cid, weights=table.midpoint[ce, k] * w, minlength=C) for k in range(3)], 1
        )
        / np.maximum(c_len, 1e-300)[:, None]
    )
    cov = np.zeros((C, 3, 3))
    u = table.direction[ce]
    for a in range(3):
        for b in range(a, 3):
            v = np.bincount(cid, weights=w * u[:, a] * u[:, b], minlength=C)
            cov[:, a, b] = v
            cov[:, b, a] = v
    ev, evec = np.linalg.eigh(cov)
    c_dir = evec[:, :, 2]
    c_straight = ev[:, 2] / np.maximum(ev.sum(axis=1), 1e-300)
    first = np.zeros(C, int)
    first[cid[::-1]] = np.arange(len(ce))[::-1]
    c_fa, c_fb = fa[first], fb[first]
    c_sign = np.where(np.abs(c_sgn) > 0.5, np.sign(c_sgn), 0.0)
    # facet -> creases
    ent_f = np.concatenate([c_fa, c_fb])
    ent_c = np.concatenate([np.arange(C), np.arange(C)])
    keep = np.concatenate([c_fa != c_fb, c_fa != c_fb])
    ent_f, ent_c = ent_f[keep], ent_c[keep]
    order = np.argsort(ent_f, kind="stable")
    ent_f, ent_c = ent_f[order], ent_c[order]
    starts, ends = _group_start(ent_f) if len(ent_f) else (np.empty(0, int), np.empty(0, int))
    sizes = ends - starts
    ok_blocks = (sizes >= 2) & (sizes <= p.max_facet_creases)
    starts, ends = starts[ok_blocks], ends[ok_blocks]
    pi, pj = _all_pairs(starts, ends)
    ci, cj, fpair = ent_c[pi], ent_c[pj], ent_f[pi]
    cosb = np.cos(p.beta_deg * DEG)
    dd = np.einsum("ij,ij->i", c_dir[ci], c_dir[cj])
    dm = c_mid[cj] - c_mid[ci]
    dbar = c_dir[ci] * np.sign(dd + 1e-30)[:, None] + c_dir[cj]
    dbar /= np.maximum(np.linalg.norm(dbar, axis=1, keepdims=True), 1e-300)
    along = np.abs(np.einsum("ij,ij->i", dm, dbar))
    perp = np.linalg.norm(dm - np.einsum("ij,ij->i", dm, dbar)[:, None] * dbar, axis=1)
    cand = (
        (np.abs(dd) >= cosb)
        & (c_straight[ci] > 0.9)
        & (c_straight[cj] > 0.9)
        & (c_sign[ci] != 0)
        & (c_sign[ci] == c_sign[cj])
        & (along <= perp)
        & (ci != cj)
    )
    ci, cj, fpair = ci[cand], cj[cand], fpair[cand]
    # a crease may have only one partner per facet
    if len(ci):
        keys_all = np.concatenate([ci * n_fac + fpair, cj * n_fac + fpair])
        uk, uc = np.unique(keys_all, return_counts=True)
        ok_i = uc[np.searchsorted(uk, ci * n_fac + fpair)] == 1
        ok_j = uc[np.searchsorted(uk, cj * n_fac + fpair)] == 1
        uniq = ok_i & ok_j
    else:
        uniq = np.zeros(0, bool)
    ci, cj, fpair = ci[uniq], cj[uniq], fpair[uniq]
    width = f_area[fpair] / np.maximum(0.5 * (c_len[ci] + c_len[cj]), 1e-300)
    # drop links that are much wider than a neighbouring link (planes between strips)
    nbr_of: dict[int, list[int]] = {}
    for li, (a, b) in enumerate(zip(ci, cj, strict=True)):
        nbr_of.setdefault(int(a), []).append(li)
        nbr_of.setdefault(int(b), []).append(li)
    keep_link = np.ones(len(ci), bool)
    for li in range(len(ci)):
        for end in (int(ci[li]), int(cj[li])):
            for lj in nbr_of[end]:
                if lj != li and width[li] > p.width_ratio * width[lj]:
                    keep_link[li] = False
    ci, cj, fpair, width = ci[keep_link], cj[keep_link], fpair[keep_link], width[keep_link]
    crease_label = np.full(C, -1, dtype=np.int8)  # -1 unresolved
    crease_stage = np.full(C, STAGE_SHARP, dtype=np.int8)
    # chains
    adj: dict[int, list[tuple[int, int]]] = {}
    for li, (a, b) in enumerate(zip(ci, cj, strict=True)):
        adj.setdefault(int(a), []).append((int(b), li))
        adj.setdefault(int(b), []).append((int(a), li))
    seen: set[int] = set()
    cap = p.cap_deg * DEG
    for start in adj:
        if start in seen:
            continue
        # collect component
        comp, stack = [], [start]
        seen.add(start)
        while stack:
            x = stack.pop()
            comp.append(x)
            for y, _ in adj[x]:
                if y not in seen:
                    seen.add(y)
                    stack.append(y)
        ends_ = [x for x in comp if len(adj[x]) == 1]
        cyclic = len(ends_) == 0
        head = ends_[0] if ends_ else comp[0]
        chain, links, vis, cur = [head], [], {head}, head
        while True:
            nxt = [(y, li) for y, li in adj[cur] if y not in vis]
            if not nxt:
                break
            y, li = nxt[0]
            chain.append(y)
            links.append(li)
            vis.add(y)
            cur = y
        _parse_chain(
            np.array(chain),
            np.array(links, int),
            cyclic,
            c_alpha,
            c_sign,
            fpair,
            f_nrm,
            p,
            cap,
            crease_label,
            crease_stage,
        )
    # R4: isotropic smooth patches of tessellated surfaces (sphere, torus, free-form): clusters
    # of unresolved creases that share facets, all below patch_cap_deg and not more than kappa
    # times the median dihedral of their cluster (rejects sharp edges leaking into a patch)
    pool = np.nonzero((crease_label < 0) | (crease_label == INTERIOR))[0]
    el = pool[c_alpha[pool] <= p.patch_cap_deg * DEG]
    if len(el):
        fac_of = np.concatenate([c_fa[el], c_fb[el]])
        cre_of = np.concatenate([np.arange(len(el)), np.arange(len(el))])
        fac_u, fac_i = np.unique(fac_of, return_inverse=True)
        fac_i = fac_i.reshape(-1)
        gm = sp.coo_matrix((np.ones(len(fac_i)), (cre_of, fac_i)), shape=(len(el), len(fac_u)))
        adjm = (gm @ gm.T).tocsr()
        _, lab = connected_components(adjm, directed=False)
        ea = c_alpha[el]
        order = np.lexsort((ea, lab))
        ls = lab[order]
        gs = np.concatenate([[0], np.nonzero(np.diff(ls))[0] + 1])
        ge_ = np.concatenate([gs[1:], [len(ls)]])
        med = np.empty(lab.max() + 1)
        med[ls[gs]] = ea[order][(gs + ge_ - 1) // 2]
        size = np.bincount(lab)
        good = (size[lab] >= p.patch_k) & (ea <= p.kappa * med[lab]) & (crease_label[el] < 0)
        crease_label[el[good]] = INTERIOR
        crease_stage[el[good]] = STAGE_PATCH
    crease_label[crease_label < 0] = SHARP
    label[ce] = crease_label[cid]
    stage[ce] = crease_stage[cid]
    return (label, stage) if return_stage else label


def _parse_chain(chain, links, cyclic, c_alpha, c_sign, link_facet, f_nrm, p, cap, out, out_stage):
    a = c_alpha[chain]
    n = len(chain)
    if n == 1:
        return
    # segments of similar dihedral values
    sim = np.abs(a[1:] - a[:-1]) <= p.rho * np.maximum(a[1:], a[:-1])
    if cyclic:
        if sim.all() and np.abs(a[0] - a[-1]) <= p.rho * max(a[0], a[-1]) and n >= 3:
            if np.median(a) <= cap and _gauss_ok(link_facet[links], f_nrm, p, closed=True):
                out[chain] = INTERIOR
                out_stage[chain] = STAGE_RUN
            return
        # not a clean closed run: treat the cycle as a path cut at its head
    seg_start = np.concatenate([[0], np.nonzero(~sim)[0] + 1])
    seg_end = np.concatenate([seg_start[1:], [n]])
    tol_abs = p.tang_abs_deg * DEG
    ns = len(seg_start)
    for s in range(ns):
        i0, i1 = int(seg_start[s]), int(seg_end[s])  # creases i0 .. i1-1
        mcore = i1 - i0
        theta = float(np.median(a[i0:i1]))
        if theta > cap or theta <= 0:
            continue
        has_prev, has_next = i0 > 0, i1 < n

        sgn0 = c_sign[chain[i0]]
        tol_half = p.tang_rel * 0.5 * theta + tol_abs

        def is_half(idx, theta=theta, sgn0=sgn0, tol_half=tol_half):
            return abs(a[idx] - 0.5 * theta) <= tol_half and c_sign[chain[idx]] == sgn0

        end_prev = has_prev and is_half(i0 - 1)
        end_next = has_next and is_half(i1)
        accept = False
        if mcore >= 3:
            accept = True
        elif mcore >= 1 and end_prev and end_next:
            accept = True
        if not accept:
            continue
        # Gauss-map circle test on the facet normals of the run
        facets = list(link_facet[links[i0 : i1 - 1]]) if i1 - i0 >= 2 else []
        if end_prev:
            facets.append(link_facet[links[i0 - 1]])
        if end_next:
            facets.append(link_facet[links[i1 - 1]])
        if not _gauss_ok(np.array(facets, int), f_nrm, p):
            continue
        out[chain[i0:i1]] = INTERIOR
        out_stage[chain[i0:i1]] = STAGE_RUN
        if end_prev:
            out[chain[i0 - 1]] = TANGENT
            out_stage[chain[i0 - 1]] = STAGE_TANGENT
        if end_next:
            out[chain[i1]] = TANGENT
            out_stage[chain[i1]] = STAGE_TANGENT


def _gauss_ok(facets: np.ndarray, f_nrm: np.ndarray, p: TAParams, closed: bool = False) -> bool:
    """Facet normals lie on one (small) circle of the Gauss map: they are coplanar."""
    if len(facets) < 4:
        return True
    nn = f_nrm[np.unique(facets)]
    if len(nn) < 4:
        return True
    c = nn - nn.mean(axis=0)
    s = np.linalg.svd(c, compute_uv=False)
    # smallest singular value: spread of the normals out of their best-fit plane
    return bool(s[-1] / np.sqrt(len(nn)) <= np.sin(p.gauss_deg * DEG))


# ------------------------------------------------------------------ (c) Di Angelo SmI ---------
def smi_vertices(table: EdgeTable, h: int = 1) -> np.ndarray:
    """Smoothness indicator SmI(p) of Di Angelo and Di Stefano 2010 (Eq. 4) per vertex.

    Deviations from the paper: the vertex normal is the area-weighted mean of the incident
    triangle normals (the medial quadric is not implemented); k_i is the normal curvature of
    the fitted paraboloid in the direction of the barycentre (Euler's formula).
    """
    V, T = table.vertices, table.triangles
    n, m = len(V), len(T)
    nrm, area = table.tri_normal, table.tri_area
    rows = T.ravel()
    inc = sp.csr_matrix((np.ones(3 * m), (rows, np.repeat(np.arange(m), 3))), shape=(n, m))
    vn = np.zeros((n, 3))
    for k in range(3):
        np.add.at(vn, T[:, k], nrm * area[:, None])
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-300)
    e = table.edges
    adj = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    adj = (adj + adj.T).tocsr()
    adj.data[:] = 1
    ident = sp.identity(n, format="csr")
    reach = ident.copy()
    for _ in range(h):
        reach = (reach @ (adj + ident)).tocsr()
        reach.data[:] = 1
    ringv = reach.tocoo()
    msk = ringv.row != ringv.col
    pv, pq = ringv.row[msk], ringv.col[msk]
    reach1 = ident.copy()
    for _ in range(h - 1):
        reach1 = (reach1 @ (adj + ident)).tocsr()
        reach1.data[:] = 1
    rt = (reach1 @ inc).tocoo()
    tv, tt = rt.row, rt.col
    # local frames
    helper = np.where(np.abs(vn[:, [0]]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    e1 = np.cross(vn, helper)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(vn, e1)
    d = V[pq] - V[pv]
    xi, psi, zeta = (
        np.einsum("ij,ij->i", d, e1[pv]),
        np.einsum("ij,ij->i", d, e2[pv]),
        np.einsum("ij,ij->i", d, vn[pv]),
    )
    f = np.stack([xi * xi, xi * psi, psi * psi], axis=1)
    M = np.zeros((n, 3, 3))
    r = np.zeros((n, 3))
    for a in range(3):
        r[:, a] = np.bincount(pv, weights=f[:, a] * zeta, minlength=n)
        for b in range(3):
            M[:, a, b] = np.bincount(pv, weights=f[:, a] * f[:, b], minlength=n)
    scale = np.maximum(np.trace(M, axis1=1, axis2=2), 1e-300)
    coef = np.einsum(
        "nij,nj->ni", np.linalg.pinv(M / scale[:, None, None], rcond=1e-8), r / scale[:, None]
    )
    bary = V[T].mean(axis=1)
    db = bary[tt] - V[tv]
    bx, by = np.einsum("ij,ij->i", db, e1[tv]), np.einsum("ij,ij->i", db, e2[tv])
    bl = np.maximum(np.hypot(bx, by), 1e-300)
    ux, uy = bx / bl, by / bl
    cf = coef[tv]
    k = 2.0 * (cf[:, 0] * ux * ux + cf[:, 1] * ux * uy + cf[:, 2] * uy * uy)
    dist2 = np.einsum("ij,ij->i", db, db)
    rad = np.maximum(1.0 - dist2 * k * k, 1e-6)
    cosv = np.einsum("ij,ij->i", nrm[tt], vn[tv])
    shi = np.abs(1.0 - cosv / np.sqrt(rad))
    cnt = np.bincount(tv, minlength=n)
    smi = np.bincount(tv, weights=shi, minlength=n) / np.maximum(cnt, 1)
    return smi


def vertex_adjacency(table: EdgeTable) -> sp.csr_matrix:
    n = len(table.vertices)
    e = table.edges
    a = sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    a = (a + a.T).tocsr()
    a.data[:] = 1
    return a


def merit_threshold(smi: np.ndarray, adj: sp.csr_matrix, grid: np.ndarray) -> float:
    """Threshold maximising the merit function F of Di Angelo (Eq. 6, weights 0.25/1/0.25/-0.5).

    Non-smooth points with one / two / three / more than three non-smooth 1-ring neighbours
    are end-ridge, ridge, corner and band points. Ties: the median of the maximising grid values.
    """
    best, vals = -np.inf, []
    for thr in grid:
        ns = smi > thr
        nn = np.asarray(adj @ ns.astype(float)).ravel()
        k = nn[ns]
        f = (
            0.25 * (k == 1).sum()
            + 1.0 * (k == 2).sum()
            + 0.25 * (k == 3).sum()
            - 0.5 * (k > 3).sum()
        )
        vals.append(f)
        best = max(best, f)
    vals = np.array(vals)
    return float(np.median(grid[vals >= best - 1e-12]))


def classify_smi(
    table: EdgeTable, smi: np.ndarray, threshold: float, alpha_flat_deg: float = 0.25
) -> np.ndarray:
    """Sharp iff both end vertices are non-smooth and the two triangles are not coplanar."""
    ns = smi > threshold
    e = table.edges
    sharp = ns[e[:, 0]] & ns[e[:, 1]] & (table.alpha > alpha_flat_deg * DEG)
    return np.where(sharp, SHARP, INTERIOR).astype(np.int8)
