"""Global fit-driven partition of a mesh into surfaces (R1: per-model residual scales).

Energy over a labelling ``l`` of the triangles with candidate surface models (and the outlier
label -1, "no surface"), in units of q = twice the negative log-likelihood:

    E(l) = sum_t D(t, l_t) + sum_(t,u) V_e [l_t != l_u] + sum_(m used) h(m)

* data: ``D(t, m) = (r_t / sigma_m)^2 + 2 ln(sigma_m / sigma_0)``: each surface carries its own
  residual scale ``sigma_m`` (the RMS of its fit, at least ``sigma_0``, the coordinate
  quantisation of the mesh), the Gaussian likelihood with an unknown per-model variance.
  ``r_t`` is the largest vertex distance of triangle t, or its centroid's distance beyond the
  facet's sag allowance; a triangle with ``r_t`` above the tolerance is not explained (hard
  validity). Per triangle: an unexplained triangle costs its own vertices whatever its size;
* outlier: ``C_OUT = 3 ln(L / sigma_0)`` (about 1.5 free coordinates per triangle, each coded
  to sigma_0 over the part's diagonal L);
* boundary: ``V_e = 2 ln 3 + max(0, 2 ln((1 - P_c) / P_c))``: a chain code of the boundary
  (one of three directions per edge) and the prior odds against a face boundary at an edge of
  evidence class c (confirmed crease, tangent, dihedral bins), ``P_c`` calibrated on the
  ground-truth cases (``calibrate_edge_prior.py``, ``edge_prior.json``): a boundary across a
  smooth edge asserts a CAD edge the data give little reason to expect;
* label cost: ``h(m) = k_m ln(n)`` (BIC; k_m parameters, 3 per pole of a B-spline).

Why per-model scales (report 27, section 4): with one sigma for all models, a chain of exact
analytic faces joined by tangent edges and its smoothing B-spline, or a freeform surface and
its tiling by local cylinders, are all "within tolerance" and only label and boundary costs
decide (wrongly either way). The scale term separates them: exact faces of a CAD export fit to
the quantisation (sigma_m ~ 1e-6 mm) while a surface that smooths a curvature jump or tiles a
freeform face has a larger residual and pays 2 ln(sigma_m / sigma_0) on every triangle.

Minimised PEARL-style (Isack & Boykov 2012): propose models from topology regions and grown
patches, alpha-expansion over the models (each move a min cut), drop labels whose removal lowers
E, refit each model to its triangles, propose again where triangles are unexplained.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order, connected_components, maximum_flow

K_PARAMS = {"plane": 3, "sphere": 4, "cylinder": 5, "cone": 6, "torus": 7}
LAMBDA = 2.0 * float(np.log(3.0))  # chain code of a boundary edge, in q units
SIGMA_0_MIN = 1e-7  # mm, the scale floor when the mesh reports no quantisation
MAX_OUTER = 4
EXACT_SIGMAS = 3.0  # an exact surface: RMS within this many sigma_0
FIT_BUDGET = 400_000  # analytic fits (a deterministic safety bound, recorded in info)
MIN_BSPLINE_TRIS = 30  # a freeform proposal needs this many unexplained triangles


@dataclass
class Model:
    kind: str
    params: dict
    idx: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))  # active triangles
    cost: np.ndarray = field(default_factory=lambda: np.zeros(0))  # their data cost

    n_log: float = 1.0  # ln(number of triangles)
    rms: float = 0.0  # residual RMS of the fit (mm): its scale sigma_m, floored at sigma_0
    near: np.ndarray | None = None  # the only triangles it may explain (None: all)

    @property
    def h(self) -> float:
        if self.kind == "bspline":  # its effective degrees of freedom, not its poles
            srf = self.params["surface"]
            dof = srf.edf if srf.edf > 0 else srf.poles.shape[0] * srf.poles.shape[1]
            return 3 * dof * self.n_log
        return K_PARAMS[self.kind] * self.n_log


def _prior_cost(table, strength: np.ndarray) -> np.ndarray:
    """Per edge: max(0, 2 ln((1 - P) / P)) for its evidence class (edge_prior.json)."""
    import json
    from pathlib import Path

    prior = json.loads((Path(__file__).resolve().parents[2] / "manifests" / "redesign"
                        / "edge_prior.json").read_text())  # fmt: skip
    cls = list(prior["classes"].values())
    bins = np.asarray(prior["bins_deg"])
    p_cls = np.array([c["p"] for c in cls])
    a = np.degrees(table.alpha)
    k = 2 + np.clip(np.searchsorted(bins, a, side="right") - 1, 0, len(bins) - 2)
    k = np.where(strength >= 1.0, 0, np.where(np.isclose(strength, 0.6), 1, k))
    p = p_cls[k]
    return np.maximum(0.0, 2.0 * np.log((1.0 - p) / p))


class Problem:
    def __init__(self, table, tol: float, cap: float | None, strength: np.ndarray | None = None,
                 quantisation_mm: float = 0.0):  # fmt: skip
        from reshape.recon.segment import _Ctx

        self.table = table
        self.ctx = _Ctx(table, cap)
        self.V, self.T = table.vertices, table.triangles
        self.m = len(self.T)
        self.tol = tol
        self.fits_done = 0  # analytic fits so far (the work budget counts them)
        self.w = np.ones(self.m)
        self.diag = float(np.linalg.norm(self.V.max(axis=0) - self.V.min(axis=0)))
        self.set_sigma0(max(float(quantisation_mm), SIGMA_0_MIN))
        self.exact_cover = np.zeros(self.m, bool)
        self.w = np.ones(self.m)
        self.cen = self.ctx.cen
        self.sag = self.ctx.cap(np.arange(self.m))
        if self.sag is None:
            self.sag = np.zeros(self.m)
        s = np.zeros(table.n_edges) if strength is None else strength
        self.strength = s
        self.cap_mm = cap
        self.edge_w = LAMBDA + _prior_cost(table, s)
        self.ei, self.ej = table.tri[:, 0], table.tri[:, 1]

    def set_sigma0(self, sigma0: float) -> None:
        """The data's scale, and with it the outlier cost (3 ln(L / sigma_0) per triangle)."""
        self.sigma0 = sigma0
        self.w_out = self.w * 3.0 * float(np.log(max(self.diag, 1e-9) / sigma0))

    # -- data term ----------------------------------------------------------------------------
    def evaluate(self, mdl: Model, near: np.ndarray | None = None) -> Model:
        """Data cost of ``mdl`` on all triangles (``near``: only these can be explained)."""
        from reshape.recon import fits as F

        mdl.near = near
        tri = np.arange(self.m) if near is None else np.asarray(near)
        if mdl.kind == "bspline":
            tri = tri[~self.exact_cover[tri]]
        vi, inv = np.unique(self.T[tri], return_inverse=True)
        r = np.abs(F.residuals(mdl.kind, mdl.params, self.V[vi]))
        rt = r[inv.reshape(-1, 3)].max(axis=1)
        rc = np.abs(F.residuals(mdl.kind, mdl.params, self.cen[tri]))
        r = np.maximum(rt, np.maximum(rc - self.sag[tri], 0.0))
        keep = np.isfinite(r) & (r <= self.tol)  # validity: within the tolerance
        # two regimes: an exact surface (consistent with the data's own scale) is judged at its
        # scale; an approximation of an unknown smooth surface at the tolerance's, whatever
        # its RMS (among approximations small RMS differences carry no evidence)
        sm = max(self.sigma0, float(mdl.rms))
        if sm > EXACT_SIGMAS * self.sigma0:
            sm = max(sm, 0.5 * self.tol)
        q = (r[keep] / sm) ** 2 + 2.0 * float(np.log(sm / self.sigma0))
        idx = tri[keep]
        order = np.argsort(idx)
        idx, q = idx[order], q[order]
        mdl.idx, mdl.cost = idx, self.w[idx] * q
        mdl.n_log = float(np.log(max(self.m, 2)))
        return mdl

    def fit(self, kind: str | None, tris: np.ndarray, init: dict | None = None) -> Model | None:
        """Best accepted model on ``tris`` (``kind`` None: the simplest type that fits;
        ``init``: parameters of ``kind`` from an overlapping patch, a warm start)."""
        from reshape.recon import fits as F

        if len(tris) < 2 or self.fits_done >= FIT_BUDGET:
            return None
        self.fits_done += 1
        _, P, FN, TC, VN = self.ctx.region_data(tris)
        W = self.ctx.weights(tris)
        types = F.TYPE_ORDER if kind is None else (kind,)

        # accepted: vertices within the tolerance and the facets consistent with the surface
        # (a coarse strip's few vertices lie on a sphere its facets do not)
        def ok(g):
            return g.max_resid <= self.tol and self.ctx.facet_ok(
                g.kind, g.params, tris, self.tol).all()  # fmt: skip

        # closed form first: exact on a CAD export for planes, spheres, cylinders and cones
        # (facet normals are exactly perpendicular to a cylinder's axis); a torus's seed
        # (averaged vertex normals) is not, so whatever the closed form does not accept is
        # refined by Levenberg-Marquardt
        f, acc = F.choose(types, lambda k: F.fit_type(k, P, FN, TC, VN, W, init, refine=False),
                          ok, self.tol)  # fmt: skip
        if not acc:
            self.fits_done += len(types)
            f, acc = F.choose(types, lambda k: F.fit_type(k, P, FN, TC, VN, W, init), ok,
                              self.tol)  # fmt: skip
        if not acc or f is None:
            return None
        return self.evaluate(Model(f.kind, f.params, rms=float(f.rms)))

    def fit_bspline(self, tris: np.ndarray) -> Model | None:
        """An open B-spline patch on ``tris`` (the 1.3 freeform fit and acceptance), explaining
        triangles within its region's box grown by a tenth."""
        from reshape.recon.groupspline import freeform_fit, tube_fit
        from reshape.recon.segment import SegParams

        e = self.table.tri
        inside = np.zeros(self.m, bool)
        inside[tris] = True
        crease = np.flatnonzero(inside[e[:, 0]] & inside[e[:, 1]] & (self.strength >= 1.0))
        par = SegParams(tau_mm=self.tol, facet_cap_mm=self.cap_mm)
        mdl = _MdlParams(par, self.sigma0)
        got = freeform_fit(self.ctx, self.table, tris, crease, mdl)
        if got is None:  # a closed tube (an airfoil, a duct): the closed-in-u fit
            got = tube_fit(self.ctx, self.table, tris, par, time.perf_counter() + 120.0)
        if got is None:
            return None
        fit, _res = got
        # it may explain its own triangles and their neighbours (two rings), not further: a
        # freeform surface never takes over faces an analytic surface holds elsewhere
        near = np.union1d(tris, self.ctx.neighbors(tris))
        near = np.union1d(near, self.ctx.neighbors(near))
        return self.evaluate(Model("bspline", fit.params, rms=float(fit.rms)), near)


class _MdlParams:
    """Segmentation parameters with the description-length stopping rule of the freeform fit."""

    def __init__(self, par, sigma0: float):
        self._par, self.mdl_sigma0 = par, sigma0

    def __getattr__(self, name):
        return getattr(self._par, name)


# ---------------------------------------------------------------- min cut ------------------------
def _min_cut(n: int, e0: np.ndarray, e1: np.ndarray, pi, pj, pw) -> np.ndarray:
    """Binary labelling x minimising sum e0 (x=0) / e1 (x=1) + pw [x_i=0, x_j=1] terms (the
    pairwise decomposition done by the caller). Returns x (bool)."""
    total = float(np.abs(e0).sum() + np.abs(e1).sum() + pw.sum()) + 1.0
    scale = min(1000.0, 1.0e9 / total)
    s, t = n, n + 1
    a = e1 - e0  # cost of x=1 relative to x=0
    rows = np.concatenate([np.full(n, s), np.arange(n), pi])
    cols = np.concatenate([np.arange(n), np.full(n, t), pj])
    cap = np.concatenate([np.maximum(a, 0.0), np.maximum(-a, 0.0), pw])
    capi = np.round(cap * scale).astype(np.int32)
    keep = capi > 0
    G = sp.csr_matrix((capi[keep], (rows[keep], cols[keep])), shape=(n + 2, n + 2))
    flow = maximum_flow(G, s, t, method="dinic").flow
    R = (G - flow).tocsr()
    R.data[R.data < 0] = 0
    R.eliminate_zeros()
    reach = breadth_first_order(R, s, directed=True, return_predecessors=False)
    x = np.ones(n + 2, bool)
    x[reach] = False
    return x[:n]


class Partition:
    def __init__(self, prob: Problem):
        self.p = prob
        self.models: dict[int, Model] = {}
        self.next_id = 0
        self.lab = np.full(prob.m, -1, np.int64)
        self.cur = prob.w_out.copy()  # data cost of the current label per triangle

    def add(self, mdl: Model | None) -> int | None:
        if mdl is None or len(mdl.idx) == 0:
            return None
        for k, o in self.models.items():  # a duplicate of an existing model
            if o.kind == mdl.kind and len(o.idx) and np.array_equal(o.idx, mdl.idx):
                return k
        k = self.next_id
        self.next_id += 1
        self.models[k] = mdl
        return k

    def _cost_of(self, k: int, tris: np.ndarray) -> np.ndarray:
        """Data cost of label k on ``tris`` (inf where k does not explain the triangle)."""
        if k < 0:
            return self.p.w_out[tris]
        mdl = self.models[k]
        pos = np.searchsorted(mdl.idx, tris)
        pos = np.minimum(pos, max(len(mdl.idx) - 1, 0))
        ok = (len(mdl.idx) > 0) & (mdl.idx[pos] == tris)
        out = np.full(len(tris), np.inf)
        out[ok] = mdl.cost[pos[ok]]
        return out

    def energy(self) -> float:
        p = self.p
        used = set(np.unique(self.lab).tolist()) - {-1}
        smooth = p.edge_w[self.lab[p.ei] != self.lab[p.ej]].sum()
        return float(self.cur.sum() + smooth + sum(self.models[k].h for k in used))

    def expand(self, a: int) -> bool:
        p, lab = self.p, self.lab
        mdl = self.models[a]
        A = mdl.idx[lab[mdl.idx] != a]
        if len(A) == 0:
            return False
        n = len(A)
        loc = np.full(p.m, -1, np.int64)
        loc[A] = np.arange(n)
        e0 = self.cur[A].copy()
        e1 = mdl.cost[np.searchsorted(mdl.idx, A)].copy()
        li, lj, we = lab[p.ei], lab[p.ej], p.edge_w
        ia, ja = loc[p.ei], loc[p.ej]
        # one end in A, the other fixed
        for mine, other_l, sel in ((ia, lj, (ia >= 0) & (ja < 0)), (ja, li, (ja >= 0) & (ia < 0))):
            k = mine[sel]
            np.add.at(e0, k, we[sel] * (lab[A][k] != other_l[sel]))
            np.add.at(e1, k, we[sel] * (other_l[sel] != a))
        both = (ia >= 0) & (ja >= 0)
        i, j, w = ia[both], ja[both], we[both]
        A00 = w * (li[both] != lj[both])
        B01 = w * (li[both] != a)
        C10 = w * (lj[both] != a)
        np.add.at(e1, i, C10 - A00)  # x_i term
        np.add.at(e0, i, 0.0)
        np.add.at(e1, j, 0.0 - C10)  # x_j term (D11 = 0)
        pw = B01 + C10 - A00
        x = _min_cut(n, e0, e1, i, j, np.maximum(pw, 0.0))
        if not x.any():
            return False
        new = lab.copy()
        new[A[x]] = a
        return self._accept(new)

    def _accept(self, new: np.ndarray) -> bool:
        old_lab, old_cur = self.lab, self.cur
        e_old = self.energy()
        changed = np.flatnonzero(new != old_lab)
        cur = old_cur.copy()
        for k in np.unique(new[changed]):
            tr = changed[new[changed] == k]
            cur[tr] = self._cost_of(int(k), tr)
        if not np.all(np.isfinite(cur)):
            return False
        self.lab, self.cur = new, cur
        if self.energy() < e_old - 1e-9:
            return True
        self.lab, self.cur = old_lab, old_cur
        return False

    def drop_labels(self) -> int:
        """Remove a label when giving its triangles to their best neighbouring label (or the
        outlier label) lowers the energy."""
        p, n_drop = self.p, 0
        used = [int(k) for k in np.unique(self.lab) if k >= 0]
        used.sort(key=lambda k: float(p.w[self.lab == k].sum()))
        for k in used:
            tris = np.flatnonzero(self.lab == k)
            if len(tris) == 0:
                continue
            nb = np.unique(self.lab[self.p.ctx.neighbors(tris)])
            best = np.full(len(tris), -1, np.int64)
            bc = p.w_out[tris].copy()
            for o in nb:
                if o == k or o < 0:
                    continue
                c = self._cost_of(int(o), tris)
                better = c < bc
                best[better], bc[better] = o, c[better]
            new = self.lab.copy()
            new[tris] = best
            if self._accept(new):
                n_drop += 1
        return n_drop

    def refit(self) -> None:
        for k in [int(k) for k in np.unique(self.lab) if k >= 0]:
            if self.models[k].kind == "bspline":
                continue  # kept as proposed (a refit is a new freeform fit)
            tris = np.flatnonzero(self.lab == k)
            m = self.p.fit(None, tris)  # the simplest type on its triangles
            if m is None:
                m = self.p.fit(self.models[k].kind, tris)
            if m is None:
                continue
            old = self.models[k]
            self.models[k] = m
            cur = self._cost_of(k, tris)
            if not np.all(np.isfinite(cur)):
                self.models[k] = old  # keep the model that explains all of its triangles
                continue
            self.cur[tris] = cur

    def labels_and_fits(self):
        """Connected regions of equal label; (labels, kinds, fits) as ``find_regions``."""
        p = self.p
        same = self.lab[p.ei] == self.lab[p.ej]
        g = sp.coo_matrix((np.ones(same.sum()), (p.ei[same], p.ej[same])), shape=(p.m, p.m))
        reg = connected_components(g, directed=False)[1]
        kinds, fits = {}, {}
        for r in range(reg.max() + 1):
            k = int(self.lab[np.flatnonzero(reg == r)[0]])
            if k < 0:
                kinds[r] = "freeform"
            else:
                mdl = self.models[k]
                kinds[r] = mdl.kind
                fits[r] = (mdl.kind, mdl.params)
        return reg, kinds, fits


# ---------------------------------------------------------------- proposals ----------------------
def _graph(prob: Problem, blocked: np.ndarray):
    t = prob.table.tri[~blocked]
    g = sp.coo_matrix((np.ones(len(t)), (t[:, 0], t[:, 1])), shape=(prob.m, prob.m)).tocsr()
    return g + g.T


def _seeds(prob: Problem, tris: np.ndarray, k: int) -> list[int]:
    """Farthest-point seeds among ``tris`` (centroids)."""
    C = prob.cen[tris]
    seeds = [int(tris[0])]
    d = np.linalg.norm(C - prob.cen[seeds[0]], axis=1)
    for _ in range(k - 1):
        if d.max() <= 0:
            break
        s = int(tris[np.argmax(d)])
        seeds.append(s)
        d = np.minimum(d, np.linalg.norm(C - prob.cen[s], axis=1))
    return seeds


def grow(prob: Problem, g, seed: int, allowed: np.ndarray, start: int = 6):
    """The largest breadth-first patch around ``seed`` (inside ``allowed``) that one surface
    of the seed patch's type still holds within the tolerance, doubling the patch size.
    Returns (model, patch) or (None, empty)."""
    order = breadth_first_order(g, seed, directed=False, return_predecessors=False)
    order = order[allowed[order]]
    if len(order) < 3:
        return None, order[:0]
    best, patch, size = None, order[:0], min(start, len(order))
    kind = None
    while True:
        mdl = prob.fit(kind, order[:size], None if best is None else best.params)
        if mdl is None and best is not None:  # the type is decided at the largest pure
            # scale: cold, then any type (a 6-facet seed of a torus fits a cylinder too)
            mdl = prob.fit(kind, order[:size]) or prob.fit(None, order[:size])
        if mdl is None:
            break
        best, patch, kind = mdl, order[:size], mdl.kind
        if size >= len(order):
            break
        size = min(2 * size, len(order))
    return best, patch


def _grown(prob: Problem, g, tris: np.ndarray, k: int) -> list[Model]:
    """Models grown from farthest-point seeds of ``tris``; a seed inside an earlier grown
    patch is skipped (not one merely explained elsewhere by that patch's surface)."""
    allowed = np.zeros(prob.m, bool)
    allowed[tris] = True
    out = []
    covered = np.zeros(prob.m, bool)
    for s in _seeds(prob, tris, k):
        if covered[s]:
            continue
        mdl, patch = grow(prob, g, s, allowed)
        covered[patch] = True
        if mdl is not None:
            out.append(mdl)
    return out


def grow_bspline(prob: Problem, g, seed: int, allowed: np.ndarray) -> Model | None:
    """The largest breadth-first patch around ``seed`` (inside ``allowed``) that one open
    B-spline holds, doubling from ``MIN_BSPLINE_TRIS``: freeform proposals at the scale of the
    face, where a whole region (wrapped around a profile) has no one-to-one parametrisation."""
    order = breadth_first_order(g, seed, directed=False, return_predecessors=False)
    order = order[allowed[order]]
    size, best = MIN_BSPLINE_TRIS, None
    while size <= len(order):
        mdl = prob.fit_bspline(order[:size])
        if mdl is None:
            break
        best = mdl
        if size == len(order):
            break
        size = min(2 * size, len(order))
    return best


def _grown_bsplines(prob: Problem, g, tris: np.ndarray, explained: np.ndarray) -> list[Model]:
    """Grown B-spline proposals from seeds among the triangles no exact analytic proposal
    holds (an analytic fit within the data scale), farthest first."""
    rest = tris[~explained[tris]]
    if len(rest) < MIN_BSPLINE_TRIS:
        return []
    allowed = np.zeros(prob.m, bool)
    allowed[tris] = True
    out, covered = [], np.zeros(prob.m, bool)
    for s in _seeds(prob, rest, 4):
        if covered[s]:
            continue
        mdl = grow_bspline(prob, g, s, allowed)
        if mdl is not None:
            out.append(mdl)
            covered[mdl.idx] = True
    return out


def _n_seeds(n: int, cap: int) -> int:
    """Seeds for a region of n triangles: one per dozen, at least four."""
    return int(min(cap, max(4, n // 12)))


def propose(prob: Problem, part: Partition, regions: np.ndarray, blocked: np.ndarray) -> int:
    """Models of whole regions (the simplest accepted type) or of patches grown inside them."""
    added = 0
    g = _graph(prob, blocked)
    for r in np.unique(regions):
        tris = np.flatnonzero(regions == r)
        mdl = prob.fit(None, tris)
        if mdl is not None:
            added += part.add(mdl) is not None
            continue
        n = len(tris)
        if n < 6:
            continue
        explained = np.zeros(prob.m, bool)
        for mdl in _grown(prob, g, tris, _n_seeds(n, 40)):
            added += part.add(mdl) is not None
            explained[mdl.idx] = True
        # a freeform surface for the whole region and for what no analytic proposal explains:
        # both compete (which one is right is the open analytic / freeform ambiguity, report 27)
        rest = tris[~explained[tris]]
        for sub in (tris, rest) if len(rest) < len(tris) else (tris,):
            if len(sub) >= MIN_BSPLINE_TRIS:
                added += part.add(prob.fit_bspline(sub)) is not None
        exact = np.zeros(prob.m, bool)  # held by an analytic proposal at the data scale
        for mdl in part.models.values():
            if mdl.kind != "bspline" and mdl.rms <= prob.sigma0:
                exact[mdl.idx] = True
        for mdl in _grown_bsplines(prob, g, tris, exact):
            added += part.add(mdl) is not None
    return added


def propose_bad(prob: Problem, part: Partition, blocked: np.ndarray) -> int:
    """Patches where triangles are unexplained (outlier label) or poorly explained."""
    bad = np.flatnonzero((part.lab < 0) | (part.cur > 0.5 * prob.w_out))
    if len(bad) < 6:
        return 0
    g = _graph(prob, blocked)
    sub = np.zeros(prob.m, bool)
    sub[bad] = True
    t = prob.table.tri
    keep = sub[t[:, 0]] & sub[t[:, 1]] & ~blocked
    gg = sp.coo_matrix((np.ones(keep.sum()), (t[keep, 0], t[keep, 1])), shape=(prob.m, prob.m))
    comp = connected_components(gg, directed=False)[1]
    added = 0
    for c in np.unique(comp[bad]):
        tris = bad[comp[bad] == c]
        if len(tris) < 6:
            continue
        got = _grown(prob, g, tris, _n_seeds(len(tris), 24))
        for mdl in got:
            added += part.add(mdl) is not None
        if len(tris) >= MIN_BSPLINE_TRIS and not any(len(m.idx) >= 0.5 * len(tris) for m in got):
            added += part.add(prob.fit_bspline(tris)) is not None
    return added


def _copy(part: Partition) -> Partition:
    out = Partition(part.p)
    out.models = dict(part.models)
    out.next_id = part.next_id
    return out


def _optimise(prob: Problem, part: Partition, blocked: np.ndarray):
    """Expansions, label removal, refits and re-proposals until the energy settles."""
    hist = [part.energy()]
    for _outer in range(MAX_OUTER):
        for _sweep in range(2):
            changed = 0
            for k in list(part.models):
                changed += part.expand(k)
            if not changed:
                break
        part.drop_labels()
        part.refit()
        hist.append(part.energy())
        if prob.fits_done >= FIT_BUDGET:
            break
        added = propose_bad(prob, part, blocked)
        if added == 0 and len(hist) > 2 and hist[-2] - hist[-1] < 1e-3 * abs(hist[-2]):
            break
    return part, hist


def partition(
    table,
    tol: float,
    cap: float | None,
    regions: np.ndarray,
    strength: np.ndarray,
    quantisation_mm: float = 0.0,
) -> tuple[Partition, dict]:
    """Global partition starting from proposal ``regions`` (cut components). No wall-clock
    deadline: the loops are bounded by structure and the proposals by ``FIT_BUDGET`` fits, so
    the result depends on the mesh only, never on the machine's load."""
    t0 = time.perf_counter()
    prob = Problem(table, tol, cap, strength, quantisation_mm)
    part = Partition(prob)
    blocked = strength >= 0.5  # sharp and tangent evidence: patches do not cross it
    final = []
    info = {"proposed": propose(prob, part, regions, blocked)}
    # analytic surfaces are kept where they fit the data (the product rule): a B-spline may not
    # explain a triangle an exact analytic proposal explains (exact: at the data's scale, the
    # coordinate quantisation; no reliable automatic noise scale for scans yet: report 27)
    prob.exact_cover = np.zeros(prob.m, bool)
    for mdl in part.models.values():
        if mdl.kind != "bspline" and mdl.rms <= EXACT_SIGMAS * prob.sigma0:
            prob.exact_cover[mdl.idx] = True
    for mdl in part.models.values():
        if mdl.kind == "bspline":
            prob.evaluate(mdl, mdl.near)
    info["sigma0"] = prob.sigma0
    info["propose_s"] = time.perf_counter() - t0
    # alpha-expansion is a local search: it is run from two starts and the lower energy kept
    # (the merged regions with their models; every proposal on the triangles it explains,
    # larger proposals last so that they hold their own region)
    starts = []
    a = _copy(part)
    ids = {id(m): k for k, m in a.models.items()}
    for tris, mdl in final:
        k = ids.get(id(mdl)) if mdl is not None else None
        if k is not None:
            mine = tris[np.isin(tris, a.models[k].idx)]
            a.lab[mine] = k
            a.cur[mine] = a._cost_of(k, mine)
    starts.append(a)
    b = _copy(part)
    for k in sorted(b.models, key=lambda k: len(b.models[k].idx)):
        mdl = b.models[k]
        b.lab[mdl.idx] = k
        b.cur[mdl.idx] = mdl.cost
    starts.append(b)
    runs = [_optimise(prob, s, blocked) for s in starts]
    part, hist = min(runs, key=lambda r: r[0].energy())
    info["start_energies"] = [round(r[0].energy(), 1) for r in runs]
    info.update(energy=hist, models=len(part.models), fits=prob.fits_done,
                seconds=time.perf_counter() - t0)
    return part, info
