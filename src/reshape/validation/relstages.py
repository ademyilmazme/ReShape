"""The stages of the relative S4 check (``selfint_rel``) before its exact stages: non-adjacent
pairs, adjacent pairs and faces, decided from motion bounds and base samples (moved from
``selfint_rel``; 1.5: exact local bounds, ``localbound``, come first and replace estimates where
they can).

Bases (reported per component, never upgraded): ``exact`` (boxes, control hulls, exact motion
bounds, analytic faces by type), ``kernel_distance`` (the kernel's face distance on the base, a
numerical global minimisation, with an exact motion bound), ``estimated`` (sampled).
"""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.spatial import cKDTree

from .hullsep import CLEAR as HCLEAR
from .motion import CarriedSamples, band_lipschitz, face_fold_test
from .selfint import _wedge_min, component_check

SAFETY = 1.5  # factor on sampled Lipschitz estimates
# R7: kernel face distances by count (1.2: by wall time, 20 s / 30 s; about 70 ms a query)
KD_SOFT_QUERIES = 250  # kernel face distances per check (then carried samples, estimated)
KD_HARD_QUERIES = 400  # P5.1b: no kernel query after this, also for pairs that may touch
CELL_CHEAP_WORK = 2_000  # 1.5: first cell branch and bound of a pair (result hulls only)
CELL_KD_WORK = 20_000  # ... with the kernel distance and the local motion bound
CELL_STAGE_WORK = 3_000_000  # all cell branch and bounds of one check
ADDITIVE_REL = 0.1  # an exact Lipschitz bound is used when its additive error is below this * cm


def pair_eps(rel, res_tol: dict, edges: list[int], glob: float) -> float:
    if not edges:
        return glob
    rid, bid = rel.base.index.edges, rel.cache["tol"]
    return 2.0 * max(res_tol.get(rid[e], 0.0) + bid.get(rid[e], 0.0) for e in edges)


def exact_lip(LB, k: int, cm: float) -> tuple[float, float] | None:
    """``(L, additive)`` of face k when an exact bound with a small additive error is known; the
    judged face may lie ``slack`` from the image of the base face (a kept face's boundary, the
    STEP round trip's deviation), which joins the additive error twice."""
    if LB is None:
        return None
    L, info = LB.lipschitz(k)
    add = float(info.get("additive_mm", 0.0)) + 2.0 * float(LB.slack[k])
    if not math.isfinite(L) or add > ADDITIVE_REL * cm:
        return None
    return L, add


def adjacent_test(rel, S, i, j, d, L, eps, p, M: CarriedSamples, PB=None, Lpts=None, LB=None):
    """Relative adjacent-pair test on the base samples (estimated); ``(clear, reason, info)``.
    Far samples (outside the near-edge band) must stay apart after the motion: by the pairwise
    relative-motion bound (``PairBound``, Q = I then Kabsch), 1.5: then by the exact local bound
    of the cells holding each sample pair (``LB.sample_delta``), or by the carried samples;
    inside the band the wedge condition decides, with the exact Lipschitz bound of both faces
    when known (``LB``: 3D, poles included; its additive error joins ``eps``), else the estimate
    over the band samples (radius ``rho + 2 h``) times ``SAFETY``."""
    c = rel.cache
    pair_edges, pair_vertices = c["adj"]
    A, B = S[i], S[j]
    key = (i, j)
    if key not in c["edge_pts"]:
        spacing = 0.25 * min(A.h_cov, B.h_cov)
        pts = [c["geo"].edge_points(e, spacing) for e in pair_edges.get(key, [])]
        if not pts:
            pts = [np.asarray(v).reshape(1, 3) for v in pair_vertices[key]]
        c["edge_pts"][key] = np.vstack(pts)
    E = c["edge_pts"][key]
    et = cKDTree(E)
    rho = p.rho_h * max(A.h_cov, B.h_cov)
    rads = {k: et.query(S[k].pts) for k in (i, j)}
    Lm = SAFETY * max(band_lipschitz(Lpts, k, rads[k][0], rho + 2.0 * S[k].h_cov, L[k])
                      for k in (i, j))  # fmt: skip
    lip_basis = "estimated"
    dsum = d[i] + d[j]
    spread = []
    for (si, s), (oi, o) in (((i, A), (j, B)), ((j, B), (i, A))):
        r, ix = rads[si]
        far = r >= rho + s.h_cov
        if far.any():
            dd, io = o.tree.query(s.pts[far])
            bad = dd - s.h_cov - o.h_cov - dsum < p.clear_margin
            if bad.any() and PB is not None:
                dsum = min(dsum, PB.bound(i, j))
                bad = dd - s.h_cov - o.h_cov - dsum < p.clear_margin
                if bad.any():
                    dsum = min(dsum, PB.bound(i, j, rigid=True))
                    bad = dd - s.h_cov - o.h_cov - dsum < p.clear_margin
            if bad.any() and LB is not None:
                fs = np.flatnonzero(far)[bad]
                dl = LB.sample_delta(si, s.uv[fs], oi, o.uv[io[bad]])
                if dl is not None:
                    bad[np.flatnonzero(bad)] = dd[bad] - s.h_cov - o.h_cov - dl < p.clear_margin
            if bad.any():
                sel = np.flatnonzero(far)[bad]
                g = M.gap(si, oi, sel)
                if g is None or g < p.clear_margin:
                    return False, "far samples closer than the clear margin after the motion", {}
        band = ~far
        if band.any():
            ne = s.nrm[s.tree.query(E)[1]]  # normal at the edge samples
            nb, nn = s.nrm[band], ne[ix[band]]
            ok = np.isfinite(nb).all(1) & np.isfinite(nn).all(1)
            cosang = np.clip(np.einsum("ij,ij->i", nb[ok], nn[ok]), -1, 1)
            spread.append(float(np.degrees(np.arccos(cosang)).max()) if ok.any() else 180.0)
    if not spread:
        return True, "", {"near_band": "empty"}
    if pair_edges.get(key):
        wedge = _wedge_min(A, B, E)
        if wedge is None:
            return False, "wedge angle not measurable", {}
        alpha = wedge - sum(spread)
        cfac = math.sin(math.radians(max(alpha, 0.0)) / 2.0) / math.sqrt(2.0)
        info = {"wedge_deg": wedge, "band_normal_spread_deg": spread, "alpha_eff_deg": alpha}
        if alpha < p.wedge_min_deg:
            return False, f"effective wedge {alpha:.2f} deg", info
    else:  # vertex only: sampled ratio |x - y| / (|x - v| + |y - v| + |v_x - v_y|)
        ratios = []
        for s, o in ((A, B), (B, A)):
            r, ix = rads[s.k]
            band = r < rho + s.h_cov
            if not band.any():
                continue
            dd, iy = o.tree.query(s.pts[band])
            ry, iyE = et.query(o.pts[iy])
            den = r[band] + ry + np.linalg.norm(E[ix[band]] - E[iyE], axis=1)
            keep = den > 2.0 * (s.h_cov + o.h_cov)
            if keep.any():
                ratios.append(float(((dd[keep] - s.h_cov - o.h_cov) / den[keep]).min()))
        cfac = 0.8 * min(ratios) if ratios else 1.0
        info = {"vertex_ratio": cfac}
    band_w = (eps + p.clear_margin) / (cfac - Lm) if cfac > Lm else math.inf
    if band_w > rho:  # 1.5: the exact bound of both faces (3D, poles included) may decide
        ex = [exact_lip(LB, k, p.clear_margin) for k in (i, j)]
        if all(x is not None for x in ex) and max(x[0] for x in ex) < cfac:
            Lm, lip_basis = max(x[0] for x in ex), "exact"
            band_w = (eps + sum(x[1] for x in ex) + p.clear_margin) / (cfac - Lm)
    info["lipschitz_basis"] = lip_basis
    if cfac <= Lm:
        return False, f"wedge factor {cfac:.3g} <= Lipschitz bound {Lm:.3g}", info
    info["contact_band_mm"], info["c"], info["L"], info["near_band_mm"] = band_w, cfac, Lm, rho
    if band_w > rho:  # the possible contact must stay inside the near-edge band
        return False, f"wedge contact band {band_w:.3g} mm wider than the near band", info
    return True, "", info


def sample_gap(rel, S, i: int, j: int) -> tuple[float, float]:
    """``(ub, lb)``: closest pair of base samples of faces i and j (an upper bound of the base
    distance: the samples lie on the faces) and that minus both cover radii (sampled lower
    bound, frozen-rule assumption). Cached."""
    c = rel.cache.setdefault("sample_gap", {})
    if (i, j) not in c:
        a, b = S[i], S[j]
        if len(a.pts) > len(b.pts):
            a, b = b, a
        ub = float(b.tree.query(a.pts)[0].min())
        c[(i, j)] = (ub, ub - a.h_cov - b.h_cov)
    return c[(i, j)]


def steep_faces(rel, L: np.ndarray, S, LB=None) -> list[dict]:
    """Faces whose sampled Lipschitz estimate is >= 0.5 (evidence for the morph, P5.1b), with
    the exact bound where one is known (1.5)."""
    types = rel.reference.index.surface_types
    out = []
    for k in np.argsort(-L)[:60]:
        if not L[k] >= 0.5:
            break
        exact = LB.lipschitz(int(k))[0] if LB is not None else math.inf
        out.append({"face": int(k) + 1, "id": rel.base.index.faces[k], "type": types[k],
                    "lipschitz": float(L[k]),
                    "lipschitz_exact": float(exact) if math.isfinite(exact) else None,
                    "extent_mm": (float(np.ptp(S[k].pts, axis=0).max())
                                  if S is not None and k in S else None)})  # fmt: skip
    return out


def ref_components(rel, faces, pairs, p, cancel) -> dict:
    """Frozen rule on the base for undecided adjacent pairs and faces (cached per component;
    levels escalate per component; time cap 60 s)."""
    c = rel.cache.setdefault("ref_components", {})
    need_f = [k for k in faces if ("face", k) not in c]
    need_p = [ij for ij in pairs if ("pair", *ij) not in c]
    if need_f or need_p:
        c.update(component_check(rel.base, need_f, need_p, p, cancel_check=cancel))
    return {key: c[key] for key in [("face", k) for k in faces] + [("pair", *ij) for ij in pairs]}


# -- non-adjacent pairs ------------------------------------------------------------------------


def _cells_pair(LB, i, j, cm, d_ref, cap, counts) -> str | None:
    """1.5: cell branch and bound of two morphed faces (``localbound``); the basis or None."""
    if LB is None or counts["cell_work"] >= CELL_STAGE_WORK:
        return None
    if LB.cells(i) is None or LB.cells(j) is None:
        return None
    st, info = LB.pair(i, j, cm, d_ref, min(cap, CELL_STAGE_WORK - counts["cell_work"]))
    counts["cell_work"] += int(info.get("work", 0))
    if st != HCLEAR:
        return None
    return "kernel_distance" if info.get("extra_closed") else "exact"


def nonadjacent_stage(rel, ref, motion, S, PB, LB, M_fn, br, bb, nbr, p, cancel, dref_fn):
    """Non-adjacent pairs (no shared edge or vertex), in order: result face boxes (exact); base
    boxes minus the motion bounds (exact for morphed faces, else estimated); 1.5: the cells of
    two morphed faces, result control hulls (exact); the kernel distance on the base minus the
    pairwise bound (``kernel_distance``), then minus the local cell bound (B&B: ``exact`` or
    ``kernel_distance``); the sampled base gap (estimated); the carried samples (estimated).
    Returns ``(counts, undecided, contacts, margins, decided)``, ``decided[(i, j)] = basis``
    for the non-box decisions."""
    d, basis = motion.delta, motion.basis
    exact = np.array([b == "exact" for b in basis])
    n = len(d)
    cm = p.clear_margin
    counts = {"box_result": 0, "box_motion_exact": 0, "box_motion_estimated": 0,
              "cells_exact": 0, "cells_kernel_distance": 0, "cell_work": 0,
              "kernel_distance_motion_exact": 0, "kernel_distance_motion_estimated": 0,
              "reference_contacts": 0, "undecided": 0, "kernel_budget_skipped": 0,
              "kernel_skipped_cannot_decide": 0, "rigid_fit_used": 0,
              "sample_gap_motion_estimated": 0, "mapped_samples_estimated": 0}  # fmt: skip
    decided: dict[tuple[int, int], str] = {}
    cand: list[tuple[float, int, int]] = []
    for i in range(n):
        cancel()
        js = np.arange(i + 1, n)
        if not len(js):
            continue
        mask = np.ones(len(js), bool)
        for j in nbr.get(i, ()):
            mask[j - i - 1] = False
        js = js[mask]
        g_res = np.linalg.norm(np.maximum(np.maximum(br[js, 0] - br[i, 1], br[i, 0] - br[js, 1]),
                                          0.0), axis=1)  # fmt: skip
        g_base = np.linalg.norm(np.maximum(np.maximum(bb[js, 0] - bb[i, 1], bb[i, 0] - bb[js, 1]),
                                           0.0), axis=1)  # fmt: skip
        c1 = g_res >= cm
        counts["box_result"] += int(c1.sum())
        c2 = ~c1 & (g_base - d[i] - d[js] >= cm)
        for t in np.flatnonzero(~c1 & ~c2 & (g_base >= cm)):  # pairwise bound (P5.1b)
            j = int(js[t])
            if g_base[t] - PB.bound(i, j) >= cm:
                c2[t] = True
            elif exact[i] and exact[j] and g_base[t] - PB.bound(i, j, rigid=True) >= cm:
                c2[t] = True
                counts["rigid_fit_used"] += 1
        ex2 = exact[i] & exact[js]
        counts["box_motion_exact"] += int((c2 & ex2).sum())
        counts["box_motion_estimated"] += int((c2 & ~ex2).sum())
        rest = ~c1 & ~c2
        cand += [(float(g), i, int(j)) for g, j in zip(g_base[rest], js[rest], strict=True)]
    # 1.5: control hulls of the result cells of two morphed faces, before any kernel query
    left = []
    for g, i, j in sorted(cand):
        cancel()
        b = _cells_pair(LB, i, j, cm, None, CELL_CHEAP_WORK, counts)
        if b is None:
            left.append((g, i, j))
            continue
        counts["cells_exact"] += 1
        decided[(i, j)] = b
    # kernel distances in order of the base box gap (contacts first), KD_SOFT_QUERIES. No
    # query where the base samples show that it cannot decide (their closest pair is an upper
    # bound of the base distance) and cannot be a contact (1.5: unless both faces have cells,
    # whose local bound may decide); none either for a pair with an estimated motion that the
    # sampled base gap already clears (the basis is estimated either way); after the budget
    # only pairs whose base samples could touch, none after KD_HARD_QUERIES. The others use the
    # carried samples.
    t_kd, n_kd = 0.0, 0
    und, pend, contacts, margins = [], [], [], []
    for _g, i, j in left:
        cancel()
        both = bool(exact[i] and exact[j])
        cells = LB is not None and LB.cells(i) is not None and LB.cells(j) is not None
        if (i, j) not in rel.cache["dref"] and n_kd >= KD_HARD_QUERIES:
            pend.append((i, j))
            counts["kernel_budget_skipped"] += 1
            continue
        bnd = PB.bound(i, j)  # Q = I; the Kabsch Q only where it can change the decision
        if (i, j) not in rel.cache["dref"] and S is not None:
            ub, lb = sample_gap(rel, S, i, j)
            if both and ub - bnd < cm <= ub:
                bnd = PB.bound(i, j, rigid=True)
            if ub - bnd < cm and lb >= cm and not cells:
                pend.append((i, j))
                counts["kernel_skipped_cannot_decide"] += 1
                continue
            if not both and lb - bnd >= cm:
                counts["sample_gap_motion_estimated"] += 1
                decided[(i, j)] = "estimated"
                continue
            if n_kd >= KD_SOFT_QUERIES and lb >= cm:
                pend.append((i, j))
                counts["kernel_budget_skipped"] += 1
                continue
        tq = time.perf_counter()
        n_kd += (i, j) not in rel.cache["dref"]
        dr = dref_fn(i, j)
        t_kd += time.perf_counter() - tq
        if dr is None:
            und.append((i, j))
            continue
        if dr < cm:
            contacts.append({"pair": [rel.base.index.faces[i], rel.base.index.faces[j]],
                             "faces": [i + 1, j + 1], "d_ref_mm": dr,
                             "delta_pair_mm": bnd})  # fmt: skip
            und.append((i, j))  # and examined further, by region (S4-A)
            continue
        if both and dr - bnd < cm <= dr:
            bnd = PB.bound(i, j, rigid=True)
        m = dr - bnd
        if m >= cm:
            key = "kernel_distance_motion_exact" if both else "kernel_distance_motion_estimated"
            counts[key] += 1
            decided[(i, j)] = "kernel_distance" if both else "estimated"
            margins.append(m)
            continue
        b = _cells_pair(LB, i, j, cm, dr, CELL_KD_WORK, counts) if cells else None
        if b is not None:
            counts["cells_" + b] += 1
            decided[(i, j)] = b
            continue
        pend.append((i, j))
    counts["kernel_distance_seconds"] = t_kd
    counts["kernel_distance_queries_new"] = n_kd
    M = M_fn()
    for i, j in pend:
        g = M.gap(i, j) if M is not None else None
        if g is not None and g >= cm:
            counts["mapped_samples_estimated"] += 1
            decided[(i, j)] = "estimated"
        else:
            und.append((i, j))
    counts["reference_contacts"] = len(contacts)
    counts["undecided"] = len(und)
    return counts, und, contacts, margins, decided


# -- adjacent pairs and faces ------------------------------------------------------------------


def adjacent_stage(rel, S, adjacent, d, L, p, M, PB, Lpts, LB, res_tol, glob, cancel):
    """The sampled wedge test (``adjacent_test``, estimated) of every adjacent pair."""
    pair_edges = rel.cache["adj"][0]
    info = {"total": len(adjacent), "clear": 0, "undecided": 0, "reasons": {},
            "lipschitz_exact": 0}  # fmt: skip
    und: list[tuple[int, int]] = []
    band_max, worst = 0.0, None
    for i, j in sorted(adjacent):
        cancel()
        if S is None:
            ok, why, inf = False, "no base samples", {}
        else:
            eps = pair_eps(rel, res_tol, pair_edges.get((i, j), []), glob)
            ok, why, inf = adjacent_test(rel, S, i, j, d, L, eps, p, M, PB, Lpts, LB)
        info["lipschitz_exact"] += inf.get("lipschitz_basis") == "exact"
        if ok:
            info["clear"] += 1
            if inf.get("contact_band_mm", 0.0) > band_max:
                band_max, worst = inf["contact_band_mm"], (i + 1, j + 1)
        else:
            und.append((i, j))
            key = " ".join(why.split(" ")[:2])
            info["reasons"][key] = info["reasons"].get(key, 0) + 1
    info["contact_band_max_mm"], info["contact_band_worst_pair"] = band_max, worst
    return info, und


def face_stage_early(rel, S, L, p, plane, M, LB, res_geo, ref_geo, cancel):
    """Within-face decisions before the exact stage: (1) the result face is an analytic
    surface embedded by type (``SIGeometry.analytic_embedded``, the frozen rule's own rule):
    ``exact``; (2) 1.5: the reference face is, and the exact Lipschitz bound of the motion on it
    is below 1 (``LB``): the morph is bi-Lipschitz there, ``|x' - y'| >= (1 - L)|x - y| - add``,
    so the result face is an embedding of it: ``exact``; (3) the sampled fold test
    (``face_fold_test``, estimated; local injectivity from the exact bound when known)."""
    n = len(L)
    info = {"total": n, "clear": 0, "undecided": 0, "reasons": {}, "exact_type": 0,
            "exact_relative": 0, "estimated": 0}  # fmt: skip
    und: list[int] = []
    decided: dict[int, str] = {}
    for k in range(n):
        cancel()
        if res_geo is not None and res_geo.analytic_embedded(k):
            info["exact_type"] += 1
            decided[k] = "exact"
            continue
        if ref_geo is not None and LB is not None and ref_geo.analytic_embedded(k):
            ex = exact_lip(LB, k, p.clear_margin)
            if ex is not None and ex[0] < 1.0:
                # an additive error leaves points closer than add / (1 - L) unproven, and a fold
                # that small would be missed. Below the touch distance the rule itself tells
                # no two points apart; above it the bound is an estimate (S4-A)
                exact = ex[1] <= p.touch * (1.0 - ex[0])
                info["exact_relative" if exact else "estimated"] += 1
                decided[k] = "exact" if exact else "estimated"
                continue
        if S is None:
            ok, why = False, "no base samples"
        else:
            ok, why = face_fold_test(S, k, L, p.clear_margin, plane, M, SAFETY)
            if not ok and why.startswith("Lipschitz") and LB is not None:
                ex = exact_lip(LB, k, p.clear_margin)
                if ex is not None and ex[0] < 1.0:
                    ok, why = face_fold_test(S, k, L, p.clear_margin, plane, M, SAFETY, ex[0])
        if ok:
            info["estimated"] += 1
            decided[k] = "estimated"
        else:
            und.append(k)
            info["reasons"][why[:40]] = info["reasons"].get(why[:40], 0) + 1
    info["clear"] = len(decided)
    return info, und, decided


__all__ = ["KD_HARD_QUERIES", "KD_SOFT_QUERIES", "SAFETY", "adjacent_stage", "adjacent_test",
           "exact_lip", "face_stage_early", "nonadjacent_stage", "pair_eps", "ref_components",
           "sample_gap", "steep_faces"]  # fmt: skip
