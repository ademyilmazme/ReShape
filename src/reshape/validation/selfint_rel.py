"""S4 relative to the reference (P5.1, decision D2).

S4 := the morph introduces no self-interference relative to a BRepCheck-valid reference. The
reference's own self-contacts are reported, not required to be clear. Components (faces of the
result in the reference order; the *base* is the shape the result's faces are images of: the
``NurbsConvert`` copy of the reference for the morph, the in-memory result for its STEP round
trip):

- **similarity** (affine exact path): a rigid or similarity map with positive determinant is
  injective, so it adds no self-interference (exact, nothing measured);
- **pairwise motion bound** (P5.1b, ``motion.PairBound``): ``|D_f(x) - D_g(y)| <= delta_fg =
  max_ij |dP^f_i - dP^g_j|`` for morphed B-spline faces (convex combination of pole
  differences; maximum over hull vertices), also with ``Q P'_i - P_i`` for a rigid ``Q`` (Kabsch
  fit of both faces' poles; distances are rigid-invariant), plus the measured refinement
  deviation and ``slack``: exact; ``delta_fg <= delta_f + delta_g``. Kept analytic faces:
  displacement samples, estimated;
- **non-adjacent pairs** (no shared edge or vertex), in order: (1) result face boxes (geometry,
  not mesh: closed form / convex hull of poles) apart by ``clear_margin`` (exact); (2) base face
  boxes minus ``delta_fg`` apart by ``clear_margin`` (exact when both faces are morphed
  B-splines, else estimated); (3) ``d_ref - delta_fg >= clear_margin`` with ``d_ref`` the kernel
  face distance on the base (``BRepExtrema_DistShapeShape``, the frozen rule's "exact
  distance": a numerical global minimisation, not a certified bound): basis
  ``kernel_distance`` (``estimated`` if a face motion is estimated). No kernel query when the
  closest base sample pair (an upper bound of ``d_ref``) shows that (3) cannot hold and the
  sampled lower bound rules out a contact, nor when a face motion is estimated and the sampled
  base gap minus ``delta_fg`` clears the pair (estimated either way). Pairs with ``d_ref <
  clear_margin`` are **reference
  contacts**: excluded from the verdict, listed, and warned;
- **adjacent pairs** (shared edge or vertex) and **within-face folding**, ``estimated``: on
  level-0 samples of the base (frozen-rule sampling, cover radius ``h``), far samples must stay
  apart after the motion (``d - h_s - h_o - delta_fg >= clear_margin``, or by the carried
  samples); near the shared edge the dihedral (wedge) angle ``alpha`` measured from sample
  normals, less the normal spread inside the band, must give ``sin(alpha / 2) / sqrt(2) > L``
  with ``L`` taken over the band samples (radius ``rho + 2 h``; the bound only uses ``|D(x) -
  D(e)|`` for x in the band, e on the edge): then the faces only meet within the band ``(eps +
  clear_margin) / (c - L)`` of the edge (``eps`` = twice the base + result tolerances of the
  shared edges). A face is clear if ``2 L < 1`` (local injectivity) and, unless it is planar,
  its far sample pairs (frozen-rule definition) are apart by ``2 h + 2 delta + clear_margin`` in
  the base. ``L`` is the sampled Lipschitz estimate times ``SAFETY``; faces with ``L >= 0.5``
  are listed (``motion.faces_lipschitz_ge_half``);
- everything else goes to the frozen rule restricted to those faces and pairs on the result
  (``selfint.restricted_check``, sample caps and a fixed wall-clock guard; P5.1b-1.2: the
  time cap was what was left of 150 s); its verdict is used as is (a cap reached is
  ``inconclusive``), except that what it leaves open goes to the exact stages: within-face
  (``facesep``, 1.2) and face pairs (``hullsep``, 1.1).

The reference-side work (adjacency, boxes, samples, kernel distances) is cached in the context
and reused after the STEP round trip, where the measured in-memory vs re-imported deviation is
added to ``delta``.
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..core.errors import KernelError
from ..kernel import ShapeHandle, analyzer_report, entity_tolerances
from ..kernel.facegeom import face_boxes, face_distance, face_is_plane
from ..kernel.selfint import SIGeometry
from .exact import hull_after_fallback, hull_basis, hull_summary
from .motion import (
    EXACT,
    CarriedSamples,
    FaceMotion,
    PairBound,
    band_lipschitz,
    face_fold_test,
    sampled_lipschitz,
    sampled_lipschitz_pts,
)
from .selfint import (
    CLEAR,
    INCONCLUSIVE,
    INTERSECTING,
    SampleCapError,
    SIParams,
    _samples,
    _wedge_min,
    component_check,
    restricted_check,
)

SAFETY = 1.5  # factor on sampled Lipschitz estimates
REF_MAX_PTS_FACE = 8000  # reference samples per face (level 0)
REF_MAX_POINTS = 3_000_000
# R7: kernel face distances by count (1.2: by wall time, 20 s / 30 s; about 70 ms a query)
KD_SOFT_QUERIES = 250  # kernel face distances per check (then carried samples, estimated)
KD_HARD_QUERIES = 400  # P5.1b: no kernel query after this, also for pairs that may touch
SEMANTICS = ("relative (D2): the morph introduces no self-interference relative to a "
             "BRepCheck-valid reference; reference contacts are reported, not judged")  # fmt: skip


@dataclass(frozen=True, slots=True, eq=False)
class RelativeS4:
    """What S4 needs to judge a result relative to its base (built by the Mode 3 paths)."""

    kind: str  # "similarity" or "morph"
    base: ShapeHandle  # same face order as the result
    reference: ShapeHandle  # the input reference (premise: BRepCheck-valid)
    motion_fn: Callable[[], FaceMotion] | None = None
    similarity: Any = None  # 3x3 linear part of the similarity (affine path)
    extra: tuple | None = None  # (per-face extra delta, basis, note) after the round trip
    fallback_time_s: float = 150.0  # time cap of the restricted frozen-rule fallback
    cache: dict = field(default_factory=dict)
    carried: dict | None = None  # 1.1: S4 of an identical shape (STEP round trip), reused

    def motion(self) -> FaceMotion:
        if "motion" not in self.cache:
            self.cache["motion"] = self.motion_fn() if self.motion_fn else None
        m = self.cache["motion"]
        if m is not None and self.extra is not None:
            m = m.with_extra(*self.extra)
        return m

    def with_extra(self, extra: np.ndarray, basis: tuple[str, ...], note: str) -> RelativeS4:
        """Same base and cache; the judged shape lies within ``extra`` of the morph result."""
        return dataclasses.replace(self, extra=(np.asarray(extra, float), basis, note),
                                   fallback_time_s=60.0)  # fmt: skip


def rebased(base: ShapeHandle, extra: np.ndarray, basis: tuple[str, ...], note: str) -> RelativeS4:
    """Context for a shape within ``extra`` of ``base`` (round trip of a similarity result)."""
    n = len(extra)
    m = FaceMotion(np.asarray(extra, float), tuple(basis), np.zeros(n),
                   {"note": note, "delta_max_mm": float(np.max(extra, initial=0.0))},
                   slack=np.asarray(extra, float))  # fmt: skip
    return RelativeS4("morph", base, base, motion_fn=lambda: m, fallback_time_s=60.0)


# -- reference side (cached) -------------------------------------------------------------------


def _ref(rel: RelativeS4, p: SIParams) -> dict[str, Any]:
    c = rel.cache
    if "geo" not in c:
        t0 = time.perf_counter()
        c["valid"] = analyzer_report(rel.reference).valid
        c["geo"] = geo = SIGeometry(rel.base)
        c["adj"] = geo.adjacency()
        c["boxes"] = face_boxes(rel.base)
        c["plane"] = face_is_plane(rel.base)
        c["tol"] = entity_tolerances(rel.base)
        c["dref"], c["edge_pts"] = {}, {}
        c["seconds"] = time.perf_counter() - t0
    return c


def _ref_samples(rel: RelativeS4, p: SIParams) -> dict | None:
    c = rel.cache
    if "samples" not in c:
        t0 = time.perf_counter()
        pr = dataclasses.replace(p, max_pts_face=REF_MAX_PTS_FACE)
        try:
            c["samples"] = _samples(c["geo"], pr, p.h_rel * c["geo"].diag, None, REF_MAX_POINTS)
            c["samples_note"] = ""
        except (KernelError, SampleCapError) as exc:
            c["samples"] = None
            c["samples_note"] = str(getattr(exc, "issue", exc))
        c["seconds"] += time.perf_counter() - t0
    return c["samples"]


def _dref(rel: RelativeS4, i: int, j: int) -> float | None:
    d = rel.cache["dref"]
    if (i, j) not in d:
        try:
            d[(i, j)] = face_distance(rel.base, i, j)
        except KernelError:
            d[(i, j)] = None
    return d[(i, j)]


# -- components --------------------------------------------------------------------------------


def _pair_eps(rel: RelativeS4, res_tol: dict, edges: list[int], glob: float) -> float:
    if not edges:
        return glob
    rid, bid = rel.base.index.edges, rel.cache["tol"]
    return 2.0 * max(res_tol.get(rid[e], 0.0) + bid.get(rid[e], 0.0) for e in edges)


def _adjacent(rel, S, i, j, d, L, eps, p, M: CarriedSamples, PB=None, Lpts=None):
    """Relative adjacent-pair test on the base samples (estimated); ``(clear, reason, info)``.
    Far samples (outside the near-edge band) must stay apart after the motion: by the pairwise
    relative-motion bound (``PairBound``, Q = I then Kabsch) on the base sample distances, or
    by the carried samples; inside the band the wedge condition decides, with the Lipschitz
    estimate taken over the band samples (radius ``rho + 2 h``)."""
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
    dsum = d[i] + d[j]
    spread = []
    for (si, s), (oi, o) in (((i, A), (j, B)), ((j, B), (i, A))):
        r, ix = rads[si]
        far = r >= rho + s.h_cov
        if far.any():
            dd = o.tree.query(s.pts[far])[0]
            bad = dd - s.h_cov - o.h_cov - dsum < p.clear_margin
            if bad.any() and PB is not None:
                dsum = min(dsum, PB.bound(i, j))
                bad = dd - s.h_cov - o.h_cov - dsum < p.clear_margin
                if bad.any():
                    dsum = min(dsum, PB.bound(i, j, rigid=True))
                    bad = dd - s.h_cov - o.h_cov - dsum < p.clear_margin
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
    if cfac <= Lm:
        return False, f"wedge factor {cfac:.3g} <= Lipschitz estimate {Lm:.3g}", info
    band_w = (eps + p.clear_margin) / (cfac - Lm)
    info["contact_band_mm"], info["c"], info["L"], info["near_band_mm"] = band_w, cfac, Lm, rho
    if band_w > rho:  # the possible contact must stay inside the near-edge band
        return False, f"wedge contact band {band_w:.3g} mm wider than the near band", info
    return True, "", info


def _sample_gap(rel: RelativeS4, S, i: int, j: int) -> tuple[float, float]:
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


def _steep_faces(rel: RelativeS4, L: np.ndarray, S) -> list[dict]:
    """Faces whose sampled Lipschitz estimate is >= 0.5 (evidence for the morph, P5.1b)."""
    types = rel.reference.index.surface_types
    out = []
    for k in np.argsort(-L)[:60]:
        if not L[k] >= 0.5:
            break
        out.append({"face": int(k) + 1, "id": rel.base.index.faces[k], "type": types[k],
                    "lipschitz": float(L[k]),
                    "extent_mm": (float(np.ptp(S[k].pts, axis=0).max())
                                  if S is not None and k in S else None)})  # fmt: skip
    return out


def _ref_components(rel, faces, pairs, p, cancel) -> dict:
    """Frozen rule on the base for undecided adjacent pairs and faces (cached per component;
    levels escalate per component; time cap 60 s)."""
    c = rel.cache.setdefault("ref_components", {})
    need_f = [k for k in faces if ("face", k) not in c]
    need_p = [ij for ij in pairs if ("pair", *ij) not in c]
    if need_f or need_p:
        c.update(component_check(rel.base, need_f, need_p, p, cancel_check=cancel))
    return {key: c[key] for key in [("face", k) for k in faces] + [("pair", *ij) for ij in pairs]}


# -- the check ---------------------------------------------------------------------------------


def relative_check(
    result: ShapeHandle,
    rel: RelativeS4,
    params: SIParams | None = None,
    *,
    cancel_check: Callable[[], None] | None = None,
    fallback_time_s: float | None = None,
) -> dict[str, Any] | None:
    """Relative S4 of ``result``; ``None`` if a premise fails (the caller then runs the
    absolute check): reference not BRepCheck-valid, or a face count different from the base."""
    p = params or SIParams()
    cancel = cancel_check or (lambda: None)
    t0 = time.perf_counter()
    if rel.carried is not None:
        return {**rel.carried, "carried_over": rel.cache.get("carry_note", ""),
                "seconds": time.perf_counter() - t0}  # fmt: skip
    out: dict[str, Any] = {"semantics": SEMANTICS, "witnesses": [], "reasons": [],
                           "margin_mm": None, "params": p.to_dict()}  # fmt: skip
    if rel.kind == "similarity":
        valid = analyzer_report(rel.reference).valid
        det = float(np.linalg.det(np.asarray(rel.similarity, float)))
        if not valid or not det > 0.0:
            return None
        out.update(verdict=CLEAR, basis_counts={"exact": 1}, reference={"brepcheck_valid": True},
                   similarity_determinant=det,
                   how="similarity with positive determinant: injective, adds no contact",
                   seconds=time.perf_counter() - t0)  # fmt: skip
        return out
    try:
        cap = rel.fallback_time_s if fallback_time_s is None else fallback_time_s
        res = _morph_check(result, rel, p, cancel, cap, out, t0)
        if res is not None and rel.extra is None:
            rel.cache["s4_out"] = res  # reused after an identical STEP round trip
        return res
    except KernelError as exc:
        out.update(verdict=INCONCLUSIVE, reasons=[{"how": f"kernel failure: {exc.issue.message}"}],
                   seconds=time.perf_counter() - t0)  # fmt: skip
        return out


def _morph_check(result, rel, p, cancel, fallback_time_s, out, t0):
    ref = _ref(rel, p)
    if not ref["valid"] or len(result.index.faces) != len(rel.base.index.faces):
        return None
    motion = rel.motion()
    d, L, basis = motion.delta, motion.lipschitz, motion.basis
    exact = np.array([b == EXACT for b in basis])
    n = len(d)
    t1 = time.perf_counter()
    pair_edges, pair_vertices = ref["adj"]
    adjacent = set(pair_edges) | set(pair_vertices)
    nbr: dict[int, set[int]] = {}
    for i, j in adjacent:
        nbr.setdefault(i, set()).add(j)
    br, bb = face_boxes(result), ref["boxes"]
    t2 = time.perf_counter()
    S = _ref_samples(rel, p)
    L = sampled_lipschitz(motion, S, rel.cache)
    Lpts = sampled_lipschitz_pts(motion, S, rel.cache)
    PB = PairBound(motion, S, L, SAFETY)
    ts = time.perf_counter()
    counts = {"box_result": 0, "box_motion_exact": 0, "box_motion_estimated": 0,
              "kernel_distance_motion_exact": 0, "kernel_distance_motion_estimated": 0,
              "reference_contacts": 0, "undecided": 0, "kernel_budget_skipped": 0,
              "kernel_skipped_cannot_decide": 0, "rigid_fit_used": 0}  # fmt: skip
    und_pairs: list[tuple[int, int]] = []
    pend: list[tuple[int, int]] = []  # decided by the carried samples, else undecided
    cand: list[tuple[float, int, int]] = []
    contacts, margins = [], []
    cm = p.clear_margin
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
    t3 = time.perf_counter()
    # kernel distances in order of the base box gap (contacts first), KD_SOFT_QUERIES. No
    # query where the base samples show that it cannot decide (their closest pair is an upper
    # bound of the base distance) and cannot be a contact; none either for a pair with an
    # estimated motion that the sampled base gap already clears (the basis is estimated
    # either way); after the budget only pairs whose base samples could touch, none after
    # KD_HARD_QUERIES. The others use the carried samples.
    t_kd, n_kd = 0.0, 0
    counts["sample_gap_motion_estimated"] = 0
    for _g, i, j in sorted(cand):
        cancel()
        both = bool(exact[i] and exact[j])
        if (i, j) not in rel.cache["dref"] and n_kd >= KD_HARD_QUERIES:
            pend.append((i, j))
            counts["kernel_budget_skipped"] += 1
            continue
        bnd = PB.bound(i, j)  # Q = I; the Kabsch Q only where it can change the decision
        if (i, j) not in rel.cache["dref"] and S is not None:
            ub, lb = _sample_gap(rel, S, i, j)
            if both and ub - bnd < cm <= ub:
                bnd = PB.bound(i, j, rigid=True)
            if ub - bnd < cm and lb >= cm:
                pend.append((i, j))
                counts["kernel_skipped_cannot_decide"] += 1
                continue
            if not both and lb - bnd >= cm:
                counts["sample_gap_motion_estimated"] += 1
                continue
            if n_kd >= KD_SOFT_QUERIES and lb >= cm:
                pend.append((i, j))
                counts["kernel_budget_skipped"] += 1
                continue
        tq = time.perf_counter()
        n_kd += (i, j) not in rel.cache["dref"]
        dr = _dref(rel, i, j)
        t_kd += time.perf_counter() - tq
        if dr is None:
            und_pairs.append((i, j))
            continue
        if dr < cm:
            contacts.append({"pair": [rel.base.index.faces[i], rel.base.index.faces[j]],
                             "faces": [i + 1, j + 1], "d_ref_mm": dr,
                             "delta_pair_mm": bnd})  # fmt: skip
            continue
        if both and dr - bnd < cm <= dr:
            bnd = PB.bound(i, j, rigid=True)
        m = dr - bnd
        if m >= cm:
            counts["kernel_distance_motion_exact" if both
                   else "kernel_distance_motion_estimated"] += 1  # fmt: skip
            margins.append(m)
        else:
            pend.append((i, j))
    counts["kernel_distance_seconds"] = t_kd
    counts["kernel_distance_queries_new"] = n_kd
    t4 = time.perf_counter()
    M = (CarriedSamples(motion, S, L, SAFETY, rel.cache.setdefault("mapped", {}))
         if S is not None else None)  # fmt: skip
    counts["mapped_samples_estimated"] = 0
    for i, j in pend:
        g = M.gap(i, j) if M is not None else None
        if g is not None and g >= cm:
            counts["mapped_samples_estimated"] += 1
        else:
            und_pairs.append((i, j))
    counts["reference_contacts"] = len(contacts)
    counts["undecided"] = len(und_pairs)
    res_tol = entity_tolerances(result)
    glob = 2.0 * (max(res_tol.values(), default=0.0) + max(ref["tol"].values(), default=0.0))
    adj_info = {"total": len(adjacent), "clear": 0, "undecided": 0, "reasons": {}}
    und_adj: list[tuple[int, int]] = []
    band_max, worst = 0.0, None
    for i, j in sorted(adjacent):
        cancel()
        ok, why, info = (
            (False, "no base samples", {})
            if S is None
            else _adjacent(
                rel,
                S,
                i,
                j,
                d,
                L,
                _pair_eps(rel, res_tol, pair_edges.get((i, j), []), glob),
                p,
                M,
                PB,
                Lpts,
            )  # fmt: skip
        )
        if ok:
            adj_info["clear"] += 1
            if info.get("contact_band_mm", 0.0) > band_max:
                band_max, worst = info["contact_band_mm"], (i + 1, j + 1)
        else:
            und_adj.append((i, j))
            key = " ".join(why.split(" ")[:2])
            adj_info["reasons"][key] = adj_info["reasons"].get(key, 0) + 1
    adj_info["contact_band_max_mm"], adj_info["contact_band_worst_pair"] = band_max, worst
    face_info = {"total": n, "clear": 0, "undecided": 0, "reasons": {}}
    und_faces: list[int] = []
    for k in range(n):
        cancel()
        ok, why = (
            (False, "no base samples")
            if S is None
            else face_fold_test(S, k, L, p.clear_margin, ref["plane"], M, SAFETY)
        )
        if ok:
            face_info["clear"] += 1
        else:
            und_faces.append(k)
            face_info["reasons"][why[:40]] = face_info["reasons"].get(why[:40], 0) + 1
    # reference contacts of adjacent pairs and faces: the frozen rule on the base finds a
    # verified witness (touching away from the shared boundary); excluded like the others
    ref_c = _ref_components(rel, und_faces, und_adj, p, cancel)
    ids = rel.base.index.faces
    for key, (status, margin, how) in sorted(ref_c.items()):
        if status != INTERSECTING:
            continue
        i, j = (key[1], key[1]) if key[0] == "face" else key[1:]
        contacts.append({"pair": [ids[i], ids[j]], "faces": [i + 1, j + 1], "adjacent": True,
                         "d_ref_mm": float(margin or 0.0), "how": how})  # fmt: skip
        if key[0] == "face":
            und_faces.remove(i)
            face_info["reference_contacts"] = face_info.get("reference_contacts", 0) + 1
        else:
            und_adj.remove((i, j))
            adj_info["reference_contacts"] = adj_info.get("reference_contacts", 0) + 1
    adj_info["undecided"] = len(und_adj)
    face_info["undecided"] = len(und_faces)
    t5 = time.perf_counter()
    fb_cap = fallback_time_s  # R7: a fixed guard (1.2: what the stages before left of 150 s)
    fb = restricted_check(result, und_faces, und_pairs + und_adj, p, cancel_check=cancel,
                          time_cap_s=fb_cap)  # fmt: skip
    given = (und_pairs + und_adj, und_faces)  # 1.1, 1.2: what the exact stages may decide
    verdict, hull = hull_after_fallback(result, rel, S, fb, adjacent, p, cancel, res_tol, d,
                                        contacts, adj_info, *given)  # fmt: skip
    t6 = time.perf_counter()
    n_fb = len(und_faces) + len(und_pairs) + len(und_adj)
    out.update(
        verdict=verdict,
        witnesses=fb.get("witnesses", []),
        reasons=fb.get("reasons", []),
        margin_mm=(min(margins) if margins and verdict == CLEAR else None),
        basis_counts={
            "exact": counts["box_result"] + counts["box_motion_exact"],
            "kernel_distance": counts["kernel_distance_motion_exact"],
            "estimated": counts["box_motion_estimated"]
            + counts["kernel_distance_motion_estimated"] + counts["sample_gap_motion_estimated"]
            + counts["mapped_samples_estimated"] + adj_info["clear"] + face_info["clear"],
            **hull_basis(hull),
            "fallback": n_fb,
            "excluded_reference_contacts": len(contacts),
        },
        hull=hull_summary(hull),
        non_adjacent_pairs=counts,
        adjacent_pairs=adj_info,
        faces=face_info,
        reference={"brepcheck_valid": ref["valid"], "contacts": contacts[:50],
                   "n_contacts": len(contacts), "samples_note": ref.get("samples_note", ""),
                   "n_sample_points": (int(sum(len(s.pts) for s in S.values()))
                                       if S is not None else 0),
                   "kernel_distance_queries": len(ref["dref"])},
        motion={**motion.detail, "safety_factor_lipschitz": SAFETY,
                "lipschitz_at_face_samples_max": float(np.max(L, initial=0.0)),
                "lipschitz_used": "at the base face samples (inside the trimmed face); wedge "
                                  "test: over the near-edge band samples",
                "faces_lipschitz_ge_half": _steep_faces(rel, L, S),
                "pair_bound": "max over hull vertices of pole-displacement differences, "
                              "identity and Kabsch rigid Q (exact for morphed B-spline "
                              "faces); kept analytic faces: displacement samples (estimated)"},
        fallback={k: v for k, v in fb.items() if k not in ("witnesses",)},
        seconds=time.perf_counter() - t0,
        seconds_split={"reference_setup": ref["seconds"], "setup": t2 - t1,
                       "samples_lipschitz_hulls": ts - t2, "non_adjacent_boxes": t3 - ts,
                       "kernel_distances_and_carried": t4 - t3,
                       "adjacent_and_faces": t5 - t4, "fallback": t6 - t5 - hull["seconds"],
                       "hull": hull["seconds"]},
    )  # fmt: skip
    if verdict == INTERSECTING and not out["witnesses"]:
        out["verdict"] = INCONCLUSIVE
    return out


__all__ = ["SAFETY", "SEMANTICS", "RelativeS4", "rebased", "relative_check"]
