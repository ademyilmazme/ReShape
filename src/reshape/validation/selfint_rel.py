"""S4 relative to the reference (P5.1, decision D2).

S4 := the morph introduces no self-interference relative to a BRepCheck-valid reference. The
reference's own self-contacts are reported, not required to be clear. Components (faces of the
result in the reference order; the *base* is the shape the result's faces are images of: the
``NurbsConvert`` copy of the reference for the morph, the in-memory result for its STEP round
trip):

- **similarity** (affine exact path): a rigid or similarity map with positive determinant is
  injective, so it adds no self-interference (exact, nothing measured);
- **motion bounds** (``motion``): ``delta_f`` per face (exact for morphed B-spline faces: convex
  combination of pole displacements; kept analytic faces estimated), the pairwise bound
  ``motion.PairBound`` and, 1.5, exact local bounds on the Bezier cells of morphed faces and
  closed forms for kept planes, cylinders and spheres (``localbound``, ``cellmotion``): the
  displacement difference of two cells, and the Lipschitz constant of the displacement in the
  3D metric of the base face (sphere poles and cone apexes included);
- **non-adjacent pairs, adjacent pairs, faces** (``relstages``): boxes, control hulls of the
  result cells, kernel distances minus motion bounds, the sampled wedge and fold tests; every
  decision carries its basis (``exact``, ``kernel_distance``, ``estimated``) and nothing is
  ever upgraded. Pairs with a base distance below ``clear_margin`` are **reference contacts**:
  excluded from the verdict, listed, and warned;
- 1.5: what they leave undecided goes to the **exact stages first** (``exact.exact_stages``):
  within-face tangent cones (``facesep``), pair hull separation (``hullsep``), each with the
  reference attribution of D2; then a **witness search** on the result for what stays open
  (``witness``: a point inside both faces beyond the shared boundary's band, verified by exact
  distances: ``intersecting``; two such points closer than ``clear_margin``: a certified
  near-contact, so the pair cannot be ``clear``); only then the sampled frozen rule
  (``selfint.restricted_check``) on what is left (its witnesses count; it clears non-adjacent
  pairs and faces by estimate, never adjacent pairs).

The reference-side work (adjacency, boxes, samples, kernel distances, cell structures) is
cached in the context and reused after the STEP round trip, where the measured in-memory vs
re-imported deviation is added to ``delta``.
"""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.errors import KernelError
from ..kernel import ShapeHandle, analyzer_report, entity_tolerances
from ..kernel.facegeom import face_boxes, face_distance, face_is_plane
from ..kernel.selfint import SIGeometry
from .exact import exact_stages, hull_basis, hull_summary
from .hullsep import HullSeparation, judged_pair_edges
from .localbound import LocalBounds
from .motion import (
    CarriedSamples,
    FaceMotion,
    PairBound,
    sampled_lipschitz,
    sampled_lipschitz_pts,
)
from .relstages import (
    KD_HARD_QUERIES,
    KD_SOFT_QUERIES,
    SAFETY,
    adjacent_stage,
    face_stage_early,
    nonadjacent_stage,
    ref_components,
    steep_faces,
)
from .selfint import CLEAR, INCONCLUSIVE, INTERSECTING, SampleCapError, SIParams, _samples

REF_MAX_PTS_FACE = 8000  # reference samples per face (level 0)
REF_MAX_POINTS = 3_000_000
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
    # base edge -> edge of the judged shape, when their numbering differs (the STEP reader added
    # degenerate edges at surface poles, report 35); faces and vertices keep the base order
    edge_map: tuple[int, ...] | None = None
    # faces of a re-imported shape whose points are not shown to be the base's at the same (u, v)
    # (another surface type or parametrisation): no contact of theirs is the reference's
    loose: frozenset[int] = frozenset()

    def judged_pair_edges(self) -> dict[tuple[int, int], list[int]]:
        """Shared edges of each adjacent pair (the base adjacency), numbered on the judged shape."""
        return judged_pair_edges(self)

    def judged_tolerances(self, judged: ShapeHandle, tol: dict[str, float]) -> dict[str, float]:
        """``tol`` of the judged shape keyed by the base's entity ids (what ``pair_eps`` reads)."""
        if self.edge_map is None:
            return tol
        out = dict(tol)
        jid = judged.index.edges
        for e, bid in enumerate(self.base.index.edges):
            out[bid] = tol[jid[self.edge_map[e]]]
        return out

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


def rebased(base: ShapeHandle, extra: np.ndarray, basis: tuple[str, ...], note: str,
            edge_map: tuple[int, ...] | None = None,
            loose: frozenset[int] = frozenset()) -> RelativeS4:  # fmt: skip
    """Context for a shape within ``extra`` of ``base`` (round trip of a similarity result)."""
    n = len(extra)
    m = FaceMotion(np.asarray(extra, float), tuple(basis), np.zeros(n),
                   {"note": note, "delta_max_mm": float(np.max(extra, initial=0.0))},
                   slack=np.asarray(extra, float))  # fmt: skip
    return RelativeS4("morph", base, base, motion_fn=lambda: m, fallback_time_s=60.0,
                      edge_map=edge_map, loose=loose)  # fmt: skip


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


def _base_geo(rel: RelativeS4) -> SIGeometry | None:
    """Geometry of the base (the result's parametrisation on the reference), cached."""
    c = rel.cache
    if "base_geo" not in c:
        c["base_geo"] = _result_geo(rel.base)
    return c["base_geo"]


def _ref_geo(rel: RelativeS4) -> SIGeometry | None:
    """Exact geometry of the input reference (analytic face types), cached."""
    c = rel.cache
    if "ref_geo" not in c:
        try:
            c["ref_geo"] = SIGeometry(rel.reference)
        except KernelError:
            c["ref_geo"] = None
    return c["ref_geo"]


def _dref(rel: RelativeS4, i: int, j: int) -> float | None:
    d = rel.cache["dref"]
    if (i, j) not in d:
        try:
            d[(i, j)] = face_distance(rel.base, i, j)
        except KernelError:
            d[(i, j)] = None
    return d[(i, j)]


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
        if rel.extra is None:
            rel.cache["s4_out"] = out  # reused after an identical STEP round trip (report 35)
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


def _local_bounds(rel: RelativeS4, motion: FaceMotion, hs: HullSeparation) -> LocalBounds:
    """Exact local bounds; the cell structures and Lipschitz bounds (independent of the round
    trip's extra deviation) are shared through the context's cache."""

    def trim(k: int):
        f = hs._face(k)
        return None if f is None else f[0]

    lb = LocalBounds(motion, trim)
    shared = rel.cache.setdefault("local_shared", {"cells": {}, "lip": {}})
    lb._cells, lb._lip = shared["cells"], shared["lip"]
    return lb


def _result_geo(result: ShapeHandle) -> SIGeometry | None:
    try:
        return SIGeometry(result)
    except KernelError:
        return None


def _morph_check(result, rel, p, cancel, fallback_time_s, out, t0):
    ref = _ref(rel, p)
    if not ref["valid"] or len(result.index.faces) != len(rel.base.index.faces):
        return None
    motion = rel.motion()
    d = motion.delta
    t1 = time.perf_counter()
    pair_edges, pair_vertices = ref["adj"]
    adjacent = set(pair_edges) | set(pair_vertices)
    nbr: dict[int, set[int]] = {}
    for i, j in adjacent:
        nbr.setdefault(i, set()).add(j)
    br, bb = face_boxes(result), ref["boxes"]
    hs = HullSeparation(result)
    LB = _local_bounds(rel, motion, hs)
    t2 = time.perf_counter()
    S = _ref_samples(rel, p)
    L = sampled_lipschitz(motion, S, rel.cache)
    Lpts = sampled_lipschitz_pts(motion, S, rel.cache)
    PB = PairBound(motion, S, L, SAFETY)
    carried: dict = {}

    def M_fn():
        if "M" not in carried:
            carried["M"] = (CarriedSamples(motion, S, L, SAFETY, rel.cache.setdefault("mapped", {}))
                            if S is not None else None)  # fmt: skip
        return carried["M"]

    ts = time.perf_counter()
    counts, und_pairs, contacts, margins, na_decided = nonadjacent_stage(
        rel, ref, motion, S, PB, LB, M_fn, br, bb, nbr, p, cancel, lambda i, j: _dref(rel, i, j)
    )
    t4 = time.perf_counter()
    res_tol = entity_tolerances(result)
    glob = 2.0 * (max(res_tol.values(), default=0.0) + max(ref["tol"].values(), default=0.0))
    M = M_fn()
    adj_info, und_adj = adjacent_stage(rel, S, adjacent, d, L, p, M, PB, Lpts, LB,
                                       rel.judged_tolerances(result, res_tol), glob,
                                       cancel)  # fmt: skip
    res_geo = _result_geo(result)
    face_info, und_faces, face_decided = face_stage_early(
        rel, S, L, p, ref["plane"], M, LB, res_geo, _ref_geo(rel), cancel
    )
    adj_info["undecided"] = len(und_adj)
    face_info["undecided"] = len(und_faces)
    t5 = time.perf_counter()

    def touching(faces, pairs) -> set[tuple]:
        """Reference contacts among the adjacent pairs and faces that the exact stages leave
        open: the frozen rule on the base finds a verified witness (touching away from the
        shared boundary). Reported, and no more than that (S4-A): the component stays open."""
        out, ids = set(), rel.base.index.faces
        for key, (status, margin, how) in sorted(
                ref_components(rel, faces, pairs, p, cancel).items()):  # fmt: skip
            if status != INTERSECTING:
                continue
            i, j = (key[1], key[1]) if key[0] == "face" else key[1:]
            contacts.append({"pair": [ids[i], ids[j]], "faces": [i + 1, j + 1], "adjacent": True,
                             "d_ref_mm": float(margin or 0.0), "how": how})  # fmt: skip
            info = face_info if key[0] == "face" else adj_info
            info["reference_contacts"] = info.get("reference_contacts", 0) + 1
            out.add(key)
        return out

    verdict, ex = exact_stages(result, rel, S, adjacent, p, cancel, res_tol, contacts,
                               adj_info, und_pairs, und_adj, und_faces, fallback_time_s, hs,
                               res_geo, _base_geo(rel), touching)  # fmt: skip
    t6 = time.perf_counter()
    hull, fb = ex["hull"], ex["fallback"]
    est = {"non_adjacent": sorted(ij for ij, b in na_decided.items() if b == "estimated"),
           "faces": sorted(k for k, b in face_decided.items() if b == "estimated")}  # fmt: skip
    exact_na = counts["box_result"] + counts["box_motion_exact"] + counts["cells_exact"]
    out.update(
        verdict=verdict,
        witnesses=ex["witnesses"],
        reasons=ex["reasons"],
        margin_mm=(min(margins) if margins and verdict == CLEAR else None),
        basis_counts={
            "exact": exact_na,
            "exact_faces": face_info["exact_type"] + face_info["exact_relative"],
            "kernel_distance": counts["kernel_distance_motion_exact"]
            + counts["cells_kernel_distance"],
            "estimated": counts["box_motion_estimated"]
            + counts["kernel_distance_motion_estimated"] + counts["sample_gap_motion_estimated"]
            + counts["mapped_samples_estimated"] + adj_info["clear"] + face_info["estimated"],
            **hull_basis(hull),
            "fallback": fb.get("n_faces_checked", 0) + fb.get("n_pairs_checked", 0),
            "fallback_estimated": ex["fallback_cleared"],
            "excluded_reference_contacts": len(contacts),
            "open": ex["open"],
        },
        decided_by_estimate={
            "non_adjacent_pairs": [[i + 1, j + 1] for i, j in est["non_adjacent"][:100]],
            "faces": [k + 1 for k in est["faces"][:100]],
            "adjacent_pairs": "every one cleared before the exact stage (sampled wedge test)"},
        hull=hull_summary(hull),
        witness_search=ex["witness"],
        near_contacts=ex["near_contacts"],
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
                                  "test: over the near-edge band samples; 1.5: exact bounds "
                                  "(kept planes/cylinders/spheres, Bezier cells of morphed "
                                  "faces) where the estimate does not decide",
                "faces_lipschitz_ge_half": steep_faces(rel, L, S, LB),
                "local_bounds_seconds": LB.seconds,
                "pair_bound": "max over hull vertices of pole-displacement differences, "
                              "identity and Kabsch rigid Q (exact for morphed B-spline "
                              "faces); 1.5: per Bezier cell pair (exact); kept analytic faces: "
                              "displacement samples (estimated)"},
        fallback={k: v for k, v in fb.items() if k not in ("witnesses",)},
        seconds=time.perf_counter() - t0,
        seconds_split={"reference_setup": ref["seconds"], "setup": t2 - t1,
                       "samples_lipschitz_hulls": ts - t2, "non_adjacent": t4 - ts,
                       "kernel_distances": counts.get("kernel_distance_seconds", 0.0),
                       "adjacent_and_faces": t5 - t4, **ex["seconds"],
                       "exact_and_fallback": t6 - t5},
        work={"non_adjacent_cells": counts["cell_work"], "hull": hull.get("work", 0),
              "kernel_queries_soft_hard": [KD_SOFT_QUERIES, KD_HARD_QUERIES]},
    )  # fmt: skip
    if verdict == INTERSECTING and not out["witnesses"]:
        out["verdict"] = INCONCLUSIVE
    return out


__all__ = ["SAFETY", "SEMANTICS", "RelativeS4", "rebased", "relative_check"]
