"""Mode 3 non-affine transfer: Gaun et al. (2014) B-spline morphing on a B-Rep.

Order (Gaun Secs. 2-5; the stages are in ``morph.edges`` and ``morph.faces``):

1. **vertices**: the displacement of the node on each vertex (Eq. 10);
2. **edges**: each edge's own 3D curve morphed from its edge nodes, ends fixed (Eqs. 4-20);
3. **faces kept analytic** (VS3 extension, ``morph.plan``): a kept face whose morphed edges do
   not lie on its refit within the edge share reverts to a B-spline here, before any face is
   solved (decided once from the edges; the previous joint solve re-ran after each revert);
4. **faces**: each morphed face solved on its own: shared boundaries first, data second
   (Eq. 38 generalised to trimming curves), original degree and knots unless the measured
   error requires refinement;
5. **tangent continuity** on nominally G1 edges (Sec. 5, symmetric);
6. **the surface network** (report 39, ``morph.network``): between steps 3 and 4 the vertices and
   edges are solved once for all faces (on the refits they bound); after step 5 a free face that
   leaves its edges by more than their budget is corrected to follow them.

The (u, v) of the nodes and the weights are fixed; displacements are used as given (never
negated or reversed). Faces are independent once the edges are fixed, so no global system is
assembled. ``cancel_check`` is called between faces and stages.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..core.config import Mode3Options
from ..geometry.bspline import Patch, extend_domain, without_end_slivers
from ..geometry.primitives import primitive_normal, primitive_project
from ..kernel import vertex_positions
from ..kernel.convert import NurbsModel, edge_curves, pcurve_uv
from ..surfnet import Skeleton
from .associate import Association
from .edges import EdgeMorph, kept_face_shifts, morph_edges, vertex_displacements
from .faces import Boundary, FaceMorph, clamped, g1_correct, n_samples, solve_face
from .network import MorphNetwork
from .plan import EDGE_SHARE, KEEP, MORPH, FacePlan, kept, revert
from .solve import POLE_TIE_MM, local_affine_field

N_PROBE = 129  # pcurve probe samples for the collocation count
# an end span this narrow gets no poles of its own: a boundary residual within its budget
# (0.0125 mm at 0.10 mm) would tilt a strip of 0.25 mm by 3 degrees and one of microns by 90
END_SLIVER_MM = 0.25
END_SLIVER_TOL_MM = 1e-6  # and only if the surface stays the same to this bound
# a pole or a closed seam stays the end of its surface when a trimming curve passes it by no more
# than this share of the end span (extrapolated there: the basis grows by less than a percent)
TIED_OVERSHOOT = 1e-3


def training_field(model: NurbsModel, assoc: Association, U: np.ndarray):
    """Local affine interpolant of the training displacements in 3D (nominal points of the
    training rows, one per node; held-out nodes never enter): the artificial samples of Gaun
    Sec. 4 outside a face's own data and the displacement of a vertex without a node."""
    tr = np.flatnonzero(~assoc.holdout[assoc.node])
    if not len(tr):
        return None
    _, first = np.unique(assoc.node[tr], return_index=True)
    rows = tr[np.sort(first)]
    P = np.empty((len(rows), 3))
    for k in np.unique(assoc.face[rows]):
        sel = assoc.face[rows] == k
        r = rows[sel]
        P[sel] = model.patches[int(k)].evaluate(assoc.uv[r, 0], assoc.uv[r, 1])
    return local_affine_field(P, U[assoc.node[rows]])


def _face_nodes(model: NurbsModel, assoc: Association, U: np.ndarray):
    """``near(e)``: the CAD foot points, displacements and node spacings (nearest neighbour on
    the same face) of the training nodes of the faces adjacent to edge ``e`` (edge data where
    the edge's own nodes leave gaps, ``edges.band_samples``); computed once per face."""
    from scipy.spatial import cKDTree

    cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    edge_faces = model.handle.index.edge_faces

    def of_face(k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if k not in cache:
            r = assoc.rows_of(k, training=True)
            P = model.patches[k].evaluate(assoc.uv[r, 0], assoc.uv[r, 1]) if len(r) \
                else np.zeros((0, 3))  # fmt: skip
            h = cKDTree(P).query(P, k=2)[0][:, 1] if len(P) > 1 else np.full(len(P), np.inf)
            cache[k] = (P, U[assoc.node[r]], h)
        return cache[k]

    def near(e: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        got = [of_face(int(k)) for k in sorted(set(edge_faces[e]))]
        if not got:
            return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0)
        return tuple(np.concatenate([g[i] for g in got]) for i in range(3))  # type: ignore[return-value]

    return near


@dataclass(frozen=True, slots=True, eq=False)
class TransferResult:
    plans: tuple[FacePlan, ...]
    nominal: tuple[Patch, ...]  # per face: the patch the morph used (same surface as reference)
    morphed: tuple[Patch, ...]  # nominal poles + displacement (kept faces: nominal)
    edges: tuple[EdgeMorph, ...]
    info: dict[str, Any] = field(default_factory=dict)
    raw: dict[int, FaceMorph] = field(default_factory=dict)  # face solves before the G1 step
    skeleton: Skeleton | None = None  # the shared vertices and edges every face follows

    def to_dict(self) -> dict[str, Any]:
        return dict(self.info)


class _Boundaries:
    """Boundary equations of a face for a given net (``faces.Boundary``), pcurves cached."""

    def __init__(self, model, curves, edges, d_v, keep, grad=None):
        self.model, self.curves, self.edges, self.d_v, self.keep = model, curves, edges, d_v, keep
        self.grad = grad  # gradient of the local affine field (tangent continuity)
        self.idx = model.handle.index
        self._uv: dict[tuple[int, int, int], list[np.ndarray]] = {}

    def uv(self, e: int, k: int, t: np.ndarray) -> list[np.ndarray]:
        key = (e, k, len(t))
        if key not in self._uv:
            self._uv[key] = pcurve_uv(self.model, e, k, t)
        return self._uv[key]

    def extent(self, k: int) -> np.ndarray:
        """(u_lo, u_hi, v_lo, v_hi) of every pcurve of face ``k`` (probe samples)."""
        uv = [x for e, faces in enumerate(self.idx.edge_faces) if k in faces and e in self.curves
              for x in self.uv(e, k, np.linspace(self.curves[e].a, self.curves[e].b, N_PROBE))]
        if not uv:
            return np.array([np.inf, -np.inf, np.inf, -np.inf])
        a = np.vstack(uv)
        return np.array([a[:, 0].min(), a[:, 0].max(), a[:, 1].min(), a[:, 1].max()])

    def uv_on(self, k: int, e: int, t: np.ndarray) -> np.ndarray | None:
        out = pcurve_uv(self.model, e, k, np.asarray(t, float))
        return out[0] if out else None

    def __call__(self, k: int, patch: Patch) -> list[Boundary]:
        out: list[Boundary] = []
        for e, faces in enumerate(self.idx.edge_faces):
            if k not in faces or e not in self.curves:
                continue
            ec = self.curves[e]
            em = self.edges.get(e)
            spans = len(em.nominal.spans) - 1 if em is not None else 1
            probe = self.uv(e, k, np.linspace(ec.a, ec.b, N_PROBE))
            if not probe:
                continue
            t = np.linspace(ec.a, ec.b, n_samples(patch, probe[0], spans))
            others = [f for f in faces if f != k]
            other = others[0] if others else None
            kept_other = other is not None and other in self.keep
            delta = (np.repeat(self.d_v[ec.v0][None], len(t), axis=0) if em is None
                     else em.at(t))  # fmt: skip
            for uv in self.uv(e, k, t):
                target = delta
                if kept_other:  # meet the refit: the morphed boundary projected onto it
                    af = self.keep[other]
                    S = patch.evaluate(uv[:, 0], uv[:, 1])
                    target = primitive_project(af.kind, af.refit, S + delta) - S
                g1 = e in self.model.g1_edges and other is not None
                w = dtarget = None
                if g1 and self.grad is not None:
                    # tangent continuity: across the edge the displacement changes as the field
                    # does (its gradient from the nodes applied to this face's cross tangent);
                    # both faces of a G1 edge get the same 3D gradient, so their tangent planes
                    # stay in agreement to first order
                    duv = np.gradient(uv, axis=0)
                    w = np.c_[-duv[:, 1], duv[:, 0]]
                    w /= np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-300)
                    S, Su, Sv = patch.derivatives(uv[:, 0], uv[:, 1])
                    tw = Su * w[:, :1] + Sv * w[:, 1:]
                    dtarget = np.einsum("mij,mj->mi", self.grad(S), tw)
                out.append(Boundary(e, t, uv, target, g1, other, kept_other, w, dtarget))
        return out


def _tied_ends(patch: Patch) -> tuple[bool, bool, bool, bool]:
    """Which ends (u low, u high, v low, v high) of a clamped patch hold poles that the morph moves
    together (``solve.pole_ties``): a collapsed side, or the two sides of a closed one."""
    P, out = patch.poles, []
    for X in (P, np.swapaxes(P, 0, 1)):
        closed = float(np.abs(X[0] - X[-1]).max()) < POLE_TIE_MM
        out += [closed or float(np.ptp(x, axis=0).max()) < POLE_TIE_MM for x in (X[0], X[-1])]
    return tuple(out)


def _covering(model: NurbsModel, k: int, bounds: _Boundaries) -> Patch:
    """Face ``k``'s patch on a box that contains its trimming curves (exact extension, non-
    periodic directions): a pcurve outside the box is evaluated by extrapolation, where the
    displacement of a refined boundary span grows without bound (SimJEB 248: 2.3e5 mm). End
    spans narrower than ``END_SLIVER_MM`` give way to their neighbour's polynomial.

    A pole is not extended for a curve that passes it by a rounding error: the new end row would
    lie just beyond the pole, its points no longer coincide, and the morph moves each on its own.
    SimJEB 148, face 263: a pcurve 1e-4 below v = 0 (3e-5 mm) opened the tip into a curled edge
    0.0025 mm long, with normals that turn by 178 degrees."""
    patch = model.patches[k]
    axes = "".join(a for a, per in zip("uv", model.periods[k], strict=True) if not per)
    full = clamped(patch)
    slim, _ = without_end_slivers(full, axes, END_SLIVER_MM, END_SLIVER_TOL_MM)
    if slim.n_poles < full.n_poles:
        patch = slim
    lo_u, hi_u, lo_v, hi_v = bounds.extent(k)
    (u0, u1), (v0, v1) = patch.u_range, patch.v_range
    per_u, per_v = model.periods[k]
    eps = 1e-9 * max(u1 - u0, v1 - v0, 1.0)
    base = clamped(patch)
    tied = _tied_ends(base)
    for c, (lo, hi, knots) in enumerate(((lo_u, hi_u, base.uknots), (lo_v, hi_v, base.vknots))):
        k0, k1 = knots[0], knots[-1]
        inner = knots[(knots > k0) & (knots < k1)]
        first, last = (inner[0], inner[-1]) if len(inner) else (k1, k0)
        lo = k0 if tied[2 * c] and k0 - lo <= TIED_OVERSHOOT * (first - k0) else lo
        hi = k1 if tied[2 * c + 1] and hi - k1 <= TIED_OVERSHOOT * (k1 - last) else hi
        lo_u, hi_u, lo_v, hi_v = (lo, hi, lo_v, hi_v) if c == 0 else (lo_u, hi_u, lo, hi)
    need_u = not per_u and (lo_u < u0 - eps or hi_u > u1 + eps)
    need_v = not per_v and (lo_v < v0 - eps or hi_v > v1 + eps)
    if not (need_u or need_v):
        return patch
    return extend_domain(base, lo_u if need_u else u0, hi_u if need_u else u1,
                         lo_v if need_v else v0, hi_v if need_v else v1)  # fmt: skip


def run_transfer(
    model: NurbsModel,
    assoc: Association,
    U: np.ndarray,
    opts: Mode3Options,
    *,
    target_mm: float,
    plans: tuple[FacePlan, ...] | None = None,
    cancel_check: Callable[[], None] | None = None,
    previous: TransferResult | None = None,
) -> TransferResult:
    """Morph the faces of ``model`` from the training rows of ``assoc`` (module docstring).
    ``previous`` (the same morph before some kept faces reverted): a face whose plan and whose
    neighbours' plans are unchanged reuses its solve (its boundary equations are the same)."""
    U = np.asarray(U, float)
    n_faces = len(model.patches)
    if plans is None:
        plans = tuple(FacePlan(k, MORPH) for k in range(n_faces))
    fit_lim = opts.budget.surface_share * target_mm
    bnd_lim = 0.5 * EDGE_SHARE * target_mm  # a face within it of the shared edge: gap <= S6 share
    rounds = opts.refinement_max_rounds
    idx = model.handle.index
    ambient = training_field(model, assoc, U)
    curves = edge_curves(model)
    d_v, v_source = vertex_displacements(assoc, U, vertex_positions(model.handle), curves,
                                         ambient)  # fmt: skip
    edges = morph_edges(assoc, U, curves, d_v, ambient, fit_lim, rounds, cancel_check,
                        _face_nodes(model, assoc, U))  # fmt: skip
    # kept analytic faces whose morphed edges leave the refit revert now (VS3, once)
    shifts_all: dict[int, float] = {}
    while True:
        shifts = kept_face_shifts(edges, idx.edge_faces, kept(plans))
        shifts_all.update(shifts)
        bad = {k: s for k, s in shifts.items() if s > EDGE_SHARE * target_mm}
        if not bad:
            break
        plans = revert(plans, set(bad), {k: f"its morphed edges lie {s:.3g} mm from the refit "
                                            f"(> {EDGE_SHARE * target_mm:.3g} mm)"
                                         for k, s in bad.items()})  # fmt: skip
    network = MorphNetwork(model, curves, edges, d_v, assoc, U, target_mm)
    skeleton, plans, net_rounds = network.skeleton(plans)
    keep = kept(plans)
    bounds = _Boundaries(model, curves, edges, d_v, keep,
                         getattr(ambient, "gradient", None))  # fmt: skip
    faces: dict[int, FaceMorph] = {}
    reuse: set[int] = set()
    if previous is not None:
        changed = {p.face for p, q in zip(plans, previous.plans, strict=True) if p.kind != q.kind}
        near = {g for fs in idx.edge_faces if changed & set(fs) for g in fs} | changed
        reuse = set(previous.raw) - near
    for plan in plans:
        if plan.kind == KEEP:
            continue
        if cancel_check is not None:
            cancel_check()
        k = plan.face
        if k in reuse:
            faces[k] = previous.raw[k]
            continue
        rows = assoc.rows_of(k, training=True)
        faces[k] = solve_face(k, _covering(model, k, bounds), assoc.uv[rows], U[assoc.node[rows]],
                              lambda patch, k=k: bounds(k, patch), ambient, fit_lim, bnd_lim,
                              rounds)  # fmt: skip
    if cancel_check is not None:
        cancel_check()
    raw = dict(faces)
    faces, g1 = g1_correct(faces,
                           lambda f, P: primitive_normal(keep[f].kind, keep[f].refit, P),
                           bounds.uv_on, fit_lim)  # fmt: skip
    nominal = tuple(faces[k].nominal if k in faces else model.patches[k] for k in range(n_faces))
    morphed = tuple(faces[k].morphed if k in faces else model.patches[k] for k in range(n_faces))
    nominal, morphed, followed = network.follow(skeleton, plans, nominal, morphed, fit_lim,
                                                cancel_check)  # fmt: skip
    finfo = [faces[k].info for k in sorted(faces)]
    info = {
        "method": "Gaun et al. 2014 B-spline morphing: vertices, edge curves, then faces "
                  "(shared boundaries first, data second), symmetric G1 correction; fixed "
                  "(u, v) and weights; refinement only on measured error",
        "parameters": {"fit_budget_mm": fit_lim, "boundary_budget_mm": bnd_lim,
                       "end_sliver_mm": END_SLIVER_MM,
                       "end_sliver_change_max_mm": END_SLIVER_TOL_MM,
                       "max_refinement_rounds": rounds},
        "n_faces": n_faces,
        "face_plans": {KEEP: len(keep), MORPH: n_faces - len(keep)},
        "vertices": {"from_node": v_source.count("node"),
                     "interpolated": v_source.count("interpolated")},
        "edges": {"n": len(edges), "refined": sum(em.info["rounds"] > 0 for em in edges.values()),
                  "eq21_max_mm": max((em.info["eq21_max_mm"] for em in edges.values()),
                                     default=0.0),
                  "n_artificial": sum(em.info["n_artificial"] for em in edges.values()),
                  "with_face_nodes": sum(em.info.get("n_band", 0) > 0 for em in edges.values()),
                  "face_node_samples": sum(em.info.get("n_band", 0) for em in edges.values())},
        "kept_face_edge_shift_mm": {k + 1: v for k, v in sorted(shifts_all.items())},
        "faces_refined": sum(f["rounds"] > 0 for f in finfo),
        "eq21_training_max_mm": max((f["eq21_max_mm"] for f in finfo), default=0.0),
        "boundary_residual_max_mm": max((f["boundary_residual_max_mm"] for f in finfo),
                                        default=0.0),
        "n_artificial_samples": int(sum(f["n_artificial"] for f in finfo)),
        "artificial_samples_note": "centres of knot cells without data, interpolated from the "
                                   "data; they are not data and carry no accuracy claim",
        "g1": g1,
        "network": {"analytic_reverts": net_rounds,
                    "vertex_move_max_mm": float(skeleton.vertex_moved_mm.max(initial=0.0)),
                    "edge_move_max_mm": max((s.moved_mm for s in skeleton.edges.values()),
                                            default=0.0),
                    "analytic_gap_max_mm": max(skeleton.discrepancy().values(), default=0.0),
                    **followed},
        "faces_reused": len(reuse),
        "faces": finfo,
    }  # fmt: skip
    return TransferResult(plans, nominal, morphed, tuple(edges.values()), info, raw, skeleton)


__all__ = ["TransferResult", "run_transfer", "training_field"]
