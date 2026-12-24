"""Vertex and edge stage of the Mode 3 morph (Gaun et al. 2014, Sec. 2, Eqs. 4-11, 21).

Gaun morphs the edge curves first: the FE nodes of an edge are projected onto the edge curve
once (Eq. 4; here the foot parameters come from the exact association, ``Association.t``), the
FE displacements are attached to the foot points (Eq. 5), the end control points take the end
node displacements (Eq. 10) and the inner control point displacements solve the linear
fitting problem (Eqs. 11-20, truncated SVD). The curve keeps its degree, knots and weights.

Extensions, each justified by the input:

- **Vertices.** Gaun's curves end at FE nodes. A B-Rep vertex takes the displacement of the
  training node whose foot is the vertex (the one closest to the CAD if several); if no node
  lies on it (a coarse or defeatured FE mesh), the local affine field of the nearest training
  nodes (``solve.local_affine_field``) gives it, reported as interpolated, not data.
- **Trimmed edges.** The edge range may be a part of its curve's domain, so the end
  conditions are equations ``delta(a) = d_v0``, ``delta(b) = d_v1`` solved first
  (``solve.lexlsq``), not fixed end poles; on a clamped curve ending at the vertices this is
  Eq. (10) exactly.
- **Poles the nodes do not determine** (no node sees half of the pole's basis peak; an empty
  knot span is the extreme case) get an artificial sample at their Greville abscissa from the
  local affine field (Gaun Sec. 4: artificial displacement nodes interpolated from the nearest
  nodes), reported as interpolated.
- **Refinement only on measured error.** Gaun keeps the hot knots because the hot net is fine
  enough for a small deformation. A converted line has 2 poles and cannot bend. After each
  solve the true distance of the displaced foot points to the morphed curve (Eq. 21) is
  measured; only if it exceeds the fitting budget is the degree raised to 3 (first) or the
  spans holding the offending nodes are split (exact knot insertion), up to a bound.
- **Edges the FE mesh leaves without nodes** (``band_samples``). A node is an edge node only
  where its closest point on the CAD is the edge; an FE mesh that does not resolve the edge
  (a tangent or concave edge, a coarse mesh) leaves it with none or few, and the local affine
  field then sets it, while the faces, which follow their edges, have their own nodes right
  next to it (SimJEB 148 edge 85: no node on 16.9 mm, adjacent nodes 0.067 mm off its
  displacement; 121 edge 5: one node on 41.6 mm, 0.35 mm off). Where the edge's own nodes
  and vertices leave a gap wider than the adjacent faces' node spacing, the nodes of the
  adjacent faces within one spacing of the edge become edge data at their foot on the edge
  (their displacement carried there by the gradient of the local affine field), weighted to
  zero within one spacing of an own node or vertex: own nodes keep the edge where they exist.
  They are measured like the edge's own nodes, so an edge refines to follow them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp

from ..geometry.bcurve import Curve, elevate, insert_knots
from ..geometry.bspline import greville
from ..geometry.nets import curve_ties
from ..geometry.primitives import AnalyticFace, primitive_project
from ..kernel.convert import EdgeCurve
from .associate import TIE_MM, Association
from .solve import lexlsq, pole_prior, r_factor, second_differences

MIN_DEGREE = 3  # degree a curve is raised to when its own degree cannot follow the nodes
MAX_SPANS = 256  # bound of the refinement per edge curve
N_CHECK = 33  # samples per edge for the kept-face test
COVERAGE = 0.5  # a pole is determined by the nodes if one sees half its basis peak


@dataclass(frozen=True, slots=True, eq=False)
class EdgeMorph:
    """The morphed edge: nominal curve (possibly refined: the same curve) and pole moves."""

    edge: int
    nominal: Curve
    disp: np.ndarray  # (n, 3) control-point displacements (Gaun Eq. 6)
    a: float
    b: float
    v0: int
    v1: int
    info: dict[str, Any] = field(default_factory=dict)

    def at(self, t: np.ndarray) -> np.ndarray:
        """Displacement ``delta(t) = sum R_i(t) dP_i`` (Gaun Eq. 7) at edge parameters."""
        return self.nominal.design(np.asarray(t, float)) @ self.disp

    def points(self, t: np.ndarray) -> np.ndarray:
        """Morphed edge points ``C(t) + delta(t)``."""
        return self.nominal.evaluate(t) + self.at(t)


def _edge_feet(assoc: Association) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Edge feet of the training nodes: ``(node, edge, t)``."""
    if assoc.e_node is None or not len(assoc.e_node):
        z = np.zeros(0, np.int64)
        return z, z, np.zeros(0)
    keep = ~assoc.holdout[assoc.e_node]
    return assoc.e_node[keep], assoc.e_edge[keep], assoc.e_t[keep]


def _foot_points(ec: EdgeCurve, t: np.ndarray) -> np.ndarray:
    return ec.curve.evaluate(t) if ec.curve is not None else np.zeros((len(t), 3))


def vertex_displacements(
    assoc: Association,
    U: np.ndarray,
    vpos: np.ndarray,
    curves: Mapping[int, EdgeCurve],
    ambient: Callable[[np.ndarray], np.ndarray] | None,
) -> tuple[np.ndarray, list[str]]:
    """Per vertex: the displacement of the training node on it (Gaun Eq. 10), else the local
    affine field (interpolated). Returns ``(d_v (nv, 3), source per vertex)``."""
    nv = len(vpos)
    best = np.full(nv, np.inf)
    node_of = np.full(nv, -1)
    en, ee, et = _edge_feet(assoc)
    for e, ec in curves.items():
        if ec.curve is None:
            continue
        sel = np.flatnonzero(ee == e)
        if not len(sel):
            continue
        feet = _foot_points(ec, et[sel])
        for v in (ec.v0, ec.v1):
            near = np.linalg.norm(feet - vpos[v], axis=1) <= TIE_MM
            for r in sel[near]:
                if assoc.nearest[en[r]] < best[v]:
                    best[v], node_of[v] = assoc.nearest[en[r]], en[r]
    out = np.zeros((nv, 3))
    source = ["node"] * nv
    have = node_of >= 0
    out[have] = U[node_of[have]]
    if (~have).any():
        missing = np.flatnonzero(~have)
        out[missing] = ambient(vpos[missing]) if ambient is not None else 0.0
        for v in missing:
            source[v] = "interpolated" if ambient is not None else "none"
    return out, source


def _artificial(c: Curve, a: float, b: float, t_data: np.ndarray,
                ambient: Callable[[np.ndarray], np.ndarray] | None):
    """Artificial samples for the poles the edge nodes do not determine (Gaun Sec. 4 on a
    curve): at the Greville abscissa of every pole that no node sees with at least half of its
    basis function's peak (``COVERAGE``). Gaun fills empty knot patches; a span with one node
    near its end is not empty, but its middle pole is then fixed by a basis value near zero
    (SimJEB 248, a 0.74 mm edge: 27.75 mm). Values from the local affine field."""
    if ambient is None:
        return np.zeros(0), np.zeros((0, 3))
    g = np.clip(greville(c.knots, c.p), a, b)
    peak = c.design(g)[np.arange(c.n), np.arange(c.n)]
    cover = c.design(t_data).max(axis=0) if len(t_data) else np.zeros(c.n)
    tc = np.unique(g[cover < COVERAGE * peak])
    return tc, (ambient(c.evaluate(tc)) if len(tc) else np.zeros((0, 3)))


def band_samples(c: Curve, a: float, b: float, t_own: np.ndarray, P: np.ndarray,
                 Up: np.ndarray, h: np.ndarray | None = None, grad=None
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:  # fmt: skip
    """Edge data from the nodes of the adjacent faces where the edge's own nodes leave a gap
    (module docstring). ``P``: the CAD foot points of those faces' training nodes, ``Up``
    their displacements, ``h`` their nearest-neighbour distances (default: within ``P``),
    ``t_own``: the feet of the edge's own nodes. With ``s`` the median spacing of the face
    nodes next to the edge, a node within ``s`` of the edge counts at its foot ``t`` with
    weight ``clip(g / s - 1, 0, 1)``, ``g`` the arc length from ``t`` to the nearest own foot or
    end of the edge: none within one spacing of an own node or vertex, full weight from two.
    ``grad`` (points -> (m, 3, 3)): the displacement gradient, which carries a node's
    displacement to its foot on the edge to first order (on SimJEB 148 the rows of the two
    faces then agree: edge refinement rounds 88 -> 32, none left above the budget).
    Returns ``(t, U, weight, info)``."""
    from scipy.spatial import cKDTree

    none = (np.zeros(0), np.zeros((0, 3)), np.zeros(0), {"n_band": 0})
    P, Up = np.asarray(P, float).reshape(-1, 3), np.asarray(Up, float).reshape(-1, 3)
    if len(P) < 2 or not b > a:
        return none
    h = cKDTree(P).query(P, k=2)[0][:, 1] if h is None else np.asarray(h, float)
    h = np.where(np.isfinite(h), h, np.nan)  # a lone node has no neighbour
    if np.isnan(h).all():
        return none
    s_all = float(np.nanmedian(h))
    ts = np.linspace(a, b, max(65, 16 * (len(c.spans) - 1) * (c.p + 1) + 1))
    cs = c.evaluate(ts)
    step = np.linalg.norm(np.diff(cs, axis=0), axis=1)
    arc = np.r_[0.0, np.cumsum(step)]
    if arc[-1] <= 0.0 or not s_all > 0.0:
        return none
    # candidates: within two spacings of the sampled edge; their feet on the polyline of the
    # samples (the two segments at the nearest sample; off the curve by its sag between
    # samples, far below a node spacing)
    most = 2.0 * s_all + float(step.max())
    cand = np.flatnonzero(((P >= cs.min(axis=0) - most) & (P <= cs.max(axis=0) + most)).all(axis=1))
    d0, j = cKDTree(cs).query(P[cand], distance_upper_bound=most)
    cand, j = cand[np.isfinite(d0)], j[np.isfinite(d0)]
    if not len(cand):
        return none
    Q = P[cand]
    best_d, t = np.full(len(Q), np.inf), ts[j].copy()
    for i0 in (np.maximum(j - 1, 0), np.minimum(j, len(ts) - 2)):
        e0, e1 = cs[i0], cs[i0 + 1]
        seg = e1 - e0
        f = np.clip(np.einsum("ij,ij->i", Q - e0, seg) / np.maximum(np.einsum("ij,ij->i", seg, seg),
                                                                    1e-300), 0.0, 1.0)
        dd = np.linalg.norm(e0 + f[:, None] * seg - Q, axis=1)
        better = dd < best_d
        best_d[better], t[better] = dd[better], (ts[i0] + f * (ts[i0 + 1] - ts[i0]))[better]
    d = best_d
    near = d <= 2.0 * s_all
    s = float(np.nanmedian(h[cand][near])) if np.isfinite(h[cand][near]).any() else s_all
    pos = np.interp(t, ts, arc)
    anchors = np.sort(np.r_[0.0, arc[-1], np.interp(np.clip(t_own, a, b), ts, arc)])
    k = np.clip(np.searchsorted(anchors, pos), 1, len(anchors) - 1)
    g = np.minimum(pos - anchors[k - 1], anchors[k] - pos)
    w = np.clip(g / s - 1.0, 0.0, 1.0)
    keep = (d <= s) & (w > 0.0)
    info = {"n_band": int(keep.sum()), "band_spacing_mm": s,
            "largest_gap_mm": float(np.diff(anchors).max())}  # fmt: skip
    tk, rows = t[keep], cand[keep]
    Uk = Up[rows]
    if grad is not None and len(rows):
        Uk = Uk + np.einsum("mij,mj->mi", grad(P[rows]), c.evaluate(tk) - P[rows])
    return tk, Uk, w[keep], info


def _solve_curve(c: Curve, a: float, b: float, ends: np.ndarray, t: np.ndarray,
                 Ut: np.ndarray, ambient, fit_lim: float,
                 band=None) -> tuple[np.ndarray, dict[str, Any]]:  # fmt: skip
    tb, Ub, wb = band if band is not None else (np.zeros(0), np.zeros((0, 3)), np.zeros(0))
    ta, Ua = _artificial(c, a, b, np.r_[t, tb], ambient)
    tt = np.r_[t, tb, ta]
    wt = np.r_[np.ones(len(t)), wb, np.ones(len(ta))]
    A = sp.csr_array(c.design(tt) * wt[:, None]) if len(tt) else sp.csr_array((0, c.n))
    B = np.vstack([Ut.reshape(-1, 3), Ub.reshape(-1, 3), Ua.reshape(-1, 3)]) * wt[:, None]
    g = np.clip(greville(c.knots, c.p), *c.t_range)  # beyond the edge too: a full circle
    ties = curve_ties(c)
    prior = pole_prior(c.evaluate(g), c.design(g), ambient, ties)
    if prior is None:
        prior = np.zeros((ties.n, 3))
    S = second_differences(c.n, 1) @ ties.matrix  # smooth corrections to the prior, as for faces
    A = sp.vstack([A @ ties.matrix, S], format="csr")
    B = np.vstack([B, S @ prior])
    R, QB = r_factor(A, B)
    C = c.design(np.array([a, b])) @ ties.matrix
    x, info = lexlsq([(C, ends)], R, QB, n_rows=len(tt), data_disc=0.5 * fit_lim, prior=prior)
    info["n_artificial"] = int(len(ta))
    return ties.matrix @ x, info


def morph_edge(
    ec: EdgeCurve,
    t: np.ndarray,
    Ut: np.ndarray,
    d_v: np.ndarray,
    ambient,
    fit_lim_mm: float,
    max_rounds: int,
    near: tuple[np.ndarray, ...] | None = None,
) -> EdgeMorph:
    """Gaun's curve morph of one edge with refinement on measured error (module docstring).
    ``near``: the CAD foot points, displacements and spacings of the adjacent faces' training
    nodes, edge data where the edge's own nodes leave gaps (``band_samples``)."""
    c, a, b = ec.curve, ec.a, ec.b
    ends = np.vstack([d_v[ec.v0], d_v[ec.v1]])
    none = (np.zeros(0), np.zeros((0, 3)), np.zeros(0), {"n_band": 0})
    grad = getattr(ambient, "gradient", None)
    tb, Ub, wb, binfo = band_samples(c, a, b, t, *near, grad=grad) if near is not None else none
    history: list[dict[str, Any]] = []
    rounds = 0
    while True:
        x, info = _solve_curve(c, a, b, ends, t, Ut, ambient, fit_lim_mm, (tb, Ub, wb))
        moved = c.with_poles(c.poles + x)
        dist = moved.project(c.evaluate(t) + Ut, t)[1] if len(t) else np.zeros(0)
        resid = float(dist.max()) if len(t) else 0.0
        # the band samples are measured too (weighted): an edge without nodes must still
        # follow its neighbours' nodes, or the faces that follow the edge cannot
        dist_b = moved.project(c.evaluate(tb) + Ub, tb, 3)[1] * wb if len(tb) else np.zeros(0)
        resid_b = float(dist_b.max()) if len(tb) else 0.0
        history.append({"degree": c.p, "poles": c.n, "eq21_max_mm": resid,
                        "band_max_mm": resid_b})  # fmt: skip
        if max(resid, resid_b) <= fit_lim_mm or rounds >= max_rounds:
            break
        if c.p < MIN_DEGREE:
            c = elevate(c, MIN_DEGREE)
        else:
            ks = c.spans
            bad = np.r_[t[dist > fit_lim_mm], tb[dist_b > fit_lim_mm]]
            idx = np.unique(np.clip(np.searchsorted(ks, bad, side="right") - 1, 0, len(ks) - 2))
            new = 0.5 * (ks[idx] + ks[idx + 1])
            if not len(new) or len(ks) - 1 + len(new) > MAX_SPANS:
                break
            c = insert_knots(c, new)
        rounds += 1
    info.update(n_nodes=int(len(t)), eq21_max_mm=resid, rounds=rounds, history=history,
                band_max_mm=resid_b, **binfo)
    return EdgeMorph(ec.edge, c, x, a, b, ec.v0, ec.v1, info)


def morph_edges(
    assoc: Association,
    U: np.ndarray,
    curves: Mapping[int, EdgeCurve],
    d_v: np.ndarray,
    ambient,
    fit_lim_mm: float,
    max_rounds: int,
    cancel_check: Callable[[], None] | None = None,
    near: Callable[[int], tuple[np.ndarray, ...]] | None = None,
) -> dict[int, EdgeMorph]:
    """Every non-degenerate edge morphed from its training edge nodes (vertex nodes excluded:
    they enter through the end equations); ``near(e)``: the CAD foot points, displacements
    and spacings of the training nodes of the faces adjacent to edge ``e``
    (``band_samples``)."""
    en, ee, et = _edge_feet(assoc)
    out: dict[int, EdgeMorph] = {}
    for e, ec in curves.items():
        if ec.curve is None:
            continue
        if cancel_check is not None:
            cancel_check()
        sel = np.flatnonzero(ee == e)
        nodes, first = np.unique(en[sel], return_index=True)
        t = et[sel][first]
        feet = _foot_points(ec, t)
        inner = np.ones(len(t), bool)
        for v in (ec.v0, ec.v1):
            vp = ec.curve.evaluate(np.array([ec.a if v == ec.v0 else ec.b]))[0]
            inner &= np.linalg.norm(feet - vp, axis=1) > TIE_MM
        out[e] = morph_edge(ec, t[inner], U[nodes[inner]], d_v, ambient, fit_lim_mm, max_rounds,
                            near(e) if near is not None else None)
    return out


def kept_face_shifts(
    edges: Mapping[int, EdgeMorph],
    edge_faces,
    kept: Mapping[int, AnalyticFace],
) -> dict[int, float]:
    """Per kept analytic face: the largest move that puts the morphed edges it shares with a
    morphed face onto its refit (the data at the edge vs the refit). A face whose move
    exceeds the edge share reverts before any face is solved (no repeated solves)."""
    out: dict[int, float] = {}
    for e, em in edges.items():
        faces = set(edge_faces[e])
        ks = faces & set(kept)
        if not ks or not faces - set(kept):
            continue
        t = np.linspace(em.a, em.b, N_CHECK)
        pts = em.points(t)
        for k in ks:
            af = kept[k]
            shift = float(np.linalg.norm(primitive_project(af.kind, af.refit, pts) - pts,
                                         axis=1).max())  # fmt: skip
            out[k] = max(out.get(k, 0.0), shift)
    return out


__all__ = ["EdgeMorph", "band_samples", "kept_face_shifts", "morph_edge", "morph_edges",
           "vertex_displacements"]
