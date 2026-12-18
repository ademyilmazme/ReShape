"""The B-spline of a whole group of the segmentation (``segment``): fitted with and without
its creases cut open, accepted like an analytic fit, and split into two twin regions when the
group wraps around; or, for a tube no crease opens (``tube_fit``), one surface closed in u."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import fits as F
from . import workclock
from .meshgraph import EdgeTable

BSPLINE = "bspline"
SPLIT_OVERLAP = 0.03  # parameter overlap of the two surfaces of a split wrapped region


def freeform_fit(ctx, table: EdgeTable, tris: np.ndarray, crease_edges: np.ndarray,
              params: Any) -> tuple[F.Fit, Any] | None:  # fmt: skip
    """B-spline fit of the triangles ``tris`` accepted like an analytic fit (vertex distance
    within tau, facet-consistent); ``crease_edges`` (edge-table indices) are sharp edges with
    both triangles in ``tris`` (the region is cut open there). ``(Fit, FreeformResult)``."""
    from .freeform import FACET_WEIGHT, fit_freeform

    vi, inv = np.unique(ctx.T[tris], return_inverse=True)
    crease = np.searchsorted(vi, table.edges[crease_edges]) if len(crease_edges) else None
    # cut open along the creases and not: a real crease (a trailing edge) smoothed over leaves
    # facets off the surface, while a false one (a tightly curved strip of a coarse mesh) cut
    # open makes the surface fold; the accepted fit whose facets lie closest is taken
    best = None
    variants = [(cr, w) for w in (0.0, FACET_WEIGHT)
                for cr in ((crease, None) if crease is not None else (None,))]  # fmt: skip
    for cr, w in variants:
        if best is not None and w > 0.0:
            break  # the facets as data only when no fit of the vertices alone holds them
        res = fit_freeform(ctx.V[vi], inv.reshape(-1, 3), params.tau_mm, crease=cr,
                           facet_weight=w,
                           mdl_sigma0=getattr(params, "mdl_sigma0", None))  # fmt: skip
        if res is None or res.max_resid > params.tau_mm:
            continue
        g = {"surface": res.surface}
        if params.facet_check and not ctx.facet_ok(BSPLINE, g, tris, params.tau_mm).all():
            continue
        far = float(F.facet_distance(BSPLINE, g, ctx.V, ctx.T[tris]).max())
        if best is None or far < best[0]:
            best = (far, F.Fit(BSPLINE, g, res.max_resid, res.rms), res)
    return None if best is None else best[1:]


def tube_fit(ctx, table: EdgeTable, tris: np.ndarray, params: Any,
             deadline: float | None = None) -> tuple[F.Fit, Any] | None:  # fmt: skip
    """B-spline closed in u of a group that is a tube (two ends, holes filled for the
    parameters only), accepted like any fit (vertices within tau, facet-consistent), by two
    routes:

    * **map** (``recon.tube``): the region cut open and mapped onto a square; periodic first,
      then with its facets as data, then c0 at the cut (the tightest ridge between the ends:
      an airfoil's trailing edge). The cut does not seek the classifier's sharp edges: on a
      tessellated airfoil many are facet angles, and a cut through them zigzags across the
      trailing edge, which then folds in the parameters;
    * **sections** (``recon.sections``): planar sections across the span, anchored at their
      sharpest end (a corner of the section where there is one), lofted, refitted on the
      vertices and the sections; c0 along the anchors when most sections have a corner there
      (then periodic), else periodic. Its parameters come from the sections, so it does not
      fold where the map does (a thin trailing edge beside a crooked cut).

    Of the two routes' accepted fits the one with the smaller largest vertex distance is kept
    (the map's on a tie). ``None`` when the group is no tube or no closed surface holds it."""
    from .freeform import cut_open
    from .sections import fit_sections
    from .tube import tube_topology

    vi, inv = np.unique(ctx.T[tris], return_inverse=True)
    # a vertex where two boundary loops touch (an island at a corner of another) is split, one
    # copy per fan of triangles around it: the loops are then each a simple cycle
    lt, un = cut_open(inv.reshape(-1, 3), np.zeros((0, 2), np.int64))
    P = ctx.V[vi[un]]
    topo = tube_topology(P, lt)
    if topo is None:
        return None

    def accepted(res) -> bool:
        if res is None or res.max_resid > params.tau_mm:
            return False
        g = {"surface": res.surface}
        return not params.facet_check or bool(ctx.facet_ok(BSPLINE, g, tris, params.tau_mm).all())

    best = _map_tube(ctx, table, tris, params, deadline, vi, un, P, lt, topo, accepted)
    if deadline is None or workclock.now() <= deadline:
        sec = fit_sections(P, lt, *topo, params.tau_mm, deadline=deadline,
                           accept=lambda r: (best is None or r.max_resid < best.max_resid)
                           and accepted(r))  # fmt: skip
        if sec is not None:
            best = sec
    if best is None:
        return None
    return F.Fit(BSPLINE, {"surface": best.surface}, best.max_resid, best.rms), best


def _map_tube(ctx, table, tris, params, deadline, vi, un, P, lt, topo, accepted):
    """The map route of ``tube_fit``: its first accepted fit, or ``None``."""
    from .bsurface import C0, PERIODIC
    from .freeform import FACET_WEIGHT
    from .tube import cut_path, fit_tube, parametrise_tube

    ing = np.zeros(ctx.m, bool)
    ing[tris] = True
    e = np.flatnonzero(ing[table.tri[:, 0]] & ing[table.tri[:, 1]])
    d = ctx.cen[table.tri[e, 1]] - ctx.cen[table.tri[e, 0]]
    u = table.direction[e]
    width = np.linalg.norm(d - (d * u).sum(1, keepdims=True) * u, axis=1)
    # the ridge as vertex pairs of the split region (a pinched vertex: each of its copies)
    first = np.full(len(vi), -1, np.int64)
    first[un[::-1]] = np.arange(len(un))[::-1]
    ridge = (first[np.searchsorted(vi, table.edges[e])],
             table.alpha[e] / np.maximum(width, 1e-12))  # fmt: skip
    path = cut_path(P, lt, *topo, ridge=ridge)
    if path is None:
        return None
    par = parametrise_tube(P, lt, *topo, path)
    if par is None:
        return None
    order = [(PERIODIC, 0.0), (PERIODIC, FACET_WEIGHT), (C0, 0.0)]
    for closure, w in order:
        if deadline is not None and workclock.now() > deadline:
            return None
        res = fit_tube(P, par, params.tau_mm, closure, facet_weight=w, deadline=deadline)
        if accepted(res):
            return res
    return None


def freeform_regions(tris: np.ndarray, fit: F.Fit, res: Any, first_label: int):
    """The region(s) of an accepted group B-spline: one, or two on either side of the split
    line of a wrapped region (each with its part of the surface and its twin)."""
    if res.split_u is None:
        return [(tris, BSPLINE, fit)]
    side = res.tri_uv[:, 0] >= res.split_u
    su = float(res.split_u)
    out = []
    for k, sel in enumerate((~side, side)):
        lo, hi = (0.0, min(1.0, su + SPLIT_OVERLAP)) if k == 0 else (max(0.0, su - SPLIT_OVERLAP),
                                                                      1.0)  # fmt: skip
        g = {
            "surface": fit.params["surface"],
            "u_range": (lo, hi),
            "split": {"u": su, "twin": first_label + 1 - k, "side": -1 if k == 0 else 1},
        }
        out.append((tris[sel], BSPLINE, F.Fit(BSPLINE, g, fit.max_resid, fit.rms)))
    return out


__all__ = ["SPLIT_OVERLAP", "freeform_fit", "freeform_regions", "tube_fit"]
