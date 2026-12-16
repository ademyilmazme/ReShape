"""The B-spline of a whole group of the segmentation (``segment``): fitted with and without
its creases cut open, accepted like an analytic fit, and split into two twin regions when the
group wraps around."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import fits as F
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
                           facet_weight=w)  # fmt: skip
        if res is None or res.max_resid > params.tau_mm:
            continue
        g = {"surface": res.surface}
        if params.facet_check and not ctx.facet_ok(BSPLINE, g, tris, params.tau_mm).all():
            continue
        far = float(F.facet_distance(BSPLINE, g, ctx.V, ctx.T[tris]).max())
        if best is None or far < best[0]:
            best = (far, F.Fit(BSPLINE, g, res.max_resid, res.rms), res)
    return None if best is None else best[1:]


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


__all__ = ["SPLIT_OVERLAP", "freeform_fit", "freeform_regions"]
