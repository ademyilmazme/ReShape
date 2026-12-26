"""The B-spline of a whole group of the segmentation (``segment``): fitted with and without
its creases cut open, accepted like an analytic fit, and split into two twin regions when the
group wraps around; or, for a tube no crease opens (``tube_fit``), one surface closed in u.

Where its vertices show a profile that was turned or extruded, the surface is that one (``swept``).

A group that false creases cut to rags is fitted together with its scraps (``with_scraps``). A
surface within the tolerance of the vertices that leaves some of the facets is held to those
(``held``) before the facets of the whole region become data."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import replace
from functools import wraps
from typing import Any

import numpy as np

from ..core.errors import Cancelled
from . import fits as F
from . import workclock
from .holdfacets import hold_facets
from .meshgraph import EdgeTable
from .swept import fit_swept

_LOG = logging.getLogger("reshape.recon.groupspline")
BSPLINE = "bspline"
SPLIT_OVERLAP = 0.03  # parameter overlap of the two surfaces of a split wrapped region
FEW = 0.05  # share of the facets a surface may leave to be held to them (``held``)
SCRAP_TURN = np.radians(60.0)  # a crease that turns by less may be false (as ``MERGE_CAP``)
SCRAP_SHARE = 0.1  # the scraps joined to a group: together at most this share of its area


def held(ctx, tris: np.ndarray, res: Any, tau: float) -> Any:
    """The fit ``res`` of the triangles ``tris``, if all their facets are consistent with its
    surface, else with the surface held to those it leaves (``holdfacets``), where these are
    ``FEW``: a surface that leaves many has too few vertices to be known between them. ``None``
    unless it then passes the tests of any other fit and nowhere faces the other way."""
    ok = ctx.facet_ok(BSPLINE, {"surface": res.surface}, tris, tau)
    if ok.all():
        return res
    cap = ctx.cap(tris)
    if cap is None or (~ok).mean() > FEW:
        return None
    surface = hold_facets(res.surface, ctx.V, ctx.T[tris], cap + tau, tau)
    if surface is None or not ctx.facet_ok(BSPLINE, {"surface": surface}, tris, tau).all():
        return None
    d = np.abs(surface.distance(ctx.V[np.unique(ctx.T[tris])]))
    at = surface.closest(ctx.cen[tris])[0]
    _x, su, sv = surface.derivatives(at[:, 0], at[:, 1], 1)
    side = np.einsum("ij,ij->i", np.cross(su, sv), ctx.fn[tris])
    if d.max() > tau or side.min() <= 0.0 <= side.max():
        return None
    rms, median = float(np.sqrt(np.mean(d * d))), float(np.median(d))
    return replace(res, surface=surface, max_resid=float(d.max()), rms=rms, median_resid=median)


def guarded(fit: Callable) -> Callable:
    """``fit``, whose errors leave the group without that surface instead of ending the run; they
    are logged and kept in the context (``fit_errors``)."""

    @wraps(fit)
    def one(ctx, *args, **kwargs):
        try:
            return fit(ctx, *args, **kwargs)
        except Cancelled, MemoryError:
            raise
        except Exception as exc:  # noqa: BLE001 - whatever it is, there is no surface
            text = f"{fit.__name__}: {type(exc).__name__}: {exc}"
            _LOG.warning("no surface for a group of facets: %s", text, exc_info=exc)
            vars(ctx).setdefault("fit_errors", []).append(text)
            return None

    return one


@guarded
def swept_fit(ctx, tris: np.ndarray, params: Any, steady: bool = False
              ) -> tuple[F.Fit, Any] | None:  # fmt: skip
    """The turned or extruded surface of the triangles ``tris``, accepted like any other fit. The
    context keeps which sets have none: a tube, an open surface and a wall are all asked for it."""
    key, none = (tris.tobytes(), params.tau_mm, steady), vars(ctx).setdefault("not_swept", set())
    if hash(key) in none:
        return None
    vi, inv = np.unique(ctx.T[tris], return_inverse=True)
    res = fit_swept(ctx.V[vi], inv.reshape(-1, 3), params.tau_mm, steady=steady)
    g = {"surface": None if res is None else res.surface}
    if res is None or (params.facet_check
                       and not ctx.facet_ok(BSPLINE, g, tris, params.tau_mm).all()):  # fmt: skip
        none.add(hash(key))
        return None
    return F.Fit(BSPLINE, g, res.max_resid, res.rms), res


@guarded
def freeform_fit(ctx, table: EdgeTable, tris: np.ndarray, crease_edges: np.ndarray,
              params: Any) -> tuple[F.Fit, Any] | None:  # fmt: skip
    """B-spline fit of the triangles ``tris`` accepted like an analytic fit (vertex distance
    within tau, facet-consistent); ``crease_edges`` (edge-table indices) are sharp edges with
    both triangles in ``tris`` (the region is cut open there). ``(Fit, FreeformResult)``."""
    from .freeform import FACET_WEIGHT, fit_freeform

    if (got := swept_fit(ctx, tris, params)) is not None:
        return got
    vi, inv = np.unique(ctx.T[tris], return_inverse=True)
    crease = np.searchsorted(vi, table.edges[crease_edges]) if len(crease_edges) else None
    # cut open along the creases and not: a real crease (a trailing edge) smoothed over leaves
    # facets off the surface, while a false one (a tightly curved strip of a coarse mesh) cut
    # open makes the surface fold; the accepted fit whose facets lie closest is taken
    best, maps = None, {}
    variants = [(cr, w) for w in (0.0, FACET_WEIGHT)
                for cr in ((crease, None) if crease is not None else (None,))]  # fmt: skip
    for cr, w in variants:
        if best is not None and w > 0.0:
            break  # the facets as data only when no fit of the vertices alone holds them
        res = fit_freeform(ctx.V[vi], inv.reshape(-1, 3), params.tau_mm, crease=cr,
                           facet_weight=w, maps=maps,
                           mdl_sigma0=getattr(params, "mdl_sigma0", None))  # fmt: skip
        if res is None or res.max_resid > params.tau_mm:
            continue
        res = held(ctx, tris, res, params.tau_mm) if params.facet_check else res
        if res is None:
            continue
        g = {"surface": res.surface}
        far = float(F.facet_distance(BSPLINE, g, ctx.V, ctx.T[tris]).max())
        if best is None or far < best[0]:
            best = (far, F.Fit(BSPLINE, g, res.max_resid, res.rms), res)
    return None if best is None else best[1:]


def as_tube(ctx, tris: np.ndarray):
    """The triangles ``tris`` as a region of its own, if that is a tube: ``(vertex numbers, the one
    of them that each of its points is, points, triangles, tube.tube_topology)``, else ``None``.
    A vertex where two boundary loops touch (an island at a corner of another) is split, one copy
    per fan of triangles around it: the loops are then each a simple cycle."""
    from .freeform import cut_open
    from .tube import tube_topology

    vi, inv = np.unique(ctx.T[tris], return_inverse=True)
    lt, un = cut_open(inv.reshape(-1, 3), np.zeros((0, 2), np.int64))
    P = ctx.V[vi[un]]
    topo = tube_topology(P, lt)
    return None if topo is None else (vi, un, P, lt, topo)


@guarded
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
      fold where the map does (a thin trailing edge beside a crooked cut). Where these have no
      anchor in common the parameter round them is a harmonic function (``recon.harmonic``).

    Of the two routes' accepted fits the one with the smaller largest vertex distance is kept
    (the map's on a tie), but a map's that folds (``sections.folded_at``) only for want of another:
    over the slanted ends of three film holes it lay in pleats 0.03 mm^2 large, 0.001 mm from every
    vertex, and no trimming curve could follow the hole's rim on it. A group of more than
    ``sections.MOST_DATA`` vertices is fitted by its sections alone: these are as good with a tenth
    of the data, the map would take minutes. ``None`` when the group is no tube or no closed
    surface holds it."""
    from .sections import MOST_DATA, fit_sections, folded_at
    from .slicing import ROUND, RULED, SPAN

    if (got := swept_fit(ctx, tris, params)) is not None:
        return got
    if (tube := as_tube(ctx, tris)) is None:
        return None
    vi, un, P, lt, topo = tube

    def accepted(res):
        if res is None or res.max_resid > params.tau_mm:
            return None
        return held(ctx, tris, res, params.tau_mm) if params.facet_check else res

    best = None
    if len(P) <= MOST_DATA:
        best = _map_tube(ctx, table, tris, params, deadline, vi, un, P, lt, topo, accepted)
    least = np.inf  # (a fold counts as no fit: the ends of the map are the region's)
    if best is not None and not len(folded_at(best.surface, 0.0, 1.0)):
        least = best.max_resid

    def better(res) -> bool:
        nonlocal best, least
        got = accepted(res) if res.max_resid < least else None
        if got is not None:
            best, least = got, got.max_resid
        return got is not None

    if deadline is None or workclock.now() <= deadline:
        axes = (SPAN,) if np.isfinite(least) else (SPAN, RULED, ROUND)  # (a map holds it)
        fit_sections(P, lt, *topo, params.tau_mm, deadline=deadline, accept=better, along=axes)
    if best is None:
        return None
    return F.Fit(BSPLINE, {"surface": best.surface}, best.max_resid, best.rms), best


def with_scraps(ctx, table: EdgeTable, tris: np.ndarray, piece: np.ndarray,
                fixed: np.ndarray) -> np.ndarray | None:  # fmt: skip
    """The group ``tris`` with the scraps beside it, ``None`` when it has none. On a coarse mesh
    the facets of a tightly curved strip (the edges of a vane) meet at angles like those of a
    crease here and there, and what lies between such edges, one triangle or a few, is a group of
    its own. No closed surface holds what is left, a tube with forty ragged holes; one through all
    of it does (NASA LPT vane: 7502 of 7783 triangles). A piece (``piece``: its number per triangle)
    is a scrap where the greater part of its border with the group, and with the scraps found
    before it, turns by less than ``SCRAP_TURN``. Triangles that are ``fixed`` are none."""
    inside = np.zeros(ctx.m, bool)
    inside[tris] = True
    a, b = table.tri.T
    long = np.linalg.norm(ctx.V[table.edges[:, 1]] - ctx.V[table.edges[:, 0]], axis=1)
    low = long * (table.alpha < SCRAP_TURN)
    n = int(piece.max()) + 1
    size = np.bincount(piece, weights=ctx.area, minlength=n)
    left = SCRAP_SHARE * float(ctx.area[tris].sum())
    grown = False
    while True:
        e = np.flatnonzero(inside[a] != inside[b])
        out = np.where(inside[a[e]], b[e], a[e])
        e, out = e[~fixed[out]], out[~fixed[out]]
        border = np.bincount(piece[out], weights=long[e], minlength=n)
        smooth = np.bincount(piece[out], weights=low[e], minlength=n)
        new = np.flatnonzero((border > 0.0) & (smooth > 0.5 * border))
        new = new[np.argsort(size[new], kind="stable")]
        new = new[np.cumsum(size[new]) <= left]
        if not len(new):
            return np.flatnonzero(inside) if grown else None
        inside |= np.isin(piece, new)
        left -= float(size[new].sum())
        grown = True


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
        res = accepted(fit_tube(P, par, params.tau_mm, closure, facet_weight=w,
                                deadline=deadline))  # fmt: skip
        if res is not None:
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


__all__ = [
    "SPLIT_OVERLAP",
    "as_tube",
    "freeform_fit",
    "freeform_regions",
    "guarded",
    "held",
    "swept_fit",
    "tube_fit",
    "with_scraps",
]
