"""The regions of a mesh as Mode 1 finds them, for the reconstruction and for inspection before
it (``api.mesh_segmentation``).

Sharp and tangent edges (``edges.classify_ta``, sharp ones confirmed by the shape around them:
``creases``) separate the mesh into groups; the segmentation
(``segment``) splits and merges them into regions with one surface each; every accepted fit is
re-tested on its whole region (vertices within the tolerance, facets consistent with the mesh's
faceting error), and a region that fails gets the simplest type that passes or none (freeform).
The inspection view and the solid are built from the same ``Regions``.

What the split of a group leaves over between its surfaces has not been tried as a whole. For an
ordinary mesh a second network is made then (``ranking``). One of more than ``MOST_FACETS``
triangles gets none for so little, and there each such piece is tried here: the 13 of the turbine
blade of report 42 (2 to 16 facets each) are a plane or a torus within the tolerance.

A strip of facets between two arcs shows one curvature only. A sphere goes through its vertices
whatever it was cut from, and has fewer parameters than the cone, so the two sides of a V-groove
were spheres, as were the 45 degree chamfers of a disk with noise in its vertices (radius 119). A
cylinder or cone that is as close to the vertices, and closer to the facets, is the surface
(``_shown``): its straight lines are in the mesh.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..kernel.facets import MOST_FACETS
from . import fits as F
from . import workclock
from .absorb import reunite
from .creases import confirm_creases
from .edges import INTERIOR, SHARP, TANGENT, classify_ta
from .gaps import WALL
from .merge import TOLD
from .meshctx import DOUBLY_CURVED, INNER
from .meshgraph import EdgeTable, build_edge_table, members
from .misfit import PARAMETERS
from .segment import (
    BSPLINE,
    FREEFORM,
    WORK_BUDGET,
    Groups,
    SegParams,
    _Ctx,
    _freeform,
    group_regions,
    join_groups,
    straightened,
)
from .sortout import ALIKE


@dataclass(frozen=True, slots=True)
class Regions:
    """``labels``: region per triangle; ``types``: the segmentation's type per region;
    ``fits``: the accepted surface per region (``(kind, params)``); ``free``: regions without
    one; ``errors``: per fitted region, the largest and RMS distance of its vertices (mm);
    ``groups``: the regions within the groups, before those of all were joined."""

    table: EdgeTable
    edge_label: np.ndarray
    labels: np.ndarray
    types: dict[int, str]
    seg: dict[str, Any]
    fits: dict[int, tuple[str, dict]]
    free: list[int]
    errors: dict[int, tuple[float, float]]
    groups: Groups


def _shown(ctx, f, tris: np.ndarray, tol: float):
    """``f``, or the cylinder or cone the region ``tris`` is on as closely when ``f`` is a sphere
    or a torus and the mesh shows one curvature only (module notes)."""
    if f.kind not in DOUBLY_CURVED or ctx.inner_vertices(tris) >= INNER:
        return f
    _, P, FN, TC, VN = ctx.region_data(tris)
    W = ctx.weights(tris)

    def near(g) -> bool:  # (of noise the largest value says less than the mean one)
        return g.max_resid <= tol and (g.rms <= ALIKE * f.rms
                                       or g.max_resid <= F.EXACT_FRACTION * tol)  # fmt: skip

    def far(g) -> float:
        return float(F.facet_distance(g.kind, g.params, ctx.V, ctx.T[tris]).max())

    for kind in ("cylinder", "cone"):
        g = F.fit_type(kind, P, FN, TC, VN, W) if len(P) >= PARAMETERS[kind] + TOLD else None
        if (g is not None and near(g) and far(g) <= far(f)
                and ctx.facet_ok(kind, g.params, tris, tol).all()):  # fmt: skip
            return g
    return f


def _accepted(seg_fits: dict, types: dict, table: EdgeTable, labels: np.ndarray, tol: float,
              cap: float | None):  # fmt: skip
    ctx, tris_of = _Ctx(table, cap), members(labels)
    until = workclock.now() + (WORK_BUDGET if len(labels) > MOST_FACETS else 0.0)  # (left over)
    fits: dict[int, tuple[str, dict]] = {}
    free: list[int] = []
    errors: dict[int, tuple[float, float]] = {}
    for r, kind in types.items():
        f = None if kind == FREEFORM else seg_fits.get(r)
        if f is None and workclock.now() >= until:
            free.append(r)
            continue
        tris = tris_of[r]
        # (each triangle of a large wall was tested when the wall took it: ``walls``, ``merge``)
        told = (f is not None and f.kind == BSPLINE and len(tris) > WALL
                and not f.params["surface"].swept)  # fmt: skip
        if f is None or not (told or ctx.holds(f, tris, tol)):
            _, P, FN, TC, VN = ctx.region_data(tris)
            W = ctx.weights(tris)

            def accepted(g, tris=tris) -> bool:
                return g.max_resid <= tol and ctx.facet_ok(g.kind, g.params, tris, tol).all()

            f, ok = F.choose(
                F.TYPE_ORDER,
                lambda k, P=P, FN=FN, TC=TC, VN=VN, W=W: F.fit_type(k, P, FN, TC, VN, W),
                accepted,
                tol,
                ctx.facets_exact(tris, tol),
            )
            if not ok or f is None:
                free.append(r)
                continue
            f = straightened(ctx, tris, f, accepted, tol)
        f = _shown(ctx, f, tris, tol)
        fits[r] = (f.kind, f.params)
        errors[r] = (float(f.max_resid), float(f.rms))
    return fits, free, errors


def find_regions(
    V: np.ndarray,
    T: np.ndarray,
    *,
    fit_tol_mm: float,
    facet_cap_mm: float | None = None,
    cancel_check: Callable[[], None] | None = None,
    freeform: bool = True,
    select_from: Regions | None = None,
) -> Regions:
    """The regions of the segmentation; with ``select_from`` (its result on this mesh, with the
    same options), the network of least description length made from the same groups, those left
    without a surface fitted as a whole first (``absorb.reunite``)."""
    cancel = cancel_check or (lambda: None)
    params = SegParams(tau_mm=fit_tol_mm, facet_cap_mm=facet_cap_mm, freeform_fit=freeform,
                       global_select=select_from is not None)  # fmt: skip
    if select_from is None:
        table = build_edge_table(V, T)
        # sharp edges below 60 degrees that one smooth surface holds within the tolerance are
        # not creases (``creases``: the facets of a coarse or anisotropic freeform tessellation)
        edge_label = confirm_creases(table, np.asarray(classify_ta(table)), fit_tol_mm)
        cancel()
        # sharp and tangent boundaries both separate regions
        groups = group_regions(table, edge_label != INTERIOR, params,
                               sharp=edge_label == SHARP)  # fmt: skip
        cancel()
    else:
        table, edge_label, groups = select_from.table, select_from.edge_label, select_from.groups
        *parts, n = reunite(groups.ctx, table, groups.labels, groups.types, groups.fits, params,
                            edge_label == SHARP, edge_label == INTERIOR, _freeform,
                            workclock.now() + params.select_work,
                            untried=groups.info["timed_out"])  # fmt: skip
        groups = replace(groups, labels=parts[0], types=parts[1], fits=parts[2],
                         info={**groups.info, "n_groups_reunited": n})  # fmt: skip
    labels, types, seg = join_groups(groups, table, params, edge_label == SHARP)
    if seg.get("n_groups_reunited"):
        seg["global_select"]["changed"] = True
    cancel()
    fits, free, errors = _accepted(seg.pop("fits"), types, table, labels, fit_tol_mm,
                                   facet_cap_mm)  # fmt: skip
    return Regions(table, edge_label, labels, types, seg, fits, free, errors, groups)


def region_rows(regions: Regions) -> list[dict[str, Any]]:
    """Per region: id, surface kind (``freeform``: none), triangles, area (mm^2) and fitting
    error (largest and RMS distance of its vertices, mm; ``None`` without a surface)."""
    t = regions.table
    area = np.bincount(regions.labels, weights=t.tri_area, minlength=len(regions.types))
    count = np.bincount(regions.labels, minlength=len(regions.types))
    rows = []
    for r in sorted(regions.types):
        kind = regions.fits[r][0] if r in regions.fits else FREEFORM
        err = regions.errors.get(r)
        rows.append({
            "region": int(r), "kind": kind, "n_triangles": int(count[r]),
            "area_mm2": float(area[r]),
            "max_error_mm": None if err is None else err[0],
            "rms_error_mm": None if err is None else err[1],
        })  # fmt: skip
    return rows


def region_surfaces(V: np.ndarray, T: np.ndarray, labels: np.ndarray,
                    fits: dict) -> dict[str, Any]:  # fmt: skip
    """What a network's regions are, and per type how far their vertices are from the surfaces."""
    counts: dict[str, int] = {}
    worst: dict[str, float] = {}
    regions = members(labels)
    for r, tris in regions.items():
        k = fits[r][0] if r in fits else FREEFORM
        counts[k] = counts.get(k, 0) + 1
        if r in fits:
            d = np.abs(F.residuals(*fits[r], V[np.unique(T[tris])]))
            worst[k] = max(worst.get(k, 0.0), float(d.max()))
    return {
        "region_types": counts,
        "freeform_regions": sum(r not in fits for r in regions),
        "freeform_faces": sum(k == BSPLINE for k, _g in fits.values()),
        "freeform_surfaces": [{"region": r, **g["surface"].to_dict()}
                              for r, (k, g) in sorted(fits.items()) if k == BSPLINE],
        "fit_max_residual_mm": worst,
    }  # fmt: skip


def edge_sets(regions: Regions) -> dict[str, np.ndarray]:
    """Mesh edges as ``(k, 2)`` vertex pairs: ``sharp`` and ``tangent`` (the classifier's
    feature edges) and ``boundary`` (between two regions)."""
    t = regions.table
    a, b = regions.labels[t.tri[:, 0]], regions.labels[t.tri[:, 1]]
    return {
        "sharp": t.edges[regions.edge_label == SHARP],
        "tangent": t.edges[regions.edge_label == TANGENT],
        "boundary": t.edges[a != b],
    }


@dataclass(frozen=True, slots=True)
class MeshSegmentation:
    """The segmentation of a mesh for display (``api.mesh_segmentation``): the mesh (mm), the
    region of each triangle, one row per region (``region_rows``), the edge sets
    (``edge_sets``) and what was done (tolerance, counts, seconds)."""

    vertices: np.ndarray
    triangles: np.ndarray
    labels: np.ndarray
    regions: tuple[dict[str, Any], ...]
    edges: dict[str, np.ndarray]
    info: dict[str, Any]


__all__ = [
    "BSPLINE",
    "FREEFORM",
    "MeshSegmentation",
    "Regions",
    "edge_sets",
    "find_regions",
    "region_rows",
    "region_surfaces",
]
