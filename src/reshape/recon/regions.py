"""The regions of a mesh as Mode 1 finds them, for the reconstruction and for inspection before
it (``api.mesh_segmentation``).

Sharp and tangent edges (``edges.classify_ta``, sharp ones confirmed by the shape around them:
``creases``) separate the mesh into groups; the segmentation
(``segment``) splits and merges them into regions with one surface each; every accepted fit is
re-tested on its whole region (vertices within the tolerance, facets consistent with the mesh's
faceting error), and a region that fails gets the simplest type that passes or none (freeform).
The inspection view and the solid are built from the same ``Regions``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import fits as F
from .creases import confirm_creases
from .edges import INTERIOR, SHARP, TANGENT, classify_ta
from .meshgraph import EdgeTable, build_edge_table
from .segment import BSPLINE, FREEFORM, SegParams, _Ctx, segment


@dataclass(frozen=True, slots=True)
class Regions:
    """``labels``: region per triangle; ``types``: the segmentation's type per region;
    ``fits``: the accepted surface per region (``(kind, params)``); ``free``: regions without
    one; ``errors``: per fitted region, the largest and RMS distance of its vertices (mm)."""

    table: EdgeTable
    edge_label: np.ndarray
    labels: np.ndarray
    types: dict[int, str]
    seg: dict[str, Any]
    fits: dict[int, tuple[str, dict]]
    free: list[int]
    errors: dict[int, tuple[float, float]]

    @property
    def max_residual(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for r, (kind, _g) in self.fits.items():
            out[kind] = max(out.get(kind, 0.0), self.errors[r][0])
        return out


def _accepted(seg_fits: dict, types: dict, table: EdgeTable, labels: np.ndarray, tol: float,
              cap: float | None):  # fmt: skip
    ctx = _Ctx(table, cap)
    fits: dict[int, tuple[str, dict]] = {}
    free: list[int] = []
    errors: dict[int, tuple[float, float]] = {}
    for r, kind in types.items():
        f = seg_fits.get(r)
        if kind == FREEFORM or f is None:
            free.append(r)
            continue
        tris = np.flatnonzero(labels == r)
        if not ctx.facet_ok(f.kind, f.params, tris, tol).all():
            _, P, FN, TC, VN = ctx.region_data(tris)
            W = ctx.weights(tris)
            f, ok = F.choose(
                F.TYPE_ORDER,
                lambda k, P=P, FN=FN, TC=TC, VN=VN, W=W: F.fit_type(k, P, FN, TC, VN, W),
                lambda g, tris=tris: (
                    g.max_resid <= tol and ctx.facet_ok(g.kind, g.params, tris, tol).all()
                ),
                tol,
            )
            if not ok or f is None:
                free.append(r)
                continue
        fits[r] = (f.kind, f.params)
        errors[r] = (float(f.max_resid), float(f.rms))
    return fits, free, errors


def facet_cap_mm(sagitta_mm: float) -> float:
    """Bound of the chord error of a mesh's facets (``fits.facet_ok``) from its sagitta
    estimate (``StlMesh.sagitta_mm``): the ``facet_cap_mm`` of Mode 1's regions."""
    return 2.0 * sagitta_mm + 1e-4


def find_regions(
    V: np.ndarray,
    T: np.ndarray,
    *,
    fit_tol_mm: float,
    facet_cap_mm: float | None = None,
    cancel_check: Callable[[], None] | None = None,
    freeform: bool = True,
) -> Regions:
    cancel = cancel_check or (lambda: None)
    table = build_edge_table(V, T)
    # sharp edges below 60 degrees that one smooth surface holds within the tolerance are not
    # creases (``creases``: the facets of a coarse or anisotropic freeform tessellation)
    edge_label = confirm_creases(table, np.asarray(classify_ta(table)), fit_tol_mm)
    cut = edge_label != INTERIOR  # sharp and tangent boundaries both separate regions
    cancel()
    labels, types, seg = segment(
        table,
        cut,
        SegParams(
            tau_mm=fit_tol_mm,
            facet_cap_mm=facet_cap_mm,
            freeform_fit=freeform,
        ),  # fmt: skip
        sharp=edge_label == SHARP,
    )
    cancel()
    fits, free, errors = _accepted(seg.pop("fits"), types, table, labels, fit_tol_mm,
                                   facet_cap_mm)  # fmt: skip
    return Regions(table, edge_label, labels, types, seg, fits, free, errors)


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
    "facet_cap_mm",
    "find_regions",
    "region_rows",
]
