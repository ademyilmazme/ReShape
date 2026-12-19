"""One surface for a selection of faces (Merge Faces with refitting, report 31 section 3).

The selected faces are tessellated finely (a faceted face is its own triangles) into one welded
mesh region, and that region is fitted exactly as Mode 1 fits a mesh region, by its own code:

- **analytic**: ``recon.fits.choose`` over plane, sphere, cylinder, cone, torus: the simplest
  type whose largest vertex distance is within the tolerance and whose facets lie on it;
- **freeform**: a region that is a tube (an airfoil between hub and tip: two boundary loops,
  genus 0) by ``recon.groupspline.tube_fit`` (one B-spline closed round the tube), any other by
  ``recon.groupspline.freeform_fit`` (one B-spline patch).

Nothing is accepted on a weaker test than a Mode 1 region: the same vertex distance and facet
consistency. The face is then rebuilt on the surface by ``kernel.edit_ops.rebuild_faces``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..kernel.shapes import ShapeHandle
from ..kernel.tessellate import tessellate
from ..recon import fits as F
from ..recon.groupspline import freeform_fit, tube_fit
from ..recon.meshctx import MeshCtx
from ..recon.meshgraph import build_edge_table
from ..recon.segment import SegParams

DEFLECTION_SHARE = 0.1  # tessellation chord error of curved faces, share of the tolerance


@dataclass(frozen=True, slots=True)
class Refit:
    """An accepted surface for a region: its kind (``plane``, ..., ``bspline``), parameters in
    ``recon.fits`` conventions, the region's vertices and the largest vertex distance."""

    kind: str
    params: dict[str, Any]
    points: np.ndarray
    max_resid: float
    rms: float
    detail: dict[str, Any] = field(default_factory=dict)


def region_mesh(handle: ShapeHandle, faces, tol_mm: float, fm=None
                ) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Vertices and triangles of the faces ``faces`` (0-based), welded across their shared
    edges, tessellated to ``DEFLECTION_SHARE * tol_mm`` (``fm``: that tessellation, made once
    for several regions)."""
    if fm is None:
        fm = region_tessellation(handle, tol_mm)
    keep = np.isin(fm.face_index, np.asarray(list(faces), np.int64))
    vi, inv = np.unique(fm.triangles[keep], return_inverse=True)
    return fm.vertices[vi], inv.reshape(-1, 3)


def region_tessellation(handle: ShapeHandle, tol_mm: float):
    """The tessellation ``region_mesh`` cuts its regions from."""
    return tessellate(handle, max(DEFLECTION_SHARE * tol_mm, 1e-4), 0.2)


def _params(tol_mm: float) -> SegParams:
    return SegParams(tau_mm=float(tol_mm), facet_check=True)


def fit_analytic(V: np.ndarray, T: np.ndarray, tol_mm: float) -> Refit | None:
    """The simplest primitive within the tolerance (``recon.fits.choose``), or ``None``."""
    table = build_edge_table(V, T)
    ctx = MeshCtx(table)
    tris = np.arange(len(T))
    _, P, FN, TC, VN = ctx.region_data(tris)
    W = ctx.weights(tris)

    def accepted(f) -> bool:
        return f.max_resid <= tol_mm and bool(ctx.facet_ok(f.kind, f.params, tris, tol_mm).all())

    fit, ok = F.choose(F.TYPE_ORDER, lambda k: F.fit_type(k, P, FN, TC, VN, W), accepted, tol_mm)
    if fit is None or not ok:
        return None
    return Refit(fit.kind, fit.params, P, float(fit.max_resid), float(fit.rms))


def fit_bspline(V: np.ndarray, T: np.ndarray, tol_mm: float) -> Refit | None:
    """One B-spline: closed round a tube, else a patch (``recon.groupspline``), or ``None``."""
    table = build_edge_table(V, T)
    ctx = MeshCtx(table)
    tris = np.arange(len(T))
    params = _params(tol_mm)
    got = tube_fit(ctx, table, tris, params)
    route = "tube"
    if got is None:
        crease = np.zeros(0, np.int64)
        got = freeform_fit(ctx, table, tris, crease, params)
        route = "patch"
    if got is None:
        return None
    fit, res = got
    if getattr(res, "split_u", None) is not None:
        return None  # a wrapped patch that Mode 1 would split in two: not one face
    shape = res.surface.shape
    return Refit("bspline", fit.params, V, float(fit.max_resid), float(fit.rms),
                 {"route": route, "poles": [int(shape[0]), int(shape[1])],
                  "closure": res.surface.closure or "open"})  # fmt: skip


def refit(handle: ShapeHandle, faces, tol_mm: float, method: str = "auto"
          ) -> tuple[Refit | None, str]:  # fmt: skip
    """A surface for the region ``faces`` by ``method`` (``analytic``, ``freeform`` or ``auto``:
    analytic first). Returns the fit or ``(None, reason)``."""
    V, T = region_mesh(handle, faces, tol_mm)
    if len(T) < 2:
        return None, "the selection has no area"
    if method in ("auto", "analytic"):
        got = fit_analytic(V, T, tol_mm)
        if got is not None or method == "analytic":
            return got, "" if got else f"no plane, cylinder, cone, sphere or torus within " \
                                       f"{tol_mm:g} mm"  # fmt: skip
    got = fit_bspline(V, T, tol_mm)
    return got, "" if got else f"no B-spline surface within {tol_mm:g} mm"


__all__ = ["Refit", "fit_analytic", "fit_bspline", "refit", "region_mesh", "region_tessellation"]
