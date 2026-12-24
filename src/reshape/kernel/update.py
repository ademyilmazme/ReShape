"""A solved surface network as a kernel shape: topology-preserving update of a copy (VS2).

Three steps, kept apart since report 39:

1. **prediction**: the new surface of every face (a morphed patch, or the refit of a face kept
   analytic), a position per vertex and a curve per edge (``morph``);
2. **correction**: the shared vertices and edge curves are fixed for the whole network
   (``surfnet.Skeleton``) and the faces that miss them are corrected (``morph.network``);
3. **realization**: this module and ``kernel.realize``. The kernel shape gets exactly this geometry,
   its tolerances are measured and it is read back. Nothing is approximated here: an edge without
   a solved curve is an error.

What VS2 and VS3 established stays: the working shape is a ``BRepBuilderAPI_Copy`` of the
converted reference (never the reference) with the entity map verified; geometry is replaced in
place with ``BRep_Builder``; seam pcurve pairs in stored order; degenerate edges keep their
pcurves; tolerances are the measured deviations (``ShapeAnalysis_Edge.CheckSameParameter`` at
23/47/101/257 points, vertex distances) times 1.02; faces keep ``Precision::Confusion``; a kept
analytic face gets the refitted ``Geom_*`` surface and pcurves derived in closed form from the
final 3D edges. Nothing is raised to make a check pass: the pipeline reverts a kept face that
is itself farther from an edge or vertex than its share.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..geometry.bcurve import Curve
from ..geometry.bspline import Patch
from ..geometry.primitives import AnalyticFace
from ..surfnet import Skeleton
from ..surfnet.clearance import graded
from .convert import NurbsModel
from .realize import (
    MARGIN,
    MIN_TOL,
    Working,
    curve_to_geom,
    fail,
    invalid_faces,
    realize,
    trim_to_geom,
    working_copy,
)
from .shapes import ShapeHandle

N_FINE = 257  # samples per edge (material points)
FIRST_MM = 0.01  # from its ends to the nearest ones, or the first knot where that is closer


@dataclass(frozen=True, slots=True, eq=False)
class UpdateResult:
    handle: ShapeHandle
    edge_tolerance: dict[int, float]  # 0-based edge index -> measured tolerance set
    vertex_tolerance: np.ndarray
    edge_gap: dict[tuple[int, int], float]  # (edge, face) -> distance measured (0-based)
    vertex_gap: dict[tuple[int, int], float]  # (vertex, face) -> the same at a vertex
    vertex_faces: tuple[frozenset[int], ...] = ()  # per vertex: 0-based faces meeting there
    report: dict[str, Any] = field(default_factory=dict)


def vertex_faces(work: Working) -> tuple[frozenset[int], ...]:
    out: list[set[int]] = [set() for _ in work.handle.index.vertices]
    for r in work.records:
        for ent in r.entries:
            out[r.v0].add(ent.fk)
            out[r.v1].add(ent.fk)
    return tuple(frozenset(f) for f in out)


def update_geometry(
    model: NurbsModel,
    morphed: tuple[Patch, ...],
    skeleton: Skeleton,
    *,
    fit_tol_mm: float,
    analytic: Mapping[int, AnalyticFace] | None = None,
    trims: Mapping[tuple[int, int], Curve] | None = None,
) -> UpdateResult:
    """Replace every face surface of a copy of ``model.handle`` by ``morphed[k]`` (or, for the
    faces in ``analytic``, by the refitted analytic surface) and its edges and vertices by those of
    ``skeleton`` (module docstring). Topology and entity order are unchanged. ``fit_tol_mm``: how
    closely the edge curves were interpolated. ``trims``: the solved trimming curves by edge and
    face, where they are not the reference's; a face the kernel finds invalid with them keeps
    those. Raises ``AnalyticFaceError`` if a kept face cannot be given consistent pcurves."""
    t0 = time.perf_counter()
    A: Mapping[int, AnalyticFace] = analytic or {}

    def params(e: int, a: float, b: float) -> np.ndarray:
        if e not in skeleton.edges:  # a degenerate edge has no curve
            return np.linspace(a, b, N_FINE)
        P = skeleton.points(e, np.linspace(a, b, 65))
        length = float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())
        # an edge kept beside another one at a tip has knots close to it (``surfnet.tips``)
        first = np.diff(np.unique(skeleton.edges[e].curve.knots))[[0, -1]].min() / (b - a) * length
        return graded(a, b, N_FINE, length, min(FIRST_MM, float(first)))

    work = working_copy(model, morphed, params)
    missing = [r.e + 1 for r in work.records if not r.degenerate and r.e not in skeleton.edges]
    if missing:
        raise fail(f"the solved skeleton has no curve for the edges {missing[:10]}")
    curves = {e: curve_to_geom(s.curve) for e, s in skeleton.edges.items()}
    for r in work.records if trims else ():
        for ent in r.entries:
            if (new := trims.get((r.e, ent.fk))) is not None:
                ent.pcs, ent.uv = [trim_to_geom(new)], [new.evaluate(r.t)[:, :2]]
    # pcurve evaluation agrees with the 3D samples within the edge fit tolerance
    got, back = realize(work, morphed, A, skeleton.vertices, curves, fit_tol_mm)
    conv = model.handle
    result = ShapeHandle.from_shape(work.handle.shape, f"morph:{conv.origin}",
                                    prefix=conv.index.prefix)  # fmt: skip
    if trims and (bad := set(invalid_faces(result, {k for _, k in trims}))):
        rest = {use: c for use, c in trims.items() if use[1] not in bad}
        return update_geometry(model, morphed, skeleton, fit_tol_mm=fit_tol_mm, analytic=analytic,
                               trims=rest)  # fmt: skip
    report = {
        "method": "topology-preserving update of a copy of the converted reference "
                  "(Phase 3 probe); tolerances measured, never raised to pass a check",
        "shared_entities": "solved skeleton of the surface network",
        "edge_curve_fit_tol_mm": fit_tol_mm,
        "edge_curve_fit_dev_max_mm": max(
            (s.interpolation_mm for s in skeleton.edges.values()), default=0.0),
        "edge_fit_fallbacks": {
            work.handle.index.edges[e]: {"note": f"interpolation with {s.curve.n} poles",
                                         "deviation_at_samples_mm": s.interpolation_mm}
            for e, s in skeleton.edges.items() if s.interpolation_mm > fit_tol_mm},
        "edge_tolerance_max_mm": max(got.edge.values(), default=MIN_TOL),
        "vertex_tolerance_max_mm": float(got.vertex.max(initial=MIN_TOL)),
        "face_tolerance_mm": MIN_TOL,
        "analytic_faces_kept": sorted(k + 1 for k in A),
        "trimming_curves_renewed": sorted((e + 1, k + 1) for e, k in trims or ()),
        "readback": back,
        "margin": MARGIN,
        "seconds": time.perf_counter() - t0,
    }  # fmt: skip
    return UpdateResult(result, got.edge, got.vertex, got.edge_gap, got.vertex_gap,
                        vertex_faces(work), report)  # fmt: skip


__all__ = ["UpdateResult", "invalid_faces", "update_geometry"]
