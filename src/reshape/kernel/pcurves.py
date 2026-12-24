"""Pcurves of the reference that contradict their edge, on its B-spline copy (P5.2).

The morph keeps the stored pcurves of its faces (fixed material points, the S4 premise), so a
pcurve that disagrees with its edge becomes the morphed face boundary. ``repair_pcurves``: a pcurve
that is much farther from its 3D curve than the reference states is projected again, on the
converted copy only (the reference is never touched), measured and kept only where it is better.
What lies within the file's own, loose tolerance is up to ``kernel.settle``.
"""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.Geom2d import Geom2d_BSplineCurve
from OCC.Core.Geom2dAPI import Geom2dAPI_Interpolate
from OCC.Core.gp import gp_Pnt2d
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Edge, ShapeAnalysis_Surface
from OCC.Core.TColgp import TColgp_HArray1OfPnt2d
from OCC.Core.TColStd import TColStd_HArray1OfReal
from OCC.Core.TopAbs import TopAbs_FORWARD
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import topods

from ..geometry.bspline import Patch
from ..surfnet.settle import LOOSE_MM
from . import splines
from .certify import proven_gap
from .convert import bspline_of_face, geom_to_patch, set_tolerance
from .guard import occ_guard
from .shapes import ShapeHandle

N_REPAIR = (129, 513)  # projected samples of a re-derived pcurve (``repair_pcurves``)
N_CHECK = 385  # check parameters of a pcurve (mostly off the interpolation nodes)
GAIN = 0.8  # a re-derived pcurve replaces the stored one only if 20 % closer
N_QUICK = 257  # quick screen of every pcurve (``CheckSameParameter``)
FIT_MM = 1e-5  # a re-derived pcurve this close needs no more samples
CONTRADICTS = 2.0  # times the reference tolerance: a pcurve farther off is not what it states
CLOSE = 0.999  # a tolerance this near to the deviation gets a margin: other points see more


def _interp_2d(t: np.ndarray, uv: np.ndarray):
    pts = TColgp_HArray1OfPnt2d(1, len(t))
    prm = TColStd_HArray1OfReal(1, len(t))
    for i in range(len(t)):
        pts.SetValue(i + 1, gp_Pnt2d(float(uv[i, 0]), float(uv[i, 1])))
        prm.SetValue(i + 1, float(t[i]))
    it = Geom2dAPI_Interpolate(pts, prm, False, 1e-12)
    it.Perform()
    return it.Curve() if it.IsDone() else None


def _box_excess(uv: np.ndarray, box: tuple[float, float, float, float]) -> float:
    """How far the (u, v) samples leave the parameter box (0 inside)."""
    u0, u1, v0, v1 = box
    return float(max(u0 - uv[:, 0].min(), uv[:, 0].max() - u1, v0 - uv[:, 1].min(),
                     uv[:, 1].max() - v1, 0.0))  # fmt: skip


def _clipped_deviation(patch: Patch, uv: np.ndarray, pts: np.ndarray) -> float:
    """Distance of the edge points to the patch at the pcurve (u, v) as the morph evaluates it:
    ``Patch`` clips (u, v) to its box, OCC extrapolates the surface outside it."""
    return float(np.linalg.norm(patch.evaluate(uv[:, 0], uv[:, 1]) - pts, axis=1).max())


def _hull_excess(pc, a: float, b: float, box) -> float:
    """Upper bound of how far a pcurve leaves the box: its B-spline poles (convex hull), else
    33 samples."""
    if pc.IsKind("Geom2d_BSplineCurve"):
        uv = splines.poles(Geom2d_BSplineCurve.DownCast(pc))
    else:
        uv = np.array([pc.Value(float(x)).Coord() for x in np.linspace(a, b, 33)])
    return _box_excess(uv, box)


def _deviation(
    sae, fwd, face, pc, patch: Patch, t: np.ndarray, pts: np.ndarray
) -> tuple[float, float]:
    """Deviation of a pcurve from its edge at the check parameters ``t``, the larger of OCC's
    measure (extrapolating outside the box) and the morph's (clipped ``Patch``), and how far the
    samples leave the box."""

    uv = np.array([pc.Value(float(x)).Coord() for x in t])
    occ = float(sae.CheckSameParameter(fwd, face, len(t))[1])
    return max(occ, _clipped_deviation(patch, uv, pts)), _box_excess(
        uv, (*patch.u_range, *patch.v_range)
    )


def _into_box(uv: np.ndarray, box, periods) -> np.ndarray:
    """(u, v) samples along one edge brought into the parameter box: a periodic direction is
    unwrapped along the edge (a non-seam edge does not cross the seam, so its pcurve lies in one
    period) and shifted by whole periods; a non-periodic one is clipped."""
    out = uv.copy()
    for c, (lo, hi), per in ((0, box[:2], periods[0]), (1, box[2:], periods[1])):
        if per:
            out[:, c] = np.unwrap(out[:, c], period=per)
            mid = 0.5 * (out[:, c].min() + out[:, c].max())
            out[:, c] -= np.floor((mid - lo) / per) * per
        out[:, c] = np.clip(out[:, c], lo, hi)
    return out


def _repair_one(
    sae, bld, fwd, edge, face, patch: Patch, ref_tol: float, quick: float, periods=(None, None)
):
    """Re-project one pcurve if it contradicts its edge; ``None`` if it stays."""
    old, a, b = BRep_Tool.CurveOnSurface(fwd, face)
    box = (*patch.u_range, *patch.v_range)
    enough = max(CONTRADICTS * ref_tol, LOOSE_MM)
    if quick <= 0.5 * enough and _hull_excess(old, a, b, box) <= 1e-9:
        return None  # quick screen: well inside, and inside the box
    curve = BRepAdaptor_Curve(fwd)
    tc = np.linspace(a, b, N_CHECK)  # thirds of the 129-grid: off the interpolation nodes
    pc_pts = np.array([curve.Value(float(x)).Coord() for x in tc])
    dev_old, excess = _deviation(sae, fwd, face, old, patch, tc, pc_pts)
    if dev_old <= enough:  # includes the clipped evaluation: a box excess that matters
        return None
    surf = BRep_Tool.Surface(face)
    sas = ShapeAnalysis_Surface(surf)
    tol_now = BRep_Tool.Tolerance(edge)
    best = None
    gap = 0.0  # distance of the 3D curve from the surface: no pcurve does better
    for n in N_REPAIR:
        t = np.linspace(a, b, n)
        uv = np.empty((n, 2))
        for i, x in enumerate(t):
            q = old.Value(float(x)).Coord()
            seed = gp_Pnt2d(
                float(np.clip(q[0], box[0], box[1])), float(np.clip(q[1], box[2], box[3]))
            )
            uv[i] = sas.NextValueOfUV(seed, curve.Value(float(x)), 1e-9, 1.0).Coord()
            gap = max(gap, float(sas.Gap()))
        uv = _into_box(uv, box, periods)
        # an end stays where the stored pcurve has it if that end is right (within the reference
        # tolerance): there it meets the neighbouring pcurves of the wire in the parameter plane
        # (P5.2, SimJEB 275: near a nearly degenerate boundary the projected end slid 0.085 in v
        # and the wire no longer closed in 2D)
        for j, x in ((0, a), (-1, b)):
            q = old.Value(float(x))
            if surf.Value(q.X(), q.Y()).Distance(curve.Value(float(x))) <= ref_tol:
                uv[j] = q.Coord()
        try:
            new = _interp_2d(t, uv)
        except RuntimeError:  # coincident samples (degenerate parametrisation)
            new = None
        if new is None:
            continue
        bld.UpdateEdge(edge, new, face, tol_now)
        bld.Range(edge, face, a, b)
        dev_new, exc_new = _deviation(sae, fwd, face, new, patch, tc, pc_pts)
        if dev_new < GAIN * (best[0] if best else dev_old):
            best = (dev_new, new, n, exc_new)
        if best is None or best[0] <= max(ref_tol, 1.25 * gap, FIT_MM):
            break  # good enough, or no gain from the coarse projection: the surface is that far
    if best is None:  # no better: the stored pcurve stays
        bld.UpdateEdge(edge, old, face, tol_now)
        bld.Range(edge, face, a, b)
        return None
    bld.UpdateEdge(edge, best[1], face, tol_now)
    bld.Range(edge, face, a, b)
    return {
        "old_mm": dev_old,
        "new_mm": best[0],
        "old_box_excess": excess,
        "samples": best[2],
        "new_box_excess": best[3],
        "curve_to_surface_mm": gap,
    }


def repair_pcurves(conv: ShapeHandle, reference: ShapeHandle) -> dict[str, dict[str, float]]:
    """Re-project the pcurves of the converted copy that contradict their edge (P5.2).

    The copy carries the reference's own pcurves over (``kernel.exactcopy``), and those can be
    coarse: on SimJEB the stored pcurve of a face deviated from the 3D edge curve by up to
    0.14 mm (459, 417; the reference tolerance 0.005-0.009 mm), while the 3D curve lies on the
    face's surface within the reference tolerance. A pcurve may also leave the surface's
    parameter box, where OCC extrapolates the surface but the morph (``Patch``) clips (u, v).
    The morph keeps the stored pcurves of its faces (fixed material points), so such a pcurve
    becomes the morphed face boundary and the measured result tolerance inherits the defect.

    For a non-seam, non-degenerate edge whose stored pcurve deviates from the 3D curve by more
    than ``CONTRADICTS`` times the reference tolerance of the edge and more than ``LOOSE_MM``
    (``CheckSameParameter``, and the clipped evaluation): the 3D curve is projected onto the surface
    at ``N_REPAIR`` edge parameters (seeded with the old pcurve, clipped to the box; on a periodic
    face unwrapped along the edge and shifted by whole periods into it), interpolated, and kept
    only if its measured deviation is smaller. The edge tolerance becomes the proven deviation
    (only on the converted copy). Returns ``{edge id: {face, old_mm, new_mm}}``."""
    idx, ridx = conv.index, reference.index
    sae = ShapeAnalysis_Edge()
    bld = BRep_Builder()
    out: dict[str, dict[str, float]] = {}
    patches: dict[int, tuple[Patch, tuple]] = {}
    surfaces: dict[int, tuple] = {}
    touched: set[int] = set()
    with occ_guard("repair_pcurves"):
        for e, faces in enumerate(idx.edge_faces):
            if any(idx.flags[(e, f)].degenerate for f in faces):
                continue
            edge = idx.edge(idx.edges[e])
            fwd = topods.Edge(edge.Oriented(TopAbs_FORWARD))
            ref_tol = max(BRep_Tool.Tolerance(ridx.edge(ridx.edges[e])), 1e-7)
            changed = False
            quick = [float(sae.CheckSameParameter(fwd, idx.face(idx.faces[f]), N_QUICK)[1])
                     for f in faces]  # fmt: skip
            single = len(faces) == 2 and not any(idx.flags[(e, f)].seam for f in faces)
            for f, dev_quick in zip(faces, quick, strict=True) if single else ():
                face = idx.face(idx.faces[f])
                if f not in patches:
                    patches[f] = geom_to_patch(bspline_of_face(face))
                patch, per = patches[f]
                info = _repair_one(sae, bld, fwd, edge, face, patch, ref_tol, dev_quick, per)
                if info is not None:
                    out.setdefault(idx.edges[e], {})[f"F{f + 1}"] = info
                    changed = True
            # a tolerance below the deviation is wrong as well: the reference can state one
            # (SimJEB 220, E1816: 0.001562 for 0.001567 mm) or exactly what its writer measured
            # (ABC 9070), and the kernel measures the copy at other points
            if changed or max(quick, default=0.0) > CLOSE * BRep_Tool.Tolerance(edge):
                set_tolerance(edge, _needed(idx, e, sae, surfaces if changed else None))
                touched.update(_ends(idx, fwd))
        _measure_vertices(idx, touched)
    return out


def _needed(idx, e: int, sae, surfaces: dict[int, tuple] | None) -> float:
    """The tolerance an edge needs: its proven distance from its images (``certify.proven_gap``),
    without a proof, or without ``surfaces`` for one, the measured one and a margin."""
    gap = proven_gap(idx, e, surfaces) if surfaces is not None else None
    if gap is None:
        fwd = topods.Edge(idx.edge(idx.edges[e]).Oriented(TopAbs_FORWARD))
        gap = 1e-8 + 1.02 * max(
            float(sae.CheckSameParameter(fwd, idx.face(idx.faces[f]), N_CHECK)[1])
            for f in idx.edge_faces[e]
        )
    return max(1e-7, gap)


def _measure_vertices(idx, touched: set[int]) -> None:
    """The measured tolerance for these vertices, never less than that of an edge ending there."""
    ends: dict[int, list] = {}
    if touched:  # each edge's end vertices once, not per touched vertex
        for e in range(len(idx.edges)):
            fwd = topods.Edge(idx.edge(idx.edges[e]).Oriented(TopAbs_FORWARD))
            v0, v1 = _ends(idx, fwd)
            for v in {v0, v1} & touched:
                ends.setdefault(v, []).append((e, fwd, v0, v1))
    for v in sorted(touched):
        vert = idx.vertex(idx.vertices[v])
        need = _vertex_need(idx, v, vert, ends.get(v, []))
        edges = max((BRep_Tool.Tolerance(fwd) for _, fwd, *_ in ends.get(v, [])), default=0.0)
        set_tolerance(vert, max(1e-7, need * 1.02 + 1e-8, edges))


def measure_tolerances(
    handle: ShapeHandle, edges, vertices=(), known: dict[int, float] | None = None
) -> None:
    """Edges whose geometry was replaced get the tolerance they need, and so do their ends.
    ``known``: what some of these edges need; it gets what the others do."""
    idx, sae = handle.index, ShapeAnalysis_Edge()
    surfaces: dict[int, tuple] = {}
    touched, known = set(vertices), {} if known is None else known
    for e in edges:
        fwd = topods.Edge(idx.edge(idx.edges[e]).Oriented(TopAbs_FORWARD))
        if e not in known:
            known[e] = _needed(idx, e, sae, surfaces)
        set_tolerance(fwd, known[e])
        touched.update(_ends(idx, fwd))
    _measure_vertices(idx, touched)


def _ends(idx, fwd) -> tuple[int, int]:
    vmap = idx._maps["V"]
    return (vmap.FindIndex(topexp.FirstVertex(fwd)) - 1, vmap.FindIndex(topexp.LastVertex(fwd)) - 1)


def _vertex_need(idx, v: int, vert, edges) -> float:
    """Measured tolerance a vertex needs: the largest distance from its point to the ends of
    its edges' 3D curves and of their pcurves on every face (what ``BRepCheck`` checks);
    ``edges``: the vertex's edges as ``(e, forward edge, first vertex, last vertex)``."""
    p = BRep_Tool.Pnt(vert)
    need = 0.0
    for e, fwd, v0, v1 in edges:
        if BRep_Tool.Degenerated(fwd):
            continue
        a, b = BRep_Tool.Range(fwd)
        curve = BRepAdaptor_Curve(fwd)
        for x, w in ((a, v0), (b, v1)):
            if w != v:
                continue
            need = max(need, p.Distance(curve.Value(float(x))))
            for f in idx.edge_faces[e]:
                face = idx.face(idx.faces[f])
                pc = BRep_Tool.CurveOnSurface(fwd, face)[0]
                uv = pc.Value(float(x))
                need = max(need, p.Distance(BRep_Tool.Surface(face).Value(uv.X(), uv.Y())))
    return need


__all__ = ["measure_tolerances", "repair_pcurves"]
