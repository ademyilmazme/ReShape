"""Pcurves of the ``NurbsConvert`` copy that contradict their edge (P5.2), split from
``kernel.convert``.

The morph keeps the stored pcurves of its faces (fixed material points, the S4 premise), so a
pcurve that disagrees with its edge becomes the morphed face boundary. Three repairs, all on the
converted copy only (the reference is never touched), all measured and kept only where they
are better: ``restore_bspline_pcurves`` (the reference's own pcurve back on a face whose
B-spline surface the conversion copied unchanged), ``repair_pcurves`` (re-projection of a
pcurve that deviates from its 3D curve by more than the reference tolerance of the edge) and
``join_collapsed_sides`` (the pcurve of a degenerate edge ends where its neighbours end).
"""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.Geom2d import Geom2d_BSplineCurve, Geom2d_Curve
from OCC.Core.Geom2dAPI import Geom2dAPI_Interpolate
from OCC.Core.gp import gp_Pnt2d
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Edge, ShapeAnalysis_Surface
from OCC.Core.TColgp import TColgp_HArray1OfPnt2d
from OCC.Core.TColStd import TColStd_HArray1OfReal
from OCC.Core.TopAbs import TopAbs_FORWARD
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import topods

from ..geometry.bspline import Patch
from .convert import bspline_of_face, geom_to_patch, set_tolerance, stored_pcurves
from .guard import occ_guard
from .shapes import ShapeHandle

N_REPAIR = (129, 513)  # projected samples of a re-derived pcurve (``repair_pcurves``)
N_CHECK = 385  # check parameters of a pcurve (mostly off the interpolation nodes)
GAIN = 0.8  # a re-derived pcurve replaces the stored one only if 20 % closer
N_QUICK = 257  # quick screen of every pcurve (``CheckSameParameter``)
QUICK_SHARE = 0.5  # screened out below this share of the reference edge tolerance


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
        bs = Geom2d_BSplineCurve.DownCast(pc)
        uv = np.array([bs.Pole(i).Coord() for i in range(1, bs.NbPoles() + 1)])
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
    if quick <= QUICK_SHARE * ref_tol and _hull_excess(old, a, b, box) <= 1e-9:
        return None  # quick screen: well inside the reference tolerance and the box
    curve = BRepAdaptor_Curve(fwd)
    tc = np.linspace(a, b, N_CHECK)  # thirds of the 129-grid: off the interpolation nodes
    pc_pts = np.array([curve.Value(float(x)).Coord() for x in tc])
    dev_old, excess = _deviation(sae, fwd, face, old, patch, tc, pc_pts)
    if dev_old <= ref_tol:  # includes the clipped evaluation: a box excess that matters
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
        if best is None or best[0] <= max(ref_tol, 1.25 * gap):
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


def _same_bspline(a, b) -> bool:
    """Two faces carry the same B-spline surface (poles, weights, knots, degrees)."""
    sa, sb = BRep_Tool.Surface(a), BRep_Tool.Surface(b)
    if not (sa.IsKind("Geom_BSplineSurface") and sb.IsKind("Geom_BSplineSurface")):
        return False
    sa, sb = Geom_BSplineSurface.DownCast(sa), Geom_BSplineSurface.DownCast(sb)
    (pa, per_a), (pb, per_b) = geom_to_patch(sa), geom_to_patch(sb)
    return (
        per_a == per_b
        and (pa.p, pa.q) == (pb.p, pb.q)
        and pa.poles.shape == pb.poles.shape
        and np.array_equal(pa.uknots, pb.uknots)
        and np.array_equal(pa.vknots, pb.vknots)
        and np.array_equal(pa.weights, pb.weights)
        and np.array_equal(pa.poles, pb.poles)
    )


def _rederive_with_ends(
    sae, bld, fwd, edge, face, pc, a, b, end0, end1, ref_tol: float
) -> bool:
    """Pcurve of an edge whose 3D curve ``NurbsConvert`` reparametrised, on an unchanged
    B-spline surface: the 3D curve projected at ``N_REPAIR[0]`` parameters (seeded with the
    converted pcurve), the ends put at the reference pcurve's ends (where the wire closes in the
    parameter plane: SimJEB 9, face 272, an end had moved from u = 0.134 to 0.014). Kept only
    if its ends moved and its 3D deviation is within the reference tolerance of the edge, or not
    larger than the converted pcurve's (SimJEB 270, face 372: 0.0036 mm with the ends that close
    the wire, 0.0024 mm with an end 0.1 off in v; the reference allows 0.0059 mm)."""
    p0, p1 = pc.Value(float(a)), pc.Value(float(b))
    if p0.Distance(end0) <= 1e-9 and p1.Distance(end1) <= 1e-9:
        return False
    curve = BRepAdaptor_Curve(fwd)
    sas = ShapeAnalysis_Surface(BRep_Tool.Surface(face))
    t = np.linspace(a, b, N_REPAIR[0])
    uv = np.array([sas.NextValueOfUV(pc.Value(float(x)), curve.Value(float(x)), 1e-9, 1.0).Coord()
                   for x in t])  # fmt: skip
    uv[0], uv[-1] = end0.Coord(), end1.Coord()
    try:
        new = _interp_2d(t, uv)
    except RuntimeError:
        new = None
    if new is None:
        return False
    tol = BRep_Tool.Tolerance(edge)
    dev_old = float(sae.CheckSameParameter(fwd, face, N_CHECK)[1])
    bld.UpdateEdge(edge, new, face, tol)
    bld.Range(edge, face, a, b)
    if float(sae.CheckSameParameter(fwd, face, N_CHECK)[1]) <= max(dev_old, ref_tol, 1e-7) * 1.0001:
        return True
    bld.UpdateEdge(edge, pc, face, tol)
    bld.Range(edge, face, a, b)
    return False


def restore_bspline_pcurves(conv: ShapeHandle, reference: ShapeHandle) -> list[str]:
    """Put the reference's own pcurves back on faces whose B-spline surface ``NurbsConvert``
    copied unchanged (P5.2, SimJEB 275).

    ``NurbsConvert`` re-approximates the pcurves even of a face that already is a B-spline;
    on 275 (faces 223, 230) the approximation moved the end of two pcurves by 0.1-0.19 in v
    (10-19 % of the parameter range) where the surface is nearly degenerate, so the 3D
    deviation stayed below 0.008 mm but the wire no longer closed in the face's parameter
    plane: the converted copy, and every result, failed BRepCheck (``NotClosed (in
    context)``), although the reference is valid. On the same surface the reference pcurve is
    exact, so it is restored (non-seam, non-degenerate edges with the same parameter range;
    edge tolerance measured again). Returns the restored ``edge/face`` ids."""
    idx, ridx = conv.index, reference.index
    sae = ShapeAnalysis_Edge()
    bld = BRep_Builder()
    out: list[str] = []
    same: dict[int, bool] = {}
    with occ_guard("restore_pcurves"):
        for e, faces in enumerate(idx.edge_faces):
            if len(faces) != 2 or any(idx.flags[(e, f)].degenerate or idx.flags[(e, f)].seam
                                      for f in faces):  # fmt: skip
                continue
            edge = idx.edge(idx.edges[e])
            fwd = topods.Edge(edge.Oriented(TopAbs_FORWARD))
            rfwd = topods.Edge(ridx.edge(ridx.edges[e]).Oriented(TopAbs_FORWARD))
            ref_tol = max(BRep_Tool.Tolerance(ridx.edge(ridx.edges[e])), 1e-7)
            changed = False
            for f in faces:
                face, rface = idx.face(idx.faces[f]), ridx.face(ridx.faces[f])
                if f not in same:
                    same[f] = _same_bspline(face, rface)
                if not same[f]:
                    continue
                pc, a, b = BRep_Tool.CurveOnSurface(fwd, face)
                rpc, ra, rb = BRep_Tool.CurveOnSurface(rfwd, rface)
                if rpc is None:
                    continue
                if abs(a - ra) > 1e-12 or abs(b - rb) > 1e-12:  # 3D curve reparametrised
                    if _rederive_with_ends(sae, bld, fwd, edge, face, pc, a, b,
                                           rpc.Value(ra), rpc.Value(rb), ref_tol):  # fmt: skip
                        out.append(f"{idx.edges[e]}/{idx.faces[f]}")
                        changed = True
                    continue
                t = np.linspace(a, b, 17)
                d = max(pc.Value(float(x)).Distance(rpc.Value(float(x))) for x in t)
                if d <= 1e-9:
                    continue
                dev_conv = float(sae.CheckSameParameter(fwd, face, N_CHECK)[1])
                tol = BRep_Tool.Tolerance(edge)
                bld.UpdateEdge(edge, Geom2d_Curve.DownCast(rpc.Copy()), face, tol)
                bld.Range(edge, face, a, b)
                if float(sae.CheckSameParameter(fwd, face, N_CHECK)[1]) > max(
                    2.0 * dev_conv, ref_tol
                ):
                    # same range, other parametrisation of the 3D curve: the reference pcurve
                    # does not fit it; re-derive with the reference ends instead
                    bld.UpdateEdge(edge, pc, face, tol)
                    bld.Range(edge, face, a, b)
                    if not _rederive_with_ends(sae, bld, fwd, edge, face, pc, a, b,
                                               rpc.Value(ra), rpc.Value(rb), ref_tol):  # fmt: skip
                        continue
                out.append(f"{idx.edges[e]}/{idx.faces[f]}")
                changed = True
            if changed:
                dev = max(float(sae.CheckSameParameter(fwd, idx.face(idx.faces[f]),
                                                       N_CHECK)[1]) for f in faces)  # fmt: skip
                set_tolerance(edge, max(1e-7, dev * 1.02 + 1e-8))
    return out


def repair_pcurves(conv: ShapeHandle, reference: ShapeHandle) -> dict[str, dict[str, float]]:
    """Re-project the pcurves of the converted copy that contradict their edge (P5.2).

    ``NurbsConvert`` re-approximates every pcurve, and the reference's own pcurves can be
    coarse: on SimJEB the stored pcurve of a face deviated from the 3D edge curve by up to
    0.14 mm (459, 417; the reference tolerance 0.005-0.009 mm) and by 28.6 mm (9: ``E133`` on
    face 21, edge tolerance raised to 28.96 mm by the conversion), while the 3D curve lies on the
    face's surface within the reference tolerance. A pcurve may also leave the surface's
    parameter box, where OCC extrapolates the surface but the morph (``Patch``) clips (u, v).
    The morph keeps the stored pcurves of its faces (fixed material points), so such a pcurve
    becomes the morphed face boundary and the measured result tolerance inherits the defect.

    Periodic faces are repaired as well (report 29: SimJEB 9's ``E133`` lies on a converted
    periodic cylinder, which was skipped): there the projected samples are unwrapped along the
    edge and shifted by whole periods into the box. For a non-seam, non-degenerate edge whose
    stored pcurve deviates
    from the 3D curve by more than the reference tolerance of the edge (``CheckSameParameter``,
    ``N_REPAIR`` points, and the clipped evaluation), or leaves the box: the 3D curve is projected
    onto the surface at ``N_REPAIR`` edge parameters (seeded with the old pcurve, clipped to the
    box), interpolated, and kept only if its measured deviation is smaller. The edge tolerance
    becomes the measured deviation (only on the converted copy; the reference is never touched).
    Returns ``{edge id: {face, old_mm, new_mm}}``."""
    idx, ridx = conv.index, reference.index
    sae = ShapeAnalysis_Edge()
    bld = BRep_Builder()
    out: dict[str, dict[str, float]] = {}
    patches: dict[int, tuple[Patch, tuple]] = {}
    touched: set[int] = set()
    with occ_guard("repair_pcurves"):
        for e, faces in enumerate(idx.edge_faces):
            if len(faces) != 2 or any(idx.flags[(e, f)].degenerate or idx.flags[(e, f)].seam
                                      for f in faces):  # fmt: skip
                continue
            edge = idx.edge(idx.edges[e])
            fwd = topods.Edge(edge.Oriented(TopAbs_FORWARD))
            ref_tol = max(BRep_Tool.Tolerance(ridx.edge(ridx.edges[e])), 1e-7)
            changed = False
            quick = [float(sae.CheckSameParameter(fwd, idx.face(idx.faces[f]), N_QUICK)[1])
                     for f in faces]  # fmt: skip
            for f, dev_quick in zip(faces, quick, strict=True):
                face = idx.face(idx.faces[f])
                if f not in patches:
                    patches[f] = geom_to_patch(bspline_of_face(face))
                patch, per = patches[f]
                info = _repair_one(sae, bld, fwd, edge, face, patch, ref_tol, dev_quick, per)
                if info is not None:
                    out.setdefault(idx.edges[e], {})[f"F{f + 1}"] = info
                    changed = True
            # a tolerance below the measured deviation is wrong as well: the reference can state
            # one (SimJEB 220, E1816: 0.001562 for 0.001567 mm) and the converted surface moves
            # the check points of BRepCheck onto the difference
            if changed or max(quick) > BRep_Tool.Tolerance(edge):
                dev = max(float(sae.CheckSameParameter(fwd, idx.face(idx.faces[f]),
                                                       N_CHECK)[1]) for f in faces)  # fmt: skip
                set_tolerance(edge, max(1e-7, dev * 1.02 + 1e-8))
                touched.update(_ends(idx, fwd))
        # NurbsConvert raised the vertices of a bad pcurve as well (SimJEB 9: V43 and V123 to
        # 28.96 mm): a repaired edge's vertices take their measured need
        if touched:  # each edge's end vertices once, not per touched vertex
            ends = {}
            for e in range(len(idx.edges)):
                fwd = topods.Edge(idx.edge(idx.edges[e]).Oriented(TopAbs_FORWARD))
                v0, v1 = _ends(idx, fwd)
                for v in {v0, v1} & touched:
                    ends.setdefault(v, []).append((e, fwd, v0, v1))
        for v in sorted(touched):
            vert = idx.vertex(idx.vertices[v])
            need = _vertex_need(idx, v, vert, ends.get(v, []))
            set_tolerance(vert, max(1e-7, need * 1.02 + 1e-8))
    return out


def join_collapsed_sides(conv: ShapeHandle) -> list[str]:
    """Let the pcurve of every degenerate edge start and end where its neighbours end (report 39).

    A degenerate edge runs along a side of the surface that is one point in space (a pole, the tip
    of a fillet), so its pcurve has no 3D image to agree with: only the wire asks something of it.
    ``NurbsConvert`` moves the end of a neighbouring pcurve along that side (SimJEB 270, face 128:
    u = 0.459 to 0.504 at the pole of a sphere) without changing any 3D distance, and the wire no
    longer closes in the parameter plane. The segment is moved only if all of it still lies at
    the vertex (within the vertex tolerance). Returns the changed ``edge/face`` ids."""
    idx = conv.index
    bld = BRep_Builder()
    out: list[str] = []
    of_face: dict[int, list[int]] = {}
    for e, faces in enumerate(idx.edge_faces):
        for f in set(faces):
            of_face.setdefault(f, []).append(e)
    with occ_guard("join_collapsed_sides"):
        for f, edges in sorted(of_face.items()):
            flat = [e for e in edges if idx.flags[(e, f)].degenerate]
            if not flat:
                continue
            face = idx.face(idx.faces[f])
            surf = BRep_Tool.Surface(face)
            ends: dict[int, list[np.ndarray]] = {}  # vertex -> pcurve ends of the other edges
            for e in set(edges) - set(flat):
                fwd = topods.Edge(idx.edge(idx.edges[e]).Oriented(TopAbs_FORWARD))
                pcs, (a, b) = stored_pcurves(fwd, face)
                for pc in pcs:
                    for v, x in zip(_ends(idx, fwd), (a, b), strict=True):
                        ends.setdefault(v, []).append(np.array(pc.Value(float(x)).Coord()))
            for e in flat:
                edge = idx.edge(idx.edges[e])
                fwd = topods.Edge(edge.Oriented(TopAbs_FORWARD))
                pcs, (a, b) = stored_pcurves(fwd, face)
                v = _ends(idx, fwd)[0]
                near = ends.get(v, [])
                if len(pcs) != 1 or len(near) < 2:
                    continue
                p = np.array([pcs[0].Value(float(x)).Coord() for x in (a, b)])
                # the two different neighbour ends that change the segment least
                cost, i, j = min((np.linalg.norm(p[0] - near[i]) + np.linalg.norm(p[1] - near[j]),
                                  i, j) for i in range(len(near)) for j in range(len(near))
                                 if i != j)  # fmt: skip
                q = np.array([near[i], near[j]])
                if cost <= 1e-9 or np.linalg.norm(q[1] - q[0]) <= 1e-9:
                    continue
                vert = idx.vertex(idx.vertices[v])
                at = np.array(BRep_Tool.Pnt(vert).Coord())
                along = q[0] + np.linspace(0, 1, 17)[:, None] * (q[1] - q[0])
                off = max(float(np.linalg.norm(np.array(surf.Value(*map(float, x)).Coord()) - at))
                          for x in along)  # fmt: skip
                if off > max(BRep_Tool.Tolerance(vert), 1e-7):
                    continue
                line = _interp_2d(np.array([a, b]), q)
                bld.UpdateEdge(edge, line, face, BRep_Tool.Tolerance(edge))
                bld.Range(edge, face, a, b)
                out.append(f"{idx.edges[e]}/{idx.faces[f]}")
    return out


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


__all__ = ["join_collapsed_sides", "repair_pcurves", "restore_bspline_pcurves"]
