"""``Geom_BSplineSurface`` <-> ``geometry.Patch`` and the NurbsConvert of a reference copy.

Promoted from ``research/prototypes/morphing/nurbs.py`` (``geom_to_patch``, ``patch_to_geom``)
and ``morph.py`` (conversion, ``_build_edges``), reviewed. Changes:

- ``NurbsConvert`` runs on a deep copy of the reference (the prototype called
  ``breptools.Clean`` and ``NurbsConvert`` on the reference itself); the entity order of the
  converted shape is verified against the reference by ``MapShapes`` index: counts, edge-face
  incidence with seam/degenerate flags, vertex positions and each face's parameter box;
- the prototype projected edge samples onto the faces to find their (u, v). Here (u, v) come
  from the pcurves at the edge parameter (exact material points), shifted by whole periods
  into the non-periodic parameter box; seam pcurve pairs are read with the orientation
  compensation found in the Phase 3 probe (``BRep_Tool.CurveOnSurface`` flips the edge on a
  REVERSED face);
- G1 edges are those whose stored regularity is at least G1 (``BRep_Tool.Continuity``) after
  ``BRepLib.EncodeRegularity`` on a separate copy of the reference with the prototype's angular
  threshold (0.5 deg). The prototype used a normal angle below 0.5 deg at the samples; STEP
  imports usually carry no regularity, so it is encoded, never assumed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from OCC.Core.BRep import BRep_TEdge, BRep_Tool, BRep_TVertex
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy, BRepBuilderAPI_NurbsConvert
from OCC.Core.BRepLib import breplib
from OCC.Core.Geom import Geom_BSplineCurve, Geom_BSplineSurface
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Pnt, gp_Vec
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TColStd import (
    TColStd_Array1OfInteger,
    TColStd_Array1OfReal,
    TColStd_Array2OfReal,
)
from OCC.Core.TopAbs import TopAbs_FORWARD, TopAbs_REVERSED
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import topods

from ..core.errors import KernelError
from ..geometry.bcurve import Curve
from ..geometry.bspline import Patch, knot_tol
from .checks import vertex_positions
from .guard import check_done, occ_guard
from .shapes import ShapeHandle

G1_ANGLE_RAD = math.radians(0.5)  # prototype ``g1_deg``
_GEOMABS_G1 = 1  # GeomAbs_Shape: C0 = 0, G1 = 1, C1 = 2, ...


# -- surfaces ------------------------------------------------------------------------------------


def bspline_of_face(face) -> Geom_BSplineSurface:
    """A private copy of the face's surface as a B-spline (Bezier/trimmed wrappers converted)."""
    surf = BRep_Tool.Surface(face)
    bs = Geom_BSplineSurface.DownCast(surf)
    if bs is None:
        bs = geomconvert.SurfaceToBSplineSurface(surf)
    return Geom_BSplineSurface.DownCast(bs.Copy())


def geom_to_patch(bs: Geom_BSplineSurface) -> tuple[Patch, tuple[float | None, float | None]]:
    """Patch of a (copied) B-spline surface made non-periodic, and the periods it had."""
    bs = Geom_BSplineSurface.DownCast(bs.Copy())
    periods = (
        (bs.UPeriod() if bs.IsUPeriodic() else None),
        (bs.VPeriod() if bs.IsVPeriodic() else None),
    )
    if bs.IsUPeriodic():
        bs.SetUNotPeriodic()
    if bs.IsVPeriodic():
        bs.SetVNotPeriodic()
    nu, nv = bs.NbUPoles(), bs.NbVPoles()
    poles = np.array([[bs.Pole(i, j).Coord() for j in range(1, nv + 1)]
                      for i in range(1, nu + 1)])  # fmt: skip
    rational = bs.IsURational() or bs.IsVRational()
    weights = (
        np.array([[bs.Weight(i, j) for j in range(1, nv + 1)] for i in range(1, nu + 1)])
        if rational
        else np.ones((nu, nv))
    )
    uk = np.repeat(np.array(list(bs.UKnots()), float), list(bs.UMultiplicities()))
    vk = np.repeat(np.array(list(bs.VKnots()), float), list(bs.VMultiplicities()))
    return Patch(poles, weights, uk, vk, bs.UDegree(), bs.VDegree()), periods


def distinct_knots(knots: np.ndarray) -> tuple[list[float], list[int]]:
    vals: list[float] = []
    mults: list[int] = []
    tol = knot_tol(knots)
    for x in np.asarray(knots, float):
        if vals and abs(x - vals[-1]) < tol:
            mults[-1] += 1
        else:
            vals.append(float(x))
            mults.append(1)
    return vals, mults


def patch_to_geom(patch: Patch) -> Geom_BSplineSurface:
    """A new ``Geom_BSplineSurface`` with the patch's poles, weights and knots."""
    with occ_guard("patch_to_geom"):
        pa = TColgp_Array2OfPnt(1, patch.nu, 1, patch.nv)
        wa = TColStd_Array2OfReal(1, patch.nu, 1, patch.nv)
        for i in range(patch.nu):
            for j in range(patch.nv):
                pa.SetValue(i + 1, j + 1, gp_Pnt(*map(float, patch.poles[i, j])))
                wa.SetValue(i + 1, j + 1, float(patch.weights[i, j]))
        arrays = []
        for knots in (patch.uknots, patch.vknots):
            vals, mults = distinct_knots(knots)
            ka = TColStd_Array1OfReal(1, len(vals))
            ma = TColStd_Array1OfInteger(1, len(vals))
            for i, (k, m) in enumerate(zip(vals, mults, strict=True)):
                ka.SetValue(i + 1, k)
                ma.SetValue(i + 1, m)
            arrays.append((ka, ma))
        (ua, uma), (va, vma) = arrays
        return Geom_BSplineSurface(pa, wa, ua, va, uma, vma, patch.p, patch.q)


def set_tolerance(shape, tol: float) -> None:
    """Set the tolerance of an edge or vertex to ``tol`` (P5.2). ``BRep_Builder.UpdateEdge(E,
    tol)`` and ``UpdateVertex(V, tol)`` only ever *raise* a tolerance (``UpdateTolerance``), so
    the result of the update kept the tolerances of the working copy wherever they were larger
    than the measured deviation: SimJEB 459, vertex ``V104`` 0.136 mm was the ``NurbsConvert``
    value, not a deviation of the result. The value set here is always a measured one."""
    from OCC.Core.TopAbs import TopAbs_EDGE

    if shape.ShapeType() == TopAbs_EDGE:
        BRep_TEdge.DownCast(shape.TShape()).Tolerance(float(tol))
    else:
        BRep_TVertex.DownCast(shape.TShape()).Tolerance(float(tol))
    shape.TShape().Modified(True)


# -- pcurves ------------------------------------------------------------------------------------


def stored_pcurves(edge, face) -> tuple[list, tuple[float, float]]:
    """Pcurves of ``edge`` (any orientation) on ``face`` in the order ``UpdateEdge(E, C1, C2)``
    expects (from the Phase 3 probe, ``update._stored_pcurves``)."""
    fwd = topods.Edge(edge.Oriented(TopAbs_FORWARD))
    rev = topods.Edge(edge.Oriented(TopAbs_REVERSED))
    reversed_face = face.Orientation() == TopAbs_REVERSED
    first, second = (rev, fwd) if reversed_face else (fwd, rev)
    pc1, a, b = BRep_Tool.CurveOnSurface(first, face)
    out = [pc1]
    if BRep_Tool.IsClosed(fwd, face):
        out.append(BRep_Tool.CurveOnSurface(second, face)[0])
    return out, (a, b)


def box_shift(uv: np.ndarray, patch: Patch, periods, eps: float = 1e-9) -> np.ndarray:
    """Translation by whole periods that brings the (u, v) samples into the patch box."""
    shift = np.zeros(2)
    for c, rng, per in ((0, patch.u_range, periods[0]), (1, patch.v_range, periods[1])):
        if not per:
            continue
        lo, hi = rng
        mn, mx = uv[:, c].min(), uv[:, c].max()
        if mn < lo - eps:
            shift[c] = math.ceil((lo - eps - mn) / per) * per
        elif mx > hi + eps:
            shift[c] = -math.ceil((mx - hi - eps) / per) * per
    return shift


# -- the converted model -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class EdgeSamples:
    """Samples of one shared edge (or seam) at fixed edge parameters ``t``."""

    edge: int  # 0-based ``TopologyIndex`` edge index
    f0: int
    f1: int  # equals f0 for a seam
    seam: bool
    g1: bool  # stored regularity >= G1 on the encoded reference copy
    t: np.ndarray  # (M,)
    points: np.ndarray  # (M, 3) nominal 3D points (edge curve)
    tangents: np.ndarray  # (M, 3) unit
    uv0: np.ndarray  # (M, 2) on face f0 (pcurve, in the patch box)
    uv1: np.ndarray  # (M, 2) on face f1 (second pcurve for a seam)
    length: float


@dataclass(frozen=True, slots=True, eq=False)
class NurbsModel:
    """The reference converted to B-splines on a copy, entity order verified."""

    handle: ShapeHandle  # NurbsConvert result (a copy; ids equal the reference ids)
    patches: tuple[Patch, ...]  # per face, non-periodic, as converted (not refined)
    periods: tuple[tuple[float | None, float | None], ...]
    face_sign: tuple[float, ...]  # -1 for a REVERSED face (outward normal = -Su x Sv)
    g1_edges: frozenset[int]  # 0-based edge indices whose regularity is >= G1
    repaired_pcurves: Mapping[str, Mapping[str, float]] = MappingProxyType({})  # edge id -> info
    restored_pcurves: tuple[str, ...] = ()  # "edge/face" ids given back the reference pcurve
    joined_sides: tuple[str, ...] = ()  # ... of degenerate edges fitted to their neighbours' ends

    def face(self, k: int):
        return self.handle.index.face(self.handle.index.faces[k])

    def edge(self, e: int):
        return self.handle.index.edge(self.handle.index.edges[e])


def _verify_order(conv: ShapeHandle, ref: ShapeHandle) -> None:
    a, b = conv.index, ref.index
    problems = []
    if a.counts != b.counts:
        problems.append(f"counts {a.counts} vs {b.counts}")
    elif a.edge_faces != b.edge_faces or a.flags != b.flags:
        problems.append("edge-face incidence or seam/degenerate flags differ")
    else:
        dv = np.linalg.norm(vertex_positions(conv) - vertex_positions(ref), axis=1)
        if len(dv) and dv.max() > 1e-7:
            problems.append(f"vertex positions differ by {dv.max():.3g} mm")
    if problems:
        raise KernelError.create(
            "KERNEL.BAD_STATUS", "NurbsConvert changed the entity order: " + "; ".join(problems)
        )


def _g1_edges(reference: ShapeHandle) -> frozenset[int]:
    with occ_guard("encode_regularity"):
        cp = BRepBuilderAPI_Copy(reference.shape, True, False)
        check_done(cp, "encode_regularity")
        work = ShapeHandle.from_shape(cp.Shape(), "regularity", prefix=reference.index.prefix)
        breplib.EncodeRegularity(work.shape, G1_ANGLE_RAD)
        idx = work.index
        out = set()
        for e, faces in enumerate(idx.edge_faces):
            if any(idx.flags[(e, f)].degenerate for f in faces):
                continue
            edge = idx.edge(idx.edges[e])
            if len(faces) == 2:
                f0, f1 = (idx.face(idx.faces[f]) for f in faces)
            elif len(faces) == 1 and idx.flags[(e, faces[0])].seam:
                f0 = f1 = idx.face(idx.faces[faces[0]])
            else:
                continue
            if int(BRep_Tool.Continuity(edge, f0, f1)) >= _GEOMABS_G1:
                out.add(e)
    return frozenset(out)


def nurbs_convert(reference: ShapeHandle) -> NurbsModel:
    """``BRepBuilderAPI_NurbsConvert`` of a deep copy of ``reference`` (never the reference);
    pcurves that contradict their edge are re-projected on the copy (``repair_pcurves``)."""
    work = reference.copy_for_update()
    with occ_guard("nurbs_convert"):
        op = BRepBuilderAPI_NurbsConvert(work.shape, True)
        check_done(op, "nurbs_convert")
        conv = ShapeHandle.from_shape(op.Shape(), f"nurbs:{reference.origin}",
                                      prefix=reference.index.prefix)  # fmt: skip
    _verify_order(conv, reference)
    from .pcurves import (  # needs this module
        join_collapsed_sides,
        repair_pcurves,
        restore_bspline_pcurves,
    )

    restored = restore_bspline_pcurves(conv, reference)
    repaired = repair_pcurves(conv, reference)
    joined = join_collapsed_sides(conv)
    patches, periods, signs = [], [], []
    with occ_guard("nurbs_read"):
        for k in range(len(conv.index.faces)):
            face = conv.index.face(conv.index.faces[k])
            patch, per = geom_to_patch(bspline_of_face(face))
            u0, u1, v0, v1 = BRep_Tool.Surface(face).Bounds()
            box = (*patch.u_range, *patch.v_range)
            if max(abs(a - b) for a, b in zip((u0, u1, v0, v1), box, strict=True)) > 1e-9:
                raise KernelError.create(
                    "KERNEL.BAD_STATUS", f"face {k + 1}: non-periodic box differs from the surface"
                )
            patches.append(patch)
            periods.append(per)
            signs.append(-1.0 if face.Orientation() == TopAbs_REVERSED else 1.0)
    return NurbsModel(conv, tuple(patches), tuple(periods), tuple(signs), _g1_edges(reference),
                      repaired, tuple(restored), tuple(joined))  # fmt: skip


def pcurve_uv(model: NurbsModel, e: int, k: int, t: np.ndarray) -> list[np.ndarray]:
    """(u, v) of edge ``e`` on face ``k`` at edge parameters ``t`` (two arrays for a seam),
    each shifted by whole periods into the patch box."""
    with occ_guard("pcurve_uv"):
        pcs, _ = stored_pcurves(model.edge(e), model.face(k))
        out = []
        for pc in pcs:
            uv = np.array([pc.Value(float(x)).Coord() for x in t]).reshape(-1, 2)
            out.append(uv + box_shift(uv, model.patches[k], model.periods[k]))
    return out


def edge_samples(
    model: NurbsModel, n: int = 25, n_of: Callable[[tuple[int, ...]], int] | None = None
) -> list[EdgeSamples]:
    """Samples at ``n`` interior parameters of every shared edge and seam (degenerate and free
    edges excluded); ``n_of(faces)`` may give another count per edge (VS3: the G0 rows must be
    denser than the poles along the edge, see ``morph.transfer``)."""
    idx = model.handle.index
    out: list[EdgeSamples] = []
    for e, faces in enumerate(idx.edge_faces):
        if not faces or any(idx.flags[(e, f)].degenerate for f in faces):
            continue
        if len(faces) == 1 and idx.flags[(e, faces[0])].seam:
            f0 = f1 = faces[0]
        elif len(faces) == 2:
            f0, f1 = faces
        else:
            continue
        n = n_of(tuple(sorted({f0, f1}))) if n_of is not None else n
        with occ_guard("edge_samples", entities=(idx.edges[e],)):
            c = BRepAdaptor_Curve(model.edge(e))
            a, b = c.FirstParameter(), c.LastParameter()
            t = a + (np.arange(n) + 0.5) / n * (b - a)
            pts, tan = np.zeros((n, 3)), np.zeros((n, 3))
            for i, x in enumerate(t):
                p, v = gp_Pnt(), gp_Vec()
                c.D1(float(x), p, v)
                pts[i], tan[i] = p.Coord(), v.Coord()
        tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-300)
        uv_a = pcurve_uv(model, e, f0, t)
        uv_b = uv_a[1:] if f0 == f1 else pcurve_uv(model, e, f1, t)
        if not uv_b:
            continue
        length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()) * n / max(n - 1, 1)
        out.append(EdgeSamples(e, f0, f1, f0 == f1, e in model.g1_edges, t, pts, tan,
                               uv_a[0], uv_b[0], length))  # fmt: skip
    return out



@dataclass(frozen=True, slots=True, eq=False)
class EdgeCurve:
    """The 3D curve of one non-degenerate edge (forward orientation) as a B-spline (Gaun's
    edge curve, Sec. 2) with its parameter range and end vertices."""

    edge: int  # 0-based edge index
    curve: Curve | None  # non-periodic copy (parameter = edge and pcurve parameter); None for a
    #                      degenerate edge (a pole or apex: its 3D image is the vertex)
    a: float
    b: float
    v0: int  # 0-based first / last vertex (forward orientation)
    v1: int


def edge_curves(model: NurbsModel) -> dict[int, EdgeCurve]:
    """Every edge's 3D curve of the converted copy (``NurbsConvert`` makes them B-splines;
    another curve type is converted), read as a private non-periodic copy; degenerate edges
    carry ``curve=None`` and their range and vertex. Free edges (no face) are left out."""
    idx = model.handle.index
    vmap = idx._maps["V"]
    out: dict[int, EdgeCurve] = {}
    with occ_guard("edge_curves"):
        for e, faces in enumerate(idx.edge_faces):
            if not faces:
                continue
            ef = topods.Edge(idx.edge(idx.edges[e]).Oriented(TopAbs_FORWARD))
            v0 = vmap.FindIndex(topexp.FirstVertex(ef)) - 1
            v1 = vmap.FindIndex(topexp.LastVertex(ef)) - 1
            if v0 < 0 or v1 < 0:  # index -1 would silently name the last vertex
                raise KernelError.create("KERNEL.BAD_STATUS",
                                         f"edge {e + 1}: an end vertex is missing")
            if any(idx.flags[(e, f)].degenerate for f in faces):
                a, b = BRep_Tool.Range(ef)
                out[e] = EdgeCurve(e, None, float(a), float(b), int(v0), int(v1))
                continue
            c, a, b = BRep_Tool.Curve(ef)
            bc = Geom_BSplineCurve.DownCast(c)
            if bc is None:
                bc = geomconvert.CurveToBSplineCurve(c)
            bc = Geom_BSplineCurve.DownCast(bc.Copy())
            if bc.IsPeriodic():
                bc.SetNotPeriodic()
            n = bc.NbPoles()
            poles = np.array([bc.Pole(i).Coord() for i in range(1, n + 1)])
            w = np.array([bc.Weight(i) for i in range(1, n + 1)]) if bc.IsRational() \
                else np.ones(n)
            knots = np.repeat(np.array(list(bc.Knots()), float), list(bc.Multiplicities()))
            out[e] = EdgeCurve(e, Curve(poles, w, knots, bc.Degree()), float(a), float(b),
                               int(v0), int(v1))  # fmt: skip
    return out

__all__ = [
    "EdgeCurve",
    "EdgeSamples",
    "NurbsModel",
    "bspline_of_face",
    "box_shift",
    "distinct_knots",
    "edge_curves",
    "edge_samples",
    "geom_to_patch",
    "nurbs_convert",
    "patch_to_geom",
    "pcurve_uv",
    "set_tolerance",
    "stored_pcurves",
]
