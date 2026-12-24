"""The reference as B-splines: a copy with the same topology and the same geometry (report 39).

Every surface, edge curve and trimming curve of a copy of the reference is replaced by its exact
B-spline form (``surfnet.exact``); vertices, tolerances and the order of all entities stay. A face
that closes on itself is cut open at its own seam, whatever angle that is at, so its trimming
curves lie inside its parameter box. A B-spline stays as it is, with its trimming curves; a
periodic one whose seam is not at its first knot is written from the seam on, and one whose
trimming curves pass its end is continued to where they reach, as the kernel evaluates it. An edge
that runs over the seam of its own closed curve gets this curve from its start on. Offset
surfaces and curves have no exact form: they are interpolated in their own parameters, and named;
so is an edge that has no trimming curve on one of its faces in the file (it is projected)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepLib import breplib
from OCC.Core.BRepTools import breptools
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.Geom2d import Geom2d_Curve
from OCC.Core.Geom2dAdaptor import Geom2dAdaptor_Curve
from OCC.Core.GeomAbs import GeomAbs_C1, GeomAbs_CN
from OCC.Core.GeomAdaptor import GeomAdaptor_Curve, GeomAdaptor_Surface
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Vec2d
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Edge
from OCC.Core.ShapeFix import ShapeFix_Edge
from OCC.Core.TColStd import TColStd_Array1OfReal
from OCC.Core.TopAbs import TopAbs_FORWARD
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import topods

from ..core.errors import KernelError
from ..geometry.bcurve import Curve
from ..geometry.unroll import patch_covering, patch_window, window
from ..surfnet.exact import (
    FINE,
    Scale,
    carried,
    exact_curve,
    exact_patch,
    fitted_curve,
    fitted_patch,
)
from ..surfnet.span import CurveForm, SurfaceForm
from .certify import curve_form, pcurve_form, surface_form
from .convert import geom_to_patch, patch_to_geom, stored_pcurves
from .guard import occ_guard
from .realize import curve_to_geom, trim_to_geom
from .shapes import ShapeHandle

SAME_RANGE = 1e-9  # an edge's curves state one range
SNAP = 1e-7  # mm or rad: a face that ends this near to a pole or an apex ends there
FIT_MM = 1e-6  # of a surface or curve without an exact form
TURN = 2.0 * math.pi
WHOLE = 1e-7  # share of a period: a seam as straight as this is a line of constant parameter
PAST = 1e-9  # share of a surface's parameter range its trimming curves may pass its end by


@dataclass(frozen=True, slots=True, eq=False)
class _Edge:
    edge: Any  # forward
    scale: Scale
    degenerate: bool
    curve: Any = None  # the new 3D curve, if it changes


@dataclass(frozen=True, slots=True, eq=False)
class _Use:
    """One trimming curve: of a seam there are two."""

    e: int
    pc: Any
    form: CurveForm
    lo: np.ndarray
    hi: np.ndarray
    shift: np.ndarray = field(default_factory=lambda: np.zeros(2))


@dataclass(frozen=True, slots=True, eq=False)
class ExactCopy:
    handle: ShapeHandle
    periods: tuple[tuple[float | None, float | None], ...]  # of the faces that close on themselves
    approximated: dict[str, float]  # entities without an exact form and how far off, in mm


def _bad(what: str) -> KernelError:
    return KernelError.create("KERNEL.BAD_STATUS", f"exact B-spline copy: {what}")


def _breaks(number, fill, a: float, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Between which parameters the kernel calls a curve (one direction of a surface) analytic,
    and at which of them its direction may jump."""

    def of(shape) -> np.ndarray:
        x = TColStd_Array1OfReal(1, number(shape) + 1)
        fill(x, shape)
        return np.array([x.Value(i) for i in range(2, x.Length())])

    x, corners = of(GeomAbs_CN), of(GeomAbs_C1)
    x = np.r_[a, x[(x > a) & (x < b)], b]
    return x, np.isin(x, corners)


def _points(c, dim: int):
    return lambda t: np.array([c.Value(float(x)).Coord() for x in t]).reshape(-1, dim)


def _fitted_surface(surface, lo: np.ndarray, hi: np.ndarray):
    box = tuple(map(float, (lo[0], hi[0], lo[1], hi[1])))
    ad = GeomAdaptor_Surface(surface, *box)

    def at(u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.array([[surface.Value(x, y).Coord() for y in v.tolist()] for x in u.tolist()])

    return fitted_patch(at, _breaks(ad.NbUIntervals, ad.UIntervals, *box[:2]),
                        _breaks(ad.NbVIntervals, ad.VIntervals, *box[2:]), FIT_MM)  # fmt: skip


def _fitted_trim(pc, a: float, b: float) -> CurveForm:
    ad, at = Geom2dAdaptor_Curve(pc, a, b), _points(pc, 2)
    x, corner = _breaks(ad.NbIntervals, ad.Intervals, a, b)
    P = at(np.linspace(a, b, 33))
    new, _ = fitted_curve(at, x, corner, FINE * np.maximum(np.ptp(P, axis=0).max(), 1e-9))
    return CurveForm("bspline", poles=new.poles[:, :2], weights=new.weights, knots=new.knots,
                     p=new.p)  # fmt: skip


def _from_its_start(form: CurveForm, a: float, b: float):
    """A B-spline whose edge leaves its knots, over the seam of a closed one, on exactly the range
    of the edge; ``None`` where the knots hold the range. Evaluation outside the kernel stops at the
    last knot (``geometry.unroll``): a whole circle was one point there, 6.7 mm off (ABC 1353)."""
    k, p, room = form.knots, form.p, SAME_RANGE * (b - a)
    if k[p] - room <= a and b <= k[-p - 1] + room:
        return None
    pw = np.column_stack([form.poles * form.weights[:, None], form.weights])
    got = window(pw, k, p, a, b, form.period)
    if got is None or not (got[0][:, -1] > 0.0).all():
        return None
    w = got[0][:, -1] if form.rational else np.full(len(got[0]), form.weights[0])
    poles = got[0][:, :-1] / w[:, None]
    if form.period and abs(b - a - form.period) <= room:  # closed to the last digit
        poles[-1], w[-1] = poles[0], w[0]
    return curve_to_geom(Curve(poles, w, got[1], p))


def _edges(idx, approximated: dict[str, float]) -> list[_Edge]:
    out = []
    for name in idx.edges:
        edge = topods.Edge(idx.edge(name).Oriented(TopAbs_FORWARD))
        same = Scale(*map(float, BRep_Tool.Range(edge)))
        if BRep_Tool.Degenerated(edge):
            out.append(_Edge(edge, same, True))
            continue
        got = BRep_Tool.Curve(edge)
        if len(got) != 3 or got[0] is None:
            raise _bad(f"{name} has no curve")
        c, a, b = got
        form = curve_form(c)
        if form is not None and form.kind == "bspline":
            new = _from_its_start(form, float(a), float(b))
            if new is None and not c.IsKind("Geom_BSplineCurve"):  # a Bezier curve, say
                new = geomconvert.CurveToBSplineCurve(c)
            out.append(_Edge(edge, same, False, new))
        elif form is not None:
            new, scale = exact_curve(form, float(a), float(b))
            out.append(_Edge(edge, scale, False, curve_to_geom(new)))
        else:
            ad = GeomAdaptor_Curve(c, a, b)
            x, corner = _breaks(ad.NbIntervals, ad.Intervals, a, b)
            new, approximated[name] = fitted_curve(_points(c, 3), x, corner, FIT_MM)
            out.append(_Edge(edge, same, False, curve_to_geom(new)))
    return out


def _trims(edge, face, name: str, approximated: dict[str, float]):
    """The trimming curves of an edge on a face. A broken file may lack one: the kernel projects
    the edge then."""
    pcs, span = stored_pcurves(edge, face)
    if pcs[0] is None:
        ShapeFix_Edge().FixAddPCurve(edge, face, False, BRep_Tool.Tolerance(edge))
        pcs, span = stored_pcurves(edge, face)
        if pcs[0] is None:
            raise _bad(f"{name}: the edge has no trimming curve on the face")
        off = ShapeAnalysis_Edge().CheckSameParameter(edge, face, 101)[1]
        approximated[name] = float(off)
    return pcs, span


def _uses(idx, edges: list[_Edge], approximated: dict[str, float]) -> dict[int, list[_Use]]:
    out: dict[int, list[_Use]] = {k: [] for k in range(len(idx.faces))}
    for e, faces in enumerate(idx.edge_faces):
        a, b = edges[e].scale.lo, edges[e].scale.hi
        for k in dict.fromkeys(faces):
            pcs, (t0, t1) = _trims(edges[e].edge, idx.face(idx.faces[k]),
                                   f"{idx.edges[e]}/{idx.faces[k]}", approximated)  # fmt: skip
            if max(abs(t0 - a), abs(t1 - b)) > SAME_RANGE * max(1.0, b - a):
                raise _bad(f"{idx.edges[e]}: its curves state different ranges")
            for pc in pcs:
                form = pcurve_form(pc) or _fitted_trim(pc, a, b)
                form = form.over(a, b) or form
                out[k].append(_Use(e, pc, form, *form.reach(a, b)))
    return out


def _periods(S: SurfaceForm) -> tuple[float | None, float | None]:
    """The period of each parameter of a surface."""

    def of(c: CurveForm | None) -> float | None:
        return None if c is None else TURN if c.kind == "conic" else c.period

    if S.kind == "bspline":
        return S.periods
    if S.kind == "extrusion":
        return of(S.curve), None
    if S.kind == "revolution":
        return TURN, of(S.curve)
    return None if S.kind == "plane" else TURN, TURN if S.kind == "torus" else None


def _box(uses: list[_Use], periods) -> tuple[np.ndarray, np.ndarray, list[bool]]:
    """The parameter box of a face, from its seam on where it closes on itself, and in which
    directions it does; a trimming curve whole periods away from it is given a shift. Without a
    seam nothing is shifted: a strip can wind round a cylinder by more than one turn."""
    lo = np.min([u.lo for u in uses], axis=0)
    hi = np.max([u.hi for u in uses], axis=0)
    closed = [False, False]
    for c, period in enumerate(periods):
        if not period:
            continue
        seams = [(p, q) for p, q in zip(uses, uses[1:], strict=False)
                 if p.e == q.e and abs(abs(p.lo[c] - q.lo[c]) - period) <= WHOLE * period
                 and max(p.hi[c] - p.lo[c], q.hi[c] - q.lo[c]) <= WHOLE * period]  # fmt: skip
        if not seams:
            continue
        closed[c] = True
        lo[c] = min(seams[0][0].lo[c], seams[0][1].lo[c])
        hi[c] = lo[c] + period
        at = {id(u): 0.5 * (u.lo[c] + u.hi[c]) for u in uses}
        for p, q in seams:  # the two of a seam stay a period apart
            at[id(p)] = at[id(q)] = min(at[id(p)], at[id(q)])
        for u in uses:
            turns = (at[id(u)] - lo[c]) / period
            if not -WHOLE <= turns <= 1.0 + WHOLE:
                u.shift[c] = -period * math.floor(turns + WHOLE)
    return lo, hi, closed


def _to_the_pole(S: SurfaceForm, lo: np.ndarray, hi: np.ndarray) -> None:
    """A sphere or cone that ends at its pole or apex up to rounding ends there exactly."""
    if S.kind == "sphere":
        ends = (-0.5 * math.pi, 0.5 * math.pi)
        lo[1], hi[1] = max(lo[1], ends[0]), min(hi[1], ends[1])
    elif S.kind == "cone":
        ends = (-S.r1 / math.sin(S.angle),) * 2
    else:
        return
    for box, end in zip((lo, hi), ends, strict=True):
        if abs(box[1] - end) <= SNAP:
            box[1] = end


def _face(surface, uses: list[_Use], name: str, approximated: dict[str, float]):
    """``(surface or None, its two scales, its periods)`` of the copy; ``None``: it stays."""
    S = surface_form(surface)
    periods = _periods(S) if S is not None else (
        float(surface.UPeriod()) if surface.IsUPeriodic() else None,
        float(surface.VPeriod()) if surface.IsVPeriodic() else None)  # fmt: skip
    lo, hi, closed = _box(uses, periods)
    if S is not None and S.kind == "bspline":
        kind, patch = surface.DynamicType().Name(), S.patch
        if kind == "Geom_BSplineSurface":
            patch, _ = geom_to_patch(Geom_BSplineSurface.DownCast(surface))
        first = np.array([patch.u_range[0], patch.v_range[0]])
        last = np.array([patch.u_range[1], patch.v_range[1]])
        near = np.where([per is None for per in periods], PAST * (last - first), SNAP)
        out = (lo < first - near) | (hi > last + near)
        round_ = [bool(per and cut) for per, cut in zip(periods, out, strict=True)]
        lo = np.where(round_, lo, np.where(out, np.minimum(lo, first), first))
        hi = np.where(round_, hi, np.where(out, np.maximum(hi, last), last))
        new = None
        if any(round_):
            new = patch_window(patch, lo, hi, periods)
            if new is None:
                raise _bad(f"{name} runs too far round its own surface")
        elif out.any():
            new = patch_covering(patch, lo, hi, periods)
        if new is None:
            same = Scale(first[0], last[0]), Scale(first[1], last[1])
            stays = kind == "Geom_BSplineSurface"
            return (None if stays else patch_to_geom(patch)), same, periods
        kept = tuple(per if whole or not cut else None
                     for per, whole, cut in zip(periods, closed, round_, strict=True))  # fmt: skip
        return patch_to_geom(new), (Scale(lo[0], hi[0]), Scale(lo[1], hi[1])), kept
    kept = tuple(per if whole else None for per, whole in zip(periods, closed, strict=True))
    got = None
    if S is not None:
        _to_the_pole(S, lo, hi)
        got = exact_patch(S, lo, hi)
    if got is None:
        patch, approximated[name] = _fitted_surface(surface, lo, hi)
        got = patch, (Scale(lo[0], hi[0]), Scale(lo[1], hi[1]))
    return patch_to_geom(got[0]), got[1], kept


def _trim(use: _Use, edge: _Edge, scales: tuple[Scale, Scale]):
    """The trimming curve in the parameters of the copy; ``None``: it stays."""
    form = use.form.moved(use.shift) if use.shift.any() else use.form
    if edge.degenerate:  # a side that is one point: only the ends of its trimming curve matter
        if scales[0].cuts is None and scales[1].cuts is None:
            new = None
        else:
            s = np.array([edge.scale.lo, edge.scale.hi])
            uv = form.at(s)[0]
            P = np.column_stack([scales[0].to(uv[:, 0]), scales[1].to(uv[:, 1]), np.zeros(2)])
            new = Curve(P, np.ones(2), np.repeat(s, 2), 1)
    else:
        new = carried(form, edge.scale, *scales)
    if new is not None:
        return trim_to_geom(new)
    if not use.shift.any():
        return None
    pc = Geom2d_Curve.DownCast(use.pc.Copy())
    pc.Translate(gp_Vec2d(*map(float, use.shift)))
    return pc


def exact_copy(reference: ShapeHandle) -> ExactCopy:
    """A deep copy of ``reference`` (never the reference) with B-spline geometry throughout."""
    work = reference.copy_for_update()
    idx, approximated = work.index, {}
    with occ_guard("exact_copy"):
        breplib.BuildCurves3d(work.shape)  # an edge known by its trimming curves only
        edges = _edges(idx, approximated)
        uses = _uses(idx, edges, approximated)
        faces = [_face(BRep_Tool.Surface(idx.face(name)), uses[k], name, approximated)
                 for k, name in enumerate(idx.faces)]  # fmt: skip
        trims = {k: [_trim(u, edges[u.e], faces[k][1]) for u in us] for k, us in uses.items()}
        bld, here = BRep_Builder(), TopLoc_Location()
        for (surface, *_), name in zip(faces, idx.faces, strict=True):
            if surface is not None:
                face = idx.face(name)
                bld.UpdateFace(face, surface, here, BRep_Tool.Tolerance(face))
        for x in edges:
            if x.curve is not None:
                bld.UpdateEdge(x.edge, x.curve, here, BRep_Tool.Tolerance(x.edge))
        for k, us in uses.items():
            on = (idx.face(idx.faces[k]),) if faces[k][0] is None else (faces[k][0], here)
            of: dict[int, list] = {}
            for u, new in zip(us, trims[k], strict=True):
                of.setdefault(u.e, []).append((u.pc, new))
            for e, pair in of.items():
                if faces[k][0] is None and all(new is None for _, new in pair):
                    continue
                edge, scale = edges[e].edge, edges[e].scale
                bld.UpdateEdge(edge, *(new or old for old, new in pair), *on,
                               BRep_Tool.Tolerance(edge))  # fmt: skip
                bld.Range(edge, scale.lo, scale.hi)
        breptools.RemoveUnusedPCurves(work.shape)
        handle = ShapeHandle.from_shape(work.shape, f"nurbs:{reference.origin}",
                                        prefix=reference.index.prefix)  # fmt: skip
    return ExactCopy(handle, tuple(x[2] for x in faces), approximated)


__all__ = ["ExactCopy", "exact_copy"]
