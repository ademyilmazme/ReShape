"""Bezier patches of faces and polylines of edges for the exact hull test of S4 (1.1).

``face_patches`` splits a face's surface over its (u, v) bounds into its Bezier patches, exactly:
a B-spline at its knots (``curvehull.pieces_over``), a plane, cylinder, cone, sphere or torus in
arcs of at most a sixteenth of a turn (``GeomConvert``), a swept surface piece by piece of its
profile (``sweeps``). Each patch lies in the convex hull of its control
points when every weight is positive (convex hull property of rational Bezier patches); the caller
checks the weights. The face location is applied (``BRep_Tool.Surface`` with one argument).

The patches hold the whole face: they reach as far as its trimming curves do, also across the end
of a period and past the range of a spline surface, and each is compared with the surface at two of
its corners and in its middle. A face for which that fails, and one of another kind of surface, has
no patches (``KernelError``), and what is asked about it stays undecided. Which patches the face
uses is told by its ``outline``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import NamedTuple

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.GCPnts import GCPnts_AbscissaPoint
from OCC.Core.Geom import Geom_BSplineSurface, Geom_RectangularTrimmedSurface
from OCC.Core.GeomConvert import GeomConvert_BSplineSurfaceToBezierSurface, geomconvert
from OCC.Core.gp import gp_Pnt, gp_Vec
from OCC.Core.TopAbs import TopAbs_REVERSED

from ..core.errors import KernelError
from . import splines
from .curvehull import pieces_over
from .guard import _kernel_error, occ_guard
from .outline import Use, trim_outline
from .ownperiod import uv_bounds
from .seams import surplus
from .shapes import ShapeHandle
from .sweeps import swept_patches
from .topology import seam_uses

FLAT_WEIGHT = 1e-12  # weights equal to this are one: moves a surface by as little of its size
SAME_POINT_REL = 1e-9  # a corner of a patch on the surface: of the size of the coordinates ...
SAME_POINT_MM = 1e-7  # ... and at least this
# ... of a patch that lies mostly past the surface's range: there the kernel's own rounding grows
# with the way (SimJEB 248, face 4: 768 widths of the first span away it is 1.5e-5 mm off)
PAST_POINT_MM = 1e-4
ARC_ERROR = 1e-9  # radians or mm: rounding of the closed form of a rational arc's angle
PARAM_DEGENERATE_REL = 1e-4  # a parameter direction this much slower than its fastest collapses
PARALLEL = 1e-9  # sine between the parameter directions below which there is no normal


@dataclass(frozen=True, slots=True)
class FacePatches:
    """Bezier patches of one face: homogeneous control points ``(n, du + 1, dv + 1, 4)``
    (``w x, w y, w z, w``), their (u, v) rectangles ``(n, 4)`` (u0, u1, v0, v1), the sampled
    trimming boundary as segments ``(m, 2, 2)`` with their sag (none: no closed outline, all of
    the surface is meant), and the face's (u, v) bounds.

    Rectangles of a B-spline face are exact in its own parameters (de Casteljau at 0.5 splits
    at the parameter midpoint). A rational arc is not linear in its angle: ``native`` tells which
    (u, v) a rectangle means there. ``perr`` is the rounding of that."""

    ctrl: np.ndarray
    rect: np.ndarray
    trim: np.ndarray
    bounds: tuple[float, float, float, float]
    perr: np.ndarray  # (n, 2): bound of the error of a rectangle's (u, v) in ``native``
    tsag: np.ndarray  # (m,): distance of each trimming segment from its pcurve
    # per direction: the ends of the arcs that were converted one by one, where the parameter
    # is an angle and each arc one rational Bezier piece (``None``: the parameter is linear)
    arcs: tuple[np.ndarray | None, np.ndarray | None] = (None, None)
    uses: tuple[Use, ...] = ()  # the trimming curves whose segments ``trim`` holds
    # per direction: by how much the bounds are longer than the turn that the face goes round
    # once (nan: it does not go all the way round, or perhaps more than once; ``seams``)
    surplus: tuple[float, float] = (math.nan, math.nan)
    cache: dict = field(default_factory=dict, repr=False, compare=False)  # of its users

    def arc_of(self, rect: np.ndarray) -> np.ndarray:
        """Per rectangle and direction the arc it lies in: where it begins and how wide it is
        ``(n, 2, 2)`` (width 0: the parameter is linear)."""
        out = np.zeros((len(rect), 2, 2))
        for d, ends in enumerate(self.arcs):
            if ends is not None:
                mid = 0.5 * (rect[:, 2 * d] + rect[:, 2 * d + 1])
                k = np.clip(np.searchsorted(ends, mid, side="right") - 1, 0, len(ends) - 2)
                out[:, d, 0], out[:, d, 1] = ends[k], ends[k + 1] - ends[k]
        return out

    def native(self, rect: np.ndarray) -> np.ndarray:
        """Rectangles in the face's own parameters (the function ``native``)."""
        return native(rect, self.arc_of(rect))

    def linear(self, rect: np.ndarray) -> np.ndarray:
        """The inverse of ``native``, also beyond the arcs' ends: with ``T`` the tangent of half
        the angle, ``t = T / (sin h + T (1 - cos h))``."""
        out, arc = np.array(rect, float), self.arc_of(rect)
        for d in (0, 1):
            a, w = arc[:, d].T
            if w.any():
                for col in (2 * d, 2 * d + 1):
                    T = np.tan(0.5 * (rect[:, col] - a))
                    out[:, col] = a + w * T / (np.sin(0.5 * w) + T * (1.0 - np.cos(0.5 * w)))
        return out


def native(rect: np.ndarray, arc: np.ndarray) -> np.ndarray:
    """Rectangles in the own parameters of their faces, each in the arcs ``arc`` (``arc_of``).
    Subdivision halves a rational arc at the middle of its Bezier parameter ``t``, which is not the
    middle of the angle: the point of the arc of opening ``2 h`` at ``t`` is at the angle ``2 atan(t
    sin h / (1 - t + t cos h))`` (its half-angle form ``(1 - t) + t e^{ih}``, squared). Exact, where
    the linear map was off by up to ``perr`` and kept cells outside the face (SimJEB 417, 0.06
    mm)."""
    if not arc[..., 1].any():
        return rect
    out = np.array(rect, float)
    for d in (0, 1):
        on = np.flatnonzero(arc[:, d, 1])
        a, w = arc[on, d].T
        for col in (2 * d, 2 * d + 1):
            t = np.clip((rect[on, col] - a) / w, 0.0, 1.0)
            h = 0.5 * w
            out[on, col] = a + 2.0 * np.arctan2(t * np.sin(h), 1.0 - t + t * np.cos(h))
    return out


def _spline(surface) -> Geom_BSplineSurface | None:
    if surface.IsKind("Geom_BezierSurface"):
        return geomconvert.SurfaceToBSplineSurface(surface)
    try:
        return Geom_BSplineSurface.DownCast(surface)
    except TypeError:  # pythonocc raises on a type mismatch
        return None


def _converted(surface, u0: float, u1: float, v0: float, v1: float):
    """What is no spline surface as one, over a rectangle."""
    trimmed = Geom_RectangularTrimmedSurface(surface, u0, u1, v0, v1)
    return geomconvert.SurfaceToBSplineSurface(trimmed)


def _spline_patches(bs, bounds, k: int, max_patches: int) -> tuple[np.ndarray, np.ndarray]:
    """The patches of a spline surface over ``bounds``: its pieces in one direction, of all rows of
    poles at once, and the pieces of these in the other. A trimming curve may leave the surface's
    range: a STEP reader that projects an edge anew overshoots by the edge's tolerance (SimJEB 148,
    face 108: 0.6 % in v). OpenCascade evaluates the surface there with the polynomials of its last
    span, so the end patches go on, as long as their weights allow it."""
    periodic = bs.IsUPeriodic(), bs.IsVPeriodic()
    if any(periodic):
        bs = Geom_BSplineSurface.DownCast(bs.Copy())
        if periodic[0]:
            bs.SetUNotPeriodic()
        if periodic[1]:
            bs.SetVNotPeriodic()
    w = splines.weights(bs)[..., None]
    net, ends = np.concatenate([splines.poles(bs) * w, w], axis=-1), {}
    ways = [(splines.knots(bs, "U"), bs.UDegree()), (splines.knots(bs, "V"), bs.VDegree())]
    # the rounding of a cut would grow with the way that the other direction goes on past its end
    one = int(_beyond(*ways[1], *bounds[2:]) > _beyond(*ways[0], *bounds[:2]))
    net = np.moveaxis(net, one, 0)
    for c in (one, 1 - one):
        knots, p = ways[c]
        try:
            got = pieces_over((net.reshape(len(net), -1), knots, p), *bounds[2 * c : 2 * c + 2],
                              periodic[c], splines.ROUND_REL,
                              max_patches // max(map(len, ends.values()), default=1))  # fmt: skip
        except ValueError as e:
            raise _fail(k, "no part of the surface within its trimming curves") from e
        if got is None:
            raise _fail(k, f"more than {max_patches} patches")
        # rows of poles, pieces, their poles: the rows are of the other direction from now on
        net = np.moveaxis(got[0].reshape(-1, p + 1, *net.shape[1:]), 2, 0)
        ends[c] = got[1]
    # the pieces of ``one``, those of the other direction, its poles, and the poles of ``one``
    ctrl = net.transpose((1, 0, 2, 3, 4) if one else (0, 1, 3, 2, 4)).reshape(
        -1, ways[0][1] + 1, ways[1][1] + 1, 4)  # fmt: skip
    if not (ctrl[..., 3] > 0.0).all():
        raise _fail(k, "a weight that is not positive")
    u, v = ends[0], ends[1]
    return _polynomial(ctrl), np.hstack([np.repeat(u, len(v), axis=0), np.tile(v, (len(u), 1))])


def _beyond(knots: np.ndarray, p: int, lo: float, hi: float) -> float:
    """How far ``[lo, hi]`` goes past the ends of a spline, in widths of its end spans."""
    s = np.unique(knots[p : len(knots) - p])
    return max((s[0] - lo) / (s[1] - s[0]), (hi - s[-1]) / (s[-1] - s[-2]), 0.0)


def _polynomial(ctrl: np.ndarray) -> np.ndarray:
    """Weights that are even but for rounding as ones."""
    w = ctrl[..., 3:]
    if np.ptp(w) > FLAT_WEIGHT * np.abs(w).max():
        return ctrl
    return np.concatenate([ctrl[..., :3] / w, np.ones_like(w)], axis=-1)


def _reach(bounds, trim: np.ndarray, sag: np.ndarray) -> tuple[float, float, float, float]:
    """The range of the outline (``bounds``: without one). ``UVBounds`` cuts some curves off at the
    surface's range, and goes as far as the poles of others: a border of degree 11 has them up to 12
    beyond its own range (a hole of a turbine blade, which so went round its cylinder 3 times)."""
    if not len(trim):
        return tuple(float(x) for x in bounds)
    lo, hi = (trim - sag[:, None, None]).min((0, 1)), (trim + sag[:, None, None]).max((0, 1))
    out = list(bounds)
    for c in (0, 1):
        room = splines.ROUND_REL * (bounds[2 * c + 1] - bounds[2 * c])
        if abs(lo[c] - bounds[2 * c]) > room:
            out[2 * c] = lo[c]
        if abs(hi[c] - bounds[2 * c + 1]) > room:
            out[2 * c + 1] = hi[c]
    return tuple(float(x) for x in out)


def _fail(k: int, what: str):
    return _kernel_error(
        "KERNEL.NOT_DONE", "bezier_patches", f"face {k}: {what}", (), stage="kernel"
    )


def _bezier(bs, k: int, max_patches: int) -> np.ndarray:
    """The patches of what OpenCascade made a spline surface of."""
    conv = GeomConvert_BSplineSurfaceToBezierSurface(bs)
    nu, nv = conv.NbUPatches(), conv.NbVPatches()
    if not 0 < nu * nv <= max_patches:
        raise _fail(k, f"{nu * nv} patches")
    ctrl = np.empty((nu * nv, bs.UDegree() + 1, bs.VDegree() + 1, 4))
    for n, (i, j) in enumerate(np.ndindex(nu, nv)):
        patch = conv.Patch(i + 1, j + 1)
        if (patch.UDegree(), patch.VDegree()) != (bs.UDegree(), bs.VDegree()):
            raise _fail(k, "patch degree")
        ctrl[n, ..., 3] = splines.weights(patch)
        ctrl[n, ..., :3] = splines.poles(patch) * ctrl[n, ..., 3:]
    return _polynomial(ctrl)


def face_patches(handle: ShapeHandle, k: int, max_patches: int = 40000) -> FacePatches:
    """Bezier patches of face ``k`` (index order), made once. ``KernelError`` when the surface
    cannot be converted, has more than ``max_patches`` patches, or the patches do not hold the
    face."""
    made = handle.cache.setdefault("face_patches", {})
    if k not in made:
        with occ_guard("bezier_patches"):
            made[k] = _face_patches(handle, k, max_patches)
    return made[k]


def _face_patches(handle: ShapeHandle, k: int, max_patches: int) -> FacePatches:
    face = handle.index.face(handle.index.faces[k])
    surface = splines.untrimmed(BRep_Tool.Surface(face))
    bounds = uv_bounds(face)
    trim, tsag, uses = trim_outline(face, bounds)
    bounds = _reach(bounds, trim, tsag)
    more = surplus(face, surface, bounds, trim, tsag, uses)
    uses = tuple(u._replace(edge=handle.index.edge_index(u.edge)) for u in uses)
    spline, arcs = _spline(surface), (None, None)
    if spline is not None:
        ctrl, rect = _spline_patches(spline, bounds, k, max_patches)
    elif (swept := swept_patches(surface, bounds)) is not None:
        ctrl, rect, arcs = swept
        if len(rect) > max_patches:
            raise _fail(k, f"{len(rect)} patches")
    elif surface.IsKind("Geom_ElementarySurface"):
        ctrl, rect, arcs = _pieces_of(surface, bounds, k)
    else:
        raise _fail(k, "a surface without a known exact form")
    perr = np.full((len(rect), 2), 0.0 if spline is not None else ARC_ERROR)
    out = FacePatches(ctrl, rect, trim, bounds, perr, tsag, arcs, uses, more)
    _confirm(out, surface, k)
    return out


def _pieces_of(surface, bounds, k: int) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Patches, rectangles and arcs of an elementary surface, each arc one patch."""
    u0, u1, v0, v1 = bounds
    # R7: a sphere's v is an angle too (not periodic). It ends at the poles; a STEP re-import gave
    # v1 = pi/2 + 1e-13, which the conversion rejects (SimJEB 446 round trip, face 305)
    if sphere := surface.IsKind("Geom_SphericalSurface"):
        v0, v1 = max(v0, -0.5 * math.pi), min(v1, 0.5 * math.pi)
    angle = surface.IsUPeriodic(), surface.IsVPeriodic() or sphere
    t = [splines.arcs(*x) if turns else np.array(x)
         for x, turns in zip(((u0, u1), (v0, v1)), angle, strict=True)]  # fmt: skip
    rect = np.array([(*a, *b) for a in pairwise(t[0]) for b in pairwise(t[1])])
    ctrl = []
    for r in rect.tolist():
        bs = _converted(surface, *r)
        if bs is None:
            raise _fail(k, "no B-spline form")
        ctrl.append(_bezier(bs, k, len(rect)))
        if len(ctrl[-1]) != 1 or ctrl[-1].shape != ctrl[0].shape:
            raise _fail(k, "an arc in several patches, or of another degree")
    arcs = tuple(x if turns else None for x, turns in zip(t, angle, strict=True))
    return np.concatenate(ctrl), rect, arcs


def _confirm(fp: FacePatches, surface, k: int) -> None:
    """That the patches reach the face's bounds, and that two opposite corners of each and its
    middle lie on the surface at their own parameters: a conversion that went wrong must not hide a
    face."""
    (u0, u1, v0, v1), r = fp.bounds, fp.rect
    du, dv = 2.0 * splines.ROUND_REL * (u1 - u0), 2.0 * splines.ROUND_REL * (v1 - v0)
    if surface.IsKind("Geom_SphericalSurface"):
        v0, v1 = max(v0, -0.5 * math.pi), min(v1, 0.5 * math.pi)
    if (r[:, 0].min() > u0 + du or r[:, 1].max() < u1 - du or r[:, 2].min() > v0 + dv
            or r[:, 3].max() < v1 - dv):  # fmt: skip
        raise _fail(k, "the patches end before the trimming curves")
    b, c = (_halves(n) for n in fp.ctrl.shape[1:3])
    mid = np.einsum("i,nijk,j->nk", b, fp.ctrl, c)
    X = np.concatenate([fp.ctrl[:, 0, 0], fp.ctrl[:, -1, -1], mid])
    X = X[:, :3] / X[:, 3:]
    m = 0.5 * (r[:, ::2] + r[:, 1::2])
    at = np.concatenate([r[:, ::2], r[:, 1::2], fp.native(np.repeat(m, 2, axis=1))[:, ::2]])
    Y = np.array([surface.Value(u, v).Coord() for u, v in at.tolist()])
    near = np.full(len(r), SAME_POINT_MM + SAME_POINT_REL * np.abs(Y).max())
    if surface.IsKind("Geom_BoundedSurface"):  # a spline, which has an end
        s, turns = np.array(surface.Bounds()), (surface.IsUPeriodic(), surface.IsVPeriodic())
        past = np.maximum(s[::2] - r[:, ::2], r[:, 1::2] - s[1::2]) > 0.5 * (r[:, 1::2] - r[:, ::2])
        near[(past & ~np.array(turns)).any(axis=1)] += PAST_POINT_MM
    if not (np.isfinite(fp.ctrl).all() and (np.abs(X - Y).max(axis=1) <= np.tile(near, 3)).all()):
        raise _fail(k, "patches off the surface")


def _halves(n: int) -> np.ndarray:
    """The ``n`` Bernstein polynomials in the middle of their range."""
    return np.array([math.comb(n - 1, i) for i in range(n)]) * 0.5 ** (n - 1)


def patches_at(surface, like: FacePatches) -> FacePatches | None:
    """The patches of the elementary ``surface`` over the (u, v) rectangles of the patches
    ``like`` of another one of its kind, without any trimming (``None``: they differ in form)."""
    ctrl = np.empty_like(like.ctrl)
    with occ_guard("patches_at"):
        for n, r in enumerate(like.rect.tolist()):
            c = _bezier(_converted(surface, *r), n, len(like.rect))
            if len(c) != 1 or c.shape[1:] != ctrl.shape[1:]:
                return None
            ctrl[n] = c[0]
    return replace(like, ctrl=ctrl, trim=np.zeros((0, 2, 2)), tsag=np.zeros(0), uses=(), cache={})


class EdgeFrames(NamedTuple):
    """An edge and some of its faces at ``n`` parameters of the edge."""

    t: np.ndarray  # (n,)
    X: np.ndarray  # (n, 3) of the edge's curve, and
    dX: np.ndarray  # (n, 3) its derivative
    uv: np.ndarray  # (faces, n, 2) of the pcurves
    Su: np.ndarray  # (faces, n, 3) the derivatives of the surfaces there
    Sv: np.ndarray
    N: np.ndarray  # (faces, n, 3) the faces' oriented unit normals (nan where they have none)

    def wedge(self) -> np.ndarray:
        """The angle in radians between the first two faces, through the material or the void
        (nan: not known): that by which their normals miss being opposite."""
        a, b = self.N[:2]
        return np.pi - np.arctan2(np.linalg.norm(np.cross(a, b), axis=1),
                                  np.einsum("ij,ij->i", a, b))  # fmt: skip


def edge_frames(handle: ShapeHandle, e: int, faces, t: np.ndarray | int) -> EdgeFrames:
    """Edge ``e`` with ``faces`` (indices) at the parameters ``t``, or at so many that are equally
    far apart. No normal where a parameter direction is ``PARAM_DEGENERATE_REL`` of its fastest
    along the edge or slower: at the collapsed corner of a face it is rounding noise, and the
    angle between the faces came out as anything (SimJEB 275: 0.4 instead of 179.6 degrees)."""
    idx = handle.index
    with occ_guard("edge_frames"):
        edge = idx.edge(idx.edges[e])
        curve, first, last = BRep_Tool.Curve(edge)
        at = np.linspace(first, last, t) if isinstance(t, int) else np.asarray(t, float)
        p, d1, d2 = gp_Pnt(), gp_Vec(), gp_Vec()
        line, uv, D, sign = np.empty((len(at), 6)), [], [], []
        for n, x in enumerate(at.tolist()):
            curve.D1(x, p, d1)
            line[n] = (*p.Coord(), *d1.Coord())
        for k in faces:
            face = idx.face(idx.faces[k])
            use = next(iter(seam_uses(edge, face)), edge)  # at a seam each face has its own curve
            c2d, surface = BRep_Tool.CurveOnSurface(use, face)[0], BRep_Tool.Surface(face)
            if c2d is None:
                raise _fail(k, f"edge {e} has no trimming curve")
            uv.append([c2d.Value(x).Coord() for x in at.tolist()])
            here = np.empty((len(at), 6))
            for n, (u, v) in enumerate(uv[-1]):
                surface.D1(u, v, p, d1, d2)
                here[n] = (*d1.Coord(), *d2.Coord())
            D.append(here)
            sign.append(-1.0 if face.Orientation() == TopAbs_REVERSED else 1.0)
    Su, Sv = np.array(D)[..., :3], np.array(D)[..., 3:]
    speed = np.linalg.norm(Su, axis=2), np.linalg.norm(Sv, axis=2)
    N = np.cross(Su, Sv)
    m = np.linalg.norm(N, axis=2)
    ok = m > PARALLEL * speed[0] * speed[1]
    for s in speed:
        ok &= s > PARAM_DEGENERATE_REL * s.max(axis=1, keepdims=True)
    N = np.where(ok[..., None], N / np.where(ok, m, 1.0)[..., None], np.nan)
    N *= np.array(sign)[:, None, None]
    return EdgeFrames(at, line[:, :3], line[:, 3:], np.array(uv), Su, Sv, N)


def edge_wedge_deg(handle: ShapeHandle, e: int, i: int, j: int, n: int = 33) -> float | None:
    """Smallest angle between faces ``i`` and ``j`` along their shared edge ``e``, at ``n`` places
    (``None``: not known at any)."""
    try:
        w = edge_frames(handle, e, (i, j), n).wedge()
    except KernelError:
        return None
    w = w[np.isfinite(w)]
    return float(np.degrees(w.min())) if len(w) else None


def sharp_edge_samples(
    handle: ShapeHandle, spacing: float, max_wedge_deg: float = 150.0
) -> tuple[np.ndarray, np.ndarray]:
    """Points about ``spacing`` apart and unit tangents along the edges between two faces that
    meet at less than ``max_wedge_deg`` (sharp edges; Mode 2 edge anchors)."""
    idx = handle.index
    pts, tans = [], []
    for e, faces in enumerate(idx.edge_faces):
        fs = sorted(set(faces))
        if len(fs) != 2:
            continue
        w = edge_wedge_deg(handle, e, fs[0], fs[1], n=9)
        if w is None or w >= max_wedge_deg:
            continue
        with occ_guard("sharp_edge_samples"):
            c = BRepAdaptor_Curve(idx.edge(idx.edges[e]))
            t0, t1 = c.FirstParameter(), c.LastParameter()
            n = max(2, int(np.ceil(GCPnts_AbscissaPoint.Length(c) / spacing)) + 1)
            p, v = gp_Pnt(), gp_Vec()
            for t in np.linspace(t0, t1, n):
                c.D1(float(t), p, v)
                if v.Magnitude() > 1e-12:
                    pts.append(p.Coord())
                    tans.append(
                        (v.X() / v.Magnitude(), v.Y() / v.Magnitude(), v.Z() / v.Magnitude())
                    )
    if not pts:
        return np.zeros((0, 3)), np.zeros((0, 3))
    return np.asarray(pts, float), np.asarray(tans, float)


__all__ = [
    "EdgeFrames",
    "FacePatches",
    "edge_frames",
    "edge_wedge_deg",
    "face_patches",
    "native",
    "sharp_edge_samples",
]
