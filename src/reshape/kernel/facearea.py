"""The area of a face, by more than one integral (report 39).

The kernel integrates a face with a fixed number of points per side of its boundary. Bounded by
a spline of many spans, the flat end of an oval plate got 3.02 mm^2 instead of 4.83, another 9.46
instead of 3.77, and was refused as the face of its region. The adaptive integral is right there
and returns 0 for a face whose edge lies in the second period of its trimming curve. Where the two
agree to ``AGREE``, that is taken for the area; where they do not, ``rim_integral`` decides. On the
faces of 357 CAD files two that agreed were right to 0.2 %; a surface with creases can deceive both.

It uses Green's formula, as the kernel does: the area is the integral of ``A dv`` round the wires in
the parameter plane, ``A(u, v)`` that of ``|S_u x S_v|`` along ``u`` from the middle of the wires.
But it has Gauss points on every smooth piece of a trimming curve, no piece across a knot of the
surface, whatever period the face lies in, and on every knot span along ``u``. Shorter pieces are
taken until that changes the area by less than a hundredth of what the checks allow it (``ROUNDS``:
in the hole of a ring a surface may be folded: SimJEB 220, F869). On all surfaces but splines
``|S_u x S_v|`` is constant along one parameter, and ``A`` a product; along the other one that of an
extrusion or a revolution changes from knot to knot of its profile.

The integrals over whole spans are asked for at every point of the wires. Of a face with many (the
wall of a cooled blade has 306 openings and 122 x 45 spans: two hours) they are taken from their
polynomial on every span along ``v`` (``NODES``)."""

from __future__ import annotations

import math

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.Geom2dAdaptor import Geom2dAdaptor_Curve
from OCC.Core.GeomAbs import GeomAbs_CN
from OCC.Core.GeomAdaptor import GeomAdaptor_Surface
from OCC.Core.gp import gp_Pnt, gp_Pnt2d, gp_Vec, gp_Vec2d
from OCC.Core.GProp import GProp_GProps
from OCC.Core.TColStd import TColStd_Array1OfReal
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FORWARD, TopAbs_REVERSED
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from ..geometry.bspline import Patch, basis_ders, distinct_spans
from . import splines
from .certify import pcurve_form
from .convert import geom_to_patch
from .guard import occ_guard
from .ownperiod import uv_bounds
from .shapes import ShapeHandle

ADAPTIVE = 1e-3  # relative error asked of the adaptive integral
AGREE = 1e-3  # two integrals farther apart than this share leave the area to ``rim_integral``: a
# plane of ABC 00001471 had 0.7 % between them and was 1.9 % larger than either
PIECES = 8  # at least so many on a trimming curve (one arc of a circle is one smooth piece)
ROUNDS = ((1, 3), (3, 3), (9, 3), (9, 5))  # parts of every piece (by thirds: the middle may be the
# half already) and points on each of them. More points on the same pieces come last: where a
# surface is folded on the way, 3 and 5 of them agreed to 0.08 % and were 8.6 % off
SAME = 1e-3  # the integral is right once the next round changes it by less than this share
AT_ONCE = 500  # points of the wires whose inner integrals are held at a time
AT_MOST = 2e7  # points of the surface looked at for them all, some seconds: for more
NODES = 8  # the integrals come from polynomials along ``v`` with so many nodes
MOST = 5e8  # points of the surface for one round, minutes: no further one is made that takes more
_SAME_U = {
    "Geom_Plane",
    "Geom_CylindricalSurface",
    "Geom_ConicalSurface",
    "Geom_SphericalSurface",
    "Geom_ToroidalSurface",
    "Geom_SurfaceOfRevolution",
}  # |S_u x S_v| is that of any u
_SAME_V = {"Geom_SurfaceOfLinearExtrusion"}  # fmt: skip


def integral(face, eps: float | None = None) -> float:
    """The area of ``face`` by the fixed rule, or by the adaptive one to ``eps``: negative for a
    face on the wrong side of its wires, ``nan`` when the kernel cannot integrate it."""
    props = GProp_GProps()
    try:
        brepgprop.SurfaceProperties(topods.Face(face.Oriented(TopAbs_FORWARD)), props,
                                    *(() if eps is None else (eps, False)))  # fmt: skip
        return float(props.Mass())
    except Exception:  # noqa: BLE001 - an unusable face has no area
        return math.nan


def triangle_area(V: np.ndarray, tris: np.ndarray) -> float:
    t = V[tris]
    return 0.5 * float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())


def _gauss(ends: np.ndarray, points: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights on each of the intervals between ``ends``, ``(n, points)``."""
    x, w = np.polynomial.legendre.leggauss(points)
    mid, half = 0.5 * (ends[1:] + ends[:-1]), 0.5 * np.diff(ends)
    return mid[:, None] + half[:, None] * x, half[:, None] * w


def _refined(ends: np.ndarray, parts: int) -> np.ndarray:
    """The ends of ``parts`` equal pieces of each of the intervals between ``ends``."""
    return np.interp(np.arange((len(ends) - 1) * parts + 1) / parts, np.arange(len(ends)), ends)


def _nodes(ends: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``NODES`` nodes on each of the intervals between ``ends``, and what those of its own
    interval count for the value of their polynomial at each ``x``, ``(len(x), NODES)``."""
    legendre = np.polynomial.legendre
    t = legendre.leggauss(NODES)[0]
    k = np.clip(np.searchsorted(ends, x, side="right") - 1, 0, len(ends) - 2)
    own = 2.0 * (x - ends[k]) / (ends[k + 1] - ends[k]) - 1.0
    share = legendre.legvander(own, NODES - 1) @ np.linalg.inv(legendre.legvander(t, NODES - 1))
    return _gauss(ends, NODES)[0].ravel(), share


def _smooth(count, intervals) -> np.ndarray:
    """The ends of the smooth pieces an adaptor of the kernel tells by these two methods."""
    knots = TColStd_Array1OfReal(1, count(GeomAbs_CN) + 1)
    intervals(knots, GeomAbs_CN)
    return np.array([knots.Value(i) for i in range(1, knots.Length() + 1)])


def _knot_lines(surface, face, axis: int) -> np.ndarray:
    """The knots of a surface along ``u`` (``axis`` 0) or ``v`` between the ends of a face, those of
    other periods too."""
    on = GeomAdaptor_Surface(surface, *uv_bounds(face))
    along = (on.NbVIntervals, on.VIntervals) if axis else (on.NbUIntervals, on.UIntervals)
    return _smooth(*along)[1:-1]


def _rim(face, axis: int, lines: np.ndarray, cut: int, points: int) -> np.ndarray:
    """Points of the wires of ``face`` in its parameter plane, and what each adds to an integral
    round them: rows ``u, v, w du, w dv``. No piece crosses one of the ``lines`` of constant
    ``axis``. ``cut``: parts of every piece; ``points``: on each."""
    rows, ex = [], TopExp_Explorer(face, TopAbs_EDGE)
    p, d = gp_Pnt2d(), gp_Vec2d()
    while ex.More():
        edge = topods.Edge(ex.Current())
        ex.Next()
        if edge.Orientation() not in (TopAbs_FORWARD, TopAbs_REVERSED):
            continue  # an edge inside the face bounds nothing
        c, a, b = BRep_Tool.CurveOnSurface(edge, face)
        on = Geom2dAdaptor_Curve(c, a, b)
        ends = _smooth(on.NbIntervals, on.Intervals)
        form = pcurve_form(c) if len(lines) else None
        if form is not None and (form := form.over(a, b)) is not None:
            t = np.array(form.crossings(axis, lines, a, b))
            ends = np.union1d(ends, t[(t > a) & (t < b)])
        ends = _refined(ends, cut * math.ceil(PIECES / (len(ends) - 1)))
        side = -1.0 if edge.Orientation() == TopAbs_REVERSED else 1.0
        for t, w in zip(*(x.ravel().tolist() for x in _gauss(ends, points)), strict=True):
            c.D1(t, p, d)
            rows.append((p.X(), p.Y(), side * w * d.X(), side * w * d.Y()))
    return np.array(rows).reshape(-1, 4)


def _basis(x: np.ndarray, knots: np.ndarray, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """The basis functions that are not zero at ``x``, ``(len(x), degree + 1)``, and their values
    and derivatives, ``(2, degree + 1, len(x))``."""
    span, ders = basis_ders(x, knots, degree, 1)
    return span[:, None] - degree + np.arange(degree + 1), ders


def _stretch(H: np.ndarray, Bu: tuple, Bv: tuple) -> np.ndarray:
    """``|S_u x S_v|`` on the grid of the parameters of two ``_basis``; ``H``: the poles times
    their weights, and these."""
    (iu, bu), (iv, bv) = Bu, Bv
    rows = [np.einsum("anbd,bn->and", H[:, iv], b) for b in bv]  # the net at every v
    S, Su, Sv = (sum(row[iu[:, k]] * b[k][:, None, None] for k in range(len(b)))
                 for row, b in ((rows[0], bu[0]), (rows[0], bu[1]), (rows[1], bu[0])))  # fmt: skip
    w = S[..., 3:]
    X = S[..., :3] / w
    n = np.cross((Su[..., :3] - X * Su[..., 3:]) / w, (Sv[..., :3] - X * Sv[..., 3:]) / w)
    return np.sqrt((n * n).sum(axis=2))


def _running(
    patch: Patch, periods: tuple, u: np.ndarray, v: np.ndarray, cut: int, points: int
) -> np.ndarray:
    """The integral of ``|S_u x S_v|`` along ``u`` to each point, from the middle of them and on no
    path beyond it: outside its wires a surface may be folded. ``cut``: parts of every span;
    ``points``: on each."""
    H = np.concatenate([patch.poles * patch.weights[..., None], patch.weights[..., None]], axis=2)
    a, b = patch.u_range
    turns = 0.0 * u if periods[0] is None else np.floor((u - a) / periods[0])
    if periods[1] is not None:
        v = v - np.floor((v - patch.v_range[0]) / periods[1]) * periods[1]
    u, v = patch.clip_uv(u - turns * (periods[0] or 0.0), v)
    middle = float(np.median(u))
    ends = np.union1d(_refined(distinct_spans(patch.uknots, a, b), cut), middle)
    x, w = _gauss(ends, points)
    k = np.clip(np.searchsorted(ends, u, side="right") - 1, 0, len(ends) - 2)
    k += u < middle  # the end of its span towards the middle
    start = int(np.searchsorted(ends, middle))
    Bu = _basis(x.ravel(), patch.uknots, patch.p)

    def upto(v: np.ndarray) -> np.ndarray:
        """The integrals from the first of the ends to each, ``(ends, len(v))``."""
        grid = _stretch(H, Bu, _basis(v, patch.vknots, patch.q)).reshape(*x.shape, -1)
        whole = np.einsum("sgi,sg->si", grid, w)
        return np.vstack([np.zeros(whole.shape[1]), np.cumsum(whole, axis=0)])

    out = np.empty(len(u))
    far = _refined(distinct_spans(patch.vknots, *patch.v_range), cut)
    if len(u) * x.size > AT_MOST and len(u) > NODES * (len(far) - 1):
        at_v, share = _nodes(far, v)
        known = np.hstack([upto(p) for p in np.split(at_v, range(AT_ONCE, len(at_v), AT_ONCE))])
        first = np.clip(np.searchsorted(far, v, side="right") - 1, 0, len(far) - 2) * NODES
        out[:] = 0.0
        for n in range(NODES):
            c = first + n
            out += share[:, n] * (known[k, c] + turns * known[-1, c] - known[start, c])
    else:
        for i in range(0, len(u), AT_ONCE):
            at = slice(i, i + AT_ONCE)
            got = upto(v[at])
            out[at] = got[k[at], np.arange(got.shape[1])] + turns[at] * got[-1] - got[start]
    x, w = np.polynomial.legendre.leggauss(points)  # and from there to the point
    half = 0.5 * (u - ends[k])
    at = (ends[k] + half)[:, None] + half[:, None] * x
    _, su, sv = patch.derivatives(at.ravel(), np.repeat(v, points))
    return out + half * (np.linalg.norm(np.cross(su, sv), axis=1).reshape(-1, points) @ w)


def _effort(patch: Patch, count: int, cut: int, points: int) -> int:
    """Points of the surface at which ``_running`` looks for ``count`` points of the wires."""
    across, along = patch.spans
    return across * cut * points * min(count, NODES * along * cut)


def _product(surface, axis: int, rim: np.ndarray) -> float:
    """The integral round the wires on a surface whose ``|S_u x S_v|`` changes only along
    ``axis``."""
    p, su, sv = gp_Pnt(), gp_Vec(), gp_Vec()
    n = np.empty(len(rim))
    for i, at in enumerate(rim[:, :2].tolist()):
        surface.D1(*at, p, su, sv)
        n[i] = su.Crossed(sv).Magnitude()
    u, v, du, dv = (rim - [*np.median(rim[:, :2], axis=0), 0.0, 0.0]).T
    return float((n * u) @ dv if axis else -(n * v) @ du)


def rim_integral(face) -> float:
    """The area of ``face`` by the module's own integral round its wires, signed as ``integral``;
    ``nan`` for a face without wires or trimming curves and for other kinds of surfaces."""
    try:
        face = topods.Face(face.Oriented(TopAbs_FORWARD))
        surface = splines.untrimmed(BRep_Tool.Surface(face))
        kind, patch = surface.DynamicType().Name(), None
        if kind == "Geom_BSplineSurface":
            patch, periods = geom_to_patch(Geom_BSplineSurface.DownCast(surface))
        elif kind not in _SAME_U | _SAME_V:
            return math.nan
        axis, area = 0 if kind in _SAME_V else 1, math.inf
        lines = _knot_lines(surface, face, axis)
        for how in ROUNDS:
            rim, before = _rim(face, axis, lines, *how), area
            if patch is None:
                area = _product(surface, axis, rim)
            elif math.isfinite(area) and _effort(patch, len(rim), *how) > MOST:
                break
            else:
                area = float(_running(patch, periods, rim[:, 0], rim[:, 1], *how) @ rim[:, 3])
            if abs(area - before) <= SAME * abs(area):
                break
        return area
    except Exception:  # noqa: BLE001 - an unusable face has no area
        return math.nan


def face_area(face) -> float:
    """Area of a face (mm^2, not negative); ``inf`` when it cannot be measured."""
    known = [abs(a) for a in (integral(face), integral(face, ADAPTIVE)) if math.isfinite(a)]
    if len(known) == 2 and abs(known[0] - known[1]) <= AGREE * max(known):
        return known[1]
    own = abs(rim_integral(face))
    return own if math.isfinite(own) else max(known, default=math.inf)


def face_areas(handle: ShapeHandle) -> np.ndarray:
    """The area of every face of a shape (mm^2)."""
    with occ_guard("face_areas"):
        return np.array([face_area(handle.index.face(name)) for name in handle.index.faces])


__all__ = ["ADAPTIVE", "face_area", "face_areas", "integral", "rim_integral", "triangle_area"]
