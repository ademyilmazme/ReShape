"""Exact join of B-spline faces whose surfaces share a whole boundary (report 33, item 29): two
non-rational B-spline surfaces that meet along a full iso line of each, with the same
parameterisation along it, are one B-spline surface: their pole nets concatenated across the
joint (a knot of full multiplicity there) and the joint knot removed as far as the geometry
allows within the budget. No fitting: the poles are the originals', so the merged face lies on
the faces it replaces up to the knot removal.

Steps for a pair (as Analysis Situs' ``asiAlgo_PatchJointAdaptor`` unifies two patches along a
joint, reimplemented, BSD-3): orient both so the joint is u-max of the first and u-min of the
second (``ExchangeUV``, ``UReverse``, ``VReverse``); raise them to common degrees; map both v
ranges onto [0, 1] and insert each other's v knots; the joint pole rows must coincide within
``JOIN_SHARE`` of the tolerance (else the boundaries are not one curve with one
parameterisation, and the faces are not exactly joinable); scale the second u range so the
cross-joint derivatives match (C1 where the surfaces are, which lets the knot removal take the
joint knot out); concatenate; remove the joint knot down as far as ``RemoveUKnot`` keeps within
half the tolerance. A selection of more faces is joined pair by pair.
"""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Pnt
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

from .guard import occ_guard
from .shapes import ShapeHandle

JOIN_SHARE = 1e-3  # the joint pole rows must coincide within this share of the tolerance


def _bspline(handle: ShapeHandle, k: int) -> Geom_BSplineSurface | None:
    surf = BRep_Tool.Surface(handle.index.face(handle.index.faces[k]))
    name = surf.DynamicType().Name()
    if name not in ("Geom_BSplineSurface", "Geom_BezierSurface"):
        return None
    bs = geomconvert.SurfaceToBSplineSurface(surf)
    if bs.IsURational() or bs.IsVRational():
        return None
    return Geom_BSplineSurface.DownCast(bs.Copy())


def _flat(knots, mults) -> np.ndarray:
    return np.repeat(np.array(knots, float), np.array(mults, int))


def _knots(s: Geom_BSplineSurface, u: bool) -> tuple[list[float], list[int]]:
    n = s.NbUKnots() if u else s.NbVKnots()
    get_k, get_m = (s.UKnot, s.UMultiplicity) if u else (s.VKnot, s.VMultiplicity)
    return [get_k(i) for i in range(1, n + 1)], [get_m(i) for i in range(1, n + 1)]


def _poles(s: Geom_BSplineSurface) -> np.ndarray:
    return np.array([[s.Pole(i, j).Coord() for j in range(1, s.NbVPoles() + 1)]
                     for i in range(1, s.NbUPoles() + 1)])  # fmt: skip


def _set_v_unit(s: Geom_BSplineSurface) -> None:
    ks, _ = _knots(s, False)
    a, b = ks[0], ks[-1]
    arr = TColStd_Array1OfReal(1, len(ks))
    for i, k in enumerate(ks):
        arr.SetValue(i + 1, (k - a) / (b - a))
    s.SetVKnots(arr)


def _unify_v(a: Geom_BSplineSurface, b: Geom_BSplineSurface) -> None:
    for s, t in ((a, b), (b, a)):
        ks, ms = _knots(t, False)
        for k, m in zip(ks[1:-1], ms[1:-1], strict=True):
            s.InsertVKnot(float(k), int(m), 1e-12, False)


def _oriented(s: Geom_BSplineSurface, side: str, joint_at_end: bool) -> Geom_BSplineSurface:
    """A copy of ``s`` with its ``side`` (umin, umax, vmin, vmax) as u-max (``joint_at_end``)
    or u-min."""
    c = Geom_BSplineSurface.DownCast(s.Copy())
    if side in ("vmin", "vmax"):
        c.ExchangeUV()
        side = "umin" if side == "vmin" else "umax"
    if (side == "umin") == joint_at_end:
        c.UReverse()
    return c


def _concatenate(a: Geom_BSplineSurface, b: Geom_BSplineSurface) -> Geom_BSplineSurface:
    """``a`` then ``b`` along u (``a``'s last pole column equals ``b``'s first)."""
    p, q = a.UDegree(), a.VDegree()
    Pa, Pb = _poles(a), _poles(b)
    ua = _flat(*_knots(a, True))
    ub = _flat(*_knots(b, True))
    # cross-joint derivative magnitudes: p / span * (pole difference), matched by scaling b's u
    da = np.linalg.norm(Pa[-1] - Pa[-2], axis=1).mean() / max(ua[-1] - ua[-p - 2], 1e-300)
    db = np.linalg.norm(Pb[1] - Pb[0], axis=1).mean() / max(ub[p + 1] - ub[0], 1e-300)
    lam = db / da if da > 0 and db > 0 else (ua[-1] - ua[0]) / max(ub[-1] - ub[0], 1e-300)
    ub = ua[-1] + (ub - ub[0]) * lam
    flat = np.concatenate([ua[:-1], ub[p + 1 :]])  # the joint knot p times
    poles = np.concatenate([Pa, Pb[1:]])
    ku, mu = np.unique(np.round(flat, 14), return_counts=True)
    kv, mv = _knots(a, False)
    arr = TColgp_Array2OfPnt(1, poles.shape[0], 1, poles.shape[1])
    for i in range(poles.shape[0]):
        for j in range(poles.shape[1]):
            arr.SetValue(i + 1, j + 1, gp_Pnt(*map(float, poles[i, j])))

    def real(x):
        out = TColStd_Array1OfReal(1, len(x))
        for i, v in enumerate(x):
            out.SetValue(i + 1, float(v))
        return out

    def ints(x):
        out = TColStd_Array1OfInteger(1, len(x))
        for i, v in enumerate(x):
            out.SetValue(i + 1, int(v))
        return out

    return Geom_BSplineSurface(arr, real(ku), real(kv), ints(mu), ints(mv), p, q)


def join_surfaces(s1: Geom_BSplineSurface, s2: Geom_BSplineSurface, tol_mm: float
                  ) -> Geom_BSplineSurface | None:  # fmt: skip
    """The B-spline surface of ``s1`` and ``s2`` joined along a shared whole boundary (see the
    module notes), or ``None``."""
    gap = JOIN_SHARE * tol_mm
    with occ_guard("join_surfaces"):
        for side1 in ("umax", "umin", "vmax", "vmin"):
            for side2 in ("umin", "umax", "vmin", "vmax"):
                for flip in (False, True):
                    a, b = _oriented(s1, side1, True), _oriented(s2, side2, False)
                    if flip:
                        b.VReverse()
                    pu, pv = max(a.UDegree(), b.UDegree()), max(a.VDegree(), b.VDegree())
                    a.IncreaseDegree(pu, pv)
                    b.IncreaseDegree(pu, pv)
                    _set_v_unit(a)
                    _set_v_unit(b)
                    _unify_v(a, b)
                    if a.NbVPoles() != b.NbVPoles():
                        continue
                    Pa, Pb = _poles(a), _poles(b)
                    if float(np.linalg.norm(Pa[-1] - Pb[0], axis=1).max()) > gap:
                        continue
                    joined = _concatenate(a, b)
                    k = int(np.argmin(np.abs(np.array(_knots(joined, True)[0]) - a.UKnot(
                        a.NbUKnots()))))  # fmt: skip
                    for m in range(pu - 1, -1, -1):  # as far as the budget allows
                        if not joined.RemoveUKnot(k + 1, m, 0.5 * tol_mm):
                            break
                    return joined
    return None


def join_faces_surface(handle: ShapeHandle, faces, tol_mm: float
                       ) -> tuple[Geom_BSplineSurface | None, str]:  # fmt: skip
    """One B-spline surface for the B-spline faces ``faces`` (0-based) joined pair by pair along
    shared whole boundaries, or ``(None, reason)``."""
    surfs = {}
    for k in faces:
        s = _bspline(handle, int(k))
        if s is None:
            return None, "not all faces are non-rational B-spline faces"
        surfs[int(k)] = s
    left = list(surfs)
    cur = surfs[left.pop(0)]
    while left:
        for k in left:
            got = join_surfaces(cur, surfs[k], tol_mm)
            if got is not None:
                cur = got
                left.remove(k)
                break
        else:
            return None, (
                "the faces' surfaces do not share whole boundaries with one parameterisation"
            )
    return cur, ""


__all__ = ["join_faces_surface", "join_surfaces"]
