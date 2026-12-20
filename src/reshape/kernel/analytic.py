"""Analytic faces in the kernel: read the frame of a reference face, build ``Geom_*`` surfaces,
re-derive pcurves (VS3).

Promoted from ``research/prototypes/morphing/analytic.read_primitive``,
``brep_update/primitives.to_geom`` and the pcurve logic of ``brep_update/update.py``
(``_analytic_pcurves``, ``_degenerate_pcurve``, ``fit_pcurve``), reviewed. What is kept:

- a periodic coordinate is unwrapped along the edge and put on the branch of the **reference**
  (converted, in-box) pcurve at its start, with a bound on the drift at the end;
- the second pcurve of a seam is the first shifted by the reference offset between the two;
- pcurves of degenerate edges (sphere poles, cone apex) are straight segments between the
  corner values of the neighbouring new pcurves, with the pole coordinate exact;
- a pcurve is interpolated through a subset of the samples (every 4th, 2nd, then every one) and
  accepted as soon as its evaluation on the surface agrees with the 3D samples within the fit
  tolerance (``densify where needed``).

Changes: failures raise ``AnalyticFaceError`` carrying the 0-based face index (the prototype
parsed the face out of the message text); the kernel frame of a cone is normalised
(``R >= 0``) in one place (``AnalyticFace.kernel_frame``).
"""

from __future__ import annotations

import numpy as np
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.Geom import (
    Geom_ConicalSurface,
    Geom_CylindricalSurface,
    Geom_Plane,
    Geom_SphericalSurface,
    Geom_ToroidalSurface,
)
from OCC.Core.Geom2d import Geom2d_Curve
from OCC.Core.Geom2dAPI import Geom2dAPI_Interpolate
from OCC.Core.GeomAbs import (
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)
from OCC.Core.GeomAdaptor import GeomAdaptor_Surface
from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pnt, gp_Pnt2d, gp_Vec2d
from OCC.Core.TColgp import TColgp_HArray1OfPnt2d
from OCC.Core.TColStd import TColStd_HArray1OfReal

from ..geometry.primitives import PERIODIC_U, PERIODIC_V, TWO_PI, AnalyticFace, eval_primitive
from .guard import occ_guard

_KINDS = {
    GeomAbs_Plane: "plane",
    GeomAbs_Cylinder: "cylinder",
    GeomAbs_Cone: "cone",
    GeomAbs_Sphere: "sphere",
    GeomAbs_Torus: "torus",
}


class AnalyticFaceError(Exception):
    """A kept analytic face could not be given consistent pcurves; the plan must revert it."""

    def __init__(self, face: int, message: str) -> None:
        super().__init__(f"face {face + 1}: {message}")
        self.face = face


def _vec(d) -> np.ndarray:
    return np.array([d.X(), d.Y(), d.Z()], dtype=np.float64)


def read_primitive(face) -> tuple[str, dict] | None:
    """Kind and OCC-style frame parameters of an analytic face (``None`` if it is not one)."""
    with occ_guard("read_primitive"):
        return _primitive(BRepAdaptor_Surface(face, True))


ELEMENTARY = {"Geom_Plane": "plane", "Geom_CylindricalSurface": "cylinder",
              "Geom_SphericalSurface": "sphere", "Geom_ToroidalSurface": "torus",
              "Geom_ConicalSurface": "cone"}  # fmt: skip


def surface_primitive(surface) -> tuple[str, dict] | None:
    """Kind and frame parameters of an untrimmed elementary ``Geom_*`` surface (not of a
    trimmed or offset wrapper), else ``None``."""
    if surface is None or surface.DynamicType().Name() not in ELEMENTARY:
        return None
    with occ_guard("surface_primitive"):
        return _primitive(GeomAdaptor_Surface(surface))


def _primitive(ad) -> tuple[str, dict] | None:
    kind = _KINDS.get(ad.GetType())
    if kind is None:
        return None
    obj = {"plane": ad.Plane, "cylinder": ad.Cylinder, "cone": ad.Cone,
           "sphere": ad.Sphere, "torus": ad.Torus}[kind]()  # fmt: skip
    pos = obj.Position()
    prm = {"O": _vec(pos.Location()), "z": _vec(pos.Direction()), "x": _vec(pos.XDirection())}
    if kind in ("cylinder", "sphere"):
        prm["R"] = obj.Radius()
    elif kind == "cone":
        prm["R"], prm["alpha"] = obj.RefRadius(), obj.SemiAngle()
    elif kind == "torus":
        prm["R"], prm["r"] = obj.MajorRadius(), obj.MinorRadius()
    return kind, prm


def to_geom(af: AnalyticFace):
    """``Geom_*`` surface of the kernel frame of ``af``."""
    prm = af.kernel_frame()
    with occ_guard("analytic_surface"):
        ax = gp_Ax3(gp_Pnt(*map(float, prm["O"])), gp_Dir(*map(float, prm["z"])),
                    gp_Dir(*map(float, prm["x"])))  # fmt: skip
        if af.kind == "plane":
            return Geom_Plane(ax)
        if af.kind == "cylinder":
            return Geom_CylindricalSurface(ax, float(prm["R"]))
        if af.kind == "cone":
            return Geom_ConicalSurface(ax, float(prm["alpha"]), float(prm["R"]))
        if af.kind == "sphere":
            return Geom_SphericalSurface(ax, float(prm["R"]))
        return Geom_ToroidalSurface(ax, float(prm["R"]), float(prm["r"]))


def _interp_pcurve(T: np.ndarray, uv: np.ndarray, step: int):
    idx = np.arange(0, len(T), step)
    if idx[-1] != len(T) - 1:
        idx = np.r_[idx, len(T) - 1]
    pts = TColgp_HArray1OfPnt2d(1, len(idx))
    prm = TColStd_HArray1OfReal(1, len(idx))
    for k, j in enumerate(idx):
        pts.SetValue(k + 1, gp_Pnt2d(float(uv[j, 0]), float(uv[j, 1])))
        prm.SetValue(k + 1, float(T[j]))
    it = Geom2dAPI_Interpolate(pts, prm, False, 1e-12)
    it.Perform()
    if not it.IsDone():
        raise RuntimeError("2D interpolation failed")
    return it.Curve()


def fit_pcurve(af: AnalyticFace, T: np.ndarray, uv: np.ndarray, tol_fit: float):
    """2D B-spline through ``uv`` at ``T``, densest subset only if needed; the deviation is the
    3D distance between the surface at the fitted pcurve and at the samples."""
    frame = af.kernel_frame()
    ref = eval_primitive(af.kind, frame, uv[:, 0], uv[:, 1])
    best = None
    for step in (4, 2, 1):
        try:
            pc = _interp_pcurve(T, uv, step)
        except Exception:  # noqa: BLE001 - close points etc.; try a denser subset
            continue
        uvf = np.array([pc.Value(float(t)).Coord() for t in T])
        dev = float(np.linalg.norm(eval_primitive(af.kind, frame, uvf[:, 0], uvf[:, 1]) - ref,
                                   axis=1).max())  # fmt: skip
        best = (pc, dev)
        if dev <= tol_fit:
            break
    if best is None:
        raise RuntimeError("no interpolating pcurve could be built")
    return best


def _fill_nan(a: np.ndarray) -> np.ndarray:
    a = a.copy()
    bad = np.isnan(a)
    if bad.all():
        raise RuntimeError("coordinate undefined along the whole edge")
    if bad.any():
        good = np.flatnonzero(~bad)
        a[bad] = np.interp(np.flatnonzero(bad), good, a[good])
    return a


def derive_pcurves(
    face: int,
    af: AnalyticFace,
    T: np.ndarray,
    curve_pts: np.ndarray,
    old_uv: list[np.ndarray],
    old_pcs: list,
    tol_fit: float,
) -> tuple[list, list[np.ndarray]]:
    """New pcurve(s) of an edge on a kept analytic face: closed-form (u, v) of the final 3D edge
    samples, periodic branch anchored on the old (in-box) pcurve, seam partner shifted by the
    old offset. Returns the pcurves and their (u, v) samples."""
    uv = af.uv_of(curve_pts)
    try:
        if np.isnan(uv[:, 0]).any():
            uv[:, 0] = _fill_nan(uv[:, 0])
        a0, a1 = old_uv[0][0], old_uv[0][-1]
        for c, per in ((0, PERIODIC_U[af.kind]), (1, PERIODIC_V[af.kind])):
            if per:
                arr = np.unwrap(uv[:, c])
                arr += TWO_PI * np.round((a0[c] - arr[0]) / TWO_PI)
                uv[:, c] = arr
                if abs(arr[-1] - a1[c]) > 3.0:  # slid by more than 3 rad: branch not trusted
                    raise RuntimeError("parameter branch mismatch at the end of the edge")
        pc, _dev = fit_pcurve(af, T, uv, tol_fit)
    except RuntimeError as exc:
        raise AnalyticFaceError(face, str(exc)) from exc
    pcs, uvs = [pc], [uv]
    if len(old_pcs) == 2:
        d = old_uv[1][0] - old_uv[0][0]
        pc2 = Geom2d_Curve.DownCast(pc.Copy())
        pc2.Translate(gp_Vec2d(float(d[0]), float(d[1])))
        pcs.append(pc2)
        uvs.append(uv + d)
    return pcs, uvs


def degenerate_pcurves(
    face: int,
    af: AnalyticFace,
    a: float,
    b: float,
    old_uv_ends: list[np.ndarray],
    corners: list[tuple[np.ndarray, np.ndarray]],
) -> list:
    """Pcurves of a degenerate edge (pole / apex) on a kept face: a segment whose ends are the
    new corner values of the neighbouring pcurves, the pole coordinate exact."""
    frame = af.kernel_frame()
    pcs = []
    for ends_ref in old_uv_ends:  # one (2, 2) array (start, end) per old pcurve
        ends = []
        for p_ref in ends_ref:
            if not corners:
                raise AnalyticFaceError(face, "degenerate edge without neighbouring pcurves")
            dist = [np.abs(c[0] - p_ref).max() for c in corners]
            j = int(np.argmin(dist))
            if dist[j] > 1e-6 * max(1.0, float(np.abs(p_ref).max())):
                raise AnalyticFaceError(face, "degenerate edge end matches no neighbouring pcurve")
            p_new = corners[j][1].copy()
            if af.kind == "sphere":
                p_new[1] = p_ref[1]
            elif af.kind == "cone":
                p_new[1] = -frame["R"] / np.sin(frame["alpha"])
            ends.append(p_new)
        T = np.array([a, 0.5 * (a + b), b])
        uv = np.array([ends[0], 0.5 * (ends[0] + ends[1]), ends[1]])
        try:
            pcs.append(_interp_pcurve(T, uv, 1))
        except RuntimeError as exc:
            raise AnalyticFaceError(face, str(exc)) from exc
    return pcs


__all__ = [
    "AnalyticFaceError",
    "degenerate_pcurves",
    "derive_pcurves",
    "fit_pcurve",
    "read_primitive",
    "to_geom",
]
