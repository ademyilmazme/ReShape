"""The Bezier patches of surfaces that a curve sweeps are exact, and so are their parameters
(``kernel.sweeps``, report 39). Before, the kernel's conversion was measured, and faces of such
surfaces had no boxes beside their edges."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.Geom import (
    Geom_BezierCurve,
    Geom_BSplineCurve,
    Geom_Circle,
    Geom_CylindricalSurface,
    Geom_Ellipse,
    Geom_Hyperbola,
    Geom_Line,
    Geom_Parabola,
    Geom_RectangularTrimmedSurface,
    Geom_SurfaceOfLinearExtrusion,
    Geom_SurfaceOfRevolution,
    Geom_TrimmedCurve,
)
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Ax3, gp_Dir, gp_Pnt
from OCC.Core.TColgp import TColgp_Array1OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

from reshape.core.errors import KernelError
from reshape.kernel import ShapeHandle, bezier
from reshape.kernel.bezier import ARC_ERROR, face_patches

TURN = 2.0 * math.pi
PLACE = gp_Ax2(gp_Pnt(12.0, 1.0, 2.0), gp_Dir(0.2, 1.0, 0.1), gp_Dir(1.0, 0.0, 0.3))
RNG = np.random.default_rng(3)


def _points(P) -> TColgp_Array1OfPnt:
    out = TColgp_Array1OfPnt(1, len(P))
    for i, p in enumerate(P, start=1):
        out.SetValue(i, gp_Pnt(*map(float, p)))
    return out


def _spline(P, weights, knots, often, periodic: bool = False) -> Geom_BSplineCurve:
    W, K = TColStd_Array1OfReal(1, len(P)), TColStd_Array1OfReal(1, len(knots))
    M = TColStd_Array1OfInteger(1, len(knots))
    for i, w in enumerate(weights, start=1):
        W.SetValue(i, float(w))
    for i, (k, m) in enumerate(zip(knots, often, strict=True), start=1):
        K.SetValue(i, float(k))
        M.SetValue(i, m)
    return Geom_BSplineCurve(_points(P), W, K, M, 3, periodic)


def _wave() -> np.ndarray:
    return np.c_[np.linspace(8, 14, 7), np.sin(np.arange(7.0)), np.linspace(-3, 6, 7)]


def _ring() -> np.ndarray:
    a = TURN * np.arange(7) / 7
    return np.c_[14 + 3 * np.cos(a), 0 * a, 3 * np.sin(a)]


EVEN = np.arange(8) / 7
PROFILES = {
    "line": (Geom_Line(gp_Pnt(9, 0, 0), gp_Dir(0.3, 0.1, 1)), -2.0, 7.0),
    "arc": (Geom_Circle(PLACE, 3.0), -1.0, 4.0),
    "circle": (Geom_Circle(PLACE, 3.0), 0.0, TURN),
    "trimmed arc": (Geom_TrimmedCurve(Geom_Circle(PLACE, 3.0), 0.3, 2.0), 0.5, 1.9),
    "ellipse": (Geom_Ellipse(PLACE, 4.0, 1.5), 0.4, 5.0),
    "parabola": (Geom_Parabola(PLACE, 1.0), -1.0, 2.0),
    "Bezier": (Geom_BezierCurve(_points(_wave()[:5])), 0.2, 0.9),
    "spline": (_spline(_wave(), np.ones(7), [0, 1, 2, 5], [4, 1, 2, 4]), 0.3, 4.4),
    "rational": (_spline(_wave(), 1 + 0.4 * EVEN[:7], [0, 1, 2, 5], [4, 1, 2, 4]), 0.0, 5.0),
    "ring": (_spline(_ring(), 1 + 0.2 * EVEN[:7], EVEN, [1] * 8, True), 3e-14, 1.0),
    "part of a ring": (_spline(_ring(), np.ones(7), EVEN, [1] * 8, True), 0.8, 1.7),
}


def _face(name: str, way: str, first: float, last: float) -> ShapeHandle:
    c, a, b = PROFILES[name]
    if way == "turned":
        axis = gp_Ax1(gp_Pnt(1, 2, 0), gp_Dir(0.1, -0.05, 1.0))
        s, r = Geom_SurfaceOfRevolution(c, axis), (first, last, a, b)
    else:
        s, r = Geom_SurfaceOfLinearExtrusion(c, gp_Dir(0.1, 1.0, 0.2)), (a, b, first, last)
    return ShapeHandle.from_shape(BRepBuilderAPI_MakeFace(s, *r, 1e-7).Face(), "face")


def _bernstein(n: int, t: float) -> np.ndarray:
    return np.array([math.comb(n, i) * t**i * (1 - t) ** (n - i) for i in range(n + 1)])


@pytest.mark.parametrize("name", PROFILES)
@pytest.mark.parametrize(
    ("way", "first", "last"),
    [("turned", 0.3, 1.0), ("turned", 0.0, TURN), ("turned", 5.0, 8.0), ("drawn", -2.0, 5.0)],
)
def test_the_patches_are_the_surface_at_its_own_parameters(name, way, first, last):
    h = _face(name, way, first, last)
    fp = face_patches(h, 0)
    surface = bezier.BRep_Tool.Surface(h.index.face(h.index.faces[0]))
    assert (fp.ctrl[..., 3] > 0.0).all()
    assert fp.perr.max() <= ARC_ERROR
    u0, u1, v0, v1 = fp.bounds
    r = fp.rect
    assert np.allclose([r[:, 0].min(), r[:, 1].max(), r[:, 2].min(), r[:, 3].max()],
                       [u0, u1, v0, v1], rtol=0, atol=1e-12)  # fmt: skip
    assert ((r[:, 1] - r[:, 0]) * (r[:, 3] - r[:, 2])).sum() == pytest.approx((u1 - u0) * (v1 - v0))
    n, m = np.array(fp.ctrl.shape[1:3]) - 1
    for k in range(len(r)):
        s, t = RNG.random(2)
        X = np.einsum("i,ijk,j->k", _bernstein(n, s), fp.ctrl[k], _bernstein(m, t))
        at = r[k, 0] + s * (r[k, 1] - r[k, 0]), r[k, 2] + t * (r[k, 3] - r[k, 2])
        u, _, v, _ = fp.native(np.array([[at[0], at[0], at[1], at[1]]]))[0]
        assert np.linalg.norm(X[:3] / X[3] - surface.Value(u, v).Coord()) < 1e-12


@pytest.mark.parametrize("way", ["turned", "drawn"])
def test_a_profile_without_a_known_parameter_has_no_patches(way, monkeypatch):
    monkeypatch.setitem(PROFILES, "hyperbola", (Geom_Hyperbola(PLACE, 2.0, 1.0), -1.0, 1.0))
    with pytest.raises(KernelError, match="without a known exact form"):
        face_patches(_face("hyperbola", way, 0.3, 1.0), 0)


def _spoilt(patches: np.ndarray) -> np.ndarray:
    """A control point off that no corner shows."""
    out = patches.copy()
    out[-1, 1, 0, 2] += 1e-3
    return out


def test_a_wrong_pole_inside_a_patch_is_noticed(monkeypatch):
    real = bezier.swept_patches

    def off(surface, bounds):
        ctrl, *rest = real(surface, bounds)
        return _spoilt(ctrl), *rest

    monkeypatch.setattr(bezier, "swept_patches", off)
    with pytest.raises(KernelError, match="patches off the surface"):
        face_patches(_face("spline", "turned", 0.3, 1.0), 0)


def test_a_wrong_pole_of_a_conversion_is_noticed(monkeypatch):
    real = bezier._bezier

    tube = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(1, 2, 3), gp_Dir(0, 1, 1)), 5.0)
    face = BRepBuilderAPI_MakeFace(tube, 0.0, 1.0, 0.0, 2.0, 1e-7).Face()
    assert len(face_patches(ShapeHandle.from_shape(face, "face"), 0).rect) == 3
    monkeypatch.setattr(bezier, "_bezier", lambda *args: _spoilt(real(*args)))
    with pytest.raises(KernelError, match="patches off the surface"):
        face_patches(ShapeHandle.from_shape(face, "face"), 0)


def test_a_trimmed_surface_is_what_it_trims():
    """A sixth of the faces of the ABC files have one."""
    tube = Geom_CylindricalSurface(gp_Ax3(gp_Pnt(1, 2, 3), gp_Dir(0, 1, 1)), 5.0)
    spline = geomconvert.SurfaceToBSplineSurface(
        Geom_RectangularTrimmedSurface(tube, 0.0, TURN, 0.0, 2.0)
    )
    drawn = Geom_SurfaceOfLinearExtrusion(PROFILES["spline"][0], gp_Dir(0, 1, 0))
    for s, r, error in (
        (spline, (0.4, 1.9, 0.0, 2.0), 0.0),
        (drawn, (0.3, 4.4, 0.0, 2.0), ARC_ERROR),
        (tube, (0.4, 1.9, 0.0, 2.0), ARC_ERROR),
    ):
        plain = BRepBuilderAPI_MakeFace(s, *r, 1e-7).Face()
        trimmed = BRepBuilderAPI_MakeFace(Geom_RectangularTrimmedSurface(s, *r), *r, 1e-7).Face()
        a, b = (face_patches(ShapeHandle.from_shape(f, "face"), 0) for f in (plain, trimmed))
        assert np.array_equal(a.ctrl, b.ctrl)
        assert np.array_equal(a.rect, b.rect)
        assert b.perr.max() == error
