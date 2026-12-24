"""The area of a face where one of the kernel's integrals is wrong (report 39)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.GeomAPI import GeomAPI_Interpolate
from OCC.Core.gp import gp_Pnt
from OCC.Core.TColgp import TColgp_HArray1OfPnt
from OCC.Core.TopoDS import TopoDS_Face, topods

from reshape.kernel.buildface import AREA_REL, encloses, is_region_face, same_area
from reshape.kernel.facearea import ADAPTIVE, face_area, integral


def _end(a: float, b: float, start: float = 0.25, n: int = 320):
    """The flat elliptic end of a cylinder (half axes ``a``, ``b``), its rim one closed spline of
    ``n`` spans that starts ``start`` of a turn from the long axis; and the area inside its
    points."""
    t = 2.0 * np.pi * (np.arange(n) / n + start)
    arr = TColgp_HArray1OfPnt(1, n)
    for i, (x, y) in enumerate(zip(a * np.cos(t), b * np.sin(t), strict=True)):
        arr.SetValue(i + 1, gp_Pnt(float(x), float(y), 0.0))
    it = GeomAPI_Interpolate(arr, True, 1e-9)
    it.Perform()
    wire = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(it.Curve()).Edge()).Wire()
    area = 0.5 * n * a * b * np.sin(2.0 * np.pi / n)
    return BRepBuilderAPI_MakeFace(wire, True).Face(), float(area)


def test_the_kernels_fixed_rule_refuses_a_thin_end_that_is_right():
    face, area = _end(6.0, 0.2)
    assert abs(integral(face) / area - 1.0) > AREA_REL  # 3.39 instead of 3.77 mm^2
    assert integral(face, ADAPTIVE) == pytest.approx(area, rel=1e-3)
    assert face_area(face) == pytest.approx(area, rel=5e-3)
    assert is_region_face(face, area)
    assert not is_region_face(face, 1.3 * area)
    assert encloses(face)


@pytest.mark.parametrize(("a", "b"), [(6.0, 0.2), (10.0, 0.9), (20.0, 0.1), (15.0, 6.0)])
@pytest.mark.parametrize("start", [0.0, 0.25])
def test_the_area_of_elliptic_ends(a, b, start):
    face, area = _end(a, b, start)
    assert face_area(face) == pytest.approx(area, rel=1e-2)
    assert is_region_face(face, area)


def test_the_two_integrals_are_both_asked(monkeypatch):
    """The fixed rule was tens of percent off on such a face, the adaptive one 0 on another:
    where they disagree the area is that of the module's own integral, and the face is the region
    when one of them says so."""
    from reshape.kernel import buildface, facearea

    face, area = _end(15.0, 3.0)
    for wrong in (None, ADAPTIVE):
        def lie(f, eps=None, wrong=wrong):
            return (0.0 if wrong == ADAPTIVE else 2.5 * area) if eps == wrong else integral(f, eps)

        monkeypatch.setattr(facearea, "integral", lie)
        monkeypatch.setattr(buildface, "integral", lie)
        assert facearea.face_area(face) == pytest.approx(area, rel=5e-3)
        assert buildface.is_region_face(face, area)
        assert buildface.encloses(face)
        assert buildface.same_area([face], [face]) is None


def test_the_sign_tells_the_side_of_the_wires():
    face, area = _end(15.0, 3.0)
    assert integral(face) == pytest.approx(area, rel=1e-2)
    wire = next(iter(_wires(face)))
    other = BRepBuilderAPI_MakeFace(_plane(face), topods.Wire(wire.Reversed()), True).Face()
    if integral(other) > 0:  # (the kernel may have turned the wire round itself)
        assert encloses(other)
    else:
        assert not encloses(other)


def _wires(face):
    from OCC.Core.TopAbs import TopAbs_WIRE
    from OCC.Core.TopExp import TopExp_Explorer

    ex = TopExp_Explorer(face, TopAbs_WIRE)
    while ex.More():
        yield topods.Wire(ex.Current())
        ex.Next()


def _plane(face):
    from OCC.Core.BRep import BRep_Tool

    return BRep_Tool.Surface(face)


def test_a_face_that_cannot_be_measured_is_no_region():
    assert math.isnan(integral(TopoDS_Face()))
    assert face_area(TopoDS_Face()) == math.inf
    assert not encloses(TopoDS_Face())
    assert not is_region_face(TopoDS_Face(), 1.0)


def test_the_faces_before_and_after_are_compared_in_all():
    a, _ = _end(15.0, 3.0)
    b, _ = _end(10.0, 2.0)
    assert same_area([a, b], [b, a]) is None
    want, got = same_area([a, b], [a])
    assert got < want
