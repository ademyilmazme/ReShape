"""A STEP file says what the solid is (report 40): left-handed surfaces of closed faces and the
direction in which the file's faces use their edges."""

from __future__ import annotations

import math
import re

import pytest
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.GeomAbs import GeomAbs_Torus
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

import reshape.validation.roundtrip as rt
from reshape.kernel import ShapeHandle, read_step, write_step
from reshape.kernel.queries import area, volume
from reshape.kernel.stepfile import edge_faults, edge_faults_of, left_handed, writable
from reshape.validation.roundtrip import check_step_roundtrip


def _all(shape, kind):
    out, ex = [], TopExp_Explorer(shape, kind)
    while ex.More():
        if not any(ex.Current().IsSame(o) for o in out):
            out.append(ex.Current())
        ex.Next()
    return out


def _pulley():
    """A cylinder with both rims rounded: the fillets' tori are closed faces with a seam, and the
    kernel builds one of them in a left-handed frame."""
    body = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(3, 4, 5), gp_Dir(0, 1, 0)), 15.0, 20.0).Shape()
    mk = BRepFilletAPI_MakeFillet(body)
    for e in _all(body, TopAbs_EDGE):
        if len([f for f in _all(body, TopAbs_FACE) if any(
                e.IsSame(x) for x in _all(f, TopAbs_EDGE))]) == 2:  # fmt: skip
            mk.Add(3.0, topods.Edge(e))
    mk.Build()
    return mk.Shape()


def _tori(shape):
    faces = _all(shape, TopAbs_FACE)
    return [f for f in faces if BRepAdaptor_Surface(topods.Face(f)).GetType() == GeomAbs_Torus]


def _mass(shape):
    return volume(shape), area(shape)


def _torus(face):
    """Centre, axis (either way) and radii."""
    t = BRepAdaptor_Surface(topods.Face(face)).Torus()
    c, d = t.Location(), t.Axis().Direction()
    s = 1.0 if d.Y() > 0 else -1.0
    return c.X(), c.Y(), c.Z(), s * d.X(), s * d.Y(), s * d.Z(), t.MajorRadius(), t.MinorRadius()


#: a cylinder of radius 15 and height 20 whose rims are rounded with radius 3
VOLUME = math.pi * (225 * 14 + 2 * (450 + 54 * math.pi))


def test_left_handed_closed_faces_are_written_as_they_are(tmp_path):
    solid = _pulley()
    tori = _tori(solid)
    assert len(tori) == 2
    assert any(left_handed(f) for f in tori), "the case this test is about"
    fit = writable(solid)
    assert not any(left_handed(f) for f in _all(fit, TopAbs_FACE))
    assert BRepCheck_Analyzer(fit).IsValid()
    assert edge_faults_of(solid) == edge_faults_of(fit) == 0
    assert [_torus(f) for f in _tori(fit)] == [_torus(f) for f in tori]
    assert _mass(solid) == pytest.approx((VOLUME, area(solid)), rel=1e-6)
    assert _mass(fit) == pytest.approx(_mass(solid), rel=1e-6)  # the kernel's integral: 5e-8 off
    path = tmp_path / "pulley.step"
    write_step(solid, path)
    assert edge_faults(path) == 0
    assert "CLOSED_SHELL" in path.read_text(encoding="latin-1")
    assert _mass(read_step(path).handle.shape) == pytest.approx(_mass(solid), rel=1e-6)
    assert check_step_roundtrip(ShapeHandle.from_shape(solid, "t"), tmp_path / "r.step").passed


def test_a_sound_shape_is_left_alone():
    box = BRepPrimAPI_MakeBox(10.0, 20.0, 30.0).Shape()
    assert writable(box).IsEqual(box)


def test_mirrored_part(tmp_path):
    # a mirror turns every frame of the part into a left-handed one
    t = gp_Trsf()
    t.SetMirror(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(1, 0, 0)))
    solid = BRepBuilderAPI_Transform(_pulley(), t, True).Shape()
    path = tmp_path / "mirrored.step"
    write_step(solid, path)
    assert edge_faults(path) == 0
    assert _mass(read_step(path).handle.shape) == pytest.approx(_mass(solid), rel=1e-6)


def test_the_file_itself_is_checked(tmp_path, monkeypatch):
    # the text with one boundary turned round: the kernel's reader repairs it, the check sees it
    solid = _pulley()
    path = tmp_path / "pulley.step"

    def turned(shape, p):
        info = write_step(shape, p)
        text = p.read_text(encoding="latin-1")
        face = re.search(r"TOROIDAL_SURFACE", text).start()
        at = max(m.start() for m in re.finditer(r"FACE_BOUND\('',#\d+,\.[TF]\.\)", text[:face]))
        flag = text.index(",.", at) + 2
        text = text[:flag] + ("F" if text[flag] == "T" else "T") + text[flag + 1 :]
        p.write_text(text, encoding="latin-1")
        return info

    monkeypatch.setattr(rt, "write_step", turned)
    report = check_step_roundtrip(ShapeHandle.from_shape(solid, "t"), path)
    assert edge_faults(path) == 2
    assert not report.passed
    assert "not used once in each direction" in "; ".join(report.reasons)
