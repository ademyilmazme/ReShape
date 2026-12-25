"""What another CAD system is given, and what its body is measured by (report 40)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeTorus,
)
from OCC.Core.GeomAbs import GeomAbs_Circle
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pln, gp_Pnt
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from reshape.core.errors import InputError
from reshape.kernel import handover, read_step, write_step
from reshape.kernel.facepoints import solid_points
from reshape.kernel.handover import hand_over
from reshape.kernel.queries import BRepDistance, volume
from reshape.kernel.stepfile import writable


@pytest.fixture(scope="module")
def block(tmp_path_factory):
    """A block with a hole, cut by a very large cylinder: one side is a flat arc."""
    box = BRepPrimAPI_MakeBox(gp_Pnt(-20, -15, -10), gp_Pnt(20, 15, 10)).Shape()
    hole = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, -12), gp_Dir(0, 0, 1)), 5.0, 24.0).Shape()
    far = gp_Ax2(gp_Pnt(0, 5010.0, -12), gp_Dir(0, 0, 1))
    large = BRepPrimAPI_MakeCylinder(far, 5000.0, 24.0).Shape()
    shape = BRepAlgoAPI_Cut(BRepAlgoAPI_Cut(box, hole).Shape(), large).Shape()
    folder = tmp_path_factory.mktemp("handover")
    write_step(writable(shape), folder / "in.step")
    return folder / "in.step"


def _rows(path):
    return np.loadtxt(path).reshape(-1, 3)


def test_it_holds_the_solid_its_numbers_and_its_points(block, tmp_path):
    h = hand_over(block, tmp_path)
    ref = h.reference
    assert [form for form, _ in h.files] == ["solid", "halved"]
    assert (ref["solids"], ref["faces"], ref["edges"]) == (1, 7, 15)
    assert np.allclose((ref["low"], ref["high"]), [[-20, -15, -10], [20, 10.04, 10]], atol=0.01)
    assert ref["volume_error"] <= 1e-6 * ref["volume"]
    distance = BRepDistance(h.solid)
    for key in ("points", "edge_points"):
        rows = _rows(tmp_path / ref[key])
        assert len(rows) > 100
        assert distance.distance(rows).distance.max() < 1e-6
    assert ref["faces_without_points"] == 0
    for _, name in h.files:
        again = read_step(tmp_path / name).handle
        assert volume(again) == pytest.approx(ref["volume"], rel=1e-7)


def _radii(shape):
    out, walk = set(), TopExp_Explorer(shape, TopAbs_EDGE)
    while walk.More():
        curve = BRepAdaptor_Curve(topods.Edge(walk.Current()))
        if curve.GetType() == GeomAbs_Circle:
            out.add(round(curve.Circle().Radius(), 6))
        walk.Next()
    return out


@pytest.mark.parametrize(("limit", "radii"), [(1e9, {5.0, 5000.0}), (1000.0, {5.0})])
def test_circles_the_other_system_does_not_know_are_not_in_the_files(
    block, tmp_path, limit, radii
):
    h = hand_over(block, tmp_path, max_radius_mm=limit)
    for _, name in h.files:
        again = read_step(tmp_path / name).handle
        assert _radii(again.shape) == radii
        assert volume(again) == pytest.approx(h.reference["volume"], rel=1e-7)


def test_the_way_back_says_how_far_and_where(block, tmp_path):
    h = hand_over(block, tmp_path)
    rows = _rows(tmp_path / "points.txt")
    assert h.off(rows, 0.01)["over_limit"] == 0
    rows[7] = [60.0, 0.0, 0.0]
    off = h.off(rows, 0.01)
    assert off["over_limit"] == 1
    assert off["max_mm"] == pytest.approx(40.0, abs=1e-6)
    assert off["at"] == [60.0, 0.0, 0.0]
    assert h.off([], 0.01) == {"n": 0}


def test_a_file_without_a_solid_is_refused(tmp_path):
    face = BRepBuilderAPI_MakeFace(gp_Pln(), 0, 10, 0, 10).Shape()
    write_step(face, tmp_path / "face.step")
    with pytest.raises(InputError):
        hand_over(tmp_path / "face.step", tmp_path)


def test_the_folder_is_made(block, tmp_path):
    h = hand_over(block, tmp_path / "new" / "one")
    assert (tmp_path / "new" / "one" / h.files[0][1]).is_file()


@pytest.mark.parametrize("name", ["solid.step", "halved.step"])
def test_the_input_is_not_written_over(block, tmp_path, name):
    """``halved.step`` had replaced the user's file of that name."""
    mine = tmp_path / name
    mine.write_bytes(block.read_bytes())
    with pytest.raises(InputError, match="written over"):
        hand_over(mine, tmp_path / ".." / tmp_path.name)
    assert mine.read_bytes() == block.read_bytes()
    assert [p.name for p in tmp_path.iterdir()] == [name]


def test_a_solid_with_a_torus_has_one_form_more(tmp_path):
    write_step(BRepPrimAPI_MakeTorus(20.0, 4.0).Shape(), tmp_path / "ring.step")
    h = hand_over(tmp_path / "ring.step", tmp_path)
    assert [form for form, _ in h.files] == ["solid", "turned", "halved"]
    for _, name in h.files:
        again = read_step(tmp_path / name).handle
        # the kernel integrates one full turn of a circle to 2.4e-7
        assert volume(again) == pytest.approx(h.reference["volume"], rel=1e-6)
        assert BRepDistance(h.solid).distance(solid_points(again, 300).all).distance.max() < 1e-5


def test_a_solid_that_has_no_better_form_is_handed_over_as_it_came(block, tmp_path, monkeypatch):
    def fails(*args):
        raise TypeError("wrong number of arguments")

    for name in ("within_radius", "turned", "halved"):
        monkeypatch.setattr(handover, name, fails)
    h = hand_over(block, tmp_path)
    assert h.files == (("solid", "solid.step"),)
    assert (tmp_path / "solid.step").read_bytes() == block.read_bytes()


def test_a_wrong_integral_is_vague_and_not_a_reference(block, tmp_path, monkeypatch):
    right = hand_over(block, tmp_path).reference["volume"]
    monkeypatch.setattr(handover, "volume", lambda solid, eps: 0.7 * right)
    reference = hand_over(block, tmp_path).reference
    assert reference["volume_error"] == pytest.approx(0.3 * right, rel=0.02)
    assert reference["area_error"] < 1e-6 * reference["area"]


def test_triangles_that_do_not_close_are_no_second_opinion(block, tmp_path, monkeypatch):
    def torn(solid, flat, angle):
        mesh = handover_tessellate(solid, flat, angle)
        return dataclasses.replace(mesh, triangles=mesh.triangles[: len(mesh.triangles) // 2])

    handover_tessellate = handover.tessellate
    monkeypatch.setattr(handover, "tessellate", torn)
    reference = hand_over(block, tmp_path).reference
    assert reference["volume_error"] <= 1e-6 * reference["volume"]
