"""The replay of a feature history: every operation against volumes known in advance."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
from OCC.Core.TopoDS import TopoDS_Shell, TopoDS_Solid

from reshape.ir.history import FeatureHistory, HistoryFeature, Segment, Sketch, SketchPlane
from reshape.kernel import history_build
from reshape.kernel.booleans import boolean
from reshape.kernel.history_build import ReplayError, replay
from reshape.kernel.queries import volume

UP = (0.0, 0.0, 1.0)


def plane(z=0.0, normal=UP):
    return SketchPlane((0.0, 0.0, z), normal, (1.0, 0.0, 0.0))


def rectangle(a, b):
    p = [(-a / 2, -b / 2), (a / 2, -b / 2), (a / 2, b / 2), (-a / 2, b / 2)]
    return tuple(Segment("line", p[i], p[(i + 1) % 4]) for i in range(4))


def extrude(fid, at, loops, direction, distance, **params):
    d = [0.0, 0.0, float(direction)]
    return HistoryFeature(fid, "extrude", {"direction": d, "distance": distance, **params},
                          Sketch(at, loops))  # fmt: skip


def replayed(*features):
    volumes: dict[str, float] = {}
    solid = replay(FeatureHistory(features, "extrude", {}), volumes=volumes)
    return solid, volumes


PLATE = extrude("F1", plane(), (rectangle(100, 80),), 1, 20.0)


@pytest.mark.parametrize("normal", [UP, (0.0, 0.0, -1.0)])
@pytest.mark.parametrize("direction", [1, -1])
def test_an_extrusion_may_run_along_the_normal_or_against_it(normal, direction):
    base = extrude("F1", plane(0.0, normal), (rectangle(100, 80),), direction, 20.0)
    solid, volumes = replayed(base)
    assert volume(solid) == pytest.approx(160000.0, rel=1e-12)
    assert volumes == {"F1": pytest.approx(160000.0, rel=1e-12)}


@pytest.mark.parametrize(
    ("feature", "change", "faces"),
    [
        (extrude("F2", plane(20.0), (rectangle(30, 16),), 1, 15.0, operation="add"), 7200.0, 11),
        # flush with the plate at both ends: those faces are joined
        (extrude("F2", plane(20.0), (rectangle(100, 16),), 1, 15.0, operation="add"), 24000.0, 10),
        (extrude("F2", plane(20.0), (rectangle(30, 16),), -1, 5.0, operation="cut", margin=0.5),
         -2400.0, 11),
        (extrude("F2", plane(20.0), (rectangle(30, 16),), -1, 20.0, operation="cut", margin=0.5,
                 through=True, through_all=True), -9600.0, 10),
        # closed at both ends: no margin that would open it
        (extrude("F2", plane(5.0), (rectangle(30, 16),), 1, 10.0, operation="cut", margin=0.0),
         -4800.0, 12),
    ],
    ids=["boss", "flush boss", "pocket", "through", "cavity"],
)  # fmt: skip
def test_an_extrusion_adds_or_cuts(feature, change, faces):
    solid, volumes = replayed(PLATE, feature)
    assert volume(solid) == pytest.approx(160000.0 + change, rel=1e-12)
    assert volumes["F2"] - volumes["F1"] == pytest.approx(change, rel=1e-9)
    assert len(solid.index.faces) == faces


def test_a_revolve_cuts_a_groove():
    r = [(10.0, 5.0), (60.0, 5.0), (60.0, 15.0), (10.0, 15.0)]
    ring = tuple(Segment("line", r[i], r[(i + 1) % 4]) for i in range(4))
    at = SketchPlane((0.0, 0.0, 0.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0))  # y_dir is the axis
    turn = {"axis_point": [0.0, 0.0, 0.0], "axis_direction": [0.0, 0.0, 1.0], "angle_deg": 360.0}
    disc = extrude("F1", plane(), ((Segment("circle", center=(0.0, 0.0), radius=50.0),),), 1, 20.0)
    groove = HistoryFeature("F2", "revolve", {**turn, "operation": "cut"}, Sketch(at, (ring,)))
    solid, _ = replayed(disc, groove)
    want = math.pi * (50.0**2 * 20.0 - (50.0**2 - 10.0**2) * 10.0)
    assert volume(solid) == pytest.approx(want, rel=1e-6)


def half(sign):
    """Half of a closed profile of two cubics: a parabola of height 10 over 40."""
    a, b = (-20.0 * sign, 0.0), (20.0 * sign, 0.0)
    third = [(-20.0 * sign / 3, 40.0 * sign / 3), (20.0 * sign / 3, 40.0 * sign / 3)]
    return Segment("spline", a, b, degree=3, poles=(a, *third, b), knots=(0.0, 1.0),
                   multiplicities=(4, 4), deviation_mm=0.0)  # fmt: skip


def test_a_profile_of_splines():
    history = FeatureHistory(
        (extrude("F1", plane(), ((half(1), half(-1)),), 1, 30.0),), "extrude", {}
    )
    assert volume(replay(history)) == pytest.approx(2 * (2 / 3 * 40 * 10) * 30, rel=1e-9)
    again = FeatureHistory.from_json(history.to_json())
    assert again.features[0].sketch == history.features[0].sketch
    assert history.to_dict()["version"] == 2


def test_an_earlier_history_is_still_read():
    old = FeatureHistory((PLATE,), "extrude", {}).to_dict() | {"version": 1}
    assert volume(replay(FeatureHistory.from_dict(old))) == pytest.approx(160000.0, rel=1e-12)


@pytest.mark.parametrize(
    ("features", "reason"),
    [
        ((extrude("F1", plane(), (rectangle(1, 1),), 1, 1.0, operation="cut"),), "no base body"),
        ((PLATE, extrude("F2", plane(20.0), (rectangle(9, 9),), 1, 5.0, operation="weld")),
         "unknown operation"),
        ((PLATE, extrude("F2", plane(40.0), (rectangle(9, 9),), 1, 5.0, operation="add")),
         "2 solids"),
    ],
)  # fmt: skip
def test_what_cannot_be_replayed_names_its_feature(features, reason):
    with pytest.raises(ReplayError, match=reason) as told:
        replayed(*features)
    assert told.value.feature == features[-1].id


@pytest.mark.parametrize(("open_", "used"), [(True, False), (False, True)])
def test_joined_faces_are_used_only_if_the_shape_is_valid(open_, used, monkeypatch):
    """Joining has given a solid whose edges had no curve on a cylinder; the program that asked for
    their normals was ended by the kernel. Here a box without its lid stands for it."""
    solid, _ = replayed(PLATE)

    class Joined:
        def __init__(self, *_):
            pass

        def Build(self):
            self.made = BRep_Builder(), TopoDS_Shell(), TopoDS_Solid()

        def Shape(self):
            builder, shell, out = self.made
            builder.MakeShell(shell)
            for face in history_build._parts(solid.shape, TopAbs_FACE)[1 if open_ else 0 :]:
                builder.Add(shell, face)
            builder.MakeSolid(out)
            builder.Add(out, shell)
            return out

    monkeypatch.setattr(history_build, "ShapeUpgrade_UnifySameDomain", Joined)
    got = history_build._merged(solid.shape)
    assert got.IsSame(solid.shape) is not used


def test_joining_faces_leaves_what_it_was_given_alone():
    """It writes curves on to edges. A shaft whose pieces had been joined, and that has these edges
    too, had 0.8 % less volume than before, and nothing was found in it any more."""
    block = (rectangle(50, 80),)
    halves = [extrude("F1", plane(), block, 1, 20.0),
              extrude("F2", plane(20.0), block, 1, 5.0, operation="add")]  # fmt: skip
    given = replayed(halves[0])[0].shape
    second = replace(halves[1], params=halves[1].params | {"operation": "new"})
    other = replayed(second)[0].shape
    both = boolean(BRepAlgoAPI_Fuse, given, other)
    joined = history_build._merged(both)
    count = [len(history_build._parts(s, TopAbs_FACE)) for s in (both, joined)]
    assert count == [10, 6]
    theirs, ours = (history_build._parts(s, TopAbs_EDGE) for s in (both, joined))
    assert not any(a.IsPartner(b) for a in theirs for b in ours)


def test_a_cut_that_silently_did_nothing_is_made_again():
    """The slot of a woodruff key in a taper, its profile as wide as the material: the ends of the
    arc lie on the cone but for a hair. OpenCascade gave the shaft back as it was."""
    foot, tip = (20, 40), (12.000000000000103, 90)
    corners = [(0, 110), (0, 0), (20, 0), foot, (17, 40), tip, (8, 90), (8, 110)]
    ends = [*corners[1:], corners[0]]
    outline = tuple(Segment("line", a, b) for a, b in zip(corners, ends, strict=True))
    axis = SketchPlane((0.0, 0.0, 0.0), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0))
    turn = {"axis_point": [0, 0, 0], "axis_direction": [0, 0, 1], "angle_deg": 360.0}
    shaft = HistoryFeature("F1", "revolve", turn, Sketch(axis, (outline,)))
    a, m, b = (15.572889245854938, -54.27110754145082), (7.05459090769015, -63.905459090768716), \
              (13.496417684838217, -75.0358231516185)
    across = SketchPlane((0.0, -2.500000100000035, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0))
    size = {"direction": [0.0, 1.0, 0.0], "distance": 5.00000020000007}
    how = {"operation": "cut", "margin": 0.0, "through": False, "through_all": False}
    slot = Sketch(across, ((Segment("arc", a, b, mid=m), Segment("line", b, a)),))
    _, volumes = replayed(shaft, HistoryFeature("F2", "extrude", size | how, slot))
    assert volumes["F1"] - volumes["F2"] == pytest.approx(566.27, abs=0.01)


def test_a_cut_where_nothing_is_leaves_the_body():
    beside = extrude("F2", plane(30.0), (rectangle(30, 16),), 1, 5.0, operation="cut", margin=0.5)
    _, volumes = replayed(PLATE, beside)
    assert volumes["F2"] == pytest.approx(volumes["F1"], rel=1e-12)
