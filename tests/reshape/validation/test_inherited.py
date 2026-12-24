"""Contacts of the reference are told cell by cell (report 37, S4-G)."""

from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCC.Core.Geom import Geom_BezierCurve, Geom_BezierSurface, Geom_RectangularTrimmedSurface
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Dir, gp_Pln, gp_Pnt, gp_Vec
from OCC.Core.TColgp import TColgp_Array1OfPnt, TColgp_Array2OfPnt
from OCC.Core.TopoDS import TopoDS_Compound

from reshape.geometry.bernstein import restricted
from reshape.geometry.primitives import AnalyticFace, eval_primitive
from reshape.kernel import ShapeHandle
from reshape.kernel.analytic import to_geom
from reshape.kernel.bezier import face_patches
from reshape.kernel.selfint import SIGeometry
from reshape.validation.exact import exact_check
from reshape.validation.facesep import face_stage
from reshape.validation.hullsep import HullSeparation
from reshape.validation.hullstage import hull_stage
from reshape.validation.inherited import PAST, refit_net, same_net
from reshape.validation.meeting import value
from reshape.validation.selfint import SIParams
from reshape.validation.selfint_rel import RelativeS4, relative_check

CM = 1e-3
D = 14  # degree of the strips
WIDTH = 0.1


def _bernstein(t):
    return np.array([[math.comb(D, i) * x**i * (1 - x) ** (D - i) for i in range(D + 1)]
                     for x in t])  # fmt: skip


def _poles(xz):
    """Of the curve ``xz(t)`` as a polynomial of degree ``D``."""
    t = 0.5 - 0.5 * np.cos(np.pi * (np.arange(D + 1) + 0.5) / (D + 1))  # Chebyshev's
    return np.linalg.solve(_bernstein(t), np.array([xz(x) for x in t]))


def _strip(xz):
    """The curve ``xz(t)`` swept over ``WIDTH`` in y."""
    P = TColgp_Array2OfPnt(1, D + 1, 1, 2)
    for i, (x, z) in enumerate(_poles(xz)):
        for j in (0, 1):
            P.SetValue(i + 1, j + 1, gp_Pnt(float(x), j * WIDTH, float(z)))
    return BRepBuilderAPI_MakeFace(Geom_BezierSurface(P), 1e-7).Face()


def _shape(*curves):
    c, b = TopoDS_Compound(), BRep_Builder()
    b.MakeCompound(c)
    for x in curves:
        b.Add(c, _strip(x) if callable(x) else x)
    return ShapeHandle.from_shape(c, "strips")


def _flat(t):
    return 2.0 * t, 0.0


def _touching(depth):
    """Above the flat strip, on it at t = 0.2, and ``depth`` lower around t = 0.8."""
    def curve(t):
        z = 4.0 * (t - 0.2) ** 2 - depth * ((t - 0.2) / 0.6) ** 2 * (1 - 25 * (t - 0.8) ** 2)
        return 2.0 * t, z

    return curve


def _pairs(res, base, **kw):
    return _pairs_of(None, res, base, **kw)


def _pairs_of(hs, res, base, **kw):
    rel = SimpleNamespace(cache={"adj": ({}, {})}, base=base, **kw)
    p = SIParams(clear_margin=CM)
    return hull_stage(res, rel, 1.0, [(0, 1)], [], p, lambda: None, {}, hs=hs)


def test_a_contact_of_the_reference_is_set_aside():
    base = _shape(_flat, _touching(0.0))
    out = _pairs(_shape(_flat, _touching(0.0)), base)
    assert not out["open"]
    (rec,) = out["reference_contacts"]
    assert rec["cells"] > 0
    lo, hi = rec["box_mm"]
    assert 0.3 < lo[0] < 0.4 < hi[0] < 0.5


def test_a_new_crossing_of_faces_that_touch_elsewhere_on_the_reference_is_found():
    # one box around everything open also covers the new crossing: excused until 1.4
    base = _shape(_flat, _touching(0.0))
    out = _pairs(_shape(_flat, _touching(1.6)), base)
    assert not out["reference_contacts"]
    assert not out["non_adjacent_cleared"]
    (rec,) = out["open"]
    assert rec["meeting"]["reference_gap_mm"] > 0.1
    assert rec["meeting"]["point"][0] > 0.8


def test_without_correspondence_nothing_is_inherited():
    base = _shape(_flat, _touching(0.0))
    res = _shape(_flat, _touching(0.0))
    planes = [BRepBuilderAPI_MakeFace(gp_Pln(), 0.0, 2.0, 0.0, WIDTH).Face() for _ in range(2)]
    other = _shape(*planes)  # the same place, in other parameters
    for out in (_pairs(res, base, loose=frozenset({1})), _pairs(res, other)):
        assert not out["reference_contacts"]
        (rec,) = out["open"]
        assert "not established" in rec["reference"]


def _past(fp, share):
    """``fp`` when a trimming curve runs ``share`` of the first patch past the surface's end."""
    ctrl, rect = fp.ctrl.copy(), fp.rect.copy()
    first = np.flatnonzero(rect[:, 0] == rect[:, 0].min())
    ends = np.full(len(first), -share), np.ones(len(first))
    ctrl[first] = restricted(ctrl[first], 1, *ends)
    rect[first, 0] -= share * (rect[first, 1] - rect[first, 0])
    return replace(fp, ctrl=ctrl, rect=rect, bounds=(float(rect[:, 0].min()), *fp.bounds[1:]))


class _ReadAgain(HullSeparation):
    """The faces as a STEP reader leaves them: their trimming goes on a little past the end."""

    def patches(self, k):
        return _past(super().patches(k), 0.5 * PAST)


@pytest.mark.parametrize(("depth", "new"), [(0.0, False), (1.6, True)])
def test_a_face_that_goes_on_past_its_surface_is_still_compared(depth, new):
    """SimJEB 473 after the round trip: 0.002 mm past the end, and "correspondence not
    established" for a contact that the reference has as well."""
    base = _shape(_flat, _touching(0.0))
    res = _shape(_flat, _touching(depth))
    out = _pairs_of(_ReadAgain(res), res, base)
    assert bool(out["open"]) is new
    assert bool(out["reference_contacts"]) is not new
    assert "reference" not in (out["open"] or [{}])[0]


def test_only_the_ends_of_a_net_may_differ():
    base = _shape(_flat, _touching(0.0))
    fp = face_patches(base, 0)
    cut = replace(fp, ctrl=np.repeat(fp.ctrl, 2, 0), rect=np.array(
        [[0.0, 0.5, 0.0, 1.0], [0.5, 1.0, 0.0, 1.0]]))  # fmt: skip
    assert same_net(cut, cut) is not None
    assert same_net(cut, _past(cut, 0.5 * PAST)) is None
    assert same_net(cut, _past(cut, 0.5 * PAST), PAST) is not None
    assert same_net(cut, _past(cut, 2.0 * PAST), PAST) is None
    moved = replace(cut, rect=cut.rect + np.array([[0, 1e-6, 0, 0], [1e-6, 0, 0, 0]]))
    assert same_net(cut, moved, PAST) is None


def test_a_crossing_without_correspondence_is_neither_a_witness_nor_inherited():
    res, base = _shape(_flat, _touching(1.6)), _shape(_flat, lambda t: (2.0 * t, 1.0 + t))
    p = SIParams(clear_margin=CM)
    for loose, verdict in ((frozenset(), "intersecting"), (frozenset({0}), "inconclusive")):
        rel = SimpleNamespace(cache={"adj": ({}, {})}, base=base, loose=loose)
        out = exact_check(res, rel, [], [(0, 1)], p, lambda: None, 20.0,
                          base_geo=SIGeometry(base))  # fmt: skip
        assert out["verdict"] == verdict, out["reasons"]
        assert bool(out["witnesses"]) != bool(loose)
        if loose:
            assert "not known" in out["near_contacts"][0]["how"]


def _loops(a, b):
    """A strip along a wave of two periods that meets itself in the first one when ``a``, in the
    second one when ``b`` (a prolate cycloid: loops where the radius exceeds the pitch)."""
    def curve(t):
        w = 1.0 / (1.0 + math.exp(-16.0 * (t - 0.5)))
        r = (1 - w) * (1.6 if a else 0.5) + w * (1.6 if b else 0.5)
        q = 4.0 * math.pi * t
        return q + r * math.sin(q), r * math.cos(q)

    return curve


@pytest.mark.parametrize(("res", "base", "verdict"), [
    ((True, False), (True, False), "reference"),
    ((True, True), (True, False), "open"),
    ((True, True), (True, True), "reference"),
    ((False, True), (True, False), "open"),
    ((False, False), (True, False), "cleared"),
])  # fmt: skip
def test_every_contact_within_a_face_is_compared(res, base, verdict):
    out = face_stage(_shape(_loops(*res)), _shape(_loops(*base)), [0], CM, lambda: None)
    got = {"cleared": out["cleared"], "open": out["open"], "reference": out["reference_contacts"]}
    assert [k for k, v in got.items() if v] == [verdict], got


def _turned(X):
    """A small rigid motion."""
    a, b = 0.01, -0.02
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    Rz = np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1]])
    return np.asarray(X, float) @ (Rz @ Ry).T + [0.3, -0.1, 0.2]


def _moved(prm, **size):
    """The frame ``prm`` after ``_turned``, with other sizes."""
    o = _turned(prm["O"])
    turned = {k: _turned(prm["O"] + prm[k]) - o for k in ("x", "z")}
    return {**prm, **turned, "O": o, **size}


FRAME = {"O": np.array([0.5, -0.3, 1.0]), "z": np.array([0.0, 0.6, 0.8]),
         "x": np.array([1.0, 0.0, 0.0])}  # fmt: skip
KINDS = {
    "plane": ({}, {}, (-1.0, 2.0, 0.5, 1.5)),
    "cylinder": ({"R": 3.0}, {"R": 3.01}, (0.3, 2.9, -1.0, 4.0)),
    "cone": ({"R": 2.0, "alpha": 0.4}, {"R": 2.01, "alpha": 0.41}, (0.3, 2.9, 0.0, 3.0)),
    "sphere": ({"R": 3.0}, {"R": 2.99}, (0.3, 2.9, -0.7, 1.2)),
    "torus": ({"R": 5.0, "r": 1.0}, {"R": 5.02, "r": 0.99}, (0.3, 2.9, 4.0, 7.0)),
}


def _analytic(kind):
    """A face that stays analytic, on the reference and on the result."""
    sizes, new, box = KINDS[kind]
    nominal = {**FRAME, **sizes}
    face = AnalyticFace(kind, nominal, _moved(nominal, **new), None)
    faces = (BRepBuilderAPI_MakeFace(to_geom(f), *box, 1e-7).Face()
             for f in (replace(face, refit=nominal), face))  # fmt: skip
    return face, *(face_patches(ShapeHandle.from_shape(f, kind), 0) for f in faces), box


@pytest.mark.parametrize("kind", KINDS)
def test_a_face_that_stays_analytic_has_its_cells_on_the_reference(kind):
    face, base, res, box = _analytic(kind)
    net = refit_net(face, base, res)
    rng = np.random.default_rng(2)
    uv = np.column_stack([rng.uniform(*box[:2], 40), rng.uniform(*box[2:], 40)])
    was = eval_primitive(kind, face.nominal, *uv.T)
    now = eval_primitive(kind, face.refit, *uv.T)
    assert np.linalg.norm(was - now, axis=1).min() > 0.05
    for q, a, b in zip(uv, was, now, strict=True):
        assert np.allclose(value(net.fp, q), a, rtol=0, atol=1e-9)
        assert np.allclose(value(res, q), b, rtol=0, atol=1e-9)


def test_an_analytic_face_corresponds_only_to_the_surfaces_it_is_said_to_have():
    face, base, res, _ = _analytic("cylinder")
    assert refit_net(face, base, res) is not None
    for other in (replace(face, refit={**face.refit, "R": 3.02}),
                  replace(face, nominal={**face.nominal, "R": 2.9})):  # fmt: skip
        assert refit_net(other, base, res) is None
    assert refit_net(face, None, res) is None
    assert refit_net(face, base, None) is None
    # the refit of a cone whose reference circle went past the apex: v counts from another point
    cone, base, res, _ = _analytic("cone")
    assert refit_net(replace(cone, refit={**cone.refit, "R": -0.1}), base, res) is None


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize(("depth", "new"), [(0.0, False), (1.6, True)])
def test_contacts_of_a_face_that_stays_analytic_are_compared_too(depth, new, known):
    """The flat strip is a plane of the kernel in the result and a spline in the reference."""
    prm = {"O": np.zeros(3), "z": np.array([0.0, 0.0, 1.0]), "x": np.array([1.0, 0.0, 0.0])}
    face = AnalyticFace("plane", prm, prm, None)
    plane = BRepBuilderAPI_MakeFace(to_geom(face), 0.0, 2.0, 0.0, WIDTH, 1e-7).Face()
    base, res = _shape(_flat, _touching(0.0)), _shape(plane, _touching(depth))
    out = _pairs(res, base, refits={0: face} if known else {})
    if known and not new:
        assert not out["open"]
        assert out["reference_contacts"][0]["cells"] > 0
        return
    assert not out["reference_contacts"]
    (rec,) = out["open"]
    if known:
        assert rec["meeting"]["reference_gap_mm"] > 0.1
    else:
        assert "not established" in rec["reference"]


def _above(gap, dip=0.0):
    """``gap`` above the flat strip, and ``dip`` lower in the middle, not at the ends."""
    return lambda t: (2.0 * t, gap - dip * (4.0 * t * (1.0 - t)) ** 4)


def _near(gap):
    """``gap`` above the flat strip at t = 0.2, and farther away from there."""
    return lambda t: (2.0 * t, gap + 4.0 * (t - 0.2) ** 2)


def _whole(res, base):
    return relative_check(_shape(*res), RelativeS4("morph", b := _shape(*base), b))


@pytest.mark.slow
def test_faces_close_together_on_the_reference_may_not_pass_through_each_other():
    """The cells left open are those where the two cross, and there the reference's are as close
    indeed: a slit whose walls had passed through each other by 0.05 mm was a contact of the
    reference, and the part a success."""
    base = _flat, _above(5e-4)
    out = _whole((_flat, _above(5e-4)), base)
    assert out["verdict"] == "clear"
    assert out["reference"]["n_contacts"] == 1  # the pair counts once, however often it is met
    out = _whole((_flat, _above(5e-4, 0.05)), base)
    assert out["verdict"] == "intersecting", out["reasons"]
    assert out["reference"]["n_contacts"] == 0


@pytest.mark.parametrize(("kind", "was", "now", "verdict"), [
    (_near, 1.1e-3, 0.95e-3, "clear"),  # hardly wider than the clear margin, hardly narrower
    # all along two faces: more than the first look may cost
    pytest.param(_above, 1.1e-3, 0.95e-3, "clear", marks=pytest.mark.slow),
    (_near, 1.3e-3, 0.95e-3, "open"),  # this one is the morph's
    (_near, 1.1e-3, 0.0, "open"),  # a contact, where the reference has none
    (_near, 1.1e-3, 2e-6, "open"),
    (_near, 1.1e-3, 1.05e-3, "clear"),
])  # fmt: skip
def test_a_gap_the_reference_hardly_has_is_no_new_contact(kind, was, now, verdict):
    """SimJEB 55: 1.0035e-3 mm on the reference, 0.91e-3 mm after the morph."""
    out = _whole((_flat, kind(now)), (_flat, kind(was)))
    assert ("clear" if out["verdict"] == "clear" else "open") == verdict, out["reasons"]
    assert out["reference"]["n_contacts"] == (verdict == "clear" and now < 1e-3)


@pytest.mark.parametrize(("was", "now", "verdict"), [
    (1e-4, 1e-4, "clear"),
    (0.0, 0.0, "clear"),  # they touch on both
    (1e-4, -4e-4, "inconclusive"),  # they cross at 2 degrees, all of it within the clear margin
    (0.0, -4e-4, "inconclusive"),
    (1e-4, -2e-3, "intersecting"),  # deeper than the margin
])  # fmt: skip
def test_faces_that_pass_through_each_other_by_less_than_the_margin_are_not_clear(
        was, now, verdict):  # fmt: skip
    """Every cell along the crossing is within the clear margin on the reference as well, and no
    point beyond the crossing is farther than it from the other face: clear until the second review
    of report 39."""
    out = _whole((_flat, _near(now)), (_flat, _near(was)))
    assert out["verdict"] == verdict, out["reasons"]
    assert out["reference"]["n_contacts"] == (verdict == "clear")
    if verdict == "inconclusive":
        (r,) = out["reasons"]
        assert "faces meet inside both faces" in r["how"]
        assert "on the reference the two places are within the clear margin" in r["how"]


def test_nothing_is_carried_on_from_a_shape_checked_before_one_that_fails():
    base = _shape(_flat, _near(0.1))
    rel = RelativeS4("morph", base, base)
    assert relative_check(_shape(_flat, _near(0.1)), rel)["verdict"] == "clear"
    assert rel.cache["s4_left"] == set()
    assert relative_check(_shape(_flat, _near(-0.1)), rel)["verdict"] == "intersecting"
    assert rel.cache["s4_left"] is None


def _slanted(at, up=0.0):
    """Through the flat strip at 45 degrees at ``x = at``."""
    return lambda t: (2.0 * t, 2.0 * t - at + up)


@pytest.mark.parametrize(("slid", "verdict"), [(0.002, "inconclusive"), (0.3, "intersecting")])
def test_a_crossing_of_the_reference_may_slide_along_the_faces(slid, verdict):
    """ABC 420: two faces of the file cross at 60 degrees, and after a bend they do 0.002 mm
    farther along: other material points, but no crossing that the morph made."""
    out = _whole((_flat, _slanted(1.0 + slid)), (_flat, _slanted(1.0)))
    assert out["verdict"] == verdict, out["reasons"]
    assert not out["reference"]["n_contacts"]
    assert bool(out["witnesses"]) == (verdict == "intersecting")
    if verdict == "inconclusive":
        assert "on the reference they cross as well" in out["reasons"][0]["how"]


def _hairpin(gap):
    """One strip that comes back over itself: its two halves are ``gap`` apart at one place, and
    farther everywhere else."""

    def curve(t):
        s = 2.0 * t - 1.0
        return 2.0 * (1.0 - s * s), s * ((s * s - 0.36) ** 2 + gap / 1.2)

    return curve


@pytest.mark.parametrize(("was", "now", "verdict"), [
    (1e-4, 1e-4, "clear"),
    (0.0, 0.0, "clear"),
    (1e-4, -4e-4, "inconclusive"),
    (0.1, -0.1, "intersecting"),
])  # fmt: skip
def test_the_two_halves_of_one_face_may_not_pass_through_each_other(was, now, verdict):
    """The walls of a slit 1e-4 mm wide, both in one spline face."""
    base = _shape(_hairpin(was))
    out = relative_check(_shape(_hairpin(now)), RelativeS4("morph", base, base))
    assert out["verdict"] == verdict, out["reasons"]
    assert out["reference"]["n_contacts"] == (verdict == "clear")
    for w in out["witnesses"] or out["reasons"]:
        assert w["face"] == 1
        assert "the face crosses itself" in w["how"]
    if verdict == "intersecting":
        assert "proved" in out["witnesses"][0]["evidence"]
        assert abs(out["witnesses"][0]["witness"][2]) < 1e-9


def _blade(angle, dip=0.0):
    """A solid 2 mm long. Its top rises from the edge it shares with the flat bottom by ``angle``,
    but comes ``dip`` lower in the middle."""
    Q = _poles(lambda t: (2.0 * t, 2.0 * t * angle - dip * (4.0 * t * (1.0 - t)) ** 4))
    P = TColgp_Array1OfPnt(1, D + 1)
    for i, (x, z) in enumerate(Q):
        P.SetValue(i + 1, gp_Pnt(float(x), 0.0, float(z)))
    tip, low, high = gp_Pnt(0, 0, 0), gp_Pnt(2, 0, 0), P.Value(D + 1)
    wire = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(tip, low).Edge(),
                                   BRepBuilderAPI_MakeEdge(low, high).Edge(),
                                   BRepBuilderAPI_MakeEdge(Geom_BezierCurve(P)).Edge())  # fmt: skip
    side = BRepBuilderAPI_MakeFace(wire.Wire()).Face()
    return ShapeHandle.from_shape(
        BRepPrimAPI_MakePrism(side, gp_Vec(0, WIDTH, 0)).Shape(), "blade")  # fmt: skip


@pytest.mark.parametrize(("now", "verdict"), [
    ((1e-3,), "clear"),
    # the margin is passed 0.01 mm farther along
    pytest.param((0.99e-3,), "clear", marks=pytest.mark.slow),
    ((0.85e-3,), "clear"),
    ((0.75e-3,), "open"),  # where the reference is 1.33e-3 mm thick
    ((1.1e-3, 1.095e-3), "open"),  # thinner than a contact where it was 1e-3 mm
])  # fmt: skip
def test_a_thin_edge_is_no_new_contact_where_it_passes_the_margin(now, verdict):
    """SimJEB 473: 0.99e-3 mm between two neighbours where the reference has 1.01e-3 mm, beside a
    part of them that is closer in both shapes. The rule was for faces that share nothing."""
    base = _blade(1e-3)
    out = relative_check(_blade(*now), RelativeS4("morph", base, base))
    assert ("clear" if out["verdict"] == "clear" else "open") == verdict, out["reasons"]
    if verdict == "clear":
        (pair,) = out["reference"]["contacts"]
        assert pair["adjacent"]
        assert pair["d_ref_mm"] == (1e-3 if now == (1e-3,) else pytest.approx(1.25e-3))


@pytest.mark.slow
@pytest.mark.parametrize(("dip", "clear"), [(0.0, True), (6e-4, False), (5e-3, False)])
def test_a_blade_that_is_thinner_than_the_margin_may_not_be_turned_inside_out(dip, clear):
    """Two neighbours, everywhere within the clear margin of each other on the reference; the top
    comes 2e-4 and 4.6e-3 mm below the bottom."""
    base = _blade(4e-4)
    out = relative_check(_blade(4e-4, dip), RelativeS4("morph", base, base))
    assert (out["verdict"] == "clear") == clear, out["reasons"]


@pytest.mark.parametrize("r", [1e-6, 0.0, -1e-6])
def test_a_cut_through_a_cone_is_the_reference_s_whatever_its_frame(r):
    """A drill tip whose frame begins at the apex. Its refit has the circle of radius ``r``
    beside it, and for ``r < 0`` the kernel begins at yet another one: the same surface in other
    parameters, compared at equal ones."""
    lean = math.radians(59.0)
    axis = {"x": np.array([1.0, 0.0, 0.0]), "z": np.array([0.0, 0.0, 1.0]), "alpha": lean}
    nominal = {"O": np.zeros(3), "R": 0.0, **axis}
    refit = {"O": np.array([0.0, 0.0, r / math.tan(lean)]), "R": r, **axis}
    cone = AnalyticFace("cone", nominal, refit)
    box = (0.0, 1.2, 2.0, 12.0)
    trimmed = Geom_RectangularTrimmedSurface(to_geom(replace(cone, refit=nominal)), *box)
    copy = geomconvert.SurfaceToBSplineSurface(trimmed)
    v = (cone.kernel_frame()["O"][2] - refit["O"][2]) / math.cos(lean)
    now = BRepBuilderAPI_MakeFace(to_geom(cone), *box[:2], box[2] - v, box[3] - v, 1e-7).Face()
    flat = BRepBuilderAPI_MakeFace(gp_Pln(gp_Pnt(0, 0, 3), gp_Dir(0, 0, 1)), 3, 6, 0.8, 2.2).Face()
    base, res = _shape(BRepBuilderAPI_MakeFace(copy, 1e-7).Face(), flat), _shape(now, flat)
    rel = SimpleNamespace(cache={"adj": ({}, {})}, base=base, loose=frozenset(), refits={0: cone})
    out = exact_check(res, rel, [], [(0, 1)], SIParams(), lambda: None, 20.0,
                      base_geo=SIGeometry(base))  # fmt: skip
    assert out["verdict"] == "clear", out["reasons"]
    assert not out["witnesses"]
    assert len(out["reference_contacts"]) == 1
