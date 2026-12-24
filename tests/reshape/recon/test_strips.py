"""Strips of a coarse round face (``recon.strips``): however many vertices lie on their two border
lines or circles, they do not vouch for a flat or conical face between them. Chamfers and the sides
of a bar do."""

from __future__ import annotations

import math

import numpy as np
import pytest

from reshape.recon.creases import confirm_creases
from reshape.recon.edges import INTERIOR, SHARP, classify_ta
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.meshlimit import mesh_limit

TOL = 0.05


def _bar(P, rows: int, height: float = 20.0):
    """A bar over the convex polygon ``P`` with ``rows`` rows of vertices on its sides; every side
    and both caps are regions with their exact plane."""
    P, n = np.asarray(P, float), len(P)
    V = np.vstack([np.c_[P, np.full(n, z)] for z in np.linspace(0.0, height, rows)])
    V = np.vstack([V, [*P.mean(axis=0), 0.0], [*P.mean(axis=0), height]])
    T, labels, fits = [], [], {}
    for i in range(n):
        j = (i + 1) % n
        for k in range(rows - 1):
            a, b = i + k * n, j + k * n
            T += [(a, b, b + n), (a, b + n, a + n)]
            labels += [i, i]
        out = np.array([P[j][1] - P[i][1], P[i][0] - P[j][0], 0.0])
        out /= np.linalg.norm(out)
        fits[i] = ("plane", {"n": out, "d": float(out[:2] @ P[i])})
        top = (rows - 1) * n
        T += [(j, i, rows * n), (i + top, j + top, rows * n + 1)]
        labels += [n, n + 1]
    fits[n] = ("plane", {"n": np.array([0.0, 0, -1]), "d": 0.0})
    fits[n + 1] = ("plane", {"n": np.array([0.0, 0, 1]), "d": height})
    return V, np.array(T), np.array(labels), fits


def _turned(profile, n: int = 48):
    """The body turned about z over ``profile`` (r, z) from the axis to the axis; every ring is a
    region with its exact plane, cylinder or cone."""
    a = 2 * np.pi * np.arange(n) / n
    ring = np.c_[np.cos(a), np.sin(a)]
    start, V = [], []
    for r, z in profile:
        start.append(len(V))
        V += [(0.0, 0.0, z)] if r == 0 else [(r * x, r * y, z) for x, y in ring]
    axis = np.array([0.0, 0, 1])
    T, labels, fits = [], [], {}
    for k, ((r, z), (q, y)) in enumerate(zip(profile, profile[1:], strict=False)):
        i, j = start[k], start[k + 1]
        for s in range(n):
            e = (s + 1) % n
            new = [(i, j + e, j + s)] if r == 0 else [(i + s, i + e, j)] if q == 0 else \
                [(i + s, i + e, j + e), (i + s, j + e, j + s)]  # fmt: skip
            T += new
            labels += [k] * len(new)
        if z == y:
            fits[k] = ("plane", {"n": axis, "d": z})
        elif r == q:
            fits[k] = ("cylinder", {"a": axis, "p0": np.zeros(3), "R": r})
        else:
            slope = (q - r) / (y - z)
            fits[k] = ("cone", {"apex": np.array([0.0, 0, z - r / slope]),
                                "a": axis * np.sign(slope),
                                "beta": math.atan(abs(slope))})  # fmt: skip
    return np.array(V), np.array(T), np.array(labels), fits


def _limit(V, T, labels, fits):
    table = build_edge_table(V, T)
    edge = np.where(np.degrees(table.alpha) >= 60.0, SHARP, INTERIOR)
    return mesh_limit(table, edge, labels, fits, TOL, closed=True)


def _limit_as_classified(V, T, labels, fits):
    """With the edges as Mode 1 labels them: the classifier calls an edge a crease wherever its
    neighbours do not show it the pattern of an arc."""
    table = build_edge_table(V, T)
    edge = confirm_creases(table, np.asarray(classify_ta(table)), TOL)
    return mesh_limit(table, edge, labels, fits, TOL, closed=True)


def _round(n: int, radius: float):
    a = 2 * np.pi * np.arange(n) / n
    return np.c_[radius * np.cos(a), radius * np.sin(a)]


def _box_with(corner):
    """A 40 x 30 rectangle with the points ``corner`` in place of its corner (40, 30)."""
    return [(0, 0), (40, 0), *corner, (0, 30)]


def _fillet(radius: float, strips: int):
    a = np.radians(np.linspace(0.0, 90.0, strips + 1))
    return [(40 - radius + radius * math.cos(t), 30 - radius + radius * math.sin(t)) for t in a]


def _cut(P, c: float):
    """The polygon with every corner cut off by ``c`` along both sides."""
    out = []
    for a, b, q in zip(np.roll(P, 1, axis=0), P, np.roll(P, -1, axis=0), strict=True):
        out += [b + c * (a - b) / np.linalg.norm(a - b), b + c * (q - b) / np.linalg.norm(q - b)]
    return np.array(out)


@pytest.mark.parametrize("rows", [2, 3, 6])
@pytest.mark.parametrize("n", [8, 12, 16])
def test_a_coarse_pin_is_not_a_bar_whatever_its_rows(n, rows):
    """Each strip's vertices lie on two lines: with six of them its plane looked vouched for, and
    a pin 0.19 mm off its facets passed at 0.10 mm."""
    out = _limit(*_bar(_round(n, 10.0), rows))
    sagitta = 10.0 * (1 - math.cos(math.pi / n))
    assert sagitta * 0.92 <= out.facet_mm.max() <= sagitta * 1.25
    assert out.chamfers == 0


@pytest.mark.parametrize("rows", [2, 6])
def test_a_fillet_of_two_strips_is_no_pair_of_chamfers(rows):
    """It turns by half as much where it goes over into the sides as in its middle."""
    out = _limit(*_bar(_box_with(_fillet(5.0, 2)), rows))
    true = 5.0 * (1 - math.cos(math.pi / 8))
    assert true <= out.facet_mm.max() <= 1.2 * true


def test_the_fillet_of_a_turned_step_is_no_pair_of_cones():
    """Two circles about one axis always lie on a cone."""
    r = 5.0
    arc = [(10 + r - r * math.cos(t), 10 + r - r * math.sin(t))
           for t in np.radians([0.0, 45.0, 90.0])]  # fmt: skip
    V, T, labels, fits = _turned([(0, 25), (10, 25), *arc, (20, 10), (20, 0), (0, 0)])
    out = _limit(V, T, labels, fits)
    true = r * (1 - math.cos(math.pi / 8))
    cones = np.isin(labels, [k for k, f in fits.items() if f[0] == "cone"])
    assert 0.9 * true <= out.facet_mm[cones].max() <= 1.2 * true


HEXAGON = _round(6, 10.0)
RECTANGLE = np.array([(0.0, 0), (40, 0), (40, 30), (0, 30)])
FLAT = {
    "one chamfer": (_box_with([(40, 27), (37, 30)]), 1),
    "two chamfers beside each other": (_box_with([(40, 24), (38, 28), (34, 30)]), 2),
    "chamfers on all edges": (_cut(RECTANGLE, 3.0), 4),
    "a hexagon": (HEXAGON, 0),
    "a hexagon with its edges cut": (_cut(HEXAGON, 1.0), 6),
}


@pytest.mark.parametrize("rows", [3, 6])
@pytest.mark.parametrize("name", FLAT)
def test_flat_faces_the_mesh_speaks_for_stay_flat(name, rows):
    """(With two rows a face has four vertices: ``meshlimit._closed_faces`` decides, or a crease
    that the classifier has confirmed.)"""
    P, chamfers = FLAT[name]
    out = _limit(*_bar(P, rows))
    assert out.facet_mm.max() < 1e-6
    assert out.evident.all()
    assert out.chamfers == chamfers


def test_a_chamfered_shaft_and_a_disc_stay_as_they_are():
    shaft = [(0, 30), (8, 30), (10, 28), (10, 2), (8, 0), (0, 0)]
    disc = [(0, 6), (18, 6), (20, 4), (20, 2), (18, 0), (0, 0)]  # its rim is a narrow strip too
    for profile, narrow in ((shaft, 2), (disc, 3)):
        V, T, labels, fits = _turned(profile)
        out = _limit(V, T, labels, fits)
        around = profile[2][0] * (1 - math.cos(math.pi / 48))  # of the strips round the axis
        assert out.facet_mm.max() == pytest.approx(around, rel=1e-3)
        assert out.chamfers == narrow


def test_the_sides_of_a_flat_pyramid_are_faces():
    """The angle that counts is the one about the axis of the row: 90 degrees for four sides,
    however flat the pyramid is and however small the angle between two of them."""
    base = RECTANGLE - [20.0, 15.0]
    V = np.vstack([np.c_[base, np.zeros(4)], [0, 0, 6.0], [0, 0, 0]])
    T = np.array([(i, (i + 1) % 4, 4) for i in range(4)] + [((i + 1) % 4, i, 5) for i in range(4)])
    N = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    N /= np.linalg.norm(N, axis=1)[:, None]
    labels = np.array([0, 1, 2, 3, 4, 4, 4, 4])
    fits = {k: ("plane", {"n": N[k], "d": float(N[k] @ V[T[k, 0]])}) for k in range(5)}
    assert _limit(V, T, labels, fits).facet_mm.max() < 1e-6


@pytest.mark.parametrize("rows", [2, 6])
@pytest.mark.parametrize("draft", [0.0, 5.0])
def test_a_hexagon_is_one_also_when_its_corners_are_slightly_off(rows, draft):
    """Drawn or meshed, its sides seldom turn by exactly 60 degrees. A bolt with a hexagon socket
    whose sides turn by 59.96 to 60.07 was taken for a coarse round hole."""
    rng = np.random.default_rng(3)
    for _ in range(5):
        P = HEXAGON + rng.normal(scale=0.005, size=HEXAGON.shape)
        V, T, labels, fits = _bar(P, rows)
        V[:, :2] *= 1.0 - V[:, 2:] * math.tan(math.radians(draft)) / 10.0
        for k in range(6):
            t = T[np.flatnonzero(labels == k)[0]]
            n = np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]])
            fits[k] = ("plane", {"n": n / np.linalg.norm(n), "d": V[t[0]] @ n / np.linalg.norm(n)})
        assert _limit_as_classified(V, T, labels, fits).facet_mm.max() < 1e-3


def _crowned(radius: float, width: float, shares):
    """A bar whose top is an arc between two upright sides, which it meets at creases; the part of
    the arc that each strip has."""
    a = math.asin(width / 2 / radius)
    top = [(width / 2 + radius * math.sin(t), 10.0 + radius * (math.cos(t) - math.cos(a)))
           for t in a - 2 * a * np.r_[0.0, np.cumsum(shares) / np.sum(shares)]]  # fmt: skip
    return [(0.0, 0.0), (width, 0.0), *top]


@pytest.mark.parametrize("rows", [2, 6])
@pytest.mark.parametrize("shares", [(1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1, 1),
                                    (1.0, 0.7, 1.2, 0.8, 1.3)])  # fmt: skip
def test_strips_on_one_circle_between_creases_are_an_arc(shares, rows):
    """With three of them, or uneven ones, the classifier calls every edge a crease: a top 0.79 mm
    off its facets passed at 0.10 mm."""
    out = _limit_as_classified(*_bar(_crowned(20.0, 30.0, shares), rows))
    true = 20.0 * (1 - math.cos(math.asin(0.75) * max(shares) / sum(shares)))
    assert out.facet_mm.max() >= 0.8 * true


@pytest.mark.parametrize("rows", [3, 6])
@pytest.mark.parametrize("P", [
    [(0, 0), (12, 7), (12, 29), (-19, 26), (-16, 6), (-11, 0)],
    [(0, 0), (10, 25), (-5, 42), (-22, 46), (-34, 37), (-38, 16), (-14, 0)],
    [(0, 0), (8, 14), (9, 25), (6, 35), (-7, 39), (-25, 36), (-41, 20), (-32, 0)],
])  # fmt: skip
def test_the_sides_of_an_irregular_polygon_are_on_no_circle(P, rows):
    """Plates of six to eight sides that turn by 22 to 70 degrees are flat as they are."""
    x, y = np.array(P, float).T
    P = P if x @ np.roll(y, -1) > y @ np.roll(x, -1) else P[::-1]  # counter-clockwise
    assert _limit_as_classified(*_bar(P, rows)).facet_mm.max() < 1e-6


def test_a_wall_that_meets_its_neighbours_at_unlike_angles_is_no_chord():
    """20 mm wide, turned by 41 degrees to the side before it and by 15 to the one after it: much
    as a fillet of two strips begins, but on no circle. An exact part was withheld for that."""
    P = [(0.0, 0.0)]
    for heading, length in ((0, 60.0), (90, 21.6), (131, 20.0), (146, 50.0)):
        t = math.radians(heading)
        P.append((P[-1][0] + length * math.cos(t), P[-1][1] + length * math.sin(t)))
    assert _limit(*_bar(P, 4)).facet_mm.max() < 1e-6


@pytest.mark.parametrize("rows", [2, 6])
@pytest.mark.parametrize("strips", [2, 3])
def test_an_arc_that_goes_over_into_one_that_turns_back(strips, rows):
    """The last chord of the one and the first of the other are one flat strip as wide as both."""
    step = math.radians(90.0) / strips
    down = [(k + 0.5) * step for k in range(strips)]
    P = [(0.0, 0.0), (60.0, 0.0), (60.0, 40.0), (36.0, 40.0)]
    for t in (*down, *down[::-1]):
        chord = 2 * 5.0 * math.sin(step / 2)
        P.append((P[-1][0] - chord * math.cos(t), P[-1][1] - chord * math.sin(t)))
    V, T, labels, fits = _bar([*P, (0.0, P[-1][1])], rows)
    labels[labels == 3 + strips] = 2 + strips  # the segmentation finds one plane there
    del fits[3 + strips]
    out = _limit_as_classified(V, T, labels, fits)
    assert out.facet_mm.max() >= 0.9 * 5.0 * (1 - math.cos(step / 2))


@pytest.mark.parametrize("rows", [3, 6])
def test_chamfers_are_counted_and_stay_faces_whatever_the_classifier_calls_their_edges(rows):
    """It calls them creases, and none was counted. Lead-in chamfers of 15 and 45 degrees begin as
    a fillet of two strips does."""
    lead_in = _box_with([(40, 26), (40 - 3 * math.sin(math.radians(15)), 26 + 2.9),
                         (40 - 3 * math.sin(math.radians(15)) - 2.1, 30)])  # fmt: skip
    for P, chamfers in ((_box_with([(40, 27), (37, 30)]), 1), (_cut(RECTANGLE, 3.0), 4),
                        (lead_in, 2)):  # fmt: skip
        out = _limit_as_classified(*_bar(P, rows))
        assert out.facet_mm.max() < 1e-6
        assert out.chamfers == chamfers


def _curve(a: float, b: float, turns):
    """The corner of ``_box_with`` as a quarter of an ellipse in chords that turn by ``turns``
    (degrees of its parameter), and how far they are from it."""
    at = np.radians(np.r_[0.0, np.cumsum(turns)])

    def points(t):
        return np.c_[40 - a + a * np.cos(t), 30 - b + b * np.sin(t)]

    off = 0.0
    for s, t in zip(at, at[1:], strict=False):
        p, q = points(np.array([s, t]))
        d = (q - p) / np.linalg.norm(q - p)
        r = points(np.linspace(s, t, 200)) - p
        off = max(off, float(np.abs(r[:, 0] * d[1] - r[:, 1] * d[0]).max()))
    return [tuple(p) for p in points(at)], off


@pytest.mark.parametrize("rows", [2, 4])
@pytest.mark.parametrize(("a", "b", "turns"), [
    (12, 6, (30, 22, 38)), (20, 10, (30, 22, 38)), (10, 10, (32, 32, 26)), (4, 4, (30, 30, 30)),
    (12, 6, (45, 45)), (20, 10, (22.5, 22.5, 22.5, 22.5)),
])  # fmt: skip
def test_strips_beside_each_other_tell_how_far_a_round_face_would_be(a, b, turns, rows):
    """Uneven or of an ellipse, on no circle: the mesh of chamfers as well, and passed for them
    0.8 mm off the part without a word."""
    corner, true = _curve(a, b, turns)
    out = _limit_as_classified(*_bar(_box_with(corner), rows))
    found = max([out.facet_mm.max()] + [mm for _regions, mm, _at in out.rounds])
    assert 0.9 * true <= found <= 2.1 * true
    for regions, _mm, at in out.rounds:
        assert set(regions) <= set(range(2, 2 + len(turns)))  # the sides of the corner
        assert 40 - a <= at[0] <= 40
        assert 30 - b <= at[1] <= 30
        assert at[2] == pytest.approx(10.0)


def test_one_chamfer_and_the_sides_of_a_polygon_are_no_row_that_may_be_round():
    for P in (_box_with([(40, 27), (37, 30)]), _cut(RECTANGLE, 3.0), HEXAGON, _round(5, 10.0),
              RECTANGLE):  # fmt: skip
        for rows in (2, 4):
            assert _limit_as_classified(*_bar(P, rows)).rounds == ()
    shaft = [(0, 30), (8, 30), (10, 28), (10, 2), (8, 0), (0, 0)]  # a long wall between two
    assert _limit(*_turned(shaft)).rounds == ()


def test_a_row_that_may_be_round_changes_no_estimate_of_the_chamfers():
    out = _limit(*_bar(_box_with([(40, 24), (38, 28), (34, 30)]), 4))
    ((regions, mm, _at),) = out.rounds
    assert regions == (2, 3)
    assert 0.2 < mm < 0.6  # chords of 4.5 mm that turn by 27 to 37 degrees
    assert out.facet_mm.max() < 1e-6
    whole = out.summary(0.1, {})
    assert whole["strips_that_may_be_round"] == [
        {"regions": [2, 3], "max_mm": mm, "at": list(out.rounds[0][2])}]  # fmt: skip
    assert "strips_that_may_be_round" not in out.summary(0.1, {}, out.evident)
