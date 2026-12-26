"""A strip whose two borders are one line goes to the surface beside it; a narrow face stays. So
do the single triangles that are left over inside a wall."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.recon.meshgraph import build_edge_table
from reshape.recon.narrow import without_crumbs, without_width

TAU, SEW = 0.05, 0.01
WALL, CUT, FRONT, TOP, OTHER, STRIP = range(6)


def _mesh(faces):
    """``faces``: ``(label, corners)`` of convex polygons, each cut into a fan from its first."""
    at, T, labels = {}, [], []
    for label, corners in faces:
        v = [at.setdefault(tuple(c), len(at)) for c in corners]
        T += [[v[0], a, b] for a, b in zip(v[1:-1], v[2:], strict=True)]
        labels += [label] * (len(v) - 2)
    return np.array(list(at), float), np.array(T), np.array(labels)


def _step(h: float, right: int = WALL):
    """A wall at z = 0 and, from x = 0, at z = ``h``, with a block of height 1 on it at y < 0. The
    plane x = 0 is the block's side, a square, and the step beside it, three times as long."""
    faces = [(WALL, [(-1, y, 0), (0, y, 0), (0, y + 1, 0), (-1, y + 1, 0)]) for y in range(-1, 3)]
    for y in range(3):
        faces += [
            (right, [(0, y, h), (1, y, h), (1, y + 1, h), (0, y + 1, h)]),
            (CUT, [(0, y, 0), (0, y, h), (0, y + 1, h), (0, y + 1, 0)]),
        ]
    square = [(0, -1, 0), (0, -1, 1), (0, 0, 1), (0, 0, h), (0, 0, 0)]
    faces += [
        (CUT, [(0, -0.5, 0.5), a, b]) for a, b in zip(square, square[1:] + square[:1], strict=True)
    ]
    faces += [
        (FRONT, [(0, 0, h), (0, 0, 1), (1, 0, 1), (1, 0, h)]),
        (TOP, [(0, -1, 1), (1, -1, 1), (1, 0, 1), (0, 0, 1)]),
    ]
    fits = {
        r: ("plane", {"n": np.array(n, float), "d": d})
        for r, n, d in (
            (WALL, (0, 0, 1), 0.5 * h if right == WALL else 0.0),
            (OTHER, (0, 0, 1), h),
            (CUT, (-1, 0, 0), 0.0),
            (FRONT, (0, 1, 0), 0.0),
            (TOP, (0, 0, 1), 1.0),
        )
    }
    V, T, labels = _mesh(faces)
    step = (labels == CUT) & (V[T][:, :, 1].min(axis=1) >= 0.0)
    assert step.sum() == 6
    return V, T, labels, {r: f for r, f in fits.items() if (labels == r).any()}, step


def _run(V, T, labels, fits):
    table = build_edge_table(V, T)
    out, n = without_width(table, labels, fits, TAU, None, SEW)

    def borders(lab):
        a, b = table.tri.T
        ends = V[table.edges[lab[a] != lab[b]]]
        return np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1).sum()

    assert borders(out) < borders(labels) if n else np.array_equal(out, labels)
    assert without_width(table, out, fits, TAU, None, SEW)[1] == 0  # there is nothing left
    return out, n


@pytest.mark.parametrize("h", [0.005, 0.02, 0.04])
def test_a_step_of_a_wall_is_the_walls(h):
    V, T, labels, fits, step = _step(h)
    out, n = _run(V, T, labels, fits)
    assert n == 1
    assert np.array_equal(out != labels, step)
    assert set(out[step].tolist()) == {WALL}


def test_a_narrow_face_between_two_others_stays():
    V, T, labels, fits, _strip = _step(0.02, OTHER)
    _out, n = _run(V, T, labels, fits)
    assert n == 0


def test_a_face_narrower_than_the_sewing_tolerance_goes_to_one_of_those_beside_it():
    V, T, labels, fits, step = _step(0.005, OTHER)
    out, n = _run(V, T, labels, fits)
    assert n == 1
    assert np.array_equal(out != labels, step)
    assert set(out[step].tolist()) in ({WALL}, {OTHER})


@pytest.mark.parametrize(("off", "goes"), [(0.0, False), (0.04, True)])
def test_the_pointed_end_of_a_face_between_two_others_is_its_own(off, goes):
    """A corner of 30 degrees between the wall and another face, cut into a fan of slivers: every
    one is thinner than the sewing tolerance, together they are 0.03 mm wide. The wall gets it only
    when its own surface holds it no better."""
    a, way = (0, 0.17, 0), np.array([np.cos(np.radians(30)), np.sin(np.radians(30))])
    side = [(0, *(t * way)) for t in np.linspace(0.0, 0.06, 7)]
    top = (0, *way)
    faces = [
        (WALL, [(-1, 0, 0), side[0], a, (0, 1, 0), (-1, 1, 0)]),
        (FRONT, [(-1, 0, 0), *side, top, (-1, *way)]),
        (CUT, [side[-1], a, (0, 1, 0), top]),
        (CUT, [a, *side]),
    ]
    V, T, labels = _mesh(faces)
    end = np.arange(len(T)) >= len(T) - 6
    fits = {
        WALL: ("plane", {"n": np.array([0.0, 0, 1]), "d": 0.0}),
        FRONT: ("plane", {"n": np.array([0.0, -way[1], way[0]]), "d": 0.0}),
        CUT: ("plane", {"n": np.array([1.0, 0, 0]), "d": off}),
    }
    out, n = _run(V, T, labels, fits)
    assert n == int(goes)
    assert np.array_equal(out, np.where(goes & end, WALL, labels))


@pytest.mark.parametrize(("wide", "goes"), [(0.005, True), (0.04, False)])
def test_a_strip_that_lies_along_the_wall_is_a_face_unless_it_is_thin(wide, goes):
    """A band of another surface in the wall, not across it: both of its borders are the wall's."""
    at = [-1.0, 0.0, wide, 1.0]
    faces = [
        (
            STRIP if i == 1 else WALL,
            [(at[i], y, 0), (at[i + 1], y, 0), (at[i + 1], y + 1, 0), (at[i], y + 1, 0)],
        )
        for y in range(3)
        for i in range(3)
    ]
    V, T, labels = _mesh(faces)
    fits = {
        WALL: ("plane", {"n": np.array([0.0, 0, 1]), "d": 0.0}),
        STRIP: ("plane", {"n": np.array([0.1, 0, 1]) / np.hypot(0.1, 1), "d": 0.0}),
    }
    out, n = _run(V, T, labels, fits)
    assert n == int(goes)
    assert (out == STRIP).any() != goes


def test_a_strip_that_is_cut_off_from_its_new_region_goes_on():
    """A thin strip in the wall goes first to the plane whose surface is closer to it; of that
    plane nothing is beside it any more, once the rest of the strip is the wall's."""
    V, T, labels, fits, step = _step(0.005)
    first = step & (V[T][:, :, 1].max(axis=1) <= 1.0)  # (the third next to the square)
    labels = np.where(step & ~first, STRIP, labels)
    fits[STRIP] = ("plane", {"n": np.array([1.0, 0, 0.1]) / np.hypot(0.1, 1), "d": 0.0})
    out, _n = _run(V, T, labels, fits)
    assert set(out[step].tolist()) == {WALL}
    assert (out == CUT).sum() == 5


def _in_a_wall(top: float, right: int = WALL):
    """A square of the wall, ``top`` of its height a triangle of another region along its middle."""
    a, b, c = (0, 0, 0), (1, 0, 0), (0.5, top, 0)
    return _mesh([
        (WALL, [a, (0, -1, 0), (1, -1, 0), b]),
        (STRIP, [a, b, c]),
        (WALL, [c, (0.5, 1, 0), (0, 1, 0), a]),
        (right, [c, b, (1, 1, 0), (0.5, 1, 0)]),
    ])  # fmt: skip


def _flat(tilt: float):
    return "plane", {"n": np.array([0.0, tilt, 1.0]) / np.hypot(tilt, 1.0), "d": 0.0}


@pytest.mark.parametrize(
    ("top", "right", "cut_off", "goes"),
    [
        (1e-4, WALL, 9, True),  # a sliver
        (0.3, WALL, 9, False),  # a small face of its own
        (0.3, WALL, STRIP, True),  # a piece cut off another region
        (1e-4, OTHER, STRIP, True),  # (the wall has all of its corners there too)
    ],
)
def test_a_triangle_left_over_in_a_wall_is_the_walls(top, right, cut_off, goes):
    V, T, labels = _in_a_wall(top, right)
    fits = {WALL: _flat(0.0), OTHER: _flat(0.0), STRIP: _flat(0.1)}
    out, n = without_crumbs(build_edge_table(V, T), labels, fits, TAU, None, SEW, cut_off)
    assert n == int(goes)
    assert np.array_equal(out, np.where(goes & (labels == STRIP), WALL, labels))


def test_what_no_surface_beside_it_has_whole_stays():
    """A triangle with a corner that is no neighbour's own, and one across the inside of a tube."""
    V, T, labels = _in_a_wall(0.3, OTHER)
    labels[-2:] = OTHER
    labels[:2] = TOP  # so three regions are round it, each of them at two corners or three
    fits = {r: _flat(0.0) for r in (WALL, OTHER, TOP, STRIP)}
    fits[WALL] = _flat(0.3)  # the only one with all three corners does not hold them
    table = build_edge_table(V, T)
    assert without_crumbs(table, labels, fits, TAU, None, SEW, STRIP)[1] == 0
    r = [(np.cos(a), np.sin(a)) for a in np.radians([0, 120, 240])]
    low, high = ([(x, y, z) for x, y in r] for z in (0.0, 1.0))
    V, T, labels = _mesh([
        *((WALL, [low[i], low[(i + 1) % 3], high[(i + 1) % 3], high[i]]) for i in range(3)),
        (STRIP, low[::-1]),
        (TOP, high),
    ])  # fmt: skip
    fits = {WALL: ("cylinder", {"p0": np.zeros(3), "a": np.array([0.0, 0, 1]), "R": 1.0}),
            STRIP: _flat(0.0), TOP: ("plane", {"n": np.array([0.0, 0, 1]), "d": 1.0})}  # fmt: skip
    assert without_crumbs(build_edge_table(V, T), labels, fits, TAU, None, SEW, STRIP)[1] == 0


def test_crumbs_beside_each_other_all_go():
    a, b, c, d = (0, 0, 0), (1, 0, 0), (0.5, 0.3, 0), (0.5, 0, 0)
    V, T, labels = _mesh([
        (WALL, [d, a, (0, -1, 0), (1, -1, 0), b]),
        (STRIP, [a, d, c]),
        (STRIP + 1, [d, b, c]),
        (WALL, [c, (0.5, 1, 0), (0, 1, 0), a]),
        (WALL, [c, b, (1, 1, 0), (0.5, 1, 0)]),
    ])  # fmt: skip
    fits = {r: _flat(0.0) for r in (WALL, STRIP, STRIP + 1)}
    out, n = without_crumbs(build_edge_table(V, T), labels, fits, TAU, None, SEW, STRIP)
    assert n == 2
    assert set(out.tolist()) == {WALL}


def test_what_the_surface_beside_a_strip_does_not_hold_stays():
    V, T, labels, fits, _strip = _step(0.12)
    _out, n = _run(V, T, labels, fits)
    assert n == 0
