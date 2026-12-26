"""Where a closed chain of points starts (the edges round the side of a tube: ``kernel.rims``)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.interpolate import make_interp_spline

from reshape.kernel.borders import region_borders
from reshape.kernel.build import analytic_solid, bspline_surface, make_surface
from reshape.kernel.checks import analyzer_report, closure_report
from reshape.kernel.queries import volume
from reshape.kernel.rims import from_point, from_sharpest, rim_starts, seam_vertices
from reshape.kernel.shapes import ShapeHandle
from reshape.kernel.tangency import Moved, on_surfaces
from reshape.kernel.tessellate import tessellate
from reshape.recon.bsurface import C0, PERIODIC, FreeformSurface


def _ring(n: int = 24, a: float = 5.0, b: float = 3.0) -> np.ndarray:
    t = 2.0 * np.pi * np.arange(n) / n
    return np.c_[a * np.cos(t), b * np.sin(t), 0.0 * t]


def test_a_start_near_a_point_of_the_chain_takes_its_place():
    q = _ring()
    x = q[7] + 0.05 * (q[8] - q[7])
    got = from_point(q, x)
    assert len(got) == len(q)
    assert np.array_equal(got[0], x)
    assert np.array_equal(got[1:], np.roll(q, -7, axis=0)[1:])


def test_a_start_between_two_points_goes_between_them():
    q = _ring()
    for i in (3, len(q) - 1):  # (the last segment closes the chain)
        x = 0.5 * (q[i] + q[(i + 1) % len(q)])
        got = from_point(q, x)
        assert len(got) == len(q) + 1
        assert np.array_equal(got[0], x)
        assert np.array_equal(got[1:], np.roll(q, -(i + 1), axis=0))


def test_a_chain_starts_at_its_sharpest_turn():
    house = np.array([[0.0, 0, 0], [5, 0, 0], [10, 0, 0], [10, 10, 0], [4, 11, 0], [-2, 10, 0]])
    for k in range(6):
        assert np.array_equal(from_sharpest(np.roll(house, k, axis=0))[0], [-2, 10, 0])


HIGH, N_RIM = 12.0, 48


def _side(closure: str = PERIODIC, begin: float = 0.0, lean: float = 0.0) -> FreeformSurface:
    """An elliptic cylinder closed in u, sharpest at u = 0 and 0.5, from z = -1 to 13; smooth all
    round, or with a crease at u = 0. It begins at this share of the way round, and its lines go on
    round it by ``lean`` of that per mm of height."""
    x, z, rows = np.arange(97) / 96, np.linspace(-1.0, HIGH + 1.0, 4), []
    for h in z:
        t = 2.0 * np.pi * (x + begin + lean * h)
        t[-1] = t[0]
        ring = make_interp_spline(x, np.c_[8.0 * np.cos(t), 4.0 * np.sin(t)], k=3,
                                  bc_type="periodic" if closure == PERIODIC else None)  # fmt: skip
        rows.append(np.c_[ring.c, np.full(len(ring.c), h)])
    poles = np.stack(rows, axis=1)
    kv = np.r_[np.zeros(4), np.ones(4)]
    uv = np.array([[u, v] for u in np.arange(96) / 96 for v in (0.0, 0.3, 0.6, 1.0)])
    bare = FreeformSurface(poles, ring.t, kv, np.zeros((1, 3)), np.zeros((1, 2)), "tube",
                           closure=closure)  # fmt: skip
    return FreeformSurface(poles, ring.t, kv, bare.evaluate(*uv.T), uv, "tube", closure=closure)


@pytest.mark.parametrize("wide", [0.0, 0.06])
def test_the_seam_goes_past_the_holes_of_a_side(wide):
    """Without holes both rims start at a sharp end of the ellipse; with one at each end they
    start beside them (ABC 2562: a seam through a letter cut its edge in three)."""
    fs = _side()
    u = np.arange(N_RIM) / N_RIM
    rims = [fs.evaluate(u, np.full(N_RIM, (z + 1.0) / 14.0)) for z in (0.0, HIGH)]
    a = 2.0 * np.pi * np.arange(16) / 16
    holes = [fs.evaluate(np.mod(at + wide * np.cos(a), 1.0), 0.5 + 0.15 * np.sin(a))
             for at in (0.0, 0.5)]  # fmt: skip
    V = np.concatenate(rims + holes)
    first = np.cumsum([0, N_RIM, N_RIM, 16])
    loops = []
    for k, n in enumerate((N_RIM, N_RIM, 16, 16)[: 4 if wide else 2]):
        loops.append([([*range(first[k], first[k] + n), int(first[k])], k + 1)])
    up = np.array([0.0, 0.0, 1.0])
    fits = {0: ("bspline", {"surface": fs}), 1: ("plane", {"n": -up, "d": 0.0}),
            2: ("plane", {"n": up, "d": HIGH})}  # fmt: skip
    surf = {r: make_surface(k, g, V) for r, (k, g) in fits.items()}
    starts = rim_starts(V, {0: loops, 1: [], 2: []}, fits, surf, {},
                        lambda s, rs, p: on_surfaces([s[r] for r in rs], p))  # fmt: skip
    assert len(starts) == 2
    at = fs.closest(np.array(list(starts.values())))[0][:, 0]
    assert abs((at[0] - at[1] + 0.5) % 1.0 - 0.5) < 1e-6
    beside = np.abs((2.0 * at + 0.5) % 1.0 - 0.5) / 2.0  # from the nearer sharp end
    if wide:
        assert beside.min() > wide
        assert beside.max() < wide + 1.5 / N_RIM
    else:
        assert beside.max() < 1e-3


@pytest.mark.parametrize("closure", [PERIODIC, C0])
@pytest.mark.parametrize("begin", [0.0, 0.25, 0.31234, 1.0])
def test_a_closed_surface_that_begins_elsewhere_is_the_same_surface(begin, closure):
    fs = _side(closure)
    surf = bspline_surface(fs, begin=begin)
    assert surf.IsUPeriodic()
    assert surf.Bounds()[:2] == pytest.approx((0.0, 1.0))
    u, v = np.random.default_rng(2).uniform(0.0, 1.0, (2, 60))
    got = np.array([surf.Value(float(a), float(b)).Coord() for a, b in zip(u, v, strict=True)])
    assert np.abs(got - fs.evaluate(np.mod(u + begin, 1.0), v)).max() < 1e-9


def _between(way, hole: float, closure: str = PERIODIC
             ) -> tuple[FreeformSurface, np.ndarray, dict]:  # fmt: skip
    """A side between two ends with four corners each, the lower one at the parameters ``way``, and
    a hole of the half width ``hole`` over the line u = 0."""
    fs, u = _side(closure), np.arange(N_RIM) / N_RIM
    a = 2.0 * np.pi * np.arange(16) / 16
    V = np.concatenate([
        fs.evaluate(np.mod(way, 1.0), np.full(len(way), 1.0 / 14.0)),
        fs.evaluate(u, np.full(N_RIM, 13.0 / 14.0)),
        fs.evaluate(np.mod(hole * np.cos(a), 1.0), 0.5 + 0.15 * np.sin(a))])  # fmt: skip
    loops = []
    for first, n, corners in ((0, len(way), (0, 12, 24, 36)), (len(way), N_RIM, (6, 18, 30, 42))):
        ends = [*corners, corners[0] + n]
        loops.append([([first + i % n for i in range(p, q + 1)], 1 + k % 2)
                      for k, (p, q) in enumerate(zip(ends[:-1], ends[1:], strict=True))])
    first = len(way) + N_RIM
    loops.append([([*range(first, first + 16), first], 3)])
    return fs, V, {0: loops}


def _fits(fs: FreeformSurface) -> dict[int, tuple[str, dict]]:
    return {0: ("bspline", {"surface": fs}), **{r: ("plane", {}) for r in (1, 2, 3)}}


def test_the_seam_between_ends_with_corners_goes_past_the_holes():
    """The kernel takes the corner nearest to u = 0: with a hole on its line, another one."""
    way = np.arange(N_RIM) / N_RIM
    fs, V, loops = _between(way + 0.01, 0.005)
    assert seam_vertices(V, loops, _fits(fs), {}, {}) == {}
    fs, V, loops = _between(way + 0.01, 0.06)
    earlier = {}
    (v, u), = seam_vertices(V, loops, _fits(fs), {}, earlier).values()
    assert fs.closest(V[[v]])[0][0, 0] == pytest.approx(u)
    corners = np.r_[0.01 + 0.25 * np.arange(4), 0.125 + 0.25 * np.arange(4)]
    apart = np.abs((u - np.r_[0.0, corners] + 0.5) % 1.0 - 0.5)
    assert apart[0] > 0.06
    assert np.sort(apart)[1 if apart.min() < 1e-9 else 0] > 0.05  # (or it is one of the corners)
    # it stays there while the other corners change, and no longer than its line is free
    loops[0][1] = [([*loops[0][1][-1][0][:-1], *loops[0][1][0][0]], 1), *loops[0][1][1:-1]]
    assert seam_vertices(V, loops, _fits(fs), {}, earlier) == {0: (v, u)}
    earlier = {0: int(loops[0][0][0][0][0])}
    assert seam_vertices(V, loops, _fits(fs), {}, earlier)[0][0] != loops[0][0][0][0][0]


def test_the_seam_between_ends_with_corners_meets_each_of_them_once():
    """The lower end goes back by a tenth of the way round over the corner nearest to u = 0."""
    way = np.arange(N_RIM) / N_RIM + 0.01
    way[:6] = [0.01, 0.04, 0.0, -0.04, 0.0, 0.05]
    way[-1] = 0.93
    fs, V, loops = _between(way, 0.001)
    (_v, u), = seam_vertices(V, loops, _fits(fs), {}, {}).values()
    assert 0.05 < u < 0.92


@pytest.mark.parametrize(("first", "moves"), [(0.01, True), (0.0, False)])
def test_a_crease_has_the_seam_only_where_a_corner_is_at_it(first, moves):
    """The lower end goes back over the corner nearest to the crease. With that corner beside it
    the kernel cut a piece off a wall of a film hole (a turbine blade)."""
    way = np.arange(N_RIM) / N_RIM + first
    way[1:6] = first + np.array([0.03, -0.01, -0.05, -0.01, 0.04])
    way[-1] = first + 0.92
    fs, V, loops = _between(way, 0.001, C0)
    found = seam_vertices(V, loops, _fits(fs), {}, {})
    assert bool(found) == moves
    for _v, u in found.values():
        assert 0.05 < u < 0.92


def test_a_corner_where_an_end_turns_back_is_no_place_for_the_seam():
    """The line touches the end there, and crosses it once more beside the corner."""
    way = np.arange(N_RIM) / N_RIM
    way[1:4] = [-0.01, -0.02, 0.01]
    way[-1] = -0.03
    for closure in (PERIODIC, C0):
        fs, V, loops = _between(way + 0.01, 0.0001, closure)
        (_v, u), = seam_vertices(V, loops, _fits(fs), {}, {}).values()
        assert 0.02 < u < 0.98


def _one_whole_end(lines) -> tuple[FreeformSurface, np.ndarray, dict]:
    """A side between an end with four corners, a quarter of the way round apart, and one that is a
    single closed edge, with a hole over each of the parameters ``lines``."""
    fs, u = _side(), np.arange(N_RIM) / N_RIM
    a = 2.0 * np.pi * np.arange(16) / 16
    V = np.concatenate([fs.evaluate(u, np.full(N_RIM, 1.0 / 14.0)),
                        fs.evaluate(u, np.full(N_RIM, 13.0 / 14.0)),
                        *(fs.evaluate(np.mod(at + 0.01 * np.cos(a), 1.0), 0.5 + 0.15 * np.sin(a))
                          for at in lines)])  # fmt: skip
    lower = [([i % N_RIM for i in range(12 * k, 12 * k + 13)], 1 + k % 2) for k in range(4)]
    whole = [([*range(N_RIM, 2 * N_RIM), N_RIM], 2)]
    first = [2 * N_RIM + 16 * k for k in range(len(lines))]
    return fs, V, {0: [lower, whole, *([([*range(i, i + 16), i], 3)] for i in first)]}


def test_the_seam_from_an_end_with_corners_to_a_whole_one_goes_past_the_holes():
    """The closed edge of the other end goes to the line of a corner. Where each of them is on that
    of a hole, the seam starts between two of them."""
    lines = 0.25 * np.arange(4)
    fs, V, loops = _one_whole_end(lines[1:])
    assert seam_vertices(V, loops, _fits(fs), {}, {}) == {}
    fs, V, loops = _one_whole_end(lines)
    (v, u), = seam_vertices(V, loops, _fits(fs), {}, {}).values()
    assert v < N_RIM  # (of the end that has corners)
    assert fs.closest(V[[v]])[0][0, 0] == pytest.approx(u)
    assert np.abs((u - lines + 0.5) % 1.0 - 0.5).min() > 0.1


BOTH_ENDS = (((7.9, -5, 11), (9, 5, 13)), ((-9, -5, -1), (-2, 5, 1)), ((6, -1, 4), (9, 1, 7)))
ONE_END = (((-9, -5, -1), (-2, 5, 1)), ((-3, 3, 4), (-1, 5, 7)), ((-3, -5, 4), (-1, -3, 7)))


def _slotted(cuts=BOTH_ENDS, slant: float = 0.0, at: float = 0.0, side=None
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:  # fmt: skip
    """An elliptic bar without the boxes ``cuts``: with a step at both ends and a pocket under one
    of the steps, or with a step at one end and a pocket over each of its two sides. ``(V, T,
    labels, fits)``, its side one surface that is closed at the pocket. The boxes are turned by
    ``slant`` about the x axis of the upper end, then by ``at`` about that of the bar (degrees)."""
    from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCC.Core.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakeWire,
        BRepBuilderAPI_Transform,
    )
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakePrism
    from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Elips, gp_Pnt, gp_Trsf, gp_Vec

    ring = BRepBuilderAPI_MakeEdge(gp_Elips(gp_Ax2(gp_Pnt(), gp_Dir(0, 0, 1)), 8.0, 4.0)).Edge()
    face = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(ring).Wire()).Face()
    shape = BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, HIGH)).Shape()
    lean, turn = gp_Trsf(), gp_Trsf()
    lean.SetRotation(gp_Ax1(gp_Pnt(0, 0, HIGH), gp_Dir(1, 0, 0)), float(np.radians(slant)))
    turn.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), float(np.radians(at)))
    for a, b in cuts:
        box = BRepPrimAPI_MakeBox(gp_Pnt(*a), gp_Pnt(*b)).Shape()
        box = BRepBuilderAPI_Transform(box, turn.Multiplied(lean)).Shape()
        shape = BRepAlgoAPI_Cut(shape, box).Shape()
    handle = ShapeHandle.from_shape(shape, "slotted")
    m = tessellate(handle, 0.01, 0.1)
    V, T, labels = np.asarray(m.vertices), np.asarray(m.triangles), np.asarray(m.face_index)
    t = V[T]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    fits = {}
    for r in np.unique(labels).tolist():
        way = n[labels == r].sum(axis=0) / np.linalg.norm(n[labels == r].sum(axis=0))
        flat = BRepAdaptor_Surface(handle.index.face(handle.index.faces[r])).GetType() == 0
        fits[r] = (("plane", {"n": way, "d": float(way @ t[labels == r][0, 0])}) if flat
                   else ("bspline", {"surface": side or _side()}))  # fmt: skip
    return V, T, labels, fits


@pytest.mark.parametrize(("cuts", "planes", "edges"), [(BOTH_ENDS, 11, 27), (ONE_END, 14, 33)])
def test_a_side_whose_seam_would_cross_a_pocket_is_built_with_it_elsewhere(cuts, planes, edges):
    V, T, labels, fits = _slotted(cuts)
    assert sorted(k for k, _g in fits.values()) == ["bspline"] + ["plane"] * planes
    moved = Moved()
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=0.01, moved=moved)
    assert solid is not None, info
    assert len(moved.seams) == 1
    assert len(solid.index.faces) == planes + 1
    assert len(solid.index.edges) == edges  # (the borders of pockets and of the ends are whole)
    assert volume(solid) == pytest.approx(
        float(np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]])).sum() / 6.0),
        rel=2e-3)  # fmt: skip


@pytest.mark.parametrize(("slant", "at"), [(-15.0, 80.0), (-25.0, 160.0), (15.0, 240.0)])
def test_the_edge_of_a_whole_end_begins_on_no_line_that_the_other_end_passes_twice(slant, at):
    """A slanted slot in the upper end, over the corner nearest to the start of the lower edge. The
    kernel closed the side there at once: 0.008 mm^2 of a wall of 3850 (a turbine blade)."""
    V, T, labels, fits = _slotted((((1, -1, 9), (10, 1, 15)),), slant, at)
    assert sorted(k for k, _g in fits.values()) == ["bspline"] + ["plane"] * 6
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=0.01)
    assert solid is not None, info
    assert closure_report(solid).free_edges == ()
    assert len(solid.index.faces) == 7
    assert volume(solid) == pytest.approx(
        float(np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]])).sum() / 6.0),
        rel=2e-3)  # fmt: skip


@pytest.mark.parametrize("lean_mm", [-1e-6, -4e-6])
def test_the_seam_of_a_side_does_not_run_along_that_of_a_straight_slot(lean_mm):
    """The lines of the surface lean by so much over the 2.5 mm of the slot: the corner nearest to
    the start had the other one of the same side nearly on its line, and no face was made."""
    slot, girth = ((0.5, -1, -2.5), (12, 1, 2.5)), 2.0 * np.pi * np.sqrt(40.0)
    side = _side(begin=0.6468, lean=lean_mm / 2.5 / girth)
    V, T, labels, fits = _slotted((slot,), at=200.0, side=side)
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=0.01)
    assert solid is not None, info
    assert closure_report(solid).free_edges == ()
    assert analyzer_report(solid).valid
    assert len(solid.index.faces) == 7


@pytest.mark.parametrize(("beside", "chosen"), [(0.0, False), (2e-7, False), (2e-6, True),
                                                (2e-4, True), (2e-3, False)])  # fmt: skip
def test_the_seam_goes_on_no_line_that_passes_a_corner_of_the_other_end_closely(beside, chosen):
    """The edge of a whole end begins so many turns beside the line of a corner: the solid was open
    along that edge. Nearer than 1e-6 it is moved to the line (``rim_starts``)."""
    t = 2.0 * np.pi * np.arange(72) / 72
    low = np.c_[4.0 * np.cos(t), 4.0 * np.sin(t), 0.0 * t]
    t = t + 2.0 * np.pi * beside
    V = np.concatenate([low, np.c_[4.0 * np.cos(t), 4.0 * np.sin(t), 0.0 * t + 9.0]])
    ring, top = [*range(72), 0], [72, *range(143, 71, -1)]
    loops = {0: [[(ring[:31], 1), (ring[30:], 2)], [(top, 3)]]}
    fits = {0: ("cylinder", {"p0": np.zeros(3), "a": np.array([0.0, 0, 1]), "R": 4.0})}
    fits |= {r: ("plane", {}) for r in (1, 2, 3)}
    out = seam_vertices(V, loops, fits, {}, {})
    assert [v for v, _u in out.values()] == ([30] if chosen else [])


def _tube_into_a_side() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """The same bar with a blind hole from its side: an elliptic one of 3 x 1 mm whose floor is a
    roof, so that its wall has two corners there. ``(V, T, labels, fits)``: region 0 is the side of
    the bar, region 1 the wall of the hole."""
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCC.Core.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakePolygon,
        BRepBuilderAPI_MakeWire,
    )
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Elips, gp_Pnt, gp_Vec

    def rod(axes, a: float, b: float, way):
        ring = BRepBuilderAPI_MakeEdge(gp_Elips(axes, a, b)).Edge()
        face = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(ring).Wire()).Face()
        return BRepPrimAPI_MakePrism(face, gp_Vec(*way)).Shape()

    bar = rod(gp_Ax2(gp_Pnt(), gp_Dir(0, 0, 1)), 8.0, 4.0, (0, 0, HIGH))
    across = gp_Ax2(gp_Pnt(2, 1, 6), gp_Dir(0, 1, 0), gp_Dir(1, 0, 0))
    roof = BRepBuilderAPI_MakePolygon(gp_Pnt(-1, 1, 5), gp_Pnt(5, 1, 5), gp_Pnt(2, 2, 5), True)
    roof = BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(roof.Wire()).Face(), gp_Vec(0, 0, 2))
    hole = BRepAlgoAPI_Cut(rod(across, 1.5, 0.5, (0, 6, 0)), roof.Shape()).Shape()
    handle = ShapeHandle.from_shape(BRepAlgoAPI_Cut(bar, hole).Shape(), "drilled")
    m = tessellate(handle, 0.01, 0.1)
    V, T, faces = np.asarray(m.vertices), np.asarray(m.triangles), np.asarray(m.face_index)
    t = V[T]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    shape, turn = np.array([1.5 / 8.0, 0.5 / 4.0, 0.5]), np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
    side = _side()  # (the hole's wall is the bar's side, smaller and turned)
    wall = replace(side, poles=side.poles * shape @ turn + [2, 0, 6],
                   seed_xyz=side.seed_xyz * shape @ turn + [2, 0, 6], cache={})  # fmt: skip
    fits, labels, flat = {}, np.zeros(len(T), int), 2
    for f in np.unique(faces).tolist():
        own = faces == f
        way = n[own].sum(axis=0) / np.linalg.norm(n[own].sum(axis=0))
        if np.abs(n[own] / np.linalg.norm(n[own], axis=1)[:, None] - way).max() < 1e-6:
            fits[flat], labels[own] = ("plane", {"n": way, "d": float(way @ t[own][0, 0])}), flat
            flat += 1
        else:
            labels[own] = np.ptp(t[own][..., 2]) < 2.0
    fits |= {0: ("bspline", {"surface": side}), 1: ("bspline", {"surface": wall})}
    return V, T, labels, fits


def test_a_tube_that_opens_into_a_side_does_not_say_where_the_seam_of_it_goes():
    """The wall of the hole has its seam at a corner of its floor. The bar's seam was put on the
    line of that point, across the hole."""
    V, T, labels, fits = _tube_into_a_side()
    assert sorted(k for k, _g in fits.values()) == ["bspline"] * 2 + ["plane"] * 4
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=0.01)
    assert solid is not None, info
    assert len(solid.index.faces) == 6
    # two ends of the bar, the rim of the hole, its floor of two arcs and a ridge, and two seams
    assert len(solid.index.edges) == 8
    assert volume(solid) == pytest.approx(
        float(np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]])).sum() / 6.0),
        rel=2e-3)  # fmt: skip


def _notched(kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """A round bar, or the elliptic one, with a notch in its side that comes down from the top and
    ends in one point of the lower rim. ``(V, T, labels, fits)``: region 0 is the side."""
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
    from OCC.Core.BRepBuilderAPI import (
        BRepBuilderAPI_MakeEdge,
        BRepBuilderAPI_MakeFace,
        BRepBuilderAPI_MakePolygon,
        BRepBuilderAPI_MakeWire,
    )
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism
    from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Elips, gp_Pnt, gp_Vec

    a, b = (8.0, 4.0) if kind == "bspline" else (5.0, 5.0)
    ring = BRepBuilderAPI_MakeEdge(gp_Elips(gp_Ax2(gp_Pnt(), gp_Dir(0, 0, 1)), a, b)).Edge()
    face = BRepBuilderAPI_MakeFace(BRepBuilderAPI_MakeWire(ring).Wire()).Face()
    bar = BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, HIGH)).Shape()
    ends = [(a + 1, 0, -3), (a + 9, 5, -3), (a + 9, -5, -3)]  # a sharp edge through (a, 0, 0)
    wedge = BRepBuilderAPI_MakePolygon(*(gp_Pnt(*p) for p in ends), True)
    wedge = BRepBuilderAPI_MakeFace(wedge.Wire()).Face()
    wedge = BRepPrimAPI_MakePrism(wedge, gp_Vec(-8, 0, 24)).Shape()
    handle = ShapeHandle.from_shape(BRepAlgoAPI_Cut(bar, wedge).Shape(), "notched")
    m = tessellate(handle, 0.01, 0.1)
    V, T, faces = np.asarray(m.vertices), np.asarray(m.triangles), np.asarray(m.face_index)
    t = V[T]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    fits, labels = {}, np.zeros(len(T), int)
    for f in np.unique(faces).tolist():
        own = faces == f
        way = n[own].sum(axis=0) / np.linalg.norm(n[own].sum(axis=0))
        if np.abs(n[own] / np.linalg.norm(n[own], axis=1)[:, None] - way).max() < 1e-6:
            labels[own] = len(fits) + 1
            fits[len(fits) + 1] = ("plane", {"n": way, "d": float(way @ t[own][0, 0])})
    round_ = {"p0": np.zeros(3), "a": np.array([0.0, 0.0, 1.0]), "R": a}
    fits[0] = (kind, {"surface": _side()} if kind == "bspline" else round_)
    return V, T, labels, fits


@pytest.mark.parametrize("kind", ["cylinder", "bspline"])
def test_a_wall_whose_ends_touch_in_a_point_is_built_without_a_seam(kind):
    """One border: down one side of the notch, round the lower rim, and up the other side of it."""
    V, T, labels, fits = _notched(kind)
    assert len(fits) == 5
    borders = region_borders(T, labels)[0][0]
    a, b = ({h[0] for h in loop} for loop in borders)
    assert len(a & b) == 1
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=0.01)
    assert solid is not None, info
    assert analyzer_report(solid).valid
    assert closure_report(solid).free_edges == ()
    assert len(solid.index.faces) == 5
    assert len(solid.index.edges) == 7
    assert volume(solid) == pytest.approx(
        float(np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]])).sum() / 6.0),
        rel=2e-3)  # fmt: skip
