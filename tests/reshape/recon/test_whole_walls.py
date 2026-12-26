"""One smooth face of a part, one surface: film holes on an exact mesh, a wall that changes its
outline, and walls with triangles on them that are another face's."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from reshape.recon import fits as F
from reshape.recon import groupspline, segment, workclock
from reshape.recon.bsurface import PERIODIC
from reshape.recon.exactsplit import LEVELS
from reshape.recon.harmonic import harmonic
from reshape.recon.meshctx import MeshCtx
from reshape.recon.meshgraph import build_edge_table
from reshape.recon.sections import fit_sections, folded_at
from reshape.recon.segment import SHOWN, SegParams, group_regions, primitive_median, shows_exact
from reshape.recon.slicing import (
    BRIDGED,
    ROUND,
    RULED,
    SPAN,
    SURE,
    _joined,
    _Pieces,
    _Station,
    cut_sections,
    tube_body,
)
from reshape.recon.spanaxis import round_axis, ruled_axis, span_axis
from reshape.recon.tube import tube_topology

TAU = 0.05


def _rows(n: int, rows: int) -> np.ndarray:
    """The triangles between ``rows + 1`` closed rows of ``n`` points."""
    j, k = (x.ravel() for x in np.meshgrid(np.arange(rows) * n, np.arange(n), indexing="ij"))
    a, b = j + k, j + (k + 1) % n
    return np.concatenate([np.c_[a, b, b + n], np.c_[a, b + n, a + n]])


# -- a film hole ----------------------------------------------------------------------------------
def _film_hole(n: int = 24, rows: int = 6):
    """The wall of a hole 1 mm wide, round at one end, a flared rounded rectangle at the other."""
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    c, s, V = np.cos(a), np.sin(a), []
    for h in np.linspace(0.0, 1.0, rows + 1):
        p, wide = 2.0 + 4.0 * h, max(0.0, h - 0.3) ** 2
        r = 0.5 * (np.abs(c) ** p + np.abs(s) ** p) ** (-1.0 / p)
        V.append(np.c_[r * c * (1.0 + 1.2 * wide), r * s * (1.0 + 0.5 * wide) + 0.3 * h,
                       np.full(n, 2.0 * h)])  # fmt: skip
    return np.concatenate(V), _rows(n, rows)


def _strip(columns: int = 12, rows: int = 3):
    """A third of a cylinder of radius 2, 5 mm long, beside it: a face of the part that the
    vertices lie on."""
    a, z = np.meshgrid(np.linspace(0.0, 2.0, columns + 1), np.linspace(0.0, 5.0, rows + 1),
                       indexing="ij")  # fmt: skip
    V = np.stack([20.0 + 2.0 * np.cos(a), 2.0 * np.sin(a), z], axis=-1).reshape(-1, 3)
    i, j = (x.ravel() for x in np.meshgrid(np.arange(columns), np.arange(rows), indexing="ij"))
    k = i * (rows + 1) + j
    return V, np.concatenate([np.c_[k, k + rows + 1, k + rows + 2], np.c_[k, k + rows + 2, k + 1]])


def test_a_film_hole_of_an_exact_mesh_is_one_face():
    """Cylinders and planes hold it as well, piece by piece, to 0.005 mm for the most part: there
    were ten. But the cylinder beside it shows that the vertices are on the part to 0.0001 mm."""
    (V, T), (P, tri) = _film_hole(), _strip()
    table = build_edge_table(np.concatenate([V, P]), np.concatenate([T, tri + len(V)]))
    got = group_regions(table, np.zeros(len(table.tri), bool),
                        SegParams(tau_mm=TAU, facet_cap_mm=0.004))  # fmt: skip
    hole = np.unique(got.labels[: len(T)])
    assert len(hole) == 1
    assert got.types[int(hole[0])] == "bspline"
    assert got.fits[int(hole[0])].max_resid < 0.01
    assert got.types[int(got.labels[-1])] == "cylinder"


def _hole_fit(monkeypatch, fold: bool, sections: bool = True):
    """The film hole's surface where the map gives one closer to the vertices than its sections
    do, with or without a ``fold``."""
    V, T = _film_hole()
    table = build_edge_table(V, T)
    real = groupspline._map_tube

    def mapped(*args):
        res = real(*args)
        s = res.surface
        poles = s.poles.copy()
        k = poles.shape[1] // 2
        if fold:  # two rows of poles change places
            poles[:, [k, k + 1]] = poles[:, [k + 1, k]]
        return replace(res, max_resid=0.0, surface=replace(s, poles=poles, cache={}))

    monkeypatch.setattr(groupspline, "_map_tube", mapped)
    if not sections:
        monkeypatch.setattr("reshape.recon.sections.fit_sections", lambda *_a, **_k: None)
    fit, _res = groupspline.tube_fit(MeshCtx(table, 0.004), table, np.arange(len(T)),
                                     SegParams(tau_mm=TAU, facet_cap_mm=0.004))  # fmt: skip
    return fit.params["surface"]


def test_a_folded_surface_gives_way_to_the_one_of_the_sections(monkeypatch):
    """However close to the vertices it is: over the slanted ends of three film holes it lay in
    pleats, and no trimming curve could follow the rim."""
    with monkeypatch.context() as m:
        s = _hole_fit(m, fold=False)
        assert s.method == "tube"
        assert not len(folded_at(s, 0.0, 1.0))
    with monkeypatch.context() as m:
        s = _hole_fit(m, fold=True)
        assert s.method == "sections"
        assert not len(folded_at(s, 0.0, 1.0))
    s = _hole_fit(monkeypatch, fold=True, sections=False)  # (for want of another)
    assert s.method == "tube"
    assert len(folded_at(s, 0.0, 1.0))


def test_sections_are_cut_another_way_only_where_nothing_holds_the_wall_yet(monkeypatch):
    """Each way takes the work of five surfaces: a combustor whose walls the map holds had none left
    for its last groups."""
    asked = []
    monkeypatch.setattr("reshape.recon.sections.fit_sections",
                        lambda *_a, along, **_k: asked.append(along))  # fmt: skip
    V, T = _film_hole()
    table = build_edge_table(V, T)
    args = (MeshCtx(table, 0.004), table, np.arange(len(T)),
            SegParams(tau_mm=TAU, facet_cap_mm=0.004))  # fmt: skip
    assert groupspline.tube_fit(*args) is not None
    monkeypatch.setattr(groupspline, "_map_tube", lambda *_a: None)
    assert groupspline.tube_fit(*args) is None
    assert asked == [(SPAN,), (SPAN, RULED, ROUND)]


def _faces(noise: float, normal=None):
    """The cylinder, or a plane across ``normal``, with ``noise``: ``(ctx, faces)``."""
    V, T = _strip()
    if normal is not None:
        n = np.asarray(normal) / np.linalg.norm(normal)
        V = V - np.outer(V @ n, n)
    V = V + np.random.default_rng(1).normal(0.0, noise, V.shape) if noise else V
    ctx, reg = MeshCtx(build_edge_table(V, T), 0.004), np.arange(len(T))
    kind = "cylinder" if normal is None else "plane"
    fit = F.fit_type(kind, *ctx.region_data(reg)[1:])
    return ctx, [(reg, kind, fit)]


def test_what_shows_that_the_vertices_of_a_mesh_lie_on_the_part():
    assert shows_exact(*_faces(0.0), TAU)
    assert shows_exact(*_faces(0.0, (1.0, 2.0, 3.0)), TAU)
    assert not shows_exact(*_faces(0.001), TAU)  # a scan
    # flat however its coordinates were rounded
    assert not shows_exact(*_faces(0.0, (0.0, 0.0, 1.0)), TAU)
    # a few vertices are on some surface by chance
    ctx, [(_reg, kind, fit)] = _faces(0.0)
    few = np.flatnonzero((ctx.T < 16).all(axis=1))
    assert 5 < len(np.unique(ctx.T[few])) < 5 + SHOWN
    assert fit.max_resid < LEVELS[0] * TAU
    assert not shows_exact(ctx, [(few, kind, fit)], TAU)


def test_a_primitive_of_an_exact_mesh_is_as_exact_as_the_others():
    assert primitive_median(1e-4, TAU) == pytest.approx(0.1 * TAU)
    assert primitive_median(1e-4, TAU, exact=True) == pytest.approx(0.02 * TAU)
    # where the one surface itself is no closer the primitives need not be
    assert primitive_median(0.01, TAU, exact=True) == primitive_median(0.01, TAU) > 0.01


def _blended(rows: int = 5):
    """A flat strip that goes over into a cylinder of radius 8 through a blend of four facets, its
    vertices up to 0.0009 mm off, as those of a finite-element mesh are."""
    turn = np.radians(np.r_[np.zeros(6), 2.0, 5.0, 7.0, 6.0, np.full(9, 5.0)])
    size = np.r_[np.full(6, 2.0), np.full(4, 0.6), np.full(9, 16.0 * np.sin(np.radians(2.5)))]
    way = np.cumsum(turn) - 0.5 * turn
    p = np.vstack([[0.0, 0.0], np.cumsum(size[:, None] * np.c_[np.cos(way), np.sin(way)], axis=0)])
    n, z = len(p), np.linspace(0.0, 6.0, rows + 1)
    V = np.c_[np.tile(p, (len(z), 1)), np.repeat(z, n)]
    V[:, :2] += np.random.default_rng(3).uniform(-9e-4, 9e-4, (len(V), 2))
    j, i = (x.ravel() for x in np.meshgrid(np.arange(rows), np.arange(n - 1), indexing="ij"))
    a = j * n + i
    return V, np.concatenate([np.c_[a, a + 1, a + n + 1], np.c_[a, a + n + 1, a + n]])


def _one_surface(off: float):
    """The fit of a surface that is up to ``off`` away from its group."""
    fit = F.Fit("bspline", {"surface": None}, off, 0.1 * off)
    return lambda *_args: (fit, SimpleNamespace(median_resid=5e-4, split_u=None))


@pytest.mark.parametrize(("off", "faces"), [(0.015, {"plane", "cylinder"}), (0.0005, {"bspline"})])
def test_exact_faces_of_most_of_a_group_are_not_given_up_for_a_surface_that_misses_it(
        monkeypatch, off, faces):  # fmt: skip
    """One surface of the whole group is the face only if it is as close as a face is."""
    (V, T), (W, S) = _blended(), _strip()
    n = len(T)
    table = build_edge_table(np.r_[V, W], np.r_[T, S + len(V)])
    monkeypatch.setattr(segment, "_freeform", _one_surface(off))
    got = group_regions(table, np.zeros(len(table.tri), bool),
                        SegParams(tau_mm=TAU, facet_cap_mm=0.01))  # fmt: skip
    assert {got.types[k] for k in np.unique(got.labels[:n]).tolist()} == faces
    assert got.types[int(got.labels[-1])] == "cylinder"  # (what shows the mesh to be exact)


def test_every_group_has_a_surface_before_more_exact_faces_are_sought(monkeypatch):
    """The search takes the work of many groups. It has half of what is left then; the rest is for
    what joins the groups."""
    (V, T), (U, R), (W, S) = _blended(6), _blended(5), _strip()
    table = build_edge_table(np.r_[V, U + 100.0, W], np.r_[T, R + len(V), S + len(V) + len(U)])
    split, calls = segment._split_group, []

    def seen(ctx, tris, params, rng, deadline, *args, rest, **kwargs):
        calls.append((len(tris), rest, deadline - workclock.now()))
        return split(ctx, tris, params, rng, deadline, *args, rest=rest, **kwargs)

    monkeypatch.setattr(segment, "_split_group", seen)
    monkeypatch.setattr(segment, "_freeform", _one_surface(0.015))
    group_regions(table, np.zeros(len(table.tri), bool), SegParams(tau_mm=TAU, facet_cap_mm=0.01))
    assert [c[:2] for c in calls] == [(len(T), 0.0), (len(R), 0.0), (len(T), 0.5), (len(R), 0.5)]
    assert calls[2][2] < 0.5 * calls[1][2]


# -- a wall that changes its outline --------------------------------------------------------------
def _root(n: int = 160, rows: int = 24, high: float = 24.0):
    """The root of a blade: a rounded rectangle, cut slantwise, that becomes a cambered drop with
    two notches in its end that reach down over more than half of the height."""
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    c, s = np.cos(a), np.sin(a)
    r = ((np.abs(c) / 9.0) ** 8 + (np.abs(s) / 5.0) ** 8) ** -0.125
    low = np.c_[r * c, r * s]
    top = np.c_[8.0 * c, 2.2 * s * (1.0 + 0.55 * c) + 1.6 * (1.0 - c * c)]
    end = np.full(n, high)
    for at in (0.5 * np.pi, 1.45 * np.pi):
        d = np.abs((a - at + np.pi) % (2.0 * np.pi) - np.pi) / (2.0 * np.pi)
        end -= 0.3 * high * (1.0 + np.tanh((0.1 - d) / 0.012))
    V = []
    for h in np.linspace(0.0, 1.0, rows + 1):
        z = (1.0 - h) * 0.35 * low[:, 0] + h * end
        w = np.clip((z - 2.0) / (high - 3.0), 0.0, 1.0)
        w = (w * w * (3.0 - 2.0 * w))[:, None]
        V.append(np.c_[(1.0 - w) * low + w * top, z])
    return np.concatenate(V), _rows(n, rows)


def test_a_root_that_becomes_an_airfoil_between_notches_is_one_surface():
    """The two axes a wall was cut across before give none: the ends overlap along the first, and
    no corner and no end is one and the same in all the sections across the second."""
    P, tri = _root()
    a, b, holes = tube_topology(P, tri)
    assert span_axis(P, a, b) is None
    assert ruled_axis(P, tri, a, b) is not None
    assert abs(round_axis(P, tri, a, b)[2]) > 0.999
    assert fit_sections(P, tri, a, b, holes, TAU, along=(SPAN, RULED)) is None
    # beside the notches a plane across the third meets the wall in two pieces
    body = tube_body(P, tri, a, b, holes, ROUND)
    secs, _outward = cut_sections(body, np.linspace(body.lo, body.hi, 12), 0.01)
    gaps = [int(((sc.on == BRIDGED) & (np.roll(sc.on, 1) != BRIDGED)).sum()) for sc in secs]
    assert min(gaps) == 0
    assert max(gaps) == 2
    res = fit_sections(P, tri, a, b, holes, TAU)
    assert res is not None
    assert res.max_resid <= TAU
    assert res.surface.closure == PERIODIC


def _circle(r: float, first: float, last: float, n: int = 60) -> np.ndarray:
    a = np.radians(np.linspace(first, last, n))
    return r * np.column_stack([np.cos(a), np.sin(a)])


def test_the_pieces_of_a_section_are_joined_in_the_order_of_the_next_section():
    """However they are numbered; their gaps are no data."""
    near = _Station(1.0, _circle(5.0, 0.0, 357.0, 120), np.full(120, SURE), np.zeros(120), 1.0)
    arcs = [_circle(5.1, *ends) for ends in ((200.0, 330.0), (10.0, 80.0), (100.0, 190.0))]
    st = _Pieces(2.0, arcs, [np.full(60, SURE)] * 3, [np.full(60, 0.001)] * 3)
    got = _joined(st, near)
    assert got.h == 2.0
    assert (got.on == BRIDGED).sum() == 3
    at = np.degrees(np.arctan2(*got.Q[got.on == SURE].T[::-1])) % 360.0
    assert (np.diff(np.roll(at, -int(at.argmin()))) > 0.0).all()
    # facets that face the axis: the other way round
    inside = _joined(_Pieces(2.0, [Q[::-1] for Q in arcs], st.on, st.noise),
                     _Station(near.h, near.Q, near.on, near.noise, -1.0))  # fmt: skip
    assert np.allclose(np.sort(inside.Q, axis=0), np.sort(got.Q, axis=0))
    # one that lies across the next section is passed by it nowhere
    across = np.column_stack([np.linspace(4.0, 6.0, 60), np.full(60, 0.2)])
    assert _joined(_Pieces(2.0, [*arcs, across], [np.full(60, SURE)] * 4,
                           [np.zeros(60)] * 4), near) is None  # fmt: skip


def _oval(n: int = 90, rows: int = 10, turn: float = 0.0):
    """An elliptic duct 20 mm long, its rows turned against the axis by ``turn``."""
    a = turn + np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    V = [np.c_[6.0 * np.cos(a), 4.0 * np.sin(a), np.full(n, h)]
         for h in np.linspace(0.0, 20.0, rows + 1)]  # fmt: skip
    return np.concatenate(V), _rows(n, rows)


def test_the_harmonic_parameter_does_not_depend_on_where_a_section_begins():
    P, tri = _oval()
    body = tube_body(P, tri, *tube_topology(P, tri))
    secs, _outward = cut_sections(body, np.linspace(body.lo, body.hi, 7), 0.01)
    rolled = []
    for k, sc in enumerate(secs):
        turn = (17 * k) % len(sc.u)
        rolled.append(replace(sc, xyz=np.roll(sc.xyz, -turn, axis=0), u=np.arange(len(sc.u))))
    place = []
    for sc in harmonic(rolled):
        assert sc.u[0] == 0.0
        assert (np.diff(sc.u) > 0.0).all()
        assert sc.u[-1] < 1.0
        assert not sc.corner
        assert (sc.on == SURE).all()
        assert len(sc.on) == len(sc.u) == len(sc.xyz)
        t = np.arctan2(sc.xyz[:, 1] / 4.0, sc.xyz[:, 0] / 6.0)
        place.append(np.exp(1j * (t - 2.0 * np.pi * np.sign(body.axis[2]) * sc.u)))
    # the same u above the same point of the outline: the lines of constant u run straight up
    first = place[0].mean()
    for p in place:
        assert np.abs(np.angle(p.mean() / first)) < 0.01


# -- triangles that are another face's -------------------------------------------------------------
def test_a_wall_is_not_fitted_to_the_triangles_of_another_face():
    """A band along the duct, 0.3 mm out of it: with it as data no surface is within the tolerance
    and smooth; without it, one that is as simple as the duct, and it is not judged by the band."""
    P, tri = _oval(rows=20)
    k = np.arange(len(P)) % 90
    band = (k > 20) & (k < 25) & (P[:, 2] > 4.0) & (P[:, 2] < 16.0)
    P[band, :2] *= 1.0 + 0.3 / np.linalg.norm(P[band, :2], axis=1)[:, None]
    sure = ~band[tri].any(axis=1)
    topo = tube_topology(P, tri)
    res = fit_sections(P, tri, *topo, TAU, sure=sure)
    assert res is not None
    assert res.max_resid <= 0.5 * TAU
    off = np.abs(res.surface.distance(P))
    assert off[~band].max() <= 0.5 * TAU
    assert off[band].min() > 0.25
    pulled = fit_sections(P, tri, *topo, TAU)
    assert pulled is None or pulled.surface.poles[..., 0].size > 2 * res.surface.poles[..., 0].size
