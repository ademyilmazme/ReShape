"""The groups and the surfaces of large walls: gaps in creases, scraps, foreign spots."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from reshape.recon import gaps, segment, walls, workclock
from reshape.recon.meshctx import MeshCtx
from reshape.recon.meshgraph import build_edge_table, edges_of, members
from reshape.recon.precision import precision
from reshape.recon.segment import SegParams, group_regions

CAP = 0.01


def _sheet(nx: int, ny: int, height=lambda x, y: 0.0 * x, step: float = 1.0):
    """``nx`` by ``ny`` squares of two triangles each, triangles ``2 k`` and ``2 k + 1`` of the
    square ``k = i ny + j``."""
    x, y = np.meshgrid(np.arange(nx + 1.0) * step, np.arange(ny + 1.0) * step, indexing="ij")
    V = np.stack([x, y, height(x, y)], axis=-1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    a = (i * (ny + 1) + j).ravel()
    T = np.stack([np.stack([a, a + ny + 1, a + ny + 2], 1), np.stack([a, a + ny + 2, a + 1], 1)], 1)
    return V, T.reshape(-1, 3)


def _duct(rows: int = 40, around: int = 72, spot: bool = False):
    """A duct without a simple shape: ellipses that turn and grow along it, closed round, with a
    chord error of less than 0.01 mm; ``spot``: one of its vertices stands 2 mm out of it."""
    t = np.linspace(0.0, 2.0 * np.pi, around, endpoint=False)
    rings = []
    for z in np.linspace(0.0, 1.0, rows):
        a, b, turn = 5.0 + 2.0 * z, 4.0 + np.sin(2.0 * z), 0.8 * z
        x, y = a * np.cos(t), b * np.sin(t)
        rings.append(np.column_stack([x * np.cos(turn) - y * np.sin(turn),
                                      x * np.sin(turn) + y * np.cos(turn),
                                      np.full(around, 30.0 * z)]))  # fmt: skip
    V = np.array(rings)
    if spot:
        V[rows // 2, 20, :2] *= 1.4
    i, j = np.meshgrid(np.arange(rows - 1), np.arange(around), indexing="ij")
    p, q = i * around + j, i * around + (j + 1) % around
    T = np.stack([np.stack([p, q, q + around], -1), np.stack([p, q + around, p + around], -1)], 2)
    return V.reshape(-1, 3), T.reshape(-1, 3)


# -- questions about a few triangles of a large mesh --------------------------------------------
def test_edges_of_a_few_triangles_are_those_of_a_pass_over_the_mesh():
    V, T = _sheet(7, 5)
    table = build_edge_table(V, T)
    rng = np.random.default_rng(3)
    of, ctx = edges_of(table.tri, len(T)), MeshCtx(table, CAP)
    for n in (1, 2, 9, 40, len(T)):
        tris = np.sort(rng.choice(len(T), n, replace=False))
        inside = np.isin(table.tri, tris)
        assert np.array_equal(np.unique(of(tris)), np.flatnonzero(inside.any(axis=1)))
        assert np.array_equal(ctx.inner_edges(tris), np.flatnonzero(inside.all(axis=1)))


def test_members_are_the_triangles_of_every_region():
    labels = np.array([4, 0, 4, 7, 0, 4, -1])
    got = members(labels, also=[7, 9])
    assert sorted(got) == [-1, 0, 4, 7, 9]
    for r, tris in got.items():
        assert np.array_equal(tris, np.flatnonzero(labels == r))


def test_the_pieces_of_a_region_are_connected_over_the_edges_that_are_allowed():
    V, T = _sheet(4, 1)
    table = build_edge_table(V, T)
    ctx = MeshCtx(table, CAP)
    tris = np.array([0, 1, 2, 3, 6, 7])  # the squares 0, 1 and 3
    assert ctx.pieces(tris).tolist() == [0, 0, 0, 0, 1, 1]
    across = ~(np.isin(table.tri, [0, 1]).any(axis=1) & np.isin(table.tri, [2, 3]).any(axis=1))
    assert ctx.pieces(tris, across).tolist() == [0, 0, 1, 1, 2, 2]
    assert ctx.pieces(tris[:0]).tolist() == []


# -- the precision of a mesh ---------------------------------------------------------------------
def _facets(flat: int, noise: float, bent: float, normal=(0.3, 0.5, 0.8)):
    """Twenty facets of 60 triangles that bend by ``bent`` and ``flat`` flat ones of 20, all with
    ``noise``: ``(V, T, facet, size)``."""
    rng = np.random.default_rng(0)
    n = np.asarray(normal) / np.linalg.norm(normal)
    a = np.cross(n, [1.0, 0.0, 0.0] if abs(n[0]) < 0.9 else [0.0, 1.0, 0.0])
    a /= np.linalg.norm(a)
    b, V, T, facet, size = np.cross(n, a), [], [], [], []
    for k in range(20 + flat):
        long = k < 20
        P, tri = _sheet(30, 1) if long else _sheet(5, 2)
        w = 4.0 * bent * (P[:, 0] / 30.0) * (1.0 - P[:, 0] / 30.0) if long else np.zeros(len(P))
        w = w + rng.uniform(-noise, noise, len(P))
        T.append(tri + sum(map(len, V)))
        V.append(P[:, :1] * a + P[:, 1:2] * b + (w + 7.0 * k)[:, None] * n)
        facet += [k] * len(tri)
        size.append(len(tri))
    return np.concatenate(V), np.concatenate(T), np.array(facet), np.array(size)


def test_facets_that_bend_with_a_fine_wall_do_not_tell_the_precision_of_the_mesh():
    assert precision(*_facets(30, 1e-5, 0.01)) < 1.5e-5
    # too few flat facets that could tell: the typical large one, as before
    assert precision(*_facets(4, 1e-5, 0.01)) > 1e-3


def test_facets_along_a_coordinate_plane_do_not_tell_the_precision():
    """Rounded coordinates are the same there: flat whatever the vertices' noise."""
    V, T, facet, size = _facets(30, 0.0, 0.01, normal=(0.0, 0.0, 1.0))
    assert precision(V, T, facet, size) > 1e-3


def test_strips_of_two_lines_do_not_tell_the_precision():
    """Of a hole in several rows: the rounded points of each line are one above the other."""
    V, T, facet, size = _facets(0, 0.0, 0.01)
    for k in range(30):
        a = 0.2 * k
        at = np.array([[np.cos(a), np.sin(a)], [np.cos(a + 0.2), np.sin(a + 0.2)]]).round(3)
        P = np.array([[*xy, z] for z in range(9) for xy in 5.0 * at]) + [40.0, 0.0, 0.0]
        i = 2 * np.arange(8)[:, None]
        tri = np.concatenate([i + [0, 1, 3], i + [0, 3, 2]])
        T = np.concatenate([T, tri + len(V)])
        V = np.concatenate([V, P])
        facet, size = np.r_[facet, np.full(16, 20 + k)], np.r_[size, 16]
    assert precision(V, T, facet, size) > 1e-3


# -- the smooth groups of a large wall -----------------------------------------------------------
def test_two_faces_joined_by_a_gap_in_their_crease_are_two_parts(monkeypatch):
    monkeypatch.setattr(gaps, "PART", 20)
    V, T = _sheet(120, 60)
    table = build_edge_table(V, T)
    left = V[T].mean(axis=1)[:, 0] < 60.0
    crease = left[table.tri[:, 0]] != left[table.tri[:, 1]]
    crease[np.flatnonzero(crease)[20]] = False  # one of its sixty edges was not found
    part = gaps.parted(table, np.arange(len(T)), crease, edges_of(table.tri, len(T)))
    assert len(np.unique(part)) == 2
    assert (part[left] == part[0]).sum() > 0.99 * left.sum()  # (they part near the gap)
    # half of the crease missing: that is no crease between two faces
    crease[np.flatnonzero(crease)[:30]] = False
    part = gaps.parted(table, np.arange(len(T)), crease, edges_of(table.tri, len(T)))
    assert len(np.unique(part)) == 1


def test_a_crumb_between_false_creases_is_no_part(monkeypatch):
    monkeypatch.setattr(gaps, "PART", 20)
    V, T = _sheet(20, 10)
    table = build_edge_table(V, T)
    few = np.zeros(len(T), bool)
    few[[210, 211, 212, 213]] = True
    rim = np.flatnonzero(few[table.tri[:, 0]] != few[table.tri[:, 1]])
    crease = np.zeros(len(table.tri), bool)
    crease[rim[1:]] = True
    part = gaps.parted(table, np.arange(len(T)), crease, edges_of(table.tri, len(T)))
    assert len(np.unique(part)) == 1


def test_a_scrap_that_lies_on_the_wall_goes_back_to_it(monkeypatch):
    """False creases about one triangle in a wall of 800; with 50 000 more groups than the wall's
    (their pairs do not fit into 32 bits)."""
    monkeypatch.setattr(gaps, "WALL", 500)
    V, T = _sheet(20, 20)
    apart, far = _sheet(1, 25_000)
    V, T = np.concatenate([V, apart + [100.0, 0.0, 0.0]]), np.concatenate([T, far + len(V)])
    table = build_edge_table(V, T)
    cut = (table.tri >= 800).all(axis=1) | np.isin(table.tri, [410]).any(axis=1)
    group = gaps.smooth_groups(table, cut, np.ones(len(T), bool), CAP,
                               edges_of(table.tri, len(T)))  # fmt: skip
    assert len(np.unique(group[:800])) == 1
    assert int(group.max()) + 1 == 1 + 50_000
    # the mesh's chord error unknown: the creases stay as they are
    group = gaps.smooth_groups(table, cut, np.ones(len(T), bool), None,
                               edges_of(table.tri, len(T)))  # fmt: skip
    assert int(group.max()) + 1 == 2 + 50_000


def test_a_facet_far_off_its_chord_is_not_on_the_smooth_face_beside_it():
    """A strip that leaves a flat wall at 8 degrees, one row of it 1 mm wide: too flat for a
    crease, but no chord of a mesh whose facets are off by 0.005 mm."""
    V, T = _sheet(12, 6, lambda x, y: np.tan(np.radians(8.0)) * np.maximum(y - 5.0, 0.0))
    table = build_edge_table(V, T)
    strip = V[T].mean(axis=1)[:, 1] > 5.0
    border = strip[table.tri[:, 0]] != strip[table.tri[:, 1]]
    free, cap = np.ones(len(table.tri), bool), 0.005
    assert (gaps.implied_sag(table)[border] > gaps.BROKEN * cap).all()
    # not a crease yet: no other crease holds the strip
    assert not gaps.broken(table, free, cap).any()
    # its middle, the squares 3 to 8, between creases at both ends: enclosed for the most part
    x = V[T].mean(axis=1)[:, 0]
    middle = strip & (x > 5.0) & (x < 6.0)
    ends = strip[table.tri].all(axis=1) & (middle[table.tri[:, 0]] != middle[table.tri[:, 1]])
    cut = gaps.broken(table, free & ~ends, cap)
    assert np.array_equal(cut, border & middle[table.tri].any(axis=1))


# -- the surface of a wall -----------------------------------------------------------------------
def _folded(turn_deg: float, wide_mm: float = 1.0):
    """A strip of squares; the last one is folded by ``turn_deg`` and so ``wide_mm``; per edge: a
    crease there."""
    a = np.radians(turn_deg)
    V, T = _sheet(6, 1)
    V[-2:] = V[-4:-2] + wide_mm * np.array([np.cos(a), 0.0, np.sin(a)])
    table = build_edge_table(V, T)
    last = np.isin(table.tri, [10, 11])
    return table, last.any(axis=1) & ~last.all(axis=1)


@pytest.mark.parametrize(("turn_deg", "wide_mm", "stays"), [
    (50.0, 1.0, False), (2.0, 1.0, True), (50.0, 4.0 * CAP, False), (50.0, CAP, True)])  # fmt: skip
def test_what_hangs_on_a_wall_over_a_crease_is_no_part_of_it(turn_deg, wide_mm, stays):
    """Unless it is a sliver: its chord may have any angle to the facet beside it."""
    table, sharp = _folded(turn_deg, wide_mm)
    ctx = MeshCtx(table, CAP)
    tris = np.arange(12)
    on = np.ones(12, bool)
    on[10] = False  # (the last square goes on beyond what the surface holds)
    kept = walls._largest(ctx, tris, on, ~walls.folds(table, sharp))
    assert kept.tolist() == list(range(10)) + ([11] if stays else [])


def test_a_wall_is_one_piece_without_what_it_leaves_out():
    """A sliver that hangs on the triangles left out goes with them."""
    V, T = _sheet(9, 1)
    for k, (turn_deg, wide_mm) in enumerate([(50.0, 1.0), (100.0, CAP), (100.0, 1.0)]):
        a, at = np.radians(turn_deg), 14 + 2 * k
        V[at:at + 2] = V[at - 2:at] + wide_mm * np.array([np.cos(a), 0.0, np.sin(a)])  # fmt: skip
    table = build_edge_table(V, T)
    square = table.tri // 2
    sharp = (square[:, 0] != square[:, 1]) & (square.max(axis=1) >= 6)
    on = np.arange(18) < 16  # (the last square is none of the wall's)
    kept = walls._largest(MeshCtx(table, CAP), np.arange(18), on, ~walls.folds(table, sharp))
    assert kept.tolist() == list(range(12))


def test_a_triangle_between_creases_inside_a_wall_stays_in_it():
    V, T = _sheet(6, 6)
    table = build_edge_table(V, T)
    ctx, inside = MeshCtx(table, CAP), 41
    across = ~np.isin(table.tri, [inside]).any(axis=1)
    kept = walls._largest(ctx, np.arange(72), np.ones(72, bool), across)
    assert len(kept) == 72


def test_a_wall_keeps_what_its_surface_holds():
    """A spot that is no part of the duct is left out, and does not pull at the surface."""
    V, T = _duct(80, 144, spot=True)
    table = build_edge_table(V, T)
    ctx = MeshCtx(table, 0.03)
    params = SegParams(tau_mm=0.05, facet_cap_mm=0.03)
    kept, fit = walls.wall(ctx, np.arange(len(T)), params, np.ones(len(table.tri), bool),
                           workclock.now() + 1e5)  # fmt: skip
    assert fit.kind == "bspline"
    assert fit.max_resid <= 0.025
    assert len(kept) == len(T) - 6
    assert np.abs(fit.params["surface"].distance(V[np.unique(T[kept])])).max() <= 0.025


@pytest.mark.parametrize(("out_mm", "left"), [(0.05, 0), (0.09, 6)])
def test_a_wall_is_not_made_wavy_for_a_spot_that_its_surface_can_follow(out_mm, left):
    """One vertex 0.09 mm out of the duct: with 82 x 17 poles the surface holds it as well, and
    waves about it. With 19 x 11 it holds all but that. A spot that needs no more poles stays."""
    V, T = _duct(80, 144)
    k = 144 * 40 + 20
    V[k, :2] *= 1.0 + out_mm / np.linalg.norm(V[k, :2])
    table = build_edge_table(V, T)
    kept, fit = walls.wall(MeshCtx(table, 0.03), np.arange(len(T)),
                           SegParams(tau_mm=0.05, facet_cap_mm=0.03),
                           np.ones(len(table.tri), bool), workclock.now() + 1e5)  # fmt: skip
    assert len(kept) == len(T) - left
    assert fit.params["surface"].poles[..., 0].size < 300


def test_a_facet_that_bulges_out_of_a_wall_is_left_out_of_it(monkeypatch):
    """Also where others do not even hold their corners: the first test then stops there."""
    V, T = _duct(80, 144, spot=True)
    table = build_edge_table(V, T)
    monkeypatch.setattr(MeshCtx, "walls_ok", lambda _ctx, _s, tris, _tau: tris != 5000)
    ctx, all_ = MeshCtx(table, 0.03), np.arange(len(T))
    kept, _fit = walls.wall(ctx, all_, SegParams(tau_mm=0.05, facet_cap_mm=0.03),
                            np.ones(len(table.tri), bool), workclock.now() + 1e5)  # fmt: skip
    assert len(kept) == len(T) - 7
    assert 5000 not in kept


class _Given:
    """A surface of so many poles, ``off`` the duct by this function of the place (mm)."""

    swept = False

    def __init__(self, poles: int, off):
        self.poles, self.off = np.zeros((poles, 1, 3)), off

    def distance(self, X, accept=None):
        return self.off(X)


def _wall_of(plan, monkeypatch, mesh=None, asked=None):
    """What a duct of 22 752 triangles gets if its fits give the surfaces of ``plan``, each with
    the greatest distance of its own data: ``(kept share, poles, number of fits)``. ``asked``: a
    list for the triangles that each fit is to hold."""
    V, T = _duct(80, 144) if mesh is None else mesh
    table = build_edge_table(V, T)
    ctx, made = MeshCtx(table, 0.03), []

    def fit(_ctx, data, sure, _tau, _deadline):
        surface, own_max = plan[len(made)]
        made.append(surface)
        if asked is not None:
            asked.append(data[sure])
        return SimpleNamespace(surface=surface, max_resid=own_max), np.zeros((0, 3))

    monkeypatch.setattr(walls, "_closest", fit)
    got = walls.wall(ctx, np.arange(len(T)), SegParams(tau_mm=0.05, facet_cap_mm=0.03),
                     np.ones(len(table.tri), bool))  # fmt: skip
    if got is None:
        return None, None, len(made)
    kept, found = got
    return (float(ctx.area[kept].sum() / ctx.area.sum()),
            len(found.params["surface"].poles), len(made))  # fmt: skip


def _spots(n: int, out: float, else_: float = 0.01):
    """``n`` single vertices of the duct are so far off, the others ``else_``."""
    V, _T = _duct(80, 144)
    at = V[np.random.default_rng(3).choice(np.arange(5 * 144, 75 * 144), n, replace=False)]
    return lambda X: np.where(cKDTree(at).query(X)[0] < 1e-6, out, else_)


@pytest.mark.parametrize(("spots", "poles", "fits"), [(3, 300, 2), (80, 3000, 1)])
def test_a_wall_is_fitted_again_only_where_a_few_places_pull(spots, poles, fits, monkeypatch):
    """The noise of a scan pulls everywhere: a further fit had no fewer poles, or left holes."""
    plan = [(_Given(3000, _spots(spots, 0.04)), 0.04), (_Given(300, _spots(spots, 0.06)), 0.01)]
    share, found, made = _wall_of(plan, monkeypatch)
    assert (found, made) == (poles, fits)
    assert share > 0.99


def test_a_simpler_surface_of_a_wall_has_to_hold_its_own_data(monkeypatch):
    """With 1300 poles for 2900 it was up to 0.069 mm off a noisy wall: 27 regions for one."""
    plan = [(_Given(3000, _spots(3, 0.04)), 0.04), (_Given(300, _spots(3, 0.069)), 0.069)]
    assert _wall_of([*plan, plan[0]], monkeypatch)[:2] == (pytest.approx(1.0), 3000)


def test_a_later_surface_of_a_wall_is_used_where_the_first_misses_facets(monkeypatch):
    """The first holds every vertex, but not a ring of facets: two pieces, none of them a wall."""
    real = MeshCtx.facet_ok

    def facets(ctx, kind, g, tris, tau):
        ring = np.abs(ctx.cen[tris][:, 2] - 15.0) < 0.5
        return real(ctx, kind, g, tris, tau) & ~(ring & (len(g["surface"].poles) == 3000))

    monkeypatch.setattr(MeshCtx, "facet_ok", facets)
    plan = [(_Given(3000, _spots(3, 0.04)), 0.04), (_Given(3500, _spots(3, 0.01)), 0.01)]
    assert _wall_of(plan, monkeypatch) == (pytest.approx(1.0), 3500, 2)


@pytest.mark.parametrize(("first", "poles"), [(0.95, 3000), (0.80, None)])
def test_no_surface_with_less_than_nine_tenths_of_a_wall_is_taken(first, poles, monkeypatch):
    """The second holds its own data, but only 86 % of the wall; the third is simpler still."""
    def up_to(share):
        return lambda X: np.where(X[:, 2] > 30.0 * share, 1.0, 0.02)

    plan = [(_Given(3000, up_to(first)), 1.0), (_Given(3000, up_to(min(first, 0.86))), 0.045),
            (_Given(300, up_to(min(first, 0.855))), 0.02)]  # fmt: skip
    share, found, _made = _wall_of(plan, monkeypatch)
    assert found == poles
    assert share is None or share > 0.9


def test_a_surface_is_fitted_again_to_what_it_holds_where_it_had_no_data(monkeypatch):
    """Between two spots: nothing pulls at the surface that leaves them out with a margin about
    them, but it is 0.04 mm off the wall there, which it holds; a third has all but the spots."""
    def off(wall: float):
        def d(X):
            at = np.minimum(np.abs(X[:, 2] - 14.0), np.abs(X[:, 2] - 16.0)) < 0.2
            between = np.where(np.abs(X[:, 2] - 15.0) < 1.5, wall, 0.01)
            return np.where(at & (X[:, 0] > 5.0), 1.0, between)
        return d

    asked: list[np.ndarray] = []
    plan = [(_Given(300, off(wall)), own) for wall, own in (
        (0.045, 0.2), (0.04, 0.02), (0.012, 0.02))]  # fmt: skip
    share, _poles, made = _wall_of(plan, monkeypatch, asked=asked)
    assert made == 3
    assert len(asked[1]) < len(asked[2]) < len(asked[0])
    assert 0.98 < share < 1.0
    # where the third one is none the second stays
    worse = [*plan[:2], (_Given(400, off(0.012)), 0.06)]
    assert _wall_of(worse, monkeypatch)[1:] == (300, 3)


# -- planes that run out into a wall -------------------------------------------------------------
def _floors(deep: float, count: int, rows: int = 50, around: int = 100):
    """A duct with ``count`` flats, four squares high and as wide as a plane so ``deep`` below the
    wall cuts it, and per triangle the flat it is on (-1: none)."""
    V, T = _duct(rows, around)
    R, on = V.reshape(rows, around, 3).copy(), np.full((rows, around), -1)
    for k in range(count):
        i, j = 4 + (k * (rows - 12)) // max(count - 1, 1), (37 * k + 10) % around
        mid = R[i + 2, j].copy()
        n = np.cross(R[i + 2, (j + 1) % around] - R[i + 2, j - 1], R[i + 4, j] - R[i, j])
        n *= np.sign(n[:2] @ mid[:2]) / np.linalg.norm(n)
        X = R[i : i + 5]
        d = (X - mid) @ n + deep
        cut = (d > 0.0) & (np.linalg.norm(X - mid, axis=2) < 4.0)
        way = X * [1.0, 1.0, 0.0]
        X[cut] -= (d[cut] / (way[cut] @ n))[:, None] * way[cut]
        on[i : i + 5][cut] = k
    corners = on.reshape(-1)[T]
    return R.reshape(-1, 3), T, np.where((corners == corners[:, :1]).all(axis=1), corners[:, 0], -1)


def test_shallow_floors_that_run_out_into_a_wall_are_none_of_it():
    """Eight flats of 0.2 mm meet the duct at up to 15 degrees, for the mesh a smooth wall with
    them; fitted to all of it a surface held them too, waved, and lost parts of the wall."""
    V, T, floor = _floors(0.2, 8)
    table = build_edge_table(V, T)
    kept, fit = walls.wall(MeshCtx(table, 0.03), np.arange(len(T)),
                           SegParams(tau_mm=0.05, facet_cap_mm=0.03),
                           np.ones(len(table.tri), bool), workclock.now() + 1e5)  # fmt: skip
    on = np.isin(np.arange(len(T)), kept)
    assert on[floor < 0].all()
    assert on[floor >= 0].mean() < 0.25
    assert fit.max_resid <= 0.0255


def test_every_surface_judges_the_floors_anew(monkeypatch):
    """The first is off a planar facet of the wall because of something else that pulls at it."""
    V, T, floor = _floors(0.2, 3)
    own, other = (np.unique(T[floor == k]) for k in (1, 2))

    def off(first: bool):
        def d(X):
            near = cKDTree(V[own]).query(X)[0] < 1.0
            return np.where(cKDTree(V[other]).query(X)[0] < 1e-6, 0.1,
                            np.where(near & first, 0.18, 0.01))  # fmt: skip
        return d

    asked: list[np.ndarray] = []
    plan = [(_Given(3000, off(True)), 0.18), (_Given(300, off(False)), 0.01)]
    share, poles, made = _wall_of([*plan, plan[1]], monkeypatch, (V, T), asked)
    assert (poles, made) == (300, 2)
    area = MeshCtx(build_edge_table(V, T), 0.03).area
    on = np.isin(T, other).any(axis=1)
    assert share == pytest.approx(1.0 - area[on].sum() / area.sum())
    # (the first fit is to what is no planar facet)
    assert not np.isin(np.flatnonzero(floor >= 0), asked[0]).any()


def test_the_shallow_end_of_a_floor_goes_with_it():
    """Three strips of a floor: the surface is off the middle of it only. Beside each other they
    turn by half a degree, and at the ends by three into the wall, on which there are facets too."""
    turn = np.radians([0.0, 0.0, 3.0, 0.5, 0.5, 3.0, 0.0, 0.0])
    slope = np.cumsum(turn * [1, 1, -1, 1, 1, -1, 1, 1])
    x = np.r_[0.0, np.cumsum(np.cos(slope))]
    z = np.r_[0.0, np.cumsum(np.sin(slope))]
    V, T = _sheet(8, 2)
    V[:, 0], V[:, 2] = np.repeat(x, 3), np.repeat(z, 3)
    ctx = MeshCtx(build_edge_table(V, T), CAP)
    strip = np.arange(len(T)) // 4
    piece = np.array([0, 0, 1, 2, 3, 4, 4, 4])[strip]
    off = strip == 3
    assert np.unique(strip[walls._others(ctx, np.arange(len(T)), piece, off)]).tolist() == [2, 3, 4]
    assert not walls._others(ctx, np.arange(len(T)), piece, np.zeros(len(T), bool)).any()
    assert not walls._others(ctx, np.arange(len(T)), np.full(len(T), -1), off).any()


def test_planar_facets_tell_nothing_on_a_wall_that_is_made_of_them():
    V, T = _sheet(12, 6, lambda x, y: 0.2 * np.maximum(y - 5.0, 0.0))
    assert (walls._facets(MeshCtx(build_edge_table(V, T), CAP), np.arange(len(T))) == -1).all()
    V, T, floor = _floors(0.2, 3)
    got = walls._facets(MeshCtx(build_edge_table(V, T), CAP), np.arange(len(T)))
    assert (got[floor >= 0] >= 0).all()
    assert (got[floor < 0] >= 0).mean() < 0.01


# -- the order of the work -----------------------------------------------------------------------
def _parts():
    """A free duct of 6 000 triangles and twelve squares beside it, and its creases."""
    V, T = _duct()
    for k in range(12):
        P, tri = _sheet(1, 1)
        T = np.concatenate([T, tri + len(V)])
        V = np.concatenate([V, P + [30.0 + 3.0 * k, 0.0, 0.0]])
    table = build_edge_table(V, T)
    return table, np.zeros(len(table.tri), bool)


def test_every_group_is_tried_for_a_simple_surface_before_the_work_on_a_large_one(monkeypatch):
    table, cut = _parts()
    monkeypatch.setattr(segment, "exact_faces", lambda ctx, *_a: (
        [], np.arange(ctx.m), np.full(ctx.m, np.inf)))  # fmt: skip
    looked: list[int] = []
    simplest, split = segment._simplest, segment._split_group

    def look(ctx, tris, params):
        looked.append(len(tris))
        return simplest(ctx, tris, params)

    def cut_up(ctx, tris, *a, **k):
        looked.append(-len(tris))
        return split(ctx, tris, *a, **k)

    monkeypatch.setattr(segment, "_simplest", look)
    monkeypatch.setattr(segment, "_split_group", cut_up)
    got = group_regions(table, cut, SegParams(tau_mm=0.05, facet_cap_mm=0.03, freeform_fit=False))
    n = len(table.triangles) - 24
    assert looked[:14] == [n] + 12 * [2] + [-n]
    planes = [k for k, kind in got.types.items() if kind == "plane"]
    assert np.isin(got.labels[n:], planes).all()


def test_the_budget_grows_with_the_mesh(monkeypatch):
    table, cut = _parts()
    params = SegParams(tau_mm=0.05, facet_cap_mm=0.03, work_budget=1000.0, freeform_fit=False)
    monkeypatch.setattr(segment, "_split_group", lambda _ctx, tris, *_a, **_k: [
        (tris, "freeform", None)])  # fmt: skip
    small = group_regions(table, cut, params).work_left
    monkeypatch.setattr(segment, "LARGE_MESH", len(table.triangles) // 5)
    assert group_regions(table, cut, params).work_left > 3.0 * small
