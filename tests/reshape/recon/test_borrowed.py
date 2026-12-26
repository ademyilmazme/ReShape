"""What an exact face holds of its neighbours, and what becomes of it (report 39)."""

from __future__ import annotations

import numpy as np

from reshape.recon import fits as F
from reshape.recon.borrowed import between, ears, own_facets, shared_rows, whole_planes
from reshape.recon.meshctx import MeshCtx
from reshape.recon.meshgraph import build_edge_table

FINE = 1e-4
AXIS = np.array([0.0, 0.0, 1.0])


def _revolved(profile: np.ndarray, n: int = 24, turn: float = 2.0 * np.pi):
    """The triangles of a profile ``(rho, z)`` turned about z in ``n`` steps, and per triangle the
    row (between two points of the profile) it is in."""
    full = abs(turn - 2.0 * np.pi) < 1e-12
    a = np.linspace(0.0, turn, n + 1)[: n if full else n + 1]
    V = np.array([[rho * np.cos(t), rho * np.sin(t), z] for rho, z in profile for t in a])
    m, T, row = len(a), [], []
    for k in range(len(profile) - 1):
        for i in range(n):
            p, q = k * m + i, k * m + (i + 1) % m
            T += [[p, q, q + m], [p, q + m, p + m]]
            row += [k, k]
    return V, np.array(T), np.array(row)


def _fit(ctx: MeshCtx, kind: str, reg: np.ndarray) -> F.Fit:
    _, P, FN, TC, VN = ctx.region_data(reg)
    f = F.fit_type(kind, P, FN, TC, VN)
    assert f is not None
    return f


def _arc(c: tuple[float, float], r: float, a0: float, a1: float, n: int) -> np.ndarray:
    a = np.radians(np.linspace(a0, a1, n + 1))
    return np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)])


def test_a_fillet_lets_the_facets_of_the_corner_patch_go():
    """A quarter of a cylinder and one facet of the patch beside it, 3.5e-5 mm off it."""
    a = np.radians(np.linspace(0.0, 90.0, 12))
    arc = np.column_stack([2.0 * np.cos(a), 2.0 * np.sin(a)])
    b, s = np.radians(3.0), 2.0 - 3.5e-5
    V = np.array([[x, y, z] for z in (0.0, 8.0) for x, y in arc]
                 + [[s * np.cos(b), s * np.sin(b), 8.3]])  # fmt: skip
    T = [[i, i + 1, i + 13] for i in range(11)] + [[i, i + 13, i + 12] for i in range(11)]
    ctx = MeshCtx(build_edge_table(V, np.array([*T, [12, 13, 24]])), 0.05)
    reg = np.arange(23)
    f = _fit(ctx, "cylinder", reg)
    assert f.max_resid > 5e-6
    got = own_facets(ctx, ctx.facet_ids(reg), reg, f, {})
    assert got is not None
    assert np.array_equal(np.sort(got[0]), np.arange(22))
    assert got[1].max_resid < 1e-9
    assert abs(got[1].params["R"] - 2.0) < 1e-9


def test_the_crest_of_a_wave_keeps_its_facets():
    """An extruded sine is a cylinder nowhere: its residual shrinks with the arc that is left, and
    is no few facets' fault."""
    x = np.linspace(-1.0, 1.0, 21)
    V = np.array([[s, 0.1 * np.cos(s), z] for z in (0.0, 5.0) for s in x])
    T = [[i, i + 22, i + 1] for i in range(20)] + [[i, i + 21, i + 22] for i in range(20)]
    ctx = MeshCtx(build_edge_table(V, np.array(T)), 0.05)
    reg = np.arange(40)
    assert own_facets(ctx, ctx.facet_ids(reg), reg, _fit(ctx, "cylinder", reg), {}) is None


def test_a_torus_through_three_circles_gives_the_row_of_its_neighbour_back():
    """The two rims of a short cylinder and the first circle of the fillet beside it are on one
    torus, and the row between the last two is on the fillet as well."""
    fillet = _arc((5.0, 1.0), 2.0, 180.0, 270.0, 8)[::-1]  # from the flange up to the cylinder
    V, T, row = _revolved(np.vstack([fillet, [[3.0, 1.6]]]))
    ctx = MeshCtx(build_edge_table(V, T), 0.05)
    short, first = np.flatnonzero(row == 8), np.flatnonzero(row == 7)
    both = np.r_[first, short]
    false = _fit(ctx, "torus", both)
    assert false.max_resid < 1e-6
    assert abs(false.params["r"] - 2.0) > 0.1
    true = np.flatnonzero(row < 8)
    faces = [(both, "torus", false), (true, "torus", _fit(ctx, "torus", true))]
    to = shared_rows(ctx, faces, 0, FINE)
    assert (to[: len(first)] == 1).all()
    assert (to[len(first) :] == -1).all()
    assert (shared_rows(ctx, faces[:1], 0, FINE) == -1).all()


def test_a_facet_between_two_curved_faces_is_divided():
    """A triangle of a cylinder and one of the torus beside it that lie in one plane; the two
    ends of a rounded pin."""
    pin = np.vstack([[[0.0, 0.0]], _arc((3.0, 1.0), 1.0, -90.0, 0.0, 6), [[4.0, 9.0]]])
    V, T, row = _revolved(pin)
    ctx = MeshCtx(build_edge_table(V, T), 0.05)
    disc, torus, wall = (np.flatnonzero(np.isin(row, k)) for k in ([0], range(1, 7), [7]))
    keep = {int(torus[-1]), int(wall[0])}
    t, w = torus[~np.isin(torus, list(keep))], wall[~np.isin(wall, list(keep))]
    faces = [(t, "torus", _fit(ctx, "torus", torus)), (w, "cylinder", _fit(ctx, "cylinder", wall)),
             (disc, "plane", _fit(ctx, "plane", disc))]  # fmt: skip
    facet = np.arange(ctx.m)
    facet[wall[0]] = facet[torus[-1]]  # as if in one plane
    free = np.zeros(ctx.m, bool)
    free[list(keep)] = True
    to = between(ctx, facet, faces, free, FINE)
    assert to[torus[-1]] == 0
    assert to[wall[0]] == 1
    assert (np.delete(to, list(keep)) == -1).all()
    # the disc has every vertex but one on the torus: with none inside it would be on it whole
    free[:] = False
    free[disc] = True
    assert (between(ctx, np.zeros(ctx.m, int), faces[:2], free, FINE) == -1).all()


def test_a_flat_that_is_on_a_torus_with_all_its_corners_stays_a_plane():
    n = 16
    V, T, row = _revolved(_arc((3.0, 1.0), 1.0, -90.0, 0.0, 6), n)
    lid = np.array([[0, i + 1, i] for i in range(1, n - 1)])
    ctx = MeshCtx(build_edge_table(V, np.vstack([T, lid])), 0.05)
    torus, disc = np.arange(len(T)), np.arange(len(T), len(T) + len(lid))
    faces = [(torus, "torus", _fit(ctx, "torus", torus))]
    facet = ctx.facet_ids(np.arange(ctx.m))
    free = np.zeros(ctx.m, bool)
    free[disc] = True
    assert (between(ctx, facet, faces, free, FINE)[disc] == 0).all()
    ctx.flat[disc] = True
    assert (between(ctx, facet, faces, free, FINE) == -1).all()
    assert len(row) == len(T)


def _strip(tip: float, at: float = 0.0):
    """A quarter cylinder (24 triangles) that a smooth patch goes on from, and the first triangle
    of that patch with all its corners on the cylinder, the last ``tip`` mm beyond its end at the
    angle ``at``."""
    a = np.radians(np.linspace(0.0, 90.0, 13))
    arc = 2.0 * np.column_stack([np.cos(a), np.sin(a)])
    b = np.radians(at)
    V = np.array([[x, y, z] for z in (0.0, 8.0) for x, y in arc]
                 + [[2.0 * np.cos(b), 2.0 * np.sin(b), 8.0 + tip]]
                 + [[0.995 * x, 0.995 * y, 9.0] for x, y in arc[1:]])  # fmt: skip
    T = [[i, i + 1, i + 14] for i in range(12)] + [[i, i + 14, i + 13] for i in range(12)]
    T += [[13, 14, 26]]  # the ear
    T += [[26, 14, 27]] + [[13 + i, 14 + i, 27 + i] for i in range(1, 12)]
    T += [[13 + i, 27 + i, 26 + i] for i in range(1, 12)]
    return V, np.array(T)


def test_a_spike_beyond_the_end_of_a_fillet_is_cut_off():
    V, T = _strip(0.4)
    table = build_edge_table(V, T)
    ctx = MeshCtx(table, 0.05)
    reg = np.arange(25)
    owner = np.where(np.arange(len(T)) < 25, 0, -1)
    faces = [(reg, "cylinder", _fit(ctx, "cylinder", np.arange(24)))]
    new = ears(ctx, table, faces, owner, FINE)
    assert new[24] == -1
    assert (np.delete(new, 24) == np.delete(owner, 24)).all()
    assert owner[24] == 0  # (the argument is left alone)


def test_a_low_triangle_at_the_end_of_a_fillet_stays():
    """Its side in the fillet is the longest: it is no spike."""
    V, T = _strip(0.05, 3.0)
    table = build_edge_table(V, T)
    ctx = MeshCtx(table, 0.05)
    owner = np.where(np.arange(len(T)) < 25, 0, -1)
    faces = [(np.arange(25), "cylinder", _fit(ctx, "cylinder", np.arange(24)))]
    assert np.array_equal(ears(ctx, table, faces, owner, FINE), owner)


def test_an_ear_goes_to_a_face_only_if_it_lies_on_it():
    V, T = _strip(0.4)
    table = build_edge_table(V, T)
    ctx = MeshCtx(table, 0.05)
    owner = np.where(np.arange(len(T)) < 25, 0, 1)
    cylinder = _fit(ctx, "cylinder", np.arange(24))
    off = F.Fit("cylinder", {**cylinder.params, "R": 1.99}, 0.0, 0.0)
    far = [(np.arange(25), "cylinder", cylinder), (np.arange(25, len(T)), "cylinder", off)]
    assert np.array_equal(ears(ctx, table, far, owner, FINE), owner)
    near = [far[0], (far[1][0], "cylinder", cylinder)]
    assert ears(ctx, table, near, owner, FINE)[24] == 1
    plane = [far[0], (far[1][0], "plane", F.Fit("plane", {"n": AXIS, "d": 8.0}, 0.0, 0.0))]
    assert np.array_equal(ears(ctx, table, plane, owner, FINE), owner)


def test_a_plane_takes_its_slivers_and_what_lies_on_it_behind_them():
    """A sliver 0.001 mm wide at the rim of a plane: its normal is half a degree off, its corners
    are not. The wall that goes up behind another one, and a triangle that is not free, stay."""
    low = [[x, y, 0.0] for x in range(4) for y in range(2)]  # three squares
    V = np.array([*low, [0.5, 1.001, 8e-6], [0.5, 2.0, 0.0],  # beyond the first: a sliver, a square
                  [1.5, 1.001, 8e-6], [1.5, 1.0, 1.0], [2.5, 1.5, 0.0]], float)  # fmt: skip
    T = [[2 * k, 2 * k + 2, 2 * k + 3] for k in range(3)] + [[2 * k, 2 * k + 3, 2 * k + 1]
                                                           for k in range(3)]  # fmt: skip
    T += [[1, 3, 8], [1, 8, 9], [8, 3, 9]]  # 6: the sliver, 7 and 8 behind it
    T += [[3, 5, 10], [3, 10, 11], [10, 5, 11]]  # 9: a sliver, 10 and 11: a wall that goes up
    T += [[5, 7, 12]]  # 12: on the plane, but another face's already
    ctx = MeshCtx(build_edge_table(V, np.array(T)), 0.05)
    floor = np.arange(6)
    faces = [(floor, "plane", _fit(ctx, "plane", floor))]
    free = np.ones(ctx.m, bool)
    free[[*range(6), 12]] = False
    facet = ctx.facet_ids(np.arange(ctx.m))
    assert facet[6] != facet[0]  # (no planar facet has them all)
    got = whole_planes(ctx, faces, free, 2.5e-5)
    assert got[0][0].tolist() == [*range(6), 6, 7, 8, 9]
    assert got[0][1:] == faces[0][1:]
    assert len(faces[0][0]) == 6  # (the argument is left alone)
    assert whole_planes(ctx, faces, free, 1e-6)[0][0].tolist() == list(range(6))


def test_a_sliver_between_two_planes_goes_to_the_nearer_one():
    a = 1e-3
    V = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.5, -a, 9e-6],
                  [0.5, -1.0, 1e-5]], float)  # fmt: skip
    T = np.array([[0, 1, 2], [0, 3, 1], [0, 4, 3], [3, 4, 1]])
    ctx = MeshCtx(build_edge_table(V, T), 0.05)

    def plane(z: float) -> F.Fit:
        return F.Fit("plane", {"n": AXIS, "d": z}, 0.0, 0.0)

    free = np.array([False, True, False, False])
    faces = [(np.array([0]), "plane", plane(0.0)), (np.array([2, 3]), "plane", plane(1e-5))]
    assert [r.tolist() for r, _k, _f in whole_planes(ctx, faces, free, FINE)] == [[0, 1], [2, 3]]
    faces[0] = (np.array([0]), "plane", plane(-1e-5))
    assert [r.tolist() for r, _k, _f in whole_planes(ctx, faces, free, FINE)] == [[0], [1, 2, 3]]
    # a curved face takes none: the two rims of a cylinder are on many planes, and cylinders
    faces = [(np.array([0]), "cylinder", F.Fit("cylinder", {}, 0.0, 0.0))]
    assert whole_planes(ctx, faces, free, FINE) == faces
