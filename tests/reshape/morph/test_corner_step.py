"""Faces meet at their corners, not only within a budget of them (report 39)."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeVertex
from OCC.Core.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCC.Core.gp import gp_Pnt

from reshape.core.config import Mode3Options
from reshape.geometry.bcurve import Curve
from reshape.geometry.bspline import Patch
from reshape.kernel import ShapeHandle, vertex_positions
from reshape.kernel.convert import edge_curves, nurbs_convert, pcurve_uv
from reshape.kernel.sampling import area_samples
from reshape.morph import network
from reshape.morph.associate import associate
from reshape.morph.network import CORNER_TURN_DEG, GIVEN_UP, VISIBLE_MM, MorphNetwork
from reshape.morph.plan import plan_faces
from reshape.morph.transfer import run_transfer
from reshape.surfnet import Clearance, Conformed, EdgeInput, Status, Trace
from reshape.surfnet.clearance import AT_CORNER_MM, CORNER_SLOPE, MIN_CORNER_MM

LIMIT = 0.0125
AT = np.array([0.0, 1e-4, 2e-3, 0.01, 0.1, 0.5])  # of an edge 10 mm long


def _line(q) -> Curve:
    q = np.array(q, float)
    return Curve(np.array([0 * q, q]), np.ones(2), np.array([0.0, 0, 1, 1]), 1)


def _corner(*ways, faces=None) -> Clearance:
    """Edges of 10 mm from one vertex in these directions; every two in a row share a face."""
    curves = [_line(10.0 * np.array(w, float) / np.linalg.norm(w)) for w in ways]
    n = len(curves)
    faces = faces or [(i, (i + 1) % n) for i in range(n)]
    X = np.array([[0.0, 0, 0], *(c.poles[-1] for c in curves)])
    return Clearance({e: EdgeInput(e, faces[e], 0.0, 1.0, 0, e + 1, c, c)
                      for e, c in enumerate(curves)}, X)  # fmt: skip


def _spread(deg: float):
    """Three edges: two with ``deg`` between them, the third far from both."""
    a = np.radians(deg)
    return (1, 0, 0), (np.cos(a), np.sin(a), 0), (-1, -1, 2)


def test_every_edge_counts_where_more_than_three_faces_meet():
    """At the tip of a pyramid two opposite walls share nothing but the vertex."""
    near = _corner((1, 1, -2), (-1, 1, -2), (-1, -1, -2), (1, -1, -2))
    assert near.points == {0}
    r = np.maximum(10.0 * AT, AT_CORNER_MM)
    gap = r * np.sin(np.arccos(4 / 6))  # to a neighbour, 48 degrees away
    want = np.clip(0.2 * gap, MIN_CORNER_MM, LIMIT)
    assert near.corner_budget(0, AT, LIMIT) == pytest.approx(want, rel=0.02)
    assert np.all(near.budget(0, AT, LIMIT) == LIMIT)  # what has to be met does not change


@pytest.mark.parametrize(("deg", "counts"), [(8.0, True), (30.0, True), (60.0, False),
                                             (90.0, False)])  # fmt: skip
def test_of_three_faces_only_a_narrow_one_counts(deg, counts):
    near = _corner(*_spread(deg))
    assert near.points == set()
    b = near.corner_budget(0, AT, LIMIT)
    assert counts == (np.sin(np.radians(deg)) < CORNER_SLOPE)
    if counts:
        r = np.maximum(10.0 * AT, AT_CORNER_MM)
        assert b == pytest.approx(np.clip(0.2 * r * np.sin(np.radians(deg)), 0, LIMIT), rel=0.02)
    else:
        assert np.all(b == LIMIT)


def test_what_the_original_misses_an_edge_by_is_kept_on_its_side():
    """A face 0.004 mm above its edge in the file: exactly on the edge is the first aim, that
    offset less the budget, turned with the part, the second."""
    t = np.linspace(0.0, 1.0, 5)
    C0 = np.c_[t, 0 * t, 0 * t]
    S0 = C0 + [0.0, 0.0, 0.004]
    S0[-1, 2] = 0.05  # and beyond the constant budget there: no corner budget
    turned = SimpleNamespace(budget=LIMIT, ambient=lambda P: np.c_[0 * P[:, 0], -P[:, 2], -P[:, 2]])
    use = Trace(0, np.c_[t, t], C0 + 7.0, np.full(5, LIMIT), np.zeros(5, bool))
    eps = np.array([0.001, 0.005, 0.001, 0.0125, 0.001])
    own = np.linalg.norm(S0 - C0, axis=1)
    exact, kept = MorphNetwork._close(turned, use, eps, S0, C0, own)
    assert np.array_equal(exact.target, use.target)
    assert exact.budget == pytest.approx([0.001, 0.005, 0.001, 0.0125, np.inf])
    assert np.array_equal(kept.budget, exact.budget)
    off = kept.target - use.target
    assert off[0] == pytest.approx([0.0, -0.003, 0.0], abs=1e-12)  # up has become -y
    assert np.all(off[[1, 3, 4]] == 0.0)


def test_what_a_face_keeps_from_its_edge_is_not_stretched():
    """A field that stretches everything by a tenth. A face within the corner budget of the offset
    kept is no farther from its edge than in the reference, as it may be: it was, and called
    'not_converged' for that."""
    t = np.linspace(0.0, 1.0, 5)
    C0, S0 = np.c_[t, 0 * t, 0 * t], np.c_[t, 0 * t, 0 * t + 0.01]
    field = SimpleNamespace(budget=LIMIT, ambient=lambda P: 0.1 * P)
    use = Trace(0, np.c_[t, t], 1.1 * C0, np.full(5, 0.01), np.zeros(5, bool))
    _, kept = MorphNetwork._close(field, use, np.full(5, 1e-3), S0, C0, np.full(5, 0.01))
    farthest = np.linalg.norm(kept.target - use.target, axis=1) + kept.budget
    assert farthest == pytest.approx(use.budget)
    assert np.all(farthest <= use.budget * (1.0 + 1e-9))


def _sheet(n: int = 8) -> Patch:
    x = np.linspace(0.0, 20.0, n)
    P = np.stack([*np.meshgrid(x, x, indexing="ij"), np.zeros((n, n))], axis=-1)
    k = np.r_[[0.0] * 4, np.linspace(0, 1, n - 2)[1:-1], [1.0] * 4]
    return Patch(P, np.ones((n, n)), k, k, 3, 3)


def _network(answer, smooth=()) -> SimpleNamespace:
    """What the corner step needs of a network with one square face, its corrections answered by
    ``answer(traces, grow)``."""
    ends = [(0, 1), (1, 2), (2, 3), (3, 0)]
    out = SimpleNamespace(
        curves={e: SimpleNamespace(v0=a, v1=b) for e, (a, b) in enumerate(ends)},
        model=SimpleNamespace(g1_edges=frozenset(smooth)), asked=[],
    )  # fmt: skip

    def conform(k, nominal, start, traces, limit, grow=True):
        out.asked.append((traces, grow))
        return answer(traces, grow)

    out._conform = conform
    out._kinked = lambda *a: MorphNetwork._kinked(out, *a)
    return out


def _uses(patch: Patch) -> tuple[list[Trace], list[tuple[Trace, Trace]]]:
    """The four sides of the sheet with a constant budget, and with 1e-4 mm at their ends."""
    t = np.linspace(0.0, 1.0, 9)
    sides = [np.c_[t, 0 * t], np.c_[0 * t + 1, t], np.c_[1 - t, 0 * t + 1], np.c_[0 * t, 1 - t]]
    near = np.where((t == 0) | (t == 1), 1e-4, np.inf)
    use = [Trace(e, uv, patch.evaluate(*uv.T), np.full(9, LIMIT), np.zeros(9, bool))
           for e, uv in enumerate(sides)]  # fmt: skip
    return use, [(q2 := Trace(q.edge, q.uv, q.target, near, q.check), q2) for q in use]


def _missed(p: Patch, *rows: int) -> Conformed:
    """A correction that failed because of these points of the four sides, the first one most."""
    pull = np.ones(4 * 9)
    pull[list(rows)] = 100.0 / np.arange(1, len(rows) + 1)
    return Conformed(p, p, Status.NOT_CONVERGED, {}, pull)


def test_a_corner_that_cannot_be_met_is_given_up_alone():
    """The corrections fail as long as the third vertex is asked for: that one goes back to its
    old budget on both of its edges, the others keep the new one. A point in the middle of a side
    that pulls more is no corner."""
    p = _sheet()
    use, close = _uses(p)
    good = Conformed(p, p, Status.CORRECTED, {})

    def answer(traces, grow):
        tight = [q.budget[-1] < 1e-3 for q in traces]  # the end of side 1 is the third vertex
        return _missed(p, 9 + 4, 9 + 8) if tight[1] else good

    net = _network(answer)
    before = Conformed(p, p, Status.WITHIN)
    c, given_up, met = MorphNetwork._at_corners(net, 0, before, use, close, 0.05)
    assert c is good
    assert given_up == 1
    last = net.asked[-1][0]
    assert met is last
    ends = [(q.budget[0] < 1e-3, q.budget[-1] < 1e-3) for q in last]
    assert ends == [(True, True), (True, False), (False, True), (True, True)]
    assert [grow for _, grow in net.asked] == [False, True, False]  # one refined net, once


def test_no_corner_is_given_up_twice():
    """A side that cannot be followed at all: each of the four corners goes in turn, and with the
    last one the face stays as it was."""
    p = _sheet()
    use, close = _uses(p)
    net = _network(lambda traces, grow: _missed(p, 0))
    before = Conformed(p, p, Status.WITHIN)
    c, given_up, met = MorphNetwork._at_corners(net, 0, before, use, close, 0.05)
    assert c is before
    assert given_up is None
    assert met is use
    tight = [sum(int((q.budget < 1e-3).sum()) for q in traces) for traces, _ in net.asked]
    assert tight == [8, 8, 6, 4, 2, 0]
    assert len(tight) <= 2 + GIVEN_UP - 1


@pytest.mark.parametrize(("smooth", "limit", "taken"), [
    ((), 0.5, True), ((0,), 0.5, False), ((2,), 0.5, True), ((), 0.05, False),
])  # fmt: skip
def test_no_corner_is_worth_a_kink_at_a_smooth_edge(smooth, limit, taken):
    """A refined net that meets every corner, but turns the face by 3 degrees beside side 0. And one
    that lifts it by 0.24 mm between its edges, more than it may miss a node by."""
    p = _sheet()
    use, close = _uses(p)
    P = p.poles.copy()
    P[3, 1, 2] += 0.6
    bent = p.with_poles(P)
    turn = np.degrees(np.arccos(bent.tangent_normals(*use[0].uv.T)[:, 2])).max()
    assert turn > 2 * CORNER_TURN_DEG
    fine = Conformed(p, bent, Status.CORRECTED, {})
    net = _network(lambda traces, grow: fine if grow else _missed(p, 0), smooth)
    before = Conformed(p, p, Status.WITHIN)
    c, given_up, _ = MorphNetwork._at_corners(net, 0, before, use, close, limit)
    assert (c is fine) == taken
    assert (given_up == 0) == taken


@pytest.mark.parametrize(("lift", "taken"), [(5e-4, True), (0.0022, False)])
def test_the_direction_at_a_tip_is_not_worth_an_edge(monkeypatch, lift, taken):
    """The side of the sheet is to be ``lift`` mm higher 0.1 mm from its first corner. 0.0022 mm
    need a pole moved by 0.03 mm, and the side leaves its budget by a fifth: it was turned all the
    same when one point elsewhere missed a tiny budget by half as much again (SimJEB 169, F70)."""
    p = _sheet()
    use, _ = _uses(p)
    use[2].budget[4] = 2e-6
    use[2].target[4, 2] += 3e-6
    sides = {q.edge: q.uv for q in use}
    at = np.array([0.005, 0.995])
    near = {e: uv[0] + at[:, None] * (uv[-1] - uv[0]) for e, uv in sides.items()}
    net = _network(None)
    net.budget, net.of_face = LIMIT, {0: [0, 1, 2, 3]}
    net._beside_ends = lambda e: at
    for c in net.curves.values():
        c.a, c.b, c.curve = 0.0, 1.0, p
    monkeypatch.setattr(
        network, "pcurve_uv",
        lambda model, e, k, t: [sides[e][0] + t[:, None] * (sides[e][-1] - sides[e][0])],
    )  # fmt: skip
    X = p.evaluate(*np.array([sides[e][0] for e in range(4)]).T)
    sk = SimpleNamespace(tips={(0, 0): ((9, at, at),)}, vertices=X,
                         points=lambda e, t: p.evaluate(*near[e][:1].T) + [0, 0, lift])  # fmt: skip
    q = MorphNetwork._through_corners(net, sk, 0, p, p, use)
    assert (np.abs(q.poles - p.poles).max() > 1e-3) == taken
    assert np.abs(q.evaluate(*np.array([[0.0, 0.0]]).T) - X[0]).max() < 1e-12
    assert np.linalg.norm(q.poles - p.poles, axis=2).max() <= LIMIT
    assert np.linalg.norm(q.evaluate(*sides[0].T) - use[0].target, axis=1).max() <= LIMIT


@pytest.fixture(scope="module")
def tower():
    """A pyramid: four slanted walls and a floor. At its tip four faces meet."""
    base = BRepBuilderAPI_MakePolygon(gp_Pnt(-10, -8, 0), gp_Pnt(10, -8, 0), gp_Pnt(10, 8, 0),
                                      gp_Pnt(-10, 8, 0), True).Wire()  # fmt: skip
    loft = BRepOffsetAPI_ThruSections(True, True)
    loft.AddWire(base)
    loft.AddVertex(BRepBuilderAPI_MakeVertex(gp_Pnt(1.0, 0.5, 12.0)).Vertex())
    ref = ShapeHandle.from_shape(loft.Shape(), "tower")
    model = nurbs_convert(ref)
    P = [area_samples(ref, 1.0)[0]]
    P += [c.curve.evaluate(np.linspace(c.a, c.b, 15)) for c in edge_curves(model).values()]
    X = np.unique(np.round(np.vstack(P), 9), axis=0)
    return ref, model, X, associate(model, X, holdout_fraction=0.0, seed=0, max_mm=0.5)


def _bent(tower):
    """A transfer that bends all walls."""
    ref, model, X, assoc = tower
    z = X[:, 2] / 12.0
    U = np.c_[0.8 * np.sin(2.0 * z) + 0.1 * np.sin(X[:, 1] / 2.0), 0.5 * z**2,
              0.15 * np.sin(X[:, 0] / 3.0) * np.cos(X[:, 1] / 3.0)]  # fmt: skip
    U += np.random.default_rng(8).normal(0.0, 0.006, U.shape)
    opts = Mode3Options()
    plans = plan_faces(model, ref, assoc, X, U, opts, 0.1)
    return run_transfer(model, assoc, U, opts, target_mm=0.1, plans=plans)


def _at_tip(tower) -> tuple[float, dict]:
    """How far the walls miss the tip after a transfer that bends them all, and the report."""
    model, tr = tower[1], _bent(tower)
    V = vertex_positions(model.handle)
    tip = int(np.argmax(V[:, 2]))
    kept = {k for k, p in enumerate(tr.plans) if p.analytic is not None}
    curves, faces = edge_curves(model), model.handle.index.edge_faces
    far = [0.0]
    for e, ec in curves.items():
        for v, t in ((ec.v0, ec.a), (ec.v1, ec.b)):
            for k in faces[e] if v == tip and ec.curve is not None else ():
                if k not in kept:
                    uv = pcurve_uv(model, e, k, np.array([t]))[0]
                    S = tr.morphed[k].evaluate(uv[:, 0], uv[:, 1])[0]
                    far.append(float(np.linalg.norm(S - tr.skeleton.vertices[tip])))
    return max(far), tr.info["network"]


def test_the_report_describes_the_faces_that_are_delivered(tower, monkeypatch):
    """The steps at the corners change faces that meet their budgets already, three walls by more
    than 0.01 mm. The numbers in the report were those from before, and nothing told of the move."""
    first, plain = {}, MorphNetwork._followed

    def followed(self, k, nominal, predicted, traces, limit):
        c = plain(self, k, nominal, predicted, traces, limit)
        first[k] = c.solved, traces
        return replace(c, status=Status.CORRECTED)  # the report has the numbers of these faces

    monkeypatch.setattr(MorphNetwork, "_followed", followed)
    tr = _bent(tower)
    info, moved = tr.info["network"], {}
    for k, (before, traces) in first.items():
        after, said = tr.morphed[k], info["faces"][k + 1]
        gaps = [np.linalg.norm(after.evaluate(*q.uv.T) - q.target, axis=1) for q in traces]
        ratio = max((g / q.budget).max() for g, q in zip(gaps, traces, strict=True))
        assert said["gap_after_mm"] == pytest.approx(max(g.max() for g in gaps))
        assert said["violation_after"] == pytest.approx(ratio)
        assert said["poles_after"] == after.n_poles
        uv = np.vstack([q.uv for q in traces]).T
        moved[k + 1] = np.linalg.norm(after.evaluate(*uv) - before.evaluate(*uv), axis=1).max()
    listed = info["moved_at_corners_mm"]
    assert len(listed) >= 3
    assert all(far > VISIBLE_MM and far >= moved[k] for k, far in listed.items())
    assert {k for k, far in moved.items() if far > VISIBLE_MM} <= set(listed)


def test_the_walls_of_a_pyramid_meet_at_its_tip(tower, monkeypatch):
    """Without the two corner steps the walls miss the tip by what the budget of an edge allows; two
    that share only the tip would cross beside it. The first keeps them clear of each other along
    their edges, the second takes them exactly through the tip."""
    near, info = _at_tip(tower)
    assert info["corners"]["met"] >= 4
    assert info["corners"]["not_met"] == 0
    monkeypatch.setattr(MorphNetwork, "_through_corners", lambda self, sk, k, nom, new, use: new)
    first, _ = _at_tip(tower)
    monkeypatch.setattr(MorphNetwork, "_at_corners", lambda self, k, c, use, *_: (c, None, use))
    before, _ = _at_tip(tower)
    assert first <= 0.2 * AT_CORNER_MM
    assert near <= 0.2 * AT_CORNER_MM
    assert before > 3.0 * near
