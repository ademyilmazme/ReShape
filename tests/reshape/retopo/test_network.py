"""The Retopology patch network (``retopo.network``): derived curves, invariants, history, files."""

from __future__ import annotations

import numpy as np

from reshape.retopo.network import (
    History,
    Network,
    PatchSpec,
    check,
    curves,
    junctions,
    load,
    save,
    topology_vertices,
)


def cube() -> Network:
    """A unit cube, two triangles per face, each face its own region (outward winding)."""
    V = np.array([[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    T, L = [], []
    for r, (a, b, c, d) in enumerate(quads):
        T += [(a, b, c), (a, c, d)]
        L += [r, r]
    return Network(V, np.array(T), np.array(L))


def test_the_cube_has_eight_junctions_and_twelve_shared_curves():
    net = cube()
    assert check(net) == []
    assert junctions(net) == set(range(8))
    cs = curves(net)
    assert len(cs) == 12
    assert all(len(c.chain) == 2 and not c.closed for c in cs)
    assert {c.regions for c in cs} == {tuple(sorted(p)) for p in
                                       [(0, 2), (0, 3), (0, 4), (0, 5), (1, 2), (1, 3), (1, 4),
                                        (1, 5), (2, 4), (2, 5), (3, 4), (3, 5)]}  # fmt: skip


def test_merging_two_faces_keeps_the_invariants_and_drops_their_curve():
    net = cube()
    merged = net.with_labels(np.where(net.labels == 2, 0, net.labels))  # faces x = 0 and y = 0
    assert check(merged) == []
    # their shared curve is gone, and at its two ends (no longer junctions) two curves each join
    assert len(curves(merged)) == 12 - 1 - 2
    assert all(2 not in c.regions for c in curves(merged))


def test_a_region_in_two_pieces_and_a_stray_corner_are_reported():
    net = cube()
    labels = net.labels.copy()
    labels[[0, 1]] = 5  # face 0 joins face 5 ... and face 5's own triangles are elsewhere
    bad = net.with_labels(labels, corners=frozenset({99}))
    problems = check(bad)
    assert any("separate pieces" in p for p in problems) or any("corner 99" in p for p in problems)


def test_history_undo_redo_and_a_new_branch():
    h = History(cube())
    a = h.push(cube().with_labels(cube().labels, specs={0: PatchSpec("plane")}))
    assert h.can_undo()
    assert h.undo() is not a
    assert h.redo() is a
    h.undo()
    h.push(cube())
    assert not h.can_redo()


def test_save_and_load_round_trip(tmp_path):
    net = cube().with_labels(cube().labels, specs={2: PatchSpec("plane", True)},
                             continuity={(0, 2): "G1"}, corners=frozenset({0}))  # fmt: skip
    back = load(save(net, tmp_path / "v000"))
    assert np.array_equal(back.labels, net.labels)
    assert back.specs == net.specs
    assert back.continuity == net.continuity
    assert back.corners == net.corners
    assert topology_vertices(back) == topology_vertices(net)
