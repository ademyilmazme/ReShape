# ruff: noqa: PT018
"""Edits of the Retopology network (``retopo.edit``) on synthetic meshes: semantics of merge,
split, brush, corners, specs and continuity; every result keeps ``network.check`` empty; the
input network is never changed; impossible edits say why."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.retopo.curves import path
from reshape.retopo.edit import (
    _relabel_pieces,
    add_corner,
    assign_triangles,
    fit_kind,
    from_segmentation,
    interior_edges,
    merge_regions,
    move_corner,
    remove_corner,
    set_continuity,
    set_spec,
    split_region,
)
from reshape.retopo.network import (
    Network,
    PatchSpec,
    check,
    curves,
    edge_pairs,
    junctions,
    topology_vertices,
)

TOP, Y0, X0, X1 = 5, 2, 0, 1  # box faces z = 10, y = 0, x = 0, x = 30 (grid 3.75 x 2.5 x 1.25)


def snapshot(net: Network):
    return (net.labels.copy(), dict(net.specs), dict(net.continuity), net.corners)


def unchanged(net: Network, snap) -> bool:
    labels, specs, cont, corners = snap
    return (np.array_equal(net.labels, labels) and net.specs == specs
            and net.continuity == cont and net.corners == corners)  # fmt: skip


def line(net, vertex_at, points, region=None):
    """A curve on the mesh through the points (vertices nearest them), joined by ``path``."""
    ids = [vertex_at(net, p) for p in points]
    parts = [path(net, a, b, region) for a, b in zip(ids, ids[1:], strict=False)]
    return np.concatenate([parts[0]] + [p[1:] for p in parts[1:]])


# -- helpers ----------------------------------------------------------------------------------


def test_interior_edges_match_the_network_definition(box):
    keys, pairs, tri = interior_edges(box.triangles, len(box.vertices))
    e_ref, t_ref = edge_pairs(box)
    assert np.array_equal(pairs, e_ref)
    assert np.array_equal(np.sort(tri, axis=1), np.sort(t_ref, axis=1))
    assert np.all(np.diff(keys) > 0)


def test_a_region_in_two_pieces_becomes_two_regions(box):
    labels = box.labels.copy()
    labels[box.labels == X1] = X0  # opposite faces x = 0 and x = 30 share a label
    _, _, tri = interior_edges(box.triangles, len(box.vertices))
    new, origin = _relabel_pieces(labels, tri)
    assert len(np.unique(new)) == 6
    assert check(Network(box.vertices, box.triangles, new)) == []
    assert sorted(origin.values()).count(X0) == 2


# -- the initial network ----------------------------------------------------------------------


def test_from_segmentation_of_a_box_is_six_planes_with_sharp_edges(make_box):
    V, T, _ = make_box(4)
    found: list = []
    net = from_segmentation(V, T, 0.10, origin="box", regions=found)
    assert check(net) == []
    assert len(net.regions()) == 6
    assert {net.spec(r).kind for r in net.regions().tolist()} == {"auto"}  # Mode 1 decides
    assert {fit_kind(f) for f in found[0].fits.values()} == {"plane"}
    assert len(net.continuity) == 12 and set(net.continuity.values()) == {"G0"}
    assert len(curves(net)) == 12 and len(junctions(net)) == 8
    assert net.tol_mm == 0.10 and net.origin == "box"
    with pytest.raises(ValueError, match="positive"):
        from_segmentation(V, T, 0.0)


# -- merge ------------------------------------------------------------------------------------


def test_merge_keeps_the_invariants_spec_and_agreeing_continuity(box):
    net = set_spec(set_spec(box, TOP, "plane"), Y0, "plane")
    net = set_continuity(set_continuity(net, X0, TOP, "G0"), X0, Y0, "G0")
    net = set_continuity(set_continuity(net, X1, TOP, "G1"), X1, Y0, "G0")
    snap = snapshot(net)
    merged = merge_regions(net, [TOP, Y0])
    assert unchanged(net, snap)
    assert check(merged) == []
    assert len(merged.regions()) == 5 and Y0 in merged.regions()  # a tie keeps the smaller id
    assert merged.spec(Y0) == PatchSpec("plane")
    assert merged.continuity[(X0, Y0)] == "G0"  # both merged faces agreed
    assert merged.continuity[(X1, Y0)] == "auto"  # they disagreed
    assert len(curves(merged)) == 12 - 1 - 2
    other = merge_regions(set_spec(net, Y0, "cylinder"), [TOP, Y0])
    assert other.spec(Y0).kind == "auto"


def test_merge_refuses_apart_regions_locked_regions_and_unknown_ids(box):
    with pytest.raises(ValueError, match="several pieces"):
        merge_regions(box, [X0, X1])  # opposite faces
    with pytest.raises(ValueError, match="locked"):
        merge_regions(set_spec(box, TOP, "plane", locked=True), [TOP, Y0])
    with pytest.raises(ValueError, match="no region 9"):
        merge_regions(box, [TOP, 9])
    with pytest.raises(ValueError, match="at least two"):
        merge_regions(box, [TOP])


def test_merging_dissolves_a_corner_on_the_vanished_boundary_only(box, vertex_at):
    a = vertex_at(box, (15.0, 0.0, 10.0))  # on the curve between TOP and Y0
    b = vertex_at(box, (0.0, 10.0, 10.0))  # on the curve between TOP and X0
    net = add_corner(add_corner(box, a), b)
    merged = merge_regions(net, [TOP, Y0])
    assert merged.corners == frozenset({b})
    assert check(merged) == []


# -- split ------------------------------------------------------------------------------------


def test_split_along_a_curve_from_boundary_to_boundary(box, vertex_at):
    net = set_spec(box, TOP, "plane")
    net = set_continuity(set_continuity(net, X0, TOP, "G0"), Y0, TOP, "G1")
    cut = line(net, vertex_at, [(0.0, 10.0, 10.0), (30.0, 10.0, 10.0)], TOP)
    snap = snapshot(net)
    two = split_region(net, cut)
    assert unchanged(net, snap)
    assert check(two) == []
    new = int(two.labels.max())
    assert new == 6 and np.bincount(two.labels)[[TOP, new]].tolist() == [64, 64]
    assert two.spec(new) == PatchSpec("plane")
    assert two.continuity[(X0, TOP)] == "G0" and two.continuity[(X0, new)] == "G0"
    near_y0 = TOP if (Y0, TOP) in two.continuity else new  # only the piece at y = 0 keeps it
    assert two.continuity[(Y0, near_y0)] == "G1"
    assert {int(cut[0]), int(cut[-1])} <= junctions(two)
    assert len(curves(two)) == 12 + 1 + 2  # the drawn curve; two curves split at its ends


def test_a_closed_loop_cuts_out_an_island_with_a_closed_curve(box, vertex_at):
    loop = line(box, vertex_at, [(7.5, 5.0, 10.0), (22.5, 5.0, 10.0), (22.5, 15.0, 10.0),
                                 (7.5, 15.0, 10.0), (7.5, 5.0, 10.0)], TOP)  # fmt: skip
    net = split_region(box, loop)
    assert check(net) == []
    island = int(net.labels.max())
    assert np.bincount(net.labels)[island] == 4 * 4 * 2
    ring = [c for c in curves(net) if island in c.regions]
    assert len(ring) == 1 and ring[0].closed and ring[0].regions == (TOP, island)


def test_split_refuses_curves_that_do_not_divide_or_are_not_mesh_edges(box, vertex_at):
    dangling = line(box, vertex_at, [(0.0, 10.0, 10.0), (15.0, 10.0, 10.0)], TOP)
    with pytest.raises(ValueError, match="does not divide"):
        split_region(box, dangling)
    along = line(box, vertex_at, [(0.0, 0.0, 10.0), (30.0, 0.0, 10.0)], TOP)  # TOP | Y0 boundary
    with pytest.raises(ValueError, match="divides neither"):
        split_region(box, along)
    a, b = vertex_at(box, (0.0, 10.0, 10.0)), vertex_at(box, (30.0, 10.0, 10.0))
    with pytest.raises(ValueError, match="not joined by a mesh edge"):
        split_region(box, [a, b])
    cross = line(box, vertex_at, [(15.0, 10.0, 10.0), (15.0, 0.0, 5.0)])  # TOP into Y0
    with pytest.raises(ValueError, match="several regions"):
        split_region(box, cross)
    full = line(box, vertex_at, [(0.0, 10.0, 10.0), (30.0, 10.0, 10.0)], TOP)
    with pytest.raises(ValueError, match="locked"):
        split_region(set_spec(box, TOP, "plane", locked=True), full)


def test_a_tube_needs_two_seams_and_a_ring_cuts_it_in_two(cylinder):
    n = 48
    seam = path(cylinder, 0, 24 * n, 0)  # bottom to top at angle 0
    with pytest.raises(ValueError, match="does not divide"):
        split_region(cylinder, seam)
    # down again at angle pi after running along the top rim: two seams
    rim = path(cylinder, 24 * n, 24 * n + n // 2, 0)
    back = path(cylinder, 24 * n + n // 2, n // 2, 0)
    two = split_region(cylinder, np.concatenate([seam, rim[1:], back[1:]]))
    assert check(two) == [] and len(two.regions()) == 4
    ring = np.concatenate([path(cylinder, 12 * n, 12 * n + 16, 0),
                           path(cylinder, 12 * n + 16, 12 * n + 32, 0)[1:],
                           path(cylinder, 12 * n + 32, 12 * n, 0)[1:]])  # fmt: skip
    assert np.all(ring // n == 12)  # the ring follows the circle at mid height
    bands = split_region(cylinder, ring)
    assert check(bands) == []
    assert np.bincount(bands.labels)[[0, 3]].tolist() == [12 * n * 2, 12 * n * 2]
    assert sum(c.closed for c in curves(bands)) == 3


# -- brush ------------------------------------------------------------------------------------


def top_cells(net, cells):
    """Triangles of the top face's grid cells ``(i, j)`` (3.75 x 2.5 mm)."""
    c = net.vertices[net.triangles].mean(axis=1)
    on = net.labels == TOP
    ij = np.floor(c[:, :2] / [3.75, 2.5]).astype(int)
    return np.flatnonzero(on & np.isin(ij[:, 0] * 100 + ij[:, 1], [i * 100 + j for i, j in cells]))


def test_brush_moves_triangles_and_keeps_regions_connected(box):
    strip = top_cells(box, [(i, 0) for i in range(8)])  # the row along y = 0
    snap = snapshot(box)
    net = assign_triangles(box, strip, Y0)
    assert unchanged(box, snap)
    assert check(net) == []
    assert np.bincount(net.labels)[[TOP, Y0]].tolist() == [112, 144]
    island = assign_triangles(box, top_cells(box, [(3, 3), (4, 3), (3, 4), (4, 4)]))
    assert check(island) == [] and int(island.labels.max()) == 6
    assert island.spec(6) == PatchSpec()


def test_brush_refuses_disconnecting_and_locked_edits(box):
    column = top_cells(box, [(4, j) for j in range(8)])  # cuts the top face in two
    with pytest.raises(ValueError, match="region 5 would be in several pieces"):
        assign_triangles(box, column, Y0)
    apart = top_cells(box, [(1, 3), (6, 3)])
    with pytest.raises(ValueError, match="brushed triangles would be in several pieces"):
        assign_triangles(box, apart)
    strip = top_cells(box, [(i, 0) for i in range(8)])
    with pytest.raises(ValueError, match="locked"):
        assign_triangles(set_spec(box, TOP, "plane", locked=True), strip, Y0)
    with pytest.raises(ValueError, match="locked"):
        assign_triangles(set_spec(box, Y0, "plane", locked=True), strip, Y0)
    with pytest.raises(ValueError, match="already belong"):
        assign_triangles(box, strip, TOP)


# -- topology vertices ------------------------------------------------------------------------


def test_corners_are_added_moved_and_removed_on_boundaries(box, vertex_at):
    a = vertex_at(box, (15.0, 0.0, 10.0))
    b = vertex_at(box, (7.5, 0.0, 10.0))
    inner = vertex_at(box, (15.0, 10.0, 10.0))
    corner = vertex_at(box, (0.0, 0.0, 10.0))
    net = add_corner(box, a)
    assert check(net) == [] and a in topology_vertices(net) and len(curves(net)) == 13
    moved = move_corner(net, a, b)
    assert check(moved) == [] and moved.corners == frozenset({b})
    assert remove_corner(moved, b).corners == frozenset()
    for bad, what in [(lambda: add_corner(box, inner), "not on a region boundary"),
                      (lambda: add_corner(box, corner), "already a topology vertex"),
                      (lambda: add_corner(net, a), "already a topology vertex"),
                      (lambda: move_corner(net, a, inner), "not on a region boundary"),
                      (lambda: move_corner(net, corner, b), "junction"),
                      (lambda: move_corner(net, b, a), "not a corner"),
                      (lambda: remove_corner(net, corner), "junction"),
                      (lambda: remove_corner(net, b), "not a corner"),
                      (lambda: add_corner(net, 10**6), "not a mesh vertex")]:  # fmt: skip
        with pytest.raises(ValueError, match=what):
            bad()


# -- specs and continuity ---------------------------------------------------------------------


def test_spec_and_continuity_are_validated(box):
    net = set_spec(box, TOP, "cylinder", locked=True)
    assert net.spec(TOP) == PatchSpec("cylinder", True) and box.spec(TOP) == PatchSpec()
    assert set_spec(net, TOP, "cylinder").spec(TOP).locked is False  # unlocking
    with pytest.raises(ValueError, match="unknown patch kind"):
        set_spec(box, TOP, "nurbs")
    with pytest.raises(ValueError, match="no region"):
        set_spec(box, 42, "plane")
    net = set_continuity(box, TOP, Y0, "G1")
    assert net.continuity == {(Y0, TOP): "G1"} and check(net) == []
    with pytest.raises(ValueError, match="do not touch"):
        set_continuity(box, X0, X1, "G1")
    with pytest.raises(ValueError, match="unknown continuity"):
        set_continuity(box, TOP, Y0, "G2")
    with pytest.raises(ValueError, match="two different regions"):
        set_continuity(box, TOP, TOP, "G1")
