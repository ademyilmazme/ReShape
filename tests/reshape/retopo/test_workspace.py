# ruff: noqa: PT018
"""The Retopology network on real and OCC-tessellated meshes: the initial network is Mode 1's
segmentation (benchmark mesh; a filleted block through ``facade.start``), the facade's file-based
edits run ``retopo.edit``, and edits and picks on a 10^5-triangle mesh stay interactive."""

from __future__ import annotations

import time
from collections import Counter

import numpy as np

from reshape.api import mesh_segmentation
from reshape.mesh.stl import mesh_sagitta, read_stl
from reshape.pipeline.mode1 import facet_cap
from reshape.recon.reconstruct import chord_cap
from reshape.retopo import facade
from reshape.retopo.curves import path, pick, vertex_normals
from reshape.retopo.edit import (
    _relabel_pieces,
    add_corner,
    adjacent_pairs,
    assign_triangles,
    boundary_vertices,
    fit_kind,
    from_segmentation,
    interior_edges,
    merge_regions,
    move_corner,
    regions_at,
    remove_corner,
    set_continuity,
    set_spec,
    split_region,
)
from reshape.retopo.network import Network, check, load

ABC = "step_abc_00002286_72d1dd9f30ff49aeb51e1cd1_000_coarse.stl"  # 7364 triangles, 70 regions
LARGE = "fe_simjeb_148.stl"  # 102 032 triangles
INTERACTIVE_S = 0.5  # every edit and pick on the large mesh (measured 2-40 ms)


def test_from_segmentation_is_mode1s_segmentation(bench_mesh):
    p = bench_mesh(ABC)
    stl = read_stl(p)
    assert mesh_sagitta(stl.vertices, stl.triangles) == stl.sagitta_mm
    assert chord_cap(stl.sagitta_mm) == facet_cap(stl)
    found: list = []
    net = from_segmentation(stl.vertices, stl.triangles, 0.10, origin=p.name, regions=found)
    seg = mesh_segmentation(p, tolerance="coarse")  # what a Mode 1 run at 0.10 mm segments
    assert np.array_equal(net.labels, seg.labels)
    assert {r: fit_kind(found[0].fits.get(r)) for r in net.regions().tolist()} == {
        row["region"]: row["kind"] for row in seg.regions
    }
    assert all(net.spec(r).kind == "auto" for r in net.regions().tolist())
    assert check(net) == []


def filleted_block_stl(folder):
    """A 40 x 30 x 20 block with its four vertical edges filleted (r 5), tessellated by
    ``reshape.kernel.tessellate`` and written as a binary STL."""
    from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
    from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCC.Core.gp import gp_Pnt
    from OCC.Core.TopAbs import TopAbs_EDGE
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopoDS import topods

    from reshape.kernel import ShapeHandle, tessellate

    box = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 40.0, 30.0, 20.0).Shape()
    fillet = BRepFilletAPI_MakeFillet(box)
    ex = TopExp_Explorer(box, TopAbs_EDGE)
    while ex.More():
        edge = topods.Edge(ex.Current())
        c = BRepAdaptor_Curve(edge)
        if abs(c.Value(c.LastParameter()).Z() - c.Value(c.FirstParameter()).Z()) > 1e-6:
            fillet.Add(5.0, edge)
        ex.Next()
    m = tessellate(ShapeHandle.from_shape(fillet.Shape(), "filleted block"), 0.02, 0.3)
    P = np.asarray(m.vertices)[np.asarray(m.triangles)]
    rec = np.zeros(len(P), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["v"] = P
    out = folder / "filleted_block.stl"
    with out.open("wb") as f:
        f.write(b"\0" * 80 + np.uint32(len(P)).tobytes() + rec.tobytes())
    return out


def test_a_filleted_block_starts_as_planes_and_fillets_with_g1_seams(tmp_path):
    view = facade.start(filleted_block_stl(tmp_path), tmp_path / "session")
    assert view["problems"] == []
    net = load(view["file"])
    kind = {int(r): f["kind"] for r, f in view["fits"].items()}  # Mode 1's, from the seeded cache
    assert Counter(kind.values()) == {"plane": 6, "cylinder": 4}
    assert all(f["ok"] and f["cached"] for f in view["fits"].values())
    assert Counter(net.continuity.values()) == {"G0": 16, "G1": 8}
    assert all("cylinder" in (kind[a], kind[b]) for (a, b), c in net.continuity.items()
               if c == "G1")  # fmt: skip
    # the facade's file-based edits: a fillet merged with its two tangent planes
    fil = next(r for r, k in kind.items() if k == "cylinder")
    sides = [b if a == fil else a for (a, b), c in net.continuity.items()
             if c == "G1" and fil in (a, b)]  # fmt: skip
    done = facade.edit(view["file"], tmp_path / "session" / "v001", "merge_regions",
                       regions=[fil, *sides])  # fmt: skip
    assert done["ok"] and done["problems"] == [] and len(done["regions"]) == 8
    refused = facade.edit(view["file"], tmp_path / "session" / "v002", "set_continuity",
                          a=fil, b=fil, value="G1")  # fmt: skip
    assert not refused["ok"] and "two different regions" in refused["message"]


def grid_network(V, T, cells: int = 4) -> Network:
    """Regions of a large mesh for timing: the triangles in each cell of a cells^3 grid over its
    box, each edge-connected piece its own region."""
    c = V[T].mean(axis=1)
    lo, hi = c.min(axis=0), c.max(axis=0)
    ijk = np.floor((c - lo) / (hi - lo) * (cells - 1e-9)).astype(np.int64)
    _, _, tri = interior_edges(T, len(V))
    labels, _ = _relabel_pieces((ijk[:, 0] * cells + ijk[:, 1]) * cells + ijk[:, 2], tri)
    return Network(V, T, labels)


def disk_region(net: Network) -> int:
    """The largest region whose triangles form a disk (Euler characteristic 1)."""
    best, size = -1, 0
    for r in net.regions().tolist():
        T = net.triangles[net.labels == r]
        n = len(net.vertices)
        he = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        e = len(np.unique(he.min(axis=1) * n + he.max(axis=1)))
        if len(np.unique(T)) - e + len(T) == 1 and len(T) > size:
            best, size = r, len(T)
    return best


def test_edits_and_picks_on_a_large_mesh_are_interactive(bench_mesh):
    stl = read_stl(bench_mesh(LARGE))
    V, T = stl.vertices, stl.triangles
    net = grid_network(V, T)
    assert len(T) > 100_000 and check(net) == []
    seconds: dict[str, float] = {}

    def timed(name, f, *args):
        t0 = time.perf_counter()
        out = f(*args)
        seconds[name] = time.perf_counter() - t0
        if isinstance(out, Network):
            assert check(out) == [], name
        return out

    _, pairs, tri = interior_edges(T, len(V))
    r = disk_region(net)
    rv = np.unique(T[net.labels == r])
    rb = np.intersect1d(boundary_vertices(net.labels, pairs, tri), rv)
    i = rb[np.argmax(np.linalg.norm(V[rb] - V[rb].mean(axis=0), axis=1))]
    split = None
    for j in rb[np.argsort(-np.linalg.norm(V[rb] - V[i], axis=1))[:5]]:
        cut = timed("path", path, net, int(i), int(j), r)
        try:
            split = timed("split_region", split_region, net, cut)
            break
        except ValueError:  # a path along the region's own boundary divides nothing
            continue
    assert split is not None and len(split.regions()) == len(net.regions()) + 1
    timed("path (whole mesh)", path, net, int(i), int(j))
    N = vertex_normals(V, T)
    hit = timed("pick", pick, net, V[i] + 500.0 * N[i], -N[i])
    assert hit is not None
    count = np.bincount(net.labels)
    a, b = max(sorted(adjacent_pairs(net.labels, tri)), key=lambda q: min(count[list(q)]))
    timed("merge_regions", merge_regions, net, [a, b])
    for v in rb[:: max(1, len(rb) // 10)]:
        fan = np.flatnonzero((T == v).any(axis=1))
        try:
            timed("assign_triangles", assign_triangles, net, fan, r)
            break
        except ValueError:
            continue
    assert "assign_triangles" in seconds
    two = rb[regions_at(net, rb) == 2]
    net2 = timed("add_corner", add_corner, net, int(two[0]))
    net3 = timed("move_corner", move_corner, net2, int(two[0]), int(two[-1]))
    timed("remove_corner", remove_corner, net3, int(two[-1]))
    timed("set_spec", set_spec, net, r, "bspline", True)
    timed("set_continuity", set_continuity, net, a, b, "G1")
    slow = {k: round(s, 3) for k, s in seconds.items() if s > INTERACTIVE_S}
    assert not slow, slow
