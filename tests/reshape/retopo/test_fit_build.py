# ruff: noqa: PT018
"""Fits and solids of the Retopology workspace (``retopo.fit``, ``retopo.build``): Mode 1's
fitters, acceptance, assembly and checks on a network's regions, the per-region cache, G1
across curves next to B-spline patches, and an untouched segmentation reproducing Mode 1."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepOffsetAPI import BRepOffsetAPI_MakePipe
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.GeomAPI import GeomAPI_PointsToBSpline
from OCC.Core.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt
from OCC.Core.TColgp import TColgp_Array1OfPnt
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from reshape.core.tolerance import ErrorBudget
from reshape.kernel import ShapeHandle, tessellate
from reshape.mesh.stl import mesh_sagitta, read_stl
from reshape.recon import reconstruct as assembly
from reshape.recon.network import Network, PatchSpec, curves, load, save
from reshape.recon.reconstruct import chord_cap, reconstruct
from reshape.recon.regions import find_regions
from reshape.retopo import facade
from reshape.retopo.build import Allowed, _checks, build_solid, deviation
from reshape.retopo.fit import fit_regions, load_fit, mesh_context, save_fit, tolerances
from reshape.validation import facesep

TOL = 0.10


def _write_stl(path: Path, V: np.ndarray, T: np.ndarray) -> Path:
    t = V[T].astype(np.float32)
    rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), t
    path.write_bytes(b"\0" * 80 + np.uint32(len(T)).tobytes() + rec.tobytes())
    return path


def _mesh(shape, path: Path, lin: float, ang: float):
    """The closed mesh of an OCC shape as Mode 1 reads it (an STL through ``read_stl``)."""
    fm = tessellate(ShapeHandle.from_shape(shape, "test"), lin, ang)
    stl = read_stl(_write_stl(path, np.asarray(fm.vertices), np.asarray(fm.triangles)))
    assert stl.watertight and stl.winding_consistent
    return stl.vertices, stl.triangles


def _mode1_net(V, T, **kw) -> Network:
    """A network on Mode 1's own segmentation of the mesh at ``TOL``."""
    reg = find_regions(V, T, fit_tol_mm=TOL * ErrorBudget().surface_share,
                       facet_cap_mm=chord_cap(mesh_sagitta(V, T)))  # fmt: skip
    return Network(V, T, reg.labels, tol_mm=TOL, **kw)


def _box_net() -> Network:
    """A 40 x 30 x 20 box, two triangles per face, each face its own region."""
    V = np.array([[x, y, z] for x in (0.0, 40.0) for y in (0.0, 30.0) for z in (0.0, 20.0)])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    T, L = [], []
    for r, (a, b, c, d) in enumerate(quads):
        T += [(a, b, c), (a, c, d)]
        L += [r, r]
    return Network(V, np.array(T), np.array(L), tol_mm=TOL)


@pytest.fixture(scope="module")
def cylinder(tmp_path_factory):
    shape = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 10.0, 25.0).Shape()
    V, T = _mesh(shape, tmp_path_factory.mktemp("cyl") / "cyl.stl", 0.05, 0.4)
    net = _mode1_net(V, T)
    side = max(net.regions().tolist(), key=lambda r: np.ptp(V[np.unique(T[net.labels == r])][:, 2]))
    return net, side


@pytest.fixture(scope="module")
def filleted(tmp_path_factory):
    """A 40 x 30 x 20 block with one edge (along y at x = 40, z = 20) rounded, radius 8."""
    box = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 40.0, 30.0, 20.0).Shape()
    mk = BRepFilletAPI_MakeFillet(box)
    ex = TopExp_Explorer(box, TopAbs_EDGE)
    while ex.More():
        c = BRepAdaptor_Curve(topods.Edge(ex.Current()))
        ends = [c.Value(c.FirstParameter()), c.Value(c.LastParameter())]
        if all(abs(p.X() - 40.0) < 1e-9 and abs(p.Z() - 20.0) < 1e-9 for p in ends):
            mk.Add(8.0, topods.Edge(ex.Current()))
        ex.Next()
    V, T = _mesh(mk.Shape(), tmp_path_factory.mktemp("fillet") / "fillet.stl", 0.2, 0.3)
    return V, T


def test_a_box_of_six_planes_is_a_valid_box_on_the_mesh():
    net = _box_net()
    fits = fit_regions(net)
    assert all(f.ok and f.kind == "plane" for f in fits.values())
    handle, info = build_solid(net, fits)
    assert handle is not None, info.get("failed")
    assert info["level"] == "complete"
    assert info["checks"]["valid"] and info["checks"]["free_edges"] == 0
    assert handle.index.surface_type_counts() == {"plane": 6}
    d, bound = deviation(net, handle, with_bound=True)
    assert d.max() < 1e-9 and bound <= 0.1 * TOL
    cs = info["curves"]
    assert len(cs) == 12 and all(c["edges"] == 1 for c in cs)
    assert all(c["gap_mm"] < 1e-9 and abs(c["angle_deg"] - 90.0) < 1e-6 for c in cs)
    assert {c["continuity"] for c in cs} == {"G0"}  # sharp mesh edges
    json.dumps(info)  # what a front end receives: JSON-safe
    json.dumps({r: f.to_dict() for r, f in fits.items()})


def _pyramid(noise_mm: float, n: int = 6):
    """A pyramid 20 x 20 x 12 mm with ``n * n`` triangles per side (regions 0 to 3; 4: its base),
    every vertex moved at random."""
    base = np.array([[0, 0, 0], [20, 0, 0], [20, 20, 0], [0, 20, 0]], float)
    top, index, T, L = np.array([10.0, 10.0, 12.0]), {}, [], []

    def at(p) -> int:
        return index.setdefault(tuple(np.round(p, 9).tolist()), len(index))

    for r in range(4):
        a, b = base[r], base[(r + 1) % 4]
        rows = [[at(top + i / n * (a - top) + j / n * (b - a)) for j in range(i + 1)]
                for i in range(n + 1)]  # fmt: skip
        for up, low in zip(rows, rows[1:], strict=False):
            T += [[up[j], low[j], low[j + 1]] for j in range(len(up))]
            T += [[up[j], low[j + 1], up[j + 1]] for j in range(len(up) - 1)]
        T += [[at((10.0, 10.0, 0.0)), rows[n][j + 1], rows[n][j]] for j in range(n)]
        L += [r] * (n * n) + [4] * n
    noise = np.random.default_rng(1).normal(0, noise_mm, (len(index), 3))
    return np.array(list(index)) + noise, np.array(T), np.array(L)


def test_four_planes_that_share_a_corner_meet_in_one_point():
    """Surfaces that meet are adjusted to one another before the solid is built, as in Mode 1:
    fitted one by one, the fourth plane passes the corner of the others at 0.0055 mm."""
    net = Network(*_pyramid(0.01), tol_mm=TOL)
    handle, info = build_solid(net, fit_regions(net))
    assert info["level"] == "complete"
    faces = [BRepAdaptor_Surface(handle.index.face(k)).Plane() for k in handle.index.faces]
    planes = np.array([p.Coefficients() for p in faces])  # n x + d = 0
    sides = planes[np.abs(planes[:, 2]) < 0.99]
    assert len(sides) == 4
    corner = np.linalg.solve(sides[:3, :3], -sides[:3, 3])
    assert abs(sides[3, :3] @ corner + sides[3, 3]) < 1e-6


def test_the_facade_builds_a_saved_network_and_reuses_its_fits(tmp_path):
    net_file = save(_box_net(), tmp_path / "v000")
    out = facade.build(net_file, tmp_path / "v000.brep")
    assert out["level"] == "complete" and Path(out["brep"]).is_file()
    assert len(out["deviation"]) == 8 and float(np.max(out["deviation"])) < 1e-9
    again = facade.build(net_file, tmp_path / "v001.brep", regions=[0])
    assert [again["fits"][r]["cached"] for r in range(6)] == [False] + [True] * 5


def _split_top(make_box) -> tuple[Network, int, int]:
    """A box with a region (6) cut out of its top face, and the region (5) of the rest of it."""
    V, T, face = make_box(8, (40.0, 30.0, 20.0))
    part = (face == 5) & (V[T][:, :, 0].max(axis=1) <= 10.0 + 1e-9)
    assert part.any()
    return Network(V, T, np.where(part, 6, face), tol_mm=TOL), 6, 5


def _refuse(monkeypatch, region: int) -> None:
    """The face of ``region`` cannot be built, whatever its surface."""
    real = assembly.arrangement_solid

    def build(V, T, labels, fits, **kw):
        if region in fits:
            return None, {"labels": {"failed_regions": {region: f"face of region {region}: no"}}}
        return real(V, T, labels, fits, **kw)

    monkeypatch.setattr(assembly, "arrangement_solid", build)


@pytest.mark.parametrize("spec", [PatchSpec(), PatchSpec(locked=True), PatchSpec("plane")])
def test_a_region_left_to_the_build_is_repaired_and_a_decided_one_is_not(make_box, monkeypatch,
                                                                         spec):  # fmt: skip
    net, part, rest = _split_top(make_box)
    net = net.with_labels(net.labels, specs={part: spec})
    _refuse(monkeypatch, part)
    handle, info = build_solid(net, fit_regions(net))
    assert handle is not None, info.get("failed")
    if spec == PatchSpec():  # as Mode 1: its neighbour's surface holds it
        assert (info["level"], info["faceted_regions"]) == ("complete", [])
        assert info["changed_regions"] == [{"region": part, "now": [rest]}]
    else:
        assert (info["level"], info["faceted_regions"]) == ("partial", [part])
        assert info["changed_regions"] == []


def test_the_repair_gives_nothing_to_a_region_the_user_decided_on(make_box):
    net, part, rest = _split_top(make_box)
    fits = {r: f.value for r, f in fit_regions(net).items()}
    args = (net.vertices, net.triangles, net.labels, fits, part)
    new = Allowed(net, mesh_context(net)).dissolve(*args)
    assert new is not None and set(new[net.labels == part].tolist()) == {rest}
    decided = net.with_labels(net.labels, specs={rest: PatchSpec("plane")})
    repair = Allowed(decided, mesh_context(decided))
    assert repair.dissolve(*args) is None
    assert repair.merge(*args, {rest}) is None
    assert Allowed(net, mesh_context(net)).refit(net.labels, rest) is not None
    assert repair.refit(net.labels, rest) is None


def test_regions_on_one_surface_are_read_back_on_one(make_box, tmp_path):
    """The assembly knows a surface by its object: the pieces of a region of Mode 1 share one."""
    from reshape.retopo.fit import seed_segmentation

    net, part, rest = _split_top(make_box)
    fits = {r: f.value for r, f in fit_regions(net).items()}
    fits[part] = fits[rest]
    seed_segmentation(net, net.labels, fits, {}, tmp_path)
    back = fit_regions(net, None, tmp_path)
    assert all(f.cached for f in back.values())
    assert back[part].params is back[rest].params
    assert len({id(f.params) for f in back.values()}) == 6


def _pocket(depth: float):
    """A block 20 x 15 x 10 with a pocket from its top; its floor at ``-depth``."""

    def rect(x0, x1, y0, y1, z):
        return [[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]]

    V = rect(0, 20, 0, 15, 0) + rect(0, 20, 0, 15, 10) + rect(7, 13, 5, 10, 10)
    V, T = np.array(V + rect(7, 13, 5, 10, -depth), float), [[0, 2, 1], [0, 3, 2]]
    for i in range(4):
        j = (i + 1) % 4
        for a in (0, 4, 8):  # the outer walls, the ring on top, the walls of the pocket
            T += [[a + i, a + j, a + 4 + j], [a + i, a + 4 + j, a + 4 + i]]
    return V, np.array([*T, [12, 13, 14], [12, 14, 15]])


def test_a_solid_that_crosses_itself_is_told_and_goes_with_the_export(tmp_path):
    for depth, verdict in ((0.3, "fail"), (-0.3, "pass")):
        V, T = _pocket(depth)
        s = facade.start(_write_stl(tmp_path / "p.stl", V, T), tmp_path / verdict)
        out = facade.build(s["file"], tmp_path / verdict / "v001.brep")
        assert out["level"] == "complete" and out["checks"]["valid"] and out["checks"]["closed"]
        assert out["checks"]["self_intersection"] == verdict
        bottom = int(np.asarray(s["labels"])[0])
        assert all(bottom in pair for pair in out["checks"]["crossing_regions"])
        assert bool(out["checks"]["crossing_regions"]) is (verdict == "fail")
        step = facade.export_step(out["brep"], tmp_path / f"{verdict}.step")
        said = json.loads(Path(step).with_suffix(".report.json").read_text(encoding="utf-8"))
        assert said["checks"] == json.loads(json.dumps(out["checks"]))
        assert said["level"] == "complete" and said["deviation"]["max_mm"] < TOL


def _crossing_pipe():
    """A pipe of radius 1 along a line that crosses itself: its side is one face."""
    t = np.linspace(-1.35, 1.35, 25)
    line = np.c_[10 * (t**3 - t), 10 * t**2, 0 * t]
    points = TColgp_Array1OfPnt(1, len(line))
    for i, p in enumerate(line.tolist()):
        points.SetValue(i + 1, gp_Pnt(*p))
    spine = BRepBuilderAPI_MakeEdge(GeomAPI_PointsToBSpline(points).Curve()).Edge()
    start = gp_Ax2(gp_Pnt(*line[0].tolist()), gp_Dir(*(line[1] - line[0]).tolist()))
    rim = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(gp_Circ(start, 1.0)).Edge()).Wire()
    disc = BRepBuilderAPI_MakeFace(rim).Face()
    shape = BRepOffsetAPI_MakePipe(BRepBuilderAPI_MakeWire(spine).Wire(), disc).Shape()
    return ShapeHandle.from_shape(shape, "pipe")


def test_a_face_that_crosses_itself_is_told_with_its_region(monkeypatch):
    """The check names such a face alone, not a pair. (The exact search on it ends after a minute
    without a result; it is left out here.)"""
    monkeypatch.setattr(facesep, "FACE_BUDGET_S", 0.0)
    pipe = _crossing_pipe()
    region = np.where([t == "bspline" for t in pipe.index.surface_types], 7, 4)
    said = _checks(pipe, region)
    assert said["self_intersection"] == "fail" and said["crossing_regions"] == [(7, 7)]


def test_corners_that_touch_at_a_point_are_counted():
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut

    from reshape.recon.checks import solid_checks

    solid = BRepPrimAPI_MakeBox(gp_Pnt(0, 0, 0), 40.0, 30.0, 20.0).Shape()
    for corner in (gp_Pnt(10, 10, 10), gp_Pnt(20, 15, 5)):  # two pockets, corner to corner
        size = (10.0, 5.0, 15.0) if corner.X() == 10 else (10.0, 5.0, 5.0)
        solid = BRepAlgoAPI_Cut(solid, BRepPrimAPI_MakeBox(corner, *size).Shape()).Shape()
    s2 = next(c for c in solid_checks(ShapeHandle.from_shape(solid, "t")) if c["id"] == "S2")
    assert s2["status"] == "pass" and s2["details"]["pinched_vertices"] == 1


@pytest.mark.parametrize("kind", ["auto", "cylinder"])
def test_a_cylinder_with_planar_caps(cylinder, kind):
    net, side = cylinder
    net = net.with_labels(net.labels, specs={side: PatchSpec(kind)})
    fits = fit_regions(net)
    assert fits[side].ok and fits[side].kind == "cylinder"
    assert abs(fits[side].params["R"] - 10.0) < 1e-3
    handle, info = build_solid(net, fits)
    assert handle is not None, info.get("failed")
    assert info["level"] == "complete"
    assert handle.index.surface_type_counts() == {"cylinder": 1, "plane": 2}
    assert deviation(net, handle).max() <= TOL


def test_a_forced_kind_that_does_not_fit_is_refused_and_left_faceted(cylinder):
    net, side = cylinder
    net = net.with_labels(net.labels, specs={side: PatchSpec("plane")})
    fits = fit_regions(net)
    f = fits[side]
    assert not f.ok and f.params is None
    assert "plane" in f.reason and "mm from the region's vertices" in f.reason
    assert f.max_resid > TOL
    assert json.loads(json.dumps(f.to_dict()))["ok"] is False
    handle, info = build_solid(net, fits)
    assert handle is not None, info.get("failed")
    assert info["level"] == "partial" and info["faceted_regions"] == [side]


def test_the_cache_keeps_unchanged_fits_bit_identical_and_refits_faster(tmp_path):
    from rsbench import occ_utils as ou
    from rsbench.synth.generate import generate_part

    m = ou.tessellate(generate_part("bspline_solid", 0).shape, 0.05, 0.3)
    stl = read_stl(_write_stl(tmp_path / "b.stl", np.asarray(m.vertices, float), m.triangles))
    net = _mode1_net(stl.vertices, stl.triangles)
    kinds = {r: f.kind for r, f in fit_regions(net).items()}
    free = [r for r, k in kinds.items() if k == "bspline"]
    assert free, kinds
    net = net.with_labels(net.labels, specs={r: PatchSpec(k) for r, k in kinds.items()})
    cache = tmp_path / "fits"
    t0 = time.perf_counter()
    first = fit_regions(net, None, cache)
    t_all = time.perf_counter() - t0
    one = next(r for r, k in kinds.items() if k == "plane")
    t0 = time.perf_counter()
    again = fit_regions(net, [one], cache)
    t_one = time.perf_counter() - t0
    assert not again[one].cached and t_one < 0.5 * t_all
    for r, f in again.items():
        if r == one:
            continue
        assert f.cached and f.kind == first[r].kind and f.max_resid == first[r].max_resid
        for name, v in first[r].params.items():
            w = f.params[name]
            if name == "surface":
                for a in ("poles", "uknots", "vknots", "seed_xyz", "seed_uv"):
                    assert np.array_equal(getattr(v, a), getattr(w, a))
                assert (v.closure, v.method, v.edf) == (w.closure, w.method, w.edf)
                X = stl.vertices[:50]
                assert np.array_equal(v.distance(X), w.distance(X))
            else:
                assert np.array_equal(np.asarray(v), np.asarray(w))
    assert json.loads(json.dumps(first[free[0]].to_dict()))["surface"]["degree"] == [3, 3]
    # a changed spec is a new key: fitted again, the others still from the cache
    edited = net.with_labels(net.labels, specs={**net.specs, one: PatchSpec("cylinder")})
    third = fit_regions(edited, None, cache)
    assert not third[one].cached and all(third[r].cached for r in third if r != one)
    # "auto" on a region of Mode 1's segmentation: Mode 1's own fit (seeded into the cache)
    auto = fit_regions(edited.with_labels(net.labels, specs={}), None, cache)
    assert all(f.cached and f.seconds == 0.0 and f.kind == kinds[r] for r, f in auto.items())
    # a refused fit round-trips too
    path = tmp_path / "refused.npz"
    bad = fit_regions(net.with_labels(net.labels, specs={free[0]: PatchSpec("sphere")}))[free[0]]
    save_fit(path, bad)
    back = load_fit(path, "k")
    assert not back.ok and back.reason == bad.reason and back.params is None


def test_g1_across_a_fillet_refitted_as_a_bspline(filleted):
    V, T = filleted
    base = _mode1_net(V, T)
    fits0 = fit_regions(base)
    fillet = next(r for r, f in fits0.items() if f.kind == "cylinder")
    specs = {fillet: PatchSpec("bspline")}
    tangent = [c.regions for c in curves(base) if fillet in c.regions]
    runs = {}
    for name, cont in (("G0", {p: "G0" for p in tangent}), ("auto", {})):
        net = base.with_labels(base.labels, specs=specs, continuity=cont)
        fits = fit_regions(net)
        assert fits[fillet].ok and fits[fillet].kind == "bspline"
        handle, info = build_solid(net, fits)
        assert handle is not None and info["level"] == "complete", info.get("failed")
        assert deviation(net, handle).max() <= TOL
        runs[name] = {tuple(c["regions"]): c for c in info["curves"]}, info
    auto, info = runs["auto"]
    plain, _ = runs["G0"]
    g1 = [p for p, c in auto.items() if c["continuity"] == "G1"]
    assert len(g1) == 2  # the fillet's two tangent boundaries; its ends are sharp
    assert str(fillet) in info["g1_refits"]
    for p in g1:
        rec = auto[p]["g1"]
        assert rec["refit_region"] == fillet
        assert rec["after_deg"] < 0.05 * rec["before_deg"]  # on the surfaces
        assert auto[p]["angle_deg"] < plain[p]["angle_deg"]  # on the solid
        assert auto[p]["gap_mm"] < tolerances(base)[1]


def _bench_mesh(name: str) -> Path:
    root = Path(os.environ.get("RESHAPE_BENCH_DATA", Path(__file__).resolve().parents[3] / "data"))
    return root / "benchmarks" / "redesign" / "meshes" / name


def _noisy_block(path: Path, noise_mm: float) -> Path:
    """A block 20 x 15 x 10 mm with one edge rounded (radius 4), 558 triangles."""
    a = np.linspace(np.pi / 2, 0, 11)
    ring = np.vstack([np.c_[np.linspace(0, 20, 9)[:-1], np.zeros(8)],
                      np.c_[np.full(3, 20.0), np.linspace(0, 6, 4)[:-1]],
                      np.c_[16 + 4 * np.cos(a), 6 + 4 * np.sin(a)][::-1],
                      np.c_[np.linspace(16, 0, 7)[1:], np.full(6, 10.0)],
                      np.c_[np.zeros(3), np.linspace(10, 0, 5)[1:-1]]])  # fmt: skip
    n, y = len(ring), np.linspace(0, 15, 9)
    V = [[x, b, z] for b in y for x, z in ring] + [[9.0, b, 4.0] for b in (y[0], y[-1])]
    p = np.arange(n * (len(y) - 1))
    q = p - p % n + (p + 1) % n
    i, j = np.arange(n), np.arange(1, n + 1) % n
    last, c = n * (len(y) - 1), len(V) - 2
    T = np.vstack([np.c_[p, q, q + n], np.c_[p, q + n, p + n], np.c_[np.full(n, c), j, i],
                   np.c_[np.full(n, c + 1), last + i, last + j]])  # fmt: skip
    V = np.array(V) + np.random.default_rng(3).normal(0, noise_mm, (len(V), 3))
    volume = np.einsum("ij,ij->i", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]])).sum()
    return _write_stl(path, V, T if volume > 0 else T[:, ::-1])


@pytest.mark.slow
@pytest.mark.parametrize(("noise_mm", "faces"), [(0.006, 7), (0.015, 5)])
def test_an_untouched_session_repairs_a_noisy_mesh_as_mode1_does(tmp_path, noise_mm, faces):
    """With 0.015 mm of noise two regions have no face that can be built as it is. Mode 1 fits them
    anew; the workspace made facets of them. (With 0.006 mm a strip of the rounded edge used to be a
    region of its own; the regions are the true faces now, and nothing is left to repair.)"""
    path = _noisy_block(tmp_path / "noisy.stl", noise_mm)
    stl = read_stl(path)
    mode1, minfo, _ = reconstruct(
        stl.vertices, stl.triangles, fit_tol_mm=TOL * ErrorBudget().surface_share,
        sew_tol_mm=0.1 * TOL, facet_cap_mm=chord_cap(stl.sagitta_mm))  # fmt: skip
    session = facade.start(path, tmp_path / "session")
    out = facade.build(session["file"], tmp_path / "solid.brep")
    assert out["level"] == "complete"
    assert out["checks"]["faces"] == len(mode1.index.faces) == faces
    assert out["edge_gap_mm"] == minfo["analytic_build"]["edge_gap_mm"]
    (tmp_path / "alone").mkdir()  # the network without the session's fits: the same ones again
    file = save(load(session["file"]), tmp_path / "alone" / "v000")
    alone = facade.build(file, tmp_path / "alone" / "solid.brep")
    assert alone["edge_gap_mm"] == out["edge_gap_mm"]
    assert all(f["cached"] for f in alone["fits"].values())


BENCH = _bench_mesh("synth_bspline_solid_0_fine.stl")


@pytest.mark.slow
@pytest.mark.skipif(not BENCH.is_file(), reason="redesign benchmark meshes not present")
def test_an_untouched_segmentation_reproduces_mode1(tmp_path):
    stl = read_stl(BENCH)
    V, T = stl.vertices, stl.triangles
    cap = chord_cap(stl.sagitta_mm)
    net = _mode1_net(V, T)
    fit_tol, sew_tol = tolerances(net)
    mode1, minfo, _ = reconstruct(V, T, fit_tol_mm=fit_tol, sew_tol_mm=sew_tol, facet_cap_mm=cap)
    assert minfo["level"] in ("analytic", "analytic_freeform")
    fits = fit_regions(net, None, tmp_path / "fits")  # Mode 1's own fits, through the cache
    assert all(f.ok and f.cached for f in fits.values())
    handle, info = build_solid(net, fits)
    assert handle is not None and info["level"] == "complete", info.get("failed")
    assert len(handle.index.faces) == len(mode1.index.faces)
    assert handle.index.surface_type_counts() == mode1.index.surface_type_counts()
    d, bound = deviation(net, handle, with_bound=True)
    d1 = deviation(net, mode1)
    assert d.max() <= TOL + bound
    assert np.abs(d - d1).max() <= 1e-9  # the same solid


def test_a_plane_with_noise_is_no_torus_of_many_metres():
    """Such a torus holds each face of a cube a little closer than a plane does; the solid of six
    of them did not end."""
    g, V, T = np.linspace(0.0, 20.0, 7), [], []
    x, y = (a.ravel() for a in np.meshgrid(g, g, indexing="ij"))
    i = (np.arange(6)[:, None] * 7 + np.arange(6)).ravel()
    quads = np.vstack([np.c_[i, i + 7, i + 8], np.c_[i, i + 8, i + 1]])
    for k in range(6):
        at = np.roll(np.c_[np.full(49, 20.0 * (k % 2)), x, y], k // 2, axis=1)
        T.append(49 * k + (quads if k % 2 else quads[:, ::-1]))
        V.append(at)
    V, same = np.unique(np.vstack(V), axis=0, return_inverse=True)
    V = V + np.random.default_rng(1).normal(0.0, 0.01, V.shape)
    net = Network(V, same.ravel()[np.vstack(T)], np.repeat(np.arange(6), 72), tol_mm=TOL,
                  specs={r: PatchSpec("torus") for r in range(6)})  # fmt: skip
    fits = fit_regions(net)
    assert not any(f.ok for f in fits.values())
    assert all("shows no torus" in f.reason for f in fits.values())
