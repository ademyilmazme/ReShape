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
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeCylinder
from OCC.Core.gp import gp_Ax2, gp_Dir, gp_Pnt
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from reshape.core.tolerance import ErrorBudget
from reshape.kernel import ShapeHandle, tessellate
from reshape.mesh.stl import mesh_sagitta, read_stl
from reshape.recon.reconstruct import chord_cap, reconstruct
from reshape.recon.regions import find_regions
from reshape.retopo.build import build_solid, deviation
from reshape.retopo.fit import fit_regions, load_fit, save_fit, tolerances
from reshape.retopo.network import Network, PatchSpec, curves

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


def test_the_facade_builds_a_saved_network_and_reuses_its_fits(tmp_path):
    from reshape.retopo import facade, save

    net_file = save(_box_net(), tmp_path / "v000")
    out = facade.build(net_file, tmp_path / "v000.brep")
    assert out["level"] == "complete" and Path(out["brep"]).is_file()
    assert len(out["deviation"]) == 8 and float(np.max(out["deviation"])) < 1e-9
    again = facade.build(net_file, tmp_path / "v001.brep", regions=[0])
    assert [again["fits"][r]["cached"] for r in range(6)] == [False] + [True] * 5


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
