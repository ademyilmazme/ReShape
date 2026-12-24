"""Regression: a split ring exported by Ansys Mechanical (``tests/geo_test/file.stl``).

The STL is in metres (an STL stores no unit) and, read as millimetres, is 0.37 mm across: Mode 1
then fell back to a faceted solid and its feature history to an Extrude of 662 facet lines of
about 1 um, which NX rejects ("Missing section string"). In metres it is a 260 mm ring, 10 mm
wide and 5 mm thick, open by a 10 mm gap. Its two walls also passed as large spheres (a 5 mm
band of a radius-130 cylinder is within 0.02 mm of a sphere), and the sphere faces were built as
the complement of their band. Now: the cylinders are chosen (they fit 10^4 times closer), a face
whose area is not its mesh region's is never built, and the history is one Extrude of a C
profile (two arcs, two lines), which NX builds as Sketch + Extrude.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from reshape.api import reconstruct_mesh
from reshape.kernel import read_step, volume
from reshape.kernel.buildface import face_area
from reshape.mesh.stl import read_stl
from reshape.recon import fits as F
from reshape.recon.reconstruct import reconstruct
from reshape_adapters import build_nx_features, find_run_journal
from reshape_adapters.nx_features import size_problem

RING = Path(__file__).resolve().parents[2] / "geo_test" / "file.stl"
SHA256 = "ee402fc8156f56a58fe3c16a158261add2c7d97c897a7186014fb6e5e22b331b"
METRES = {"unit_factor": 1000.0}
pytestmark = pytest.mark.skipif(not RING.is_file(), reason="tests/geo_test/file.stl missing")


def _mesh_volume(V: np.ndarray, T: np.ndarray) -> float:
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def test_the_fixture_is_the_original_file():
    assert hashlib.sha256(RING.read_bytes()).hexdigest() == SHA256


@pytest.fixture(scope="module")
def ring_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("ring")
    result = reconstruct_mesh(RING, tolerance="standard", design_intent=True, options=METRES,
                              output_dir=out)  # fmt: skip
    return result, out


@pytest.mark.slow
def test_mode1_in_metres_is_an_extruded_c_profile(ring_run):
    result, out = ring_run
    assert result.status.value == "success", [i.code for i in result.issues]
    solid = read_step(result.outputs["step"]).handle
    kinds = sorted(solid.index.surface_types)
    assert kinds == ["cylinder", "cylinder", "plane", "plane", "plane", "plane"]
    stl = read_stl(RING, 1000.0)
    assert volume(solid) == pytest.approx(_mesh_volume(stl.vertices, stl.triangles), rel=1e-4)
    history = json.loads(Path(result.outputs["feature_history"]).read_text(encoding="utf-8"))
    assert history["verified"]
    assert history["parametric"]
    (feature,) = history["features"]
    assert feature["kind"] == "extrude"
    assert feature["params"]["distance"] == pytest.approx(5.0, abs=1e-5)
    (loop,) = feature["sketch"]["loops"]
    assert sorted(s["kind"] for s in loop) == ["arc", "arc", "line", "line"]
    radii = sorted(s["radius"] for s in loop if s["kind"] == "arc")
    assert radii == pytest.approx([120.0, 130.0], abs=1e-4)
    assert size_problem(history) == ""


@pytest.mark.slow
def test_read_as_millimetres_it_warns_about_the_units(tmp_path):
    result = reconstruct_mesh(RING, tolerance="standard", output_dir=tmp_path)
    assert "UNITS.MESH_EXTENT_SMALL" in [i.code for i in result.issues]


def test_nx_size_check_names_sub_tolerance_geometry():
    tiny = {"features": [{"kind": "extrude", "params": {"distance": 0.005},
                          "sketch": {"loops": [[{"kind": "line", "start": [0.0, 0.0],
                                                 "end": [0.0014, 0.0]}]]}}]}  # fmt: skip
    why = size_problem(tiny)
    assert "0.0014 mm" in why
    assert "units" in why
    tiny["features"][0]["sketch"]["loops"][0][0]["end"] = [12.0, 0.0]
    assert "extrude distance is 0.005 mm" in size_problem(tiny)


def test_a_far_better_richer_fit_wins_over_the_simplest():
    def fake(kind, resid):
        return F.Fit(kind, {}, resid, resid)

    band = {
        "plane": fake("plane", 1.0),
        "sphere": fake("sphere", 0.012),
        "cylinder": fake("cylinder", 1e-6),
    }
    f, ok = F.choose(F.TYPE_ORDER, band.get, lambda g: g.max_resid <= 0.02, 0.02)
    assert ok
    assert f.kind == "cylinder"
    sphere = {**band, "sphere": fake("sphere", 1e-6)}  # an exact sphere stays a sphere
    assert (
        F.choose(F.TYPE_ORDER, sphere.get, lambda g: g.max_resid <= 0.02, 0.02)[0].kind == "sphere"
    )


@pytest.mark.slow
def test_forced_sphere_walls_never_give_a_complement_face(monkeypatch):
    # without the cylinder (and the cones that hold parts of it exactly) the walls are fitted as
    # spheres; each face is then built on the side of its wires whose area is its mesh region's,
    # or not at all: never the complement
    real = F.fit_type
    monkeypatch.setattr(
        F,
        "fit_type",
        lambda k, *a, **kw: None if k in ("cylinder", "cone") else real(k, *a, **kw),
    )
    stl = read_stl(RING, 1000.0)
    solid, _info, _model = reconstruct(
        stl.vertices, stl.triangles, fit_tol_mm=0.02, sew_tol_mm=0.005,
        facet_cap_mm=2.0 * stl.sagitta_mm + 1e-4,
    )  # fmt: skip
    areas = sorted(face_area(f) for f in _faces(solid.shape))
    # top, bottom, two 10 x 5 gap faces, the walls 2 pi R h (300 degrees): no 2e5 mm2 sphere
    assert areas == pytest.approx([50.0, 50.0, 3133.0, 3394.0, 6526.8, 6526.8], rel=2e-3)


def _faces(shape):
    from OCC.Core.TopAbs import TopAbs_FACE
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopoDS import topods

    out, exp = [], TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        out.append(topods.Face(exp.Current()))
        exp.Next()
    return out


@pytest.mark.slow
@pytest.mark.skipif(find_run_journal() is None, reason="Siemens NX not installed")
def test_nx_builds_the_ring_as_sketch_and_extrude(ring_run, tmp_path):
    result, _out = ring_run
    graph = result.outputs.get("feature_graph")
    nx = build_nx_features(result.outputs["step"], tmp_path / "ring.prt", feature_graph=graph)
    assert (nx.verified, nx.native) == (True, True), (nx.record, nx.checks)
    assert [(f["nx_type"], f["built"]) for f in nx.record["features"]] == [("EXTRUDE", True)]
    assert (nx.checks["n_solid_bodies"], nx.checks["faces_nx"]) == (1, 6)
    assert nx.checks["distance_mm"] < 1e-4
    assert nx.record["edits"]["refused"] == {}
