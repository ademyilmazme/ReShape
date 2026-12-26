"""Mode 1 says early that no solid comes of a mesh with too many facets without a surface."""

from __future__ import annotations

import numpy as np
import pytest

from reshape.api import Status, reconstruct_mesh
from reshape.kernel import facets
from reshape.pipeline import mode1
from reshape.recon import reconstruct as rc

MOST = 10


def _wave(n: int = 40):
    """A block with one side that waves along it."""
    x = np.linspace(0.0, 40.0, n + 1)
    top = 3.0 * np.sin(0.21 * x) + 1.5 * np.sin(0.47 * x)
    k = n + 1
    V = np.concatenate([np.c_[x, y, np.full(k, z)] for z in (0.0, 8.0)
                        for y in (np.full(k, -15.0), top)])  # fmt: skip
    a, b, c, d = np.arange(4) * k  # low and wave at z = 0, low and wave at z = 8
    T = []
    for i in range(n):
        j = i + 1
        T += [(a + i, b + j, a + j), (a + i, b + i, b + j), (c + i, c + j, d + j),
              (c + i, d + j, d + i), (a + i, a + j, c + j), (a + i, c + j, c + i),
              (b + i, d + j, b + j), (b + i, d + i, d + j)]  # fmt: skip
    T += [(a, c, d), (a, d, b), (a + n, b + n, d + n), (a + n, d + n, c + n)]
    return V, np.array(T)


def _stl(path):
    V, T = _wave()
    t = V[T]
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    row = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("x", "<u2")])
    row["n"], row["v"] = normal, t
    path.write_bytes(b"\0" * 80 + np.uint32(len(T)).tobytes() + row.tobytes())
    return path


@pytest.fixture
def bare(monkeypatch):
    """No region but the planes is given a surface."""
    real = rc.sort_out

    def planes(*a, **k):
        labels, fits, info = real(*a, **k)
        return labels, {r: f for r, f in fits.items() if f[0] == "plane"}, info

    monkeypatch.setattr(rc, "sort_out", planes)


@pytest.fixture
def few(monkeypatch, bare):
    for module in (facets, mode1, rc):
        monkeypatch.setattr(module, "MOST_FACETS", MOST)


def test_no_solid_is_begun_of_more_flat_faces_than_can_be_built(monkeypatch, few):
    """Neither a mixed solid nor the faceted one, and no second network of the same regions."""

    def never(*_a, **_k):
        raise AssertionError("an assembly was begun")

    for name in ("checked_solid", "faceted_solid", "harmonize"):
        monkeypatch.setattr(rc, name, never)
    V, T = _wave()
    solid, info, model = rc.reconstruct(V, T, fit_tol_mm=0.05, sew_tol_mm=0.01)
    assert solid is None
    assert model is None
    assert info["level"] == "faceted"
    assert MOST < info["flat_faces"] < len(T)
    assert f"of {info['flat_faces']} triangles" in info["fallback_reason"]
    assert "alternative_network" not in info


def test_the_run_ends_with_the_reason_and_its_numbers(tmp_path, few):
    r = reconstruct_mesh(_stl(tmp_path / "wave.stl"), tolerance="coarse",
                         output_dir=tmp_path / "job")  # fmt: skip
    assert r.status is Status.FAILED
    (issue,) = r.issues_with("BREP.TOO_MANY_FLAT_FACES")
    assert issue.measured > MOST
    assert issue.limit == MOST
    assert str(MOST) in issue.message
    assert not list((tmp_path / "job").glob("*.step"))
    assert r.report.sections["reconstruction"]["flat_faces"] == issue.measured


def test_regions_given_up_during_the_assembly_count_as_well(monkeypatch):
    """All of the block has surfaces, but no face can be built on that of the wave."""
    real = rc.arrangement_solid

    def failing(V, T, labels, surfaces, **k):
        bad = {r: "no face" for r, f in surfaces.items() if f[0] != "plane"}
        if bad:
            return None, {"labels": {"failed": "no face", "failed_regions": bad}}
        return real(V, T, labels, surfaces, **k)

    monkeypatch.setattr(rc, "arrangement_solid", failing)
    V, T = _wave()
    solid, info, _model = rc.reconstruct(V, T, fit_tol_mm=0.05, sew_tol_mm=0.01)
    assert solid is not None
    assert info["level"] == "mixed"
    for module in (facets, rc):
        monkeypatch.setattr(module, "MOST_FACETS", MOST)
    solid, info, _model = rc.reconstruct(V, T, fit_tol_mm=0.05, sew_tol_mm=0.01)
    assert solid is None
    assert info["level"] == "faceted"
    assert MOST < info["flat_faces"] < len(T)
    assert f"of {info['flat_faces']} triangles" in info["fallback_reason"]
    assert "alternative_network" not in info


def test_a_mesh_within_the_limit_still_gives_a_solid(bare):
    V, T = _wave()
    solid, info, _model = rc.reconstruct(V, T, fit_tol_mm=0.05, sew_tol_mm=0.01)
    assert solid is not None
    assert "flat_faces" not in info
