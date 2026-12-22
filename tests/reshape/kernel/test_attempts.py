"""An attempt to build a network reports every region it fails on, and keeps its points."""

from __future__ import annotations

import numpy as np
import trimesh

from reshape.kernel import ShapeHandle, build, buildface, tangency
from reshape.kernel.build import analytic_solid
from reshape.recon.reconstruct import neighbour_regions


def _cube():
    """A subdivided cube of side 10, a region per side, its planes."""
    m = trimesh.creation.box((10.0, 10.0, 10.0)).subdivide().subdivide()
    n = np.asarray(m.face_normals).round(6)
    dirs, labels = np.unique(n, axis=0, return_inverse=True)
    fits = {r: ("plane", {"n": d, "d": 5.0}) for r, d in enumerate(dirs)}
    return np.asarray(m.vertices), np.asarray(m.faces), labels.reshape(-1), fits


def test_every_region_that_cannot_be_built_is_reported():
    V, T, labels, fits = _cube()
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4)
    assert solid is not None
    assert "failed_regions" not in info
    # two opposite sides on spheres that hold none of their points
    for r in (0, 5):
        n = fits[r][1]["n"]
        fits[r] = ("sphere", {"c": 5.0 * n, "R": 1.0})
    solid, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4)
    assert solid is None
    assert {0, 5} <= set(info["failed_regions"])
    assert info["failed_region"] == min(info["failed_regions"])


def test_the_next_attempt_moves_no_point_again(monkeypatch):
    V, T, labels, fits = _cube()
    calls = []
    real = tangency.on_surfaces
    monkeypatch.setattr(tangency, "on_surfaces",
                        lambda surfs, p: calls.append(len(surfs)) or real(surfs, p))  # fmt: skip
    moved = tangency.Moved()
    a, _ = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4, moved=moved)
    first = len(calls)
    b, _ = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4, moved=moved)
    assert a is not None
    assert b is not None
    assert len(calls) == first > 0
    # another surface of one side: only the points on it are computed again
    fits[0] = ("plane", dict(fits[0][1]))
    analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4, moved=moved)
    assert first < len(calls) < 2 * first


def test_an_invalid_face_is_known_by_its_place_not_its_number(monkeypatch):
    # sewing does not keep the faces' order (ABC 2238: tori first, cylinders first in the solid)
    faces = _faces(trimesh.creation.box((10.0, 8.0, 6.0)))
    bad = faces[4]
    monkeypatch.setattr(buildface, "face_status",
                        lambda f: ("Invalid",) if f.IsSame(bad) else ())  # fmt: skip
    assert buildface.invalid_faces(faces, faces[::-1]) == [4]
    assert buildface.invalid_faces(faces, faces[:4]) == []


def _faces(box):
    from reshape.kernel.facets import faceted_solid

    h: ShapeHandle = faceted_solid(np.asarray(box.vertices), np.asarray(box.faces))
    return [h.index.face(f) for f in h.index.faces]


def test_the_faces_that_are_not_valid_get_plain_edges_and_only_once(monkeypatch):
    V, T, labels, fits = _cube()
    seen = []

    def solid(_V, _T, _labels, fits, _sew, _origin, moved):
        moved.network(fits)
        seen.append([r for r in fits if moved.plain((r,))])
        wrong = {0: [2, 3], 1: [3, 4]}.get(len(seen) - 1, [2, 4])
        return "solid", {"invalid_regions": wrong}

    monkeypatch.setattr(build, "_solid", solid)
    handle, info = analytic_solid(V, T, labels, fits, sew_tolerance_mm=1e-4)
    assert seen == [[], [2, 3], [2, 3, 4]]  # the third solid's are plain already: it is returned
    assert handle == "solid"
    assert "invalid_regions" not in info


def test_neighbour_regions():
    _V, T, labels, fits = _cube()
    beside = neighbour_regions(T, labels)
    opposite = {r: q for r in fits for q in fits
                if np.allclose(fits[r][1]["n"], -fits[q][1]["n"])}  # fmt: skip
    assert all(beside[r] == set(fits) - {r, opposite[r]} for r in fits)
