# ruff: noqa: PT018, PT011
"""Deviation field for display: signed distance to a target mesh, nodal displacement magnitude."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from reshape import api
from reshape.core.context import CancelToken
from reshape.core.errors import Cancelled
from reshape.kernel import tessellate
from reshape.validation.field import displacement_magnitude_at, signed_distance_to_mesh, statistics


@pytest.fixture(scope="module")
def surface(part_handle):
    mesh = tessellate(part_handle, 0.05)
    return np.array(mesh.vertices), np.array(mesh.triangles)


def _stl(path, vertices, triangles):
    trimesh.Trimesh(vertices, triangles, process=False).export(path)
    return path


def test_signed_distance_to_a_scaled_copy_is_negative_inside(surface):
    v, t = surface
    outer = v[np.hypot(v[:, 0], v[:, 1]) > 8.0]  # not the hole wall, which moves the other way
    d = signed_distance_to_mesh(outer, v * 1.05, t)
    assert (d < 0).all()  # the points lie inside the larger copy
    assert -1.2 < d.min() and d.max() < -0.2
    assert signed_distance_to_mesh(outer, v * 0.95, t).min() > 0.0  # outside the smaller copy


def test_signed_distance_to_itself_is_zero(surface):
    v, t = surface
    assert np.abs(signed_distance_to_mesh(v[:300], v, t)).max() < 1e-9


def test_displacement_magnitude_is_interpolated():
    nodes = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0.5, 0.5, 1]])
    u = np.array([[3.0, 4, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 2]])
    out = displacement_magnitude_at(np.array([[0.0, 0, 0], [0.5, 0.5, 1]]), nodes, u)
    assert out == pytest.approx([5.0, 2.0], abs=1e-6)  # a point on a node takes that node's value


def test_statistics():
    s = statistics(np.array([-2.0, 1.0, 1.0, 0.0]))
    assert s["minimum"] == -2.0 and s["maximum"] == 1.0
    assert s["rms"] == pytest.approx(np.sqrt(6 / 4))
    assert statistics(np.array([]))["maximum"] == 0.0


def test_api_distance_field_against_an_stl(part_step, surface, tmp_path):
    v, t = surface
    stl = _stl(tmp_path / "target.stl", v * 1.02, t)
    f = api.deviation_field(part_step, target_mesh=stl)
    assert f.kind == "distance" and f.signed
    assert f.vertices.shape[1] == 3 and f.triangles.shape[1] == 3
    assert f.values.shape == (len(f.vertices),)
    assert f.minimum < 0.0 < f.p95_abs <= 0.9  # the result sits inside the 2 % larger target
    assert f.minimum >= -0.9 and f.linear_deflection_mm > 0


def test_api_displacement_field_from_a_nodal_file(part_step, part_nodes):
    f = api.deviation_field(part_step, nodal_file=part_nodes.csv_path)
    assert f.kind == "displacement" and not f.signed
    assert f.minimum >= 0.0 and f.maximum > 0.0
    assert f.maximum < 1.0  # the field is a 0.1 mm expansion at r = 10 mm


def test_api_misuse_and_cancel(part_step, surface, tmp_path):
    with pytest.raises(ValueError):
        api.deviation_field(part_step)
    with pytest.raises(ValueError):
        api.deviation_field(part_step, target_mesh="a.stl", nodal_file="b.csv")
    v, t = surface
    stl = _stl(tmp_path / "t.stl", v, t)
    token = CancelToken()
    token.set()
    with pytest.raises(Cancelled):
        api.deviation_field(part_step, target_mesh=stl, cancel=token)


def test_inspect_helpers(part_nodes, surface, tmp_path):
    v, t = surface
    mesh = api.inspect_mesh(_stl(tmp_path / "m.stl", v, t))
    assert mesh.summary["n_triangles"] == len(mesh.triangles)
    assert set(mesh.summary["bounds"]) == {"min", "max"}
    pts = api.inspect_nodal_file(part_nodes.csv_path)
    assert pts.points.shape == pts.displacement.shape
    assert pts.summary["n_nodes"] == len(pts.magnitude)
    with pytest.raises(ValueError):
        api.inspect_nodal_file(tmp_path / "missing.csv")
