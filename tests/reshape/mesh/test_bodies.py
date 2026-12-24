"""How many bodies a closed mesh holds: walls of cavities are no bodies, whatever lies in one is."""

from __future__ import annotations

import pytest
import trimesh

from reshape.mesh.bodies import count_bodies
from reshape.mesh.stl import read_stl


def _ball(r, x=0.0, inwards=False):
    m = trimesh.creation.icosphere(subdivisions=2, radius=r)
    m.apply_translation((1000.0 + x, 0.0, 0.0))
    if inwards:
        m.invert()
    return m


def _cube(a, at=(0.0, 0.0, 0.0), inwards=False):
    m = trimesh.creation.box((a, a, a))
    m.apply_translation((1000.0 + at[0], at[1], at[2]))
    if inwards:
        m.invert()
    return m


@pytest.mark.parametrize(("parts", "bodies"), [
    ([_cube(20)], 1),
    ([_cube(20), _cube(8, inwards=True)], 1),
    ([_ball(20), _ball(4, -9, True), _ball(4, 0, True), _ball(4, 9, True)], 1),
    ([_cube(20), _cube(8, (30, 0, 0))], 2),
    ([_ball(20), _ball(12, 1, True), _ball(4)], 2),
    ([_ball(20), _ball(12, 1, True), _ball(4, 0, True)], 2),  # turned inwards by its exporter
    ([_ball(20), _ball(12, 1, True), _ball(8), _ball(4, 0, True)], 2),  # that is hollow as well
    ([_ball(20), _cube(4, (30, 0, 0), True)], 2),
    # two cavities that touch at a corner
    ([_cube(20), _cube(4, (2, 2, 2), True), _cube(4, (-2, -2, -2), True)], 1),
])  # fmt: skip
def test_bodies_of_a_closed_mesh(parts, bodies, tmp_path):
    whole = trimesh.util.concatenate(parts)
    whole.merge_vertices()
    assert whole.is_watertight
    assert whole.volume > 0
    assert count_bodies(whole) == bodies
    whole.export(tmp_path / "m.stl")
    stl = read_stl(tmp_path / "m.stl")
    assert stl.n_bodies == stl.summary()["n_bodies"] == bodies


def test_an_open_mesh_is_not_asked(tmp_path):
    m = _cube(20)
    m.update_faces([True] * 11 + [False])
    m.export(tmp_path / "m.stl")
    assert read_stl(tmp_path / "m.stl").n_bodies == 1
