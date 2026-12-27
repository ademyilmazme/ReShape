"""Which faces have to be replaced, how that is planned, and what the distance check sees."""

from __future__ import annotations

import numpy as np
import pytest
from occad import NEW, Plate, cold_job, part_file

from reshape.native.fit import linear, misfits
from reshape.native.gates import closeness
from reshape.native.patches import plan, shares, ways
from reshape.native.records import NativeHistory
from reshape.native.targets import load_target


@pytest.fixture(scope="module")
def warped(tmp_path_factory):
    job = cold_job(tmp_path_factory.mktemp("warped"), warp=0.3)
    return load_target(*job)


@pytest.fixture
def plate(tmp_path):
    with Plate(part_file(tmp_path / "hot.plate"), tmp_path / "s") as session:
        session.open()
        yield session


def _model(jac, r):
    n = len(r)
    free = np.full(np.shape(jac)[1], 5.0)
    return linear(np.array(jac, float), np.array(r, float), np.full(n, 0.1), -free, free,
                  np.zeros((0, len(free))), np.zeros(0))  # fmt: skip


def test_the_face_that_stands_against_the_others_is_named():
    # one number moves three faces alike; two of them ask for +0.3, the third for -0.3
    m = _model([[1.0], [1.0], [1.0], [1.0]], [0.3, 0.3, 0.3, -0.3])
    assert misfits(m, np.array([0, 0, 1, 2]), 0.8) == [2]


def test_no_more_faces_are_given_up_than_needed():
    """Six holes that one number moves alike, three wanted out and three in: three have to go, all
    of one kind, whichever was given up first."""
    m = _model([[1.0]] * 7, [0.12, -0.12, 0.12, -0.12, 0.12, -0.12, -0.05])
    got = misfits(m, np.array([0, 1, 2, 3, 4, 5, 5]), 0.8)
    assert sorted(got) in ([0, 2, 4], [1, 3, 5])


def test_no_face_is_given_up_where_one_change_does_for_all():
    m = _model([[1.0], [1.0]], [0.3, 0.3])
    assert misfits(m, np.array([0, 1]), 0.8) == []


def test_a_plan_names_the_feature_and_leaves_out_what_is_protected(warped, plate, tmp_path):
    history = NativeHistory.from_dict(plate.history())
    faces = {row["key"]: row for row in plate.faces()}
    order = list(plate.feet_on)
    top = order.index("top")
    groups = [(k,) for k in order]
    feet = {f: ((1.0, 1.0, 20.0), (0.0, 0.0, 1.0)) for f in range(len(order))}
    made, refused = plan(warped, {top}, groups, faces, feet, history, (), tmp_path)
    assert refused == {}
    assert [(p.key, p.owner.name, p.name) for p in made] == \
        [("top", "BODY", f"COLD_FACE_{top + 1}")]
    assert made[0].share == pytest.approx(shares(warped)[top])
    assert all(path.exists() for path in made[0].sheets.values())
    assert ways(made, history)[0][0]  # behind its feature: the hole comes later
    made, refused = plan(warped, {top}, groups, faces, feet, history, ("F1",), tmp_path)
    assert made == []
    assert "protected feature" in refused[top]


def test_a_face_of_the_reference_in_two_pieces_is_not_replaced(warped, plate, tmp_path):
    history = NativeHistory.from_dict(plate.history())
    faces = {row["key"]: row for row in plate.faces()}
    groups = [("top", "x0")] * 7
    made, refused = plan(warped, {0}, groups, faces, {0: ((0, 0, 0), (0, 0, 1))}, history, (),
                         tmp_path)  # fmt: skip
    assert made == []
    assert refused == {0: "it is not one whole face of the part"}


def test_the_distance_is_judged_both_ways_and_at_the_nodes(warped, plate):
    near = closeness(plate, warped, 0.1)
    assert not near.ok
    assert near.worst == pytest.approx(0.3, abs=0.01)
    seen = near.to_dict()
    assert {k for k, v in seen.items() if isinstance(v, dict)} == \
        {"cold_shape_to_part", "part_to_cold_shape", "nodes_to_part"}
    top = list(plate.feet_on).index("top")
    assert top in set(near.astray.face.tolist())


def test_a_small_face_gets_enough_points_to_be_seen(tmp_path):
    job = cold_job(tmp_path / "job", {"Dh": "1.0"})
    target = load_target(*job)
    wide = {**NEW["formulas"], "Dh": "1.5"}
    with Plate(part_file(tmp_path / "a.plate", formulas=wide), tmp_path / "s") as session:
        session.open()
        assert closeness(session, target, 0.1).worst == pytest.approx(0.25, abs=0.02)
