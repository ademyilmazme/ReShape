# ruff: noqa: PT018, PT011
"""The neighbour-revert rule of VS4 on small constructed cases (training data only).

Three faces in a row, ``tau = 0.01 mm`` (limit ``0.5 tau = 0.005 mm``): face 0 is kept analytic,
face 1 is a B-spline neighbour of face 0, face 2 a B-spline face two edges away. The patches are
stubs whose misfit at the nodes is prescribed.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

import reshape.pipeline.morph_path as morph_path
from reshape.morph.associate import Association
from reshape.morph.plan import (
    KEEP,
    MORPH,
    FacePlan,
    neighbour_violators,
    revert,
    training_misfit_by_face,
)

TAU = 0.01
EDGE_FACES = ((0, 1), (1, 2))  # face 0 - face 1 - face 2


def _plans() -> tuple[FacePlan, ...]:
    return (
        FacePlan(0, KEEP, "kept", {}, analytic=object()),
        FacePlan(1, MORPH),
        FacePlan(2, MORPH),
    )


class _Patch:
    """Evaluates to the target plus a prescribed error along z at each node (u = node)."""

    def __init__(self, error_by_node: dict[int, float]) -> None:
        self.err = error_by_node

    def evaluate(self, u, v):
        z = np.array([self.err.get(int(k), 0.0) for k in u])
        return np.column_stack([u, np.zeros_like(u), z])


def _assoc(n_nodes=9, holdout=()) -> Association:
    """Nodes 0-2 on face 0, 3-5 on face 1, 6-8 on face 2; ``holdout`` rows are held out."""
    node = np.arange(n_nodes)
    hold = np.zeros(n_nodes, bool)
    hold[list(holdout)] = True
    return Association(
        node=node, face=node // 3, uv=np.column_stack([node, np.zeros(n_nodes)]).astype(float),
        distance=np.zeros(n_nodes), on_boundary=np.zeros(n_nodes, bool), holdout=hold,
        nearest=np.zeros(n_nodes), n_nodes=n_nodes,
    )  # fmt: skip


TARGET = np.column_stack([np.arange(9.0), np.zeros(9), np.zeros(9)])


def test_training_misfit_by_face_lists_bspline_faces_and_ignores_held_out_nodes():
    patches = [_Patch({}), _Patch({3: 0.002, 5: 0.004}), _Patch({7: 0.9})]
    assoc = _assoc(holdout=(7,))  # the 0.9 mm error sits on a held-out node
    got = training_misfit_by_face(_plans(), patches, assoc, TARGET)
    assert set(got) == {1, 2}  # the kept face is not evaluated
    assert np.isclose(got[1], 0.004) and got[2] == 0.0


def test_a_kept_face_that_hurts_its_neighbour_is_reverted_if_bspline_only_is_fine():
    why, evidence = neighbour_violators(
        EDGE_FACES, _plans(), {1: 0.009, 2: 0.001}, {0: 0.001, 1: 0.002, 2: 0.001}, TAU
    )
    assert set(why) == {0} and "face 2" in why[0] and "0.00" in why[0]
    assert evidence["1"]["with_kept_mm"] == 0.009


def test_nothing_is_reverted_if_the_data_do_not_allow_the_limit_either():
    why, _ = neighbour_violators(
        EDGE_FACES, _plans(), {1: 0.009}, {0: 0.001, 1: 0.008, 2: 0.0}, TAU
    )
    assert why == {}  # the B-spline-only plan is above 0.5 tau on face 1: not the kept face's fault


def test_the_neighbourhood_includes_the_kept_faces_own_bspline_only_misfit():
    why, _ = neighbour_violators(
        EDGE_FACES, _plans(), {1: 0.009}, {0: 0.007, 1: 0.001, 2: 0.0}, TAU
    )
    assert why == {}


def test_a_face_that_is_not_next_to_a_kept_face_never_causes_a_revert():
    why, _ = neighbour_violators(EDGE_FACES, _plans(), {2: 0.02}, {0: 0, 1: 0, 2: 0}, TAU)
    assert why == {}
    why, _ = neighbour_violators(EDGE_FACES, _plans(), {1: 0.005}, {0: 0, 1: 0, 2: 0}, TAU)
    assert why == {}  # at the limit is not above it


def test_the_rule_has_no_access_to_held_out_nodes():
    # the decision functions take face-level training misfits only; there is no node argument
    import inspect

    params = inspect.signature(neighbour_violators).parameters
    assert list(params) == ["edge_faces", "plans", "with_kept", "bspline_only", "tau_mm"]
    assert "holdout" not in inspect.getsource(neighbour_violators)


def _round(monkeypatch, kept_errors, baseline_errors, holdout=()):
    """Run ``_neighbour_round`` with stubbed solves: the kept solve returns ``kept_errors``, the
    B-spline-only solve (``run_transfer`` with all faces morphed) ``baseline_errors``."""
    calls = []

    def fake_transfer(model, assoc, U, opts, plans=None, cancel_check=None):
        calls.append(tuple(p.kind for p in plans))
        return SimpleNamespace(morphed=[_Patch(baseline_errors) for _ in plans])

    monkeypatch.setattr(morph_path, "run_transfer", fake_transfer)
    model = SimpleNamespace(handle=SimpleNamespace(index=SimpleNamespace(edge_faces=EDGE_FACES)))
    field = SimpleNamespace(X=TARGET, U=np.zeros((9, 3)))
    tr = SimpleNamespace(morphed=[_Patch({}), _Patch(kept_errors), _Patch({})])
    tc = SimpleNamespace(target_mm=TAU)
    rounds: list = []
    ids = ("ref:F1", "ref:F2", "ref:F3")
    cancel = SimpleNamespace(check=lambda where: None)
    why, baseline = morph_path._neighbour_round(
        model, _assoc(holdout=holdout), field, tr, _plans(), tc, ids, rounds, None, None, cancel
    )
    return why, baseline, rounds, calls


def test_round_reverts_and_records_it_when_the_kept_face_hurts(monkeypatch):
    why, baseline, rounds, calls = _round(monkeypatch, {3: 0.009}, {3: 0.001})
    assert set(why) == {0} and baseline is not None
    assert calls == [(MORPH, MORPH, MORPH)]  # one B-spline-only solve
    (entry,) = rounds
    assert entry["source"] == "neighbour training misfit" and entry["kept_faces"] == [1]
    assert entry["evidence_by_neighbour_face"]["ref:F2"]["with_kept_mm"] > 0.005
    new = revert(_plans(), set(why), why)  # the recorded plan history
    assert new[0].kind == MORPH and "neighbouring B-spline face 2" in new[0].history[0]


def test_round_does_not_solve_again_when_every_neighbour_is_within_the_limit(monkeypatch):
    why, baseline, rounds, calls = _round(monkeypatch, {3: 0.004}, {})
    assert why == {} and baseline is None and rounds == [] and calls == []


def test_round_ignores_a_large_held_out_error(monkeypatch):
    # node 4 is held out: its 0.5 mm error is not training evidence, the rule does not fire
    why, _, rounds, calls = _round(monkeypatch, {4: 0.5}, {}, holdout=(4,))
    assert why == {} and rounds == [] and calls == []


def test_round_keeps_the_face_when_the_bspline_only_plan_is_no_better(monkeypatch):
    why, baseline, rounds, _ = _round(monkeypatch, {3: 0.009}, {3: 0.009})
    assert why == {} and baseline == {0: 0.0, 1: 0.009, 2: 0.0} and rounds == []
