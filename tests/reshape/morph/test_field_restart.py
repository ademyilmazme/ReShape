"""A face that folds in the correction is restarted from the displacement field (report 39)."""

from __future__ import annotations

import numpy as np

from reshape.geometry.bspline import Patch
from reshape.morph.faces import moved_by_field
from reshape.morph.network import _less_folded
from reshape.surfnet import Status
from reshape.surfnet.correction import Conformed


def _strip() -> Patch:
    """A flat strip, 40 mm long and 0.5 mm wide, with 6 x 4 poles."""
    x, y = np.linspace(0.0, 40.0, 6), np.linspace(0.0, 0.5, 4)
    poles = np.array([[(a, b, 0.0) for b in y] for a in x])
    ku = np.r_[np.zeros(4), [1 / 3, 2 / 3], np.ones(4)]
    return Patch(poles, np.ones((6, 4)), ku, np.r_[np.zeros(4), np.ones(4)], 3, 3)


def _bend(P: np.ndarray) -> np.ndarray:
    P = np.atleast_2d(P)
    return np.c_[np.zeros(len(P)), np.zeros(len(P)), 3.0 * np.sin(P[:, 0] / 20.0)]


def test_the_field_moves_a_strip_by_no_more_than_itself():
    strip = _strip()
    moved = moved_by_field(strip, _bend)
    assert np.abs(moved.poles - strip.poles).max() <= 3.0 + 1e-9  # no pole swings beyond the field
    uv = np.random.default_rng(0).random((200, 2))
    d = moved.evaluate(uv[:, 0], uv[:, 1]) - strip.evaluate(uv[:, 0], uv[:, 1])
    want = _bend(strip.evaluate(uv[:, 0], uv[:, 1]))
    assert np.abs(d - want).max() < 0.4  # a start for the correction, not the result
    assert np.abs(d[:, :2]).max() < 1e-9  # and it does not turn across the strip


def _result(status: Status, fold: float, miss: float) -> Conformed:
    strip = _strip()
    return Conformed(strip, strip, status, {"folded_after": fold, "violation_after": miss,
                                            "violation_before": miss})  # fmt: skip


def test_the_restart_is_taken_only_when_it_folds_less_and_stays_accurate():
    fit = _result(Status.NOT_CONVERGED, 0.4, 2.0)
    good, off = _result(Status.CORRECTED, 0.0, 0.9), _result(Status.CORRECTED, 0.0, 5.0)
    same = _result(Status.CORRECTED, 0.4, 0.1)
    assert _less_folded(fit, good) is good and good.info["from_field"]
    assert _less_folded(fit, off) is fit  # farther from its edges
    assert _less_folded(fit, same) is fit  # folds as much
    assert _less_folded(fit, _result(Status.FOLD, 0.0, 0.1)) is fit  # refused by the solver
