"""Which of the two networks' solids is delivered: no gap above the target, then the more complete
one, then the smaller gap; facets last."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from reshape.recon import ranking
from reshape.recon import reconstruct as R
from reshape.recon.ranking import rank

MIXED = ("mixed", 0.97, 0.0)
FACETED = ("faceted", 0.4, 9.0)  # the numbers of the solid that was refused


def _info(level, share, gap):
    return {"level": level, "fitted_area_share": share, "analytic_build": {"edge_gap_mm": gap}}


def _delivered(monkeypatch, first, second):
    """What ``reconstruct`` takes of two assemblies, and how many it made."""
    made = []

    def assembled(*_a, **_k):
        made.append((first, second)[len(made)])
        return made[-1], _info(*made[-1]), None

    changed = SimpleNamespace(seg={"global_select": {"changed": True}})
    monkeypatch.setattr(R, "find_regions", lambda *_a, **_k: changed)
    monkeypatch.setattr(R, "_assembled", assembled)
    got, info, _model = R.reconstruct(np.zeros((3, 3)), np.array([[0, 1, 2]]), fit_tol_mm=0.05,
                                      sew_tol_mm=0.01)  # fmt: skip
    used = info.get("alternative_network", {}).get("used", "segmentation")
    assert used == ("selection" if got is second else "segmentation")
    return got, len(made)


def test_a_solid_with_a_gap_does_not_replace_one_without(monkeypatch):
    gap = ("analytic_freeform", 1.0, 1.13)
    assert _delivered(monkeypatch, MIXED, gap) == (MIXED, 2)


@pytest.mark.parametrize("second", [("analytic", 1.0, 0.0), MIXED, ("analytic", 1.0, 0.4)])
def test_the_second_network_is_tried_for_a_complete_solid_with_a_gap(monkeypatch, second):
    assert _delivered(monkeypatch, ("analytic", 1.0, 1.13), second) == (second, 2)


def test_a_complete_solid_without_a_gap_is_taken_at_once(monkeypatch):
    good = ("analytic", 1.0, 0.03)  # within the target of 0.10
    assert _delivered(monkeypatch, good, MIXED) == (good, 1)


def test_a_large_mesh_is_not_assembled_twice_for_a_few_facets(monkeypatch):
    """Its assembly takes many minutes. One that lacks more, or has a gap, is tried again."""
    nearly = ("mixed", 0.9995, 0.03)
    assert _delivered(monkeypatch, nearly, MIXED) == (nearly, 2)
    monkeypatch.setattr(ranking, "MOST_FACETS", 0)
    assert _delivered(monkeypatch, nearly, MIXED) == (nearly, 1)
    assert _delivered(monkeypatch, ("mixed", 0.99, 0.03), nearly) == (nearly, 2)
    assert _delivered(monkeypatch, ("mixed", 0.9995, 0.2), MIXED) == (MIXED, 2)


def test_the_more_complete_of_two_without_a_gap_is_taken(monkeypatch):
    better = ("mixed", 0.98, 0.09)
    assert _delivered(monkeypatch, MIXED, better) == (better, 2)
    assert _delivered(monkeypatch, better, MIXED) == (better, 2)
    assert _delivered(monkeypatch, FACETED, MIXED) == (MIXED, 2)


def test_facets_do_not_replace_a_solid_with_a_gap(monkeypatch):
    """They have none, but they are only the mesh again: the CAD solid is delivered as failed, with
    the edge named."""
    assert rank(_info(*FACETED), 0.1) == (False, 0.0, 0.0)
    for gap in (("analytic", 1.0, 0.2), ("mixed", 0.4, 0.2)):
        assert rank(_info(*gap), 0.1) > rank(_info(*FACETED), 0.1)
        assert _delivered(monkeypatch, gap, FACETED) == (gap, 2)
        assert _delivered(monkeypatch, FACETED, gap) == (gap, 2)
