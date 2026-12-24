"""What a run says about its copy of the reference: edges that the file leaves beside their faces
(``REFERENCE.LOOSE_EDGES``), and surfaces that the copy does not reproduce."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from reshape.core.issues import Severity
from reshape.pipeline.morph_path import _inexact_copy, _loose_edges

TARGET = 0.10
LIMIT = 0.0125  # an eighth of the target


def _said(**settled) -> list:
    """The issues raised for a report of ``kernel.settle`` with these entries."""
    left = settled.pop("left", [])
    report = {
        "edges_moved": 0,
        "edge_move_max_mm": 0.0,
        "vertices_moved": 0,
        "vertex_move_max_mm": 0.0,
        "trimming_curves_renewed": 0,
        "gap_before_max_mm": 0.05,
        "gap_after_max_mm": max(left, default=0.001),
        "largest_left_mm": {f"ref:E{i + 1}": g for i, g in enumerate(left)},
        "given_up": "",
    } | settled
    issues: list = []
    _loose_edges(SimpleNamespace(diagnostics=SimpleNamespace(add=issues.append)), report, TARGET)
    return issues


def test_all_edges_over_the_limit_are_counted():
    """SimJEB 466 has 18; ten were named, and no number was given."""
    (issue,) = _said(edges_moved=570, left=[0.049] + [0.02] * 17 + [0.9 * LIMIT] * 5)
    assert issue.code == "REFERENCE.LOOSE_EDGES"
    assert issue.severity is Severity.WARNING
    assert "18 edge(s) stay more than 0.0125 mm" in issue.message
    assert "up to 0.049 mm" in issue.message
    assert len(issue.entities) == 18
    assert (issue.measured, issue.limit) == (0.049, pytest.approx(LIMIT))


def test_edges_that_nothing_brings_closer_are_reported():
    (issue,) = _said(left=[0.0193, 0.0192])
    assert issue.severity is Severity.WARNING
    assert "none was moved; 2 edge(s) stay" in issue.message


def test_giving_up_is_said_with_its_reason():
    (issue,) = _said(given_up="faces were still invalid", left=[0.9 * LIMIT])
    assert issue.severity is Severity.INFO
    assert "none was moved: faces were still invalid" in issue.message


def test_edges_within_the_limit_need_no_word():
    assert _said(left=[0.9 * LIMIT]) == []
    assert _said(edges_moved=3)[0].severity is Severity.INFO
    issues: list = []
    _loose_edges(SimpleNamespace(diagnostics=SimpleNamespace(add=issues.append)), {}, TARGET)
    assert issues == []


def _said_of_the_copy(approximated: dict[str, float]) -> list:
    issues: list = []
    _inexact_copy(SimpleNamespace(diagnostics=SimpleNamespace(add=issues.append)), approximated)
    return issues


def test_a_face_that_the_copy_misses_is_named():
    """The copy of an offset surface was 0.6 mm off, and only a number in the report said so."""
    (issue,) = _said_of_the_copy({"ref:F2": 4e-7, "ref:F7": 0.034, "ref:E3/ref:F9": 0.002})
    assert issue.severity is Severity.WARNING
    assert issue.entities == ("ref:F7", "ref:E3")
    assert issue.measured == 0.034
    assert "0.034 mm off (ref:F7)" in issue.message


def test_a_copy_within_a_micrometre_is_not_mentioned():
    assert _said_of_the_copy({}) == []
    assert _said_of_the_copy({"ref:F2": 1.6e-6, "ref:E4": 9e-4}) == []
