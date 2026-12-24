"""Accuracy of a Mode 1 result against the mesh and against the original part, kept apart
(``pipeline.accuracy``, report 38)."""

from __future__ import annotations

import math

import pytest

from reshape.api import accuracy_lines, classify, reconstruct_mesh, warning_reason
from reshape.core.tolerance import (
    TIERS_MM,
    InputCharacteristics,
    Measurement,
    ToleranceContext,
    ToleranceSpec,
    Verdict,
    judge,
)
from reshape.pipeline.accuracy import accuracy_lines as lines
from reshape.pipeline.accuracy import assess, unresolved_issue
from reshape.pipeline.result import Status
from reshape.reference.estimate import ShapeDeviation

ZERO = {"facets": 10, "area_share": 1.0, "max_mm": 0.0, "area_share_above_target": 0.0,
        "tiers_exceeded": []}  # fmt: skip


def _tc(target: str = "coarse") -> ToleranceContext:
    return ToleranceContext.from_spec(ToleranceSpec.tier(target), InputCharacteristics(50.0, 90.0))


def _dev(vertices: float, facets: float, over: float | None, tc: ToleranceContext):
    basis = "exact" if over is None else "estimated"
    m1 = Measurement(vertices, vertices, basis, "test", 100)
    m2 = Measurement(facets, facets, basis, "test", 100)
    both = m1 if vertices > facets else m2
    tiers = {k: judge(both, mm, tc.floor_for(mm)) for k, mm in TIERS_MM.items()}
    return ShapeDeviation(m1, m2, both, judge(both, tc.target_mm, tc.floor_mm), tiers, over)


def _limit(whole: float, unsupported: float = 0.0, kept: float = 0.0) -> dict:
    none = {**ZERO, "facets": 0, "area_share": 0.0}
    return {
        "mesh": {**ZERO, "max_mm": whole, "area_share_above_target": 0.04 if whole > 0.1 else 0.0},
        "unsupported": {**ZERO, "max_mm": unsupported} if unsupported else none,
        "kept_facets": {**ZERO, "max_mm": kept} if kept else none,
    }


def _assess(dev, limit, level, tc):
    return assess(dev, limit, tc, level=level, quantisation_mm=1e-6)


def test_zero_distance_to_a_coarse_mesh_is_no_verified_accuracy():
    tc = _tc()
    dev = _dev(0.0, 0.0, None, tc)
    assert dev.verdict is Verdict.PASS  # against the mesh: what the run used to report
    judged, section = _assess(dev, _limit(0.45), "faceted", tc)
    assert judged.verdict is Verdict.NOT_RESOLVABLE
    assert judged.tier_verdicts["coarse"] is Verdict.NOT_RESOLVABLE
    assert section["reconstruction_to_mesh"]["verdict_at_target"] == "pass"
    assert section["reconstruction_to_mesh"]["max_mm"] == 0.0
    orig = section["reconstruction_to_original"]
    assert orig["measured_mm"] is None
    assert orig["estimated_mm"] == pytest.approx(0.45, abs=1e-5)
    assert orig["not_resolvable_because"] == "result_follows_a_coarse_mesh"
    assert section["certified"]["against_mesh_mm"] == 0.0
    assert section["certified"]["against_original_mm"] is None
    issue = unresolved_issue(section, tc)
    assert issue.code == "VALIDATION.ACCURACY_NOT_RESOLVABLE"
    assert issue.measured == pytest.approx(0.45)
    assert "0.45 mm" in issue.message


def test_a_faceted_solid_of_a_fine_mesh_stays_verified():
    tc = _tc()
    judged, section = _assess(_dev(0.0, 0.0, None, tc), _limit(0.028), "faceted", tc)
    assert judged.verdict is Verdict.PASS
    # finer tiers than the mesh resolves are withheld one by one
    assert judged.tier_verdicts["standard"] is Verdict.PASS
    assert judged.tier_verdicts["engineering"] is Verdict.NOT_RESOLVABLE
    assert unresolved_issue(section, tc) is None


def test_only_the_facets_a_result_follows_count_against_it():
    """A fitted face is judged by its own distance, not by the chord error it bridges."""
    tc = _tc()
    dev = _dev(1e-6, 0.09, 0.0, tc)
    assert _assess(dev, _limit(0.2), "analytic", tc)[0].verdict is Verdict.PASS
    kept = _assess(dev, _limit(0.2, unsupported=0.15, kept=0.15), "mixed", tc)[0]
    assert kept.verdict is Verdict.NOT_RESOLVABLE


def test_an_estimate_from_fitted_surfaces_says_what_it_assumes():
    """The vertices can lie on a surface that is not the part's (the coarse shaft: 0 estimated,
    0.05 mm true)."""
    tc = _tc()
    section = _assess(_dev(1e-6, 0.05, 0.0, tc), _limit(0.06, unsupported=0.02), "analytic", tc)[1]
    line = lines(section)[2]
    assert "if the fitted surfaces are the part's own" in line
    assert "0.07 mm if every deviation adds up" in line


def test_the_estimate_is_the_chord_error_where_the_vertices_do_not_vouch():
    """Flat faces on the strips of a round pin: at distance zero from the mesh, not from the pin."""
    tc = _tc()
    dev = _dev(1e-9, 1e-9, 0.0, tc)
    judged, section = _assess(dev, _limit(0.19, unsupported=0.19), "analytic", tc)
    assert judged.verdict is Verdict.NOT_RESOLVABLE
    assert section["reconstruction_to_original"]["estimated_mm"] == pytest.approx(0.19, abs=1e-5)
    line = lines(section)[2]
    assert "about 0.19 mm if the fitted surfaces are the part's own where the mesh" in line
    vouched = _assess(dev, _limit(0.19), "analytic", tc)[1]  # an exact cylinder
    assert vouched["reconstruction_to_original"]["estimated_mm"] < 1e-5
    assert "part's own (estimated; within the target)" in lines(vouched)[2]


def test_the_sentence_on_the_original_names_what_is_above_the_target():
    """Not the estimate beside it: 'about 0.0003 mm (above the target)' says nothing. Nor is that
    estimate below what the facets' own error leaves of the measured distance."""
    tc = _tc()
    line = lines(_assess(_dev(1e-6, 0.3, 0.35, tc), _limit(0.02), "analytic", tc)[1])[2]
    assert "about 0.28 mm" in line
    assert "not claimed: the distance to the mesh is above the target" in line


def test_the_strips_taken_as_chamfers_are_counted_in_words_and_as_a_number():
    tc = _tc()
    dev = _dev(1e-9, 0.02, 0.0, tc)
    section = _assess(dev, {**_limit(0.02), "strips_as_chamfers": 3}, "analytic", tc)[1]
    assert section["mesh_discretisation"]["strips_taken_as_chamfers"] == 3
    assert lines(section)[-1].startswith("narrow strips taken as chamfers: 3 (")
    assert len(lines(_assess(dev, _limit(0.02), "analytic", tc)[1])) == 4  # none: no sentence


def test_strips_that_may_be_a_round_face_are_a_warning_that_names_them():
    """Three flat strips that turn the same way are the mesh of a fillet as well: the estimate
    said 2e-06 mm, and nothing else was said."""
    tc = _tc()
    limit = _limit(0.0)
    limit["mesh"]["strips_that_may_be_round"] = rows = [
        {"regions": [2, 3], "max_mm": 0.03, "at": [1.0, 2.0, 3.0]},
        {"regions": [5, 6, 8], "max_mm": 0.81, "at": [34.7, 22.8, 10.0]},
    ]
    judged, section = _assess(_dev(1e-9, 1e-9, 0.0, tc), limit, "analytic", tc)
    assert judged.verdict is Verdict.PASS  # chamfers are as likely
    assert section["mesh_discretisation"]["strips_that_may_be_round"] == rows
    orig = section["reconstruction_to_original"]
    assert orig["if_strips_are_round_mm"] == 0.81
    assert orig["estimated_upper_mm"] >= 0.81
    issue = unresolved_issue(section, tc)
    assert issue.code == "VALIDATION.STRIPS_MAY_BE_ROUND"
    assert issue.severity.value == "warning"
    assert (issue.measured, issue.limit) == (0.81, tc.target_mm)
    assert "3 near (34.7, 22.8, 10), regions 5, 6, 8: about 0.81 mm" in issue.message
    assert "regions 2, 3" not in issue.message  # within the target
    assert "regions 5, 6, 8: about 0.81 mm; 2 near (1, 2, 3)" in lines(section)[-1]
    rows.pop()
    section = _assess(_dev(1e-9, 1e-9, 0.0, tc), limit, "analytic", tc)[1]
    assert unresolved_issue(section, tc) is None


def test_a_cad_model_through_every_vertex_is_not_failed_for_the_facets_error():
    tc = _tc()
    dev = _dev(1e-6, 0.121, 0.35, tc)
    assert dev.verdict is Verdict.FAIL
    judged, section = _assess(dev, _limit(0.1213), "analytic", tc)
    assert judged.verdict is Verdict.NOT_RESOLVABLE
    assert section["reconstruction_to_original"]["not_resolvable_because"] == (
        "chord_error_of_the_mesh")  # fmt: skip


@pytest.mark.parametrize(("vertices", "facets", "whole", "level"), [
    (0.12, 0.121, 0.13, "analytic"),  # a vertex is missed: the mesh does tell
    (1e-6, 0.3, 0.13, "analytic"),  # farther off than the facets can be
    (1e-6, 0.121, 0.05, "analytic"),  # the mesh is fine enough
    (1e-6, 0.121, 0.13, "mixed"),  # a partial solid is replaced by the mesh instead
])  # fmt: skip
def test_a_failure_the_mesh_does_not_explain_stays_a_failure(vertices, facets, whole, level):
    tc = _tc()
    judged, _ = _assess(_dev(vertices, facets, 0.35, tc), _limit(whole), level, tc)
    assert judged.verdict is Verdict.FAIL


@pytest.mark.parametrize(("share", "verdict"), [
    (0.0, Verdict.NOT_RESOLVABLE), (0.05, Verdict.NOT_RESOLVABLE), (0.06, Verdict.FAIL),
])  # fmt: skip
def test_a_partial_solid_is_not_failed_where_the_chords_explain_its_distance(share, verdict):
    """Place by place: a chord error elsewhere on the part explains nothing."""
    tc = _tc()
    limit = {**_limit(0.13), "beyond_chords_share": share}
    judged, _ = _assess(_dev(1e-6, 0.121, 0.35, tc), limit, "mixed", tc)
    assert judged.verdict is verdict


@pytest.mark.parametrize(("facets", "over", "beyond", "verdict"), [
    (0.329, 0.081, 0.059, Verdict.FAIL),  # a bulge out of a flat wall
    (0.087, 0.081, 0.059, Verdict.NOT_RESOLVABLE),  # as far as the facets are themselves
    (0.105, 0.081, 0.059, Verdict.NOT_RESOLVABLE),  # below the floor
    (0.329, 0.040, 0.059, Verdict.NOT_RESOLVABLE),  # at few points: still no pass
    (0.329, 0.081, 0.040, Verdict.NOT_RESOLVABLE),  # at few places beyond the facets' error
])  # fmt: skip
def test_below_the_floor_a_deviation_the_facets_do_not_explain_is_a_failure(
    facets, over, beyond, verdict
):
    """0.33 mm from flat facets whose vertices it holds, on a mesh with a chord error of 0.083 mm
    and a floor of 0.109 mm: 'not resolvable, about 0.083 mm'."""
    tc = ToleranceContext.from_spec(ToleranceSpec.tier("coarse"), InputCharacteristics(
        50.0, 90.0, input_uncertainty_mm=0.109))  # fmt: skip
    assert tc.floor_mm == pytest.approx(0.109, abs=1e-3)
    dev = _dev(0.017, facets, over, tc)
    assert dev.verdict is Verdict.NOT_RESOLVABLE
    limit = {**_limit(0.0833), "beyond_chords_share": beyond}
    judged, section = _assess(dev, limit, "analytic_freeform", tc)
    assert judged.verdict is verdict
    orig = section["reconstruction_to_original"]
    assert orig["verdict_at_target"] == verdict.value
    assert orig["estimated_mm"] >= facets - 0.0833
    assert (unresolved_issue(section, tc) is None) is (verdict is Verdict.FAIL)


def test_the_estimate_never_grants_a_pass():
    fine = _limit(0.0)
    tc = _tc()
    failing = _dev(0.2, 0.2, 0.5, tc)
    local = _dev(1e-6, 0.12, 0.01, tc)
    for dev in (failing, local):
        assert _assess(dev, fine, "analytic", tc)[0].verdict is Verdict.FAIL
    below = ToleranceContext.from_spec(ToleranceSpec.tier("coarse"), InputCharacteristics(
        50.0, 90.0, input_uncertainty_mm=0.2))  # fmt: skip
    judged, section = _assess(_dev(0.0, 0.0, None, below), fine, "faceted", below)
    assert judged.verdict is Verdict.NOT_RESOLVABLE
    assert section["reconstruction_to_original"]["not_resolvable_because"] == "floor"


def test_a_local_deviation_stays_a_local_deviation():
    """Delivered with ``VALIDATION.LOCAL_DEVIATION`` as before, not turned into anything else."""
    tc = _tc()
    judged, _ = _assess(_dev(1e-6, 0.147, 0.009, tc), _limit(0.147), "analytic", tc)
    assert judged.verdict is Verdict.FAIL


def _bar(path, n: int, radius: float = 10.0, height: float = 30.0):
    import trimesh

    trimesh.creation.cylinder(radius=radius, height=height, sections=n).export(path)
    return path


def _faceted(monkeypatch):
    import reshape.pipeline.mode1 as m1
    from reshape.kernel.facets import faceted_solid

    real = m1.reconstruct

    def facets(V, T, **k):  # the same regions, their solid not built
        _handle, info, _model = real(V, T, **k)
        whole = info["mesh_limit"]["mesh"]
        info.update(
            level="faceted",
            fallback_reason="forced",
            mesh_limit={"mesh": whole, "kept_facets": whole, "unsupported": whole},
        )
        return faceted_solid(V, T, origin="mode1"), info, None

    monkeypatch.setattr(m1, "reconstruct", facets)


@pytest.mark.parametrize(("n", "verified"), [(16, False), (64, True)])
def test_a_faceted_result_is_judged_by_its_mesh(tmp_path, monkeypatch, n, verified):
    _faceted(monkeypatch)
    sagitta = 10.0 * (1 - math.cos(math.pi / n))
    assert (sagitta < 0.1) is verified  # and 16 strips turn by more than ``stl.SHARP_RAD``
    r = reconstruct_mesh(_bar(tmp_path / "bar.stl", n), tolerance="coarse",
                         output_dir=tmp_path / "job")  # fmt: skip
    v, sections = r.report.verdicts, r.report.sections
    assert sections["accuracy"]["reconstruction_to_mesh"]["max_mm"] == 0.0
    assert sections["accuracy"]["mesh_discretisation"]["max_mm"] == pytest.approx(
        sagitta, rel=0.05)  # fmt: skip
    assert r.outputs["step"].name == "result.step"  # delivered either way, not ``partial_``
    assert r.outputs["step"].exists()
    text = (tmp_path / "job" / "report.md").read_text(encoding="utf-8")
    assert "## Accuracy" in text
    assert "certified accuracy: identical to the mesh; none against the original CAD" in text
    assert len(accuracy_lines(r)) == 4
    # no condition on fitted surfaces where there are none
    assert "if the fitted surfaces" not in accuracy_lines(r)[2]
    if verified:
        assert r.status is Status.SUCCESS, [(i.code, i.message) for i in r.issues]
        assert "estimated, not certified" in classify(r, "coarse")["geometrically_accurate"]
    else:
        assert r.status is Status.NOT_RESOLVABLE
        assert v["accuracy_target"] == "not_resolvable"
        assert v["result_class"] == "not_resolvable"
        assert r.issues_with("VALIDATION.ACCURACY_NOT_RESOLVABLE")
        assert classify(r, None)["geometrically_accurate"] == "not verifiable from this mesh"


def test_a_coarse_cylinder_rebuilt_exactly_is_delivered_as_not_resolvable(tmp_path):
    """The cylinder passes through every vertex, 0.19 mm off the facets. A bar of 16 sides has the
    same mesh and is as far from it: that is what the estimate has to say."""
    r = reconstruct_mesh(_bar(tmp_path / "bar.stl", 16), tolerance="coarse",
                         output_dir=tmp_path / "job")  # fmt: skip
    assert r.report.sections["reconstruction"]["level"] == "analytic"
    assert r.status is Status.NOT_RESOLVABLE, [(i.code, i.message) for i in r.issues]
    assert r.outputs["step"].name == "result.step"
    assert r.report.sections["reconstruction"]["region_types"] == {"cylinder": 1, "plane": 2}
    accuracy = r.report.sections["accuracy"]
    assert accuracy["reconstruction_to_mesh"]["vertices_max_mm"] < 1e-6
    assert accuracy["reconstruction_to_original"]["estimated_mm"] == pytest.approx(0.192, abs=0.005)
    assert accuracy["mesh_discretisation"]["max_mm"] == pytest.approx(0.192, abs=0.005)


def test_a_small_coarse_pin_is_a_cylinder_and_the_floor_stays(tmp_path):
    """Radius 4 in 16 strips, 0.077 mm off them: it was a success with 16 flat faces."""
    r = reconstruct_mesh(_bar(tmp_path / "pin.stl", 16, radius=4.0, height=12.0),
                         tolerance="coarse", output_dir=tmp_path / "job")  # fmt: skip
    assert r.status is Status.SUCCESS
    assert r.report.sections["reconstruction"]["region_types"] == {"cylinder": 1, "plane": 2}
    assert r.report.tolerance["floor_mm"] < 1e-3
    sagitta = 4.0 * (1 - math.cos(math.pi / 16))
    orig = r.report.sections["accuracy"]["reconstruction_to_original"]
    assert orig["estimated_mm"] == pytest.approx(sagitta, abs=1e-3)
    assert "where the mesh vertices vouch for them" in accuracy_lines(r)[2]


def _profile_bar(path, corner, height: float = 10.0):
    """A 40 x 25 bar with the points ``corner`` in place of its corner (40, 25)."""
    import trimesh

    P = [(0.0, 0.0), (40.0, 0.0), *corner, (0.0, 25.0)]
    trimesh.convex.convex_hull([(*p, z) for z in (0.0, height) for p in P]).export(path)
    return path


def test_a_round_edge_of_two_strips_is_no_silent_success(tmp_path):
    """Radius 10 from the side to a crease at the top, in two chords that turn by 16, 32 and 42
    degrees: built as chamfers, 0.39 mm off the round. Chamfers in its place have the same mesh."""
    corner = [(30 + 10 * math.cos(math.radians(t)),
               25 + 10 * (math.sin(math.radians(t)) - math.sin(math.radians(64))))
              for t in (0, 32, 64)]  # fmt: skip
    r = reconstruct_mesh(_profile_bar(tmp_path / "bar.stl", corner), tolerance="coarse",
                         output_dir=tmp_path / "job")  # fmt: skip
    assert r.status is Status.SUCCESS_WITH_WARNINGS
    assert r.report.verdicts["result_class"] == "strips_may_be_round"
    assert warning_reason(r)[0] == "flat strips that may stand for a round face"
    (issue,) = r.issues_with("VALIDATION.STRIPS_MAY_BE_ROUND")
    assert 0.39 <= issue.measured <= 0.8
    orig = r.report.sections["accuracy"]["reconstruction_to_original"]
    assert orig["estimated_upper_mm"] >= issue.measured
    assert "the mesh of a round face" in accuracy_lines(r)[-1]


def test_a_bar_with_single_chamfers_gets_no_warning(tmp_path):
    r = reconstruct_mesh(_profile_bar(tmp_path / "bar.stl", [(40, 22), (37, 25)]),
                         tolerance="coarse", output_dir=tmp_path / "job")  # fmt: skip
    assert r.status is Status.SUCCESS
    assert not r.issues
