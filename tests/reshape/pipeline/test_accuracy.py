"""Accuracy of a Mode 1 result against the mesh and against the original part, kept apart
(``pipeline.accuracy``, report 38)."""

from __future__ import annotations

import math

import pytest

from reshape.api import accuracy_lines, classify, reconstruct_mesh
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
    """Not the estimate beside it: 'about 0.0003 mm (above the target)' says nothing."""
    tc = _tc()
    line = lines(_assess(_dev(1e-6, 0.3, 0.35, tc), _limit(0.02), "analytic", tc)[1])[2]
    assert "about 2e-06 mm" in line
    assert "not claimed: the distance to the mesh is above the target" in line


def test_the_strips_taken_as_chamfers_are_counted_in_words_and_as_a_number():
    tc = _tc()
    dev = _dev(1e-9, 0.02, 0.0, tc)
    section = _assess(dev, {**_limit(0.02), "strips_as_chamfers": 3}, "analytic", tc)[1]
    assert section["mesh_discretisation"]["strips_taken_as_chamfers"] == 3
    assert lines(section)[-1].startswith("narrow strips taken as chamfers: 3 (")
    assert len(lines(_assess(dev, _limit(0.02), "analytic", tc)[1])) == 4  # none: no sentence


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
    """Its 16 flat faces pass through every vertex and lie on the facets: they are as far from the
    pin as the facets, 0.19 mm, and that is what the estimate has to say."""
    r = reconstruct_mesh(_bar(tmp_path / "bar.stl", 16), tolerance="coarse",
                         output_dir=tmp_path / "job")  # fmt: skip
    assert r.report.sections["reconstruction"]["level"] == "analytic"
    assert r.status is Status.NOT_RESOLVABLE, [(i.code, i.message) for i in r.issues]
    assert r.outputs["step"].name == "result.step"
    accuracy = r.report.sections["accuracy"]
    assert accuracy["reconstruction_to_mesh"]["max_mm"] < 1e-9
    assert accuracy["reconstruction_to_original"]["estimated_mm"] == pytest.approx(0.192, abs=0.005)
    assert accuracy["mesh_discretisation"]["max_mm"] == pytest.approx(0.192, abs=0.005)
