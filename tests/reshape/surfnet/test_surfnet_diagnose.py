"""The first inconsistent stage of a network and its kind (report 39)."""

from __future__ import annotations

from reshape.surfnet.diagnose import (
    Finding,
    Kind,
    Stage,
    assembly_stages,
    consistency,
    fitting_stages,
    origin,
)

NETWORK = {
    "vertex_move_max_mm": 0.01, "edge_move_max_mm": 0.02, "analytic_gap_max_mm": 0.003,
    "analytic_reverts": [{"round": 1, "faces": {4: "0.2 mm from its edges"}}, {"faces": {}}],
    "faces": {
        2: {"status": "corrected", "violation_before": 8.0, "gap_before_mm": 0.05,
            "gap_after_mm": 0.01},
        7: {"status": "fold", "violation_before": 3.0, "gap_before_mm": 0.03,
            "gap_after_mm": 0.03, "refused": {"gap_after_mm": 0.02}},  # the prediction stays
    },
}  # fmt: skip


def test_a_corrected_face_is_resolved_and_a_folding_one_stays_open():
    shared, predicted, corrected = fitting_stages(NETWORK)
    assert [f.entity for f in shared.findings] == ["F4"]
    assert not shared.open()
    assert {f.entity for f in predicted.findings} == {"F2", "F7"}
    assert not predicted.open()
    assert [f.entity for f in corrected.open()] == ["F7"]
    assert corrected.measured["face_gap_mm"] == 0.03
    assert corrected.open()[0].measured_mm == 0.03


def test_the_origin_is_the_earliest_stage_not_the_last_symptom():
    wire = Finding(Kind.TRIMMING, "F9", "NotClosed")
    stages = [Stage("reference"), Stage("converted", {}, (wire,)), *fitting_stages(NETWORK),
              Stage("realized", {}, (wire,))]  # fmt: skip
    first = origin(stages)
    assert (first["stage"], first["kinds"]) == ("converted", ["trimming"])
    assert origin(stages, {"F7"})["stage"] == "correction"
    assert origin(stages, {"F1"}) is None
    assert origin(stages[:1]) is None


def test_an_edge_finding_concerns_its_faces():
    edge = Finding(Kind.TOPOLOGY, "E3", "an open edge", faces=("F1", "F2"))
    assert origin([Stage("reference", {}, (edge,))], {"F2"})["entities"] == ["E3"]
    assert edge.to_dict()["faces"] == ["F1", "F2"]


ASSEMBLY = {
    "corner_move_max_mm": 0.004, "edge_gap_mm": 0.01, "demoted_regions": [3],
    "assembly_feedback": [
        {"region": 3, "kind": "torus", "reason": "its surface lies 0.6 mm from its own triangles",
         "failure": "mesh_chord", "incompatible_with": [], "action": "demoted"},
        {"region": 5, "kind": "cone", "reason": "wire of region 5", "failure": "incompatible",
         "incompatible_with": [8], "action": "B-spline"},
        {"solid": "not valid", "kind": "realization", "suspects": [6]},
        {"region": 6, "kind": "plane", "reason": "RuntimeError: Standard_Failure",
         "failure": "numerical", "incompatible_with": [], "action": "dissolved into [2]"},
    ],
    "followed": {"used": True, "edge_gap_before_mm": 0.03},
}  # fmt: skip


def test_the_steps_of_an_assembly_say_which_regions_were_to_blame():
    said = {s.name: s for s in assembly_stages(ASSEMBLY, {"torus": 0.02, "plane": 0.01}, 0.1)}
    assert said["fits"].measured == {"vertex_off_mm": 0.02}
    assert [f.entity for f in said["fits"].open()] == ["R3"]  # left faceted
    assert said["shared entities"].measured == {"corner_move_mm": 0.004}
    assert [(f.entity, f.kind, f.faces) for f in said["faces"].findings] == [
        ("R5", Kind.FITTING, ("R8",)), ("R6", Kind.REALIZATION, ())]  # fmt: skip
    assert not said["faces"].open()
    assert said["solid"].measured["edge_gap_mm"] == 0.03
    assert said["solid"].findings[0].kind is Kind.REALIZATION
    assert not said["solid"].open()  # a later one was taken
    assert said["correction"].measured["edge_gap_mm"] == 0.01
    assert not said["correction"].findings
    first = consistency(list(said.values()))["first_unresolved"]
    assert (first["stage"], first["entities"]) == ("fits", ["R3"])


def test_an_assembly_without_a_solid_ends_with_what_stopped_it():
    build = {"failed": "wire of region 5", "failed_regions": {5: "wire of region 5"}}
    faces, solid = assembly_stages(build)[2:4]
    assert [f.entity for f in faces.open()] == ["R5"]
    assert not solid.findings
    solid = assembly_stages({"failed": "no closed shell after sewing"})[3]
    assert solid.open()[0].kind is Kind.REALIZATION


def test_a_gap_above_the_target_and_a_refused_correction_stay_open():
    build = {"edge_gap_mm": 0.3, "followed": {"refused": "wire of region 2",
                                              "edge_gap_before_mm": 0.3},
             "assembly_feedback": [{"solid": "an edge leaves its face by more than the target",
                                    "suspects": [2, 4]}]}  # fmt: skip
    solid, correction = assembly_stages(build, target_mm=0.1)[3:]
    assert solid.open()[0].faces == ("R2", "R4")
    assert correction.open()[0].measured_mm == 0.3
    assert not assembly_stages({**build, "edge_gap_mm": 0.05}, target_mm=0.1)[3].open()


def _note(region, attempt, action="demoted", failure="off_edges", **k):
    return {"region": region, "kind": "bspline", "reason": f"reason {attempt}", "attempt": attempt,
            "failure": failure, "incompatible_with": [], "action": action, **k}  # fmt: skip


def _refused(attempt, *suspects):
    return {"solid": "an edge leaves its face", "kind": "fitting", "attempt": attempt,
            "suspects": list(suspects)}  # fmt: skip


def test_the_findings_are_about_the_solid_that_is_delivered():
    """A solid with a gap came back because giving up its region 0 gave none: region 0 has its
    surface and its gap, whatever the notes of the later attempts say."""
    build = {"edge_gap_mm": 0.16, "attempt": 1, "demoted_regions": [7],
             "ended_with": "no closed shell after sewing",
             "assembly_feedback": [
                 _refused(0, 5), _note(5, 0, "kept"), _note(7, 0),
                 _refused(1, 0), _note(0, 1, "kept"), _note(0, 1), _note(9, 2)]}  # fmt: skip
    faces, solid = assembly_stages(build, target_mm=0.1)[2:4]
    assert [(f.entity, f.resolved) for f in faces.findings] == [
        ("R5", True), ("R7", False), ("R0", False)]  # fmt: skip
    earlier, own = solid.findings
    assert earlier.resolved
    assert not own.resolved
    assert own.detail.endswith("ended with: no closed shell after sewing")
    # without a gap the same notes leave only what is faceted
    faces, solid = assembly_stages({**build, "edge_gap_mm": 0.0, "attempt": 3}, target_mm=0.1)[2:4]
    assert [f.entity for f in faces.open()] == ["R7"]
    assert not solid.open()


def test_a_region_has_one_finding_its_last_state():
    notes = [_note(3, 0, "kept"), _note(3, 1, failure="mesh_chord")]
    build = {"assembly_feedback": notes, "demoted_regions": [3], "attempt": 1}
    fits, _corners, faces = assembly_stages(build)[:3]
    assert [f.detail for f in fits.open()] == ["bspline: reason 1"]
    assert not faces.findings


def test_a_face_off_its_edges_or_off_the_mesh_does_not_fit():
    kinds = {"off_edges": Kind.FITTING, "off_mesh": Kind.FITTING, "topology": Kind.TOPOLOGY,
             "unresolved": Kind.TRIMMING, "numerical": Kind.REALIZATION}  # fmt: skip
    for failure, kind in kinds.items():
        build = {"assembly_feedback": [_note(1, 0, failure=failure)], "demoted_regions": [1]}
        assert assembly_stages(build)[2].open()[0].kind is kind


def test_regions_without_a_surface_are_named_and_what_was_not_measured_is_left_out():
    stages = assembly_stages({"demoted_regions": []}, without={4: "nothing holds it"})
    assert [(f.entity, f.detail) for f in stages[0].open()] == [("R4", "nothing holds it")]
    assert all(not s.measured for s in stages)
    none = assembly_stages({"failed": "2 region(s), none with a surface"}, without={0: "", 1: ""})
    assert origin(none)["entities"] == ["R0", "R1"]
    assert none[3].open()[0].kind is Kind.FITTING


def test_another_solid_in_place_of_the_assembled_one_is_told():
    stages = assembly_stages({"edge_gap_mm": 0.01}, instead="the mixed solid failed its accuracy")
    assert origin(stages)["detail"] == "the mixed solid failed its accuracy"


def test_a_refused_correction_that_was_not_needed_is_resolved():
    build = {"edge_gap_mm": 0.03, "followed": {"refused": "x", "edge_gap_before_mm": 0.03}}
    (found,) = assembly_stages(build, target_mm=0.1)[4].findings
    assert found.resolved
    assert not assembly_stages(build, target_mm=0.02)[4].findings[0].resolved


def test_a_failure_is_told_once():
    build = {"failed": "not valid", "assembly_feedback": [
        {"solid": "not valid", "kind": "realization", "attempt": 0, "suspects": []}]}  # fmt: skip
    assert len(assembly_stages(build)[3].open()) == 1
    build = {"failed": "wire of region 5", "failed_regions": {5: "wire of region 5"},
             "assembly_feedback": [_note(5, 2, "kept", "numerical")]}  # fmt: skip
    (found,) = assembly_stages(build)[2].open()
    assert found.kind is Kind.REALIZATION  # not trimming, whatever ended the attempt
