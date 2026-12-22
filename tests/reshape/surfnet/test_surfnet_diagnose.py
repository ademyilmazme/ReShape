"""The first inconsistent stage of a network and its kind (report 39)."""

from __future__ import annotations

from reshape.surfnet.diagnose import Finding, Kind, Stage, fitting_stages, origin

NETWORK = {
    "vertex_move_max_mm": 0.01, "edge_move_max_mm": 0.02, "analytic_gap_max_mm": 0.003,
    "analytic_reverts": [{"round": 1, "faces": {4: "0.2 mm from its edges"}}, {"faces": {}}],
    "faces": {
        2: {"status": "corrected", "violation_before": 8.0, "gap_before_mm": 0.05,
            "gap_after_mm": 0.01},
        7: {"status": "fold", "violation_before": 3.0, "gap_before_mm": 0.03,
            "gap_after_mm": 0.02},
    },
}  # fmt: skip


def test_a_corrected_face_is_resolved_and_a_folding_one_stays_open():
    shared, predicted, corrected = fitting_stages(NETWORK)
    assert [f.entity for f in shared.findings] == ["F4"]
    assert not shared.open()
    assert {f.entity for f in predicted.findings} == {"F2", "F7"}
    assert not predicted.open()
    assert [f.entity for f in corrected.open()] == ["F7"]
    assert corrected.measured["face_gap_mm"] == 0.02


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
