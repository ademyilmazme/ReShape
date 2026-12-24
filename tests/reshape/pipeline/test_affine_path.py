# ruff: noqa: PT018, PT011
"""Affine exact path (VS1): known answers against the exact transformed CAD, outputs, status."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepTools import breptools
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.gp import gp_Pnt2d
from OCC.Core.TopAbs import TopAbs_FORWARD, TopAbs_IN, TopAbs_ON
from OCC.Core.TopoDS import topods

import reshape.api as api
from reshape import cli
from reshape.core.context import CancelToken
from reshape.core.issues import Issue, Severity
from reshape.core.tolerance import ToleranceSpec
from reshape.kernel import BRepDistance, ShapeHandle, read_brep, read_step, shape_to_bytes
from reshape.kernel.checks import vertex_positions
from reshape.pipeline import Status

PRIMS = ("box", "cylinder", "sphere", "cone", "torus")
MOTIONS = ("rigid", "expansion", "contraction")


def _face_points(handle: ShapeHandle, n: int = 6) -> np.ndarray:
    """Exact points of ``handle`` on a (u, v) grid inside the trim of every face."""
    pts = []
    for fid in handle.index.faces:
        face = handle.index.face(fid)
        s = BRepAdaptor_Surface(face)
        u0, u1, v0, v1 = breptools.UVBounds(face)
        clf = BRepTopAdaptor_FClass2d(topods.Face(face.Oriented(TopAbs_FORWARD)), 1e-9)
        for u in np.linspace(u0, u1, n + 2)[1:-1]:
            for v in np.linspace(v0, v1, n + 2)[1:-1]:
                if clf.Perform(gp_Pnt2d(float(u), float(v))) in (TopAbs_IN, TopAbs_ON):
                    pts.append(s.Value(float(u), float(v)).Coord())
    return np.array(pts)


def _run(case, out, tolerance="engineering"):
    return api.morph_cad(
        case["step"], case["csv"], tolerance=tolerance, semantics="forward",
        direction="cold_to_hot", output_dir=out,
    )  # fmt: skip


@pytest.mark.parametrize("motion", MOTIONS)
@pytest.mark.parametrize(
    "prim", [pytest.param(p, marks=pytest.mark.slow) if p == "cylinder" else p for p in PRIMS]
)  # the cylinder cases take about 4 s each
def test_known_answer_affine_morph(prim, motion, affine_case, tmp_path):
    case = affine_case(prim, motion)
    ref = ShapeHandle.from_shape(case["shape"], "t")
    r = _run(case, tmp_path / "job")
    assert r.status is Status.SUCCESS and r.ok, [i.code for i in r.issues]
    assert {c["id"]: c["status"] for c in r.validation.details["strict"]["criteria"]} == {
        k: "pass" for k in ("S1", "S2", "S3", "S4", "S5", "S6")
    }
    assert r.report.sections["transform"]["surface_types_preserved"] is True
    res = read_brep(r.outputs["brep"])
    assert res.index.surface_types == ref.index.surface_types  # every face keeps its type
    assert res.index.counts == ref.index.counts and res.index.edges == ref.index.edges
    gt = ShapeHandle.from_shape(case["field"].transform_shape(case["shape"]), "gt")
    pts = np.vstack([_face_points(gt), vertex_positions(gt)])
    d_gt_to_res = BRepDistance(res).distance(pts).distance.max()
    d_res_to_gt = (
        BRepDistance(gt)
        .distance(np.vstack([_face_points(res), vertex_positions(res)]))
        .distance.max()
    )
    assert max(d_gt_to_res, d_res_to_gt) <= 1e-6  # exact projections at sample points
    dev = r.report.sections["deviation"]
    assert dev["combined_max_error"]["basis"] == "exact" and dev["verdict_at_target"] == "pass"
    assert dev["combined_max_error"]["upper_mm"] <= 1e-9
    model = r.report.sections["affine_test"]["selected_model"]
    assert model == ("rigid" if motion == "rigid" else "similarity")


@pytest.mark.slow
def test_outputs_report_and_no_claim_between_nodes(affine_case, tmp_path):
    case = affine_case("cylinder", "expansion")
    r = _run(case, tmp_path / "job")
    out = tmp_path / "job" / "outputs"
    assert (out / "result.step").is_file() and (out / "result.brep").is_file()
    assert set(r.outputs) == {"step", "brep", "report", "report_md"}
    doc = json.loads((tmp_path / "job" / "report.json").read_text(encoding="utf-8"))
    assert doc["status"] == "success"
    assert doc["verdicts"]["strict_predicate"] == "pass" and doc["verdicts"]["accuracy_ultra"]
    assert "no geometric claim is made there" in doc["sections"]["deviation"]["statement"]
    assert doc["sections"]["roundtrip"]["passed"] is True
    assert doc["sections"]["roundtrip"]["vertex_deviation_mm"] <= 1e-6
    vol = doc["sections"]["deviation"]["volume_area"]
    assert vol["integrator_eps_relative"] == 1e-9
    assert vol["volume_rel_change"] == pytest.approx(1.02**3 - 1, rel=1e-9)
    nodal = doc["sections"]["deviation"]
    assert nodal["nodal_misfit_heldout"]["n_samples"] > 0 and nodal["n_nodes"] == 300
    assert not any(p.name.startswith("partial_") for p in out.iterdir())


def test_reference_is_never_mutated(affine_case, tmp_path):
    case = affine_case("torus", "expansion")
    before = hashlib.sha256(shape_to_bytes(read_step(case["step"]).handle)).hexdigest()
    r = _run(case, tmp_path / "job")
    after = hashlib.sha256(shape_to_bytes(read_step(case["step"]).handle)).hexdigest()
    tr = r.report.sections["transform"]
    assert before == after and tr["reference_unchanged"] is True
    assert tr["reference_bintools_sha256_before"] == tr["reference_bintools_sha256_after"]


def test_target_below_the_input_floor_is_not_resolvable_not_success(affine_case, tmp_path):
    case = affine_case("box", "rigid")
    r = api.morph_cad(
        case["step"], case["csv"], tolerance="high", semantics="forward",
        options={"input_uncertainty_mm": 0.01}, output_dir=tmp_path / "job",
    )  # fmt: skip
    assert r.status is Status.NOT_RESOLVABLE and not r.ok
    assert r.report.verdicts["accuracy_target"] == "not_resolvable"
    assert "VALIDATION.ACCURACY_NOT_RESOLVABLE" in [i.code for i in r.issues]
    assert "step" in r.outputs  # a valid solid exists, it is just not certified at this target


def test_roundtrip_failure_fails_the_run_and_partial_artefacts_are_prefixed(
    affine_case, tmp_path, monkeypatch
):
    import reshape.pipeline.conclude as ap

    real = ap.check_step_roundtrip

    def broken(handle, path, **kw):
        rt = real(handle, path, **kw)
        issue = Issue("IO.STEP_ROUNDTRIP_MISMATCH", Severity.ERROR, "roundtrip", "injected")
        return replace(rt, passed=False, reasons=("injected",), issues=(issue,))

    monkeypatch.setattr(ap, "check_step_roundtrip", broken)
    r = _run(affine_case("box", "rigid"), tmp_path / "job")
    assert r.status is Status.FAILED
    assert "IO.STEP_ROUNDTRIP_MISMATCH" in [i.code for i in r.issues]
    names = sorted(p.name for p in (tmp_path / "job" / "outputs").iterdir())
    assert names == ["partial_result.brep", "partial_result.step"]
    assert "step" not in r.outputs and "partial_step" in r.outputs


def test_non_affine_field_is_handed_to_the_morph_with_residuals(part_step, part_bent, tmp_path):
    token = CancelToken()

    class Stop:
        def report(self, stage, fraction, message=""):
            if stage == "convert":
                token.set()

    r = api.morph_cad(part_step, part_bent.csv_path, tolerance="engineering",
                      semantics="forward", output_dir=tmp_path / "job", cancel=token,
                      progress=Stop())  # fmt: skip
    assert r.status is Status.CANCELLED
    assert "PIPELINE.STAGE_NOT_AVAILABLE" not in [i.code for i in r.issues]
    fits = r.report.sections["affine_test"]["fits"]
    assert all(f["residuals"]["max_all_mm"] > 0.005 for f in fits.values())
    assert not (tmp_path / "job" / "outputs" / "result.step").exists()


def test_cli_end_to_end_on_a_rigid_case(affine_case, tmp_path, capsys):
    case = affine_case("cone", "rigid")
    code = cli.main(["morph", "--reference", str(case["step"]), "--nodes", str(case["csv"]),
                     "--tier", "engineering", "--semantics", "forward",
                     "--out", str(tmp_path / "out")])  # fmt: skip
    text = capsys.readouterr().out
    assert code == 0 and "status: success" in text
    assert (tmp_path / "out" / "outputs" / "result.step").is_file()


def test_target_below_the_floor_is_not_resolvable_and_s6_judges_only_the_increase(
    affine_case, tmp_path
):
    """VS5 deviation: S6 compares with the reference's own entity tolerances, so a target below
    the floor (here the kernel tolerance 1e-7 mm) is NOT_RESOLVABLE, not a S6 failure; nothing
    is relaxed (the target stays 1e-9 mm, the S6 limit 1e-9 mm applies to the increase)."""
    r = _run(
        affine_case("box", "rigid"), tmp_path / "job", tolerance=ToleranceSpec(absolute_mm=1e-9)
    )
    assert r.status is Status.NOT_RESOLVABLE, [(i.code, i.message) for i in r.issues]
    assert r.report.verdicts["S6"] == "pass" and r.report.verdicts["accuracy_target"] == (
        "not_resolvable"
    )
    s6 = r.report.sections["strict_validation"]["criteria"][5]["details"]
    assert s6["excess_max_mm"] <= s6["limit_mm"] == pytest.approx(1e-9)
    assert "TOLERANCE.BELOW_FLOOR" in [i.code for i in r.issues]
    assert (tmp_path / "job" / "outputs" / "result.step").is_file()


@pytest.mark.parametrize("motion", ["rigid", "expansion"])
def test_every_node_is_measured_however_many_there_are(motion, affine_case, tmp_path):
    """Of the largest distance a subset gives no upper bound: with more nodes than the validation of
    the nodes looks at, an exact motion was not resolvable."""
    case = affine_case("box", motion)
    r = api.morph_cad(case["step"], case["csv"], tolerance=ToleranceSpec(0.1), semantics="forward",
                      options={"thresholds": {"max_check_nodes": 200}},
                      output_dir=tmp_path / "job")  # fmt: skip
    assert "NODAL.SUBSET_CHECKED" in {i.code for i in r.issues}
    assert r.status is Status.SUCCESS, [(i.code, i.message) for i in r.issues]
    dev = r.report.sections["deviation"]
    assert dev["n_distance_nodes"] == dev["n_nodes"] == 300
    assert dev["combined_max_error"]["upper_mm"] <= 1e-9
