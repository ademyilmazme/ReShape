# ruff: noqa: PT018, PT011
"""Public API end to end: morph_cad and check_nodal_file."""

from __future__ import annotations

import logging

import pytest

from reshape import api
from reshape.core.config import ConfigError, FieldSemantics, Mode3Options
from reshape.core.context import CancelToken
from reshape.core.issues import Severity
from reshape.core.tolerance import ToleranceSpec


def _fatal(result):
    return [i.code for i in result.issues if i.severity is Severity.FATAL]


def _stop_at_convert():
    """Cancel token plus a progress sink that sets it when the morph stages start."""
    token = CancelToken()

    class Stop:
        def report(self, stage, fraction, message=""):
            if stage == "convert":
                token.set()

    return {"cancel": token, "progress": Stop()}


@pytest.mark.slow
def test_morph_cad_end_to_end_on_a_bending_field(part_step, part_bent, tmp_path, capsys):
    handlers_before = list(logging.getLogger("reshape").handlers)
    result = api.morph_cad(
        part_step,
        part_bent.csv_path,
        tolerance=ToleranceSpec.tier("engineering"),
        semantics=FieldSemantics.FORWARD,
        direction="cold_to_hot",
        output_dir=tmp_path / "out",
    )
    assert result.status is api.Status.SUCCESS, [i.code for i in result.issues]
    assert _fatal(result) == []
    assert result.nodal is not None and result.nodal.passed
    assert result.report.sections["morph"]["face_plans"][0]["kind"] in (
        "morph_bspline",
        "keep_analytic",
    )
    assert (tmp_path / "out" / "report.json").is_file()
    section = result.report.sections["nodal_field"]
    assert section["semantics"] == "forward" and section["direction"] == "cold_to_hot"
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""  # the library never prints
    assert list(logging.getLogger("reshape").handlers) == handlers_before  # no handler attached


def test_tolerance_may_be_a_tier_name_and_options_a_mapping(part_step, part_bent):
    result = api.morph_cad(
        part_step,
        part_bent.csv_path,
        tolerance="coarse",
        semantics="converged_inverse",
        options={"refinement_max_rounds": 3, "thresholds": {"exact_sample": 5}},
        **_stop_at_convert(),
    )
    cfg = result.report.configuration["values"]
    assert result.report.tolerance["target_mm"] == 0.1 and cfg["refinement_max_rounds"] == 3
    assert cfg["semantics"] == "converged_inverse" and cfg["direction"] == "unspecified"
    assert cfg["thresholds"]["exact_sample"] == 5
    assert result.report.configuration["hash"] == Mode3Options.from_mapping(cfg).fingerprint()


def test_explicit_arguments_override_options(part_step, part_bent):
    opts = Mode3Options(semantics="forward", direction="hot_to_cold")
    result = api.morph_cad(
        part_step, part_bent.csv_path, tolerance="coarse", semantics="unknown",
        direction="cold_to_hot", options=opts, **_stop_at_convert(),
    )  # fmt: skip
    cfg = result.report.configuration["values"]
    assert cfg["semantics"] == "unknown" and cfg["direction"] == "cold_to_hot"
    assert opts.semantics is FieldSemantics.FORWARD  # the caller's object is not modified


def test_misuse_raises_but_failed_runs_do_not(part_step, part_bent, tmp_path):
    with pytest.raises(ConfigError):
        api.morph_cad(part_step, part_bent.csv_path, tolerance="coarse", semantics="sideways")
    with pytest.raises(ConfigError):
        api.morph_cad(part_step, part_bent.csv_path, tolerance="coarse", semantics="forward",
                      direction="up")  # fmt: skip
    with pytest.raises(ValueError, match="unknown tolerance tier"):
        api.morph_cad(part_step, part_bent.csv_path, tolerance="sloppy", semantics="forward")
    with pytest.raises(TypeError):
        api.morph_cad(part_step, part_bent.csv_path, tolerance=0.01, semantics="forward")
    with pytest.raises(TypeError):
        api.morph_cad(123, part_bent.csv_path, tolerance="coarse", semantics="forward")
    with pytest.raises(TypeError):
        api.morph_cad(part_step, part_bent.csv_path, tolerance="coarse", semantics="forward",
                      options=[1, 2])  # fmt: skip
    with pytest.raises(ConfigError):
        api.morph_cad(part_step, part_bent.csv_path, tolerance="coarse", semantics="forward",
                      options={"nonsense": 1})  # fmt: skip
    # a missing input is a failed run, not an exception
    result = api.morph_cad(tmp_path / "nope.step", part_bent.csv_path, tolerance="coarse",
                           semantics="forward")  # fmt: skip
    assert result.status is api.Status.FAILED and _fatal(result) == ["INPUT.FILE_NOT_FOUND"]


def test_cancel_token_and_progress_are_honoured(part_step, part_bent):
    token = CancelToken()
    token.set()
    result = api.morph_cad(
        part_step,
        part_bent.csv_path,
        tolerance="coarse",
        semantics="forward",
        cancel=token,
    )
    assert result.status is api.Status.CANCELLED


def test_check_nodal_file_valid_and_invalid(part_step, part_bent, write_nodes):
    ok = api.check_nodal_file(part_step, part_bent.csv_path)
    assert isinstance(ok, api.NodalValidationReport) and ok.passed
    metres = write_nodes(
        part_bent.ids,
        part_bent.X / 1000,
        part_bent.U / 1000,
        units="m",
    )
    bad = api.check_nodal_file(part_step, metres)
    assert not bad.passed and "UNITS.SCALE_MISMATCH" in {i.code for i in bad.issues}
    fixed = api.check_nodal_file(part_step, metres, unit_factor=1000.0)
    assert fixed.passed


def test_check_nodal_file_reports_unreadable_input_instead_of_raising(
    part_step, part_bent, tmp_path
):
    rep = api.check_nodal_file(tmp_path / "nope.step", part_bent.csv_path)
    assert not rep.passed and rep.issues[0].code == "INPUT.FILE_NOT_FOUND"
    assert rep.get("file").status == "fail"
    junk = tmp_path / "junk.csv"
    junk.write_text("a,b\n1,2\n")
    rep2 = api.check_nodal_file(part_step, junk)
    assert rep2.issues[0].code == "INPUT.MISSING_COLUMNS"
    with pytest.raises(TypeError):
        api.check_nodal_file(None, junk)  # type: ignore[arg-type]
