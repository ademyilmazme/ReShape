# ruff: noqa: PT018, PT011
"""Command line: commands, exit codes, console logging and the launcher."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from reshape import __version__, cli
from reshape.pipeline import Status

ROOT = Path(__file__).resolve().parents[3]


def _morph_args(step, nodes, out, *extra):
    return [
        *("morph", "--reference", str(step), "--nodes", str(nodes), "--tier", "engineering"),
        *("--semantics", "forward", "--direction", "cold_to_hot", "--out", str(out)),
        *extra,
    ]


@pytest.fixture
def stop_at_convert(monkeypatch):
    """Plumbing tests: the CLI's ``morph_cad`` is cancelled when the morph stages start."""
    from reshape.core.context import CancelToken

    real = cli.morph_cad

    def wrapped(*a, **kw):
        token = CancelToken()

        class Stop:
            def report(self, stage, fraction, message=""):
                if stage == "convert":
                    token.set()

        return real(*a, cancel=token, progress=Stop(), **kw)

    monkeypatch.setattr(cli, "morph_cad", wrapped)


@pytest.mark.slow
def test_morph_command_exits_0_on_success_and_writes_reports(
    part_step, part_bent, tmp_path, capsys
):
    code = cli.main(_morph_args(part_step, part_bent.csv_path, tmp_path / "out"))
    out = capsys.readouterr().out
    assert code == cli.EXIT_OK == 0
    assert "status: success" in out and "PIPELINE.STAGE_NOT_AVAILABLE" not in out
    assert "summary:" in out and "best tier passed:" in out
    assert (tmp_path / "out" / "report.json").is_file()
    assert (tmp_path / "out" / "outputs" / "result.step").is_file()


def test_inconclusive_status_exits_3():
    from reshape.pipeline import Status

    assert cli._EXIT[Status.INCONCLUSIVE] == cli.EXIT_NOT_RESOLVABLE == 3


@pytest.mark.parametrize("flag", [["--target-mm", "0.02"], ["--target-rel", "1e-4"]])
def test_other_target_forms_are_accepted(flag, part_step, part_bent, tmp_path, stop_at_convert):
    args = _morph_args(part_step, part_bent.csv_path, tmp_path / "o")
    args[args.index("--tier") : args.index("--tier") + 2] = flag
    assert cli.main(args) == cli.EXIT_CANCELLED
    doc = json.loads((tmp_path / "o" / "report.json").read_text(encoding="utf-8"))
    assert doc["tolerance"]["spec"]["name"] == flag[0][2:]


def test_unit_factor_flag_reaches_the_pipeline(
    part_step, part_bent, write_nodes, tmp_path, capsys, stop_at_convert
):
    path = write_nodes(
        part_bent.ids,
        part_bent.X / 1000,
        part_bent.U / 1000,
        units="m",
    )
    out = tmp_path / "o"
    assert cli.main(_morph_args(part_step, path, out, "--unit-factor", "1000")) == 130
    text = capsys.readouterr().out
    assert "CANCELLED.REQUESTED" in text and "UNITS.SCALE_MISMATCH" not in text
    assert cli.main(_morph_args(part_step, path, tmp_path / "o2")) == 1
    assert "UNITS.SCALE_MISMATCH" in capsys.readouterr().out


def test_check_nodes_exit_codes(part_step, part_bent, write_nodes, capsys):
    assert cli.main(["check-nodes", "--reference", str(part_step),
                     "--nodes", str(part_bent.csv_path)]) == 0  # fmt: skip
    assert "result: passed" in capsys.readouterr().out
    shifted = write_nodes(part_bent.ids, part_bent.X + [15, -8, 4], part_bent.U)
    assert cli.main(["check-nodes", "--reference", str(part_step), "--nodes", str(shifted)]) == 1
    out = capsys.readouterr().out
    assert "UNITS.COORDINATE_SYSTEM" in out and "result: failed" in out


def test_without_a_target_every_mode_uses_the_default_tier_of_0_1_mm():
    for argv in (["morph", "--reference", "a.step", "--nodes", "n.csv", "--semantics",
                  "forward", "--out", "o"],
                 ["mode2", "--reference", "a.step", "--mesh", "m.stl", "--out", "o"],
                 ["mode1", "--mesh", "m.stl", "--out", "o"]):  # fmt: skip
        spec = cli._tolerance(cli.build_parser().parse_args(argv))
        assert spec.absolute_mm == pytest.approx(0.1)
        assert spec.name == "coarse"
    args = cli.build_parser().parse_args(["mode1", "--mesh", "m.stl", "--out", "o",
                                          "--tier", "standard"])  # fmt: skip
    assert cli._tolerance(args).absolute_mm == pytest.approx(0.05)  # still configurable


def test_usage_errors_exit_2(part_step, part_bent, tmp_path, capsys):
    ref, nodes, out = str(part_step), str(part_bent.csv_path), str(tmp_path / "o")
    base = ["morph", "--reference", ref, "--nodes", nodes, "--semantics", "forward", "--out", out]
    assert cli.main([]) == 2  # no command
    assert cli.main(["morph"]) == 2  # missing required arguments
    assert cli.main([*base, "--tier", "coarse", "--target-mm", "0.1"]) == 2  # exclusive group
    assert cli.main([*base, "--tier", "sloppy"]) == 2
    assert cli.main([*base, "--target-mm", "-1"]) == 2
    assert cli.main([*base, "--target-mm", "abc"]) == 2
    assert cli.main(["morph", "--reference", ref, "--nodes", nodes, "--tier", "coarse",
                     "--semantics", "backward", "--out", out]) == 2  # fmt: skip
    assert cli.main(["frobnicate"]) == 2
    err = capsys.readouterr().err
    assert "usage" in err.lower()


def test_version(capsys):
    assert cli.main(["--version"]) == 0
    assert __version__ in capsys.readouterr().out


def test_status_to_exit_code_mapping(monkeypatch, part_step, part_bent, tmp_path):
    def fake(status):
        return lambda *a, **k: SimpleNamespace(status=status, issues=(), outputs={})

    expected = {
        Status.SUCCESS: 0,
        Status.FAILED: 1,
        Status.NOT_RESOLVABLE: 3,
        Status.CANCELLED: 130,
    }
    for status, code in expected.items():
        monkeypatch.setattr(cli, "morph_cad", fake(status))
        assert cli.main(_morph_args(part_step, part_bent.csv_path, tmp_path / "o")) == code


def test_keyboard_interrupt_exits_130(monkeypatch, part_step, part_bent, tmp_path):
    def interrupt(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "morph_cad", interrupt)
    assert cli.main(_morph_args(part_step, part_bent.csv_path, tmp_path / "o")) == 130


def test_console_handler_is_attached_only_during_the_command(
    part_step, part_bent, tmp_path, capsys, stop_at_convert
):
    logger = logging.getLogger("reshape")
    before, level = list(logger.handlers), logger.level
    cli.main(_morph_args(part_step, part_bent.csv_path, tmp_path / "o"))
    assert list(logger.handlers) == before and logger.level == level
    err = capsys.readouterr().err
    assert "CANCELLED.REQUESTED" in err  # the console handler showed the diagnostics log


def test_missing_input_is_a_failed_run_not_a_crash(part_bent, tmp_path, capsys):
    code = cli.main(_morph_args(tmp_path / "nope.step", part_bent.csv_path, tmp_path / "o"))
    assert code == 1 and "INPUT.FILE_NOT_FOUND" in capsys.readouterr().out


def _subprocess_env():
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    return env


def test_launcher_script_and_module_entry_point():
    for cmd in ([sys.executable, str(ROOT / "scripts" / "reshape.py"), "--version"],
                [sys.executable, "-m", "reshape", "--version"]):  # fmt: skip
        done = subprocess.run(
            cmd, capture_output=True, text=True, env=_subprocess_env(), timeout=120
        )
        assert done.returncode == 0 and __version__ in done.stdout, done.stderr


def _fake(status, verdicts, *, codes=(), s6_excess=0.0, nodal_ok=True):
    from types import SimpleNamespace

    from reshape.pipeline import Status

    crit = [{"id": "S6", "details": {"excess_max_mm": s6_excess}}]
    report = SimpleNamespace(verdicts=verdicts, sections={"strict_validation": {"criteria": crit}})
    issues = tuple(SimpleNamespace(code=c) for c in codes)
    return SimpleNamespace(status=getattr(Status, status), issues=issues, report=report,
                           nodal=SimpleNamespace(passed=nodal_ok))  # fmt: skip


_PASS = {c: "pass" for c in ("S1", "S2", "S3", "S4", "S5", "S6", "step_roundtrip")}


def test_summary_names_the_first_stage_that_did_not_fit_together():
    from reshape.surfnet.diagnose import Finding, Kind, Stage, consistency

    def summary(status, *found):
        run = _fake(status, {**_PASS, "S6": "fail"})
        run.report.sections["network_consistency"] = consistency(
            [Stage("reference", findings=found), Stage("realized")])  # fmt: skip
        return cli._summary_lines(run)

    far = [Finding(Kind.TRIMMING, f"E{k}", "it lies 0.9 mm from F2", 0.9) for k in (4, 7, 9)]
    text = "  first inconsistent stage: reference (trimming): E4: it lies 0.9 mm from F2"
    assert summary("FAILED", *far)[-2] == text + " (and 2 more)"
    assert summary("INCONCLUSIVE", far[0])[-2] == text
    closed = Finding(Kind.TRIMMING, "E4", "it lies 0.9 mm from F2", 0.9, resolved=True)
    for lines in (summary("SUCCESS", *far), summary("FAILED", closed), summary("FAILED")):
        assert not [x for x in lines if "first inconsistent" in x]


def test_summary_names_the_deciding_criterion_best_tier_and_action():
    acc = {"accuracy_target": "fail", "accuracy_standard": "fail", "accuracy_coarse": "pass"}
    lines = "\n".join(cli._summary_lines(_fake("FAILED", {**_PASS, **acc}, s6_excess=0.011)))
    assert "deciding criterion: accuracy" in lines
    assert "best tier passed: coarse (0.1 mm)" in lines and "--tier coarse" in lines
    # S6 excess above the coarsest target (0.1 mm): no tier passes
    lines = "\n".join(cli._summary_lines(_fake("FAILED", {**_PASS, **acc}, s6_excess=0.11)))
    assert "best tier passed: none" in lines
    s4 = {**_PASS, "S4": "inconclusive", "accuracy_target": "pass"}
    lines = "\n".join(cli._summary_lines(_fake("INCONCLUSIVE", s4)))
    assert "deciding criterion: S4 (self-interference)" in lines
    assert "best tier passed: none" in lines
    lines = "\n".join(cli._summary_lines(_fake("FAILED", {}, codes=("RESOURCE.TIME_BUDGET",))))
    assert "deciding criterion: time budget" in lines and "--timeout-s" in lines
    acc_ok = {"accuracy_target": "pass", "accuracy_standard": "pass", "accuracy_coarse": "pass"}
    ok = {**_PASS, **acc_ok}
    lines = "\n".join(cli._summary_lines(_fake("SUCCESS", ok)))
    assert "deciding criterion" not in lines and "best tier passed: standard" in lines
    warned = {
        "local_deviation": "local deviation above the target",
        "shared_boundary_gap": "gap at a shared edge",
        "shared_boundary_unproven": "not proven for every shared edge",
    }
    for cls, reason in warned.items():  # each names its own reason and what to look at
        got = cli._summary_lines(_fake("SUCCESS_WITH_WARNINGS", {**ok, "result_class": cls}))
        assert any(x.startswith(f"  deciding criterion: {reason}") for x in got)
        where = "deviation" if cls == "local_deviation" else "shared_boundary"
        assert where in next(x for x in got if x.startswith("  suggested action"))
    nr = {**_PASS, "accuracy_target": "not_resolvable"}
    assert "deciding criterion: floor" in "\n".join(cli._summary_lines(_fake("NOT_RESOLVABLE", nr)))
