"""The edited NX part and its report in their places: the original is never written, an earlier part
is only replaced by a verified one, and the command line says what came of it."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import reshape_adapters.__main__ as cli
from reshape_adapters import nx_history
from reshape_adapters.nx_batch import NxJobError
from reshape_adapters.nx_history import NxHistory, edit_nx_history

OLD = b"AN EARLIER GOOD PART"


@pytest.fixture
def shop(tmp_path, monkeypatch):
    """``shop(ok=..., code=..., during=...)``: the edit with a stand-in for what decides on it."""
    original = tmp_path / "Parça hot.prt"
    original.write_bytes(b"THE ORIGINAL")
    target = tmp_path / "out" / "cold.prt"
    target.parent.mkdir()
    target.write_bytes(OLD)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))

    def run(ok=True, code="", during=lambda session: None, out=target, prt=original, **how):
        asked = {}

        def decide(result, reference, nodes, open_session, folder, **more):
            asked.update(more, files=(result, reference, nodes))
            during(open_session)
            (report := Path(folder) / "report.json").write_text("{}")
            (part := Path(folder) / "candidate.prt").write_bytes(b"THE COLD PART")
            return {"ok": ok, "code": code, "message": "said", "label": "verified feasible",
                    "level": 2, "summary": {"a": 1}, "part": str(part) if ok else None,
                    "files": [str(report)]}  # fmt: skip

        monkeypatch.setattr(nx_history, "edit_native_history", decide)
        got = edit_nx_history(prt, "job", "hot.step", "nodes.csv", out,
                              run_journal=tmp_path / "run_journal.exe", **how)  # fmt: skip
        assert original.read_bytes() in (b"THE ORIGINAL", b"CHANGED")
        return got, asked

    run.original, run.target = original, target
    return run


def test_a_verified_part_takes_its_place_with_the_report_beside_it(shop):
    got, asked = shop(levels=(1, 2), protected=["Rb"], ranges={"T": (11.0, 13.0)})
    assert (got.prt, got.verified, got.code, got.level) == (shop.target, True, "", 2)
    assert shop.target.read_bytes() == b"THE COLD PART"
    assert got.report == shop.target.with_name("cold_history")
    assert (got.report / "report.json").exists()
    assert asked["levels"] == (1, 2)
    assert asked["protected"] == ["Rb"]
    assert asked["ranges"] == {"T": (11.0, 13.0)}
    assert len(asked["about"]["original part"]) == 64  # its checksum


def test_without_success_the_earlier_part_stays_and_the_report_says_why(shop):
    got, _ = shop(ok=False, code="not_reached")
    assert (got.prt, got.verified, got.code) == (None, False, "not_reached")
    assert "Mode 3 result remains valid" in got.hint
    assert shop.target.read_bytes() == OLD
    assert (got.report / "report.json").exists()


def test_the_original_is_never_the_target(shop):
    got, asked = shop(out=shop.original)
    assert (got.prt, got.code) == (None, "same_file")
    assert asked == {}
    assert shop.original.read_bytes() == b"THE ORIGINAL"


def test_only_a_part_file_can_be_edited(shop, tmp_path):
    (other := tmp_path / "hot.step").write_text("ISO-10303-21;")
    assert shop(prt=other)[0].code == "no_part"
    assert shop(prt=tmp_path / "none.prt")[0].code == "no_part"


def test_a_part_that_changes_meanwhile_is_not_built_on(shop):
    got, _ = shop(during=lambda session: shop.original.write_bytes(b"CHANGED"))
    assert (got.prt, got.code) == (None, "original_changed")
    assert shop.target.read_bytes() == OLD


def test_a_session_is_opened_on_the_original_or_on_the_edited_part(shop, tmp_path):
    opened, stop = [], []

    def look(session):
        opened.extend([session(None), session(tmp_path / "candidate.prt")])
        stop.append(True)

    shop(during=look, cancelled=lambda: bool(stop))
    assert [s.source for s in opened] == [shop.original, tmp_path / "candidate.prt"]
    assert opened[0].cancelled()


def test_trouble_with_nx_is_told_with_its_code(shop):
    def fail(session):
        raise NxJobError("nx_no_license", "no licence", "Ask for one.")

    got, _ = shop(during=fail)
    assert (got.available, got.prt, got.code) == (True, None, "nx_no_license")
    assert got.hint == "Ask for one."
    assert shop.target.read_bytes() == OLD


def test_without_nx_nothing_is_tried(monkeypatch, tmp_path):
    monkeypatch.setattr(nx_history, "find_run_journal", lambda: None)
    got = edit_nx_history("a.prt", "job", "hot.step", "nodes.csv", tmp_path / "b.prt")
    assert (got.available, got.code) == (False, "nx_missing")


ARGS = ["nx-history", "--part", "a.prt", "--result", "job", "--reference", "hot.step", "--nodes",
        "n.csv", "--out", "b.prt"]  # fmt: skip


@pytest.mark.parametrize(("res", "code"), [
    (NxHistory(True, prt=Path("b.prt"), verified=True), 0),
    (NxHistory(True, prt=Path("b (1).prt"), verified=True, code="target_locked"), 3),
    (NxHistory(True, code="not_reached"), 1),
    (NxHistory(False, code="nx_missing"), 3)])  # fmt: skip
def test_the_command_says_what_came_of_it(monkeypatch, capsys, res, code):
    monkeypatch.setattr(cli, "edit_nx_history", lambda *a, **k: res)
    assert cli.main(ARGS) == code
    assert json.loads(capsys.readouterr().out)["code"] == res.code


def test_the_command_hands_on_what_was_asked_for(monkeypatch, capsys, tmp_path):
    seen = {}

    def note(*files, **how):
        seen.update(how, files=files)
        how["on_stage"]("changing numbers")
        return NxHistory(True, prt=Path("b.prt"), verified=True)

    monkeypatch.setattr(cli, "edit_nx_history", note)
    stop = tmp_path / "stop"
    assert cli.main([*ARGS, "--levels", "12", "--protect", "Rb", "--protect", "HOLES",
                     "--range", "T=11:13.5", "--cancel-file", str(stop)]) == 0  # fmt: skip
    assert seen["files"] == ("a.prt", "job", "hot.step", "n.csv", "b.prt")
    assert seen["levels"] == [1, 2]
    assert seen["protected"] == ["Rb", "HOLES"]
    assert seen["ranges"] == {"T": (11.0, 13.5)}
    assert "stage: changing numbers" in capsys.readouterr().err
    assert not seen["cancelled"]()
    stop.touch()
    assert seen["cancelled"]()


@pytest.mark.parametrize("text", ["T", "T=5", "T=5:1", "=1:2", "T=a:b"])
def test_a_range_that_is_none_is_refused(text):
    with pytest.raises(SystemExit):
        cli.main([*ARGS, "--range", text])
