"""An NX session that stays open, against a simulated ``run_journal.exe`` that speaks its protocol:
answers arrive whole, a refusal ends nothing, an end of NX is noticed, nothing is left behind."""

from __future__ import annotations

import json
import os
import sys

import pytest

from reshape_adapters import nx_batch, nx_session
from reshape_adapters.nx_batch import NxJobError
from reshape_adapters.nx_session import NxSession

pytestmark = pytest.mark.skipif(os.name != "nt", reason="NX runs on Windows")

FAKE = r"""
import json, os, sys, time

say = json.load(open(os.environ["FAKE_NX"], encoding="utf-8"))
json.dump({"ok": True, "stage": "ready"}, open("result.json", "w"))
n = 0
while True:
    name = "ask_%d.json" % n
    if not os.path.exists(name):
        time.sleep(0.002)
        continue
    q = json.load(open(name))
    if q["ask"] == "quit":
        break
    how, out = say.get(q["ask"]), {"done": True, "question": q, "part": open("part.prt").read()}
    if how == "end":
        json.dump({"ok": False, "stage": "trial", "error": "memory"}, open("result.json", "w"))
        sys.exit(5)
    if how == "silent":
        time.sleep(60)
    if how == "refuse":
        out = {"done": False, "code": "nx", "error": "it cannot be built", "nx_code": 670024}
    if "points" in q:
        out["rows"] = "back.f8"
        open("back.f8", "wb").write(open(q["points"], "rb").read()[::-1])
    if q["ask"] == "check":
        out.update(solids=1, sheets=0, examine={"invalid_bodies": 1, "faults": {"face-face": 2},
                                                "remarks": {"tiny": 1}, "not_run": ["spikes"]})
    if q["ask"] == "save_as":
        open(q["file"], "w").write("SAVED")
    open("say.tmp", "w").write(json.dumps(out))
    os.replace("say.tmp", "say_%d.json" % n)
    n += 1
json.dump({"ok": True, "stage": "done"}, open("result.json", "w"))
"""


@pytest.fixture
def nx(tmp_path, monkeypatch):
    """``nx(**say)``: a session on a small file; ``say``: what the simulated NX does with a
    question."""
    program = tmp_path / "fake_nx.py"
    program.write_text(FAKE, encoding="utf-8")
    exe = tmp_path / "run_journal.cmd"
    exe.write_text(f'@"{sys.executable}" -I "{program}" %*\n', encoding="mbcs")
    (tmp_path / "jobs").mkdir()
    monkeypatch.setattr(nx_batch.tempfile, "tempdir", str(tmp_path / "jobs"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("FAKE_NX", str(tmp_path / "say.json"))
    (part := tmp_path / "Parça.prt").write_text("ORIGINAL")

    def make(cancelled=lambda: False, **say):
        (tmp_path / "say.json").write_text(json.dumps(say), encoding="utf-8")
        return NxSession(part, exe, cancelled=cancelled)

    make.jobs, make.part = tmp_path / "jobs", part
    return make


def test_rows_go_there_and_back_and_no_file_stays(nx):
    with nx() as s:
        rows = bytes(range(48))
        assert s.distances(rows) == rows[::-1]
        got = s.trial([{"kind": "value", "name": "H", "text": "21"}], keep=True)
        assert got["question"]["edits"][0]["text"] == "21"
        assert got["part"] == "ORIGINAL"  # of a private copy
        left = {p.name for p in s.folder.iterdir()}
        assert not {n for n in left if n.startswith(("ask_", "say_")) or n.endswith((".in", ".f8"))}
        assert s.folder != nx.part.parent
        saved = s.save_as("candidate")
        assert saved.read_text() == "SAVED"
    assert nx.part.read_text() == "ORIGINAL"
    assert list(nx.jobs.iterdir()) == []


def test_faults_of_the_solid_are_told_in_one_list(nx):
    with nx() as s:
        got = s.check()
    assert got["faults"] == ["face-face: 2", "1 invalid bodies"]
    assert got["remarks"] == ["tiny: 1"]
    assert got["not_checked"] == ["spikes"]


def test_a_refused_question_does_not_end_the_session(nx):
    with nx(faces="refuse") as s:
        with pytest.raises(NxJobError, match=r"it cannot be built \(NX 670024\)"):
            s.faces()
        assert s.alive
        assert s.open()["question"]["file"] == "part.prt"


def test_the_end_of_nx_is_noticed_and_a_new_session_can_follow(nx, tmp_path):
    with nx(trial="end") as s:
        with pytest.raises(NxJobError):
            s.trial([])
        assert not s.alive
        (tmp_path / "say.json").write_text("{}")
        s.restart()
        assert s.trial([])["part"] == "ORIGINAL"
        assert s.started == 2
    assert list(nx.jobs.iterdir()) == []


def test_waiting_can_be_cancelled(nx):
    stop = []
    with nx(cancelled=lambda: bool(stop), open="silent") as s:
        stop.append(True)
        with pytest.raises(NxJobError) as caught:
            s.open()
        assert caught.value.code == "cancelled"
    assert list(nx.jobs.iterdir()) == []


def test_a_question_without_an_answer_ends_in_time(nx, monkeypatch):
    with nx(check="silent") as s:
        with pytest.raises(NxJobError) as caught:
            s.ask("check", limit_s=0.3)
        assert caught.value.code == "timeout"


def test_a_file_that_is_held_for_a_moment_is_asked_for_again(monkeypatch):
    monkeypatch.setattr(nx_session.time, "sleep", lambda s: None)
    tries = []

    def read():
        tries.append(1)
        if len(tries) < 4:
            raise PermissionError
        return "read"

    assert nx_session.patient(read) == "read"
    with pytest.raises(PermissionError):
        nx_session.patient(lambda: (_ for _ in ()).throw(PermissionError()))
