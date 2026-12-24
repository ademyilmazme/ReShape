"""One NX batch job against a simulated ``run_journal.exe``: what NX says is understood, an earlier
part is never lost, nothing is left running or lying about (report 40)."""

from __future__ import annotations

import errno
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

from reshape_adapters import nx_batch
from reshape_adapters.nx_batch import NxJob, NxJobError, check_step, check_target, replace_file

pytestmark = pytest.mark.skipif(os.name != "nt", reason="NX runs on Windows")

OLD = b"AN EARLIER GOOD PART"
FAKE = r"""
import ctypes, json, os, subprocess, sys, time

mode = os.environ["FAKE_NX"]
request = json.load(open(sys.argv[3], encoding="utf-8"))


def say(data):
    sys.stderr.buffer.write(data)
    sys.stderr.flush()


def result(**r):
    json.dump(r, open("result.json", "w"))


def part():
    open("part.prt", "wb").write(b"NEW PART " * 1000)


if mode in ("ok", "exit 1 all the same"):
    part()
    result(ok=True, stage="done", request=request, files=sorted(os.listdir(".")),
           ascii=open(sys.argv[3], "rb").read().isascii(),
           env={k: os.environ.get(k) for k in ("UGII_TMP_DIR", "PYTHONHOME", "QT_PLUGIN_PATH")})
    sys.exit(1 if mode != "ok" else 0)
elif mode == "licence":
    say(b"fatal error\r\nrun_journal: failed to initialize UFUN 949896\r\n")
    sys.exit(1)
elif mode == "bytes":  # letters of another code page
    say(b"fatal error\r\nrun_journal: C:/Par\xe7a \xfd\x81/job.py File open failed\r\n")
    sys.exit(1)
elif mode == "exception":
    say(b"\n\nJournal execution results for job.py...\nSyntax errors:\nRuntimeError: boom\n")
    sys.exit(1)
elif mode == "not saved":
    result(ok=False, stage="save", error="NX could not save the part", nx_code=640010)
elif mode == "crash":
    ctypes.windll.kernel32.ExitProcess(0xC0000005)
elif mode == "hang":
    child = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(100)"])
    open(os.environ["FAKE_PIDS"], "w").write("%d %d" % (os.getpid(), child.pid))
    for stage in ("new part", "import step"):
        result(ok=False, stage=stage)
        time.sleep(0.6)
    time.sleep(100)
"""


@pytest.fixture
def nx(tmp_path, monkeypatch):
    """The simulated ``run_journal``; logs and job folders stay in ``tmp_path``."""
    script = tmp_path / "fake_nx.py"
    script.write_text(FAKE, encoding="utf-8")
    exe = tmp_path / "run_journal.cmd"
    exe.write_text(f'@"{sys.executable}" -I "{script}" %*\n', encoding="mbcs")
    (tmp_path / "jobs").mkdir()
    monkeypatch.setattr(nx_batch.tempfile, "gettempdir", lambda: str(tmp_path / "jobs"))
    monkeypatch.setattr(nx_batch.tempfile, "tempdir", str(tmp_path / "jobs"))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("FAKE_PIDS", str(tmp_path / "pids.txt"))
    monkeypatch.setenv("PYTHONHOME", "nowhere")
    monkeypatch.setenv("QT_PLUGIN_PATH", "nowhere")

    def run(mode: str, target: Path, **options):
        monkeypatch.setenv("FAKE_NX", mode)
        options.setdefault("timeout_s", 60.0)
        step = tmp_path / "in.step"
        step.write_text("ISO-10303-21;\nEND-ISO-10303-21;\n", encoding="ascii")
        with NxJob(target.stem) as job:
            out = job.run(exe, "journal", {"title": "Parça ğş"}, {"body.step": step}, **options)
            if out.ok:
                job.publish("part.prt", target)
        assert not job.folder.exists()
        assert list((tmp_path / "jobs").iterdir()) == []
        return out, job.log_folder

    return run


def test_a_finished_part_replaces_the_earlier_one(nx, tmp_path):
    target = tmp_path / "Parça ğş 部.prt"  # letters that run_journal's command line would change
    target.write_bytes(OLD)
    out, logs = nx("ok", target)
    assert (out.ok, out.code, out.message, logs) == (True, "", "", None)
    assert target.read_bytes().startswith(b"NEW PART")
    assert out.record["request"] == {"title": "Parça ğş"}
    assert out.record["ascii"]  # NX's Python would read the file in the ANSI code page
    assert {"body.step", "job.py", "request.json"} <= set(out.record["files"])
    assert out.record["env"]["UGII_TMP_DIR"].endswith("nx_tmp")
    assert out.record["env"]["PYTHONHOME"] is None  # a parent's Python is not NX's Python
    assert out.record["env"]["QT_PLUGIN_PATH"] is None


def test_the_result_file_decides_and_not_the_exit_code(nx, tmp_path):
    out, _ = nx("exit 1 all the same", tmp_path / "a.prt")
    assert out.ok
    assert out.exit_code == 1


@pytest.mark.parametrize(("mode", "code", "says"), [
    ("licence", "nx_licence", "all licences are in use"),
    ("bytes", "journal_not_found", "File open failed"),
    ("exception", "journal_error", "Journal execution results"),
    ("not saved", "nx_save_failed", "save: NX could not save the part (NX 640010)"),
    ("crash", "nx_crash", "0xc0000005"),
    ("nothing at all", "nx_no_result", "without a result (last step: starting NX)"),
])  # fmt: skip
def test_a_failure_is_named_and_leaves_the_earlier_part(nx, tmp_path, mode, code, says):
    target = tmp_path / "part.prt"
    target.write_bytes(OLD)
    out, logs = nx(mode, target)
    assert (out.ok, out.code) == (False, code)
    assert says in out.message
    assert target.read_bytes() == OLD
    assert {"job.py", "request.json", "stderr.txt"} <= {p.name for p in logs.iterdir()}


def _running(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True,
                         text=True, timeout=30, check=False).stdout  # fmt: skip
    return str(pid) in out.split()


@pytest.mark.parametrize("why", ["timeout", "cancelled"])
def test_a_stopped_job_leaves_no_process_and_says_where_it_was(nx, tmp_path, why):
    target, stages = tmp_path / "part.prt", []
    target.write_bytes(OLD)
    begin = time.monotonic()
    options = ({"timeout_s": 4.0} if why == "timeout" else
               {"cancelled": lambda: time.monotonic() - begin > 4.0})  # fmt: skip
    out, _ = nx("hang", target, on_stage=lambda s, _t: stages.append(s),
                stages={"import step": "reading the file"}, **options)  # fmt: skip
    assert out.code == why
    assert "last step: reading the file" in out.message
    assert stages == ["new part", "reading the file"]
    assert target.read_bytes() == OLD
    assert not any(_running(int(p)) for p in (tmp_path / "pids.txt").read_text().split())


@pytest.mark.parametrize("end", [KeyboardInterrupt, OSError(errno.EPIPE, "nobody listens")])
def test_nx_ends_with_whom_it_works_for(nx, tmp_path, end):
    """The user interrupts the export, or the program that reads its stages is gone."""

    def told(stage, _seconds):
        if stage == "import step":
            raise end

    with pytest.raises(type(end) if isinstance(end, OSError) else end):
        nx("hang", tmp_path / "part.prt", on_stage=told)
    assert list((tmp_path / "jobs").iterdir()) == []
    assert not any(_running(int(p)) for p in (tmp_path / "pids.txt").read_text().split())


def test_an_nx_that_windows_does_not_start_is_named(tmp_path, monkeypatch):
    monkeypatch.setattr(nx_batch.tempfile, "tempdir", str(tmp_path))
    exe = tmp_path / "run_journal.exe"
    exe.write_bytes(b"not a program")
    with NxJob("part") as job, pytest.raises(NxJobError, match="cannot start") as err:
        job.run(exe, "journal", {}, timeout_s=10.0)
    assert err.value.code == "nx_start"


def test_only_the_newest_logs_are_kept(nx, tmp_path, monkeypatch):
    monkeypatch.setattr(nx_batch, "KEPT_LOGS", 2)
    root = tmp_path / "local" / "ReShape" / "logs" / "nx"
    for k in range(3):
        (root / f"20260101_00000{k}_1_x").mkdir(parents=True)
    _, logs = nx("exception", tmp_path / "a.prt")
    assert sorted(p.name for p in root.iterdir()) == ["20260101_000002_1_x", logs.name]


@pytest.mark.parametrize(("name", "code"), [
    ("a`b.prt", "target_name"), ("con.prt", "target_name"), ("a.prt.prt", "target_name"),
    ("a?b.prt", "target_name"), ("bracket <v2>.prt", "target_name"), ("a\tb.prt", "target_name"),
    ("ab:c.prt", "target_name"), ("y" * 260 + ".prt", "target_path_too_long"),
])  # fmt: skip
def test_names_nx_or_windows_refuses_are_refused_before_nx_starts(tmp_path, name, code):
    with pytest.raises(NxJobError) as err:
        check_target(f"{tmp_path}{os.sep}{name}")
    assert err.value.code == code
    assert list(tmp_path.iterdir()) == []


def test_a_part_with_the_longest_path_is_written(tmp_path):
    new = tmp_path / "new.prt"
    new.write_bytes(b"NEW")
    room = nx_batch.LONGEST_PATH - len(str(tmp_path)) - 1
    long = "y" * (room - 4)
    short = "d" * (room - 11) + "/yyyyyy"
    for name in (long, short):
        target = check_target(tmp_path / name)
        assert len(str(target)) == nx_batch.LONGEST_PATH
        assert replace_file(new, target) == target
        assert target.read_bytes() == b"NEW"


def test_a_folder_that_windows_does_not_make_is_said_to_be_too_long(tmp_path):
    folder = tmp_path / ("d" * (nx_batch.LONGEST_FOLDER + 1 - len(str(tmp_path)) - 1))
    with pytest.raises(NxJobError) as err:
        check_target(folder / "a.prt")
    assert err.value.code == "target_path_too_long"
    assert "folder" in str(err.value)


def test_the_target_is_checked_and_completed(tmp_path):
    assert check_target(tmp_path / "new" / "part").name == "part.prt"
    assert list((tmp_path / "new").iterdir()) == []  # the probe is gone
    old = tmp_path / "old.prt"
    old.write_bytes(OLD)
    assert check_target(old) == old
    os.chmod(old, stat.S_IREAD)
    try:
        with pytest.raises(NxJobError) as err:
            check_target(old)
    finally:
        os.chmod(old, stat.S_IWRITE | stat.S_IREAD)
    assert err.value.code == "target_read_only"
    assert err.value.hint
    (tmp_path / "folder.prt").mkdir()
    with pytest.raises(NxJobError):
        check_target(tmp_path / "folder.prt")


def test_a_cut_step_file_is_refused(tmp_path):
    step = tmp_path / "a.step"
    with pytest.raises(NxJobError, match="cannot read"):
        check_step(step)
    step.write_text("ISO-10303-21;\nHEADER;\nENDSEC;\nDATA;\n#1=CARTESIAN_POINT('',(0.,0.,0.));\n")
    with pytest.raises(NxJobError, match="not a complete STEP file"):
        check_step(step)


def test_a_part_that_is_in_use_stays_and_the_new_one_is_saved_beside_it(tmp_path, monkeypatch):
    """Another program holds the target while NX works: only seen when the part is published."""
    monkeypatch.setattr(nx_batch.time, "sleep", lambda _s: None)
    new, target = tmp_path / "new.prt", tmp_path / "part.prt"
    new.write_bytes(b"NEW")
    target.write_bytes(OLD)
    with open(target, "rb"):  # Windows: no delete sharing
        assert replace_file(new, target) == tmp_path / "part_new1.prt"
        assert replace_file(new, target) == tmp_path / "part_new2.prt"
    assert target.read_bytes() == OLD
    assert (tmp_path / "part_new1.prt").read_bytes() == b"NEW"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "new.prt", "part.prt", "part_new1.prt", "part_new2.prt"]  # fmt: skip


def test_a_full_drive_at_the_target_leaves_the_earlier_part(tmp_path, monkeypatch):
    def full(_fd):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(nx_batch.os, "fsync", full)
    new, target = tmp_path / "new.prt", tmp_path / "part.prt"
    new.write_bytes(b"NEW")
    target.write_bytes(OLD)
    with pytest.raises(NxJobError, match="No space left") as err:
        replace_file(new, target)
    assert (err.value.code, err.value.hint) == ("disk_full", nx_batch.HINTS["disk_full"])
    assert target.read_bytes() == OLD
    assert sorted(p.name for p in tmp_path.iterdir()) == ["new.prt", "part.prt"]
