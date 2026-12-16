"""``run_tree``: a CAD batch command that overruns its timeout is ended with all descendants."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import pytest

from reshape_adapters.process import run_tree

PARENT = """
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
with open(sys.argv[1], "w") as f:
    f.write(str(child.pid))
time.sleep(60)
"""


def _alive(pid: int) -> bool:
    if os.name == "nt":
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        ).stdout
        return str(pid) in out.split()
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_finished_command_returns_its_output():
    p = run_tree([sys.executable, "-c", "print('ok')"], 60)
    assert p.returncode == 0
    assert p.stdout.strip() == "ok"


def test_timeout_kills_the_whole_process_tree(tmp_path):
    script, pid_file = tmp_path / "parent.py", tmp_path / "child.pid"
    script.write_text(PARENT, encoding="utf-8")
    t0 = time.perf_counter()
    with pytest.raises(subprocess.TimeoutExpired):
        run_tree([sys.executable, str(script), str(pid_file)], 5)
    assert time.perf_counter() - t0 < 45  # not the 60 s the tree would sleep
    child = int(pid_file.read_text())
    deadline = time.perf_counter() + 10
    while _alive(child) and time.perf_counter() < deadline:
        time.sleep(0.2)
    assert not _alive(child), "the grandchild survived the timeout"
