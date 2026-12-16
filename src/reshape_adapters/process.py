"""Running a CAD system's batch executable with a hard timeout that ends its whole process tree.

``subprocess.run(timeout=...)`` terminates only the direct child: ``run_journal.exe`` or
``CNEXT.exe`` start further NX/CATIA processes that would be left running. ``run_tree`` starts
the command with ``Popen``; on timeout it kills the tree (``taskkill /T /F /PID`` on Windows,
the process group elsewhere), waits for the pipes to close and raises ``TimeoutExpired``.
"""

from __future__ import annotations

import os
import signal
import subprocess
from collections.abc import Sequence

KILL_TIMEOUT_S = 30.0


def kill_tree(pid: int) -> None:
    """Kill process ``pid`` and all its descendants (best effort, bounded in time)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True,
                       timeout=KILL_TIMEOUT_S, check=False)  # fmt: skip
    else:  # pragma: no cover - the adapters run on Windows
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except ProcessLookupError, PermissionError:
            pass


def run_tree(cmd: Sequence[str], timeout_s: float) -> subprocess.CompletedProcess[str]:
    """Run ``cmd`` (stdin closed, output captured as text); on timeout kill its process tree
    and raise ``subprocess.TimeoutExpired``."""
    extra = {} if os.name == "nt" else {"start_new_session": True}
    p = subprocess.Popen(list(cmd), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, text=True, **extra)  # fmt: skip
    try:
        out, err = p.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            kill_tree(p.pid)
        except subprocess.TimeoutExpired:
            pass
        try:
            p.communicate(timeout=KILL_TIMEOUT_S)
        except subprocess.TimeoutExpired:  # a descendant still holds the pipes
            p.kill()
            for pipe in (p.stdout, p.stderr):
                if pipe is not None:
                    pipe.close()
            try:
                p.wait(timeout=KILL_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                pass
        raise subprocess.TimeoutExpired(list(cmd), timeout_s) from None
    return subprocess.CompletedProcess(list(cmd), p.returncode, out, err)


__all__ = ["kill_tree", "run_tree"]
