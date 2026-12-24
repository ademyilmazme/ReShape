# ruff: noqa: E501
"""Qt-free helpers that run outside the GUI process or thread: the API worker (the target of a
spawned process: deviation field, mesh segmentation) and the NX export subprocess. Nothing here
imports PySide6, so a spawned worker starts fast."""

from __future__ import annotations

import glob
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

# -- deviation field ------------------------------------------------------------------------------


API_FUNCTIONS = ("deviation_field", "mesh_segmentation", "cad_topology", "edit_cad",
                 "check_cad", "retopo.start", "retopo.fit", "retopo.build",
                 "retopo.export_step")  # what a worker process may run (dotted: a module's)


def api_main(conn: Any, name: str, params: dict[str, Any]) -> None:
    """Process target: call ``reshape.api.<name>(**params)`` (one of ``API_FUNCTIONS``) and send
    the result (or the error text) through ``conn``; always closes it."""
    try:
        if name not in API_FUNCTIONS:
            raise ValueError(f"not a worker function: {name}")
        import reshape.api as api

        fn: Any = api
        for part in name.split("."):
            fn = getattr(fn, part)
        result = fn(**params)
        conn.send(("ok", result))
    except BaseException as exc:  # noqa: BLE001 - reported to the supervisor, never lost
        try:
            conn.send(("error", f"{type(exc).__name__}: {exc}"))
        except OSError:
            pass
    finally:
        conn.close()


# -- NX export ------------------------------------------------------------------------------------
NX_ROOTS = (r"C:\Program Files\Siemens", r"C:\Program Files (x86)\Siemens")


def find_nx() -> Path | None:
    """``run_journal.exe`` of the newest NX installation (``UGII_BASE_DIR`` first), or ``None``.
    The same search as the ``reshape_adapters`` NX adapter, which the export runs."""
    base = os.environ.get("UGII_BASE_DIR")
    candidates = [Path(base) / "NXBIN" / "run_journal.exe"] if base else []
    for root in NX_ROOTS:
        candidates += [
            Path(p)
            for p in sorted(
                glob.glob(os.path.join(root, "NX*", "NXBIN", "run_journal.exe")), reverse=True
            )
        ]
    return next((c for c in candidates if c.is_file()), None)


def adapter_command() -> list[str]:
    """The adapter launcher: ``reshape-cli.exe adapters`` next to a frozen GUI executable, else
    ``python -m reshape_adapters``."""
    if getattr(sys, "frozen", False):
        return [str(Path(sys.executable).with_name("reshape-cli.exe")), "adapters"]
    return [sys.executable, "-m", "reshape_adapters"]


def adapter_env() -> dict[str, str] | None:
    """The environment of the adapter subprocess: from source, ``PYTHONPATH`` gets the folder
    holding ``reshape_adapters`` (however the GUI itself was started); frozen: unchanged."""
    if getattr(sys, "frozen", False):
        return None
    src = Path(__file__).resolve().parents[1]
    current = os.environ.get("PYTHONPATH", "")
    if not (src / "reshape_adapters").is_dir() or str(src) in current.split(os.pathsep):
        return None
    return {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in (str(src), current) if p)}


def kill_tree(proc: subprocess.Popen[str]) -> None:
    """Kill the process we started and its children (``taskkill /T /F`` on Windows)."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(  # noqa: S603
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],  # noqa: S607
                capture_output=True,
                timeout=20,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                check=False,
            )
        except OSError, subprocess.TimeoutExpired:
            pass
    if proc.poll() is None:
        proc.kill()


def run_command(
    command: list[str],
    timeout_s: float,
    is_cancelled: Callable[[], bool] = lambda: False,
    poll_s: float = 0.1,
    env: dict[str, str] | None = None,
    on_line: Callable[[str], None] = lambda line: None,
) -> tuple[int | None, str]:
    """Run ``command`` and return ``(exit code, output)``; ``(None, reason)`` if it was killed
    for the hard timeout or a cancel. ``on_line`` gets every line as it comes, on another thread.
    Only the process started here is ever killed."""
    proc = subprocess.Popen(  # noqa: S603 - a fixed argument list, no shell
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    lines: list[str] = []

    def read() -> None:
        for line in proc.stdout or ():
            lines.append(line)
            on_line(line.rstrip())

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    deadline, reason = time.monotonic() + timeout_s, ""
    while not reason:
        try:
            proc.wait(poll_s)
            break
        except subprocess.TimeoutExpired:
            pass
        if is_cancelled():
            reason = "cancelled"
        elif time.monotonic() > deadline:
            reason = f"timed out after {timeout_s:g} s"
    if reason:
        kill_tree(proc)
    reader.join(5)  # longer only if a process it left behind holds the pipe
    out = "".join(lines)
    return (None, f"{reason}: {out}".strip()) if reason else (proc.returncode, out)
