"""Shared helpers for the runtime probe: paths, memory, timing, STEP discovery."""

from __future__ import annotations

import json
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
for _p in (ROOT / "benchmarks", ROOT / "research" / "prototypes"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rsbench.metrics.perf import measure, process_memory  # noqa: E402

SUBSETS = ROOT / "data" / "benchmarks" / "subsets"
OUT = ROOT / "data" / "benchmarks" / "experiments" / "runtime_probe"
MB = 1024 * 1024

__all__ = [
    "MB",
    "OUT",
    "ROOT",
    "SUBSETS",
    "largest",
    "median_time",
    "measure",
    "process_memory",
    "ws_mb",
    "save",
]


def ws_mb() -> float:
    """Current working set of this process in MB."""
    return process_memory()["current"] / MB


def largest(sub: str, pattern: str, n: int) -> list[Path]:
    files = sorted((SUBSETS / sub).glob(pattern), key=lambda p: p.stat().st_size, reverse=True)
    return files[:n]


def median_time(func: Callable[[], Any], repeats: int = 3) -> tuple[float, list[float]]:
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        func()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), ts


def save(name: str, data: dict) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    return path


# ---- external (out-of-process) working-set sampler -------------------------------------
# A Python sampler thread inside the measured process cannot sample while OCC holds the GIL
# (measured in p2_gil.py), so peak working set of OCC-heavy stages is sampled from the parent.


def run_staged(cmd: list[str], interval_s: float = 0.005) -> dict:
    """Run a child that prints ``STAGE <name>`` / ``RESULT <json>`` / ``END`` lines.

    Returns ``{"stages": {name: {"t_s", "peak_ws_mb", "end_ws_mb"}}, "result": ..., "base_ws_mb"}``
    with the child's working set sampled from this process every ``interval_s``.
    """
    import ctypes
    import subprocess
    import threading
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1)
    h = k32.OpenProcess(0x0400 | 0x0010, False, proc.pid)  # QUERY_INFORMATION | VM_READ
    samples: list[tuple[float, float]] = []
    stop = threading.Event()

    def sample() -> None:
        c = PMC()
        c.cb = ctypes.sizeof(c)
        while not stop.is_set():
            if psapi.GetProcessMemoryInfo(h, ctypes.byref(c), c.cb):
                samples.append((time.perf_counter(), c.WorkingSetSize / MB))
            time.sleep(interval_s)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    marks: list[tuple[str, float]] = []
    result = None
    assert proc.stdout is not None
    for line in proc.stdout:
        now = time.perf_counter()
        line = line.strip()
        if line.startswith("STAGE "):
            marks.append((line[6:], now))
        elif line.startswith("RESULT "):
            result = json.loads(line[7:])
        elif line == "END":
            marks.append(("__end__", now))
    proc.wait()
    stop.set()
    th.join()
    k32.CloseHandle(h)
    stages: dict[str, dict] = {}
    for (name, t0), (_, t1) in zip(marks, marks[1:], strict=False):
        win = [w for t, w in samples if t0 <= t <= t1]
        if win:
            stages[name] = {"t_s": t1 - t0, "peak_ws_mb": max(win), "end_ws_mb": win[-1]}
    return {"stages": stages, "result": result, "exitcode": proc.returncode}
