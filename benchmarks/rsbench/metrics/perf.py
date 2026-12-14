"""Runtime and peak-memory measurement.

- runtime: ``time.perf_counter``;
- ``tracemalloc_peak_bytes``: peak of Python (and NumPy) allocations during the call;
  OpenCascade native allocations are NOT visible here;
- ``peak_working_set_bytes``: highest process working set seen by a 5 ms sampler thread
  during the call (Windows ``GetProcessMemoryInfo`` through ``ctypes``; on other systems
  the current RSS from ``/proc`` when available). This is the only figure that includes
  OCC native memory, but it includes everything else in the process too, so compare
  it with ``working_set_before_bytes``. ``process_peak_working_set_bytes`` is the
  Windows lifetime peak of the process (monotone).
"""

from __future__ import annotations

import ctypes
import os
import threading
import time
import tracemalloc
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any


class _Counters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def process_memory() -> dict[str, int]:
    """Current and lifetime-peak working set of this process in bytes (0 if unavailable)."""
    if os.name == "nt":
        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_Counters),
            ctypes.c_ulong,
        ]
        c = _Counters()
        c.cb = ctypes.sizeof(c)
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return {"current": int(c.WorkingSetSize), "peak": int(c.PeakWorkingSetSize)}
        return {"current": 0, "peak": 0}
    try:
        with open("/proc/self/status", encoding="ascii") as fh:
            vals = {k: v for k, v in (ln.split(":", 1) for ln in fh if ":" in ln)}
        cur = int(vals["VmRSS"].split()[0]) * 1024
        peak = int(vals["VmHWM"].split()[0]) * 1024
        return {"current": cur, "peak": peak}
    except OSError, KeyError, ValueError:
        return {"current": 0, "peak": 0}


@dataclass
class PerfRecord:
    runtime_s: float
    tracemalloc_peak_bytes: int
    peak_working_set_bytes: int
    working_set_before_bytes: int
    process_peak_working_set_bytes: int
    notes: str = "tracemalloc excludes OCC native memory; working set includes all process memory"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def measure(
    func: Callable[..., Any],
    *args: Any,
    interval_s: float = 0.005,
    trace_python: bool = True,
    **kwargs: Any,
):
    """Run ``func`` and return ``(result, PerfRecord)``.

    ``trace_python=False`` skips tracemalloc (``tracemalloc_peak_bytes = -1``): tracing
    slows code that creates millions of small Python objects by an order of magnitude
    and inflates its memory (observed in E9), so time such code without it.
    """
    stop = threading.Event()
    peak = [process_memory()["current"]]

    def sampler() -> None:
        while not stop.wait(interval_s):
            peak[0] = max(peak[0], process_memory()["current"])

    before = process_memory()["current"]
    was_tracing = tracemalloc.is_tracing()
    if trace_python:
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    t0 = time.perf_counter()
    try:
        result = func(*args, **kwargs)
    finally:
        dt = time.perf_counter() - t0
        stop.set()
        th.join()
        tm_peak = -1
        if trace_python:
            _, tm_peak = tracemalloc.get_traced_memory()
            if not was_tracing:
                tracemalloc.stop()
    after = process_memory()
    peak[0] = max(peak[0], after["current"])
    return result, PerfRecord(
        runtime_s=dt,
        tracemalloc_peak_bytes=int(tm_peak),
        peak_working_set_bytes=int(peak[0]),
        working_set_before_bytes=int(before),
        process_peak_working_set_bytes=int(after["peak"]),
    )
