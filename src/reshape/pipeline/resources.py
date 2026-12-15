"""Stage timing and process memory (promoted from ``benchmarks/rsbench/metrics/perf.py``).

Changes: no sampler thread (a thread cannot run while an OpenCascade call holds the GIL, 10
section 1), so memory is read at stage boundaries; the working set after a stage and the
lifetime peak working set of the process are recorded per stage. ``peak`` is a lifetime
maximum of the whole process (in-process runs include the caller); the worker runner of VS4
makes it a per-job figure. Windows ``GetProcessMemoryInfo`` through ``ctypes`` (psutil is not
a dependency); ``/proc`` elsewhere.
"""

from __future__ import annotations

import ctypes
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass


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
        kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi  # type: ignore[attr-defined]
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_Counters),
            ctypes.c_ulong,
        ]
        counters = _Counters()
        counters.cb = ctypes.sizeof(counters)
        if psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            return {
                "current": int(counters.WorkingSetSize),
                "peak": int(counters.PeakWorkingSetSize),
            }
        return {"current": 0, "peak": 0}
    try:
        with open("/proc/self/status", encoding="ascii") as fh:
            vals = dict(line.split(":", 1) for line in fh if ":" in line)
        return {
            "current": int(vals["VmRSS"].split()[0]) * 1024,
            "peak": int(vals["VmHWM"].split()[0]) * 1024,
        }
    except OSError, KeyError, ValueError:
        return {"current": 0, "peak": 0}


@dataclass(slots=True)
class StageRecord:
    """Timing and memory of one stage; ``status`` is ok, failed, cancelled or not_available."""

    name: str
    status: str = "ok"
    seconds: float = 0.0
    working_set_bytes: int = 0
    peak_working_set_bytes: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "status": self.status,
            "seconds": round(self.seconds, 6),
            "working_set_bytes": self.working_set_bytes,
            "peak_working_set_bytes": self.peak_working_set_bytes,
        }


class StageRecorder:
    """Collects ``StageRecord``s in execution order."""

    def __init__(self) -> None:
        self.records: list[StageRecord] = []

    @contextmanager
    def stage(self, name: str) -> Iterator[StageRecord]:
        """Time a stage; an exception marks it ``failed`` (``cancelled`` for ``Cancelled``)
        and propagates."""
        record = StageRecord(name)
        self.records.append(record)
        t0 = time.perf_counter()
        try:
            yield record
        except BaseException as exc:
            record.status = "cancelled" if type(exc).__name__ == "Cancelled" else "failed"
            raise
        finally:
            record.seconds = time.perf_counter() - t0
            mem = process_memory()
            record.working_set_bytes = mem["current"]
            record.peak_working_set_bytes = mem["peak"]

    def mark(self, name: str, status: str) -> StageRecord:
        """Record a stage that did not run (``not_available``)."""
        record = StageRecord(name, status)
        self.records.append(record)
        return record

    @property
    def peak_working_set_bytes(self) -> int:
        return max([process_memory()["peak"], *[r.peak_working_set_bytes for r in self.records]])
