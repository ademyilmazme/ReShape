"""Stage timing and process memory (promoted from ``benchmarks/rsbench/metrics/perf.py``).

Changes: no sampler thread (a thread cannot run while an OpenCascade call holds the GIL, 10
section 1), so memory is read at stage boundaries; the working set after a stage and the
lifetime peak working set of the process are recorded per stage. ``peak`` is a lifetime
maximum of the whole process (in-process runs include the caller); in a worker process it
is a per-job figure, and ``process_memory(pid)`` lets the supervisor sample a child. Windows
``GetProcessMemoryInfo`` through ``ctypes`` (psutil is not a dependency); ``/proc`` elsewhere.
"""

from __future__ import annotations

import ctypes
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

_QUERY_LIMITED, _VM_READ = 0x1000, 0x0010  # PROCESS_QUERY_LIMITED_INFORMATION, VM_READ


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


def process_memory(pid: int | None = None) -> dict[str, int]:
    """Current and lifetime-peak working set in bytes of this process, or of ``pid`` (the
    worker supervisor samples the child: the child holds the GIL during OpenCascade calls and
    cannot sample itself). ``{"current": 0, "peak": 0}`` if unavailable."""
    if os.name == "nt":
        kernel32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi  # type: ignore[attr-defined]
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(_Counters),
            ctypes.c_ulong,
        ]
        handle = (
            kernel32.GetCurrentProcess()
            if pid is None
            else kernel32.OpenProcess(_QUERY_LIMITED | _VM_READ, 0, pid)
        )
        if not handle:
            return {"current": 0, "peak": 0}
        try:
            counters = _Counters()
            counters.cb = ctypes.sizeof(counters)
            if psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return {
                    "current": int(counters.WorkingSetSize),
                    "peak": int(counters.PeakWorkingSetSize),
                }
            return {"current": 0, "peak": 0}
        finally:
            if pid is not None:
                kernel32.CloseHandle(handle)
    try:
        with open(f"/proc/{'self' if pid is None else pid}/status", encoding="ascii") as fh:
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
