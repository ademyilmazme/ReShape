"""Q2: GIL behaviour of long OCC calls, thread scaling, internal OCC parallelism, NumPy/SciPy."""

from __future__ import annotations

import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime_probe.common import largest, save  # noqa: E402


class Heartbeat:
    """Thread that sleeps 1 ms in a loop; counts iterations and records the largest gap."""

    def __init__(self) -> None:
        self.n = 0
        self.max_gap = 0.0
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        last = time.perf_counter()
        while not self._stop.is_set():
            time.sleep(0.001)
            now = time.perf_counter()
            self.max_gap = max(self.max_gap, now - last)
            last = now
            self.n += 1

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join()


def with_heartbeat(fn) -> dict:
    with Heartbeat() as hb:
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
    return {
        "wall_s": dt,
        "heartbeats": hb.n,
        "heartbeats_per_s": hb.n / dt,
        "max_gap_s": hb.max_gap,
    }


def idle_rate(seconds: float = 1.0) -> float:
    return with_heartbeat(lambda: time.sleep(seconds))["heartbeats_per_s"]


# ---- workloads (each returns a zero-arg callable that prepares inputs outside timing) -----


def make_mesh_job(defl=0.002, parallel=False):
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh

    from runtime_probe.models import sphere

    shp = sphere(50.0)

    def job():
        BRepMesh_IncrementalMesh(shp, defl, False, 0.05, parallel)

    return job


def make_boolean_job(parallel=False, n=14):
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeSphere
    from OCC.Core.gp import gp_Pnt
    from OCC.Core.TopTools import TopTools_ListOfShape

    base = BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), 10).Shape()
    tools = [
        BRepPrimAPI_MakeSphere(gp_Pnt(i * 7.0, (i % 3) * 2.0, 0), 10).Shape() for i in range(1, n)
    ]

    def job():
        shp = base
        for t in tools:
            f = BRepAlgoAPI_Fuse()
            a, b = TopTools_ListOfShape(), TopTools_ListOfShape()
            a.Append(shp)
            b.Append(t)
            f.SetArguments(a)
            f.SetTools(b)
            f.SetRunParallel(parallel)
            f.Build()
            shp = f.Shape()

    return job


def make_check_job():
    from OCC.Core.BRepCheck import BRepCheck_Analyzer
    from rsbench.occ_utils import read_step

    p = largest("simjeb", "step/*.stp", 1)[0]
    shp = read_step(p)

    def job():
        for _ in range(3):
            BRepCheck_Analyzer(shp).IsValid()

    return job


def make_step_job():
    from rsbench.occ_utils import read_step

    p = largest("abc", "step/*.step", 1)[0]

    def job():
        read_step(p)

    return job


def make_numpy_jobs():
    import numpy as np
    from scipy.spatial import cKDTree

    rng = np.random.default_rng(0)
    a = rng.random((3000, 3000))
    pts = rng.random((1_500_000, 3))
    q = rng.random((600_000, 3))
    big = rng.random(8_000_000)
    tree = cKDTree(pts)
    jobs = {
        "numpy_matmul_3000": lambda: a @ a,
        "numpy_sort_8M": lambda: np.sort(big),
        "numpy_unique_rows_1.5M": lambda: np.unique(np.round(pts, 3), axis=0),
        "cKDTree_build_1.5M": lambda: cKDTree(pts),
        "cKDTree_query_workers1": lambda: tree.query(q, workers=1),
        "cKDTree_query_workers4": lambda: tree.query(q, workers=4),
    }
    return jobs


def two_thread_speedup(make_job, repeats=3) -> dict:
    """Independent job instances: sequential 2x vs two threads."""
    seq, par = [], []
    for _ in range(repeats):
        j1, j2 = make_job(), make_job()
        t0 = time.perf_counter()
        j1()
        j2()
        seq.append(time.perf_counter() - t0)
        j1, j2 = make_job(), make_job()
        th = [threading.Thread(target=j) for j in (j1, j2)]
        t0 = time.perf_counter()
        for t in th:
            t.start()
        for t in th:
            t.join()
        par.append(time.perf_counter() - t0)
    s, p = statistics.median(seq), statistics.median(par)
    return {
        "sequential_2x_s": s,
        "two_threads_s": p,
        "speedup": s / p,
        "seq_runs": seq,
        "par_runs": par,
    }


def med(make_job, repeats=3):
    """Median wall time of a fresh job instance per repeat (meshing a meshed shape is a no-op)."""
    ts = []
    for _ in range(repeats):
        fn = make_job()
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), ts


def main() -> None:
    import os

    from OCC.Core.OSD import OSD_Parallel

    out: dict = {
        "cpu_count": os.cpu_count(),
        "OSD_NbLogicalProcessors": OSD_Parallel.NbLogicalProcessors(),
        "OSD_ToUseOcctThreads": OSD_Parallel.ToUseOcctThreads(),
    }
    idle = idle_rate()
    out["idle_heartbeats_per_s"] = idle

    # 1. heartbeat during OCC and numpy calls
    hb: dict = {}
    jobs = {
        "BRepMesh_sphere_defl0.002": make_mesh_job(),
        "Boolean_fuse_chain_40_spheres": make_boolean_job(n=40),
        "BRepCheck_Analyzer_x3_simjeb_largest": make_check_job(),
        "STEPControl_Reader_abc_largest": make_step_job(),
    }
    jobs.update(make_numpy_jobs())
    for name, fn in jobs.items():
        r = with_heartbeat(fn)
        r["heartbeat_fraction_of_idle"] = r["heartbeats_per_s"] / idle
        hb[name] = r
        print(name, {k: round(v, 3) for k, v in r.items()}, flush=True)
    out["heartbeat"] = hb

    # 2. two threads vs sequential
    ts: dict = {}
    for name, mk in {
        "BRepMesh_sphere": lambda: make_mesh_job(0.003),
        "Boolean_fuse_chain": lambda: make_boolean_job(n=25),
    }.items():
        ts[name] = two_thread_speedup(mk)
        print(name, ts[name], flush=True)
    import numpy as np

    rng = np.random.default_rng(1)
    am = rng.random((2500, 2500))
    ts["numpy_matmul_2500"] = two_thread_speedup(lambda: lambda: am @ am)
    big = rng.random(6_000_000)
    ts["numpy_sort_6M"] = two_thread_speedup(lambda: lambda: np.sort(big))
    out["two_threads"] = ts

    # 3. OCC internal parallelism
    par: dict = {}
    for p in (False, True):
        t, runs = med(lambda p=p: make_mesh_job(0.003, parallel=p))
        par[f"BRepMesh_InParallel={p}"] = {"median_s": t, "runs": runs}
    for p in (False, True):
        t, runs = med(lambda p=p: make_boolean_job(parallel=p, n=40))
        par[f"BOPAlgo_SetRunParallel={p}"] = {"median_s": t, "runs": runs}
    out["occ_internal_parallel"] = par
    for k, v in par.items():
        print(k, v, flush=True)
    # heartbeat during parallel mesh: does the GIL stay held while OCC threads work?
    r = with_heartbeat(make_mesh_job(0.003, parallel=True))
    r["heartbeat_fraction_of_idle"] = r["heartbeats_per_s"] / idle
    out["heartbeat_BRepMesh_InParallel_true"] = r
    print(r)
    print("saved", save("p2_gil", out))


if __name__ == "__main__":
    main()
