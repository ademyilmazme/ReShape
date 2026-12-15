"""Q3a: spawn worker start-up cost, measured from a light main module."""

from __future__ import annotations

import json
import multiprocessing as mp
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from runtime_probe import p3_workers as W  # noqa: E402


def startup(target, repeats=5):
    ctx = mp.get_context("spawn")
    ts = []
    for _ in range(repeats):
        parent, child = ctx.Pipe(duplex=False)
        t0 = time.perf_counter()
        p = ctx.Process(target=target, args=(child,))
        p.start()
        parent.recv()
        ts.append(time.perf_counter() - t0)
        p.join()
    return {"median_s": statistics.median(ts), "runs": ts}


def echo_latency(n=200):
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    p = ctx.Process(target=W.echo, args=(child,))
    p.start()
    parent.recv()
    ts = []
    for i in range(n):
        t0 = time.perf_counter()
        parent.send(i)
        parent.recv()
        ts.append(time.perf_counter() - t0)
    parent.send(None)
    p.join()
    return {"median_s": statistics.median(ts), "p95_s": sorted(ts)[int(0.95 * n)]}


if __name__ == "__main__":
    from runtime_probe.common import save

    out = {
        "spawn_bare_interpreter": startup(W.bare),
        "spawn_plus_numpy": startup(W.numpy_only),
        "spawn_plus_OCC_modules": startup(W.occ),
        "spawn_plus_OCC_numpy_scipy_trimesh": startup(W.occ_plus_stack),
        "spawn_plus_OCC_and_first_mesh_boolean": startup(W.occ_first_ops),
        "warm_worker_pipe_roundtrip_latency": echo_latency(),
    }
    print(json.dumps(out, indent=1))
    print("saved", save("p3_startup", out))
