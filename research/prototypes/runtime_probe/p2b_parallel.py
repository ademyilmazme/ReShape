"""Q2 supplement: BRepMesh InParallel on a many-face model; pickling of TopoDS_Shape."""

from __future__ import annotations

import pickle
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime_probe.common import largest, save  # noqa: E402
from runtime_probe.p2_gil import with_heartbeat  # noqa: E402


def mesh_job(path, defl, parallel):
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from rsbench.occ_utils import read_step

    shp = read_step(path)

    def job():
        BRepMesh_IncrementalMesh(shp, defl, False, 0.3, parallel)

    return job


def main() -> None:
    out: dict = {}
    for label, path in (
        ("simjeb_630 (176 faces)", largest("simjeb", "step/*.stp", 1)[0]),
        ("abc_00007380 (2318 faces)", largest("abc", "step/*.step", 1)[0]),
    ):
        defl = 0.01
        res = {}
        for par in (False, True, False, True):
            ts = []
            for _ in range(3):
                j = mesh_job(path, defl, par)
                t0 = time.perf_counter()
                j()
                ts.append(time.perf_counter() - t0)
            res.setdefault(f"InParallel={par}", []).extend(ts)
        out[label] = {
            "deflection": defl,
            **{k: {"median_s": statistics.median(v), "runs": v} for k, v in res.items()},
        }
        out[label]["speedup"] = (
            out[label]["InParallel=False"]["median_s"] / out[label]["InParallel=True"]["median_s"]
        )
        hb = with_heartbeat(mesh_job(path, defl, True))
        out[label]["heartbeats_during_parallel_mesh"] = hb
        print(label, out[label], flush=True)

    # pickle of a TopoDS_Shape
    from OCC.Core.BRepTools import breptools
    from rsbench.occ_utils import read_step

    p = largest("simjeb", "step/*.stp", 1)[0]
    shp = read_step(p)
    t0 = time.perf_counter()
    blob = pickle.dumps(shp)
    t_d = time.perf_counter() - t0
    t0 = time.perf_counter()
    back = pickle.loads(blob)  # noqa: S301
    t_l = time.perf_counter() - t0
    out["pickle_TopoDS_Shape"] = {
        "file": p.name,
        "dumps_s": t_d,
        "loads_s": t_l,
        "bytes": len(blob),
        "brep_string_bytes": len(breptools.WriteToString(shp).encode()),
        "roundtrip_type": type(back).__name__,
        "same_shape_type": int(back.ShapeType()) == int(shp.ShapeType()),
    }
    print(out["pickle_TopoDS_Shape"])
    print("saved", save("p2b_parallel", out))


if __name__ == "__main__":
    main()
