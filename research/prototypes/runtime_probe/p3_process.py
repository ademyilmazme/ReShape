"""Q3: process-based parallelism on Windows (spawn): start-up, shape transfer cost."""

from __future__ import annotations

import multiprocessing as mp
import os
import pickle
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime_probe.common import MB, largest, save  # noqa: E402


def timed(fn, repeats=3):
    ts, res = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        res = fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), res


# -------------------------------- transfer ------------------------------------------


def _w_roundtrip(conn):
    """Receive a BREP string, rebuild, compute volume, send it back."""
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.BRepTools import breptools
    from OCC.Core.GProp import GProp_GProps

    while True:
        msg = conn.recv()
        if msg is None:
            return
        t0 = time.perf_counter()
        shp = breptools.ReadFromString(msg)
        t_read = time.perf_counter() - t0
        g = GProp_GProps()
        brepgprop.VolumeProperties(shp, g)
        conn.send((t_read, g.Mass()))


def transfer_one(path: Path) -> dict:
    from OCC.Core.BinTools import bintools
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from OCC.Core.BRepTools import breptools
    from OCC.Core.GProp import GProp_GProps
    from OCC.Core.TopoDS import TopoDS_Shape
    from rsbench.occ_utils import face_map, read_step

    rec: dict = {"file": path.name, "step_bytes": path.stat().st_size}
    t_step, shp = timed(lambda: read_step(path))
    rec["step_read_s"] = t_step
    rec["faces"] = face_map(shp).Size()
    g = GProp_GProps()
    brepgprop.VolumeProperties(shp, g)
    vol = g.Mass()

    def check(s2) -> bool:
        g2 = GProp_GProps()
        brepgprop.VolumeProperties(s2, g2)
        return (
            abs(g2.Mass() - vol) <= 1e-9 * max(1.0, abs(vol))
            and face_map(s2).Size() == rec["faces"]
        )

    # pickling
    try:
        pickle.dumps(shp)
        rec["pickle"] = "works"
    except Exception as e:  # noqa: BLE001
        rec["pickle"] = f"{type(e).__name__}: {str(e)[:120]}"

    tmp = Path(tempfile.mkdtemp(prefix="rsprobe_"))
    try:
        # text BREP, string
        t_w, s = timed(lambda: breptools.WriteToString(shp))
        rec["brep_str_write_s"] = t_w
        rec["brep_str_bytes"] = len(s.encode("utf-8"))
        t_r, s2 = timed(lambda: breptools.ReadFromString(s))
        rec["brep_str_read_s"] = t_r
        rec["brep_str_roundtrip_ok"] = bool(check(s2))
        # text BREP, file
        f = str(tmp / "a.brep")
        rec["brep_file_write_s"], _ = timed(lambda: breptools.Write(shp, f))
        rec["brep_file_bytes"] = os.path.getsize(f)

        def rd():
            o = TopoDS_Shape()
            from OCC.Core.BRep import BRep_Builder

            breptools.Read(o, f, BRep_Builder())
            return o

        rec["brep_file_read_s"], o = timed(rd)
        rec["brep_file_roundtrip_ok"] = bool(check(o))
        # binary BinTools, file
        fb = str(tmp / "a.bin")
        rec["bin_file_write_s"], _ = timed(lambda: bintools.Write(shp, fb))
        rec["bin_file_bytes"] = os.path.getsize(fb)

        def rdb():
            o = TopoDS_Shape()
            bintools.Read(o, fb)
            return o

        rec["bin_file_read_s"], ob = timed(rdb)
        rec["bin_file_roundtrip_ok"] = bool(check(ob))
        # binary BinTools, in-memory str
        try:
            rec["bin_str_write_s"], bs = timed(lambda: bintools.Write(shp))
            rec["bin_str_type"] = type(bs).__name__
            rec["bin_str_len"] = len(bs)

            def rdbs():
                o = TopoDS_Shape()
                bintools.Read(o, bs)
                return o

            rec["bin_str_read_s"], obs = timed(rdbs)
            rec["bin_str_roundtrip_ok"] = bool(check(obs))
        except Exception as e:  # noqa: BLE001
            rec["bin_str_error"] = f"{type(e).__name__}: {str(e)[:150]}"
        # with triangulation (post-mesh) - transfer cost if meshes ride along
        BRepMesh_IncrementalMesh(shp, 0.05, False, 0.3, True)
        sm = breptools.WriteToString(shp)
        rec["brep_str_with_mesh_bytes"] = len(sm.encode("utf-8"))
        rec["bin_file_with_mesh_bytes"] = (
            bintools.Write(shp, fb, True, False, 4) or 1
        ) and os.path.getsize(fb)
        # relative cost of re-reading STEP in the worker vs transferring the BREP string
        rec["step_read_s_again"], _ = timed(lambda: read_step(path), 1)
    finally:
        for p in tmp.glob("*"):
            p.unlink()
        tmp.rmdir()
    return rec


def pipe_e2e(path: Path) -> dict:
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCC.Core.BRepTools import breptools
    from rsbench.occ_utils import read_step

    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    p = ctx.Process(target=_w_roundtrip, args=(child,))
    p.start()
    parent.send(breptools.WriteToString(BRepPrimAPI_MakeBox(1, 1, 1).Shape()))
    parent.recv()  # warm
    shp = read_step(path)
    s = breptools.WriteToString(shp)
    runs = []
    for _ in range(3):
        t0 = time.perf_counter()
        parent.send(s)
        t_read_in_worker, mass = parent.recv()
        runs.append({"total_s": time.perf_counter() - t0, "worker_read_s": t_read_in_worker})
    parent.send(None)
    p.join()
    return {
        "file": path.name,
        "string_MB": len(s) / MB,
        "median_total_s": statistics.median(r["total_s"] for r in runs),
        "median_worker_read_s": statistics.median(r["worker_read_s"] for r in runs),
        "runs": runs,
    }


def main() -> None:
    out: dict = {"cpu_count": os.cpu_count()}
    files = (
        largest("simjeb", "step/*.stp", 2)
        + largest("abc", "step/*.step", 2)
        + largest("fusion_seg", "step/*.stp", 1)
        + largest("fusion_recon", "step/*.step", 1)
    )
    files += [p for sub in ("fusion_recon",) for p in largest(sub, "step/*.stp", 1)]
    seen, uniq = set(), []
    for f in files:
        if f not in seen:
            seen.add(f)
            uniq.append(f)
    out["transfer"] = []
    for f in uniq:
        r = transfer_one(f)
        out["transfer"].append(r)
        print(r, flush=True)
    out["pipe_e2e"] = [pipe_e2e(f) for f in uniq[:1] + uniq[2:3]]
    print(out["pipe_e2e"], flush=True)
    print("saved", save("p3_process", out))


if __name__ == "__main__":
    main()
