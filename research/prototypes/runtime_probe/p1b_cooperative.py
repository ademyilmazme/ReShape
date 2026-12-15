"""Q1 supplement: granularity of cooperative cancellation (face-by-face meshing)."""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime_probe.common import largest, save  # noqa: E402


def main() -> None:
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from OCC.Core.BRepTools import breptools
    from rsbench.occ_utils import face_map, read_step

    out: dict = {}
    for label, path in (
        ("abc_00007380", largest("abc", "step/*.step", 1)[0]),
        ("simjeb_630", largest("simjeb", "step/*.stp", 1)[0]),
    ):
        defl = 0.01
        shp = read_step(path)
        whole = []
        for _ in range(3):
            breptools.Clean(shp)
            t0 = time.perf_counter()
            BRepMesh_IncrementalMesh(shp, defl, False, 0.3, False)
            whole.append(time.perf_counter() - t0)
        fm = face_map(shp)
        faces = [fm.FindKey(i) for i in range(1, fm.Size() + 1)]
        per_face_total = []
        worst = []
        for _ in range(3):
            breptools.Clean(shp)
            lat = []
            t0 = time.perf_counter()
            for f in faces:
                t1 = time.perf_counter()
                BRepMesh_IncrementalMesh(f, defl, False, 0.3, False)
                lat.append(time.perf_counter() - t1)
            per_face_total.append(time.perf_counter() - t0)
            worst.append(max(lat))
        out[label] = {
            "faces": len(faces),
            "deflection": defl,
            "whole_shape_median_s": statistics.median(whole),
            "face_by_face_median_s": statistics.median(per_face_total),
            "face_by_face_overhead_ratio": statistics.median(per_face_total)
            / statistics.median(whole),
            "max_single_face_call_s_median": statistics.median(worst),
            "note": "cancellation latency of a check between faces = longest single call",
        }
        print(label, out[label], flush=True)
    print("saved", save("p1b_cooperative", out))


if __name__ == "__main__":
    main()
