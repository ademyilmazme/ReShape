"""Q4 supplement: long leak loop on a mid-size STEP, and memory per face on a synthetic compound."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime_probe.common import largest, run_staged, save  # noqa: E402
from runtime_probe.p4_memory import CHILD, leak  # noqa: E402


def main() -> None:
    out: dict = {}
    mid = largest("abc", "step/*.step", 1)[0]
    out["leak_step_mid_60_iter"] = leak("step", 60, mid)
    print({k: v for k, v in out["leak_step_mid_60_iter"].items() if k != "series_mb"}, flush=True)
    print(out["leak_step_mid_60_iter"]["series_mb"], flush=True)
    rows = []
    for n in (1000, 4000, 16000):
        r = run_staged([sys.executable, CHILD, "grid", str(n)])
        res = r["result"]
        res["stage_peaks"] = r["stages"]
        rows.append(res)
        print({k: v for k, v in res.items() if k != "stage_peaks"}, flush=True)
    out["grid"] = rows
    x = np.array([r["faces"] for r in rows], float)
    base = np.array([r["ws_after_imports_mb"] for r in rows])
    d_build = np.array([r["ws_after_build_mb"] for r in rows]) - base
    d_mesh = np.array([r["ws_after_mesh_mb"] for r in rows]) - np.array(
        [r["ws_after_check_mb"] for r in rows]
    )
    pk_check = np.array([r["stage_peaks"]["check"]["peak_ws_mb"] for r in rows]) - np.array(
        [r["ws_after_build_mb"] for r in rows]
    )
    out["grid_fit"] = {
        "KB_per_face_build_retained": float(np.polyfit(x, d_build, 1)[0] * 1024),
        "KB_per_face_mesh_retained_(12_tris_per_box_face_pair)": float(
            np.polyfit(x, d_mesh, 1)[0] * 1024
        ),
        "KB_per_face_check_peak_over_start": float(np.polyfit(x, pk_check, 1)[0] * 1024),
        "build_s_per_face": float(np.polyfit(x, [r["build_s"] for r in rows], 1)[0]),
        "check_s_per_face": float(np.polyfit(x, [r["check_s"] for r in rows], 1)[0]),
        "mesh_s_per_face": float(np.polyfit(x, [r["mesh_s"] for r in rows], 1)[0]),
    }
    print(out["grid_fit"])
    print("saved", save("p4b_extra", out))


if __name__ == "__main__":
    main()
