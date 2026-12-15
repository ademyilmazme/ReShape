"""Q4: memory and lifetime of OCC objects (peak working set per stage, leaks, ownership)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime_probe.common import SUBSETS, largest, run_staged, save  # noqa: E402

CHILD = str(Path(__file__).with_name("p4_child.py"))


def stage_run(path: Path) -> dict:
    r = run_staged([sys.executable, CHILD, "stages", str(path)])
    res = r["result"] or {}
    res["stage_peaks"] = r["stages"]
    res["exitcode"] = r["exitcode"]
    return res


def leak(kind: str, n: int, path: Path | None = None) -> dict:
    cmd = [sys.executable, CHILD, "leak", kind, str(n)] + ([str(path)] if path else [])
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    line = next((ln for ln in out.stdout.splitlines() if ln.startswith("RESULT ")), None)
    if line is None:
        return {"error": out.stderr[-300:], "exitcode": out.returncode}
    import json

    d = json.loads(line[7:])
    s = np.array(d["ws_mb_series"])
    k = len(s) // 5
    x = np.arange(len(s))[k:]
    slope = float(np.polyfit(x, s[k:], 1)[0])
    return {
        "kind": kind,
        "iterations": len(s),
        "ws_after_iter1_mb": float(s[0]),
        "ws_after_iter_10_mb": float(s[min(9, len(s) - 1)]),
        "ws_final_mb": float(s[-1]),
        "ws_max_mb": float(s.max()),
        "slope_mb_per_iter_after_warmup": slope,
        "series_mb": [round(float(v), 1) for v in s],
    }


def life(test: str, path: Path) -> dict:
    out = subprocess.run(
        [sys.executable, CHILD, "life", test, str(path)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    line = next((ln for ln in out.stdout.splitlines() if ln.startswith("RESULT ")), None)
    return {
        "exitcode": out.returncode,
        "crashed": out.returncode not in (0, 1),
        "result": line[7:] if line else None,
        "stderr_tail": out.stderr.strip().splitlines()[-1][:200] if out.stderr.strip() else "",
    }


def main() -> None:
    out: dict = {}
    # 1. stage peaks on the largest STEP files
    big = (
        largest("simjeb", "step/*.stp", 3)
        + largest("abc", "step/*.step", 3)
        + largest("fusion_seg", "step/*.stp", 1)
        + largest("fusion_recon", "step/*.step", 1)
    )
    out["stage_largest"] = []
    for f in big:
        r = stage_run(f)
        out["stage_largest"].append(r)
        print({k: v for k, v in r.items() if k != "stage_peaks"}, flush=True)
    # 2. memory vs faces/edges: a spread of smaller files too (fresh process each)
    spread = []
    for sub, pat in (
        ("abc", "step/*.step"),
        ("simjeb", "step/*.stp"),
        ("fusion_seg", "step/*.stp"),
    ):
        files = sorted((SUBSETS / sub).glob(pat), key=lambda p: p.stat().st_size)
        n = len(files)
        spread += [files[int(n * q)] for q in (0.3, 0.6, 0.85)]
    out["stage_spread"] = []
    for f in spread:
        r = stage_run(f)
        out["stage_spread"].append(r)
    rows = [r for r in out["stage_largest"] + out["stage_spread"] if r.get("faces")]
    x = np.array([r["faces"] for r in rows], float)
    y = np.array([r["ws_after_read_mb"] - r["ws_after_imports_mb"] for r in rows], float)
    e = np.array([r["edges"] for r in rows], float)
    A = np.column_stack([x, e])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    out["read_memory_fit"] = {
        "n_files": len(rows),
        "MB_per_face_alone": float((x @ y) / (x @ x)),
        "MB_per_face_and_edge_lstsq": [float(c) for c in coef],
        "MB_per_step_file_MB": float(
            np.sum(
                [r["step_MB"] * (r["ws_after_read_mb"] - r["ws_after_imports_mb"]) for r in rows]
            )
            / np.sum([r["step_MB"] ** 2 for r in rows])
        ),
    }
    tri = [
        (r["triangles_fine"], r["ws_after_mesh_fine_mb"] - r["ws_before_mesh_mb"])
        for r in rows
        if r.get("triangles_fine")
    ]
    if tri:
        t = np.array(tri, float)
        out["mesh_memory_fit_MB_per_million_triangles"] = float(
            (t[:, 0] @ t[:, 1]) / (t[:, 0] @ t[:, 0]) * 1e6
        )
    print(out["read_memory_fit"], flush=True)
    # 3. leak loops
    small = largest("fusion_seg", "step/*.stp", 1)[0]
    mid = largest("abc", "step/*.step", 1)[0]
    out["leak"] = [
        leak("boolean", 50),
        leak("brep_string", 50),
        leak("step", 50, small),
        leak("step", 12, mid),
    ]
    for r in out["leak"]:
        print({k: v for k, v in r.items() if k != "series_mb"}, flush=True)
    # 4. lifetime / ownership
    path = small
    tests = [
        "surface_handle_after_shape_del",
        "triangulation_handle_after_shape_del",
        "face_after_parent_shape_del",
        "explorer_current_after_explorer_del",
        "explorer_current_after_explorer_next",
        "map_key_after_map_del",
        "map_key_after_shape_and_map_del",
        "shape_hash_and_equality",
        "thread_cross_use",
        "concurrent_same_shape_two_threads",
        "standard_failure_in_thread",
    ]
    out["lifetime"] = {t: life(t, path) for t in tests}
    for t, v in out["lifetime"].items():
        print(t, v, flush=True)
    print("saved", save("p4_memory", out))


if __name__ == "__main__":
    main()
