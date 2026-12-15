"""Q5: mesh-scale throughput and memory vs triangle count (each mesh in a fresh process)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime_probe.common import OUT, SUBSETS, run_staged, save  # noqa: E402

CHILD = str(Path(__file__).with_name("p5_child.py"))
MESHDIR = OUT / "meshes"


def write_stl(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    arr = np.zeros(len(faces), dtype=rec)
    t = verts[faces].astype(np.float32)
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    arr["n"] = n / np.maximum(np.linalg.norm(n, axis=1), 1e-30)[:, None]
    arr["v"] = t
    with open(path, "wb") as fh:
        fh.write(b"runtime_probe".ljust(80, b"\0"))
        fh.write(np.uint32(len(faces)).tobytes())
        fh.write(arr.tobytes())


def load_obj_numpy(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Minimal OBJ reader (v / f lines, triangles or fans). trimesh needs PIL for textured OBJ."""
    v: list[list[float]] = []
    f: list[list[int]] = []
    with open(path, encoding="utf-8", errors="ignore") as fh:
        for ln in fh:
            if ln.startswith("v "):
                v.append([float(x) for x in ln.split()[1:4]])
            elif ln.startswith("f "):
                idx = [int(tok.split("/")[0]) for tok in ln.split()[1:]]
                idx = [i - 1 if i > 0 else len(v) + i for i in idx]
                for k in range(1, len(idx) - 1):
                    f.append([idx[0], idx[k], idx[k + 1]])
    return np.asarray(v, float), np.asarray(f, np.int64)


def prepare() -> list[tuple[str, Path, str]]:
    """Return (label, stl path, provenance). Synthesises subdivided meshes (4x triangles)."""
    import trimesh

    MESHDIR.mkdir(parents=True, exist_ok=True)
    out: list[tuple[str, Path, str]] = []

    def from_obj(label: str, src: Path, subdiv: int = 0) -> None:
        dst = MESHDIR / f"{label}.stl"
        prov = f"{src.parent.parent.name}/{src.name}" + (f" subdivided x{subdiv}" if subdiv else "")
        if not dst.exists():
            v, f = load_obj_numpy(src)
            for _ in range(subdiv):
                v, f = trimesh.remesh.subdivide(v, f)
            write_stl(dst, v, f)
        out.append((label, dst, prov))

    def direct(label: str, src: Path) -> None:
        out.append((label, src, f"{src.parent.parent.name}/{src.name}"))

    fr = sorted((SUBSETS / "fusion_recon" / "obj").glob("*.obj"), key=lambda p: p.stat().st_size)[
        -1
    ]
    sj = SUBSETS / "simjeb" / "obj" / "394.obj"
    th_obj = SUBSETS / "thingi" / "mesh" / "64446.obj"
    th_stl = SUBSETS / "thingi" / "mesh" / "226669.stl"
    abc = sorted((SUBSETS / "abc" / "stl2").glob("*.stl"), key=lambda p: p.stat().st_size)
    from_obj("fusion_recon_largest", fr)
    from_obj("simjeb_394", sj)
    direct("abc_stl_3rd_largest", abc[-3])
    from_obj("thingi_64446_obj", th_obj)
    direct("abc_stl_largest", abc[-1])
    direct("thingi_226669_stl", th_stl)
    from_obj("synth_simjeb_394_x4", sj, 1)
    from_obj("synth_thingi_64446_x4", th_obj, 1)
    # largest synthetic: subdivide thingi 226669 (soup welded first)
    dst = MESHDIR / "synth_thingi_226669_x4.stl"
    if not dst.exists():
        m = trimesh.load(th_stl, process=True, force="mesh")
        v, f = trimesh.remesh.subdivide(np.asarray(m.vertices), np.asarray(m.faces))
        write_stl(dst, v, f)
    out.append(("synth_thingi_226669_x4", dst, "thingi/226669.stl subdivided x1 (4x triangles)"))
    return out


def main() -> None:
    meshes = prepare()
    runs = []
    for label, path, prov in meshes:
        nf = int(np.fromfile(path, dtype="<u4", count=1, offset=80)[0])
        rep, slow = (3, 3) if nf <= 1_200_000 else (1, 1)
        print(f"== {label}: {nf} triangles, repeats {rep}/{slow}", flush=True)
        r = run_staged([sys.executable, CHILD, str(path), label, str(rep), str(slow)])
        res = r["result"]
        if res is None:
            runs.append({"label": label, "provenance": prov, "error": f"exit {r['exitcode']}"})
            print("  FAILED", r["exitcode"], flush=True)
            continue
        res["provenance"] = prov
        res["repeats_fast_ops"] = rep
        res["repeats_slow_ops"] = slow
        # per-op memory: peak working set during the op's first run minus working set at its start
        stages = r["stages"]
        names = [k for k in stages if not k.startswith("rep_") and k != "done"]
        mem = {}
        prev_end = res["ws_after_imports_mb"]
        for k, v in stages.items():
            if k.startswith("rep_"):
                prev_end = v["end_ws_mb"]
                continue
            if k in names:
                mem[k] = {
                    "peak_over_start_mb": v["peak_ws_mb"] - prev_end,
                    "peak_ws_mb": v["peak_ws_mb"],
                }
            prev_end = v["end_ws_mb"]
        res["op_memory"] = mem
        res["peak_ws_mb"] = max(v["peak_ws_mb"] for v in stages.values())
        runs.append(res)
        print("  ", {k: round(v, 2) for k, v in res["median_s"].items()}, flush=True)
    good = [r for r in runs if "median_s" in r]
    fits = {}
    if good:
        n = np.array([r["triangles"] for r in good], float) / 1e6
        for op in good[0]["median_s"]:
            t = np.array([r["median_s"][op] for r in good if op in r["median_s"]])
            nn = n[: len(t)]
            fits[op] = {
                "s_per_Mtri_through_origin": float((nn @ t) / (nn @ nn)),
                "loglog_exponent": float(np.polyfit(np.log(nn), np.log(np.maximum(t, 1e-6)), 1)[0]),
            }
        for op in good[0]["op_memory"]:
            m = np.array(
                [r["op_memory"][op]["peak_over_start_mb"] for r in good if op in r["op_memory"]]
            )
            nn = n[: len(m)]
            fits.setdefault(op, {})["peak_MB_over_start_per_Mtri"] = float((nn @ m) / (nn @ nn))
        tot = np.array([r["peak_ws_mb"] for r in good])
        fits["__whole_pipeline__"] = {
            "peak_ws_MB_per_Mtri_lstsq": float(np.polyfit(n, tot, 1)[0]),
            "peak_ws_intercept_MB": float(np.polyfit(n, tot, 1)[1]),
        }
    print(fits)
    print("saved", save("p5_throughput", {"meshes": runs, "fits": fits}))


if __name__ == "__main__":
    main()
