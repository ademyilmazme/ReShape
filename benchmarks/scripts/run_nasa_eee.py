"""Industrial benchmark (1.2): NASA Energy Efficient Engine (EEE) geometry through Mode 1.

Sources (public NASA data; the files are not in the repository):
- NTRS 20150003286, "Geometry and Simulation Results for a Gas Turbine Representative of the
  Energy Efficient Engine (EEE)": HPT/hpt_stator1-2.igs, LPT/lpt_stator1-5.igs (and hub/case);
- data.nasa.gov, "Geometry, Grid and Boundary Condition Data for EEE Combustor and Turbine"
  (EEE_Files.zip): CAD_files/combustor.STEP (a 12-degree sector of the GE EEE combustor) and the
  HPT vane and rotor surfaces.
``--fetch`` reads the archives' central directories over HTTP range requests and extracts only
the files listed in ``ORIGINALS`` (CRC and SHA-256 checked) into
data/external/nasa_eee/original; the originals are never modified.

What the files are (inspected with OpenCascade): each stator/vane file is the aerodynamic
surface of one airfoil only (one B-spline surface, open at hub and tip, planar end sections):
no platform, fillet, cooling hole or internal passage. The combustor sector is a complete,
valid solid (441 faces). Mode 1 needs a closed mesh, so a vane is benchmarked as its original
airfoil surface closed by its two planar end sections (``vane_solid``; the surface itself is
unchanged).

    python benchmarks/scripts/run_nasa_eee.py --fetch
    python benchmarks/scripts/run_nasa_eee.py --run --tag v12 [--models combustor,hpt_vane1]

Rows: data/benchmarks/experiments/nasa_eee/<tag>.jsonl; summary:
benchmarks/manifests/nasa_eee_<tag>.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import time
import urllib.request
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("RESHAPE_BENCH_DATA", str(ROOT / "data"))) / "external" / "nasa_eee"
NTRS = "https://ntrs.nasa.gov/api/citations/20150003286/downloads/20150003286_data.zip"
DNG = "https://data.nasa.gov/docs/datasets/public/geometry_grid_boundary_condition/EEE_Files.zip"
# archive, member, local path, sha256 of the member
ORIGINALS = [
    (NTRS, "HPT/hpt_stator1.igs", "HPT/hpt_stator1.igs",
     "e7f32af9dfda1a12d810e96818bca3d53c31ed0c245bb1b122075f12c5a9a875"),
    (NTRS, "HPT/hpt_stator2.igs", "HPT/hpt_stator2.igs",
     "ea19323a96f8c9715abae7ac7fbd9daed829183fbfce51022cedbd970a62e9a6"),
    (NTRS, "HPT/hub.igs", "HPT/hub.igs",
     "1888ff78342cba6c369bc35d1f801a8b7d29edf81e4f91800409e1f939899069"),
    (NTRS, "HPT/case.igs", "HPT/case.igs",
     "35ab4c7262f1b1c2c6faf3dec52ae9887b0c5d1ac031bf188155882fbda68943"),
    (NTRS, "LPT/lpt_stator1.igs", "LPT/lpt_stator1.igs",
     "b19b16cf6766e8e376b8fc7304bcc04291d70b47a2602433587f125fb650cf93"),
    (NTRS, "LPT/lpt_stator2.igs", "LPT/lpt_stator2.igs",
     "1c0f4a1f9b7f175743139cc34def02070373c3e189b7ac4384928192f7324bf4"),
    (NTRS, "LPT/lpt_stator3.igs", "LPT/lpt_stator3.igs",
     "227a9fa977a8969f45e5fd0d0d831f6e7c4a5d95438086e7b80dc54844698d9f"),
    (NTRS, "LPT/lpt_stator4.igs", "LPT/lpt_stator4.igs",
     "23fc460355aa39763840da9d1c19b705917c44cd413b4723227c07ef44594d58"),
    (NTRS, "LPT/lpt_stator5.igs", "LPT/lpt_stator5.igs",
     "d21dcce1c2d01922bc14e9b3f7ceceb36c10c1d83ecc1832b3958f58af8b26ec"),
    (NTRS, "LPT/hub.igs", "LPT/hub.igs",
     "f2134dc913710417c3b73f1132e3d586abcfa8be7cbfa6d0e339365fe3bfabd5"),
    (NTRS, "LPT/case.igs", "LPT/case.igs",
     "47d18e051e0654ce8167dcab61abb3a96bd8f5e4743238400c8c526cb52463b1"),
    (DNG, "EEE_Files/CAD_files/combustor.STEP", "EEE_Files_CAD/combustor.STEP",
     "1fc28f23a73804450e0ae8e37dd813fe31c56c32e36d50f1c089a84f07f6a3fb"),
    (DNG, "EEE_Files/CAD_files/combustor.IGS", "EEE_Files_CAD/combustor.IGS",
     "e08aa1bc0f3de81e9f9e09da89e88c0d69de844714b29e1032e0aac66c79b441"),
    (DNG, "EEE_Files/CAD_files/hpt_stage2_vane.IGS", "EEE_Files_CAD/hpt_stage2_vane.IGS",
     "8067dd691de2c2588c0a316bbb5e18a76fe08c739d15d3082442dc45a56262c8"),
    (DNG, "EEE_Files/CAD_files/hpt.STL", "EEE_Files_CAD/hpt.STL",
     "7dec93d24356eacfd5bf4f926335c69ed9a24aae2d095f2667e7cea165157c70"),
]  # fmt: skip
# benchmark models: name -> (kind, original file)
MODELS = {
    "combustor": ("solid", "EEE_Files_CAD/combustor.STEP"),
    "hpt_vane1": ("vane", "HPT/hpt_stator1.igs"),
    "hpt_vane2": ("vane", "HPT/hpt_stator2.igs"),
    "lpt_vane5": ("vane", "LPT/lpt_stator5.igs"),
}
# mesh resolutions: linear deflection (share of the bounding-box diagonal), angular (rad)
RESOLUTIONS = {"fine": (5e-5, 0.2), "medium": (2e-4, 0.35), "coarse": (1e-3, 0.6)}
TIMEOUT_S = 1800
END_PLANE_MM = 0.05  # the end loops of the airfoils are planar within 0.03 mm
UA = {"User-Agent": "Mozilla/5.0 (research client)"}


# -- fetching (stdlib only) --------------------------------------------------------------------
def _get(url: str, a: int, b: int) -> bytes:
    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={a}-{b}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read()


def _central(url: str) -> tuple[str, dict]:
    req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        url, total = r.geturl(), int(r.headers["Content-Range"].split("/")[1])
    tail = _get(url, max(0, total - 65557), total - 1)
    i = tail.rfind(b"PK\x05\x06")
    n, size, off = struct.unpack("<HII", tail[i + 10 : i + 20])
    if off == 0xFFFFFFFF or n == 0xFFFF:  # zip64
        j = tail.rfind(b"PK\x06\x07")
        eocd = struct.unpack("<Q", tail[j + 8 : j + 16])[0]
        rec = _get(url, eocd, eocd + 55)
        size, off = struct.unpack("<QQ", rec[40:56])
    cd = _get(url, off, off + size - 1)
    out, p = {}, 0
    while cd[p : p + 4] == b"PK\x01\x02":
        (meth,) = struct.unpack("<H", cd[p + 10 : p + 12])
        crc, csize, usize = struct.unpack("<III", cd[p + 16 : p + 28])
        nl, xl, cl = struct.unpack("<HHH", cd[p + 28 : p + 34])
        (loff,) = struct.unpack("<I", cd[p + 42 : p + 46])
        name = cd[p + 46 : p + 46 + nl].decode("utf-8", "replace")
        extra, q = cd[p + 46 + nl : p + 46 + nl + xl], 0
        while q + 4 <= len(extra):
            hid, hsz = struct.unpack("<HH", extra[q : q + 4])
            if hid == 1:
                vals = list(struct.unpack("<" + "Q" * (hsz // 8), extra[q + 4 : q + 4 + hsz]))
                usize = vals.pop(0) if usize == 0xFFFFFFFF else usize
                csize = vals.pop(0) if csize == 0xFFFFFFFF else csize
                loff = vals.pop(0) if loff == 0xFFFFFFFF else loff
            q += 4 + hsz
        out[name] = (meth, crc, csize, loff)
        p += 46 + nl + xl + cl
    return url, out


def fetch() -> None:
    dest = DATA / "original"
    by_archive: dict[str, list] = {}
    for arch, member, local, sha in ORIGINALS:
        by_archive.setdefault(arch, []).append((member, local, sha))
    for arch, items in by_archive.items():
        todo = [it for it in items if not _ok(dest / it[1], it[2])]
        if not todo:
            continue
        url, entries = _central(arch)
        for member, local, sha in todo:
            meth, crc, csize, loff = entries[member]
            h = _get(url, loff, loff + 29)
            nl, xl = struct.unpack("<HH", h[26:30])
            start = loff + 30 + nl + xl
            data = _get(url, start, start + csize - 1)
            raw = zlib.decompress(data, -15) if meth == 8 else data
            if zlib.crc32(raw) & 0xFFFFFFFF != crc or hashlib.sha256(raw).hexdigest() != sha:
                raise RuntimeError(f"{member}: checksum mismatch")
            (dest / local).parent.mkdir(parents=True, exist_ok=True)
            (dest / local).write_bytes(raw)
            print("fetched", local, len(raw))


def _ok(path: Path, sha: str) -> bool:
    return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == sha


# -- models and meshes -------------------------------------------------------------------------
def _read(path: Path):
    from OCC.Core.IGESControl import IGESControl_Reader
    from OCC.Core.STEPControl import STEPControl_Reader

    rd = IGESControl_Reader() if path.suffix.lower() in (".igs", ".iges") else STEPControl_Reader()
    if rd.ReadFile(str(path)) != 1:
        raise RuntimeError(f"cannot read {path}")
    rd.TransferRoots()
    return rd.OneShape()


def _end_face(wire):
    """A face on an end loop of an airfoil: its plane when the loop is planar within
    ``END_PLANE_MM`` (the HPT vanes: exactly), else a filling surface spanning it (the LPT vanes
    end on the curved flowpath, 0.04-0.31 mm out of plane; the data defines no end surface)."""
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
    from OCC.Core.BRepLib import BRepLib_FindSurface
    from OCC.Core.BRepOffsetAPI import BRepOffsetAPI_MakeFilling
    from OCC.Core.GeomAbs import GeomAbs_C0
    from OCC.Core.TopAbs import TopAbs_EDGE
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopoDS import topods

    fs = BRepLib_FindSurface(wire, END_PLANE_MM, True)
    if fs.Found():
        mf = BRepBuilderAPI_MakeFace(fs.Surface(), wire, True)
        if mf.IsDone():
            return mf.Face()
    fill = BRepOffsetAPI_MakeFilling()
    ex = TopExp_Explorer(wire, TopAbs_EDGE)
    while ex.More():
        fill.Add(topods.Edge(ex.Current()), GeomAbs_C0)
        ex.Next()
    fill.Build()
    if not fill.IsDone():
        raise RuntimeError("no face on an end loop")
    return topods.Face(fill.Shape())


def vane_solid(surface_shape):
    """The airfoil surface (unchanged) closed by a face on each of its two end loops (the hub
    and tip sections, ``_end_face``), sewn into a solid."""
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCC.Core.ShapeAnalysis import ShapeAnalysis_FreeBounds
    from OCC.Core.ShapeFix import ShapeFix_Solid
    from OCC.Core.TopAbs import TopAbs_SHELL, TopAbs_WIRE
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopoDS import topods

    sew = BRepBuilderAPI_Sewing(0.05)
    sew.Add(surface_shape)
    fb = ShapeAnalysis_FreeBounds(surface_shape, 0.05, False, False)
    ex = TopExp_Explorer(fb.GetClosedWires(), TopAbs_WIRE)
    n = 0
    while ex.More():
        sew.Add(_end_face(topods.Wire(ex.Current())))
        n += 1
        ex.Next()
    if n != 2:
        raise RuntimeError(f"{n} end loops, not 2")
    sew.Perform()
    shell = TopExp_Explorer(sew.SewedShape(), TopAbs_SHELL)
    solid = BRepBuilderAPI_MakeSolid(topods.Shell(shell.Current())).Solid()
    fix = ShapeFix_Solid(solid)
    fix.Perform()  # orients the shell outward
    return fix.Solid()


def reference(name: str) -> Path:
    """The model's reference STEP (the original solid, or the closed vane) in models/."""
    from OCC.Core.STEPControl import STEPControl_AsIs, STEPControl_Writer

    kind, src = MODELS[name]
    out = DATA / "models" / f"{name}.step"
    if out.is_file():
        return out
    shape = _read(DATA / "original" / src)
    if kind == "vane":
        shape = vane_solid(shape)
    out.parent.mkdir(parents=True, exist_ok=True)
    w = STEPControl_Writer()
    w.Transfer(shape, STEPControl_AsIs)
    if w.Write(str(out)) != 1:
        raise RuntimeError(f"cannot write {out}")
    return out


def meshes(name: str) -> dict[str, Path]:
    from OCC.Core.Bnd import Bnd_Box
    from OCC.Core.BRepBndLib import brepbndlib
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from OCC.Core.BRepTools import breptools
    from OCC.Core.StlAPI import StlAPI_Writer

    shape = _read(reference(name))
    b = Bnd_Box()
    brepbndlib.Add(shape, b)
    x0, y0, z0, x1, y1, z1 = b.Get()
    diag = ((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2) ** 0.5
    out = {}
    for res, (lin, ang) in RESOLUTIONS.items():
        path = DATA / "meshes" / f"{name}_{res}.stl"
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            breptools.Clean(shape)  # else a finer earlier triangulation is kept
            BRepMesh_IncrementalMesh(shape, lin * diag, False, ang, True)
            w = StlAPI_Writer()
            w.SetASCIIMode(False)
            if not w.Write(shape, str(path)):
                raise RuntimeError(f"cannot write {path}")
        out[res] = path
    return out


# -- one Mode 1 run (its own process) ----------------------------------------------------------
def _topo(handle) -> dict:
    return {"faces": len(handle.index.faces), "edges": len(handle.index.edges),
            "vertices": len(handle.index.vertices),
            "types": handle.index.surface_type_counts()}  # fmt: skip


def run_one(name: str, res: str, tag: str) -> dict:
    import numpy as np
    from rsbench.metrics.continuity import edge_continuity

    from reshape.api import reconstruct_mesh
    from reshape.kernel import BRepDistance, ShapeHandle, read_step
    from reshape.kernel.checks import analyzer_report
    from reshape.kernel.sampling import area_samples
    from reshape.mesh.stl import read_stl

    ref_path = reference(name)
    ref = read_step(ref_path).handle
    mesh = meshes(name)[res]
    stl = read_stl(mesh)
    work = DATA / "runs" / tag / f"{name}_{res}"
    t0 = time.perf_counter()
    r = reconstruct_mesh(mesh, tolerance="standard", output_dir=work, design_intent=True)
    wall = time.perf_counter() - t0
    rec = r.report.sections.get("reconstruction") or {}
    seg = rec.get("segmentation") or {}
    di = {k: v for k, v in (r.report.sections.get("design_intent") or {}).items() if k != "graph"}
    row = {"model": name, "resolution": res, "tag": tag, "triangles": int(stl.n_triangles),
           "status": r.status.value, "wall_s": wall, "level": rec.get("level"),
           "fallback_reason": rec.get("fallback_reason"), "verdicts": dict(r.report.verdicts),
           "issue_codes": sorted({i.code for i in r.issues}), "regions": seg.get("n_regions"),
           "region_types": rec.get("region_types"), "segmentation_seconds": seg.get("seconds"),
           "segmentation_timed_out": seg.get("timed_out"), "original": _topo(ref),
           "original_continuity": edge_continuity(ref.shape, g1_tol_deg=1.0).summary(),
           "design_intent_level": di.get("level"),
           "features": [f["kind"] for f in ((r.report.sections.get("design_intent") or {})
                                            .get("graph") or {}).get("features", [])]}  # fmt: skip
    res_step = r.outputs.get("step") or r.outputs.get("partial_step")
    if res_step is not None:
        out = read_step(res_step).handle
        row["result"] = _topo(out)
        row["result_valid"] = analyzer_report(ShapeHandle.from_shape(out.shape, "r")).valid
        if len(out.index.faces) <= 3000:
            row["result_continuity"] = edge_continuity(out.shape, g1_tol_deg=1.0).summary()
        rng = np.random.default_rng(0)

        def sub(P):
            return P[rng.choice(len(P), 40000, replace=False)] if len(P) > 40000 else P

        d1 = BRepDistance(out).distance(sub(area_samples(ref, 0.5)[0])).distance
        d2 = BRepDistance(ref).distance(sub(area_samples(out, 0.5)[0])).distance
        d = np.concatenate([d1, d2])
        row.update(
            true_error_max_mm=float(d.max()), true_error_rms_mm=float(np.sqrt(np.mean(d * d)))
        )
        row["step"] = str(Path(res_step).relative_to(ROOT)).replace("\\", "/")
        graph = r.outputs.get("feature_graph")
        row["feature_graph"] = (
            None if graph is None else str(Path(graph).relative_to(ROOT)).replace("\\", "/")
        )
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from run_segmentation_bench import _peak_mb

    row["peak_working_set_mb"] = _peak_mb()
    return row


def nx_check(row: dict) -> dict:
    """The result in Siemens NX: its native feature tree when the run has a feature graph (the
    solid without features where ``nx_native`` is false), else the solid imported into a native
    part; both verified against the STEP (``inconclusive``: a part was made, but something about
    it could not be checked)."""
    from reshape_adapters import build_nx_features, export_to_nx, find_run_journal

    if not row.get("step") or find_run_journal() is None:
        return {"nx": "not applicable" if not row.get("step") else "NX not found"}
    work = DATA / "runs" / row["tag"] / f"{row['model']}_{row['resolution']}"
    t0 = time.perf_counter()
    if row.get("features"):
        graph = row.get("feature_graph")
        nx = build_nx_features(ROOT / row["step"], work / "nx" / "features.prt",
                               feature_graph=None if graph is None else ROOT / graph)  # fmt: skip
        how = {"nx_native": nx.native,
               "nx_features": [(f.get("nx_type"), f.get("built"))
                               for f in nx.record.get("features", [])]}  # fmt: skip
    else:
        nx = export_to_nx(ROOT / row["step"], work / "nx" / "import.prt")
        how = {"nx_import": True}
    state = {True: "verified", False: "not verified", None: "inconclusive"}[nx.verified]
    return {"nx": state, "nx_seconds": time.perf_counter() - t0, **how,
            "nx_faces": nx.checks.get("faces_nx"), "nx_checks": nx.checks}  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--one", nargs=3, metavar=("MODEL", "RES", "TAG"))
    ap.add_argument("--tag", default="v12")
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--nx", action="store_true", help="also build the NX feature tree")
    args = ap.parse_args()
    for path in (ROOT / "src", ROOT / "benchmarks"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    if args.fetch:
        fetch()
    if args.one:
        print("ROW:" + json.dumps(run_one(*args.one), default=str))
        return 0
    if args.run:
        from rsbench.mode3_simjeb import run_tree

        out = DATA.parent.parent / "benchmarks" / "experiments" / "nasa_eee"
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        env = {**os.environ, "PYTHONPATH": f"{ROOT / 'benchmarks'};{ROOT / 'src'}"}
        with (out / f"{args.tag}.jsonl").open("w", encoding="utf-8") as fh:
            for name in args.models.split(","):
                meshes(name)
                for res in RESOLUTIONS:
                    cmd = [sys.executable, __file__, "--one", name, res, args.tag]
                    t0 = time.perf_counter()
                    try:
                        p = run_tree(cmd, TIMEOUT_S, env)
                        line = next(
                            (x for x in p.stdout.splitlines() if x.startswith("ROW:")), None
                        )
                        row = json.loads(line[4:]) if line else {
                            "model": name, "resolution": res, "status": "error",
                            "error": (p.stderr or p.stdout)[-800:]}  # fmt: skip
                    except subprocess.TimeoutExpired:
                        row = {"model": name, "resolution": res, "status": "timeout",
                               "wall_s": time.perf_counter() - t0}  # fmt: skip
                    if args.nx and row.get("step"):
                        row.update(nx_check(row))
                    fh.write(json.dumps(row, default=str) + "\n")
                    fh.flush()
                    rows.append(row)
                    print(name, res, row.get("status"), row.get("level"),
                          (row.get("result") or {}).get("faces"), "/",
                          (row.get("original") or {}).get("faces"),
                          f"{row.get('wall_s', 0):.0f}s", flush=True)  # fmt: skip
        man = ROOT / "benchmarks" / "manifests" / f"nasa_eee_{args.tag}.json"
        man.write_text(json.dumps({"tag": args.tag, "resolutions": RESOLUTIONS, "rows": rows},
                                  indent=1, default=str), encoding="utf-8")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
