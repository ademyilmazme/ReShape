"""Child process for p4_memory.py. Modes: stages <step>, leak <kind> <n>, life <test>."""

from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime_probe.common import MB, process_memory  # noqa: E402


def stage(name: str) -> None:
    print(f"STAGE {name}", flush=True)


def ws() -> float:
    return process_memory()["current"] / MB


def mode_stages(path: str) -> None:
    from OCC.Core.BRepCheck import BRepCheck_Analyzer
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from OCC.Core.BRepTools import breptools
    from OCC.Core.GProp import GProp_GProps
    from rsbench.occ_utils import edge_map, face_map, read_step

    res: dict = {"file": Path(path).name, "step_MB": Path(path).stat().st_size / MB}
    res["ws_after_imports_mb"] = ws()
    stage("read_step")
    t0 = time.perf_counter()
    shp = read_step(path)
    res["read_s"] = time.perf_counter() - t0
    stage("count")
    res["ws_after_read_mb"] = ws()
    res["faces"] = face_map(shp).Size()
    res["edges"] = edge_map(shp).Size()
    stage("check")
    t0 = time.perf_counter()
    res["valid"] = bool(BRepCheck_Analyzer(shp).IsValid())
    res["check_s"] = time.perf_counter() - t0
    stage("gprop")
    t0 = time.perf_counter()
    g = GProp_GProps()
    brepgprop.VolumeProperties(shp, g)
    brepgprop.SurfaceProperties(shp, g)
    res["gprop_s"] = time.perf_counter() - t0
    res["ws_before_mesh_mb"] = ws()
    for tag, defl in (("coarse", 0.5), ("fine", 0.05)):
        stage(f"mesh_{tag}")
        breptools.Clean(shp)
        t0 = time.perf_counter()
        BRepMesh_IncrementalMesh(shp, defl, False, 0.5, False)
        res[f"mesh_{tag}_s"] = time.perf_counter() - t0
        res[f"ws_after_mesh_{tag}_mb"] = ws()
        n = 0
        from OCC.Core.BRep import BRep_Tool
        from OCC.Core.TopLoc import TopLoc_Location
        from OCC.Core.TopoDS import topods

        fm = face_map(shp)
        nodes = 0
        for i in range(1, fm.Size() + 1):
            tri = BRep_Tool.Triangulation(topods.Face(fm.FindKey(i)), TopLoc_Location())
            if tri is not None:
                n += tri.NbTriangles()
                nodes += tri.NbNodes()
        res[f"triangles_{tag}"] = n
        res[f"nodes_{tag}"] = nodes
    stage("del")
    del shp
    gc.collect()
    res["ws_after_del_mb"] = ws()
    stage("done")
    print("RESULT " + json.dumps(res), flush=True)
    print("END", flush=True)


def mode_grid(n: int) -> None:
    """Compound of n independent (copied) boxes: 6n faces, 12n edges, 8n vertices."""
    from OCC.Core.BRep import BRep_Builder
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCC.Core.BRepCheck import BRepCheck_Analyzer
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCC.Core.gp import gp_Trsf, gp_Vec
    from OCC.Core.TopoDS import TopoDS_Compound
    from rsbench.occ_utils import edge_map, face_map

    res: dict = {"boxes": n, "ws_after_imports_mb": ws()}
    stage("build")
    box = BRepPrimAPI_MakeBox(1.0, 1.0, 1.0).Shape()
    comp = TopoDS_Compound()
    bld = BRep_Builder()
    bld.MakeCompound(comp)
    k = int(round(n ** (1 / 3))) + 1
    t0 = time.perf_counter()
    for i in range(n):
        t = gp_Trsf()
        t.SetTranslation(gp_Vec(2.0 * (i % k), 2.0 * ((i // k) % k), 2.0 * (i // (k * k))))
        bld.Add(comp, BRepBuilderAPI_Transform(box, t, True).Shape())
    res["build_s"] = time.perf_counter() - t0
    stage("count")
    res["ws_after_build_mb"] = ws()
    res["faces"] = face_map(comp).Size()
    res["edges"] = edge_map(comp).Size()
    stage("check")
    t0 = time.perf_counter()
    res["valid"] = bool(BRepCheck_Analyzer(comp).IsValid())
    res["check_s"] = time.perf_counter() - t0
    res["ws_after_check_mb"] = ws()
    stage("mesh")
    t0 = time.perf_counter()
    BRepMesh_IncrementalMesh(comp, 0.1, False, 0.5, False)
    res["mesh_s"] = time.perf_counter() - t0
    res["ws_after_mesh_mb"] = ws()
    stage("del")
    del comp
    gc.collect()
    res["ws_after_del_mb"] = ws()
    stage("done")
    print("RESULT " + json.dumps(res), flush=True)
    print("END", flush=True)


def mode_leak(kind: str, n: int, path: str | None) -> None:
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCC.Core.BRepCheck import BRepCheck_Analyzer
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeSphere
    from OCC.Core.BRepTools import breptools
    from OCC.Core.gp import gp_Pnt
    from rsbench.occ_utils import read_step

    def it_step():
        s = read_step(path)
        BRepMesh_IncrementalMesh(s, 0.1, False, 0.5, False)
        BRepCheck_Analyzer(s).IsValid()

    def it_boolean():
        a = BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), 10).Shape()
        b = BRepPrimAPI_MakeBox(gp_Pnt(3, 3, 3), 12, 12, 12).Shape()
        f = BRepAlgoAPI_Fuse(a, b)
        BRepMesh_IncrementalMesh(f.Shape(), 0.1, False, 0.5, False)

    def it_brep_string():
        s = BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), 10).Shape()
        BRepMesh_IncrementalMesh(s, 0.2, False, 0.5, False)
        t = breptools.WriteToString(s)
        breptools.ReadFromString(t)

    fn = {"step": it_step, "boolean": it_boolean, "brep_string": it_brep_string}[kind]
    series = []
    for _ in range(n):
        fn()
        gc.collect()
        series.append(ws())
    print("RESULT " + json.dumps({"kind": kind, "ws_mb_series": series}), flush=True)


def mode_life(test: str, path: str) -> None:
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from OCC.Core.TopAbs import TopAbs_FACE
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopLoc import TopLoc_Location
    from OCC.Core.TopoDS import topods
    from OCC.Core.TopTools import TopTools_IndexedMapOfShape
    from rsbench.occ_utils import read_step

    def first_face():
        s = read_step(path)
        e = TopExp_Explorer(s, TopAbs_FACE)
        return s, topods.Face(e.Current())

    if test == "surface_handle_after_shape_del":
        s, f = first_face()
        surf = BRep_Tool.Surface(f)
        u0, u1, v0, v1 = surf.Bounds()
        del s, f
        gc.collect()
        for _ in range(3):  # churn the heap so freed memory would be reused
            read_step(path)
            gc.collect()
        p = surf.Value(
            (u0 + u1) / 2 if abs(u0) < 1e90 else 0.0, (v0 + v1) / 2 if abs(v0) < 1e90 else 0.0
        )
        print(
            "RESULT "
            + json.dumps({"type": surf.DynamicType().Name(), "point": [p.X(), p.Y(), p.Z()]})
        )
    elif test == "triangulation_handle_after_shape_del":
        s, f = first_face()
        BRepMesh_IncrementalMesh(s, 0.1, False, 0.5, False)
        tri = BRep_Tool.Triangulation(f, TopLoc_Location())
        nn = tri.NbNodes()
        del s, f
        gc.collect()
        for _ in range(3):
            read_step(path)
            gc.collect()
        p = tri.Node(1)
        print("RESULT " + json.dumps({"nodes": nn, "node1": [p.X(), p.Y(), p.Z()]}))
    elif test == "face_after_parent_shape_del":
        s, f = first_face()
        del s
        gc.collect()
        for _ in range(3):
            read_step(path)
            gc.collect()
        print(
            "RESULT "
            + json.dumps(
                {"type": int(f.ShapeType()), "surf": BRep_Tool.Surface(f).DynamicType().Name()}
            )
        )
    elif test == "explorer_current_after_explorer_del":
        s = read_step(path)
        e = TopExp_Explorer(s, TopAbs_FACE)
        cur = e.Current()
        del e
        gc.collect()
        for _ in range(3):
            TopExp_Explorer(read_step(path), TopAbs_FACE).Current()
            gc.collect()
        print("RESULT " + json.dumps({"type": int(cur.ShapeType())}))
    elif test == "explorer_current_after_explorer_next":
        s = read_step(path)
        e = TopExp_Explorer(s, TopAbs_FACE)
        first = e.Current()
        h0 = first.HashCode(2**31 - 1) if hasattr(first, "HashCode") else None
        e.Next()
        second = e.Current()
        print(
            "RESULT "
            + json.dumps(
                {
                    "first_still_first": bool(first.IsSame(topods.Face(first))),
                    "first_is_second": bool(first.IsSame(second)),
                    "hash_first": h0,
                }
            )
        )
    elif test == "map_key_after_map_del":
        s = read_step(path)
        m = TopTools_IndexedMapOfShape()
        from OCC.Core.TopExp import topexp

        topexp.MapShapes(s, TopAbs_FACE, m)
        k = m.FindKey(1)
        del m
        gc.collect()
        for _ in range(3):
            read_step(path)
            gc.collect()
        print("RESULT " + json.dumps({"type": int(k.ShapeType())}))
    elif test == "map_key_after_shape_and_map_del":
        s = read_step(path)
        m = TopTools_IndexedMapOfShape()
        from OCC.Core.TopExp import topexp

        topexp.MapShapes(s, TopAbs_FACE, m)
        k = m.FindKey(1)
        del m, s
        gc.collect()
        for _ in range(3):
            read_step(path)
            gc.collect()
        print(
            "RESULT "
            + json.dumps(
                {
                    "type": int(k.ShapeType()),
                    "surf": BRep_Tool.Surface(topods.Face(k)).DynamicType().Name(),
                }
            )
        )
    elif test == "shape_hash_and_equality":
        s = read_step(path)
        faces1 = []
        e = TopExp_Explorer(s, TopAbs_FACE)
        while e.More():
            faces1.append(topods.Face(e.Current()))
            e.Next()
        faces2 = []
        e = TopExp_Explorer(s, TopAbs_FACE)
        while e.More():
            faces2.append(topods.Face(e.Current()))
            e.Next()
        f = faces1[0]
        rev = topods.Face(f.Reversed())
        info = {
            "n": len(faces1),
            "py_eq_same_face_two_explorations": bool(f == faces2[0]),
            "py_eq_reversed_face": bool(f == rev),
            "IsSame_reversed": bool(f.IsSame(rev)),
            "IsEqual_reversed": bool(f.IsEqual(rev)),
            "py_hash_same_face": hash(f) == hash(faces2[0]),
            "py_hash_reversed": hash(f) == hash(rev),
        }
        try:
            d = {x: i for i, x in enumerate(faces1)}
            info["dict_keyed_by_shape_len_vs_n"] = [len(d), len(faces1)]
            info["dict_lookup_second_exploration_hits"] = sum(1 for x in faces2 if x in d)
        except Exception as ex:  # noqa: BLE001
            info["dict_error"] = f"{type(ex).__name__}: {ex}"
        print("RESULT " + json.dumps(info))
    elif test == "thread_cross_use":
        import threading

        s = read_step(path)
        out: dict = {}

        def work():
            from OCC.Core.BRepCheck import BRepCheck_Analyzer

            out["valid"] = bool(BRepCheck_Analyzer(s).IsValid())

        t = threading.Thread(target=work)
        t.start()
        t.join()
        print("RESULT " + json.dumps(out))
    elif test == "concurrent_same_shape_two_threads":
        import threading

        s = read_step(path)
        BRepMesh_IncrementalMesh(s, 0.1, False, 0.5, False)
        res: list = []

        def work():
            from OCC.Core.BRepGProp import brepgprop
            from OCC.Core.GProp import GProp_GProps

            for _ in range(20):
                g = GProp_GProps()
                brepgprop.SurfaceProperties(s, g)
                res.append(g.Mass())

        ts = [threading.Thread(target=work) for _ in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        print(
            "RESULT "
            + json.dumps({"n": len(res), "all_equal": len(set(round(x, 6) for x in res)) == 1})
        )
    elif test == "standard_failure_in_thread":
        import threading

        from OCC.Core.TopoDS import TopoDS_Shape

        got: list = []

        def work():
            try:
                topods.Face(first_face()[0])
            except Exception as ex:  # noqa: BLE001
                got.append(type(ex).__name__)

        t = threading.Thread(target=work)
        t.start()
        t.join()
        print("RESULT " + json.dumps({"exception_in_worker_thread": got}))
        _ = TopoDS_Shape
    else:
        raise SystemExit(f"unknown test {test}")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "stages":
        mode_stages(sys.argv[2])
    elif mode == "grid":
        mode_grid(int(sys.argv[2]))
    elif mode == "leak":
        mode_leak(sys.argv[2], int(sys.argv[3]), sys.argv[4] if len(sys.argv) > 4 else None)
    elif mode == "life":
        mode_life(sys.argv[2], sys.argv[3])
