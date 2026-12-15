"""Fast tests for the Phase 3 runtime probe (evidence about pythonocc runtime behaviour)."""

from __future__ import annotations

import gc
import multiprocessing as mp
import threading
import time

import numpy as np
import pytest
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakeSphere
from OCC.Core.BRepTools import breptools
from OCC.Core.gp import gp_Pnt
from OCC.Core.GProp import GProp_GProps
from OCC.Core.Message import Message_ProgressIndicator, Message_ProgressRange
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Shape, topods
from rsbench.metrics.perf import process_memory
from rsbench.occ_utils import face_map
from runtime_probe import p5_child as P5


def _volume(shape) -> float:
    g = GProp_GProps()
    brepgprop.VolumeProperties(shape, g)
    return g.Mass()


def _fused():
    a = BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), 10).Shape()
    b = BRepPrimAPI_MakeBox(gp_Pnt(3, 3, 3), 12, 12, 12).Shape()
    return BRepAlgoAPI_Fuse(a, b).Shape()


def test_brep_string_roundtrip():
    shp = _fused()
    s = breptools.WriteToString(shp)
    back = breptools.ReadFromString(s)
    assert face_map(back).Size() == face_map(shp).Size()
    assert _volume(back) == pytest.approx(_volume(shp), rel=1e-9)


def test_pythonocc_shape_pickles_via_brep_text():
    import pickle

    shp = _fused()
    back = pickle.loads(pickle.dumps(shp))  # noqa: S301
    assert face_map(back).Size() == face_map(shp).Size()
    assert _volume(back) == pytest.approx(_volume(shp), rel=1e-9)


def test_default_progress_range_is_accepted_and_inactive():
    r = Message_ProgressRange()
    assert not r.IsActive()
    box = BRepPrimAPI_MakeBox(10, 10, 10).Shape()
    assert BRepMesh_IncrementalMesh(box, 0.1, False, 0.5, False).IsDone()
    f = BRepAlgoAPI_Fuse(box, BRepPrimAPI_MakeBox(5, 5, 20).Shape())
    f.Build(Message_ProgressRange())
    assert f.IsDone()


def test_progress_indicator_python_subclass_is_unsupported_here():
    """Probe finding: no constructor, no director. If this ever changes, test cancellation."""
    try:

        class Ind(Message_ProgressIndicator):
            def UserBreak(self):
                return True

        Ind()
    except AttributeError:
        return  # documented behaviour in the probed build
    pytest.skip("Message_ProgressIndicator is subclassable in this build: add cancellation test")


def test_standard_failure_surfaces_as_python_exception_with_message():
    solid = BRepPrimAPI_MakeBox(1, 1, 1).Shape()
    with pytest.raises(TypeError, match="OpenCASCADE Error"):
        topods.Face(solid)


def test_occ_call_holds_the_gil():
    """A 1 ms heartbeat thread is starved while a (single-threaded) OCC mesh call runs."""
    shp = BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), 50).Shape()
    n = [0]
    stop = threading.Event()

    def beat():
        while not stop.is_set():
            time.sleep(0.001)
            n[0] += 1

    th = threading.Thread(target=beat)
    th.start()
    time.sleep(0.05)
    n[0] = 0
    t0 = time.perf_counter()
    BRepMesh_IncrementalMesh(shp, 0.006, False, 0.1, False)
    dt = time.perf_counter() - t0
    stop.set()
    th.join()
    assert dt > 0.2, "workload too small to measure"
    assert n[0] / dt < 0.25 * 700  # idle rate is several hundred per second


def _worker_volume(conn):
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.BRepTools import breptools
    from OCC.Core.GProp import GProp_GProps

    shp = breptools.ReadFromString(conn.recv())
    g = GProp_GProps()
    brepgprop.VolumeProperties(shp, g)
    conn.send(g.Mass())


def test_shape_transfer_to_spawned_worker_via_brep_string():
    shp = _fused()
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    p = ctx.Process(target=_worker_volume, args=(child,))
    p.start()
    parent.send(breptools.WriteToString(shp))
    assert parent.recv() == pytest.approx(_volume(shp), rel=1e-9)
    p.join(30)
    assert p.exitcode == 0


def test_create_destroy_loop_is_leak_free():
    def one():
        shp = _fused()
        BRepMesh_IncrementalMesh(shp, 0.2, False, 0.5, False)
        breptools.ReadFromString(breptools.WriteToString(shp))
        e = TopExp_Explorer(shp, TopAbs_FACE)
        while e.More():
            e.Next()

    series = []
    for _ in range(40):
        one()
        gc.collect()
        series.append(process_memory()["current"] / 2**20)
    assert series[-1] - series[9] < 15.0, series


def test_surface_handle_outlives_shape():
    from OCC.Core.BRep import BRep_Tool

    shp = BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), 10).Shape()
    face = topods.Face(TopExp_Explorer(shp, TopAbs_FACE).Current())
    surf = BRep_Tool.Surface(face)
    del shp, face
    gc.collect()
    _ = [BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), 10).Shape() for _ in range(20)]
    p = surf.Value(0.3, 0.2)
    assert p.Distance(gp_Pnt(0, 0, 0)) == pytest.approx(10.0)


def test_null_shape_is_safe_to_explore():
    e = TopExp_Explorer(TopoDS_Shape(), TopAbs_FACE)
    assert not e.More()


def _cube():
    v = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    q = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    f = np.array([t for a, b, c, d in q for t in ((a, b, c), (a, c, d))], np.int32)
    return v, f


def test_mesh_ops_cube_and_weld_agree():
    v, f = _cube()
    soup = v[f]
    u1, f1 = P5.weld_unique(soup)
    u2, f2 = P5.weld_lexsort(soup)
    assert len(u1) == 8
    assert np.array_equal(u1, u2)
    assert np.array_equal(f1, f2)
    eu, counts, pairs = P5.edge_adjacency(f1, len(u1))
    assert len(eu) == 18
    assert (counts == 2).all()
    assert len(pairs) == 18
    ang, _, area = P5.dihedrals(u1, f1, pairs)
    assert area.sum() == pytest.approx(6.0)
    assert np.isclose(ang, 0.0).sum() == 6  # coplanar pairs within the 6 faces
    assert np.isclose(ang, np.pi / 2).sum() == 12
    assert P5.components(pairs, len(f1)) == 1


def test_binary_stl_numpy_parse(tmp_path):
    from runtime_probe.p5_throughput import write_stl

    v, f = _cube()
    p = tmp_path / "c.stl"
    write_stl(p, v, f)
    soup = P5.read_stl_numpy(str(p))
    assert soup.shape == (12, 3, 3)
    assert np.allclose(np.sort(soup.reshape(-1, 3), axis=0), np.sort(v[f].reshape(-1, 3), axis=0))
