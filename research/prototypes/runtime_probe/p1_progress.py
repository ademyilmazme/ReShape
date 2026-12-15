"""Q1 + Q6: progress / cancellation inside OCC calls, and exception behaviour."""

from __future__ import annotations

import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime_probe.common import save  # noqa: E402


def _try(label: str, fn, results: dict) -> object:
    try:
        v = fn()
        results[label] = {"ok": True, "value": repr(v)[:160]}
        return v
    except BaseException as e:  # noqa: BLE001 - probe records everything
        results[label] = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:200]}"}
        return None


def _crash_check(code: str) -> dict:
    """Run code in a throw-away interpreter; report the exit code (crash detection)."""
    import subprocess

    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    return {"exitcode": p.returncode, "crashed": p.returncode not in (0, 1)}


def subclassing() -> dict:
    import OCC.Core.Message as M

    res: dict = {}

    def subclass_and_instantiate():
        class Ind(M.Message_ProgressIndicator):
            def Show(self, scope, force):
                pass

            def UserBreak(self):
                return True

        return Ind()

    _try("subclass_and_instantiate_Message_ProgressIndicator", subclass_and_instantiate, res)
    _try("construct_Message_ProgressIndicator_directly", lambda: M.Message_ProgressIndicator(), res)
    _try("construct_Message_ProgressScope", lambda: M.Message_ProgressScope(), res)
    _try("Message_ProgressIndicator.Start_noargs", lambda: M.Message_ProgressIndicator.Start(), res)
    res["Message_ProgressIndicator.Start(None)"] = _crash_check(
        "from OCC.Core.Message import Message_ProgressIndicator as P; P.Start(None)"
    )
    rng = M.Message_ProgressRange()
    res["default_range"] = {
        "IsActive": bool(rng.IsActive()),
        "UserBreak": bool(rng.UserBreak()),
        "More": bool(rng.More()),
    }
    # any concrete subclass exposed anywhere in OCC.Core?
    import importlib
    import pkgutil

    import OCC.Core as core

    found = []
    for m in pkgutil.iter_modules(core.__path__):
        if m.name.startswith("_") or m.name == "Message":
            continue
        try:
            mod = importlib.import_module(f"OCC.Core.{m.name}")
        except Exception:  # noqa: BLE001, S112
            continue
        for n in dir(mod):
            obj = getattr(mod, n, None)
            if (
                isinstance(obj, type)
                and obj is not M.Message_ProgressIndicator
                and issubclass(obj, M.Message_ProgressIndicator)
            ):
                found.append(f"{m.name}.{n}")
    res["concrete_progress_indicator_subclasses_in_OCC.Core"] = found
    res["has_director_callbacks"] = "swig director not generated for Message_ProgressIndicator"
    return res


def accepts_range() -> dict:
    """Calls that take a (default, inactive) Message_ProgressRange keep working."""
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCC.Core.IMeshTools import IMeshTools_Parameters
    from OCC.Core.Message import Message_ProgressRange
    from OCC.Core.STEPControl import STEPControl_Reader

    from runtime_probe.common import SUBSETS

    res: dict = {}
    box = BRepPrimAPI_MakeBox(10, 10, 10).Shape()
    box2 = BRepPrimAPI_MakeBox(5, 5, 20).Shape()
    r = Message_ProgressRange

    def mesh():
        p = IMeshTools_Parameters()
        p.Deflection = 0.1
        m = BRepMesh_IncrementalMesh(box, p, r())
        return m.IsDone()

    _try("BRepMesh_IncrementalMesh(shape, params, range)", mesh, res)

    def fuse():
        f = BRepAlgoAPI_Fuse(box, box2)
        f.Build(r())
        return f.IsDone()

    _try("BRepAlgoAPI_Fuse.Build(range)", fuse, res)

    def sew():
        s = BRepBuilderAPI_Sewing(1e-6)
        s.Add(box)
        s.Perform(r())
        return s.SewedShape().IsNull()

    _try("BRepBuilderAPI_Sewing.Perform(range)", sew, res)

    def step():
        f = next((SUBSETS / "fusion_seg" / "step").glob("*.stp"))
        rd = STEPControl_Reader()
        rd.ReadFile(str(f))
        return rd.TransferRoots(r())

    _try("STEPControl_Reader.TransferRoots(range)", step, res)
    return res


def exceptions() -> dict:
    """Standard_Failure -> Python exception behaviour (Q6)."""
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox
    from OCC.Core.gp import gp_Pnt
    from OCC.Core.Standard import Standard_Failure
    from OCC.Core.STEPControl import STEPControl_Reader
    from OCC.Core.TopoDS import TopoDS_Shape, topods

    res: dict = {}

    def run(label, fn):
        try:
            v = fn()
            res[label] = {"raised": False, "value": repr(v)[:100]}
        except BaseException as e:  # noqa: BLE001
            res[label] = {
                "raised": True,
                "type": type(e).__name__,
                "mro": [c.__name__ for c in type(e).__mro__],
                "is_Standard_Failure": isinstance(e, Standard_Failure),
                "message": str(e)[:200],
            }

    run(
        "MakeEdge_coincident_points",
        lambda: BRepBuilderAPI_MakeEdge(gp_Pnt(0, 0, 0), gp_Pnt(0, 0, 0)).Edge(),
    )
    run("MakeBox_negative_dims", lambda: BRepPrimAPI_MakeBox(-1, 1, 1).Shape())
    run("topods.Face_of_null_shape", lambda: topods.Face(TopoDS_Shape()))
    run("topods.Face_of_solid", lambda: topods.Face(BRepPrimAPI_MakeBox(1, 1, 1).Shape()))
    run("ReadFile_missing", lambda: STEPControl_Reader().ReadFile("does_not_exist.step"))
    run(
        "breptools.ReadFromString_garbage",
        lambda: __import__("OCC.Core.BRepTools", fromlist=["x"]).breptools.ReadFromString(
            "not a brep"
        ),
    )

    # a Python exception inside a callback cannot be tested (no callbacks); iterate over null
    from OCC.Core.TopExp import TopExp_Explorer

    def explore_null():
        e = TopExp_Explorer(TopoDS_Shape(), 4)
        out = 0
        while e.More():
            out += 1
            e.Next()
        return out

    run("TopExp_Explorer_on_null_shape", explore_null)
    return res


# --- fallback: worker process + terminate ------------------------------------------------


def _worker_mesh(conn):
    # NB: a multiprocessing.Queue feeder thread starves while OCC holds the GIL; use a Pipe.
    t0 = time.perf_counter()
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh

    from runtime_probe.models import sphere

    conn.send(("ready", time.perf_counter() - t0))
    s = sphere(50.0)
    BRepMesh_IncrementalMesh(s, 0.0005, False, 0.02, False)
    conn.send(("done", time.perf_counter() - t0))


def terminate_latency(kill_after_s: float = 1.0, repeats: int = 3) -> dict:
    ctx = mp.get_context("spawn")
    out = []
    for _ in range(repeats):
        parent, child = ctx.Pipe(duplex=False)
        t_spawn = time.perf_counter()
        p = ctx.Process(target=_worker_mesh, args=(child,))
        p.start()
        tag, t_import = parent.recv()
        t_ready = time.perf_counter() - t_spawn
        time.sleep(kill_after_s)
        t0 = time.perf_counter()
        p.terminate()
        p.join()
        t_kill = time.perf_counter() - t0
        finished_before_kill = parent.poll()
        out.append(
            {
                "spawn_to_ready_s": t_ready,
                "terminate_to_joined_s": t_kill,
                "work_finished_before_kill": finished_before_kill,
                "exitcode": p.exitcode,
            }
        )
    return {"kill_after_s": kill_after_s, "runs": out}


def main() -> None:
    data = {
        "subclassing": subclassing(),
        "accepts_default_range": accepts_range(),
        "exceptions": exceptions(),
        "terminate_fallback": terminate_latency(),
    }
    path = save("p1_progress", data)
    import json

    print(json.dumps(data, indent=1)[:6000])
    print("saved", path)


if __name__ == "__main__":
    main()
