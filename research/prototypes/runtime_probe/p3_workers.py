"""Worker entry points with no heavy module-level imports (keeps spawn start-up honest)."""

from __future__ import annotations

import time


def bare(conn):
    conn.send(time.perf_counter())


def numpy_only(conn):
    import numpy  # noqa: F401

    conn.send(time.perf_counter())


def occ(conn):
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse  # noqa: F401
    from OCC.Core.BRepCheck import BRepCheck_Analyzer  # noqa: F401
    from OCC.Core.BRepGProp import brepgprop  # noqa: F401
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh  # noqa: F401
    from OCC.Core.BRepTools import breptools  # noqa: F401
    from OCC.Core.STEPControl import STEPControl_Reader  # noqa: F401

    conn.send(time.perf_counter())


def occ_plus_stack(conn):
    occ(type("C", (), {"send": staticmethod(lambda x: None)})())
    import numpy  # noqa: F401
    import scipy.spatial  # noqa: F401
    import trimesh  # noqa: F401

    conn.send(time.perf_counter())


def occ_first_ops(conn):
    """Imports plus one tiny meshing + Boolean (first-call costs, e.g. lazy initialisation)."""
    occ(type("C", (), {"send": staticmethod(lambda x: None)})())
    from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeBox

    a = BRepPrimAPI_MakeBox(10, 10, 10).Shape()
    BRepAlgoAPI_Fuse(a, BRepPrimAPI_MakeBox(5, 5, 20).Shape())
    BRepMesh_IncrementalMesh(a, 0.1, False, 0.5, False)
    conn.send(time.perf_counter())


def echo(conn):
    """Warm worker answering trivial requests (round-trip latency)."""
    conn.send("ready")
    while True:
        m = conn.recv()
        if m is None:
            return
        conn.send(m)
