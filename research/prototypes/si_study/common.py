"""Small shared helpers: shape IO, entity maps, counts, tolerances, scale."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepTools import breptools
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID, TopAbs_VERTEX
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "benchmarks" / "experiments" / "si_study"
MANIFEST = ROOT / "benchmarks" / "manifests" / "p4_si_study_results.json"


def tmap(shape, kind) -> TopTools_IndexedMapOfShape:
    m = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, kind, m)
    return m


def faces_of(shape) -> list:
    m = tmap(shape, TopAbs_FACE)
    return [topods.Face(m.FindKey(i)) for i in range(1, m.Size() + 1)]


def edges_of(shape) -> list:
    m = tmap(shape, TopAbs_EDGE)
    return [topods.Edge(m.FindKey(i)) for i in range(1, m.Size() + 1)]


def counts(shape) -> dict:
    return {
        "vertices": tmap(shape, TopAbs_VERTEX).Size(),
        "edges": tmap(shape, TopAbs_EDGE).Size(),
        "faces": tmap(shape, TopAbs_FACE).Size(),
        "shells": tmap(shape, TopAbs_SHELL).Size(),
        "solids": tmap(shape, TopAbs_SOLID).Size(),
    }


def max_tolerances(shape) -> dict:
    out = {}
    for name, kind, fn in (
        ("vertex", TopAbs_VERTEX, topods.Vertex),
        ("edge", TopAbs_EDGE, topods.Edge),
        ("face", TopAbs_FACE, topods.Face),
    ):
        m = tmap(shape, kind)
        t = [BRep_Tool.Tolerance(fn(m.FindKey(i))) for i in range(1, m.Size() + 1)]
        out[name] = float(max(t)) if t else 0.0
    return out


def brep_valid(shape) -> bool:
    return bool(BRepCheck_Analyzer(shape).IsValid())


def bbox_diag(shape) -> float:
    b = Bnd_Box()
    brepbndlib.Add(shape, b)
    x0, y0, z0, x1, y1, z1 = b.Get()
    return float(np.linalg.norm([x1 - x0, y1 - y0, z1 - z0]))


def save_shape(shape, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    breptools.Write(shape, str(path))


def load_shape(path: Path) -> TopoDS_Shape:
    s = TopoDS_Shape()
    if not breptools.Read(s, str(path), BRep_Builder()):
        raise OSError(f"cannot read {path}")
    return s


class Timer:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.s = time.perf_counter() - self.t0
