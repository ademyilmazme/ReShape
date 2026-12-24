"""Kernel-side measurements for the strict solid predicate S1-S3, S5, S6 (architecture 06 s1).

These functions return plain data; the decisions (limits, issue codes) belong to
``reshape.validation.strict``. S4 lives in ``selfint``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from OCC.Core import BRepCheck as _bc
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepClass3d import BRepClass3d_SolidClassifier
from OCC.Core.gp import gp_Pnt
from OCC.Core.ShapeAnalysis import ShapeAnalysis_FreeBounds
from OCC.Core.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_OUT,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
    TopAbs_WIRE,
)
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape

from .guard import occ_guard
from .queries import MASS_EPS, bounding_box, volume_precision
from .shapes import ShapeHandle
from .shells import loose_shells, sheets

_KINDS = {
    "vertex": TopAbs_VERTEX,
    "edge": TopAbs_EDGE,
    "wire": TopAbs_WIRE,
    "face": TopAbs_FACE,
    "shell": TopAbs_SHELL,
    "solid": TopAbs_SOLID,
}
_LETTER = {"vertex": "V", "edge": "E", "face": "F", "shell": "SH", "solid": "SO", "wire": "W"}
POINT_MM = 1e-5  # an edge that reaches no farther than this is a point, its ends one corner


def _map(shape, kind) -> TopTools_IndexedMapOfShape:
    m = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, kind, m)
    return m


def _status_names() -> dict[int, str]:
    return {
        int(getattr(_bc, n)): n[len("BRepCheck_") :]
        for n in dir(_bc)
        if n.startswith("BRepCheck_") and isinstance(getattr(_bc, n), int)
    }


_NAMES: dict[int, str] = {}


def _name(status) -> str:
    if not _NAMES:
        _NAMES.update(_status_names())
    return _NAMES.get(int(status), str(status))


# -- S1 ----------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class AnalyzerReport:
    valid: bool
    #: entity id -> non-NoError statuses (own and in context); empty when valid
    statuses: dict[str, tuple[str, ...]]


def _memo(handle: ShapeHandle, key: str, compute):
    """``compute()`` once per handle (its shape does not change once wrapped: ``shapes``)."""
    if key not in handle.cache:
        handle.cache[key] = compute()
    return handle.cache[key]


def analyzer_report(handle: ShapeHandle) -> AnalyzerReport:
    """``BRepCheck_Analyzer.IsValid()`` plus per-entity statuses when it fails (once per
    handle)."""
    return _memo(handle, "analyzer", lambda: _analyzer_report(handle))


def _analyzer_report(handle: ShapeHandle) -> AnalyzerReport:
    with occ_guard("brep_check"):
        # in one thread: with several the answer varies where edges are B-splines. The copy of a
        # split cylinder is valid, and 22 of 3600 checks of it said that it is not
        an = BRepCheck_Analyzer(handle.shape, True, False)
        valid = bool(an.IsValid())
        found: dict[str, list[str]] = {}
        if not valid:
            for kind_name, kind in _KINDS.items():
                m = _map(handle.shape, kind)
                for i in range(1, m.Size() + 1):
                    sub = m.FindKey(i)
                    res = an.Result(sub)
                    if res is None:
                        continue
                    key = f"{handle.index.prefix}:{_LETTER[kind_name]}{i}"
                    bad = [s for s in (_name(x) for x in res.Status()) if s != "NoError"]
                    res.InitContextIterator()
                    while res.MoreShapeInContext():
                        bad += [
                            f"{s} (in context)"
                            for s in (_name(x) for x in res.StatusOnShape())
                            if s != "NoError"
                        ]
                        res.NextShapeInContext()
                    if bad:
                        found[key] = bad
    return AnalyzerReport(valid, {k: tuple(v) for k, v in found.items()})


def face_status(face) -> tuple[str, ...]:
    """BRepCheck statuses of one face on its own (``()``: valid), e.g.
    ``BadOrientationOfSubshape`` for wires that run the wrong way round its surface."""
    an = BRepCheck_Analyzer(face)
    if an.IsValid():
        return ()
    res = an.Result(face)
    if res is None:
        return ("Invalid",)
    out = [s for s in (_name(x) for x in res.Status()) if s != "NoError"]
    return tuple(out) or ("Invalid",)


# -- S2 ----------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ClosureReport:
    free_edges: tuple[str, ...]  # incidence 1 (from the topology)
    non_manifold_edges: tuple[str, ...]  # incidence > 2
    free_bounds_edge_count: int  # ShapeAnalysis_FreeBounds, independent count
    incidence_histogram: dict[int, int]  # incidence -> number of edges (degenerate excluded)


def closure_report(handle: ShapeHandle) -> ClosureReport:
    """Edge-face incidence from ``TopologyIndex`` (a seam counts twice) and the count of edges
    in the free wires of ``ShapeAnalysis_FreeBounds`` (once per handle)."""
    return _memo(handle, "closure", lambda: _closure_report(handle))


def _closure_report(handle: ShapeHandle) -> ClosureReport:
    idx = handle.index
    free, nonman = [], []
    hist: Counter[int] = Counter()
    for e, faces in enumerate(idx.edge_faces):
        if faces and all(idx.flags[(e, f)].degenerate for f in faces):
            continue
        n = sum(2 if idx.flags[(e, f)].seam else 1 for f in faces)
        hist[n] += 1
        if n == 1 or n == 0:
            free.append(idx.edges[e])
        elif n > 2:
            nonman.append(idx.edges[e])
    with occ_guard("free_bounds"):
        fb = ShapeAnalysis_FreeBounds(handle.shape, 1e-9, False, False)
        count = 0
        for w in (fb.GetClosedWires(), fb.GetOpenWires()):
            if w is not None and not w.IsNull():
                count += _map(w, TopAbs_EDGE).Size()
    return ClosureReport(tuple(free), tuple(nonman), count, dict(sorted(hist.items())))


# -- S3 ----------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class SolidReport:
    n_solids: int
    n_shells: int
    shells_closed: tuple[bool, ...]
    volume_mm3: float  # signed: negative for a reversed solid
    far_point: tuple[float, float, float]
    far_point_outside: bool  # classified OUT by BRepClass3d_SolidClassifier (every solid)
    n_loose: int = 0  # shells that are no walls of cavities but bodies of their own in a solid
    n_sheets: int = 0  # shells that are in no solid, and faces that are in no shell


def solid_report(handle: ShapeHandle, *, volume_eps: float = MASS_EPS) -> SolidReport:
    shp = handle.shape
    solids, shells = _map(shp, TopAbs_SOLID), _map(shp, TopAbs_SHELL)
    with occ_guard("solid_report"):
        closed = tuple(
            bool(BRep_Tool.IsClosed(shells.FindKey(i))) for i in range(1, shells.Size() + 1)
        )
        vol = volume_precision(handle, volume_eps).value
        box = bounding_box(handle)
        far = box.hi + max(box.diagonal, 1.0)
        outside = solids.Size() > 0
        for i in range(1, solids.Size() + 1):
            clf = BRepClass3d_SolidClassifier(topods.Solid(solids.FindKey(i)), gp_Pnt(*far), 1e-7)
            outside = outside and clf.State() == TopAbs_OUT
        loose = sum(loose_shells(solids.FindKey(i)) for i in range(1, solids.Size() + 1))
    return SolidReport(
        solids.Size(), shells.Size(), closed, vol, tuple(float(x) for x in far), outside, loose,
        sheets(shp),
    )  # fmt: skip


# -- S5 ----------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class TopologySignature:
    """Everything S5 compares: counts, ``MapShapes`` ids, adjacency and incidences."""

    counts: dict[str, int]
    faces: tuple[str, ...]
    edges: tuple[str, ...]
    vertices: tuple[str, ...]
    edge_faces: tuple[tuple[int, ...], ...]
    edge_flags: tuple[tuple[tuple[int, bool, bool], ...], ...]  # per edge: (face, seam, degenerate)
    edge_vertices: tuple[tuple[int, ...], ...]  # per edge: sorted 0-based vertex indices
    face_wires: tuple[int, ...]  # wire count per face


def topology_signature(handle: ShapeHandle) -> TopologySignature:
    idx = handle.index
    shp = handle.shape
    with occ_guard("topology_signature"):
        vmap, emap, fmap = _map(shp, TopAbs_VERTEX), _map(shp, TopAbs_EDGE), _map(shp, TopAbs_FACE)
        ev = []
        for i in range(1, emap.Size() + 1):
            vm = _map(emap.FindKey(i), TopAbs_VERTEX)
            ev.append(
                tuple(sorted(vmap.FindIndex(vm.FindKey(k)) - 1 for k in range(1, vm.Size() + 1)))
            )
        fw = []
        for i in range(1, fmap.Size() + 1):
            n = 0
            ex = TopExp_Explorer(fmap.FindKey(i), TopAbs_WIRE)
            while ex.More():
                n += 1
                ex.Next()
            fw.append(n)
    flags = tuple(
        tuple((f, idx.flags[(e, f)].seam, idx.flags[(e, f)].degenerate) for f in faces)
        for e, faces in enumerate(idx.edge_faces)
    )
    return TopologySignature(
        idx.counts, idx.faces, idx.edges, idx.vertices, idx.edge_faces, flags, tuple(ev), tuple(fw)
    )


# -- S6 ----------------------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ToleranceReport:
    vertex_max: float
    edge_max: float
    face_max: float
    vertex_arg: str
    edge_arg: str
    face_arg: str

    @property
    def max_mm(self) -> float:
        return max(self.vertex_max, self.edge_max, self.face_max)


def tolerance_report(handle: ShapeHandle) -> ToleranceReport:
    """Largest vertex, edge and face tolerance (``BRep_Tool.Tolerance``) with the entity id
    (once per handle)."""
    return _memo(handle, "tolerance", lambda: _tolerance_report(handle))


def _tolerance_report(handle: ShapeHandle) -> ToleranceReport:
    out: dict[str, tuple[float, str]] = {}
    with occ_guard("tolerance_report"):
        for name, kind, fn in (
            ("vertex", TopAbs_VERTEX, topods.Vertex),
            ("edge", TopAbs_EDGE, topods.Edge),
            ("face", TopAbs_FACE, topods.Face),
        ):
            m = _map(handle.shape, kind)
            best, arg = 0.0, ""
            for i in range(1, m.Size() + 1):
                t = float(BRep_Tool.Tolerance(fn(m.FindKey(i))))
                if t > best:
                    best, arg = t, f"{handle.index.prefix}:{_LETTER[name]}{i}"
            out[name] = (best, arg)
    return ToleranceReport(
        out["vertex"][0], out["edge"][0], out["face"][0],
        out["vertex"][1], out["edge"][1], out["face"][1],
    )  # fmt: skip


def genus(handle: ShapeHandle) -> int | None:
    """The genus of the solid's boundary from the Euler-Poincare formula
    ``V - E + F - (L - F) = 2 (S - G)`` (L: wires, S: shells; degenerate edges at poles and
    apexes not counted, a seam counted once), or ``None`` where the count does not give a whole
    genus (an open or non-manifold shape). Once per handle (Analysis Situs' check-euler)."""

    def compute():
        idx = handle.index
        n_e = sum(1 for e, fs in enumerate(idx.edge_faces)
                  if not (fs and all(idx.flags[(e, f)].degenerate for f in fs)))  # fmt: skip
        n_v, n_f = len(idx.vertices), len(idx.faces)
        n_l, n_s = _map(handle.shape, TopAbs_WIRE).Size(), _map(handle.shape, TopAbs_SHELL).Size()
        chi = n_v - n_e + n_f - (n_l - n_f)
        if n_s == 0 or chi % 2:
            return None
        g = n_s - chi // 2
        return g if g >= 0 else None

    return _memo(handle, "genus", compute)


def entity_tolerances(handle: ShapeHandle) -> dict[str, float]:
    """``BRep_Tool.Tolerance`` of every vertex, edge and face by entity id (S6 vs a reference)."""
    out: dict[str, float] = {}
    with occ_guard("entity_tolerances"):
        for name, kind, fn in (
            ("vertex", TopAbs_VERTEX, topods.Vertex),
            ("edge", TopAbs_EDGE, topods.Edge),
            ("face", TopAbs_FACE, topods.Face),
        ):
            m = _map(handle.shape, kind)
            for i in range(1, m.Size() + 1):
                out[f"{handle.index.prefix}:{_LETTER[name]}{i}"] = float(
                    BRep_Tool.Tolerance(fn(m.FindKey(i)))
                )
    return out


def far_point_of(handle: ShapeHandle) -> np.ndarray:
    box = bounding_box(handle)
    return box.hi + max(box.diagonal, 1.0)


def face_vertices(handle: ShapeHandle, k: int) -> tuple[int, ...]:
    """0-based vertex indices (``vertex_positions`` order) of face ``k`` (0-based)."""
    with occ_guard("face_vertices"):
        return handle.index.vertices_of(handle.index.face(handle.index.faces[k]))


def vertex_positions(handle: ShapeHandle) -> np.ndarray:
    """Vertex coordinates (n, 3) in ``TopExp.MapShapes`` order (the ``TopologyIndex`` order)."""
    with occ_guard("vertex_positions"):
        m = _map(handle.shape, TopAbs_VERTEX)
        return np.array(
            [BRep_Tool.Pnt(topods.Vertex(m.FindKey(i))).Coord() for i in range(1, m.Size() + 1)]
        ).reshape(-1, 3)


class Corners(NamedTuple):
    """The vertices of a shape, those together that nothing can tell apart."""

    of: np.ndarray  # per vertex (``vertex_positions`` order) the first one of its corner
    points: frozenset[int]  # 0-based edges that reach no farther than ``POINT_MM``


def corners(handle: ShapeHandle) -> Corners:
    """The corners of a shape: the vertices joined by edges that reach no farther than ``POINT_MM``
    are one, unless a chain of them reaches farther. Faces that end at such vertices meet there,
    though they share none. Once per handle."""

    def compute() -> Corners:
        X, points = vertex_positions(handle), {}
        with occ_guard("corners"):
            m = _map(handle.shape, TopAbs_EDGE)
            for i in range(1, m.Size() + 1):
                edge = topods.Edge(m.FindKey(i))
                a, b = topexp.FirstVertex(edge), topexp.LastVertex(edge)
                if a.IsNull() or b.IsNull() or a.IsSame(b) or BRep_Tool.Degenerated(edge):
                    continue
                p = BRep_Tool.Pnt(a)
                if p.Distance(BRep_Tool.Pnt(b)) > POINT_MM:
                    continue
                c = BRepAdaptor_Curve(edge)
                at = np.linspace(c.FirstParameter(), c.LastParameter(), 9)
                if max(c.Value(float(t)).Distance(p) for t in at) <= POINT_MM:
                    points[i - 1] = handle.index.vertices_of(edge)
        of = np.arange(len(X))
        for ends in points.values():
            a, b = sorted(of[list(ends)])
            of[of == b] = a
        for v in {int(of[a]) for a, _ in points.values()}:
            own = np.flatnonzero(of == v)
            if np.linalg.norm(X[own] - X[v], axis=1).max() > POINT_MM:  # a chain of them
                of[own] = own
        return Corners(of, frozenset(e for e, (a, b) in points.items() if of[a] == of[b]))

    return _memo(handle, "corners", compute)
