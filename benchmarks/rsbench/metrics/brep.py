"""B-Rep validity, topology, watertightness and global geometric properties.

CAx-IF style criterion set (``cax_if_criteria``): volume and surface-area relative
errors below 1 %, centroid offset below 1 mm *or* below 0.1 % of the bounding-box
diagonal (the looser of the two is accepted; both outcomes are reported).
Volume, area and centroid come from exact Gauss integration (``GProp``).

Euler characteristic: ``V - E + F`` over the cell complex of each shell, where
degenerated edges (pole points) are not edges; a sphere gives 2, a torus 0. Genus
``(2 - chi) / 2`` is only reported for closed, manifold shells.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GProp import GProp_GProps
from OCC.Core.ShapeAnalysis import (
    ShapeAnalysis_Edge,
    ShapeAnalysis_FreeBounds,
    ShapeAnalysis_ShapeTolerance,
)
from OCC.Core.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
    TopAbs_WIRE,
)
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import TopoDS_Shape, topods
from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape

from ..occ_utils import bounding_box


def _count(shape: TopoDS_Shape, kind) -> int:
    m = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, kind, m)
    return m.Size()


def _explore(shape: TopoDS_Shape, kind):
    exp = TopExp_Explorer(shape, kind)
    while exp.More():
        yield exp.Current()
        exp.Next()


@dataclass
class ShellTopology:
    faces: int
    edges: int  # non-degenerated
    vertices: int
    euler_characteristic: int
    closed: bool
    free_edges: int
    non_manifold_edges: int
    genus: int | None


@dataclass
class TopologyReport:
    solids: int
    shells: int
    faces: int
    edges: int
    degenerated_edges: int
    vertices: int
    shell_details: list[ShellTopology] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _edge_face_counts(shape: TopoDS_Shape) -> tuple[int, int]:
    """Free edges (one face, not seam) and non-manifold edges (more than two faces)."""
    m = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, m)
    free = nonman = 0
    for i in range(1, m.Size() + 1):
        edge = topods.Edge(m.FindKey(i))
        if BRep_Tool.Degenerated(edge):
            continue
        faces: list = []
        for f in m.FindFromIndex(i):
            if not any(f.IsSame(g) for g in faces):
                faces.append(f)
        if len(faces) == 1 and not ShapeAnalysis_Edge().IsSeam(edge, topods.Face(faces[0])):
            free += 1
        elif len(faces) > 2:
            nonman += 1
    return free, nonman


def topology_counts(shape: TopoDS_Shape) -> TopologyReport:
    edges_all = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_EDGE, edges_all)
    degenerated = sum(
        1
        for i in range(1, edges_all.Size() + 1)
        if BRep_Tool.Degenerated(topods.Edge(edges_all.FindKey(i)))
    )
    report = TopologyReport(
        solids=_count(shape, TopAbs_SOLID),
        shells=_count(shape, TopAbs_SHELL),
        faces=_count(shape, TopAbs_FACE),
        edges=edges_all.Size() - degenerated,
        degenerated_edges=degenerated,
        vertices=_count(shape, TopAbs_VERTEX),
    )
    for sh in _explore(shape, TopAbs_SHELL):
        shell = topods.Shell(sh)
        nf, ne = _count(shell, TopAbs_FACE), _count(shell, TopAbs_EDGE)
        deg = 0
        em = TopTools_IndexedMapOfShape()
        topexp.MapShapes(shell, TopAbs_EDGE, em)
        for i in range(1, em.Size() + 1):
            deg += bool(BRep_Tool.Degenerated(topods.Edge(em.FindKey(i))))
        nv = _count(shell, TopAbs_VERTEX)
        chi = nv - (ne - deg) + nf
        free, nonman = _edge_face_counts(shell)
        closed = bool(BRep_Tool.IsClosed(shell)) and free == 0
        genus = (2 - chi) // 2 if closed and nonman == 0 and (2 - chi) % 2 == 0 else None
        report.shell_details.append(
            ShellTopology(nf, ne - deg, nv, chi, closed, free, nonman, genus)
        )
    return report


@dataclass
class ValidityReport:
    brep_check_valid: bool
    free_wires_closed: int
    free_wires_open: int
    free_edges: int
    non_manifold_edges: int
    watertight: bool
    max_tolerance_mm: float
    avg_tolerance_mm: float
    edges_without_3d_curve: int
    volume_mm3: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _count_wires(compound) -> int:
    if compound is None or compound.IsNull():
        return 0
    return sum(1 for _ in _explore(compound, TopAbs_WIRE))


def validity(shape: TopoDS_Shape) -> ValidityReport:
    """BRepCheck, free bounds, tolerances and edge curve presence."""
    valid = bool(BRepCheck_Analyzer(shape).IsValid())
    fb = ShapeAnalysis_FreeBounds(shape)
    closed_w = _count_wires(fb.GetClosedWires())
    open_w = _count_wires(fb.GetOpenWires())
    free, nonman = _edge_face_counts(shape)
    tol = ShapeAnalysis_ShapeTolerance()
    sae = ShapeAnalysis_Edge()
    no_curve = 0
    em = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_EDGE, em)
    for i in range(1, em.Size() + 1):
        e = topods.Edge(em.FindKey(i))
        if not BRep_Tool.Degenerated(e) and not sae.HasCurve3d(e):
            no_curve += 1
    vol = None
    if _count(shape, TopAbs_SOLID):
        props = GProp_GProps()
        brepgprop.VolumeProperties(shape, props)
        vol = float(props.Mass())
    return ValidityReport(
        brep_check_valid=valid,
        free_wires_closed=closed_w,
        free_wires_open=open_w,
        free_edges=free,
        non_manifold_edges=nonman,
        watertight=free == 0 and nonman == 0 and closed_w + open_w == 0,
        max_tolerance_mm=float(tol.Tolerance(shape, 1)),
        avg_tolerance_mm=float(tol.Tolerance(shape, 0)),
        edges_without_3d_curve=no_curve,
        volume_mm3=vol,
    )


@dataclass
class MassProperties:
    volume_mm3: float
    area_mm2: float
    centroid: tuple[float, float, float]
    diagonal_mm: float


def mass_properties(shape: TopoDS_Shape) -> MassProperties:
    pv, pa = GProp_GProps(), GProp_GProps()
    brepgprop.VolumeProperties(shape, pv)
    brepgprop.SurfaceProperties(shape, pa)
    lo, hi = bounding_box(shape)
    c = pv.CentreOfMass()
    return MassProperties(
        volume_mm3=float(pv.Mass()),
        area_mm2=float(pa.Mass()),
        centroid=(c.X(), c.Y(), c.Z()),
        diagonal_mm=float(np.linalg.norm(hi - lo)),
    )


@dataclass
class PropertyComparison:
    volume_rel_error: float
    area_rel_error: float
    centroid_error_mm: float
    centroid_error_rel_diagonal: float
    criteria: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compare_properties(
    predicted: TopoDS_Shape | MassProperties,
    truth: TopoDS_Shape | MassProperties,
    *,
    volume_tol: float = 0.01,
    area_tol: float = 0.01,
    centroid_abs_mm: float = 1.0,
    centroid_rel_diagonal: float = 0.001,
) -> PropertyComparison:
    p = predicted if isinstance(predicted, MassProperties) else mass_properties(predicted)
    t = truth if isinstance(truth, MassProperties) else mass_properties(truth)
    dv = abs(p.volume_mm3 - t.volume_mm3) / abs(t.volume_mm3)
    da = abs(p.area_mm2 - t.area_mm2) / abs(t.area_mm2)
    dc = float(np.linalg.norm(np.subtract(p.centroid, t.centroid)))
    dc_rel = dc / t.diagonal_mm
    crit = {
        "set": "CAx-IF style geometric validation properties",
        "volume_below_1pct": dv < volume_tol,
        "area_below_1pct": da < area_tol,
        "centroid_below_abs": dc < centroid_abs_mm,
        "centroid_below_rel_diagonal": dc_rel < centroid_rel_diagonal,
        "centroid_ok": dc < centroid_abs_mm or dc_rel < centroid_rel_diagonal,
    }
    crit["all"] = bool(
        crit["volume_below_1pct"] and crit["area_below_1pct"] and crit["centroid_ok"]
    )
    return PropertyComparison(dv, da, dc, dc_rel, crit)
