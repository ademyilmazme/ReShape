"""Strict validity checks, topology counts, tolerances and (optional, reported) healing."""

from __future__ import annotations

from collections import Counter

from OCC.Core.BOPAlgo import BOPAlgo_ArgumentAnalyzer
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Check
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GProp import GProp_GProps
from OCC.Core.ShapeAnalysis import ShapeAnalysis_FreeBounds
from OCC.Core.ShapeFix import ShapeFix_Shape
from OCC.Core.TopAbs import (
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
    TopAbs_WIRE,
)
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_IndexedMapOfShape
from rsbench.occ_utils import SURFACE_TYPE_NAMES

_KINDS = {
    "vertices": TopAbs_VERTEX,
    "edges": TopAbs_EDGE,
    "wires": TopAbs_WIRE,
    "faces": TopAbs_FACE,
    "shells": TopAbs_SHELL,
    "solids": TopAbs_SOLID,
}


def _map(shape, kind) -> TopTools_IndexedMapOfShape:
    m = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, kind, m)
    return m


def topology_counts(shape) -> dict:
    return {k: _map(shape, t).Size() for k, t in _KINDS.items()}


def tolerances(shape) -> dict:
    """Maximum vertex / edge / face tolerance (``BRep_Tool.Tolerance``)."""
    out = {}
    for name, kind, fn in (
        ("vertex", TopAbs_VERTEX, topods.Vertex),
        ("edge", TopAbs_EDGE, topods.Edge),
        ("face", TopAbs_FACE, topods.Face),
    ):
        m = _map(shape, kind)
        t = [BRep_Tool.Tolerance(fn(m.FindKey(i))) for i in range(1, m.Size() + 1)]
        out[f"{name}_max"] = float(max(t)) if t else 0.0
    return out


def surface_types(shape) -> dict:
    m = _map(shape, TopAbs_FACE)
    c = Counter(
        SURFACE_TYPE_NAMES.get(BRepAdaptor_Surface(topods.Face(m.FindKey(i))).GetType(), "other")
        for i in range(1, m.Size() + 1)
    )
    return dict(c)


def face_types(shape) -> list[str]:
    m = _map(shape, TopAbs_FACE)
    return [
        SURFACE_TYPE_NAMES.get(BRepAdaptor_Surface(topods.Face(m.FindKey(i))).GetType(), "other")
        for i in range(1, m.Size() + 1)
    ]


def brepcheck_statuses(shape) -> dict:
    """``BRepCheck`` statuses other than NoError per entity type (own and in-context)."""
    an = BRepCheck_Analyzer(shape)
    out: Counter = Counter()
    for name, kind in _KINDS.items():
        m = _map(shape, kind)
        for i in range(1, m.Size() + 1):
            sub = m.FindKey(i)
            r = an.Result(sub)
            if r is None:
                continue
            try:
                for s in r.Status():
                    if _status_name(s) != "NoError":
                        out[f"{name}:{_status_name(s)}"] += 1
                r.InitContextIterator()
                while r.MoreShapeInContext():
                    for s in r.StatusOnShape():
                        if _status_name(s) != "NoError":
                            out[f"{name}(in context):{_status_name(s)}"] += 1
                    r.NextShapeInContext()
            except Exception as exc:  # noqa: BLE001 - diagnostics only
                out[f"{name}:status_read_error:{type(exc).__name__}"] += 1
    return dict(out)


def _status_names() -> dict:
    from OCC.Core import BRepCheck as _bc

    return {
        int(getattr(_bc, n)): n[len("BRepCheck_") :]
        for n in dir(_bc)
        if n.startswith("BRepCheck_") and isinstance(getattr(_bc, n), int)
    }


_NAMES: dict = {}


def _status_name(s) -> str:
    if not _NAMES:
        _NAMES.update(_status_names())
    try:
        return _NAMES.get(int(s), str(s))
    except TypeError, ValueError:
        return str(s)


def free_edge_count(shape) -> int:
    """Edges with exactly one adjacent face that are not closed on it (``FreeBounds``)."""
    fb = ShapeAnalysis_FreeBounds(shape, 1e-9, False, False)
    n = 0
    for w in (fb.GetClosedWires(), fb.GetOpenWires()):
        if w is not None and not w.IsNull():
            n += _map(w, TopAbs_EDGE).Size()
    return n


def brepcheck_ok(shape) -> bool:
    return bool(BRepCheck_Analyzer(shape).IsValid())


def volume(shape) -> float:
    p = GProp_GProps()
    brepgprop.VolumeProperties(shape, p)
    return float(p.Mass())


def self_intersection_faces(shape) -> int:
    """Number of self-interference reports of ``BOPAlgo_ArgumentAnalyzer`` (self-intersection
    mode only; the same test as ``BRepAlgoAPI_Check`` without the argument-type test).

    Note: ``BOPAlgo_CheckerSI.HasErrors()`` alone does not report these cases (it stayed False
    on shapes the analyzer flags), so the analyzer is the primary check."""
    an = BOPAlgo_ArgumentAnalyzer()
    an.SetShape1(shape)
    for name in (
        "SetArgumentTypeMode",
        "SetSmallEdgeMode",
        "SetRebuildFaceMode",
        "SetTangentMode",
        "SetMergeVertexMode",
        "SetMergeEdgeMode",
        "SetContinuityMode",
        "SetCurveOnSurfaceMode",
    ):
        getattr(an, name)(False)
    an.SetSelfInterMode(True)
    an.Perform()
    return len(list(an.GetCheckResult()))


def flagged_faces(shape) -> list[int]:
    """1-based indices (``face_map`` order) of the faces the analyzer reports as self-
    interfering."""
    fm = _map(shape, TopAbs_FACE)
    an = BOPAlgo_ArgumentAnalyzer()
    an.SetShape1(shape)
    for name in (
        "SetArgumentTypeMode",
        "SetSmallEdgeMode",
        "SetRebuildFaceMode",
        "SetTangentMode",
        "SetMergeVertexMode",
        "SetMergeEdgeMode",
        "SetContinuityMode",
        "SetCurveOnSurfaceMode",
    ):
        getattr(an, name)(False)
    an.SetSelfInterMode(True)
    an.Perform()
    out = set()
    for r in an.GetCheckResult():
        for s in list(r.GetFaultyShapes1()) + list(r.GetFaultyShapes2()):
            if s.ShapeType() == TopAbs_FACE:
                out.add(fm.FindIndex(s))
    return sorted(out)


def self_intersection_free(shape) -> bool:
    return self_intersection_faces(shape) == 0


def settle_face_tolerances(shape, tau: float, start: float = 3e-3, factor: float = 3.0) -> dict:
    """Reported step: raise the tolerance of faces that the self-interference check flags.

    The check is sensitive to the *face* tolerance (1e-7 on a fresh B-spline face): closed
    B-spline faces of the morph are flagged at face tolerance 1e-7 and pass at about 3e-3 to
    8e-3 mm, edge and vertex tolerances are irrelevant (README). A flagged face gets its
    tolerance multiplied by ``factor`` (from ``start``) up to ``tau``; nothing is raised above
    ``tau``. Returns what was changed so that it cannot be hidden."""
    fm = _map(shape, TopAbs_FACE)
    bld = BRep_Builder()
    flagged = flagged_faces(shape)
    out = {"flagged_initial": len(flagged), "steps": 0, "raised": {}}
    while flagged and out["steps"] < 8:
        progress = False
        for k in flagged:
            f = topods.Face(fm.FindKey(k))
            t0 = BRep_Tool.Tolerance(f)
            t1 = min(tau, max(t0 * factor, start))
            if t1 > t0 * (1 + 1e-12):
                bld.UpdateFace(f, t1)
                out["raised"][str(k)] = t1
                progress = True
        out["steps"] += 1
        if not progress:
            break
        flagged = flagged_faces(shape)
    out["flagged_final"] = len(flagged)
    out["face_tol_max"] = max(
        [BRep_Tool.Tolerance(topods.Face(fm.FindKey(i))) for i in range(1, fm.Size() + 1)] or [0.0]
    )
    return out


def self_intersection_free_api(shape) -> bool:
    """``BRepAlgoAPI_Check`` (self-interference and argument type), reported next to the
    primary one; it also flags the exact ``NurbsConvert`` of a sphere (see README)."""
    return bool(BRepAlgoAPI_Check(shape, False, True).IsValid())


def shell_report(shape) -> dict:
    shells = _map(shape, TopAbs_SHELL)
    closed = [
        bool(BRep_Tool.IsClosed(topods.Shell(shells.FindKey(i))))
        for i in range(1, shells.Size() + 1)
    ]
    return {"n_shells": shells.Size(), "closed": closed}


def strict_report(
    shape, ref_counts: dict, tau: float, ref_tol_max: float = 0.0, n_si: int | None = None
) -> dict:
    """All success criteria of the probe (see README) plus diagnostics."""
    counts = topology_counts(shape)
    tol = tolerances(shape)
    valid = bool(BRepCheck_Analyzer(shape).IsValid())
    sh = shell_report(shape)
    free = free_edge_count(shape)
    vol = volume(shape)
    rep = {
        "counts": counts,
        "tolerances": tol,
        "brepcheck_valid": valid,
        "n_shells": sh["n_shells"],
        "shell_closed": bool(sh["closed"] and all(sh["closed"])),
        "free_edges": free,
        "n_solids": counts["solids"],
        "volume": vol,
        "counts_equal": counts == ref_counts,
        "tol_max": max(tol["edge_max"], tol["vertex_max"]),
        "tol_within_tau": max(tol["edge_max"], tol["vertex_max"], tol["face_max"]) <= tau,
        "tol_growth_vs_ref": max(tol["edge_max"], tol["vertex_max"]) - ref_tol_max,
    }
    ok_solid = bool(valid and free == 0 and vol > 0)
    if n_si is None and ok_solid:
        n_si = self_intersection_faces(shape)
    rep["self_intersection_reports"] = n_si
    rep["self_intersection_free"] = None if n_si is None else n_si == 0
    rep["topology_success"] = bool(
        valid
        and rep["n_shells"] == 1
        and rep["shell_closed"]
        and free == 0
        and rep["n_solids"] == 1
        and vol > 0
        and rep["counts_equal"]
    )
    rep["strict_success"] = bool(
        rep["topology_success"] and rep["self_intersection_free"] and rep["tol_within_tau"]
    )
    if not valid:
        rep["brepcheck_statuses"] = brepcheck_statuses(shape)
    return rep


def heal(shape, ref_counts: dict, precision: float | None = None) -> tuple[object, dict]:
    """``ShapeFix_Shape`` as a reported step: topology counts before/after, flagged if changed."""
    before = topology_counts(shape)
    tol_before = tolerances(shape)
    fx = ShapeFix_Shape(shape)
    if precision is not None:
        fx.SetPrecision(precision)
    fx.Perform()
    out = fx.Shape()
    after = topology_counts(out)
    tol_after = tolerances(out)
    rep = {
        "counts_before": before,
        "counts_after": after,
        "topology_changed": after != before,
        "differs_from_reference": after != ref_counts,
        "tol_before": tol_before,
        "tol_after": tol_after,
        "tol_growth": max(tol_after["edge_max"], tol_after["vertex_max"])
        - max(tol_before["edge_max"], tol_before["vertex_max"]),
    }
    return out, rep


def diagnose_shape(shape) -> dict:
    """Entity-type classification of the edges that fail ``BRepCheck`` or are free.

    Used on the face-rebuild + sewing output of ``morphing.assemble`` (E8) to attribute failures
    to seam edges (closed on a face), degenerate edges, edges next to analytic faces and
    edges on periodic (closed) surfaces."""
    an = BRepCheck_Analyzer(shape)
    ancestors = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, ancestors)
    em = _map(shape, TopAbs_EDGE)

    def classify(e) -> dict:
        faces = [topods.Face(f) for f in ancestors.FindFromKey(e)]
        kinds = [BRepAdaptor_Surface(f).GetType() for f in faces]
        names = [SURFACE_TYPE_NAMES.get(k, "other") for k in kinds]
        periodic = False
        for f in faces:
            s = BRep_Tool.Surface(f)
            periodic = periodic or bool(s.IsUClosed() or s.IsVClosed())
        return {
            "seam": any(BRep_Tool.IsClosed(e, f) for f in faces),
            "degenerate": bool(BRep_Tool.Degenerated(e)),
            "analytic_neighbour": any(
                n in ("plane", "cylinder", "cone", "sphere", "torus") for n in names
            ),
            "periodic_face": periodic,
            "n_faces": len(faces),
            "tol": float(BRep_Tool.Tolerance(e)),
        }

    bad = Counter()
    n_bad = 0
    for i in range(1, em.Size() + 1):
        e = topods.Edge(em.FindKey(i))
        r = an.Result(e)
        failing = False
        if r is not None:
            failing = any(_status_name(s) != "NoError" for s in r.Status())
            r.InitContextIterator()
            while r.MoreShapeInContext():
                failing = failing or any(_status_name(s) != "NoError" for s in r.StatusOnShape())
                r.NextShapeInContext()
        c = classify(e)
        if failing:
            n_bad += 1
            for key in ("seam", "degenerate", "analytic_neighbour", "periodic_face"):
                bad[key] += int(c[key])
            bad["tol_over_1mm"] += int(c["tol"] > 1.0)
    free = Counter()
    n_free = 0
    for i in range(1, em.Size() + 1):
        e = topods.Edge(em.FindKey(i))
        faces = list(ancestors.FindFromKey(e))
        if (
            len(faces) == 1
            and not BRep_Tool.IsClosed(e, topods.Face(faces[0]))
            and not BRep_Tool.Degenerated(e)
        ):
            n_free += 1
            c = classify(e)
            for key in ("analytic_neighbour", "periodic_face"):
                free[key] += int(c[key])
            free["tol_over_1mm"] += int(c["tol"] > 1.0)
    return {
        "edges_failing_brepcheck": n_bad,
        "failing_edge_types": dict(bad),
        "free_edges": n_free,
        "free_edge_types": dict(free),
        "statuses": brepcheck_statuses(shape),
        "tolerances": tolerances(shape),
        "shape_type": str(shape.ShapeType()),
    }
