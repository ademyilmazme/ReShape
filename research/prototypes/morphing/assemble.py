"""Attempt to rebuild a B-Rep from the morphed faces (face rebuild + sewing).

Each morphed face gets the new surface and the trimming curves of the nominal face in the
fixed ``(u, v)`` space (material points keep their parameters). 3D edge curves are rebuilt from
the pcurves and the faces are sewn with a tolerance. This is a best-effort step: validity is
reported, never assumed.
"""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeSolid,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Sewing,
)
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepLib import breplib
from OCC.Core.Geom import (
    Geom_ConicalSurface,
    Geom_CylindricalSurface,
    Geom_Plane,
    Geom_SphericalSurface,
    Geom_ToroidalSurface,
)
from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pnt
from OCC.Core.ShapeFix import ShapeFix_Face, ShapeFix_Shape
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL, TopAbs_WIRE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Compound, topods
from rsbench.metrics import brep as brep_metrics
from rsbench.occ_utils import face_map

from .morph import MorphResult
from .nurbs import patch_to_geom


def _analytic_surface(kind: str, prm: dict):
    ax = gp_Ax3(gp_Pnt(*prm["O"].tolist()), gp_Dir(*prm["z"].tolist()), gp_Dir(*prm["x"].tolist()))
    if kind == "plane":
        return Geom_Plane(ax)
    if kind == "cylinder":
        return Geom_CylindricalSurface(ax, float(prm["R"]))
    if kind == "cone":
        return Geom_ConicalSurface(ax, float(prm["alpha"]), float(abs(prm["R"])))
    if kind == "sphere":
        return Geom_SphericalSurface(ax, float(prm["R"]))
    return Geom_ToroidalSurface(ax, float(prm["R"]), float(prm["r"]))


def _rebuild_face(old_face, new_surface, tol: float):
    """New face on ``new_surface`` with the pcurves of ``old_face``."""
    wires = []
    exp = TopExp_Explorer(old_face, TopAbs_WIRE)
    while exp.More():
        w = topods.Wire(exp.Current())
        mk = BRepBuilderAPI_MakeWire()
        ee = TopExp_Explorer(w, TopAbs_EDGE)
        seen = set()
        while ee.More():
            e = topods.Edge(ee.Current())
            ee.Next()
            key = e.__hash__()
            if key in seen:
                continue  # seam edge appears twice in the wire; added once with both pcurves
            seen.add(key)
            if BRep_Tool.Degenerated(e):
                continue
            pc, a, b = BRep_Tool.CurveOnSurface(e, old_face)
            me = BRepBuilderAPI_MakeEdge(pc, new_surface, a, b)
            if not me.IsDone():
                raise RuntimeError("edge from pcurve failed")
            edge = me.Edge()
            seam = BRep_Tool.IsClosed(e, old_face)
            if seam:
                pc2, _, _ = BRep_Tool.CurveOnSurface(topods.Edge(e.Reversed()), old_face)
                BRep_Builder().UpdateEdge(edge, pc, pc2, new_surface, TopLoc_Location(), tol)
            breplib.BuildCurves3d(edge, tol)
            mk.Add(edge)
            if seam:
                mk.Add(topods.Edge(edge.Reversed()))
        wires.append(mk.Wire())
        exp.Next()
    if not wires:
        raise RuntimeError("face without wires")
    mf = BRepBuilderAPI_MakeFace(new_surface, wires[0], True)
    for w in wires[1:]:
        mf.Add(w)
    face = mf.Face()
    fx = ShapeFix_Face(face)
    fx.SetPrecision(tol)
    fx.FixMissingSeamMode = True
    fx.Perform()
    return fx.Face()


def assemble(res: MorphResult, sew_tol: float) -> tuple[object | None, dict]:
    """Rebuild faces, sew, try to make a solid. Returns ``(shape or None, report)``."""
    fm = face_map(res.conv)
    rep: dict = {"faces_total": len(res.faces), "faces_rebuilt": 0, "errors": []}
    new_faces = []
    for fs in res.faces:
        old = topods.Face(fm.FindKey(fs.idx + 1))
        try:
            if fs.kind == "nurbs":
                surf = patch_to_geom(fs.patch0, fs.poles1)
            elif fs.kind == "analytic":
                surf = _analytic_surface(fs.fit.kind, fs.fit.refit)
            else:
                surf = patch_to_geom(fs.patch0)
            new_faces.append(_rebuild_face(old, surf, sew_tol))
            rep["faces_rebuilt"] += 1
        except Exception as exc:  # noqa: BLE001 - report every kind of kernel failure
            rep["errors"].append(f"face {fs.idx + 1}: {str(exc)[:80]}")
    if rep["faces_rebuilt"] < len(res.faces):
        rep["status"] = "face_rebuild_failed"
        return None, rep
    sew = BRepBuilderAPI_Sewing(sew_tol)
    for f in new_faces:
        sew.Add(f)
    sew.Perform()
    sewn = sew.SewedShape()
    rep["free_edges_after_sewing"] = sew.NbFreeEdges()
    rep["multiple_edges"] = sew.NbMultipleEdges()
    shell = None
    exp = TopExp_Explorer(sewn, TopAbs_SHELL)
    if exp.More():
        shell = topods.Shell(exp.Current())
    shape = sewn
    if shell is not None and rep["free_edges_after_sewing"] == 0:
        ms = BRepBuilderAPI_MakeSolid(shell)
        if ms.IsDone():
            shape = ms.Solid()
    fx = ShapeFix_Shape(shape)
    fx.Perform()
    shape = fx.Shape()
    rep["valid_brepcheck"] = bool(BRepCheck_Analyzer(shape).IsValid())
    try:
        v = brep_metrics.validity(shape)
        rep["validity"] = v.to_dict()
    except Exception as exc:  # noqa: BLE001
        rep["validity_error"] = str(exc)[:80]
    rep["status"] = (
        "valid" if rep["valid_brepcheck"] and rep["free_edges_after_sewing"] == 0 else "invalid"
    )
    return shape, rep


_ = (np, TopAbs_FACE, TopoDS_Compound, BRep_Builder)
