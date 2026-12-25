"""B-Rep facts for parametric feature recognition (``recon.parametric``), and defeaturing.

``describe_solid`` reads, per face, the analytic surface (``read_primitive``), a point inside
the face with the solid's outward normal there, and the ordered wires (outer first, each with
the vertex at the start of every edge); per edge, the curve type, points along it, the
adjacent faces and the largest angle between the two faces' outward normals along it (0 for a
tangent edge). ``defeature`` removes faces with ``BRepAlgoAPI_Defeaturing`` (the neighbouring
faces are extended to close the gap) and returns the result only when it is one valid solid,
built without warnings, whose volume change the removed faces' region can hold
(``confined_change``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d, BRepAdaptor_Surface
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Defeaturing
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepLProp import BRepLProp_SLProps
from OCC.Core.BRepTools import BRepTools_WireExplorer, breptools
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.GeomAbs import GeomAbs_Circle, GeomAbs_Line
from OCC.Core.gp import gp_Pnt2d
from OCC.Core.GProp import GProp_GProps
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_IN, TopAbs_REVERSED, TopAbs_SOLID, TopAbs_WIRE
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import topods
from OCC.Core.TopTools import TopTools_IndexedMapOfShape, TopTools_ListOfShape

from .analytic import read_primitive
from .checks import analyzer_report
from .guard import LOST, announced, occ_guard
from .shapes import ShapeHandle


@dataclass(frozen=True, slots=True)
class FaceGeom:
    index: int
    kind: str  # plane, cylinder, cone, sphere, torus or other
    frame: dict[str, Any]  # O, z, x and R / alpha / r (``read_primitive``); {} for other
    point: np.ndarray  # a point inside the face
    normal: np.ndarray  # the solid's outward unit normal there
    area: float
    edges: tuple[int, ...]
    wires: tuple[tuple[int, ...], ...]  # ordered edge indices, outer wire first
    wire_vertices: tuple[np.ndarray, ...]  # per wire (k, 3): vertex at the start of edge k


@dataclass(frozen=True, slots=True)
class EdgeGeom:
    index: int
    faces: tuple[int, ...]
    kind: str  # line, circle or other
    points: np.ndarray  # (n, 3) along the edge, ends included
    degenerate: bool
    seam: bool  # closed on one of its faces
    normal_angle_deg: float  # largest angle between the two outward normals; nan if not 2 faces
    normals: tuple[np.ndarray | None, ...]  # per adjacent face: (3, 3) normals at 20/50/80 %


def _uv_normal(surf: BRepAdaptor_Surface, u: float, v: float, flip: bool):
    props = BRepLProp_SLProps(surf, u, v, 1, 1e-9)
    if not props.IsNormalDefined():
        return None
    n = np.array(props.Normal().Coord())
    return -n if flip else n


def _inside_point(face, surf: BRepAdaptor_Surface, flip: bool) -> tuple[np.ndarray, np.ndarray]:
    u0, u1, v0, v1 = breptools.UVBounds(face)
    cls = BRepTopAdaptor_FClass2d(face, 1e-9)
    grid = [(0.5, 0.5)] + [
        (a, b) for a in np.linspace(0.05, 0.95, 7) for b in np.linspace(0.05, 0.95, 7)
    ]
    for a, b in grid:
        u, v = u0 + a * (u1 - u0), v0 + b * (v1 - v0)
        if cls.Perform(gp_Pnt2d(u, v)) == TopAbs_IN:
            n = _uv_normal(surf, u, v, flip)
            if n is not None:
                return np.array(surf.Value(u, v).Coord()), n
    u, v = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    n = _uv_normal(surf, u, v, flip)
    return np.array(surf.Value(u, v).Coord()), (np.zeros(3) if n is None else n)


def _edge_points(edge, n: int) -> np.ndarray:
    c = BRepAdaptor_Curve(edge)
    a, b = c.FirstParameter(), c.LastParameter()
    return np.array([c.Value(t).Coord() for t in np.linspace(a, b, n)])


def _edge_normals(edge, face) -> np.ndarray | None:
    """Outward normals of ``face`` at 20, 50 and 80 % of ``edge`` (``None`` if undefined)."""
    if BRep_Tool.CurveOnSurface(edge, face)[0] is None:  # damaged; to go on would end the process
        return None
    c = BRepAdaptor_Curve2d(edge, face)
    surf = BRepAdaptor_Surface(face)
    rev = face.Orientation() == TopAbs_REVERSED
    out = []
    for s in (0.2, 0.5, 0.8):
        p = c.Value(c.FirstParameter() + s * (c.LastParameter() - c.FirstParameter()))
        n = _uv_normal(surf, p.X(), p.Y(), rev)
        if n is None:
            return None
        out.append(n)
    return np.array(out)


def describe_solid(
    handle: ShapeHandle, n_edge_points: int = 9
) -> tuple[list[FaceGeom], list[EdgeGeom]]:
    """Faces and edges of ``handle`` in ``TopologyIndex`` order (see the module docstring)."""
    idx = handle.index
    emap = idx._maps["E"]
    faces: list[FaceGeom] = []
    edges: list[EdgeGeom] = []
    with occ_guard("describe_solid"):
        for k, fid in enumerate(idx.faces):
            face = idx.face(fid)
            prim = read_primitive(face)
            flip = face.Orientation() == TopAbs_REVERSED
            surf = BRepAdaptor_Surface(face)
            p, n = _inside_point(face, surf, flip)
            props = GProp_GProps()
            brepgprop.SurfaceProperties(face, props)
            outer = breptools.OuterWire(face)
            wires, verts = [], []
            exp = TopExp_Explorer(face, TopAbs_WIRE)
            while exp.More():
                w = topods.Wire(exp.Current())
                ids, vs = [], []
                we = BRepTools_WireExplorer(w, face)
                while we.More():
                    ids.append(emap.FindIndex(we.Current()) - 1)
                    vs.append(BRep_Tool.Pnt(we.CurrentVertex()).Coord())
                    we.Next()
                item = (tuple(ids), np.array(vs, float).reshape(-1, 3))
                if not outer.IsNull() and w.IsSame(outer):
                    wires.insert(0, item[0])
                    verts.insert(0, item[1])
                else:
                    wires.append(item[0])
                    verts.append(item[1])
                exp.Next()
            faces.append(
                FaceGeom(
                    k,
                    prim[0] if prim else "other",
                    prim[1] if prim else {},
                    p,
                    n,
                    props.Mass(),
                    tuple(sorted({e for w in wires for e in w})),
                    tuple(wires),
                    tuple(verts),
                )
            )
        for j in range(len(idx.edges)):
            edge = topods.Edge(emap.FindKey(j + 1))
            fs = idx.edge_faces[j]
            deg = bool(BRep_Tool.Degenerated(edge))
            seam = any(idx.flags[(j, f)].seam for f in fs)
            kind = "other"
            if not deg:
                t = BRepAdaptor_Curve(edge).GetType()
                kind = {GeomAbs_Line: "line", GeomAbs_Circle: "circle"}.get(t, "other")
            if deg:
                pts = np.repeat([BRep_Tool.Pnt(topexp.FirstVertex(edge)).Coord()], n_edge_points, 0)
            else:
                pts = _edge_points(edge, n_edge_points)
            normals: list[np.ndarray | None] = [None] * len(fs)
            if not deg:
                for q, f in enumerate(fs):
                    try:  # faces of the index map keep their orientation in the solid
                        normals[q] = _edge_normals(edge, idx.face(idx.faces[f]))
                    except RuntimeError:
                        normals[q] = None
            ang = math.nan
            if len(fs) == 2 and not seam and normals[0] is not None and normals[1] is not None:
                c = np.clip(np.einsum("ij,ij->i", normals[0], normals[1]), -1.0, 1.0)
                ang = float(np.degrees(np.arccos(c)).max())
            edges.append(EdgeGeom(j, fs, kind, pts, deg, seam, ang, tuple(normals)))
    return faces, edges


CHANGE_BOX_MARGIN = 0.1  # the removed faces' box grows by this share of its diagonal per side


VOLUME_NOISE = 1e-7  # share of the volume below which a volume change has no sign


def confined_change(
    before: ShapeHandle, faces: list[int] | tuple[int, ...], after: ShapeHandle,
    sign: int = 0,
) -> tuple[bool, str]:
    """Whether ``after`` (``before`` with ``faces`` removed and the gap closed) changes the
    volume by no more than the box round the removed faces can hold. A neighbour extended
    over the gap can wrap round its periodic surface (a pad's wall turning into a full
    cylinder through the part) and give a valid solid that adds or removes far more material
    than the gap holds (the guard of Analysis Situs' ``asiAlgo_SuppressHard``, BSD-3). The
    box comes from the faces' geometry, not a mesh. ``sign`` (+1, -1): the volume must grow
    (a depression removed: its rim is convex) or shrink (a protrusion removed: its rim is
    concave), beyond the integration noise (Analysis Situs' corpus: valid solids with the
    material added on the wrong side). ``(False, reason)`` also when a volume cannot be
    computed: the result is then unverified."""
    if not faces:
        return True, ""
    idx = before.index
    try:
        with occ_guard("confined_change"):
            box = Bnd_Box()
            for k in faces:
                brepbndlib.Add(idx.face(idx.faces[k]), box, False)
            if box.IsVoid():
                return True, ""
            box.Enlarge(CHANGE_BOX_MARGIN * math.sqrt(box.SquareExtent()))
            x0, y0, z0, x1, y1, z1 = box.Get()
            held = (x1 - x0) * (y1 - y0) * (z1 - z0)
            vols = []
            for shp in (before.shape, after.shape):
                props = GProp_GProps()
                brepgprop.VolumeProperties(shp, props, 1e-6, False, False)
                vols.append(float(props.Mass()))
    except Exception as exc:  # noqa: BLE001 - no volume: the change is unverified
        return False, f"the volume change could not be measured ({type(exc).__name__})"
    v0, v1 = vols
    if v0 > 0.0 and (v1 <= 0.0 or abs(v1 - v0) > held):
        return False, (f"the volume would change from {v0:.6g} to {v1:.6g} mm3, more than the "
                       f"region of the removed faces can hold ({held:.4g} mm3)")  # fmt: skip
    if sign and (v1 - v0) * sign < -VOLUME_NOISE * abs(v0):
        want = "grow" if sign > 0 else "shrink"
        return False, (f"the volume would change from {v0:.6g} to {v1:.6g} mm3; removing faces "
                       f"with this rim should make it {want}")  # fmt: skip
    return True, ""


def defeature(
    handle: ShapeHandle, faces: list[int] | tuple[int, ...], sign: int = 0
) -> tuple[ShapeHandle | None, str]:
    """``handle`` without ``faces`` (0-based), or ``(None, reason)``: one valid solid, built
    without warnings (one is a feature that could not be removed), whose volume changes no
    more than the removed faces' region can hold, in the direction ``sign`` asks for when it is
    given (``confined_change``), with fewer faces than before. The kernel may never come back from
    it (ABC 8122, 79 faces), so it is ``guard.announced``."""
    if not faces:
        return handle, ""
    try:
        with occ_guard("defeature"):
            # on a copy (the same entity order): the Boolean algorithms may raise tolerances
            # of the input's edges and vertices in place
            work = ShapeHandle.from_shape(BRepBuilderAPI_Copy(handle.shape).Shape(),
                                          handle.origin)  # fmt: skip
            idx, size = work.index, GProp_GProps()
            lst = TopTools_ListOfShape()
            for k in faces:
                lst.Append(idx.face(idx.faces[k]))
                brepgprop.SurfaceProperties(idx.face(idx.faces[k]), size)
            name = f"without {sorted(faces)} of {len(idx.faces)} faces, {size.Mass():.8g} mm2"
            df = BRepAlgoAPI_Defeaturing()
            df.SetShape(work.shape)
            df.AddFacesToRemove(lst)
            df.SetRunParallel(False)
            df.SetToFillHistory(False)
            if not announced(name, df.Build):
                return None, LOST
            if not df.IsDone() or df.HasErrors():
                return None, "BRepAlgoAPI_Defeaturing failed"
            if df.HasWarnings():
                return None, "BRepAlgoAPI_Defeaturing warned (a face could not be removed cleanly)"
            shape = df.Shape()
            n_after = TopTools_IndexedMapOfShape()
            topexp.MapShapes(shape, TopAbs_FACE, n_after)
            if n_after.Size() >= len(idx.faces):  # nothing was removed (or faces were split)
                return None, "defeaturing removed no face"
            exp = TopExp_Explorer(shape, TopAbs_SOLID)
            solids = []
            while exp.More():
                solids.append(exp.Current())
                exp.Next()
            if len(solids) != 1:
                return None, f"defeaturing gave {len(solids)} solids"
            out = ShapeHandle.from_shape(solids[0], f"defeatured:{handle.origin}")
    except Exception as exc:  # noqa: BLE001 - any OCC failure means: not removable
        return None, f"{type(exc).__name__}: {exc}"
    if not analyzer_report(out).valid:
        return None, "defeatured solid is not valid"
    ok, why = confined_change(handle, faces, out, sign)
    if not ok:
        return None, why
    return out, ""


__all__ = ["EdgeGeom", "FaceGeom", "confined_change", "defeature", "describe_solid"]
