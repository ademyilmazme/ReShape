"""Area samples of every face: points on the exact surfaces with their outward normals.

The tessellation alone does not cover face interiors (a plane is meshed from its boundary
vertices only, a cylinder along its rulings). Each tessellation triangle is subdivided on a
barycentric grid to the requested spacing and every new point is projected onto its face's
surface, starting from the (u, v) between those the mesher gave the triangle's corners; the normal
is evaluated there and oriented with the face. Used by Mode 2 (reference samples for the
correspondence to a deformed mesh), by the comparison of a result with a mesh and by benchmarks.
"""

from __future__ import annotations

import math

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.gp import gp_Pnt, gp_Pnt2d, gp_Vec
from OCC.Core.GProp import GProp_GProps
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Surface
from OCC.Core.TopAbs import TopAbs_FORWARD, TopAbs_IN, TopAbs_ON, TopAbs_REVERSED
from OCC.Core.TopoDS import topods

from ..core.errors import KernelError
from ..geometry.bspline import feet
from .convert import geom_to_patch
from .facearea import face_area
from .guard import occ_guard
from .shapes import ShapeHandle
from .tessellate import tessellate


def area_samples(
    handle: ShapeHandle, spacing_mm: float, *, deflection_mm: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points (n, 3), unit outward normals (n, 3) and 0-based face indices (n,) at about
    ``spacing_mm`` apart on every face (vertices of the subdivided tessellation, projected).

    The kernel's mesher does not keep to its deflection everywhere, not even when asked for a finer
    mesh. Points of triangles farther off used to be left out: three quarters of the samples of
    some faces of SimJEB 248 (report 39). Their (u, v) gives a point of the face all the same."""
    if not spacing_mm > 0:
        raise ValueError("spacing_mm must be positive")
    # fine tessellation: a triangle point is within ``defl`` of its face, so a correct projection
    # moves it at most that far; a coarser one lets points near a trim land on the surface's
    # extension outside the face
    defl = deflection_mm or min(0.25 * spacing_mm, 0.01)
    fm = tessellate(handle, defl, 0.2)
    corners = np.concatenate([fm.vertices[fm.triangles], fm.uv], axis=2)  # (m, 3, 5)
    idx = handle.index
    pts, nrm, lab = [np.zeros((0, 3))], [np.zeros((0, 3))], [np.zeros(0, np.int64)]
    with occ_guard("area_samples"):
        for k in range(len(idx.faces)):
            tri = corners[fm.face_index == k]
            if not len(tri):
                continue
            P, n = _on_face(idx.face(idx.faces[k]), _between(tri, spacing_mm), 2.0 * defl + 1e-6)
            pts.append(P)
            nrm.append(n)
            lab.append(np.full(len(P), k, np.int64))
    return np.concatenate(pts), np.concatenate(nrm), np.concatenate(lab)


def _between(tri: np.ndarray, spacing_mm: float) -> np.ndarray:
    """Points on triangles (m, 3, 5), about ``spacing_mm`` apart, with the (u, v) between those of
    the corners. The longest side is the base, with steps of about ``spacing_mm`` along it and
    towards the apex (so a thin triangle gets one row, not a square grid)."""
    side = np.linalg.norm((tri - np.roll(tri, -1, axis=1))[:, :, :3], axis=2)
    first = side.argmax(axis=1)[:, None]
    t = np.take_along_axis(tri, ((first + np.arange(3)) % 3)[:, :, None], axis=1)
    base = side.max(axis=1)
    across = np.cross(t[:, 1, :3] - t[:, 0, :3], t[:, 2, :3] - t[:, 0, :3])
    height = np.linalg.norm(across, axis=1) / np.maximum(base, 1e-300)
    steps = np.maximum(np.ceil(np.c_[base, height] / spacing_mm), 1).astype(np.int64)
    cand = []
    for along, rows in np.unique(steps, axis=0).tolist():
        a0, a1, a2 = np.moveaxis(t[(steps == (along, rows)).all(axis=1)], 1, 0)
        for j in range(rows + 1):
            s = j / rows  # towards the apex: the row is the segment at height s
            p0, p1 = a0 + s * (a2 - a0), a1 + s * (a2 - a1)
            w = np.linspace(0.0, 1.0, max(1, math.ceil((1 - s) * along)) + 1)[:, None, None]
            cand.append((p0 + w * (p1 - p0)).reshape(-1, 5))
    P = np.concatenate(cand)
    at, first = np.unique(np.round(P[:, :3], 9), axis=0, return_index=True)
    return np.column_stack([at, P[first, 3:]])


def _on_face(face, P: np.ndarray, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """For every row ``(x, y, z, u, v)`` of ``P`` the foot of the point on the face's surface found
    from there, and the outward normal; where there is no foot within ``reach`` (the triangle is
    farther off, or the search ended on another part of the untrimmed, possibly periodic surface)
    the point at ``(u, v)`` itself. Points without a normal are left out."""
    surf = BRep_Tool.Surface(face)
    sign = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0
    if surf.IsKind("Geom_BSplineSurface"):  # 0.5 ms per point one by one on 64 by 118 poles
        patch, periods = geom_to_patch(Geom_BSplineSurface.DownCast(surf))
        uv = P[:, 3:].copy()
        for way, (period, (lo, _)) in enumerate(
                zip(periods, (patch.u_range, patch.v_range), strict=True)):  # fmt: skip
            if period is not None:
                uv[:, way] = lo + (uv[:, way] - lo) % period
        _, far, Q, du, dv = feet(patch, P[:, :3], uv)
        if (off := far > reach).any():
            Q[off], du[off], dv[off] = patch.derivatives(uv[off, 0], uv[off, 1])
        n = sign * patch.normals_from(du, dv)
        ok = np.isfinite(n).all(axis=1)
        return Q[ok], n[ok]
    sas, pts, nrm = ShapeAnalysis_Surface(surf), [], []
    q, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
    for x, y, z, u, v in P.tolist():
        p = gp_Pnt(x, y, z)
        uv = sas.NextValueOfUV(gp_Pnt2d(u, v), p, 1e-7)
        surf.D1(uv.X(), uv.Y(), q, du, dv)
        if q.Distance(p) > reach:
            surf.D1(u, v, q, du, dv)
        c = du.Crossed(dv)
        mag = c.Magnitude()
        if mag < 1e-300:
            continue
        pts.append(q.Coord())
        nrm.append(tuple(sign * x / mag for x in c.Coord()))
    return np.array(pts, float).reshape(-1, 3), np.array(nrm, float).reshape(-1, 3)


def tessellation_points(handle: ShapeHandle, spacing_mm: float,
                        deflection_mm: float) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Points about ``spacing_mm`` apart on every face of a tessellation of ``handle`` at
    ``deflection_mm`` (its triangles subdivided on barycentric grids, a needle on strips no
    denser across than ``spacing_mm``; not projected: each point is within ``deflection_mm`` of
    its face), and their 0-based face indices. A cheap
    stand-in for ``area_samples`` where a distance known to within the deflection will do."""
    if not spacing_mm > 0 or not deflection_mm > 0:
        raise ValueError("spacing_mm and deflection_mm must be positive")
    fm = tessellate(handle, deflection_mm, 0.2)
    P, tri = triangle_points(fm.vertices, fm.triangles, spacing_mm)
    return P, fm.face_index[tri]


def triangle_points(
    V: np.ndarray, T: np.ndarray, spacing_mm: float
) -> tuple[np.ndarray, np.ndarray]:
    """Points on the triangles ``T``, their corners among them, no farther apart than about
    ``spacing_mm`` and no point twice, and the triangle of each."""
    t = np.asarray(V, float)[T]  # (m, 3, 3)
    side = np.linalg.norm(np.roll(t, 1, axis=1) - np.roll(t, -1, axis=1), axis=2)  # opposite i
    apex = side.argmin(axis=1)  # a needle's far corner is opposite its shortest side
    t = t[np.arange(len(t))[:, None], (apex[:, None] + np.arange(3)) % 3]
    k, across = (np.clip(np.ceil(x / spacing_mm), 1, MAX_SUBDIVISION).astype(np.int64)
                 for x in (side.max(axis=1), side.min(axis=1)))  # fmt: skip
    across = np.where(2 * (across + 1) <= k + 1, across, 0)  # 0: the grid of a wide triangle
    pts, lab = [], []
    for kk, nn in np.unique(np.c_[k, across], axis=0):
        sel = np.flatnonzero((k == kk) & (across == nn))
        i, j = np.meshgrid(np.arange(kk + 1), np.arange((nn or kk) + 1), indexing="ij")
        if nn:  # rows from the far corner to the short side, each of the same few points
            far, part = 1.0 - i.ravel() / kk, j.ravel() / nn
            w = np.c_[far, (1.0 - far) * (1.0 - part), (1.0 - far) * part]
        else:
            keep = (i + j) <= kk
            w = np.c_[i[keep], j[keep], kk - i[keep] - j[keep]] / float(kk)  # (g, 3)
        pts.append(np.einsum("gk,mkc->mgc", w, t[sel]).reshape(-1, 3))
        lab.append(np.repeat(sel, len(w)))
    P, F = np.concatenate(pts), np.concatenate(lab)
    _, first = np.unique(np.round(P, 9), axis=0, return_index=True)
    return P[first], F[first]


MAX_SUBDIVISION = 64  # a tessellation triangle is cut into at most this many rows


def face_measures(
    handle: ShapeHandle, like: np.ndarray | None = None, share: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Area and centroid of every face. An area within ``share`` of one of those in ``like`` by
    the kernel's quick rule is taken as it is: the sure one (``facearea``) costs seconds on a
    spline of many spans, and this is asked for every face of every solid that is refused."""
    idx = handle.index
    area, mid = np.zeros(len(idx.faces)), np.zeros((len(idx.faces), 3))
    with occ_guard("face_measures"):
        for k in range(len(idx.faces)):
            props, face = GProp_GProps(), idx.face(idx.faces[k])
            brepgprop.SurfaceProperties(face, props)
            area[k] = quick = abs(props.Mass())
            if like is None or not (np.abs(like - quick) <= share * like).any():
                area[k] = face_area(face)
            mid[k] = props.CentreOfMass().Coord()
    return area, mid


def sample_faces(
    handle: ShapeHandle, spacing_mm: float, deflection_mm: float
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """``tessellation_points`` where a face that cannot be tessellated does not hide the others:
    ``(points, 0-based face of each point, faces without a tessellation)``. All at once when it
    can be, else every face on its own (a mixed solid has thousands)."""
    try:
        return *tessellation_points(handle, spacing_mm, deflection_mm), []
    except KernelError:
        idx = handle.index
    pts, lab, bare = [np.zeros((0, 3))], [np.zeros(0, np.int64)], []
    for k in range(len(idx.faces)):
        try:
            one = ShapeHandle.from_shape(idx.face(idx.faces[k]), "face")
            P, _ = tessellation_points(one, spacing_mm, deflection_mm)
        except KernelError:
            bare.append(k)
            continue
        pts.append(P)
        lab.append(np.full(len(P), k))
    return np.concatenate(pts), np.concatenate(lab), bare


__all__ = [
    "area_samples",
    "face_measures",
    "sample_faces",
    "tessellation_points",
    "triangle_points",
]


def local_maxima(
    handle: ShapeHandle,
    points: np.ndarray,
    faces: np.ndarray,
    objective,
    radius_mm: float,
    *,
    iterations: int = 8,
    grid: int = 5,
) -> np.ndarray:
    """Values of ``objective`` (points (n, 3) -> values (n,)) climbed from each start point to
    a local maximum over its face (0-based ``faces``): a grid of ``grid`` x ``grid`` parameter
    steps spanning about ``radius_mm`` around the current point, inside the trimmed face, the
    best taken, the span shrunk by three, ``iterations`` times. Starts from different samples
    of the same peak end at the same value: a sampled maximum no longer depends on where the
    samples fell."""
    idx = handle.index
    out = np.asarray(objective(points), float).copy()
    steps = np.linspace(-1.0, 1.0, grid)
    trims: dict[int, BRepTopAdaptor_FClass2d] = {}  # made once: 1 ms on a face of many edges
    with occ_guard("local_maxima"):
        for i, (p, k) in enumerate(zip(points, np.asarray(faces).tolist(), strict=True)):
            face = topods.Face(idx.face(idx.faces[k]).Oriented(TopAbs_FORWARD))
            if k not in trims:
                trims[k] = BRepTopAdaptor_FClass2d(face, 1e-9)
            sas = ShapeAnalysis_Surface(BRep_Tool.Surface(face))
            uv = sas.ValueOfUV(gp_Pnt(*p), 1e-7)
            u, v = uv.X(), uv.Y()
            q, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
            sas.Surface().D1(u, v, q, du, dv)
            ru = radius_mm / max(du.Magnitude(), 1e-12)
            rv = radius_mm / max(dv.Magnitude(), 1e-12)
            best = out[i]
            for _ in range(iterations):
                cand, uvs = [], []
                for a in steps:
                    for b in steps:
                        uu, vv = u + a * ru, v + b * rv
                        if trims[k].Perform(gp_Pnt2d(uu, vv), True) in (TopAbs_IN, TopAbs_ON):
                            cand.append(sas.Surface().Value(uu, vv).Coord())
                            uvs.append((uu, vv))
                if cand:
                    val = np.asarray(objective(np.asarray(cand, float)), float)
                    j = int(np.argmax(val))
                    if val[j] > best:
                        best = float(val[j])
                        u, v = uvs[j]
                ru, rv = ru / 3.0, rv / 3.0
            out[i] = best
    return out
