"""Area samples of every face: points on the exact surfaces with their outward normals.

The tessellation alone does not cover face interiors (a plane is meshed from its boundary
vertices only, a cylinder along its rulings). Each tessellation triangle is subdivided on a
barycentric grid to the requested spacing and every new point is projected onto its face's
surface (``ShapeAnalysis_Surface.ValueOfUV``); the normal is evaluated there and oriented with
the face. Used by Mode 2 (reference samples for the correspondence to a deformed mesh).
"""

from __future__ import annotations

import math

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCC.Core.gp import gp_Pnt, gp_Vec
from OCC.Core.GProp import GProp_GProps
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Surface
from OCC.Core.TopAbs import TopAbs_REVERSED

from ..core.errors import KernelError
from .guard import occ_guard
from .shapes import ShapeHandle
from .tessellate import tessellate


def area_samples(
    handle: ShapeHandle, spacing_mm: float, *, deflection_mm: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Points (n, 3), unit outward normals (n, 3) and 0-based face indices (n,) at about
    ``spacing_mm`` apart on every face (vertices of the subdivided tessellation, projected)."""
    if not spacing_mm > 0:
        raise ValueError("spacing_mm must be positive")
    # fine tessellation: a triangle point is within ``defl`` of its face, so a correct projection
    # moves it at most that far; a coarser one lets points near a trim land on the surface's
    # extension outside the face
    defl = deflection_mm or min(0.25 * spacing_mm, 0.01)
    fm = tessellate(handle, defl, 0.2)
    # a triangle point lies within the deflection of its face; a projection farther away found
    # another part of the (untrimmed, possibly periodic) surface and is dropped
    reach = 2.0 * defl + 1e-6
    V, T, F = fm.vertices, fm.triangles, fm.face_index
    idx = handle.index
    pts, nrm, lab = [], [], []
    with occ_guard("area_samples"):
        for k in range(len(idx.faces)):
            tri = V[T[F == k]]
            if not len(tri):
                continue
            face = idx.face(idx.faces[k])
            sas = ShapeAnalysis_Surface(BRep_Tool.Surface(face))
            sign = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0
            cand = []
            for t in tri:
                # the longest edge as the base (t0, t1), steps of about ``spacing_mm`` along it
                # and towards the apex (so a thin triangle gets one row, not a square grid)
                e = np.linalg.norm(t - np.roll(t, -1, axis=0), axis=1)
                kb = int(np.argmax(e))
                a0, a1, a2 = t[kb], t[(kb + 1) % 3], t[(kb + 2) % 3]
                base = float(e[kb])
                ab = a1 - a0
                height = float(np.linalg.norm(np.cross(ab, a2 - a0))) / max(base, 1e-300)
                na = max(1, math.ceil(base / spacing_mm))
                nb = max(1, math.ceil(height / spacing_mm))
                for jb in range(nb + 1):
                    s_ = jb / nb  # towards the apex: the row is the segment at height s_
                    p0, p1 = a0 + s_ * (a2 - a0), a1 + s_ * (a2 - a1)
                    m = max(1, math.ceil((1 - s_) * na))
                    w = np.linspace(0.0, 1.0, m + 1)[:, None]
                    cand.append(p0 + w * (p1 - p0))
            P = np.unique(np.round(np.vstack(cand), 9), axis=0)
            prec = 1e-7
            for p in P:
                gp = gp_Pnt(*p)
                uv = sas.ValueOfUV(gp, prec)
                u, v = uv.X(), uv.Y()
                q, du, dv = gp_Pnt(), gp_Vec(), gp_Vec()
                sas.Surface().D1(u, v, q, du, dv)
                if q.Distance(gp) > reach:  # local search went astray: global extrema
                    pr = GeomAPI_ProjectPointOnSurf(gp, sas.Surface())
                    if pr.NbPoints() == 0 or pr.LowerDistance() > reach:
                        continue
                    u, v = pr.LowerDistanceParameters()
                    sas.Surface().D1(u, v, q, du, dv)
                c = du.Crossed(dv)
                mag = c.Magnitude()
                if mag < 1e-300:
                    continue
                pts.append(q.Coord())
                nrm.append(tuple(sign * x / mag for x in c.Coord()))
                lab.append(k)
    return np.asarray(pts, float), np.asarray(nrm, float), np.asarray(lab, np.int64)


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
    t = fm.vertices[fm.triangles]  # (m, 3, 3)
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
        lab.append(np.repeat(fm.face_index[sel], len(w)))
    P, F = np.concatenate(pts), np.concatenate(lab)
    _, first = np.unique(np.round(P, 9), axis=0, return_index=True)
    return P[first], F[first]


MAX_SUBDIVISION = 64  # a tessellation triangle is cut into at most this many rows


def face_measures(handle: ShapeHandle) -> tuple[np.ndarray, np.ndarray]:
    """Area and centroid of every face."""
    idx = handle.index
    area, mid = np.zeros(len(idx.faces)), np.zeros((len(idx.faces), 3))
    with occ_guard("face_measures"):
        for k in range(len(idx.faces)):
            props = GProp_GProps()
            brepgprop.SurfaceProperties(idx.face(idx.faces[k]), props)
            area[k] = props.Mass()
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


__all__ = ["area_samples", "face_measures", "sample_faces", "tessellation_points"]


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
    from OCC.Core.BRepClass import BRepClass_FaceClassifier
    from OCC.Core.gp import gp_Pnt2d
    from OCC.Core.TopAbs import TopAbs_IN, TopAbs_ON

    idx = handle.index
    out = np.asarray(objective(points), float).copy()
    steps = np.linspace(-1.0, 1.0, grid)
    with occ_guard("local_maxima"):
        for i, (p, k) in enumerate(zip(points, faces, strict=True)):
            face = idx.face(idx.faces[int(k)])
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
                        st = BRepClass_FaceClassifier(face, gp_Pnt2d(uu, vv), 1e-7).State()
                        if st in (TopAbs_IN, TopAbs_ON):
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
