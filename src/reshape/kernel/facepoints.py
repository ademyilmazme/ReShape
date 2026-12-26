"""Points drawn on the faces and along the edges of a solid, without a tessellation (report 40).

Used where one solid is measured against another: the samples of ``compare_solids`` and those a CAD
system measures its own body by. ``area_samples`` takes them from a tessellation of at most 0.01 mm
deflection, which on a wing of 2 m has 535,000 triangles and takes 40 s. Here every point is drawn
in the parameter plane of its face, kept if it lies inside the trimmed face, and drawn again in
proportion to the area element, so the points of a face are spread evenly over it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from OCC.Core.BOPTools import BOPTools_AlgoTools3D
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.gp import gp_Pnt, gp_Pnt2d, gp_Vec
from OCC.Core.GProp import GProp_GProps
from OCC.Core.IntTools import IntTools_Context
from OCC.Core.TopAbs import TopAbs_FORWARD, TopAbs_IN, TopAbs_REVERSED
from OCC.Core.TopoDS import topods

from .facegeom import edge_points
from .guard import occ_guard
from .ownperiod import uv_bounds
from .shapes import ShapeHandle

DRAWN = 3  # candidates inside a face for every point wanted, from which those kept are drawn
ROUNDS = 8  # of candidates, before the kernel is asked for one point inside a very thin face


@dataclass(frozen=True, slots=True, eq=False)
class SolidPoints:
    points: np.ndarray  # (n, 3) inside the faces
    normals: np.ndarray  # (n, 3) of the faces there, outwards
    faces: np.ndarray  # (n,) 0-based
    edge_points: np.ndarray  # (m, 3) along the edges, their ends among them
    edges: np.ndarray  # (m,) 0-based
    bare: tuple[int, ...] = ()  # faces without a point (none could be found inside)

    @property
    def all(self) -> np.ndarray:
        return np.concatenate([self.points, self.edge_points])


def _on_face(face, want: int, rng) -> np.ndarray:
    """``want`` rows (point, outward normal) spread over ``face`` by area; fewer on a face of
    which hardly any of its parameter box is inside."""
    fwd = topods.Face(face.Oriented(TopAbs_FORWARD))
    sign = -1.0 if face.Orientation() == TopAbs_REVERSED else 1.0
    ad, inside = BRepAdaptor_Surface(fwd), BRepTopAdaptor_FClass2d(fwd, 1e-9)
    u0, u1, v0, v1 = uv_bounds(fwd)
    p, du, dv, rows, weight = gp_Pnt(), gp_Vec(), gp_Vec(), [], []

    def take(u: float, v: float) -> None:
        ad.D1(u, v, p, du, dv)
        n = du.Crossed(dv)
        size = n.Magnitude()
        if size > 1e-300:
            rows.append((*p.Coord(), *(sign * x / size for x in n.Coord())))
            weight.append(size)

    for _ in range(ROUNDS):
        for a, b in rng.random((DRAWN * want + 8, 2)).tolist():
            u, v = u0 + a * (u1 - u0), v0 + b * (v1 - v0)
            if inside.Perform(gp_Pnt2d(u, v)) == TopAbs_IN:
                take(u, v)
        if len(rows) >= DRAWN * want:
            break
    if not rows:
        uv = gp_Pnt2d()
        if BOPTools_AlgoTools3D.PointInFace(fwd, p, uv, IntTools_Context()) == 0:
            take(uv.X(), uv.Y())
    out, w = np.array(rows, float).reshape(-1, 6), np.array(weight, float)
    if len(out) > want:
        out = out[rng.choice(len(out), want, replace=False, p=w / w.sum())]
    return out


def solid_points(
    handle: ShapeHandle, n: int = 2000, *, least: int = 4, seed: int = 0
) -> SolidPoints:
    """About ``n`` points on the faces of ``handle``, by area, at least ``least`` on each, and a
    tenth as many along the edges, by length, at least the ends and the middle of each."""
    idx, rng = handle.index, np.random.default_rng(seed)
    faces = [idx.face(name) for name in idx.faces]
    with occ_guard("solid_points"):
        area = np.zeros(len(faces))
        for k, face in enumerate(faces):
            props = GProp_GProps()
            brepgprop.SurfaceProperties(face, props)  # the quick rule: it only shares out points
            area[k] = abs(props.Mass())
        want = np.maximum(least, np.rint(n * area / max(area.sum(), 1e-300))).astype(int)
        rows = [_on_face(f, int(w), rng) for f, w in zip(faces, want, strict=True)]
    of = np.repeat(np.arange(len(faces)), [len(r) for r in rows])
    on = np.concatenate([np.zeros((0, 6)), *rows])
    return SolidPoints(on[:, :3], on[:, 3:], of, *_along_edges(handle, max(1, n // 10)),
                       tuple(k for k, r in enumerate(rows) if not len(r)))  # fmt: skip


def _along_edges(handle: ShapeHandle, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Points along the edges, and the edge of each."""
    idx = handle.index
    own = [e for e in range(len(idx.edges)) if not BRep_Tool.Degenerated(idx.edge(idx.edges[e]))]
    few = [edge_points(handle, e, 9)[1] for e in own]
    length = np.array([np.linalg.norm(np.diff(p, axis=0), axis=1).sum() for p in few])
    many = np.rint(n * length / max(length.sum(), 1e-300)).astype(int)
    out = [p[::4] if m <= 3 else p if m <= 9 else edge_points(handle, e, m)[1]
           for e, p, m in zip(own, few, many.tolist(), strict=True)]  # fmt: skip
    return (np.concatenate([np.zeros((0, 3)), *out]),
            np.repeat(np.array(own, int), [len(p) for p in out]))  # fmt: skip


__all__ = ["SolidPoints", "solid_points"]
