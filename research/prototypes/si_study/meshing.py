"""Triangulation helpers (numpy) shared by the oracle and the independent check."""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.BRepTools import breptools
from OCC.Core.TopAbs import TopAbs_REVERSED
from OCC.Core.TopLoc import TopLoc_Location

from .common import faces_of


def tessellate(shape, lin: float, ang: float = 0.2) -> list[dict]:
    """Per-face triangulation: ``{"uv": (N,2), "xyz": (N,3), "tri": (T,3), "face": face}``.

    The shape is meshed in place (existing triangulations are cleaned first)."""
    breptools.Clean(shape)
    BRepMesh_IncrementalMesh(shape, lin, False, ang, True)
    out = []
    for f in faces_of(shape):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation(f, loc)
        if tri is None:
            out.append(
                {
                    "uv": np.zeros((0, 2)),
                    "xyz": np.zeros((0, 3)),
                    "tri": np.zeros((0, 3), int),
                    "face": f,
                }
            )
            continue
        n = tri.NbNodes()
        trsf = loc.Transformation()
        xyz = np.empty((n, 3))
        uv = np.empty((n, 2))
        has_uv = tri.HasUVNodes()
        for i in range(1, n + 1):
            p = tri.Node(i).Transformed(trsf)
            xyz[i - 1] = (p.X(), p.Y(), p.Z())
            if has_uv:
                q = tri.UVNode(i)
                uv[i - 1] = (q.X(), q.Y())
        t = np.empty((tri.NbTriangles(), 3), dtype=int)
        for k in range(1, tri.NbTriangles() + 1):
            a, b, c = tri.Triangle(k).Get()
            t[k - 1] = (a - 1, b - 1, c - 1)
        if f.Orientation() == TopAbs_REVERSED:
            t = t[:, ::-1]
        out.append({"uv": uv, "xyz": xyz, "tri": t, "face": f})
    return out
