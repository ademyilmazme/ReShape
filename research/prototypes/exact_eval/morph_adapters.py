"""Adapters: a ``MorphResult`` and a deformation field become ``ParamFace`` sets.

Face-wise evaluation, no B-Rep assembly: a predicted face is the image of the nominal trimmed
face under the predicted patch ``S1(u, v)`` (poles moved by the morph); the ground-truth
face is ``phi(S0(u, v))`` with ``S0`` the nominal patch of the same face (same (u, v), same
trim). The trim classifier and boundary pcurves come from the nominal (converted) face.
"""

from __future__ import annotations

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepTools import breptools
from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
from OCC.Core.gp import gp_Pnt2d
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_IN, TopAbs_ON
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods
from rsbench.occ_utils import face_map

from .param_surface import ParamFace, boundary_from_pcurve, fd_derivatives


def conv_faces(res) -> list:
    fm = face_map(res.conv)
    return [topods.Face(fm.FindKey(i + 1)) for i in range(fm.Size())]


def trim_and_boundary(face, tol: float = 1e-9, n_samples: int = 1500):
    """(uv_lo, uv_hi, trim mask function, boundary curves) of a nominal face in its (u, v)."""
    u0, u1, v0, v1 = breptools.UVBounds(face)
    fcl = BRepTopAdaptor_FClass2d(face, tol)

    def trim(uv: np.ndarray) -> np.ndarray:
        out = np.empty(len(uv), bool)
        for i, (u, v) in enumerate(uv):
            st = fcl.Perform(gp_Pnt2d(float(u), float(v)))
            out[i] = st == TopAbs_IN or st == TopAbs_ON
        return out

    curves = []
    ex = TopExp_Explorer(face, TopAbs_EDGE)
    while ex.More():
        e = topods.Edge(ex.Current())
        ex.Next()
        if BRep_Tool.Degenerated(e) or BRep_Tool.IsClosed(e, face):
            continue  # degenerate pole edges and seams are not real boundaries
        c2d, a, b = BRep_Tool.CurveOnSurface(e, face)
        curves.append(boundary_from_pcurve(c2d, a, b, n_samples))
    return np.array([u0, v0]), np.array([u1, v1]), trim, curves


def _pred_fns(res, k: int):
    fs = res.faces[k]
    p0 = fs.patch0
    if fs.kind == "nurbs":
        poles = fs.poles1

        def ev(uv):
            return p0.evaluate(uv[:, 0], uv[:, 1], poles)

        def dv(uv):
            return p0.derivatives(uv[:, 0], uv[:, 1], poles)

        return ev, dv, (poles.reshape(-1, 3).min(axis=0), poles.reshape(-1, 3).max(axis=0))
    if fs.kind == "analytic":

        def ev(uv):
            return fs.fit.map_points(p0.evaluate(uv[:, 0], uv[:, 1]))

    else:

        def ev(uv):
            return p0.evaluate(uv[:, 0], uv[:, 1])

    return ev, (lambda uv: fd_derivatives(ev, uv, 1e-6)), None


def predicted_faces(res, grid=(24, 24)) -> list[ParamFace]:
    faces = conv_faces(res)
    out = []
    for k, f in enumerate(faces):
        lo, hi, trim, bnd = trim_and_boundary(f)
        ev, dv, box = _pred_fns(res, k)
        out.append(ParamFace(f"pred{k}", lo, hi, ev, dv, trim, bnd, bbox=box, grid=grid))
    return out


def gt_faces(res, field, grid=(24, 24)) -> list[ParamFace]:
    """``phi(S0(u, v))`` per face; Jacobian of the field analytic where available."""
    faces = conv_faces(res)
    out = []
    for k, f in enumerate(faces):
        lo, hi, trim, bnd = trim_and_boundary(f)
        p0 = res.faces[k].patch0

        def ev(uv, p0=p0):
            X = p0.evaluate(uv[:, 0], uv[:, 1])
            return X + field.displacement(X)

        def dv(uv, p0=p0):
            X, Xu, Xv = p0.derivatives(uv[:, 0], uv[:, 1])
            F = np.eye(3)[None] + field.jacobian(X)
            return (
                X + field.displacement(X),
                np.einsum("nij,nj->ni", F, Xu),
                np.einsum("nij,nj->ni", F, Xv),
            )

        out.append(ParamFace(f"gt{k}", lo, hi, ev, dv, trim, bnd, grid=grid))
    return out


def correspondence(pred: ParamFace, gt: ParamFace, uv: np.ndarray) -> np.ndarray:
    """Material-point error |S_pred(u, v) - phi(S0(u, v))| at the same (u, v): no projection."""
    return np.linalg.norm(pred.eval(uv) - gt.eval(uv), axis=1)
