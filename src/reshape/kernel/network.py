"""The edges of a built shape as a surface network takes them (report 39): curve, range, end
vertices and faces, as numbers. What the faces have to follow is read back from the shape, not
taken from the solver that made it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.TopAbs import TopAbs_FORWARD
from OCC.Core.TopExp import topexp
from OCC.Core.TopoDS import topods

from ..surfnet.span import CurveForm
from .certify import curve_form
from .guard import occ_guard
from .shapes import ShapeHandle


@dataclass(frozen=True, slots=True, eq=False)
class ShapeEdge:
    """An edge with a curve. ``faces`` (0-based): the two it joins; one for a seam."""

    faces: tuple[int, ...]
    a: float
    b: float
    v0: int
    v1: int
    form: CurveForm

    def evaluate(self, t) -> np.ndarray:
        return self.form.at(np.atleast_1d(np.asarray(t, float)))[0]


def shape_edges(handle: ShapeHandle) -> dict[int, ShapeEdge]:
    """The edges of ``handle`` by index (0-based); without those that have no curve, or one of a
    kind the certificate does not know either."""
    idx = handle.index
    vertices = idx._maps["V"]
    out: dict[int, ShapeEdge] = {}
    with occ_guard("shape_edges"):
        for e, faces in enumerate(idx.edge_faces):
            edge = topods.Edge(idx.edge(idx.edges[e]).Oriented(TopAbs_FORWARD))
            if BRep_Tool.Degenerated(edge):
                continue
            got = BRep_Tool.Curve(edge)
            form = curve_form(got[0]) if len(got) == 3 and got[0] is not None else None
            form = form and form.over(got[1], got[2])
            v0, v1 = (vertices.FindIndex(end(edge)) - 1
                      for end in (topexp.FirstVertex, topexp.LastVertex))  # fmt: skip
            if form is not None and min(v0, v1) >= 0:
                out[e] = ShapeEdge(tuple(sorted(set(faces))), float(got[1]), float(got[2]),
                                   int(v0), int(v1), form)  # fmt: skip
    return out


__all__ = ["ShapeEdge", "shape_edges"]
