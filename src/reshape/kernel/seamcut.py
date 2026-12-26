"""Where the seam of a wall meets the edges of its other end (report 42).

Where both ends of a wall that goes round have several edges, its seam starts at a vertex of the one
and meets an edge of the other between two corners. ``ShapeFix_Face`` cuts that edge there, for
this face alone. The vertex it puts in lies on the wall's surface, and sewing looks for it on the
whole edge of the face beside the wall, no farther than its tolerance. On a film hole of a turbine
blade it was 0.0235 mm from the edge, for a tolerance of 0.01 mm: the edge and its two parts stayed
apart, and the solid open. Where the line of the seam was chosen (``rims.seam_vertices``) the place
is known before any face is made, and the edge is cut for both faces, at a vertex on it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeVertex

from .seam import turns

N_FIRST = 257  # points of an edge that tell where it crosses the line
N_NEXT, ROUNDS = 65, 7  # points between two of these, and so on: to 1e-15 of the edge
ONE_CUT_MM = 1e-6  # two cuts of an edge closer than this are one (its seams met but for rounding)


@dataclass(frozen=True, slots=True)
class SeamLine:
    """The line of the seam of a wall on the surface ``(kind, g)``: through the vertex ``start``
    of one of its ends, at the place ``at`` round it (in turns; the parameter of a freeform
    surface)."""

    start: int
    kind: str
    g: dict
    at: float

    @classmethod
    def through(cls, start: int, p: np.ndarray, kind: str, g: dict) -> SeamLine:
        """The line through ``p``, where the vertex ``start`` is."""
        at = (g["surface"].closest(p[None])[0][0, 0] if kind == "bspline"
              else turns(kind, g, p[None])[0])  # fmt: skip
        return cls(start, kind, g, float(at))

    def meets(self, chain: tuple[int, ...], curve, trim, least_mm: float) -> float | None:
        """The parameter at which the edge of the vertices ``chain`` on ``curve`` crosses the line;
        ``None`` where it does not cross it once, and farther than ``least_mm`` from both its ends.
        ``trim``: its trimming curve on a freeform surface (``None``: there is none, and no place
        either)."""
        if chain[0] == chain[-1] or self.start in (chain[0], chain[-1]):
            return None
        if self.kind == "bspline" and trim is None:
            return None

        def off(t: np.ndarray) -> np.ndarray:
            if self.kind == "bspline":
                u = trim.evaluate(t)[:, 0]
            else:
                u = turns(self.kind, self.g,
                          np.array([curve.Value(float(x)).Coord() for x in t]))  # fmt: skip
            return (u - self.at + 0.5) % 1.0 - 0.5

        a, b = float(curve.FirstParameter()), float(curve.LastParameter())
        lo, hi = a, b
        for n in range(ROUNDS):
            t = np.linspace(lo, hi, N_NEXT if n else N_FIRST)
            d = off(t)
            over = np.flatnonzero((d[:-1] <= 0.0) != (d[1:] <= 0.0))
            over = over[np.abs(np.diff(d))[over] < 0.5]  # (not on the other side of the wall)
            if n == 0 and len(over) != 1:
                return None
            if len(over):  # (none, or more than one: the rounding of the last digits)
                lo, hi = float(t[over[0]]), float(t[over[0] + 1])
        x = 0.5 * (lo + hi)
        p = curve.Value(x)
        return x if min(p.Distance(curve.Value(a)), p.Distance(curve.Value(b))) > least_mm else None


def cut_edge(curve, at: list[float], v0, v1) -> list[Any]:
    """The edge on ``curve`` from the vertex ``v0`` to ``v1`` in the parts between the parameters
    ``at``, each on the whole curve, as the kernel cuts an edge. The seams of the walls on its two
    sides may meet it at one place: the kernel makes no edge of the 1e-8 mm that lie between."""
    t = [float(curve.FirstParameter())]
    for x in sorted(at):
        if curve.Value(x).Distance(curve.Value(t[-1])) > ONE_CUT_MM:
            t.append(x)
    t.append(float(curve.LastParameter()))
    ends = [v0, *(BRepBuilderAPI_MakeVertex(curve.Value(x)).Vertex() for x in t[1:-1]), v1]
    return [BRepBuilderAPI_MakeEdge(curve, ends[i], ends[i + 1], t[i], t[i + 1]).Edge()
            for i in range(len(t) - 1)]  # fmt: skip


__all__ = ["SeamLine", "cut_edge"]
