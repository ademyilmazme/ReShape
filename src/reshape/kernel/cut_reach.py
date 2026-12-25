"""What a body has inside the profile of a cut before the cut begins and beyond its end.

A cut may begin a margin before the body, and where nothing else lies behind it may go through
everything. Both depend on the next material inside the profile: ``gaps`` finds it with the prism
of the profile, extended over the whole body.
"""

from __future__ import annotations

import math

import numpy as np
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Common
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCC.Core.TopAbs import TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopLoc import TopLoc_Location

from ..ir.history import Sketch
from .booleans import boolean
from .guard import occ_guard
from .history_build import sketch_face
from .queries import area, volume
from .shapes import ShapeHandle


def _span(shape, direction: np.ndarray) -> tuple[float, float]:
    turn, box = gp_Trsf(), Bnd_Box()
    turn.SetDisplacement(gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(*map(float, direction))), gp_Ax3())
    brepbndlib.AddOptimal(shape.Moved(TopLoc_Location(turn)), box, False, False)
    if box.IsVoid():
        raise ValueError("a shape without an extent")
    _, _, low, _, _, high = box.Get()
    return float(low), float(high)


def span_along(body: ShapeHandle, direction) -> tuple[float, float]:
    """The least and the greatest coordinate of a body along ``direction``."""
    with occ_guard("span_along"):
        return _span(body.shape, np.asarray(direction, float))


def _found(body, face, d: np.ndarray, start: float, end: float, thin: float) -> list:
    """The spans of the body's pieces in the prism of ``face`` from ``start`` to ``end``, without
    wafers thinner than ``thin``."""
    there = gp_Trsf()
    there.SetTranslation(gp_Vec(*map(float, start * d)))
    begin = face.Moved(TopLoc_Location(there))
    prism = BRepPrimAPI_MakePrism(begin, gp_Vec(*map(float, (end - start) * d))).Shape()
    inside = boolean(BRepAlgoAPI_Common, body, prism)
    if inside is None:
        raise RuntimeError("the material inside a profile could not be found")
    exp, spans = TopExp_Explorer(inside, TopAbs_SOLID), []
    while exp.More():
        piece = ShapeHandle.from_shape(exp.Current(), "piece")
        exp.Next()
        if 2.0 * volume(piece) > thin * area(piece):
            spans.append(_span(piece.shape, d))
    return spans


def gaps(
    body: ShapeHandle, sketch: Sketch, direction, distance: float, thin: float,
    within: float = math.inf,
) -> tuple[float, float]:  # fmt: skip
    """How far the material of ``body`` inside the profile of a cut (``distance`` along
    ``direction`` from ``sketch``) is from the beginning of the cut, going back, and from its end,
    going on; infinite where there is none, or none ``within`` so much. What is thinner than
    ``thin`` is none."""
    d = np.asarray(direction, float)
    zero = float(np.asarray(sketch.plane.origin, float) @ d)
    before = beyond = math.inf
    with occ_guard("gaps"):
        back = on = within
        if within == math.inf:  # as far as the body reaches
            low, high = (h - zero for h in _span(body.shape, d))
            back = 1.0 - low if low < -thin else 0.0
            on = high - distance + 1.0 if high > distance + thin else 0.0
        if back or on:
            face = sketch_face(sketch)
            for _, top in _found(body.shape, face, d, -back, 0.0, thin) if back else ():
                before = min(before, max(zero - top, 0.0))
            for low, _ in _found(body.shape, face, d, distance, distance + on, thin) if on else ():
                beyond = min(beyond, max(low - zero - distance, 0.0))
    return before, beyond


__all__ = ["gaps", "span_along"]
