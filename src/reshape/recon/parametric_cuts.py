"""Which cuts may go through everything.

``through_all`` of a hole or a cut says that the body has nothing inside the profile before the
cut begins and beyond its end, neither when it is made nor after a later feature: a CAD system may
then cut through all, and the cut follows when the part gets thicker. It is measured on the bodies
of the replay (``kernel.cut_reach``); most cuts reach from end to end of the body, which a look at
its extent tells.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from ..ir.history import HistoryFeature, Segment, Sketch
from ..kernel import ShapeHandle
from ..kernel.cut_reach import gaps, span_along
from .parametric_frame import Frame, plain


def _turned(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    return (
        v * math.cos(angle)
        + np.cross(axis, v) * math.sin(angle)
        + axis * (axis @ v) * (1.0 - math.cos(angle))
    )


def _profiles(f: HistoryFeature, pattern: HistoryFeature | None) -> list[tuple[Sketch, np.ndarray]]:
    """The sketch and the direction of a cut; of a hole that is patterned, those of every copy."""
    d = np.asarray(f.params["direction"], float)
    if f.kind != "hole":
        return [(f.sketch, d)]
    at, places = np.asarray(f.params["entry"], float), []
    count, centre, axis, step = 1, at, d, 0.0
    if pattern is not None:
        p = pattern.params
        count, step = int(p["count"]), math.radians(float(p["angle_step_deg"]))
        centre, axis = (np.asarray(p[k], float) for k in ("axis_point", "axis_direction"))
    circle = Segment("circle", center=(0.0, 0.0), radius=0.5 * float(f.params["diameter"]))
    for k in range(count):
        way = _turned(d, axis, k * step)
        entry = centre + _turned(at - centre, axis, k * step)
        z = np.eye(3)[int(np.argmin(np.abs(way)))]
        plane = replace(Frame.through(entry, way, z).plane(), origin=plain(entry))
        places.append((Sketch(plane, ((circle,),)), way))
    return places


def _is_free(body: ShapeHandle, spans: dict, sketch: Sketch, d: np.ndarray, length: float,
             thin: float, present: ShapeHandle | None = None) -> bool:  # fmt: skip
    """Has ``body`` (or what is left of it by now, ``present``) nothing inside the profile before
    and beyond the cut?"""
    key = (id(body), *np.round(d, 9))
    if key not in spans:
        spans[key] = span_along(body, d)
    low, high = spans[key]
    start = float(np.asarray(sketch.plane.origin, float) @ d)
    if low >= start - thin and high <= start + length + thin:
        return True
    ahead = gaps(present if present is not None else body, sketch, d, length, thin)
    return all(math.isinf(g) for g in ahead)


def with_through_all(
    features: tuple[HistoryFeature, ...], steps: dict[str, ShapeHandle], thin: float
) -> tuple[HistoryFeature, ...]:
    """``features`` with ``through_all`` measured; ``steps``: the body after each of them. What is
    thinner than ``thin`` is not there."""
    grown = [k for k, f in enumerate(features)  # after these the body has more than before
             if f.kind in ("extrude", "revolve", "imported_body", "fillet")
             and f.params.get("operation", "new") != "cut"]  # fmt: skip
    patterns = {f.params["seed"]: f for f in features if f.kind == "pattern_circular"}
    spans: dict = {}
    out = list(features)
    for k, f in enumerate(features):
        if not f.params.get("through"):
            continue
        length = float(f.params["depth" if f.kind == "hole" else "distance"])
        now = max(i for i in grown if i < k)
        bodies = [(steps[features[now].id], steps[features[k - 1].id])]
        bodies += [(steps[features[i].id], None) for i in grown if i > k]
        free = all(
            _is_free(body, spans, sketch, d, length, thin, present)
            for sketch, d in _profiles(f, patterns.get(f.id))
            for body, present in bodies
        )
        out[k] = replace(f, params=f.params | {"through_all": free})
    return tuple(out)


__all__ = ["with_through_all"]
