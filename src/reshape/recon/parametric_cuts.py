"""Where prisms begin that are added or cut, and which cuts may go through everything.

An added prism is drawn on the face it stands on. A cut is drawn where it opens and begins a
margin before that, well clear of the body, but no more than half the way to what lies ahead; one
that is closed at both ends has no margin. A round cut is a hole.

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

from ..ir.history import HistoryFeature, Segment, Sketch, SketchPlane
from ..kernel import ShapeHandle
from ..kernel.cut_reach import gaps, span_along
from .parametric_frame import Frame, clean_point, plain


# -- where they begin ------------------------------------------------------------------------
def _seen_from_behind(s: Segment) -> Segment:
    points = {k: getattr(s, k) for k in ("start", "end", "mid", "center")}
    turned = {k: None if p is None else (p[0], -p[1]) for k, p in points.items()}
    poles = None if s.poles is None else tuple((x, -y) for x, y in s.poles)
    return replace(s, **turned, poles=poles)


def from_the_other_end(f: HistoryFeature) -> HistoryFeature:
    """The same prism, drawn on its other end and running back."""
    plane, d = f.sketch.plane, np.asarray(f.params["direction"], float)
    end = clean_point(np.asarray(plane.origin) + float(f.params["distance"]) * d)
    behind = SketchPlane(plain(end), plain(-np.asarray(plane.normal)), plane.x_dir)
    loops = tuple(tuple(map(_seen_from_behind, loop)) for loop in f.sketch.loops)
    back = f.params | {"direction": list(plain(-d))}
    return replace(f, sketch=Sketch(behind, loops), params=back)


def profile_size(sketch: Sketch) -> float:
    """The shorter side of the box around a profile; of a circle its diameter."""
    if (first := sketch.loops[0][0]).kind == "circle":
        return 2.0 * first.radius
    points = [p for s in sketch.loops[0] for p in (s.start, s.end, s.mid, *(s.poles or ())) if p]
    return float(np.ptp(np.array(points), axis=0).min())


def cut_margin(size: float, ahead: float = math.inf) -> float:
    """How far before its profile a cut of this ``size`` begins."""
    return min(max(0.2, 0.05 * size), 0.5 * ahead)


def with_clear_margins(
    features: tuple[HistoryFeature, ...], S: ShapeHandle, thin: float
) -> tuple[HistoryFeature, ...]:
    """The holes and pockets of ``S`` with margins that end half the way to what else it has
    inside their profile: a hole in one half of a clamp must not reach into the other."""
    patterns = {f.params["seed"]: f for f in features if f.kind == "pattern_circular"}
    out = list(features)
    for k, f in enumerate(features):
        if f.kind == "hole":
            places, both = _profiles(f, patterns.get(f.id)), bool(f.params["through"])
        elif f.kind == "pocket":  # drawn on its floor
            places, both = [(f.sketch, -np.asarray(f.sketch.plane.normal, float))], False
        else:
            continue
        margin, ahead = float(f.params["margin"]), math.inf
        for sketch, d in places:
            start = np.asarray(sketch.plane.origin, float)
            if f.kind == "pocket":
                start = start - float(f.params["depth"]) * d
            at = replace(sketch, plane=replace(sketch.plane, origin=plain(start)))
            before, beyond = gaps(S, at, d, float(f.params["depth"]), thin, within=2.0 * margin)
            ahead = min(ahead, before, beyond if both else math.inf)
        if thin < ahead < 2.0 * margin:  # nearer than that it touches, which the replay judges
            out[k] = replace(f, params=f.params | {"margin": 0.5 * ahead})
    return tuple(out)


def as_cut(f: HistoryFeature, before: float, beyond: float) -> HistoryFeature:
    """The prism ``f`` as a cut. The next material inside its profile is that far ``before`` its
    beginning and ``beyond`` its end (0: it is closed there, infinite: there is none)."""
    if before == 0.0 < beyond:
        f, before, beyond = from_the_other_end(f), beyond, before
    through = beyond > 0.0
    margin = cut_margin(profile_size(f.sketch), min(before, beyond) if through else before)
    how = {"margin": margin, "through": through, "through_all": False}
    (first, *more), *inner = f.sketch.loops
    if inner or more or first.kind != "circle" or margin == 0.0:
        return replace(f, params=f.params | {"operation": "cut"} | how)
    size = {
        "diameter": 2.0 * first.radius,
        "depth": f.params["distance"],
        "entry": list(f.sketch.plane.point(first.center)),
        "direction": f.params["direction"],
    }
    return replace(f, kind="hole", params=size | how, sketch=None)


def placed(f: HistoryFeature, body: ShapeHandle, cut: bool, thin: float) -> HistoryFeature:
    """A prism that is added to make ``body``, or ``cut`` from it: drawn where it stands, or where
    it opens."""
    if f.kind == "revolve":
        return replace(f, params=f.params | {"operation": "cut" if cut else "add"})
    length = float(f.params["distance"])
    before, beyond = gaps(body, f.sketch, f.params["direction"], length, thin)
    before, beyond = (0.0 if g <= thin else g for g in (before, beyond))
    if cut:
        return as_cut(f, before, beyond)
    if beyond == 0.0 < before:
        f = from_the_other_end(f)
    return replace(f, params=f.params | {"operation": "add"})


# -- through all -----------------------------------------------------------------------------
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


__all__ = [
    "as_cut",
    "cut_margin",
    "from_the_other_end",
    "placed",
    "with_clear_margins",
    "with_through_all",
]
