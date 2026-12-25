"""The base of a history: the solid that is left once its features are taken off.

It is one extrusion or one revolution (``parametric_profile``) of the body with everything taken
off or, where that is neither, of one with less; when none of the bodies is, several prisms along
one direction (``parametric_slabs``), if it is no turned one with something cut from it; and at
last, of the body with everything taken off, prisms in several directions
(``parametric_directions``). What is found is built and compared with the body before it counts. Its
profiles are then led on where that changes nothing (``parametric_room``).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

from ..ir.history import HistoryFeature
from ..kernel import ShapeHandle
from ..kernel.feature_geom import describe_solid
from ..kernel.guard import tried
from . import parametric_directions as PD
from . import parametric_profile as PP
from . import parametric_slabs as PS
from .parametric_check import deviation, rebuilt
from .parametric_features import same_surface
from .parametric_room import with_room

SAME_SHARE = 0.2  # of the tolerance: two side faces are one where the tolerance itself is too much

Features = tuple[HistoryFeature, ...]


@dataclass(frozen=True, slots=True, eq=False)
class _Body:
    solid: ShapeHandle
    F: list
    E: list


def _strictly(f, g, within: float) -> bool:
    return same_surface(f, g, SAME_SHARE * within)


def _wrong(features: Features, body: _Body, tol: float) -> str:
    """Why ``features`` do not give the body, or nothing."""
    got, why = tried("history_base", rebuilt, features, None, tol)
    if got is not None:
        found, failure = tried("history_base", deviation, got, body.solid, tol)
        why = failure if found is None else found
    return why


def _single(body: _Body, tol: float, turned: bool, over) -> tuple[Features, list[str]]:
    """One extrusion or revolution. Neighbouring side faces on one surface within the tolerance
    are one profile element; where that profile deviates, they are so within ``SAME_SHARE`` of
    it. A plain cylinder is an extrusion, that of a ``turned`` part a revolution."""
    notes: list[str] = []
    ways = [(PP.extrusion, same_surface), (PP.extrusion, _strictly), (PP.revolution, same_surface)]
    for recognise, same in ways[::-1] if turned else ways:
        name = recognise.__name__
        if same is _strictly and not (notes and "deviates" in notes[-1]):
            continue
        got, why = tried("history_base", recognise, body.F, body.E, tol, same)
        if got is not None:
            base, why = got
            if base is not None:
                why = _wrong((base,), body, tol)
                if not why:
                    return (base,), notes
        notes.append(f"{name}: {why}")
    return (), notes


def _layered(body: _Body, tol: float, turned: bool, over) -> tuple[Features, list[str]]:
    """Several prisms along one direction."""
    notes: list[str] = []
    plans, why = PS.layered(body.solid, body.F, tol, over)
    for features in plans:
        why = _wrong(features, body, tol)
        if not why:
            how = (body.solid, body.F, body.E, tol, over, features)
            blank, _ = tried("history_base", PD.turned_instead, *how)
            as_good = blank and not _wrong(blank, body, SAME_SHARE * tol)
            return blank if as_good else features, notes
        notes.append(f"prisms along one direction: {why}")
    return (), notes or [f"prisms along one direction: {why}"]


def _crossed(body: _Body, tol: float, turned: bool, over) -> tuple[Features, list[str]]:
    """Prisms in several directions."""
    what = "prisms in several directions"
    try:
        features = PD.in_directions(body.solid, body.F, body.E, tol, over)
    except TimeoutError as exc:
        over(True)
        return (), [f"{what}: {exc}"]
    if not features:
        return (), [f"{what}: none that leaves few pieces"]
    why = _wrong(features, body, tol)
    return ((), [f"{what}: {why}"]) if why else (features, [])


def _led_on(features: Features, body: _Body, tol: float, late) -> Features:
    """The same features with room to change, unless they do not build the body any more."""
    over = partial(late, "profiles that go on into the open")
    if len(features) < 2 or over():
        return features
    wider, _ = tried("history_room", with_room, features, body.solid, body.F, tol, over)
    return wider if wider and not _wrong(wider, body, tol) else features


def find_base(
    bodies: list[ShapeHandle], tol: float, turned: bool, late: Callable[..., bool]
) -> tuple[Features, int, list[str]]:
    """The base features of the last of ``bodies`` that has any, the number of that body, and why
    others are none (of the last body, what was tried first)."""
    described: dict[int, _Body] = {}
    notes: list[str] = []
    last = len(bodies) - 1
    ways = (
        (_single, 0, "the base"),
        (_layered, 0, "a base of several prisms"),
        (_crossed, last, "a base of prisms in several directions"),
    )
    for way, first, what in ways:
        over = partial(late, what)
        for k in range(last, first - 1, -1):
            if over():
                return (), last, notes
            if k not in described:
                described[k] = _Body(bodies[k], *describe_solid(bodies[k]))
            got, why = tried("history_base", way, described[k], tol, turned, over)
            base, found = got if got is not None else ((), [why])
            if k == last:
                notes += found
            if base:
                return _led_on(base, described[k], tol, late), k, notes
    return (), last, notes


__all__ = ["find_base"]
