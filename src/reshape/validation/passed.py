"""Faces that are close together on the reference and have passed through each other (report 39).

A near-contact that the reference has as well is set aside (D2), cell by cell (``inherited``).
When a morph pushes two such faces through each other, the cells left open are those along the
curve where they cross, and there the reference's are close indeed; beyond it the faces are apart
again, on the wrong side. A slit 1e-4 mm wide whose walls had passed through each other by 0.05 mm
was reported as a contact of the reference, and the part as a success.

So one face is followed from those cells outward, eight ways, until it is farther from the
other than the clear margin, and the side of it on which it lies there is compared with the side
on which the same material point lies on the reference. Two sides: the faces have passed
through each other by more than the clear margin, and the point is a witness of it. Faces that
coincide on the reference have nothing between them (a wall of no thickness is no part): they may
come apart but not go through each other.

Like the witness search this only finds: nothing is cleared by it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from ..core.errors import KernelError
from ..geometry.primitives import AnalyticFace
from ..kernel.selfint import Foot

SEEDS = 6  # cells from which a face is followed
WAYS = 8
DOUBLINGS = 14  # of the first step, half a clear margin: 8 mm
SIDE_MM = 1e-6  # a point closer to a face is on neither side of it


def _beyond(geo, k: int, p: np.ndarray, near=None) -> tuple[float, Foot] | None:
    """Signed distance of ``p`` from face ``k`` (positive: outside of the material there) and the
    nearest point, when that is inside the trimmed face. ``near``: ``SIGeometry.foot``."""
    foot = geo.foot(k, p, near)
    if foot is None or foot.uv is None:
        return None
    n = geo.evaluate(k, np.reshape(foot.uv, (1, 2)))[1][0]
    return (float((p - foot.point) @ n), foot) if np.isfinite(n).all() else None


def _place(off: float, k: int) -> str:
    return f"{abs(off):.2g} mm {'behind' if off < 0.0 else 'in front of'} face {k + 1}"


def _follow(geo, i: int, j: int, at: np.ndarray, near, turn: float, cm: float):
    """The first point of face ``i`` on the way ``turn`` from its parameters ``at`` that is more
    than ``cm`` from face ``j``: its parameters, itself and ``_beyond``. ``None``: one of them
    ends. ``near``: the parameters of face ``j`` there."""
    met = geo.evaluate(i, at[None])[2][0]
    if not (met > 0.0).all():
        return None
    u0, u1, v0, v1 = geo.bounds(i)
    way = np.array([math.cos(turn), math.sin(turn)]) / met
    for step in (0.0, *(0.5 * cm * 2.0**n for n in range(DOUBLINGS + 1))):
        uv = at + step * way
        if not (u0 <= uv[0] <= u1 and v0 <= uv[1] <= v1):
            return None
        p = geo.value(i, *uv)
        side = _beyond(geo, j, p, near) if geo.inside(i, *uv.tolist()) else None
        if side is None:
            return None
        if abs(side[0]) > cm:
            return uv, p, *side
        near = side[1].uv
    return None


def passed_through(geo, ref_geo, i: int, j: int, seeds, cm: float,
                   refits: Mapping[int, AnalyticFace] | None = None) -> dict | None:  # fmt: skip
    """A place where faces ``i`` and ``j`` of the result (``geo``) have passed through each other
    by more than ``cm`` (module doc), found from ``seeds``, parameters ``(M, 4)`` of places where
    they are as close on the reference (``ref_geo``); ``None``: none found. ``refits``: faces that
    stay analytic."""
    seeds = np.reshape(np.asarray(seeds, float), (-1, 4))
    pick = np.unique(np.linspace(0, len(seeds) - 1, min(len(seeds), SEEDS)).astype(int))
    for a, b, cols in ((i, j, [0, 1, 2, 3]), (j, i, [2, 3, 0, 1])):
        for at in seeds[pick][:, cols] if len(seeds) else ():
            for way in range(WAYS):
                try:
                    found = _follow(geo, a, b, at[:2], at[2:], 2.0 * math.pi * way / WAYS, cm)
                    if found is None:
                        continue
                    uv, p, off, foot = found
                    q = foot.point
                    was = (refits[a].before(p[None])[0] if refits and a in refits
                           else ref_geo.value(a, *uv))  # fmt: skip
                    side = _beyond(ref_geo, b, was, None if refits and b in refits else foot.uv)
                except KernelError:
                    continue
                if side is None or (side[0] < -SIDE_MM) == (off < 0.0):
                    continue
                return {
                    "pair": [a + 1, b + 1], "distance_mm": abs(off), "margin": abs(off),
                    "points": [p.tolist(), q.tolist()], "witness": (0.5 * (p + q)).tolist(),
                    "reference_gap_mm": side[0], "evidence": "numerical",
                    "how": "the faces have passed through each other: a point of face "
                           f"{a + 1} {_place(side[0], b)} on the reference is {_place(off, b)} now",
                }  # fmt: skip
    return None


__all__ = ["passed_through"]
