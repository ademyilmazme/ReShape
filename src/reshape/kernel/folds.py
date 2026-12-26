"""Borders that run to a point and come back on one line (report 42).

A wall of a turbine blade takes two faces that miss each other by less than the tolerance, and the
plane that cuts both has a step there. The wall gets the triangles of the step that lie between its
own borders (``recon.narrow``). At the open end of the step they reach into the plane, and a wedge
is left: 0.06 mm long, 0.04 mm wide in the plane, and of no width on the wall. The wall's border
runs to its point and back again. Two edges made of the two ways lie on each other, and a border
that touches itself bounds no valid face.

``folded`` finds such ways. There is one edge then, and it goes past them: what lies in the wedge is
as near to the other surface as that is to its own triangles."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

ALONG = 0.9  # cosine: two ways from one point go one way


def _long(X: np.ndarray) -> np.ndarray:
    """How far along the chain ``X`` each of its points is."""
    return np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(X, axis=0), axis=1))]


def _beside(X: np.ndarray, Y: np.ndarray) -> tuple[float, float]:
    """The largest distance of the points ``X`` from the chain ``Y``, and how far along it the last
    of them is."""
    ab = np.diff(Y, axis=0)
    size = np.linalg.norm(ab, axis=1)
    s = np.einsum("nkc,kc->nk", X[:, None] - Y[:-1], ab) / np.maximum(size, 1e-300) ** 2
    s = np.clip(s, 0.0, 1.0)
    off = np.linalg.norm(X[:, None] - Y[:-1] - s[..., None] * ab, axis=2)
    k = int(off[-1].argmin())
    return float(off.min(axis=1).max()), float(_long(Y)[k] + s[-1, k] * size[k])


def folded(V: np.ndarray, loops: dict, tips: set[int], feet: Callable, room: float) -> set[int]:
    """The vertices of the borders ``loops`` (per region its loops of ``(chain, neighbour)``
    segments) that an edge goes past: from each of the corners ``tips`` where the two ways, seen on
    the surface of one of the two regions, are one line to within ``room``, those of the shorter way
    and of the longer one as far as the shorter goes. ``feet(region, points)``: the points of its
    surface closest to them."""
    out: set[int] = set()
    done: set[tuple[int, ...]] = set()
    for r, borders in loops.items():
        for loop in borders:
            if len(loop) < 3:  # both sides of a strip that ends in a point twice: all of it
                continue
            for i, (way, nb) in enumerate(loop):
                back, before = loop[i - 1]
                keys = {min(tuple(c), tuple(reversed(c))) for c in (way, back)}
                if way[0] not in tips or before != nb or nb not in loops or keys & done:
                    continue
                a, b = list(reversed(back)), list(way)
                if (V[a[1]] - V[a[0]]) @ (V[b[1]] - V[b[0]]) <= 0.0:
                    continue
                if _long(V[a])[-1] > _long(V[b])[-1]:
                    a, b = b, a
                b = b[: int(np.searchsorted(_long(V[b]), 2.0 * _long(V[a])[-1] + 2.0 * room)) + 1]
                Y = feet(r, V[a + b])
                X, Y = Y[: len(a)], Y[len(a) :]
                off, at = _beside(X, Y)
                go = np.flatnonzero(_long(Y) > at + room)
                if off <= room and at >= ALONG * np.linalg.norm(X[-1] - X[0]) and len(go):
                    out.update(a[:-1], b[: go[0]])
                    done |= keys
    return out


__all__ = ["folded"]
