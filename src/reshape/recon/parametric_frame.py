"""Directions, points and sketch frames of ``recon.parametric``, free of numerical dust.

What is read from a B-Rep carries components such as 1e-20 (62 of 108 feature histories had some),
and a CAD system would turn them into dimensions. A component below ``DUST`` of a unit vector is
zero here and the vector has unit length again; a coordinate below ``CONFUSION_MM``, the distance
at which OpenCascade takes two points for one, is zero. A real tilt stays what it is: on noisy
parts they are 1.5e-5 to 1.9e-4 rad, and 1.9e-4 rad is 0.019 mm over 100 mm.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ir.history import SketchPlane

DUST = 1e-9
CONFUSION_MM = 1e-7


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def clean_direction(v) -> np.ndarray:
    """``v`` with unit length and without dust."""
    v = unit(v)
    return unit(np.where(np.abs(v) < DUST, 0.0, v))


def clean_point(p) -> np.ndarray:
    p = np.asarray(p, float)
    return np.where(np.abs(p) < CONFUSION_MM, 0.0, p)


def plain(v) -> tuple[float, ...]:
    """Plain Python floats (the IR is JSON data)."""
    return tuple(float(x) + 0.0 for x in v)


def across(normal: np.ndarray) -> np.ndarray:
    """An axis in the plane across ``normal``: the global axis closest to that plane, projected."""
    k = int(np.argmin(np.abs(normal)))
    e = np.zeros(3)
    e[k] = 1.0
    return clean_direction(e - (e @ normal) * normal)


@dataclass(frozen=True, slots=True, eq=False)
class Frame:
    """A sketch plane: ``origin``, unit ``normal`` and the in-plane axes ``x`` and ``y = normal x
    x`` (right-handed)."""

    origin: np.ndarray
    normal: np.ndarray
    x: np.ndarray
    y: np.ndarray

    @classmethod
    def at(cls, normal, height: float = 0.0, x=None) -> Frame:
        """The plane across ``normal`` at ``height`` along it, its origin the foot of the global
        one; ``x``: an axis in the plane (default ``across``)."""
        n = clean_direction(normal)
        return cls.through(clean_point(float(height) * n), n, across(n) if x is None else x)

    @classmethod
    def through(cls, origin, normal, x) -> Frame:
        n = clean_direction(normal)
        x = np.asarray(x, float)
        x = clean_direction(x - (x @ n) * n)
        return cls(np.asarray(origin, float), n, x, np.cross(n, x))

    def uv(self, points) -> np.ndarray:
        """Sketch coordinates of one point or of several, seen along the normal."""
        q = np.asarray(points, float) - self.origin
        return np.stack([q @ self.x, q @ self.y], axis=-1)

    def height(self, points) -> np.ndarray:
        return (np.asarray(points, float) - self.origin) @ self.normal

    def plane(self) -> SketchPlane:
        return SketchPlane(plain(self.origin), plain(self.normal), plain(self.x))


__all__ = [
    "CONFUSION_MM",
    "DUST",
    "Frame",
    "across",
    "clean_direction",
    "clean_point",
    "plain",
    "unit",
]
