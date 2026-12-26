"""What no edit of a family can reach (report 43, sections 9 to 11).

Two kinds of statement, kept apart:

- **excluded in domain.** While a face stays a plane, or a cylinder whose axis lies within a stated
  distance and tilt of the best one, it misses the cold shape somewhere by at least a stated amount.
  That holds for every edit, of a number or of a definition, that leaves the face what it is. The
  bound is a weighted sum over places of the cold face; the best plane or cylinder is only used to
  find the weights.
- **locally inadequate.** The linear model of the controls at the end of the search can do no better
  than a stated amount. It says nothing of other controls or of values further away."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .fit import certified, least_maximum, linear

MOST_TILT = 0.05  # rad, of a plane in the domain of its bound
BENT_MM = 0.004  # what the tilt of an axis may add to the remainder
LOBES = range(2, 9)
FULL = math.radians(45.0)  # a hole in the angles of a face larger than this: no lobes are read
LEAST = 6  # places a bound is asked for
WHAT = {"plane": "plane", "cylinder": "cylinder"}


@dataclass(frozen=True, slots=True)
class FaceWitness:
    """``best_mm``: the largest miss of the best plane or cylinder; ``bound_mm``: what none within
    the ``domain`` can do without; ``lobes``: the waves around a cylinder that it leaves out."""

    face: int
    kind: str
    best_mm: float
    bound_mm: float
    domain: str
    lobes: Mapping[int, float] = field(default_factory=dict)

    def excluded(self, limit_mm: float) -> bool:
        return self.bound_mm > limit_mm

    def said(self, limit_mm: float) -> str:
        if not self.excluded(limit_mm):
            return f"a {self.kind} can come within {self.best_mm:.3f} mm of the cold face"
        text = (f"no {self.kind} with {self.domain} comes nearer to the cold face than "
                f"{self.bound_mm:.3f} mm")  # fmt: skip
        if self.lobes and max(self.lobes.values()) > 0.1 * limit_mm:
            n = max(self.lobes, key=self.lobes.__getitem__)
            text += f"; the rest is mostly a wave with {n} lobes of {self.lobes[n]:.3f} mm"
        return text

    def to_dict(self, limit_mm: float) -> dict[str, Any]:
        return {"face": self.face, "kind": self.kind, "best_mm": self.best_mm,
                "bound_mm": self.bound_mm, "domain": self.domain,
                "verdict": "excluded in domain" if self.excluded(limit_mm) else "not excluded",
                "waves_left_out_mm": {str(n): a for n, a in self.lobes.items()},
                "said": self.said(limit_mm)}  # fmt: skip


def _bound(columns: np.ndarray, r: np.ndarray, reach: np.ndarray,
           off: float) -> tuple[float, float, np.ndarray]:  # fmt: skip
    """(least largest miss, lower bound for all changes within ``reach`` whose true miss differs
    from the linear one by no more than ``off``, the best change)."""
    m = linear(-columns, r, 1.0, -reach, reach)
    z, level, weights = least_maximum(m)
    return level, max(certified(m, weights, off), 0.0), m.change(z)


def plane_bound(points: np.ndarray) -> tuple[float, float, str]:
    """(best, bound, domain) for the points of a cold face against every plane."""
    q = points - points.mean(axis=0)
    axes = np.linalg.svd(q, full_matrices=False)[2]
    u, v, h = (q @ a for a in axes)
    reach = np.array([MOST_TILT, MOST_TILT, 2.0 * np.abs(h).max() + 1.0])
    best, bound, _ = _bound(np.column_stack([u, v, np.ones(len(q))]), h, reach, 0.0)
    slant = 1.0 / math.sqrt(1.0 + 2.0 * MOST_TILT**2)  # heights are measured along one normal
    return best, bound * slant, f"a tilt of at most {math.degrees(MOST_TILT):.1f} deg"


def _axis_start(points: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(point, direction) of the axis that the normals point to."""
    e = np.linalg.svd(normals, full_matrices=False)[2][2]
    flat = np.eye(3) - np.outer(e, e)
    p, n = points @ flat, normals @ flat
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    a = np.eye(3)[None] - n[:, :, None] * n[:, None, :]
    c = np.linalg.lstsq(a.sum(axis=0), np.einsum("nij,nj->i", a, p), rcond=None)[0]
    return c + np.dot(points.mean(axis=0), e) * e, e


def _around(points, c, e):
    """Radii, angles and heights of the points in a frame of the axis."""
    u = np.cross(e, np.eye(3)[int(np.argmin(np.abs(e)))])
    u /= np.linalg.norm(u)
    v, q = np.cross(e, u), points - c
    return np.hypot(q @ u, q @ v), np.arctan2(q @ v, q @ u), q @ e, u, v


def _columns(angle: np.ndarray, height: np.ndarray, half: float) -> np.ndarray:
    """How a point's distance from the wall changes for shifts of the axis, for tilts that move its
    ends by 1 mm, and for the radius."""
    c, s, t = np.cos(angle), np.sin(angle), height / half
    return np.column_stack([c, s, c * t, s * t, np.ones(len(c))])


def cylinder_bound(points: np.ndarray, normals: np.ndarray,
                   ) -> tuple[float, float, str, dict[int, float]]:  # fmt: skip
    """(best, bound, domain, lobes) for the points of a cold face against every cylinder near the
    best one. ``normals`` belong to the first of the points.

    To first order a point at radius r and angle a misses by r - R - s cos(a) - t sin(a), with the
    shift (s, t) of the axis at its height. The true distance from a line is greater by at most
    S^2 / (2 (r - S)) for shifts up to S, and less by at most (r + S) k^2 / 2 for tilts up to k.
    The middle of this range is a change of the radius, which is free; half of it is taken off the
    bound."""
    c, e = _axis_start(points[: len(normals)], normals)
    for _ in range(20):
        r, angle, height, u, v = _around(points, c, e)
        middle = 0.5 * (height.max() + height.min())
        c, height = c + middle * e, height - middle
        half = max(float(np.abs(height).max()), 1e-6)
        got = np.linalg.lstsq(_columns(angle, height, half), r - r.mean(), rcond=1e-9)[0]
        c = c + got[0] * u + got[1] * v
        e = e + (got[2] * u + got[3] * v) / half
        e /= np.linalg.norm(e)
        if np.abs(got[:4]).max() < 1e-10:
            break
    r, angle, height, u, v = _around(points, c, e)
    miss = r - r.mean()
    size, radius = float(np.abs(miss).max()), float(r.min())
    tilt = min(MOST_TILT, math.sqrt(2.0 * BENT_MM / float(r.max())))
    shift, swing = 1.5 * size + 1e-3, min(1.5 * size + 1e-3, tilt * half)
    far = math.sqrt(2.0) * (shift + swing)
    domain = f"its axis within {shift:.2f} mm and {math.degrees(swing / half):.2f} deg of the best"
    reach = np.array([shift, shift, swing, swing, 2.0 * size + 1.0 + far])
    near = far < 0.5 * radius
    more = far**2 / (2.0 * (radius - far)) if near else 0.0
    less = 0.5 * (float(r.max()) + far) * 2.0 * (swing / half) ** 2
    best, bound, _ = _bound(_columns(angle, height, half), miss, reach, 0.5 * (more + less))
    return best, bound if near else 0.0, domain, _lobes(angle, miss)


def _lobes(angle: np.ndarray, miss: np.ndarray) -> dict[int, float]:
    """The amplitudes of the waves around a full turn; none for a face with a large gap."""
    order = np.sort(np.mod(angle, 2.0 * math.pi))
    gaps = np.diff(np.append(order, order[0] + 2.0 * math.pi))
    if gaps.max() > FULL or len(angle) < 4 * len(LOBES):
        return {}
    k = np.array([0, 1, *LOBES])
    waves = np.hstack([np.cos(np.outer(angle, k)), np.sin(np.outer(angle, k[1:]))])
    got = np.linalg.lstsq(waves, miss, rcond=1e-9)[0]
    return {int(n): float(math.hypot(got[j], got[len(k) - 1 + j]))
            for j, n in enumerate(k) if n >= 2}  # fmt: skip


def face_witness(face: int, kind: str, points: np.ndarray, normals: np.ndarray,
                 ) -> FaceWitness | None:  # fmt: skip
    """The bound for one cold face whose native face is a plane or a cylinder. ``normals`` may hold
    rows that are not numbers; only their points count then."""
    if kind not in WHAT or len(points) < LEAST:
        return None
    if kind == "plane":
        return FaceWitness(face, kind, *plane_bound(points))
    known = np.isfinite(normals).all(axis=1)
    if known.sum() < LEAST:
        return None
    # the axis is sought from the points with a normal; all points count for the bound
    try:
        best, bound, domain, lobes = cylinder_bound(
            np.vstack([points[known], points[~known]]), normals[known])  # fmt: skip
    except np.linalg.LinAlgError:
        return None
    return FaceWitness(face, kind, best, bound, domain, lobes)


def told_apart(jac: np.ndarray, names: list[str], least: float = 0.999) -> list[tuple[str, str]]:
    """Pairs of controls whose effects on the shape cannot be told apart: the shape does not say
    which of them to change."""
    size = np.linalg.norm(jac, axis=0)
    unit = jac / np.where(size > 0.0, size, 1.0)
    same = np.abs(unit.T @ unit)
    return [(names[i], names[j]) for i, j in zip(*np.nonzero(np.triu(same, 1) > least), strict=True)
            if size[i] > 0.0 and size[j] > 0.0]  # fmt: skip


__all__ = ["FaceWitness", "cylinder_bound", "face_witness", "plane_bound", "told_apart"]
