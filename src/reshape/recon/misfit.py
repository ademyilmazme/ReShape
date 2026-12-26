"""What the vertices of a region say about its surface, and all regions about the mesh (report 39).

A region is accepted when its vertices are within the fit tolerance (0.05 mm at the default
target) of its surface. On a CAD export the vertices lie on the part's own faces to 1e-5 mm, so a
cylinder that misses them by 0.012 mm is accepted and is still no face of the part: it stands for
two faces, or for a piece of a freeform one (ABC 2238, 2562). The misfit tells the two apart once
the noise of the mesh is known:

    sigma_r^2 = SS_r / (n_r - p_r)      per region: residual sum of squares, vertices, parameters
    noise     = lower quartile of sigma_r over the regions with ``MIN_FREE`` spare vertices

The quartile is taken over the regions and over their vertices, and the smaller one counts: on a
noisy mesh every region shows the noise, and on an exact one the true faces do, however many
patches stand for freeform ones. A region is ``sound`` when its misfit is within ``OUTLIER`` times
the noise, or below ``SOUND_MM``, the accuracy CAD systems keep at their own edges."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import fits as F
from .meshgraph import members

PARAMETERS = {"plane": 3, "sphere": 4, "cylinder": 5, "cone": 6, "torus": 7}
MIN_FREE = 3  # vertices beyond the parameters: with fewer a misfit says little about the noise
QUARTILE = 0.25
OUTLIER = 5.0  # times the noise: a surface with this misfit is not the part's own ...
SOUND_MM = 1e-3  # ... unless its misfit is this small
INLIER_TOLS = 2.0  # fit tolerances: vertices farther off belong to a neighbour


@dataclass(frozen=True, slots=True, eq=False)
class Misfit:
    """Per region with an analytic surface: the vertices it stands on, the largest and the
    summed squared distance of them, and its standard deviation (at least the noise)."""

    noise: float
    points: dict[int, np.ndarray]
    worst: dict[int, float]
    square: dict[int, float]
    sigma: dict[int, float]
    free: dict[int, int]  # vertices beyond the surface's parameters

    @property
    def accuracy(self) -> float:
        """Largest misfit of a surface of the part itself."""
        return max(OUTLIER * self.noise, SOUND_MM)

    @property
    def exact(self) -> bool:
        """Do the vertices of the mesh lie on the part's own faces?"""
        return self.noise <= SOUND_MM and any(self.told(r) for r in self.free)

    def sound(self, r: int) -> bool:
        return self.sigma.get(r, np.inf) <= self.accuracy

    def told(self, r: int) -> bool:
        """Are there vertices enough for the misfit to say anything? Two triangles of a tube
        are exactly a plane."""
        return self.free.get(r, 0) >= MIN_FREE


def _lower_quartile(s: np.ndarray, weight: np.ndarray) -> float:
    order = np.argsort(s, kind="stable")
    share = np.cumsum(weight[order]) / weight.sum()
    return float(s[order][np.searchsorted(share, QUARTILE)])


def misfit(V: np.ndarray, T: np.ndarray, labels: np.ndarray, fits: dict, tau: float) -> Misfit:
    """The misfits of the regions ``labels`` with the surfaces ``fits`` (``{region: (kind,
    params)}``); B-splines, which approximate, are left out."""
    points, worst, square, spread, free = {}, {}, {}, {}, {}
    tris_of = members(labels, fits)
    for r, (kind, g) in fits.items():
        if kind not in PARAMETERS:
            continue
        P = V[np.unique(T[tris_of[r]])]
        d = np.abs(F.residuals(kind, g, P))
        on = d <= INLIER_TOLS * tau
        if not on.any():
            on[:] = True
        points[r], worst[r] = P[on], float(d[on].max(initial=0.0))
        square[r] = float(d[on] @ d[on])
        free[r] = int(on.sum()) - PARAMETERS[kind]
        spread[r] = float(np.sqrt(square[r] / max(free[r], 1)))
    noise = float(np.spacing(np.float32(np.abs(V).max()))) if len(V) else 0.0
    sure = [r for r in spread if free[r] >= MIN_FREE] or list(spread)
    if sure:
        s = np.array([spread[r] for r in sure])
        w = np.array([max(free[r], 1) for r in sure], float)
        noise = max(noise, min(_lower_quartile(s, np.ones(len(s))), _lower_quartile(s, w)))
    sigma = {r: max(s, noise) for r, s in spread.items()}
    return Misfit(noise, points, worst, square, sigma, free)


__all__ = ["MIN_FREE", "OUTLIER", "PARAMETERS", "SOUND_MM", "Misfit", "misfit"]
