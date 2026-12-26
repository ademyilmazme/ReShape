"""How exactly the vertices of a mesh lie on the surfaces of its part, as its planar facets show it
(``exactsplit`` chooses the band of its search by it).

A planar facet of several triangles misses its plane by the noise of the vertices and by what the
facet itself is curved: triangles that turn by less than ``meshctx.COPLANAR_RAD`` one after another
are one facet, and on a finely meshed freeform wall such a chain bends through several hundredths of
a millimetre. The chains have more triangles than any plane of the part, so the median over the
facets with the most triangles says how the walls bend (a turbine blade of 1.9 million triangles:
0.0047 mm, where its vertices are exact to 0.00002). The noise, on the other hand, is in every
facet: where many of them have vertices to spare, it is no more than what the quietest quarter
shows. Facets along a coordinate plane are left out of that quarter, and those of two lines (a
strip of a hole in several rows): rounded coordinates are the same there, and the facet is flat
whatever the noise.
"""

from __future__ import annotations

import numpy as np

from . import fits as F
from .identify import DOF
from .meshctx import on_two_lines

PLANES_JUDGED = 12  # planar facets that tell the precision
SPARE = 12  # vertices beyond the three that make a plane: such a facet shows the noise
QUARTER = 0.25  # of those facets, the quietest
ALONG = 1.0 - 1e-9  # largest part of a normal: the facet lies along a coordinate plane


def precision(V: np.ndarray, T: np.ndarray, facet: np.ndarray, size: np.ndarray) -> float:
    """The distance (mm) of the vertices from the planar facets they are on: the median over those
    with the most triangles, or the lower quartile over all that have ``SPARE`` vertices, where
    that is less and there are ``PLANES_JUDGED`` of them (0: none to tell, a mesh without three
    coplanar triangles is judged by the finer band). ``facet``: per triangle its planar facet
    (-1: none), of ``size`` triangles."""
    order = np.argsort(facet, kind="stable")
    at = np.searchsorted(facet[order], np.arange(len(size) + 1))

    def fitted(k: int):
        P = V[np.unique(T[order[at[k] : at[k + 1]]])]
        return P, F.fit_plane(P) if len(P) > DOF["plane"] else None

    by_size = np.argsort(-size, kind="stable")
    by_size = by_size[size[by_size] >= 3]
    big = [f for _P, f in map(fitted, by_size[:PLANES_JUDGED].tolist()) if f is not None]
    typical = float(np.median([f.max_resid for f in big])) if big else 0.0
    if typical <= 0.0:
        return typical
    told = [f.max_resid for P, f in map(fitted, by_size.tolist())
            if f is not None and len(P) >= DOF["plane"] + SPARE
            and np.abs(np.asarray(f.params["n"], float)).max() < ALONG
            and not on_two_lines(P, typical)]  # fmt: skip
    if len(told) < PLANES_JUDGED:
        return typical
    return min(typical, float(np.quantile(told, QUARTER)))


__all__ = ["precision"]
