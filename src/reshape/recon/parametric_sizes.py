"""How far apart two sizes of a part may be and still be one.

The faces of a reconstructed part are fitted one by one, so its equal radii are not quite equal: the
holes of a bolt circle came out 0.0035 mm apart, the rounded corners of a cover plate 0.02. In a
part whose faces are exact, radii that differ are two: fillets of 1.9812 and 2 mm, holes of 4.2 and
4.3 mm for taps and for screws on one circle. Taken for one within the whole tolerance, they get a
radius that no face of the part has, and the comparison of the solids cannot tell.

Which kind of part it is, its radii say. In an exact one most of those that have a near one have an
equal one, on another surface; in a noisy one hardly any (2 of 16 on that cover plate)."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .parametric_features import same_surface

EQUAL_MM = 1e-5  # what the rounding of a file leaves
EXACT_SHARE = 0.05  # of the tolerance: sizes of an exact part that are one
NOISY_SHARE = 0.3  # ... and of a noisy one
MOST = 0.5  # of the radii with a near one have an equal one, in an exact part


def one_size_mm(F, tol: float) -> float:
    """For the described faces ``F`` of a whole part: the difference up to which two of its radii,
    depths or places are one."""
    known = sorted((float(f.frame["r" if f.kind == "torus" else "R"]), f.index)
                   for f in F if f.kind in ("cylinder", "sphere", "torus"))  # fmt: skip
    if not known:
        return NOISY_SHARE * tol
    r = np.array([radius for radius, _ in known])
    gaps = np.diff(r, prepend=-np.inf, append=np.inf)
    starts = np.flatnonzero(gaps > EQUAL_MM)
    near = equal = 0
    for a, b in zip(starts[:-1], starts[1:], strict=True):  # the equal ones of each size
        faces = [F[i] for _, i in known[a:b]]
        if any(not same_surface(faces[0], f, EQUAL_MM) for f in faces[1:]):
            equal += b - a
        elif min(gaps[a], gaps[b]) > NOISY_SHARE * tol:
            continue
        near += b - a
    return (EXACT_SHARE if equal and equal >= MOST * near else NOISY_SHARE) * tol


def middle(sizes: Iterable[float]) -> float:
    """The one for sizes that are one: a size that the part has."""
    s = sorted(sizes)
    return float(s[len(s) // 2])


__all__ = ["middle", "one_size_mm"]
