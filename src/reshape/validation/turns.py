"""S4 within one face: a place of its surface that a face has twice.

A ring on a cylinder whose ends have run past each other, or the wall of a pipe with a window at its
seam whose two sides have, covers a part of the cylinder twice. The faces are valid for the kernel,
and the two points at such a place have the same position on the surface, a turn apart in the
parameters: the seam of every closed face looks like that as well. ``kernel.seams`` tells the faces
that go round once from the others, and the exact test (``facesep``) leaves those open. Here the
evidence is looked for: along ``LINES`` lines of the other parameter the pieces inside the trimming
curves are compared with the same pieces a turn further on. A place inside both times, and clear of
the face's edges by more than their tolerance, is a contact of the face with itself; that none is
found shows nothing."""

from __future__ import annotations

import numpy as np

from ..core.errors import KernelError
from ..kernel.bezier import face_patches
from ..kernel.selfint import SIGeometry
from .witness import Edges

LINES = 255
TRIES = 16  # places looked at, the widest pieces first
HOW = "the face covers this place twice: it goes round its surface more than once"


def covered_twice(geo: SIGeometry, edges: Edges, k: int) -> dict | None:
    """The record of a place that face ``k`` has twice (``None``: none is found). ``edges``: of the
    same shape."""
    try:
        trim = face_patches(edges.h, k).trim
        for d, turn in enumerate(geo.turns(k)):
            for u, v in _places(trim, d, turn) if turn > 0.0 and len(trim) else ():
                x = geo.value(k, u, v)
                if edges.beside(k, x) is None:
                    return {"face": k + 1, "how": HOW, "witness": x.tolist(), "margin": 0.0}
    except KernelError:
        return None
    return None


def _places(trim: np.ndarray, d: int, turn: float) -> list[tuple[float, float]]:
    """``(u, v)`` in the middle of the widest pieces of the lines that are inside the closed outline
    ``trim`` and inside it a ``turn`` earlier in the direction ``d`` too."""
    x, y = trim[..., d], trim[..., 1 - d]
    found = []
    for at in np.linspace(y.min(), y.max(), LINES + 2)[1:-1].tolist():
        on = (y[:, 0] <= at) != (y[:, 1] <= at)
        (x0, x1), (y0, y1) = x[on].T, y[on].T
        cut = np.sort(x0 + (at - y0) / (y1 - y0) * (x1 - x0))
        if len(cut) % 2:
            continue
        lo, hi = cut[::2], cut[1::2]
        a = np.maximum(lo[:, None], lo[None] + turn)
        b = np.minimum(hi[:, None], hi[None] + turn)
        if len(lo) and (wide := b - a).max() > 0.0:
            i = np.unravel_index(wide.argmax(), wide.shape)
            found.append((float(wide[i]), 0.5 * float(a[i] + b[i]), at))
    found.sort(reverse=True)
    return [(p, q) if d == 0 else (q, p) for _, p, q in found[:TRIES]]


__all__ = ["covered_twice"]
