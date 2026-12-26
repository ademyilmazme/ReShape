"""The parameter round a wall as a harmonic function on it (``sections``).

By arc length from an anchor the sections have to show the same corners and the same sharpest end
from one end of the wall to the other (``anchors``). A wall that changes its outline does not: the
root of a turbine blade is a rounded rectangle below and the outline of an airfoil above, one corner
becomes two, and the anchor passes from the one to the other. The surface through sections
numbered that way folds there.

Here the bridged sections are the rows of a closed band of triangles, and u on it is the function
of the least sum of squared slopes that grows by one round the wall: harmonic, free at both ends.
Its lines of constant u run from end to end and do not cross, they meet the sections nearly at right
angles and follow a corner wherever it goes, and none of it depends on where a section begins.
(The map of ``tube`` is harmonic too, but on the wall with its openings, whose edges it has to
straighten: at a deep notch of an end it bends sharply.)
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .anchors import arc, at
from .slicing import Section
from .tube import _cot_weights

ROUND = 360  # points of a section in the band


def _rows(secs: list[Section]) -> tuple[np.ndarray, np.ndarray]:
    """``ROUND`` points evenly along each section, the first of each beside the first of the next
    (the turn that brings the whole of the one nearest to the other), and at which length of the
    section it begins."""
    g = np.arange(ROUND) / ROUND
    rows, start = np.zeros((len(secs), ROUND, 3)), np.zeros(len(secs))
    for k, sc in enumerate(secs):
        s, L = arc(sc.xyz)
        rows[k] = at(sc.xyz, s, L, L * g)
        if k:
            a, b = (np.fft.rfft(X - X.mean(axis=0), axis=0) for X in (rows[k], rows[k - 1]))
            turn = int(np.argmax(np.fft.irfft((a * np.conj(b)).sum(axis=1), ROUND)))
            start[k] = L * turn / ROUND
            rows[k] = at(sc.xyz, s, L, start[k] + L * g)
    return rows, start


def _band(rows: np.ndarray) -> np.ndarray:
    """The triangles between the rows, each cell cut along its shorter diagonal."""
    n = len(rows)
    a = np.arange(n * ROUND).reshape(n, ROUND)
    b = np.roll(a, -1, axis=1)
    a, b, c, d = a[:-1].ravel(), b[:-1].ravel(), a[1:].ravel(), b[1:].ravel()
    V = rows.reshape(-1, 3)
    one = np.linalg.norm(V[a] - V[d], axis=1) <= np.linalg.norm(V[b] - V[c], axis=1)
    first = np.where(one[:, None], np.c_[a, b, d], np.c_[a, b, c])
    return np.concatenate([first, np.where(one[:, None], np.c_[a, d, c], np.c_[b, d, c])])


def harmonic(secs: list[Section]) -> list[Section] | None:
    """The sections with the parameters of their points from the harmonic function round the wall,
    each beginning where this is zero (no corner there: the surface is closed smoothly). ``None``
    where it does not grow all the way round a section."""
    rows, start = _rows(secs)
    n = len(secs) * ROUND
    W = _cot_weights(rows.reshape(-1, 3), _band(rows), n).tocoo()
    step = W.col % ROUND - W.row % ROUND  # over the seam it grows by one more
    over = np.where(step == 1 - ROUND, 1.0, np.where(step == ROUND - 1, -1.0, 0.0))
    rhs = np.bincount(W.row, W.data * over, n)
    K = (sp.diags(np.bincount(W.row, W.data, n)) - W).tocsc()
    u = np.zeros(n)
    u[1:] = spla.spsolve(K[1:, 1:], rhs[1:])  # (one value is free)
    u = u.reshape(len(secs), ROUND)
    u = np.c_[u, u[:, 0] + 1.0]
    if not (np.diff(u, axis=1) > 0.0).all():
        return None
    out = []
    g = np.arange(ROUND + 1) / ROUND
    for sc, first, row in zip(secs, start, u, strict=True):
        s, L = arc(sc.xyz)
        whole = np.floor(row[0]) + 1.0  # the first zero after the start of the row
        zero = (first + L * float(np.interp(whole, row, g))) % L
        X = np.concatenate([sc.xyz, at(sc.xyz, s, L, np.array([zero]))])
        i = int(np.searchsorted(s, zero, side="right")) - 1  # (between this point and the next)
        on = np.r_[sc.on, min(sc.on[i], sc.on[(i + 1) % len(s)])]
        t = np.interp(np.mod(s - first, L) / L, g, row) - whole
        t = np.r_[t + (t < 0.0), 0.0]
        order = np.argsort(t[:-1], kind="stable")
        order = np.r_[len(s), order[np.diff(np.r_[0.0, t[order]]) > 0.0]]
        out.append(replace(sc, xyz=X[order], on=on[order], u=t[order], corner=False))
    return out


__all__ = ["harmonic"]
