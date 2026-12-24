"""Pole nets as unknowns of a fit: which poles move together, design rows, exact refinement.

Shared by the morph (``morph``) and the surface network (``surfnet``). Everything is exact on the
surface: a refined or elevated net describes the same patch.

**Ties** (``pole_ties``). Two sides of a closed net and the poles of a collapsed side are one
point and move as one. And a net can have knots where its basis is only continuous: a converted
circle has one at every arc, a cubic of a STEP file one at every triple knot. The surface is smooth
there because the pole ``M`` on the knot lies on the segment between its neighbours ``A`` and
``B``, ``M = (1 - s) A + s B``. Moved on its own it leaves the segment, and the face gets a crease
that no edge of the part shows: 81 of 511 such lines of SimJEB 459 were turned by more than one
degree, five by more than 20 (report 39). So its move is that of its neighbours, ``(1 - s) dA + s
dB``: an affine map keeps this exactly, the unknown is eliminated, and what is left is as smooth
as the reference. A line that is a crease in the reference stays free."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from .bcurve import Curve
from .bspline import Patch, clamp_and_elevate, distinct_spans

POLE_TIE_MM = 1e-9  # poles this close coincide (``pole_ties``)
SMOOTH_RAD = 1e-3  # the poles before, on and after a smooth knot turn by less than this
SUBSTITUTIONS = 4  # of ties into ties, before their system is solved as a whole


@dataclass(frozen=True, slots=True, eq=False)
class PoleTies:
    """The moves of the poles from those of the unknowns that remain."""

    matrix: sp.csr_array  # (n_poles, n): every row adds up to one
    own: np.ndarray  # (n_poles,) the unknown a pole is; -1: a combination of its neighbours'

    @property
    def n(self) -> int:
        return self.matrix.shape[1]

    def reduce(self, x: np.ndarray) -> np.ndarray:
        """The unknowns of moves ``x`` given for every pole: the mean over poles that are one."""
        on = self.own >= 0
        out = np.zeros((self.n, x.shape[1]))
        np.add.at(out, self.own[on], x[on])
        return out / np.bincount(self.own[on], minlength=self.n)[:, None]


def _smooth_rows(P: np.ndarray, knots: np.ndarray, p: int):
    """``(row, before, after, share, smooth)`` of the pole rows (first index of ``P``) on a knot
    where the basis is only continuous and on the seam of a closed net: per pole of the row, where
    it lies between its neighbours and whether the three are in line."""
    n = len(P)
    x, first, times = np.unique(knots, return_index=True, return_counts=True)
    rows = [(i - 1, i - 2, i) for t, i, m in zip(x, first.tolist(), times.tolist(), strict=True)
            if m == p and knots[p] < t < knots[n]]  # fmt: skip
    if n > 3 and np.abs(P[0] - P[-1]).max() < POLE_TIE_MM:
        rows.append((0, n - 2, 1))
    for row, before, after in rows:
        a, b = P[row] - P[before], P[after] - P[row]
        c, la, lb = a + b, np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
        cc = np.einsum("ij,ij->i", c, c)
        long = cc > POLE_TIE_MM**2
        share = np.clip(np.einsum("ij,ij->i", a, c) / np.where(long, cc, 1.0), 0.0, 1.0)
        share = np.where(long, share, np.median(share[long]) if long.any() else 0.5)
        off = np.linalg.norm(a - share[:, None] * c, axis=1)
        ok = off <= SMOOTH_RAD * np.minimum(la, lb) + POLE_TIE_MM
        yield row, before, after, share, ok & (np.einsum("ij,ij->i", a, b) >= 0.0)


def _resolved(on_out: sp.csr_array, on_free: sp.csr_array) -> sp.csr_array:
    """``X = on_free + on_out X``. Where two smooth lines cross the neighbours are combinations
    themselves: one or two substitutions end it. Only the lines of a net of degree one hang
    together from end to end."""
    out, step = on_free, on_free
    for _ in range(SUBSTITUTIONS):
        step = on_out @ step
        if not step.count_nonzero():
            return out
        out = out + step
    rest = sp.csc_array(sp.eye_array(on_out.shape[0]) - on_out)
    return sp.csr_array(spsolve(rest, sp.csc_array(on_free)).reshape(on_free.shape))


def _combined(red: np.ndarray, smooth: dict[int, tuple[int, int, float]]) -> PoleTies:
    """The ties of poles that are one unknown (``red``) and of unknowns that lie between two others
    (``smooth``: unknown -> the two, and its share of the way)."""
    n = int(red.max()) + 1
    out = np.array(sorted(smooth), dtype=np.int64)
    free = np.setdiff1d(np.arange(n), out)
    new = np.full(n, -1)
    new[free] = np.arange(len(free))
    whole = sp.csr_array((np.ones(len(free)), (free, new[free])), shape=(n, len(free)))
    if len(out):
        a, b, s = (np.array([smooth[k][i] for k in out.tolist()]) for i in range(3))
        r = np.arange(len(out))
        M = sp.csr_array((np.r_[1.0 - s, s], (np.r_[r, r], np.r_[a, b])), shape=(len(out), n))
        on_free = _resolved(M[:, out], M[:, free])
        whole = whole + sp.csr_array((np.ones(len(out)), (out, r)), shape=(n, len(out))) @ on_free
    group = sp.csr_array((np.ones(len(red)), (np.arange(len(red)), red)), shape=(len(red), n))
    return PoleTies(sp.csr_array(group @ whole), new[red])


def curve_ties(c: Curve) -> PoleTies:
    """The ties of the poles of a curve: its ends when it is closed, and its smooth knots."""
    red = np.arange(c.n)
    if c.n > 1 and np.abs(c.poles[0] - c.poles[-1]).max() < POLE_TIE_MM:
        red[-1] = 0
    return _combined(red, {int(red[m]): (int(red[a]), int(red[b]), float(s[0]))
                           for m, a, b, s, ok in _smooth_rows(c.poles[:, None], c.knots, c.p)
                           if ok[0] and red[m] not in (red[a], red[b])})  # fmt: skip


def pole_ties(patch: Patch) -> PoleTies:
    """The ties of the poles of a patch (module docstring)."""
    red, P = _coincident(patch), patch.poles
    grid = red.reshape(patch.nu, patch.nv)
    smooth: dict[int, tuple[int, int, float]] = {}
    for Q, g, knots, p in ((P, grid, patch.uknots, patch.p),
                           (np.swapaxes(P, 0, 1), grid.T, patch.vknots, patch.q)):  # fmt: skip
        for row, before, after, share, ok in _smooth_rows(Q, knots, p):
            for m, a, b, s in zip(*(x[ok].tolist() for x in (g[row], g[before], g[after], share)),
                                  strict=True):  # fmt: skip
                if m not in (a, b):  # on a collapsed side they are one point
                    smooth.setdefault(m, (a, b, s))
    return _combined(red, smooth)


def _coincident(patch: Patch, tol: float = POLE_TIE_MM) -> np.ndarray:
    """One index per pole; seam rows that coincide and collapsed rows share theirs."""
    nu, nv = patch.nu, patch.nv
    P = patch.poles
    parent = np.arange(nu * nv)

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    if nu > 1 and np.abs(P[0] - P[-1]).max() < tol:
        for j in range(nv):
            union(j, (nu - 1) * nv + j)
    if nv > 1 and np.abs(P[:, 0] - P[:, -1]).max() < tol:
        for i in range(nu):
            union(i * nv, i * nv + nv - 1)
    for i in range(nu):
        if nv > 1 and np.ptp(P[i], axis=0).max() < tol:
            for j in range(1, nv):
                union(i * nv, i * nv + j)
    for j in range(nv):
        if nu > 1 and np.ptp(P[:, j], axis=0).max() < tol:
            for i in range(1, nu):
                union(j, i * nv + j)
    roots = np.array([find(a) for a in range(nu * nv)])
    return np.unique(roots, return_inverse=True)[1].ravel()


def tied_ends(patch: Patch) -> tuple[bool, bool, bool, bool]:
    """Which ends (u low, u high, v low, v high) of a clamped patch hold poles that move together
    (``pole_ties``): a collapsed side, or the two sides of a closed one. The surface is not
    continued past them."""
    P, out = patch.poles, []
    for X in (P, np.swapaxes(P, 0, 1)):
        closed = float(np.abs(X[0] - X[-1]).max()) < POLE_TIE_MM
        out += [closed or float(np.ptp(x, axis=0).max()) < POLE_TIE_MM for x in (X[0], X[-1])]
    return tuple(out)


def design(patch: Patch, uv: np.ndarray) -> sp.csr_array:
    rows, cols, (vals,) = patch.design_coo(uv[:, 0], uv[:, 1])
    return sp.csr_array((vals, (rows, cols)), shape=(len(uv), patch.n_poles))


def second_differences(nu: int, nv: int) -> sp.csr_array:
    """Second differences of a (nu, nv) pole grid along both index directions (rows of +1, -2,
    +1); for a curve pass ``nv = 1``."""
    idx = np.arange(nu * nv).reshape(nu, nv)
    trip = []
    if nu > 2:
        trip.append((idx[:-2].ravel(), idx[1:-1].ravel(), idx[2:].ravel()))
    if nv > 2:
        trip.append((idx[:, :-2].ravel(), idx[:, 1:-1].ravel(), idx[:, 2:].ravel()))
    if not trip:
        return sp.csr_array((0, nu * nv))
    a, b, c = (np.concatenate([t[i] for t in trip]) for i in range(3))
    r = np.arange(len(a))
    return sp.csr_array((np.r_[np.ones(len(a)), -2.0 * np.ones(len(a)), np.ones(len(a))],
                         (np.r_[r, r, r], np.r_[a, b, c])), shape=(len(a), nu * nv))  # fmt: skip


def first_differences(nu: int, nv: int) -> sp.csr_array:
    """First differences of a (nu, nv) pole grid along both index directions (rows of -1, +1)."""
    idx = np.arange(nu * nv).reshape(nu, nv)
    a = np.concatenate([idx[:-1].ravel(), idx[:, :-1].ravel()])
    b = np.concatenate([idx[1:].ravel(), idx[:, 1:].ravel()])
    r = np.arange(len(a))
    return sp.csr_array((np.r_[-np.ones(len(a)), np.ones(len(a))], (np.r_[r, r], np.r_[a, b])),
                        shape=(len(a), nu * nv))  # fmt: skip


def _translated(patch: Patch, du: float, dv: float) -> Patch:
    return Patch(patch.poles, patch.weights, patch.uknots - du, patch.vknots - dv, patch.p, patch.q)


def _restore(knots: np.ndarray, shift: float, original: np.ndarray) -> np.ndarray:
    """``knots + shift`` with every value that reproduces an original knot set to it exactly."""
    out = np.asarray(knots, float) + shift
    orig = np.unique(np.asarray(original, float))
    tol = 16.0 * float(np.spacing(max(abs(shift), float(np.abs(orig).max()), 1.0)))
    j = np.clip(np.searchsorted(orig, out), 1, max(len(orig) - 1, 1))
    lo, hi = orig[j - 1], orig[np.minimum(j, len(orig) - 1)]
    near = np.where(np.abs(lo - out) <= np.abs(hi - out), lo, hi)
    return np.where(np.abs(near - out) <= tol, near, out)


def clamped(patch: Patch, degree: int = 0, degree_v: int | None = None) -> Patch:
    """Clamped representation of degree ``max(p, degree)`` in u and ``max(q, degree_v)`` in v
    (``degree`` when not given), exact. Worked in parameters translated to 0: the knot tests
    use absolute tolerances that a face far from the origin defeats (P5.2, SimJEB 192); the
    original knot values are restored exactly."""
    du, dv = float(patch.uknots[0]), float(patch.vknots[0])
    out = clamp_and_elevate(_translated(patch, du, dv), degree, degree_v)
    return Patch(out.poles, out.weights, _restore(out.uknots, du, patch.uknots),
                 _restore(out.vknots, dv, patch.vknots), out.p, out.q)  # fmt: skip


def knot_cells(
    patch: Patch, uv: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Indices ``iu, iv`` of the knot cell of each point, and the distinct knots ``ku, kv``."""
    ku = distinct_spans(patch.uknots, *patch.u_range)
    kv = distinct_spans(patch.vknots, *patch.v_range)
    iu = np.clip(np.searchsorted(ku, uv[:, 0], side="right") - 1, 0, len(ku) - 2)
    iv = np.clip(np.searchsorted(kv, uv[:, 1], side="right") - 1, 0, len(kv) - 2)
    return iu, iv, ku, kv


__all__ = [
    "POLE_TIE_MM",
    "PoleTies",
    "clamped",
    "curve_ties",
    "design",
    "first_differences",
    "knot_cells",
    "pole_ties",
    "second_differences",
    "tied_ends",
]
