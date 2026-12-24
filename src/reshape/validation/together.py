"""S4: many pairs of faces subdivided at once (report 39).

Most pairs of faces that share nothing are told apart within some rounds of halving and a few
hundred separation tests (``hullsep._refine``), and what a round costs hardly depends on how few
tests it holds: 4200 such pairs of SimJEB 220 took 41 s one by one and 8 s together. Here the
cells of all faces whose nets have one size lie in one set of arrays, and every open pair of cells
knows its pair of faces. What is shown rests on the same test (``hullcells.gaps``). A pair that
needs more than its share of work is left as it is: the search for common points and the comparison
with the reference are ``hullsep``'s.

Faces that share an edge or a vertex (``apart_beside``) are subdivided in the same way, each pair
with cells of its own, as where a cell lies beside the boundary differs from pair to pair. Half
of the adjacent pairs of four parts took fewer than 2800 work units, and 0.1 s each one by one.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, fields

import numpy as np

from ..kernel.bezier import FacePatches
from .curvedsep import WORK, Quadrics
from .hullcells import _Cells, candidates, cut_choice, gaps, halve
from .sharedband import TOUCH_MM, Boundaries, Boundary
from .trimdomain import Outline, _outline

ROUNDS = 64  # of halving; a pair that takes more has long used up its share
BESIDE_ROUNDS = 128  # ... beside a shared edge, where cells get down to its band
PAIRS = 4_096  # pairs of faces at once
BESIDE_PAIRS = 512  # ... beside a shared edge, where each has many cells


@dataclass(frozen=True, slots=True)
class Together:
    """Of every pair of faces asked for."""

    clear: np.ndarray  # shown to be apart
    work: np.ndarray  # work units, as ``hullsep`` counts them
    opens: np.ndarray  # pairs of cells shown apart by less than ``TOUCH_MM`` beside a corner


def told_apart(
    cells: Mapping[int, _Cells],
    pairs: Sequence[tuple[int, int]],
    cm: float,
    most: float,
    *,
    trims: Mapping[int, FacePatches] | None = None,
    shared: Boundaries | None = None,
    cancel: Callable[[], None] = lambda: None,
) -> Together:
    """Which of ``pairs`` are at least ``cm`` apart, as far as ``most`` work units for each show
    it. ``trims``: the faces' outlines (without them, the whole cells). ``shared``:
    ``apart_beside``. Pairs whose cells cannot be halved are left as they are."""
    n = len(pairs)
    out = Together(np.zeros(n, bool), np.zeros(n), np.zeros(n, int))
    jobs = defaultdict(list)
    for k, (i, j) in enumerate(pairs):
        a, b = cells[i].P.shape[1:], cells[j].P.shape[1:]
        jobs[min(a, b), max(a, b)].append((k, i, j) if a <= b else (k, j, i))
    size = PAIRS if shared is None else BESIDE_PAIRS
    for group in jobs.values():
        for s in range(0, len(group), size):
            with suppress(ValueError, FloatingPointError):
                _subdivide(cells, group[s : s + size], cm, most, trims, shared, cancel, out)
    return out


def apart_beside(
    cells: Mapping[int, _Cells],
    pairs: Sequence[tuple[int, int]],
    shared: Sequence[Boundary],
    cm: float,
    most: float,
    *,
    trims: Mapping[int, FacePatches],
    cancel: Callable[[], None] = lambda: None,
) -> Together:
    """Which of ``pairs`` of faces that share edges or vertices (``shared``: of each pair) meet at
    these only: what ``hullsep._refine`` asks of one such pair."""
    own = {2 * k + s: ij[s] for k, ij in enumerate(pairs) for s in (0, 1)}  # each its own cells
    return told_apart(
        {n: cells[f] for n, f in own.items()}, [(2 * k, 2 * k + 1) for k in range(len(pairs))],
        cm, most, trims={n: trims[f] for n, f in own.items()},
        shared=Boundaries(shared) if pairs else None, cancel=cancel,
    )  # fmt: skip


class _Pool:
    """The cells ``C`` of ``faces`` one after the other, with the place ``of`` each one's face among
    them, the faces' outlines, and the numbers ``first`` of their first cells."""

    def __init__(self, cells: Mapping[int, _Cells], faces: list[int], trims) -> None:
        size = [len(cells[k]) for k in faces]
        self.C = _Cells(*(np.concatenate([getattr(cells[k], f.name) for k in faces])
                          for f in fields(_Cells)))  # fmt: skip
        self.faces, self.of = np.array(faces), np.repeat(np.arange(len(faces)), size)
        self.first = dict(zip(faces, np.cumsum([0, *size[:-1]]), strict=True))
        self.trim, self.line = None, np.zeros(len(faces), int)  # the outline of each face
        if trims is not None:  # several of the ``faces`` may be one, for different pairs
            at: dict[int, int] = {}
            self.line = np.array([at.setdefault(id(trims[k]), len(at)) for k in faces])
            one = {n: trims[k] for n, k in zip(self.line.tolist(), faces, strict=True)}
            self.trim = Outline.of_all([_outline(one[n]) for n in range(len(at))])

    def halve(self, idx: np.ndarray, cut: np.ndarray, way: np.ndarray):
        """``hullcells.halve``: the cells of each pair, and which of the old ones come first."""
        self.C, child, stay, _n = halve(self.C, self.trim, idx, cut, way, self.line[self.of])
        of = np.empty(len(self.C), int)
        of[: len(stay)] = self.of[stay]
        for k in (0, 1):
            on = child[:, k] >= 0
            of[child[on, k]] = self.of[idx[on]]
        self.of = of
        return child, stay


def _subdivide(cells, jobs, cm, most, trims, shared, cancel, out: Together) -> None:
    """The pairs of faces ``jobs`` (number, two faces), whose nets have one size on each side."""
    n = len(out.work)
    a, b = (_Pool(cells, sorted({job[s] for job in jobs}), trims) for s in (1, 2))
    first = [candidates(cells[i], cells[j], cm) for _k, i, j in jobs]
    ia, ib = (np.concatenate([x[s] + p.first[job[1 + s]]
                              for x, job in zip(first, jobs, strict=True)])
              for s, p in enumerate((a, b)))  # fmt: skip
    of = np.repeat([k for k, _i, _j in jobs], [len(a) for a, _b in first])
    live = np.zeros(n, bool)
    live[[k for k, _i, _j in jobs]] = True
    sides, quadrics = (None, None), Quadrics(n)
    for rnd in range(ROUNDS if shared is None else BESIDE_ROUNDS):
        cancel()
        A, B = a.C, b.C
        gap, axis = gaps(A, B, ia, ib, cm)
        out.work[:] += np.bincount(of, minlength=n)
        keep, need = gap < cm, np.full(len(ia), cm)
        if shared is not None and keep.any():
            sides = [shared.beside(p.C, old, p.faces[p.of] % 2, p.faces[p.of] // 2)
                     for p, old in zip((a, b), sides, strict=True)]  # fmt: skip
            need = _beside(shared, A, B, sides, ia, ib, of, gap, keep, cm, rnd, quadrics, out)
        left = np.bincount(of[keep], minlength=n)
        out.clear[live & (left == 0)] = True
        live &= (left > 0) & (out.work + 4 * left <= most)  # the next round's halves and tests
        keep &= live[of]
        ia, ib, axis, of, need = ia[keep], ib[keep], axis[keep], of[keep], need[keep]
        if not len(ia):
            return
        way = cut_choice(A, B, ia, ib, axis, rnd, None if shared is None else sides, need)
        (ka, was_a), (kb, was_b) = a.halve(ia, way < 2, way % 2), b.halve(ib, way >= 2, way % 2)
        if shared is not None:
            sides = sides[0].take(was_a), sides[1].take(was_b)
        out.work[:] += 2 * np.bincount(of, minlength=n)
        ia = np.concatenate([ka[:, 0], ka[:, 1], ka[:, 0]])  # one of the two was halved
        ib = np.concatenate([kb[:, 0], kb[:, 0], kb[:, 1]])
        ok = (ia >= 0) & (ib >= 0)
        ia, ib, of = ia[ok], ib[ok], np.tile(of, 3)[ok]


def _beside(shared: Boundaries, A, B, sides, ia, ib, of, gap, keep, cm, rnd, quadrics: Quadrics,
            out: Together) -> np.ndarray:  # fmt: skip
    """Close the open pairs of cells (``keep``) that are settled beside the shared boundary or by
    a quadric; the distance asked of each."""
    n = len(out.work)
    need, apart, band = shared.settled(*sides, ia, ib, gap, keep, cm, of)
    keep[apart] = False
    keep &= ~band
    out.opens[:] += np.bincount(of[apart[gap[apart] < TOUCH_MM]], minlength=n)
    due = quadrics.due(rnd, np.bincount(of[keep], minlength=n), out.work)
    rest = np.flatnonzero(keep & due[of])
    if len(rest):
        bent = rest[quadrics.apart(A.P, B.P, ia[rest], ib[rest], need[rest], of[rest])]
        keep[bent] = False
        out.opens[:] += np.bincount(of[bent[need[bent] < TOUCH_MM]], minlength=n)
        out.work[:] += WORK * np.bincount(of[rest], minlength=n)
    return need


__all__ = ["Together", "apart_beside", "told_apart"]
