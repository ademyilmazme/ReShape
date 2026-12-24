"""Contacts the reference has as well, told cell by cell (report 37, S4-G).

A morph keeps the parametrisation of every face, so a cell of a result face, a (u, v) rectangle,
is the same piece of material on the reference. Two open cells of the result are an **inherited**
near-contact (D2: reported, not held against the result) only when the same two cells of the
reference are as close: smaller than ``REF_CELL_MM``, not separated there by the distance asked
of them, and, for adjacent faces, both beyond the band of the shared boundary there as well
(beside it all faces are close). Every open cell is asked, so a face pair that touches at one place
of the reference and is driven through itself at another stays open there.

Until 1.4 the boxes around *all* open cells were compared, grown by the motion of the faces: one
inherited contact excused every other one of the same two faces.

A face that stays analytic has the frame of its refit instead of the reference's, and the point of
the reference at (u, v) of the nominal surface is the result's at (u, v) of the refit
(``motion``). Its cells on the reference are those of the nominal surface over the same rectangles
(``refit_net``), once both surfaces are shown to be the ones the two shapes hold.

Beside the outline of a face the same place may have other parameters: a pair of cells that is
not as close at the same ones is looked at again where the outline puts it (``sameplace``).

**No crossing.** Two walls that are 1e-4 mm apart on the reference may have been pushed through
each other since by less than the margin, and every cell along the crossing is as close there as
here. So the faces must also be shown to be ``TOUCH_MM`` apart on the result (``hullstage``), but
where the reference's touch themselves. That is not said of cells that could not be told apart
there: two points of them must have been found that are as close (``met``).

A gap of the reference that is hardly wider than the distance asked for is a near-contact of its
own as well (SimJEB 55: two faces 1.0035e-3 mm apart, 0.91e-3 mm after the morph; 473: neighbours
beside a sliver that is 0 to 2.6e-3 mm wide, where it passes the margin): up to ``ROOM`` times it.

The trimming curves that a STEP reader makes anew may run a little past the end of a spline surface
(``bezier._spline_patches``), so the ends of the two nets may differ by ``PAST``. A cell beyond the
reference's end is compared with its border there.

Where the correspondence is not established (another surface structure, or a re-imported face whose
points moved along the parameters: ``RelativeS4.loose``) nothing is inherited.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np

from ..core.errors import KernelError
from ..geometry.primitives import AnalyticFace, past_apex, primitive_distance
from ..kernel.analytic import to_geom
from ..kernel.bezier import FacePatches, patches_at
from .facenet import FaceNet
from .hullcells import _Cells, separation
from .meeting import least_distance, value
from .sameplace import Place, cells_there
from .sharedband import Boundary

REF_CELL_MM = 0.01  # cells compared with the reference are at most this large
SAME = 1e-9  # parameters of the patch borders, over the face's range
SAME_MM = 1e-6  # the surface of a shape is that of the analytic face it is said to have
PAST = 0.1  # of the width of its last patch: how much farther a face may run past its surface
SHOWN = 8  # inherited cells remembered at a time
ROOM = 1.25  # times the distance asked for: a gap this narrow is a near-contact of the reference
AS_CLOSE = "within the clear margin on the reference as well, but not shown to be apart here"


def _same(x, y) -> bool:
    if x is None or y is None:
        return x is y
    return len(x) == len(y) and bool(np.abs(x - y).max() <= SAME * max(np.ptp(x), 1e-300))


def _finer(x: np.ndarray, y: np.ndarray, past: float) -> bool:
    """Whether the borders ``y`` have the ends of ``x``, up to ``past`` of the widths there, and all
    its other borders among theirs."""
    near = np.abs(y - x[:, None]).argmin(1)
    off = np.abs(x - y[near])
    off[[0, -1]] -= past * np.diff(x)[[0, -1]]
    return near[0] == 0 and near[-1] == len(y) - 1 and bool(off.max() <= SAME * np.ptp(x))


def same_net(base: FacePatches | None, result: FacePatches | None,
             past: float = 0.0) -> FaceNet | None:  # fmt: skip
    """The patches of the reference's face when they have the parameters of the result's. These
    may be finer (a free face that was solved on a refined net): each lies in one patch of the
    reference then. ``past``: see ``PAST``."""
    if base is None or result is None or not (base.ctrl[..., 3] > 0).all():
        return None
    a, b = FaceNet.of(base), FaceNet.of(result)
    if a is None or b is None or not (_finer(a.ub, b.ub, past) and _finer(a.vb, b.vb, past)):
        return None
    return a if all(_same(*x) for x in zip(base.arcs, result.arcs, strict=True)) else None


def refit_net(face: AnalyticFace, base: FacePatches | None,
              result: FacePatches | None) -> FaceNet | None:  # fmt: skip
    """The reference's ``face`` over the parameter rectangles of the result's patches, for a face
    that stays analytic (module doc)."""
    if base is None or result is None:
        return None
    old = replace(face, refit=face.nominal)
    # a cone whose apex was passed counts v from another point in the kernel
    up = past_apex(face.kind, face.refit) - past_apex(face.kind, face.nominal)
    try:
        now = patches_at(to_geom(face), result)
        was = patches_at(to_geom(old), replace(result, rect=result.rect + [0.0, 0.0, up, up]))
    except KernelError:
        return None
    if now is None or was is None:
        return None
    was = replace(was, rect=result.rect)
    X, Y = (p.ctrl[..., :3] / p.ctrl[..., 3:] for p in (now, result))
    # the corners of a Bezier patch lie on it
    on = base.ctrl[:, [0, 0, -1, -1], [0, -1, 0, -1]].reshape(-1, 4)
    off = primitive_distance(face.kind, face.nominal, on[:, :3] / on[:, 3:])
    if max(np.abs(X - Y).max(), np.abs(off).max()) > SAME_MM:
        return None
    return FaceNet.of(was)


def _grid(net: FaceNet, rect: np.ndarray) -> np.ndarray:
    """(u, v) rectangles, each in one patch, as rectangles of the net's grid."""
    out = np.empty_like(rect)
    for c, b in ((0, net.ub), (2, net.vb)):
        k = np.searchsorted(b, 0.5 * (rect[:, c] + rect[:, c + 1]), side="right") - 1
        k = np.clip(k, 0, len(b) - 2)
        for col in (c, c + 1):
            out[:, col] = k + np.clip((rect[:, col] - b[k]) / (b[k + 1] - b[k]), 0.0, 1.0)
    return out


def cells_of(net: FaceNet, g: np.ndarray) -> _Cells:
    """The grid rectangles ``g``, each in one patch, as cells."""
    return _Cells.of(net.pieces(g)[0], g, np.zeros((len(g), 2)))


def _apart(a: _Cells, b: _Cells, need: np.ndarray) -> np.ndarray:
    k = np.arange(len(a))
    return separation(a, b, k, k, need)[0]


def _unmet(a: _Cells, b: _Cells, need: np.ndarray) -> np.ndarray:
    """Per pair of cells: no two points of them are found that are within ``need`` of each other."""
    return least_distance(a.P, b.P) > need if len(a) else np.zeros(0, bool)


class SameCells:
    """The cells of a face pair of the result on the reference (module doc). ``here``: the patches
    of the two faces on the result; ``places``: finds their ``Place`` (once it is needed).
    ``room``: how much farther apart, as a factor, than on the result they may be there. ``met``:
    two points of the cells must have been found there that are as close."""

    def __init__(self, a: FaceNet, b: FaceNet, cm: float, boundary: Boundary | None,
                 here=(), places: Callable[[], Sequence] = tuple,
                 room: float = 1.0, met: bool = False) -> None:  # fmt: skip
        self.nets, self.cm, self.boundary, self.room = (a, b), cm, boundary, room
        self.met = met
        self.here, self._find, self._places = here, places, None
        self.count = 0
        self.box: tuple[np.ndarray, np.ndarray] | None = None  # of the inherited cells
        self.at = np.zeros((0, 4))  # the middles of some, in the parameters of both faces

    @property
    def places(self) -> Sequence[Place]:
        """Of both faces, or none."""
        if self._places is None:
            found = tuple(self._find())
            self._places = () if None in found else found
        return self._places

    def __call__(self, A: _Cells, B: _Cells, ia: np.ndarray, ib: np.ndarray,
                 need: np.ndarray) -> np.ndarray:  # fmt: skip
        """Per open pair of cells: inherited?"""
        out = np.zeros(len(ia), bool)
        t = np.flatnonzero(np.maximum(A.diag[ia], B.diag[ib]) <= REF_CELL_MM)
        if not len(t):
            return out
        both = tuple(zip(self.nets, (A, B), (ia, ib), strict=True))
        old = self._close(*(cells_of(n, _grid(n, C.rect[k[t]])) for n, C, k in both), need[t])
        r = np.flatnonzero(~old)
        if len(r) and self.places:
            old[r] = self._close(*(
                self._there(s, fp.native(C.rect[k[t[r]]]), C.ctr[k[t[r]]])
                for s, (fp, (_n, C, k)) in enumerate(zip(self.here, both, strict=True))
            ), need[t[r]])  # fmt: skip
        out[t] = old
        if old.any():
            lo = np.minimum(A.lo[ia[t[old]]].min(0), B.lo[ib[t[old]]].min(0))
            hi = np.maximum(A.hi[ia[t[old]]].max(0), B.hi[ib[t[old]]].max(0))
            if self.box is not None:
                lo, hi = np.minimum(lo, self.box[0]), np.maximum(hi, self.box[1])
            self.box, self.count = (lo, hi), self.count + int(old.sum())
            some = t[old][np.unique(np.linspace(0, old.sum() - 1, SHOWN).astype(int))]
            if len(self.here) == 2:
                self.at = np.vstack([self.at, np.hstack([
                    fp.native(C.rect[k[some]]).reshape(-1, 2, 2).mean(2)
                    for fp, C, k in zip(self.here, (A, B), (ia, ib), strict=True)
                ])])  # fmt: skip
        return out

    def _close(self, a: _Cells, b: _Cells, need: np.ndarray) -> np.ndarray:
        """Cells of the reference: small, beyond the band of what the faces share, not apart (or
        ``met``)?"""
        old = (np.maximum(a.diag, b.diag) <= REF_CELL_MM) & self._beyond(a) & self._beyond(b)
        for unlike in (_apart, _unmet) if self.met else (_apart,):
            k = np.flatnonzero(old)
            old[k] = ~unlike(a.take(k), b.take(k), self.room * need[k])
        return old

    def _there(self, side: int, rect: np.ndarray, at: np.ndarray) -> _Cells:
        """The reference's cells at the places of the result's cells ``rect`` about ``at``."""
        place = self.places[side]
        return cells_there(self.nets[side], rect + place(at)[:, [0, 0, 1, 1]], place.beyond)

    def _beyond(self, c: _Cells) -> np.ndarray:
        """The whole cell farther from what the faces share than its band."""
        if self.boundary is None:
            return np.ones(len(c), bool)
        r = np.linalg.norm(c.X - c.ctr[:, None], axis=2).max(1)
        return self.boundary.distance(c.ctr) - r > self.boundary.band + self.boundary.sag

    def gap(self, uv) -> float | None:
        """Distance on the reference of the points of the two faces at ``uv`` (two each)."""
        at = np.reshape(uv, (2, 2))
        pairs = [[value(n.fp, q) for n, q in zip(self.nets, at, strict=True)]]
        now = [value(fp, q) for fp, q in zip(self.here, at, strict=False)]
        if now and all(x is not None for x in now) and self.places:
            pairs.append([self._there(s, np.repeat(at[s], 2)[None], now[s][None]).X[0].mean(0)
                          for s in (0, 1)])  # fmt: skip
        gaps = [np.linalg.norm(x - y) for x, y in pairs if x is not None and y is not None]
        return float(min(gaps)) if gaps else None

    def close(self, uv: np.ndarray) -> np.ndarray:
        """Per row of ``uv`` ``(M, 4)``: closer than the clear margin (times ``room``) on the
        reference."""
        gaps = [self.gap(q) for q in uv]
        return np.array([g is not None and g < self.room * self.cm for g in gaps], bool)


__all__ = ["AS_CLOSE", "PAST", "REF_CELL_MM", "ROOM", "SameCells", "cells_of", "refit_net",
           "same_net"]  # fmt: skip
