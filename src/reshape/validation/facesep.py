"""S4 within one face: injectivity by tangent cones and hull separation (1.2; report 37, S4-D).

The relative S4 check leaves a face undecided when its sampled fold tests fail (normals turning
between samples, far samples closer than the cover radius). This module decides such a face on
the **result geometry itself**, without samples, by a recursion over parameter rectangles:

- ``one(R)``: the face is one-to-one on the rectangle ``R``. Shown at once by the tangent cones
  over ``R`` (``facenet``); else ``R`` is cut in two, and ``one`` of each half and ``two`` of the
  halves are left to show.
- ``two(A, B)``: no point of ``A`` coincides with another point of ``B``. Shown when their
  control-point hulls are ``clear_margin`` apart, or when the cones over the rectangle around
  both show that to be one-to-one (across a closed seam too), or when they meet at most in a pole;
  else one of the two is cut.

Rectangles outside the trimmed domain are dropped, the rest is what remains to be shown. So the
work goes where the face turns: a flat part is one rectangle, however many patches it has, and
rectangles are cut in the direction in which the tangents turn. (Before, all patches were
quartered together until every cell passed, and all pairs of cells within one cell's size were
listed: up to 6.6e7 pairs on fillets a millimetre wide and 50 mm long, SimJEB 275.)

**Small pieces.** Two points of a piece of surface not much larger than the margin are always
closer than the margin; that is no contact, only a small piece (the last millimetre fraction of a
sliver, the two sides of a crease). Where the surface over the rectangle around both parts is
less than ``SMALL`` margins across, they have to be ``TOUCH_MM`` apart, as beside a shared edge.

**Inside a vertex.** A sliver often ends in a tip of microns, where the surface is rounding noise
(SimJEB 275: 4e-6 mm wide). Two parts of a small piece inside the tolerance sphere of one of the
face's vertices are not examined further: positions there are undefined by the model's own
statement, as in the tolerance band beside a shared edge. ``info["in_vertex_tolerance"]`` counts
them.

A face is ``clear`` when nothing is left: no two distinct points coincide, and two regions closer
than ``clear_margin`` lie in one rectangle shown to be one-to-one, in one small piece, or meet in
a pole. It is left
``undecided`` as soon as one place cannot be shown: a rectangle smaller than ``FOLD_MM`` that still
fails (a fold or a crease), or two parts far apart in (u, v) that are closer than the margin.
"""

from __future__ import annotations

import time
from functools import cache

import numpy as np

from ..core.errors import KernelError
from ..kernel import ShapeHandle, entity_tolerances, vertex_positions
from ..kernel.bezier import FacePatches, face_patches
from ..kernel.checks import face_vertices
from .facenet import FaceNet, _hodographs, cones
from .hullcells import _Cells, cut_choice, separation
from .hullsep import CLEAR, UNDECIDED
from .inherited import REF_CELL_MM, cells_of, same_net
from .sharedband import TOUCH_MM
from .trimdomain import domain_state

# R7: deterministic work budgets (rectangles and pairs examined) decide; the wall clock is a
# backstop only
FACE_WORK = 2_000_000  # per face
FACE_STAGE_WORK = 8_000_000  # all faces of one check
FACE_S = 60.0  # wall-clock guard per face
FACE_BUDGET_S = 240.0  # wall-clock guard of the stage
CHUNK = 2048  # rectangles or pairs examined at once; the newest first, so a fold is found soon
FOLD_MM = 1e-5  # a rectangle this small that still fails is not cut further
MAX_DEPTH = 96  # cuts of one rectangle or pair
FAR = 16.0  # two rectangles this many of their sizes apart in (u, v): cutting them does not
# make the rectangle around them smaller
SMALL = 8.0  # margins: a piece of surface less than this across is small
TURN_MIN = 0.02  # radians: below it a cell's longer side is cut instead of its turning one
LOCAL = "local injectivity not shown (tangent cones)"
NEAR = "cells of the face closer than the clear margin"


def _turns(P: np.ndarray) -> np.ndarray:
    """Per cell the largest angle between the first and last tangents along u and along v."""
    out = np.zeros((len(P), 2))
    for H in _hodographs(P):
        n = np.linalg.norm(H, axis=-1)
        U = H / np.where(n > 0, n, 1.0)[..., None]
        for ax in (1, 2):
            a, b = np.take(U, 0, ax), np.take(U, -1, ax)
            na, nb = np.take(n, 0, ax), np.take(n, -1, ax)
            t = np.arccos(np.clip(np.einsum("mkj,mkj->mk", a, b), -1.0, 1.0))
            t[(na == 0) | (nb == 0)] = 0.0
            out[:, ax - 1] = np.maximum(out[:, ax - 1], t.max(1))
    return out


def _halves(g: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rectangles cut along ``axis`` (0: u, 1: v per row): at a patch border while they hold
    several patches in that direction, else in the middle."""
    r = np.arange(len(g))
    a, b = g[r, 2 * axis], g[r, 2 * axis + 1]
    mid = np.where(b - a > 1.0, np.floor(0.5 * (np.floor(a) + np.ceil(b))), 0.5 * (a + b))
    left, right = g.copy(), g.copy()
    left[r, 2 * axis + 1] = right[r, 2 * axis] = mid
    return left, right


def _single(g: np.ndarray) -> np.ndarray:
    """Does the rectangle lie in one patch?"""
    return ((np.ceil(g[:, 1::2]) - np.floor(g[:, ::2])) <= 1).all(1)


class _Search:
    """The recursion of the module doc for one face."""

    def __init__(self, net: FaceNet, cm: float, balls=lambda: ((), ()),
                 base=lambda: None) -> None:  # fmt: skip
        self.net, self.cm = net, cm
        self.base = base  # () -> the same face of the reference, or None
        self.inherited = 0  # pairs of cells as close there (``inherited``)
        self.balls = balls  # () -> points and tolerances of the face's vertices
        self.in_ball = 0
        # rectangles or pairs, whether they lie wholly inside, and how often they were cut
        self.ones: list = [(np.array([[0.0, net.ni, 0.0, net.nj]]), np.zeros(1, bool),
                            np.zeros(1, int))]  # fmt: skip
        self.twos: list = []
        self.work = self.depth = 0
        self.open: tuple | None = None  # (why, corner, corner) of the place that failed

    def _cells(self, g: np.ndarray, free: np.ndarray) -> _Cells:
        P = self.net.pieces(g)[0]
        return _Cells.of(P, g, np.zeros((len(g), 2)), free)

    def _box(self, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        P, _, _, start = self.net.pieces(g)
        X = P[..., :3] / P[..., 3:4]
        return (np.minimum.reduceat(X.min((1, 2)), start),
                np.maximum.reduceat(X.max((1, 2)), start))  # fmt: skip

    def _inside(self, g: np.ndarray, free: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Which rectangles reach into the trimmed domain, and which lie wholly inside (those of
        several patches are kept: ``native`` is the position within one arc)."""
        keep, free = np.ones(len(g), bool), free.copy()
        t = np.flatnonzero(~free & _single(g))
        if len(t):
            perr = np.repeat(self.net.perr[None], len(t), 0)
            keep[t], free[t] = domain_state(self.net.native(g[t]), perr, self.net.fp)
        return keep, free

    def _push(self, stack: list, *arrays) -> None:
        for s in range(0, len(arrays[0]), CHUNK):
            stack.append(tuple(a[s : s + CHUNK] for a in arrays))

    def _inside_vertex(self, small: np.ndarray, *cells) -> np.ndarray:
        """Per place: is it small, and all of its cells in one vertex's tolerance sphere?"""
        out = np.zeros(len(small), bool)
        for c, r in zip(*self.balls(), strict=True) if small.any() else ():
            d = [np.linalg.norm(C.X - c, axis=2).max(1) for C in cells]
            out |= small & (np.max(d, axis=0) <= r)
        self.in_ball += int(out.sum())
        return out

    def _pop(self, stack: list) -> tuple:
        """The newest rectangles or pairs, about ``CHUNK`` of them (one batch costs little more
        than one item)."""
        take = [stack.pop()]
        n = len(take[0][0])
        while stack and n + len(stack[-1][0]) <= CHUNK:
            take.append(stack.pop())
            n += len(take[-1][0])
        return tuple(np.concatenate(c) for c in zip(*take, strict=True))

    def _fail(self, why: str, *boxes) -> None:
        lo = np.min([b[0] for b in boxes], axis=0)
        hi = np.max([b[1] for b in boxes], axis=0)
        self.open = (why, lo, hi)

    def one(self) -> None:
        g, free, depth = self._pop(self.ones)
        self.work += len(g)
        bad = ~self.net.one_to_one(g)
        g, free, depth = g[bad], free[bad], depth[bad]
        if not len(g):
            return
        n = np.ceil(g[:, 1::2]) - np.floor(g[:, ::2])
        axis = n.argmax(1)
        s = np.flatnonzero(_single(g))
        if len(s):
            C = self._cells(g[s], free[s])
            keep = np.ones(len(g), bool)
            keep[s] = out = ~self._inside_vertex(C.diag < SMALL * self.cm, C)
            if not out.all():
                g, free, axis, s = g[keep], free[keep], axis[keep], (np.cumsum(keep) - 1)[s[out]]
                C, depth = C.take(out), depth[keep]
            small = (C.diag < FOLD_MM) | (depth[s] >= MAX_DEPTH)
            if small.any():
                k = int(small.argmax())
                return self._fail(LOCAL, (C.lo[k], C.hi[k]))
            t = _turns(C.P)
            axis[s] = np.where(t.max(1) > TURN_MIN, t.argmax(1), C.side.argmax(1))
        left, right = _halves(g, axis)
        kl, fl = self._inside(left, free)
        kr, fr = self._inside(right, free)
        both = kl & kr
        deeper = depth + 1
        self._push(self.twos, left[both], right[both], fl[both], fr[both], deeper[both])
        self._push(self.ones, np.concatenate([left[kl], right[kr]]),
                   np.concatenate([fl[kl], fr[kr]]),
                   np.concatenate([deeper[kl], deeper[kr]]))  # fmt: skip

    def two(self) -> None:
        a, b, fa, fb, depth = self._pop(self.twos)
        self.work += len(a)
        self.depth = max(self.depth, int(depth.max()))
        one = _single(a) & _single(b)
        A, B = self._cells(a[one], fa[one]), self._cells(b[one], fb[one])
        left = np.ones(len(a), bool)
        axis = np.zeros((len(a), 3))
        k = np.arange(len(A))
        sep, axis[one] = separation(A, B, k, k, self.cm)
        left[one] = ~sep
        m = np.flatnonzero(~one)
        if len(m):
            (alo, ahi), (blo, bhi) = self._box(a[m]), self._box(b[m])
            left[m] = np.maximum(alo - bhi, blo - ahi).max(1) < self.cm
        t = np.flatnonzero(left)
        left[t] = ~self.net.one_to_one(self.net.together(a[t], b[t]))
        at = np.cumsum(one) - 1  # pair -> its place among the pairs of single patches
        if self.net.apexes:
            t = np.flatnonzero(left & one)
            left[t] = ~self.net.around_pole(A.X[at[t]], B.X[at[t]])
        t = np.flatnonzero(left & one)
        small = np.zeros(len(a), bool)
        if len(t):
            lo, hi = self._box(self.net.together(a[t], b[t]))
            small[t] = np.linalg.norm(hi - lo, axis=1) < SMALL * self.cm
            t = t[small[t]]
            left[t] = ~separation(A, B, at[t], at[t], TOUCH_MM)[0]
            t = t[left[t]]
            left[t] = ~self._inside_vertex(small[t], A.take(at[t]), B.take(at[t]))
        cut = np.zeros(len(a), int)
        t = np.flatnonzero(left & one)
        if len(t):
            A, B = A.take(at[t]), B.take(at[t])
            around = self.net.together(a[t], b[t])
            old = self._stuck(a[t], b[t], A, B, around, small[t], depth[t])
            if old is None:
                return
            if old.any():
                self.inherited += int(old.sum())
                left[t[old]] = False
                t, A, B, around = t[~old], A.take(~old), B.take(~old), around[~old]
        if len(t):
            cut[t] = self._cut(a[t], b[t], A, B, around, axis[t], depth[t])
        m = np.flatnonzero(left & ~one)
        if len(m):  # the one with more patches, in the direction in which it has more
            n = [np.ceil(g[m][:, 1::2]) - np.floor(g[m][:, ::2]) for g in (a, b)]
            cut[m] = np.concatenate(n, 1).argmax(1)
        self._halve(a, b, fa, fb, cut, left, depth)

    def _gap(self, a, b, around) -> np.ndarray:
        """Distance of two rectangles in u and v, over the larger one's size."""
        wa, wb = a[:, 1::2] - a[:, ::2], b[:, 1::2] - b[:, ::2]
        return (around[:, 1::2] - around[:, ::2] - wa - wb) / np.maximum(wa, wb)

    def _on_reference(self, a, b) -> tuple[np.ndarray, np.ndarray]:
        """Per pair: are the same two cells of the reference as close, and how large are they?"""
        net = self.base()
        if net is None:
            return np.zeros(len(a), bool), np.zeros(len(a))
        # beyond a closed seam the net begins again
        A, B = (cells_of(net, g - np.floor(g[:, ::2]).repeat(2, 1)
                         + (np.floor(g[:, ::2]) % (net.ni, net.nj)).repeat(2, 1))
                for g in (a, b))  # fmt: skip
        k = np.arange(len(a))
        return ~separation(A, B, k, k, self.cm)[0], np.maximum(A.diag, B.diag)

    def _stuck(self, a, b, A: _Cells, B: _Cells, around, small, depth) -> np.ndarray | None:
        """``None``: a place that cannot be shown (``open``). Else the pairs to set aside: near
        self-contacts of the reference as well (a larger pair as close there is cut on)."""
        far = self._gap(a, b, around).max(1) > FAR
        ca, cb = (C.X.reshape(*C.P.shape[:3], 3)[:, ::C.P.shape[1] - 1, ::C.P.shape[2] - 1]
                  .reshape(len(C), 4, 3) for C in (A, B))  # surface points  # fmt: skip
        near = np.linalg.norm(ca[:, :, None] - cb[:, None], axis=3).min((1, 2)) < self.cm
        size = np.maximum(A.diag, B.diag)
        found = far & ~small & ((near & A.free & B.free) | (size < 0.125 * self.cm))
        old = np.zeros(len(a), bool)
        t = np.flatnonzero(found | (far & ~small & (size <= REF_CELL_MM)))
        if len(t):
            close, ref_size = self._on_reference(a[t], b[t])
            found[t] &= ~close
            old[t] = close & (np.maximum(size[t], ref_size) <= REF_CELL_MM)
        fold = ~old & ((size < FOLD_MM) | (depth >= MAX_DEPTH))
        for hit, why in ((found, NEAR), (fold, LOCAL)):
            if hit.any():
                k = int(hit.argmax())
                self._fail(why, (A.lo[k], A.hi[k]), (B.lo[k], B.hi[k]))
                return None
        return old

    def _cut(self, a, b, A: _Cells, B: _Cells, around, axis, depth) -> np.ndarray:
        """Which cell to halve and how (0, 1: A in u, v; 2, 3: B). Two cells apart in (u, v):
        what keeps their hulls together; two that touch: where the tangents turn most."""
        k = np.arange(len(a))
        cut = cut_choice(A, B, k, k, axis, depth, cm=self.cm)
        t = np.flatnonzero(self._gap(a, b, around).max(1) <= 1e-9)
        if len(t):
            turn = np.concatenate([_turns(A.P[t]), _turns(B.P[t])], 1)
            side = np.concatenate([A.side[t], B.side[t]], 1)
            cut[t] = np.where(turn.max(1) > TURN_MIN, turn.argmax(1), side.argmax(1))
        return cut

    def _halve(self, a, b, fa, fb, cut, left, depth) -> None:
        for who in (0, 1):
            t = np.flatnonzero(left & (cut // 2 == who))
            if not len(t):
                continue
            g, f, o, fo = (a, fa, b, fb) if who == 0 else (b, fb, a, fa)
            for half in _halves(g[t], cut[t] % 2):
                keep, free = self._inside(half, f[t])
                self._push(self.twos, half[keep], o[t][keep], free[keep], fo[t][keep],
                           depth[t][keep] + 1)  # fmt: skip


def _vertices(handle: ShapeHandle, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Points and tolerances of the vertices of face ``k``."""
    v = list(face_vertices(handle, k))
    tol = entity_tolerances(handle)
    return vertex_positions(handle)[v], np.array([tol[handle.index.vertices[i]] for i in v], float)


def _base_net(base: ShapeHandle | None, k: int, fp: FacePatches) -> FaceNet | None:
    if base is None:
        return None
    try:
        return same_net(face_patches(base, k), fp)
    except (KernelError, ValueError):
        return None


def face_injective(
    handle: ShapeHandle,
    k: int,
    cm: float,
    time_cap_s: float = FACE_S,
    work_cap: float = FACE_WORK,
    base: ShapeHandle | None = None,
) -> tuple[str, dict]:
    """``clear`` when face ``k`` of ``handle`` is shown one-to-one and free of near
    self-contact (see the module doc); else ``undecided`` with the reason and the place
    (``open_box_mm``). ``work_cap`` bounds the rectangles and pairs examined (``info["work"]``);
    ``time_cap_s`` is a wall-clock guard. ``base``: the reference, whose face ``k`` has the same
    parameters; near self-contacts that it has at the same cells are set aside and counted
    (``info["inherited"]``)."""
    deadline = time.perf_counter() + time_cap_s
    try:
        fp: FacePatches = face_patches(handle, k)
    except (KernelError, ValueError) as exc:
        return UNDECIDED, {"why": f"no Bezier form: {exc}"}
    if not (fp.ctrl[..., 3] > 0).all():
        return UNDECIDED, {"why": "a non-positive weight"}
    net = FaceNet.of(fp)
    if net is None:
        return UNDECIDED, {"why": "the Bezier patches do not form a grid"}
    info: dict = {"patches": len(fp.ctrl), "wrap_u": net.wu, "wrap_v": net.wv,
                  "poles": len(net.apexes)}  # fmt: skip
    search = _Search(net, cm, cache(lambda: _vertices(handle, k)),
                     cache(lambda: _base_net(base, k, fp)))  # fmt: skip
    try:
        while (search.ones or search.twos) and search.open is None:
            search.two() if search.twos else search.one()
            if search.work > work_cap or time.perf_counter() > deadline:
                break
    except (ValueError, FloatingPointError, MemoryError) as exc:
        why = f"failed: {type(exc).__name__}: {exc}"
        return UNDECIDED, {**info, "work": search.work, "why": why}
    info.update(work=search.work, depth=search.depth, in_vertex_tolerance=search.in_ball,
                inherited=search.inherited)  # fmt: skip
    if search.open is not None:
        why, lo, hi = search.open
        info.update(why=why, open_box_mm=[lo.round(4).tolist(), hi.round(4).tolist()])
        return UNDECIDED, info
    if search.ones or search.twos:
        g = (search.twos or search.ones)[-1][0][:1]
        lo, hi = search._box(g)
        spent = "work budget spent" if search.work > work_cap else "wall-clock backstop reached"
        info.update(why=spent, open_box_mm=[lo[0].round(4).tolist(), hi[0].round(4).tolist()])
        return UNDECIDED, info
    return CLEAR, info


def face_stage(result: ShapeHandle, base: ShapeHandle, faces, cm: float, cancel,
               loose: frozenset[int] = frozenset()) -> dict:  # fmt: skip
    """``face_injective`` for each face. A face that is clear but for near self-contacts that the
    base face has at the same cells is a reference contact (excluded and warned, D2); another
    one, or a region whose local injectivity is not shown, leaves it open whatever the base
    is like there (absence of a proof is not evidence of a reference defect; report 29).
    ``loose``: faces whose correspondence with the base is not established."""
    t0 = time.perf_counter()
    out: dict = {"cleared": [], "open": [], "reference_contacts": [], "budget_skipped": 0,
                 "work": 0, "work_budget": FACE_STAGE_WORK}  # fmt: skip
    for k in faces:
        cancel()
        left = FACE_BUDGET_S - (time.perf_counter() - t0)
        work_left = FACE_STAGE_WORK - out["work"]
        if left <= 0 or work_left <= 0:
            out["budget_skipped"] += 1
            out["open"].append({"face": k + 1, "why": "face work budget spent" if left > 0
                                else "wall-clock backstop reached"})  # fmt: skip
            continue
        status, info = face_injective(result, k, cm, min(FACE_S, left), min(FACE_WORK, work_left),
                                      None if k in loose else base)  # fmt: skip
        out["work"] += int(info.get("work", 0))
        if status == CLEAR and info["inherited"]:
            fid = base.index.faces[k]
            out["reference_contacts"].append({
                "pair": [fid, fid], "faces": [k + 1, k + 1], "adjacent": False,
                "d_ref_mm": float(cm),  # closer than the clear margin (as ``hullsep``)
                "cells": info["inherited"],
                "how": f"within the face: {info['inherited']} pairs of cells up to "
                       f"{REF_CELL_MM:g} mm are within the clear margin on the reference as "
                       "well, the rest is clear"
            })  # fmt: skip
        elif status == CLEAR:
            out["cleared"].append(k)
        elif len(out["open"]) < 40:
            out["open"].append({"face": k + 1, **info})
    out["seconds"] = time.perf_counter() - t0
    return out


__all__ = ["FACE_BUDGET_S", "FACE_WORK", "cones", "face_injective", "face_stage"]
