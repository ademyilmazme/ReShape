"""S4: runs of shared edges in the parameter planes of their two faces (used by ``edgebox``).

``Edges`` holds the shared edges of many pairs of faces, each at ``INTERVALS + 1`` places. ``Shape``
draws the box beside a run on each face: a line through each end of the run that leads into the
face, a line across these two, and one below the run, on the side where the face is not. In mm: ``y
= M (q - o)`` has its first direction along the edge and its second one into the face, both taken at
the middle of the run."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np

from ..kernel import ShapeHandle
from ..kernel.bezier import EdgeFrames, FacePatches, edge_frames
from ..kernel.curvehull import EdgeLine, edge_polyline
from .facenet import FaceNet
from .netcone import Nets, listed
from .sharedband import ON_LINE_MM, tight_band
from .trimdomain import _batches, _outline, _ranges

INTERVALS = 32  # of an edge, equally long: a run is some of them
LEGS_MM = 2e-3  # sag of the polyline whose legs hold the edge's tangents
LEAN = 30.0  # degrees by which the line at the edge's end leans beyond the face's next side
LEAN_MOST = 80.0  # ... and beyond which it does not reach for that side
ASIDE_MM = 5e-4  # so far beside the edge one side is the face and the other is not
BLOCK = 32  # segments of an outline looked at together
APART_MM = 1e-6  # no point is put closer to another one on a polyline: its directions stay known


class Shared(NamedTuple):
    """The edges two faces share."""

    faces: tuple[int, int]
    edges: Sequence[int]
    tols: Sequence[float]  # of each
    reach: float  # where the faces need only not touch (``sharedband.Boundary``)


class Joint(NamedTuple):
    """An edge between two faces: its polyline, and both faces at places equally far apart on it."""

    line: EdgeLine
    frames: EdgeFrames

    @classmethod
    def of(cls, result: ShapeHandle, e: int, faces: tuple[int, int]) -> Joint:
        """``KernelError`` or ``ValueError``: it has no such form."""
        line = edge_polyline(result, e, LEGS_MM)
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(line.points, axis=0), axis=1))]
        t: np.ndarray | int = np.interp(np.linspace(0.0, s[-1], INTERVALS + 1), s, line.params)
        return cls(line, edge_frames(result, e, faces, INTERVALS + 1 if np.isnan(t).any() else t))

    def band(self, line: EdgeLine, tol: float) -> tuple[np.ndarray, np.ndarray]:
        """The points of ``line``, another polyline of the edge, and between them those nearest to
        the places of ``frames`` (a straight edge has only two of its own); and the band that the
        angle at each one asks for (``tight_band``)."""
        P, t, X, w = line.points, self.frames.t, self.frames.X, self.frames.wedge()
        d = np.diff(P, axis=0)
        L = np.maximum(np.linalg.norm(d, axis=1), 1e-300)
        s = np.r_[0.0, np.cumsum(L)]
        if np.isnan(line.params).any():  # the nearest one of all segments
            r = X[:, None] - P[:-1]
            x = np.clip(np.einsum("nkj,kj->nk", r, d) / L, 0.0, L)
            k = np.linalg.norm(r - (x / L)[..., None] * d, axis=2).argmin(1)
        else:
            k = np.clip(np.searchsorted(line.params, t, side="right") - 1, 0, len(L) - 1)
        x = s[k] + np.clip(np.einsum("nj,nj->n", X - P[k], d[k]) / L[k], 0.0, L[k])
        x[[0, -1]] = s[[0, -1]]  # the ends of a closed edge are one point
        x = np.maximum.accumulate(x)
        new = np.flatnonzero(np.abs(x[:, None] - s).min(1) > APART_MM)
        new = new[np.diff(x[new], prepend=-np.inf) > APART_MM]
        at = np.sort(np.r_[s, x[new]])
        on = np.isfinite(w)
        w = np.interp(at, x[on], w[on]) if on.any() else np.full(len(at), np.nan)
        return np.column_stack([np.interp(at, s, c) for c in P.T]), tight_band(tol, w)


class Runs(NamedTuple):
    """Runs of shared edges: the edge, and the places where each begins and ends."""

    of: np.ndarray
    i0: np.ndarray
    i1: np.ndarray


def _apply(M: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.einsum("nij,nj->ni", M, x)


class Edges:
    """The shared edges of all pairs that have what a box needs: one trimming curve on each of the
    two faces, with its parameters, and faces whose patches form an exact grid."""

    def __init__(self, patches: Callable[[int], FacePatches | None],
                 joints: Callable[[int, tuple[int, int]], Joint | None],
                 pairs: Sequence[Shared]) -> None:  # fmt: skip
        self.nets: dict[int, FaceNet | None] = {}
        rows = []
        for n, p in enumerate(pairs):
            fps = [patches(k) for k in p.faces]
            if None in fps:
                continue
            for e, tol in zip(p.edges, p.tols, strict=True):
                uses = self._uses(p.faces, fps, e)
                joint = None if uses is None else joints(e, p.faces)
                if joint is not None and joint.frames.t[-1] > joint.frames.t[0]:
                    rows.append((n, e, p.faces, tol, p.reach, fps, uses, *joint))
        self.n = len(rows)
        if not rows:
            return
        pair, edge, faces, tol, reach, fps, uses, line, fr = zip(*rows, strict=True)
        self.pair, self.edge = np.array(pair), np.array(edge)
        self.tol, self.reach = np.array(tol, float), np.array(reach, float)
        self.X, self.uv = np.array([x.X for x in fr]), np.array([x.uv for x in fr])
        self.key = np.array([(x.t - x.t[0]) / (x.t[-1] - x.t[0]) for x in fr])
        self.wedge = np.nan_to_num(np.array([x.wedge() for x in fr]), nan=math.pi)
        self._frames(fr)
        self._legs(line)
        self._outlines(faces, fps, uses)
        side = self.aside(np.arange(self.n), np.full(self.n, INTERVALS // 2))
        side[side == 0.0] = np.nan  # no use: neither side, or both, are the face
        self.M[..., 1, :] *= side[:, :, None, None]
        self.back[..., :, 1] *= side[:, :, None, None]
        self.into *= side[:, :, None, None]
        self._leans(fps, uses)
        self._pools(np.array(faces))

    def _uses(self, faces, fps, e: int) -> list | None:
        """The trimming curves of a shared edge on its two faces, if both have a net."""
        uses = [[u for u in fp.uses if u.edge == e] for fp in fps]
        if any(len(u) != 1 or np.isnan(u[0].params).any() for u in uses):
            return None
        for k, fp in zip(faces, fps, strict=True):
            if k not in self.nets:
                self.nets[k] = FaceNet.of(fp)
        return None if any(self.nets[k] is None for k in faces) else [u[0] for u in uses]

    def _frames(self, fr) -> None:
        """``M``: from each parameter plane to mm along the edge and to one side of it, ``back`` its
        inverse; ``into``: that side's direction in space."""
        dX, Su, Sv, N = (np.array([getattr(x, a) for x in fr]) for a in ("dX", "Su", "Sv", "N"))
        with np.errstate(divide="ignore", invalid="ignore"):
            T = (dX / np.linalg.norm(dX, axis=2, keepdims=True))[:, None]
            self.into = np.cross(N, T)
            M = np.stack([np.stack([np.einsum("...k,...k->...", w, S) for S in (Su, Sv)], -1)
                          for w in (np.broadcast_to(T, N.shape), self.into)], -2)  # fmt: skip
            det = M[..., 0, 0] * M[..., 1, 1] - M[..., 0, 1] * M[..., 1, 0]
            back = np.stack([np.stack([M[..., 1, 1], -M[..., 0, 1]], -1),
                             np.stack([-M[..., 1, 0], M[..., 0, 0]], -1)], -2)  # fmt: skip
            self.M, self.back = M, back / det[..., None, None]

    def _legs(self, lines) -> None:
        """The unit legs of all edges, and between which places of its edge each one lies."""
        legs, lo, hi = [], [], []
        for n, line in enumerate(lines):
            d = line.legs.shape[1]
            at = (line.params - line.params[0]) / (line.params[-1] - line.params[0])
            legs.append(line.legs.reshape(-1, 3))
            lo.append(listed(np.full(len(at) - 1, n), at[:-1]).repeat(d))
            hi.append(listed(np.full(len(at) - 1, n), at[1:]).repeat(d))
        legs, lo, hi = np.concatenate(legs), np.concatenate(lo), np.concatenate(hi)
        size = np.linalg.norm(legs, axis=1)
        on = size > 0.0
        self.legs, self._leg_lo, self._leg_hi = legs[on] / size[on, None], lo[on], hi[on]

    def legs_of(self, runs: Runs) -> tuple[np.ndarray, np.ndarray]:
        """The unit legs ``(m, 3)`` of the edges along the runs, and the run of each: the way from
        a place of the run to a later one is a sum of non-negative multiples of them."""
        of, i0, i1 = runs
        s = np.searchsorted(self._leg_hi, listed(of, self.key[of, i0]), side="right")
        e = np.searchsorted(self._leg_lo, listed(of, self.key[of, i1]), side="left")
        k, q = _ranges(s, np.maximum(e, s))
        return self.legs[k], q

    def _outlines(self, faces, fps, uses) -> None:
        """The points of the shared edges' trimming curves, one use after the other; the segments of
        the faces' outlines; and boxes around each ``BLOCK`` of them."""
        pts, keys, own, sag, at = [], [], [], [], {}
        segs, grow, blocks, size, count = [], [], [], 0, 0
        self.faces: list[tuple[FacePatches, list[int]]] = []  # each with its uses
        for n, (ks, fp, us) in enumerate(zip(faces, fps, uses, strict=True)):
            for s, (k, f, u) in enumerate(zip(ks, fp, us, strict=True)):
                if k not in at:
                    cut = np.arange(0, len(f.trim), BLOCK)
                    at[k] = size, count, len(cut), len(self.faces)
                    self.faces.append((f, []))
                    segs.append(f.trim)
                    grow.append(f.tsag)
                    blocks.append(size + cut)
                    size, count = size + len(f.trim), count + len(cut)
                self.faces[at[k][3]][1].append(2 * n + s)
                pts.append(np.vstack([f.trim[u.first : u.last, 0], f.trim[u.last - 1, 1:]]))
                t = (u.params - u.params[0]) / (u.params[-1] - u.params[0])
                keys.append(listed(np.full(len(t), 2 * n + s), t))
                own.append((at[k][0] + u.first, at[k][1], at[k][1] + at[k][2]))
                sag.append(f.tsag.max())
        self.pts, self.pkey, self.sag = np.concatenate(pts), np.concatenate(keys), np.array(sag)
        self.pstart = np.cumsum([0] + [len(x) for x in pts])[:-1]
        self.own = np.array(own)  # per use: its first segment, and the blocks of its face
        self.segs, self.grow = np.concatenate(segs), np.concatenate(grow)
        self.block = np.r_[np.concatenate(blocks), size]
        ends = self.segs.min(1) - self.grow[:, None], self.segs.max(1) + self.grow[:, None]
        self.block_lo = np.minimum.reduceat(ends[0], self.block[:-1])
        self.block_hi = np.maximum.reduceat(ends[1], self.block[:-1])

    def aside(self, of: np.ndarray, place: np.ndarray) -> np.ndarray:
        """At a ``place`` of each edge ``of``, per face: 1 where the face lies on the side ``M``
        calls the second direction and not on the other one, -1 the other way round, else 0."""
        out = np.zeros((len(of), 2))
        order = np.argsort(of, kind="stable")
        for fp, uses in self.faces:
            u = np.array(uses)
            k, q = _ranges(np.searchsorted(of[order], u // 2, side="left"),
                           np.searchsorted(of[order], u // 2, side="right"))  # fmt: skip
            if not len(k):
                continue
            k, s = order[k], u[q] % 2
            at = self.uv[of[k], s, place[k]]
            step = ASIDE_MM * self.back[of[k], s, place[k], :, 1]
            p = np.stack([at + step, at - step], 1).reshape(-1, 2)
            on, there = np.isfinite(p).all(1), np.zeros(len(p))
            there[on] = _outline(fp).inside(p[on])
            there = np.where(on.reshape(-1, 2).all(1)[:, None], there.reshape(-1, 2), 0.0)
            out[k, s] = there[:, 0] - there[:, 1]
        return out

    def _leans(self, fps, uses) -> None:
        """Per use and end of the edge the angle by which the line there leans outwards: beyond the
        side of the face that goes on from the edge, as a cell across that side sticks out."""
        d = np.empty((self.n, 2, 2, 2))
        for n, (fp, us) in enumerate(zip(fps, uses, strict=True)):
            for s, (f, u) in enumerate(zip(fp, us, strict=True)):
                for end, (k, at) in enumerate((u.before, u.after)):
                    a, b = f.trim[f.uses[k].first if at == 0 else f.uses[k].last - 1]
                    d[n, s, end] = b - a if at == 0 else a - b
        y = np.einsum("nsekj,nsej->nsek", self.M[:, :, [0, -1]], d)
        beyond = np.degrees(np.arctan2(y[..., 0] * np.array([-1.0, 1.0]), y[..., 1]))
        a = np.minimum(beyond + LEAN, 0.5 * (beyond + 90.0))
        self.lean = np.radians(np.where(beyond <= LEAN_MOST, np.maximum(a, 0.0), 0.0))

    def _pools(self, faces: np.ndarray) -> None:
        """The faces' nets by their size: per use the pool and the number of the face in it."""
        groups: dict[tuple, list[int]] = {}
        for k in dict.fromkeys(faces.ravel().tolist()):
            net = self.nets[k]
            groups.setdefault((*net.P.shape[1:3], net.rational), []).append(k)
        self.pools = [Nets([self.nets[k] for k in ks]) for ks in groups.values()]
        at = {k: (g, i) for g, ks in enumerate(groups.values()) for i, k in enumerate(ks)}
        self.pool = np.array([at[k] for k in faces.ravel().tolist()]).reshape(-1, 2, 2)
        self.bounds = np.array([[self.nets[k].fp.bounds for k in ks] for ks in faces.tolist()])


class Shape:
    """The boxes along ``runs`` on both faces, but for their height (``rs``: twice the number of the
    run, plus the side). ``upright``: runs whose lines do not lean at the edge's ends."""

    def __init__(self, ed: Edges, runs: Runs, upright: np.ndarray) -> None:
        of, i0, i1 = (np.repeat(x, 2) for x in runs)
        s, mid, up = np.tile([0, 1], len(runs.of)), (i0 + i1) // 2, np.repeat(upright, 2)
        self.n, self.s, self.M, self.o = of, s, ed.M[of, s, mid], ed.uv[of, s, mid]
        a0 = np.where((i0 == 0) & ~up, ed.lean[of, s, 0], 0.0)
        a1 = np.where((i1 == INTERVALS) & ~up, ed.lean[of, s, 1], 0.0)
        self.leans = ((a0 > 0.0) | (a1 > 0.0)).reshape(-1, 2).any(1)
        self.b = np.stack([ed.uv[of, s, i0], ed.uv[of, s, i1]], 1)  # (2 R, 2, 2)
        ways = np.stack([-np.sin(a0), np.cos(a0)], 1), np.stack([np.sin(a1), np.cos(a1)], 1)
        self.d = np.stack([_apply(ed.back[of, s, i], w)
                           for i, w in zip((i0, i1), ways, strict=True)], 1)  # fmt: skip
        self.yb = np.stack([self.y(self.b[:, e], slice(None)) for e in (0, 1)], 1)
        self.yd = np.stack([_apply(self.M, self.d[:, e]) for e in (0, 1)], 1)
        self.sag = ed.sag[2 * of + s] * np.linalg.norm(self.M, axis=(1, 2))
        self._line(ed, listed(2 * of + s, ed.key[of, i0]), listed(2 * of + s, ed.key[of, i1]))

    def y(self, q: np.ndarray, rs) -> np.ndarray:
        """Points of the parameter plane in mm along the edge and into the face."""
        return _apply(self.M[rs], q - self.o[rs])

    def _line(self, ed: Edges, k0: np.ndarray, k1: np.ndarray) -> None:
        """The runs' trimming curves; ``ok``: a graph over the direction along the edge, between
        the lines at its ends, which lead into the face."""
        use = 2 * self.n + self.s
        lo = np.searchsorted(ed.pkey, k0, side="right")
        hi = np.maximum(np.searchsorted(ed.pkey, k1, side="left"), lo)
        at, count = lo - ed.pstart[use], hi - lo + 2
        self.mine = np.stack([at - 1, at + hi - lo], 1) + ed.own[use, :1]  # its own segments
        self.start = np.cumsum(count) - count
        self.rs = np.repeat(np.arange(len(count)), count)
        q, inner = np.empty((len(self.rs), 2)), np.ones(len(self.rs), bool)
        last = self.start + count - 1
        q[self.start], q[last] = self.b[:, 0], self.b[:, 1]
        inner[self.start] = inner[last] = False
        q[inner] = ed.pts[_ranges(lo, hi)[0]]
        self.line = Y = self.y(q, self.rs)
        step = np.diff(Y[:, 0], append=0.0)
        step[last] = np.inf
        self.low, self.high = (f.reduceat(Y[:, 1], self.start) for f in (np.minimum, np.maximum))
        self.box = np.hstack([f.reduceat(q, self.start) for f in (np.minimum, np.maximum)])
        between = np.minimum(self._right(Y, self.rs, 0), -self._right(Y, self.rs, 1))
        self.ok = ((np.minimum.reduceat(step, self.start) >= -ON_LINE_MM)
                   & (self.yb[:, 1, 0] > self.yb[:, 0, 0]) & (self.yd[..., 1] > 0.0).all(1)
                   & (np.minimum.reduceat(between, self.start) >= -ON_LINE_MM))  # fmt: skip

    def _right(self, y: np.ndarray, rs, end: int) -> np.ndarray:
        """How far points lie to the right of the line at an ``end`` of their run."""
        r, d = y - self.yb[rs, end], self.yd[rs, end]
        return (r[:, 0] * d[:, 1] - r[:, 1] * d[:, 0]) / np.linalg.norm(d, axis=1)

    def top(self, rs: np.ndarray, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The upper corners of the boxes ``rs`` at the heights ``h`` in mm ``(n, 2, 2)``; and
        whether the line across them passes above the run and the two at its ends do not cross."""
        Y = self.yb[rs] + h[:, None, None] * self.yd[rs]
        A, B = Y[:, 0], Y[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            slope = (B[:, 1] - A[:, 1]) / (B[:, 0] - A[:, 0])
            least = np.minimum(*(A[:, 1] + (self.yb[rs, e, 0] - A[:, 0]) * slope for e in (0, 1)))
            ok = (B[:, 0] > A[:, 0]) & (least > self.high[rs] + self.sag[rs])
        return Y, ok & (self._right(A, rs, 1) < 0.0) & (self._right(B, rs, 0) > 0.0)

    def around(self, rs: np.ndarray, h: np.ndarray) -> np.ndarray:
        """Rectangles ``(n, 4)`` of the parameter planes around the runs and the boxes' tops."""
        q = self.b[rs] + h[:, None, None] * self.d[rs]
        lo, hi = np.minimum(self.box[rs, :2], q.min(1)), np.maximum(self.box[rs, 2:], q.max(1))
        return np.stack([lo[:, 0], hi[:, 0], lo[:, 1], hi[:, 1]], 1)

    def depth(self, ed: Edges, most: np.ndarray) -> np.ndarray:
        """How far every box may reach below the lowest point of its run, ``most`` at most, before
        another part of the outline comes (negative: one lies above it)."""
        out, floor, corners = most.copy(), self.low - most, []
        for level in (floor, self.high):
            for e in (0, 1):
                f = (level - self.yb[:, e, 1]) / self.yd[:, e, 1]
                corners.append(self.b[:, e] + f[:, None] * self.d[:, e])
        lo, hi = np.min(corners, 0), np.max(corners, 0)
        s, e = ed.own[2 * self.n + self.s, 1:].T
        for part, k, q in _batches(s, e):
            q = part.start + q
            near = ((ed.block_lo[k] <= hi[q]) & (ed.block_hi[k] >= lo[q])).all(1)
            k, q = k[near], q[near]
            k, of = _ranges(ed.block[k], ed.block[k + 1])
            b = q[of]  # the box of each segment
            other = (k < self.mine[b, 0]) | (k >= self.mine[b, 1])
            self._limit(ed, k[other], b[other], floor, out)
        return out

    def _limit(self, ed: Edges, k: np.ndarray, b: np.ndarray, floor, out: np.ndarray) -> None:
        """Lower ``out`` of the boxes ``b`` to where the segments ``k`` begin below their runs."""
        ya, yb = self.y(ed.segs[k, 0], b), self.y(ed.segs[k, 1], b)
        s0, s1 = np.zeros(len(k)), np.ones(len(k))
        for ga, gb in ((self._right(ya, b, 0), self._right(yb, b, 0)),
                       (-self._right(ya, b, 1), -self._right(yb, b, 1)),
                       (ya[:, 1] - floor[b], yb[:, 1] - floor[b]),
                       (self.high[b] - ya[:, 1], self.high[b] - yb[:, 1])):  # fmt: skip
            with np.errstate(divide="ignore", invalid="ignore"):
                at = ga / (ga - gb)
            s0 = np.where((ga < 0.0) & (gb > 0.0), np.maximum(s0, at), s0)
            s1 = np.where((ga > 0.0) & (gb < 0.0), np.minimum(s1, at), s1)
            s1 = np.where((ga <= 0.0) & (gb <= 0.0), -1.0, s1)
        on = np.flatnonzero((s1 - s0) * np.linalg.norm(yb - ya, axis=1) > ON_LINE_MM)
        k, b, ya, d, s0, s1 = k[on], b[on], ya[on], (yb - ya)[on], s0[on], s1[on]
        mid = ya + (0.5 * (s0 + s1))[:, None] * d
        under = mid[:, 1] < self._graph(mid[:, 0], b) - ON_LINE_MM
        upper = ya[:, 1] + np.maximum(s0 * d[:, 1], s1 * d[:, 1])
        sag = ed.grow[k] * np.linalg.norm(self.M[b], axis=(1, 2))
        np.minimum.at(out, b[under], (self.low[b] - upper - sag)[under])

    def _graph(self, x: np.ndarray, rs: np.ndarray) -> np.ndarray:
        """The height of the runs ``rs`` at the places ``x`` along the edge."""
        lo, wide = self.yb[:, 0, 0], self.yb[:, 1, 0] - self.yb[:, 0, 0]
        key = listed(self.rs, (self.line[:, 0] - lo[self.rs]) / wide[self.rs])
        end = np.r_[self.start[1:], len(self.line)] - 2
        k = np.searchsorted(key, listed(rs, (x - lo[rs]) / wide[rs]), side="right") - 1
        k = np.clip(k, self.start[rs], end[rs])
        a, b = self.line[k], self.line[k + 1]
        f = np.clip((x - a[:, 0]) / np.maximum(b[:, 0] - a[:, 0], 1e-300), 0.0, 1.0)
        return a[:, 1] + f * (b[:, 1] - a[:, 1])

    def lines(self, h: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """The four lines ``(n, 4, 3)`` of every box, ``a u + b v + c >= 0`` inside, in mm."""
        Y, out = self.yb + h[:, None, None] * self.yd, []
        below, back = np.zeros_like(self.o), np.zeros_like(self.o)
        below[:, 1], back[:, 0] = self.low - depth, -1.0
        for way, at in ((self.yd[:, 0], self.yb[:, 0]), (-self.yd[:, 1], self.yb[:, 1]),
                        (Y[:, 1] - Y[:, 0], Y[:, 0]), (back, below)):  # fmt: skip
            w = np.stack([way[:, 1], -way[:, 0]], 1)  # to the right of the line: inside
            w /= np.linalg.norm(w, axis=1, keepdims=True)
            a = np.einsum("nij,ni->nj", self.M, w)
            c = -np.einsum("ni,ni->n", w, at) - np.einsum("nj,nj->n", a, self.o)
            out.append(np.column_stack([a, c]))
        return np.stack(out, 1)


__all__ = ["ASIDE_MM", "INTERVALS", "Edges", "Joint", "Runs", "Shape", "Shared"]
