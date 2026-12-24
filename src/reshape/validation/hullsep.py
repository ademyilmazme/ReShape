"""S4: exact hull separation of face pairs by Bezier subdivision (1.1).

Decides pairs of faces on the **geometry itself**, thin walls of real parts included, whose gap a
rule from samples cannot resolve:

- every face is split into its rational Bezier patches (``kernel.bezier``); a patch lies in the
  convex hull of its control points when all weights are positive (checked);
- two patches are **separated** when the boxes of their control points, or their projections on
  the line through their control-point centroids, are at least ``clear_margin`` apart (a
  separating axis of the two convex hulls: exact up to floating point); 1.5: also on either
  patch's mean normal (the cross product of its control net's diagonals), the separating axis
  of two nearby, nearly parallel patches (thin walls, offset across a slope);
- otherwise one of the two patches is halved in one direction, the one that reaches farthest along
  the best axis (``hullcells``; de Casteljau in homogeneous coordinates), and the halves are
  tested, up to ``MAX_ROUNDS`` rounds or ``MAX_ACTIVE`` open patch pairs;
- patches outside the face's trimmed (u, v) domain are dropped: a patch is kept when a corner or
  the centre of its (u, v) rectangle, grown by the bound of its position error, is inside the
  sampled pcurve polygon (even-odd rule) or a polygon segment, grown by its measured sag
  (twice the midpoint deviation from the pcurve), meets that rectangle (Liang-Barsky). Towards the
  ends of a pcurve the polygon gets finer with the square of the distance (``outline.TRIM_OPENS``):
  two faces that share only a corner at the tip of a narrow third face part no faster than that,
  and an outline that is off by more lets them overlap there;
- for **adjacent** faces, patches near what the faces share need only be apart (by more than
  ``TOUCH_MM``, less close to a corner: ``sharedband.opening``), not by the margin: no
  clearance can hold where two faces meet, and one that
  would be a contact is not separable at all (report 37). Near is ``near`` (``exact.NEAR_MM`` at
  most), at least ``NEAR_BANDS`` bands;
- a pair of patches of adjacent faces of which one lies within the band of the shared edges and
  vertices is at the shared boundary (``sharedband``). The band is as wide as the tolerance of
  each edge leaves the faces' positions undefined there, and no wider: until report 37 it was at
  least 0.05 mm, and whatever happened inside was passed. So are two patches in one of the boxes
  along the edges in which the faces are known to meet at the edge only (``edgebox``).

A pair is ``clear`` when every open patch pair is separated or at the shared boundary (basis
``exact_hull``: the convex hull property and separating axes, up to the B-Rep's own tolerance at
the shared edge). Anything else is ``undecided``, and a contact is looked for (``witness``). A
common point beyond the boundary (``meeting``) ends the subdivision early, undecided as well:
nothing here ever declares an intersection.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress

import numpy as np

from ..core.errors import KernelError
from ..geometry.bernstein import raised
from ..geometry.primitives import AnalyticFace
from ..kernel import ShapeHandle
from ..kernel.bezier import FacePatches, face_patches
from ..kernel.checks import corners, face_vertices, vertex_positions
from ..kernel.curvehull import EdgeLine, edge_polyline
from . import curvedsep
from .edgebox import Shared, edge_boxes
from .edgerun import Joint
from .facenet import FaceNet
from .hullcells import _Cells, candidates, cut_choice, gaps, halve
from .inherited import PAST, SameCells, refit_net, same_net
from .meeting import MEET_MM, common_points, in_cells
from .needle import Needle
from .sameplace import Place
from .sharedband import (
    NEAR_BANDS,
    TOUCH_MM,
    Boundary,
    Boxes,
    band_sag,
    opening,
    tight_band,
)
from .together import Together, apart_beside, told_apart
from .trimdomain import _crossings, _inside, _outline, domain_state  # noqa: F401

CLEAR, UNDECIDED = "clear", "undecided"
MAX_ROUNDS = 128  # subdivision rounds per pair (each halves one cell of an open pair once)
# no subdivision below this control-point box diagonal: what ``sharedband.opening`` asks for beside
# a corner, 1e-9 mm at the edge of its band, takes cells this small; rounding is 1e-13 mm
MIN_PATCH_MM = 1e-7
# control points per direction at least: many pairs are subdivided at once if their nets have one
# size (``together``). A net of a higher degree lies in the hull of the lower one's
NET = 4
MEET_WORK = 2_000  # work units before the first search for a common point; then every time twice
MEET_PAIRS = 16  # open pairs searched, the smallest
FINER = 64.0  # the edges' polylines are that much closer where a contact is at the band's rim
MAX_ACTIVE = 1_000_000  # open patch pairs at one round
ON_VERTEX_MM = 1e-6  # so much farther than its tolerance from a vertex an edge may end
# work units (separation tests, and one per child patch) of each pair that shares nothing, and of
# each adjacent one, while all of them are subdivided at once (``told_apart``)
TOGETHER_WORK = 8_000
BESIDE_WORK = 100_000


def _meeting(A: _Cells, B: _Cells, fa, fb, ia, ib, cm: float, boundary: Boundary | None,
             known=None) -> dict | None:  # fmt: skip
    """Two computed points of the two faces (``meeting``), from the smallest open pairs, that are
    closer than the faces have to be there: ``cm``, or ``opening`` near what they share. Both are
    beyond the band of that, and in their trimmed faces or on their trimming curves (``inside``:
    which). No subdivision separates the pair then: the cells that hold the points are never
    dropped, and never that far apart. Not one that is as close on the reference (``known``)."""
    pick = np.argsort(np.maximum(A.diag[ia], B.diag[ib]), kind="stable")[:MEET_PAIRS]
    ia, ib = ia[pick], ib[pick]
    x, pts, dist = common_points(A.P[ia], B.P[ib])
    d = np.full(len(ia), np.inf) if boundary is None else boundary.distance(pts)
    need = cm if boundary is None else np.where(
        d > boundary.reach + boundary.sag, cm, opening(np.maximum(d - boundary.sag, 0.0)))
    ok, inside = dist < need * (1.0 - 1e-6), np.ones(len(ia), bool)
    if boundary is not None:
        ok &= boundary.beyond(pts)
    where = []
    for C, f, k, c in ((A, fa, ia, 0), (B, fb, ib, 2)):
        rect = in_cells(C.rect[k], x[:, c : c + 2])
        keep, free = domain_state(rect, C.perr[k], f)
        ok, inside = ok & keep, inside & free
        where.append(f.native(rect)[:, ::2])
    if known is not None and ok.any():
        t = np.flatnonzero(ok)
        ok[t] = ~known.close(np.hstack(where)[t])
    if not ok.any():
        return None
    # a common point rather than a close one, inside rather than on a curve, far from the boundary
    k = max(np.flatnonzero(ok), key=lambda n: (dist[n] <= MEET_MM, inside[n],
                                               -dist[n] if boundary is None else d[n]))  # fmt: skip
    out = {"point": pts[k].tolist(), "uv": [*where[0][k].tolist(), *where[1][k].tolist()],
           "distance_mm": float(dist[k]), "inside": bool(inside[k])}  # fmt: skip
    return out if boundary is None else {**out, "boundary_mm": float(d[k])}


def _refine(
    A: _Cells,
    B: _Cells,
    fa: FacePatches,
    fb: FacePatches,
    cm: float,
    boundary: Boundary | None,
    deadline: float,
    work_cap: float = math.inf,
    meet: bool = False,
    known=None,
) -> tuple[str, dict]:
    """Halve one patch of every open pair (``hullcells.cut_choice``) until all pairs are decided,
    within ``work_cap`` work units (separation tests + 1 per child patch; ``info["work"]``). Open
    pairs leave seeds (``info["seeds"]``: rectangle centres in each face's (u, v)) for the witness
    search. ``meet``: stop at two points of the faces that rule out a pass (``_meeting``:
    ``info["meeting"]``). ``known`` (``inherited.SameCells``): open cells that are as close on the
    reference are set aside."""
    ia, ib = candidates(A, B, cm)
    info: dict = {"rounds": 0, "pairs_tested": 0, "work": 0}
    if boundary is not None:
        info.update(near_apart=0, opens=0, banded=0)
    sides, quadrics, search = (None, None), curvedsep.Quadrics(), MEET_WORK
    for rnd in range(MAX_ROUNDS + 1):
        if len(ia):
            gap, axis = gaps(A, B, ia, ib, cm)
            sep = gap >= cm
            info["pairs_tested"] += len(ia)
            info["work"] += len(ia)
            keep, need = ~sep, np.full(len(ia), cm)
            if boundary is not None and keep.any():
                sides = boundary.beside(A, sides[0], 0), boundary.beside(B, sides[1], 1)
                need, apart, band = boundary.settled(*sides, ia, ib, gap, keep, cm)
                info["near_apart"] += len(apart)
                info["opens"] += int((gap[apart] < TOUCH_MM).sum())
                info["banded"] += int(band.sum())
                keep[apart] = False
                keep &= ~band
            if known is not None and keep.any():
                rest = np.flatnonzero(keep)
                keep[rest[known(A, B, ia[rest], ib[rest], need[rest])]] = False
            if quadrics.due(rnd, keep.sum(), info["work"])[0]:  # thin curved walls
                rest = np.flatnonzero(keep)
                bent = quadrics.apart(A.P, B.P, ia[rest], ib[rest], need[rest])
                keep[rest[bent]] = False
                if boundary is not None:
                    info["near_apart"] += int((need[rest[bent]] < cm).sum())
                    info["opens"] += int((need[rest[bent]] < TOUCH_MM).sum())
                info["work"] += curvedsep.WORK * len(rest)
                info["quadrics"] = int(quadrics.settled[0])
            ia, ib, axis, need = ia[keep], ib[keep], axis[keep], need[keep]
        info["rounds"] = rnd
        if not len(ia):
            return CLEAR, info
        tiny = max(A.diag[ia].max(), B.diag[ib].max()) < MIN_PATCH_MM
        over = info["work"] + len(ia) * 4 > work_cap  # the next round's splits and tests
        late = time.perf_counter() > deadline
        if meet and (info["work"] >= search or tiny or over or late):
            search = 2 * info["work"]
            found = _meeting(A, B, fa, fb, ia, ib, cm, boundary, known)
            if found is not None:
                d = found["distance_mm"]
                info.update(why="the faces have a common point" if d <= MEET_MM else
                            f"the faces are {d:.2g} mm apart at one place", meeting=found,
                            open_pairs=len(ia), seeds=[found["uv"]])  # fmt: skip
                return UNDECIDED, info
        if rnd == MAX_ROUNDS or len(ia) * 2 > MAX_ACTIVE or tiny or over or late:
            info.update(
                open_pairs=int(len(ia)),
                largest_open_patch_mm=float(max(A.diag[ia].max(), B.diag[ib].max())),
                why=(
                    "round cap"
                    if rnd == MAX_ROUNDS
                    else "pair cap"
                    if len(ia) * 2 > MAX_ACTIVE
                    else "patches below the size floor"
                    if tiny
                    else "work cap"
                    if over
                    else "time backstop"
                ),
            )
            pts = np.concatenate([A.ctr[ia], B.ctr[ib]])
            info["open_box_mm"] = [pts.min(0).round(4).tolist(), pts.max(0).round(4).tolist()]
            pick = np.unique(np.linspace(0, len(ia) - 1, min(len(ia), 12)).astype(int))
            ra, rb = fa.native(A.rect[ia[pick]]), fb.native(B.rect[ib[pick]])
            seeds = np.column_stack([ra[:, 0] + ra[:, 1], ra[:, 2] + ra[:, 3],
                                     rb[:, 0] + rb[:, 1], rb[:, 2] + rb[:, 3]])  # fmt: skip
            info["seeds"] = (0.5 * seeds).tolist()
            if boundary is not None:
                d = boundary.nearest(pts, within=0.0)[0]
                info["open_distance_to_boundary_mm"] = [float(d.min()), float(d.max())]
            return UNDECIDED, info
        way = cut_choice(A, B, ia, ib, axis, rnd, None if boundary is None else sides, need)
        A, ka, wa, na = halve(A, _outline(fa), ia, way < 2, way % 2)
        B, kb, wb, nb = halve(B, _outline(fb), ib, way >= 2, way % 2)
        if boundary is not None:
            sides = sides[0].take(wa), sides[1].take(wb)
        info["work"] += 2 * (na + nb)
        ia = np.concatenate([ka[:, 0], ka[:, 1], ka[:, 0]])  # one of the two was halved
        ib = np.concatenate([kb[:, 0], kb[:, 0], kb[:, 1]])
        ok = (ia >= 0) & (ib >= 0)
        ia, ib = ia[ok], ib[ok]
    return UNDECIDED, info


class HullSeparation:
    """Bezier patches of the result's faces, built on demand and cached. ``refits``: of a
    reference, the faces that stay analytic in the result it is asked about."""

    def __init__(self, result: ShapeHandle, refits: Mapping[int, AnalyticFace] | None = None):
        self.result, self.refits = result, refits or {}
        self._faces: dict[int, tuple[FacePatches, _Cells] | None] = {}
        self._edges: dict[tuple[int, float], EdgeLine] = {}
        self._joints: dict[tuple[int, tuple[int, int]], Joint | None] = {}
        self._boxes: dict[tuple, Boxes] = {}
        self._corners: dict[int, frozenset[int]] = {}
        self._places: np.ndarray | None = None  # of the vertices

    def _face(self, k: int):
        if k not in self._faces:
            try:
                fp = face_patches(self.result, k)
                keep, free = domain_state(fp.rect, fp.perr, fp)
                net = fp.ctrl[keep]
                for axis in (1, 2):
                    while net.shape[axis] < NET:
                        net = raised(net, axis)
                cells = _Cells.of(net, fp.rect[keep], fp.perr[keep], free[keep],
                                  fp.arc_of(fp.rect[keep]))  # fmt: skip
                self._faces[k] = (fp, cells)
            except KernelError, ValueError:
                self._faces[k] = None
        return self._faces[k]

    def patches(self, k: int) -> FacePatches | None:
        f = self._face(k)
        return None if f is None else f[0]

    def corners(self, i: int, j: int) -> dict[int, np.ndarray]:
        """The corners (``checks.corners``) that faces ``i`` and ``j`` share, by their first vertex,
        and where they are."""
        if self._places is None:
            self._places = vertex_positions(self.result)
        for k in (i, j):
            if k not in self._corners:
                own = corners(self.result).of[list(face_vertices(self.result, k))]
                self._corners[k] = frozenset(own.tolist())
        return {v: self._places[v] for v in sorted(self._corners[i] & self._corners[j])}

    def _joint(self, e: int, faces: tuple[int, int]) -> Joint | None:
        """Edge ``e`` between two ``faces`` (``None``: it has no Bezier form, or no curves)."""
        if (e, faces) not in self._joints:
            try:
                self._joints[e, faces] = Joint.of(self.result, e, faces)
            except KernelError, ValueError:
                self._joints[e, faces] = None
        return self._joints[e, faces]

    def wedge(self, e: int, i: int, j: int) -> np.ndarray:
        """The angles in radians between faces ``i`` and ``j`` at places along their edge ``e``
        where they are known (none: nan)."""
        joint = self._joint(e, (i, j))
        w = np.zeros(0) if joint is None else joint.frames.wedge()
        w = w[np.isfinite(w)]
        return w if len(w) else np.full(1, np.nan)

    def _edge(self, e: int, sag: float) -> EdgeLine:
        key = (e, sag)
        if key not in self._edges:
            self._edges[key] = edge_polyline(self.result, e, sag)
        return self._edges[key]

    def told_apart(
        self, pairs, cm: float, cancel=lambda: None, own: Mapping | None = None
    ) -> tuple[list[tuple[int, int]], Together]:
        """``pairs`` of faces, all subdivided at once (``together``), and which of them are shown
        to be ``cm`` apart. Faces that share nothing get ``TOGETHER_WORK`` each. ``own``: of
        adjacent ones, what each pair shares (as for ``pair``); they get ``BESIDE_WORK``."""
        shared = {}
        if own is not None:
            self._boxed({ij: own[ij] for ij in pairs}, cm)
            for ij in pairs:
                with suppress(ValueError):  # ``pair`` says why
                    shared[ij] = self.shared(*ij, cm, **own[ij])
        faces = {k: self._face(k) for k in sorted({k for ij in pairs for k in ij})}
        faces = {k: f for k, f in faces.items() if f is not None and len(f[1])}
        pairs = [ij for ij in pairs if ij[0] in faces and ij[1] in faces
                 and (own is None or ij in shared)]  # fmt: skip
        cells, trims = ({k: f[c] for k, f in faces.items()} for c in (1, 0))
        if own is None:
            return pairs, told_apart(cells, pairs, cm, TOGETHER_WORK, trims=trims, cancel=cancel)
        return pairs, apart_beside(cells, pairs, [shared[ij] for ij in pairs], cm, BESIDE_WORK,
                                   trims=trims, cancel=cancel)  # fmt: skip

    def pair(
        self,
        i: int,
        j: int,
        cm: float,
        *,
        edges=(),
        tols=(),
        vertices=(),
        band: float | None = None,
        near: float = 0.0,
        needles: Sequence[Needle] = (),
        meet: bool = True,
        known=None,
        time_cap_s: float = 5.0,
        work_cap: float = math.inf,
    ) -> tuple[str, dict]:
        """``clear`` or ``undecided`` for faces ``i`` and ``j`` of the result. Adjacent pairs
        pass their shared edge indices and vertex points, the band width and ``near``, the
        distance within which they need only be apart (at least ``NEAR_BANDS`` bands); with the
        tolerances of the edges and vertices, and with ``needles``, see ``shared``. ``work_cap``:
        deterministic budget of the subdivision; ``time_cap_s``: wall-clock guard; ``meet``: stop
        at a common point (else at the budget, with the whole region left open); ``known``: see
        ``_refine``."""
        fi, fj = self._face(i), self._face(j)
        if fi is None or fj is None:
            return UNDECIDED, {"why": "no Bezier form (conversion failed or weight <= 0)"}
        if not (len(fi[1]) and len(fj[1])):
            return UNDECIDED, {"why": "no part of a face lies within its trimming curves"}
        own = {"edges": edges, "tols": tols, "vertices": vertices, "band": band, "near": near,
               "needles": needles}  # fmt: skip
        try:
            boundary = None if band is None else self.shared(i, j, cm, **own)
        except ValueError as exc:
            return UNDECIDED, {"why": str(exc)}
        end = time.perf_counter() + time_cap_s

        def refine(boundary: Boundary | None, most: float) -> tuple[str, dict]:
            return _refine(fi[1], fj[1], fi[0], fj[0], cm, boundary, end, most, meet=meet,
                           known=known)  # fmt: skip

        try:
            status, info = refine(boundary, work_cap)
            at = info.get("meeting", {}).get("point")
            if None not in (at, boundary) and boundary.undecided(np.array(at)):
                work = info["work"]  # a contact at the rim of the band
                boundary = self.shared(i, j, cm, **own, sag=boundary.sag / FINER)
                status, info = refine(boundary, work_cap - work)
                info["work"] += work
        except (ValueError, FloatingPointError) as exc:
            return UNDECIDED, {"why": f"subdivision failed: {exc}"}
        if band is not None:
            info["band_mm"] = boundary.band
        return status, info

    def boundary(self, edges, vertices, band: float, near: float, sag: float | None = None,
                 bands=None) -> Boundary:  # fmt: skip
        """What two adjacent faces share, with its band (``ValueError``: nothing, or an edge
        without a Bezier form). ``sag``: of the polylines of the edges; ``bands(lines, polys)``:
        these with the band at each point, where it is not the same everywhere."""
        sag = sag or band_sag(band)
        lines = [self._edge(e, sag) for e in edges]
        polys = [x.points for x in lines] + [np.asarray(v, float).reshape(1, 3) for v in vertices]
        if not polys:
            raise ValueError("adjacent pair without a shared boundary")
        polys, wide = (polys, None) if bands is None else bands(lines, polys)
        return Boundary(polys, max([sag, *(x.sag for x in lines)]), band, near, wide)

    def shared(self, i: int, j: int, cm: float, *, edges, tols=(), sag=None, needles=(),
               **own) -> Boundary:  # fmt: skip
        """``boundary`` of faces ``i`` and ``j``. With the tolerance of every edge and vertex
        (``tols``) its band is at each place what these and the angle between the faces there make
        it (``tight_band``), and there are ``Boxes`` along the edges. A vertex at the end of a
        shared edge has the band of this one, any other one that of its own tolerance.
        ``needles`` of third faces at the corners are shared as well (``needle``)."""
        if not tols:
            return self.boundary(edges, sag=sag, **own)
        joints = [self._joint(e, (i, j)) for e in edges]

        def bands(lines: list[EdgeLine], polys: list[np.ndarray]) -> tuple[list, list]:
            out = [(x, np.full(len(x), tight_band(tol, np.nan)))
                   for x, tol in zip(polys, tols, strict=True)]  # fmt: skip
            for n, (line, joint) in enumerate(zip(lines, joints, strict=True)):
                if joint is not None:
                    out[n] = joint.band(line, tols[n])
            ends = [(x[k], b[k]) for x, b in out[: len(lines)] for k in (0, -1)]
            for n in range(len(lines), len(out) if ends else 0):
                off, b = min((float(np.linalg.norm(x - out[n][0])), b) for x, b in ends)
                if off <= tols[n] + ON_VERTEX_MM:
                    out[n] = polys[n], np.full(1, b)
            out += [(x, np.full(len(x), tip.band)) for tip in needles for x in tip.sides]
            return [x for x, _ in out], [b for _, b in out]

        low = min((tight_band(tol, self.wedge(e, i, j)).min()
                   for e, tol in zip(edges, tols, strict=False)), default=own["band"])  # fmt: skip
        self._boxed({(i, j): {"edges": edges, "tols": tols, **own}}, cm)
        own["band"] = max([own["band"], *(tip.band for tip in needles)])
        out = self.boundary(edges, sag=sag or band_sag(low), bands=bands, **own)
        out.box(self._boxes[i, j, cm])
        return out

    def _boxed(self, pairs: Mapping[tuple[int, int], dict], cm: float) -> None:
        """Find the ``Boxes`` of ``pairs`` that have been asked for the first time."""
        new = [ij for ij in pairs if (*ij, cm) not in self._boxes]
        asked = []
        for ij in new:
            own = pairs[ij]
            reach = max(NEAR_BANDS * own["band"], own["near"])
            asked.append(Shared(ij, own["edges"], own["tols"][: len(own["edges"])], reach))
        got = edge_boxes(self.patches, self._joint, asked, cm)
        self._boxes.update({(*ij, cm): got.of(n) for n, ij in enumerate(new)})

    def _as_on(self, other: HullSeparation, k: int) -> FaceNet | None:
        """Face ``k`` of this shape at the parameters it has on ``other``."""
        net = same_net(self.patches(k), other.patches(k), 0.0 if k in self.refits else PAST)
        if net is None and k in self.refits:
            net = refit_net(self.refits[k], self.patches(k), other.patches(k))
        return net

    def same_cells(self, other: HullSeparation, i: int, j: int, cm: float, edges, vertices,
                   band: float | None, near: float, edge_map=None,
                   room: float = 1.0, met: bool = False) -> SameCells | None:  # fmt: skip
        """The cells of faces ``i`` and ``j`` of ``other`` on this shape, the reference
        (``None``: their correspondence is not established). ``edge_map``: this shape's edges
        on ``other``; ``room``, ``met``: ``SameCells``."""
        a, b = (self._as_on(other, k) for k in (i, j))
        if a is None or b is None:
            return None
        try:
            shared = None if band is None else self.boundary(edges, vertices, band, near)
        except ValueError:
            return None
        here = [other.patches(k) for k in (i, j)]

        def places() -> list[Place | None]:
            return [Place.of(other.result, self.result, k, edge_map,
                             None if net.fp is self.patches(k) else self.refits[k])
                    for k, net in ((i, a), (j, b))]  # fmt: skip

        return SameCells(a, b, cm, shared, here, places, room, met)


__all__ = [
    "CLEAR",
    "UNDECIDED",
    "HullSeparation",
]
