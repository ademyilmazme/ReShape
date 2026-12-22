"""S4: exact hull separation of face pairs by Bezier subdivision (1.1).

The relative S4 check (``selfint_rel``) decides most components from base samples and motion
bounds; what it leaves undecided used to go to the sampled frozen rule, which cannot resolve gaps
below its sample spacing (thin walls of real parts). This module decides those pairs on the
**result geometry itself**:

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
  (twice the midpoint deviation from the pcurve), meets that rectangle (Liang-Barsky);
- for **adjacent** faces, patches near what the faces share need only be apart (by more than
  ``TOUCH_MM``, less close to a corner: ``sharedband.opening``), not by the margin: no
  clearance can hold where two faces meet, and one that
  would be a contact is not separable at all (report 37). Near is the relative check's own near
  band (``rho``: inside it the wedge decides, not the margin), at least ``NEAR_BANDS`` bands;
- a pair of patches of adjacent faces of which one lies within ``band`` of the shared edges and
  vertices is at the shared boundary (``sharedband``). ``band`` is as wide as the tolerances of
  those edges leave the faces' positions undefined, and no wider: until report 37 it was at
  least 0.05 mm, and whatever happened inside was passed.

A pair is ``clear`` when every open patch pair is separated or at the shared boundary (basis
``exact_hull``: the convex hull property and separating axes, up to the B-Rep's own tolerance at
the shared edge). Anything else is ``undecided`` and goes on to the witness search and the
sampled fallback. A common point beyond the boundary (``meeting``) ends the subdivision early,
undecided as well: nothing here ever declares an intersection.
"""

from __future__ import annotations

import math
import time

import numpy as np

from ..core.errors import KernelError
from ..kernel import ShapeHandle
from ..kernel.bezier import (
    FacePatches,
    face_patches,
    shared_vertex_points,
)
from ..kernel.curvehull import edge_polyline
from . import curvedsep
from .hullcells import _Cells, _separated, cut_choice, halve, separation
from .inherited import REF_CELL_MM, SameCells, same_net
from .meeting import MEET_MM, common_points, in_cells
from .sharedband import (
    BAND_MIN_MM,
    BAND_SAG_ROOM,
    TOUCH_MM,
    Boundary,
    band_sag,
    hull_band,
    opening,
    tight_band,
)
from .trimdomain import _crossings, _inside, domain_state  # noqa: F401

CLEAR, UNDECIDED = "clear", "undecided"
MAX_ROUNDS = 128  # subdivision rounds per pair (each halves one cell of an open pair once)
MIN_PATCH_MM = 1e-5  # no subdivision below this control-point box diagonal
MEET_EVERY = 6  # rounds between two searches for a common point
MEET_PAIRS = 16  # open pairs searched, the smallest
MAX_ACTIVE = 1_000_000  # open patch pairs at one round
CHUNK = 4_000_000  # pair-matrix entries per broadcast
# R7: the stage and each pair are held to deterministic work budgets (patch-pair separation
# tests plus one per child patch made); the wall-clock caps of 1.1/1.2 (60 s per check, 4 s
# per pair) decided verdicts by machine load (SimJEB 479: three pairs at their time cap). The
# wall clock stays as a backstop of the stage only, far above what the work budget takes.
HULL_WORK = 15_000_000  # work units of the S4 stage: all undecided pairs of one check
HULL_PAIR_WORK = 3_000_000  # ... and per pair
FIRST_WORK = 100_000  # ... per pair at first: a few hard ones do not use up what the others need
HULL_BACKSTOP_S = 300.0  # wall-clock guard of the stage (reported as such, not a budget)
HULL_BUDGET_S = HULL_BACKSTOP_S  # 1.2 name, kept for callers
HULL_PAIR_S = 60.0  # wall-clock guard per pair


def _candidates(A: _Cells, B: _Cells, cm: float) -> tuple[np.ndarray, np.ndarray]:
    a_lo, a_hi = A.lo.min(0), A.hi.max(0)
    b_lo, b_hi = B.lo.min(0), B.hi.max(0)
    ka = np.flatnonzero(((A.lo <= b_hi + cm) & (A.hi >= b_lo - cm)).all(1))
    kb = np.flatnonzero(((B.lo <= a_hi + cm) & (B.hi >= a_lo - cm)).all(1))
    out_a, out_b = [], []
    step = max(1, CHUNK // max(len(kb), 1))
    for s in range(0, len(ka), step):
        a = ka[s : s + step]
        gap = np.maximum(A.lo[a, None] - B.hi[None, kb], B.lo[None, kb] - A.hi[a, None]).max(2)
        x, y = np.nonzero(gap < cm)
        out_a.append(a[x])
        out_b.append(kb[y])
    if not out_a:
        return np.zeros(0, int), np.zeros(0, int)
    return np.concatenate(out_a), np.concatenate(out_b)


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
        ok &= boundary.beyond(d)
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
    extra=None,
    meet: bool = False,
    known=None,
) -> tuple[str, dict]:
    """Halve one patch of every open pair (``hullcells.cut_choice``) until all pairs are decided,
    within ``work_cap`` work units (separation tests + 1 per child patch; ``info["work"]``). 1.5:
    ``extra(A, B, ia, ib)`` may decide further pairs (a relative bound: ``localbound``); how
    many it closed is ``info["extra_closed"]``; open pairs leave seeds (``info["seeds"]``:
    rectangle centres in each face's (u, v)) for the witness search. ``meet``: stop at two
    points of the faces that rule out a pass (``_meeting``: ``info["meeting"]``). ``known``
    (``inherited.SameCells``): open cells that are as close on the reference are set aside."""
    ia, ib = _candidates(A, B, cm)
    info: dict = {"rounds": 0, "pairs_tested": 0, "work": 0, "extra_closed": 0}
    if boundary is not None:
        info.update(near_apart=0, opens=0, banded=0)
    sides, quadrics = None, curvedsep.Quadrics()
    for rnd in range(MAX_ROUNDS + 1):
        if len(ia):
            sep, axis = separation(A, B, ia, ib, cm)
            info["pairs_tested"] += len(ia)
            info["work"] += len(ia)
            if extra is not None and not sep.all():
                rest = np.flatnonzero(~sep)
                more = extra(A, B, ia[rest], ib[rest])
                sep[rest[more]] = True
                info["extra_closed"] += int(more.sum())
            keep, need = ~sep, np.full(len(ia), cm)
            if boundary is not None and keep.any():
                sides = boundary.beside(A), boundary.beside(B)
                # beside what two faces share no clearance can hold; there they must not touch
                near = np.flatnonzero(keep & sides[0].near[ia] & sides[1].near[ib])
                need[near] = opening(np.minimum(sides[0].radius[ia[near]],
                                                sides[1].radius[ib[near]]))  # fmt: skip
                apart = _separated(A, B, ia[near], ib[near], need[near])
                info["near_apart"] += int(apart.sum())
                less = near[apart][need[near[apart]] < TOUCH_MM]
                info["opens"] += int((~_separated(A, B, ia[less], ib[less], TOUCH_MM)).sum())
                keep[near[apart]] = False
                band = keep & boundary.holds(*sides, ia, ib, cm)
                info["banded"] += int(band.sum())
                keep &= ~band
            if known is not None and keep.any():
                rest = np.flatnonzero(keep)
                keep[rest[known(A, B, ia[rest], ib[rest], need[rest])]] = False
            if quadrics.due(rnd, int(keep.sum()), info["work"]):  # thin curved walls
                rest = np.flatnonzero(keep)
                bent = quadrics.apart(A.P, B.P, ia[rest], ib[rest], need[rest])
                keep[rest[bent]] = False
                if boundary is not None:
                    info["opens"] += int((need[rest[bent]] < TOUCH_MM).sum())
                info["work"] += curvedsep.WORK * len(rest)
                info["quadrics"] = quadrics.settled
            ia, ib, axis, need = ia[keep], ib[keep], axis[keep], need[keep]
        info["rounds"] = rnd
        if not len(ia):
            return CLEAR, info
        tiny = max(A.diag[ia].max(), B.diag[ib].max()) < MIN_PATCH_MM
        over = info["work"] + len(ia) * 4 > work_cap  # the next round's splits and tests
        late = time.perf_counter() > deadline
        if meet and (rnd % MEET_EVERY == MEET_EVERY - 1 or tiny):
            found = _meeting(A, B, fa, fb, ia, ib, cm, boundary, known)
            if found is not None:
                gap = found["distance_mm"]
                info.update(why="the faces have a common point" if gap <= MEET_MM else
                            f"the faces are {gap:.2g} mm apart at one place", meeting=found,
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
                d = boundary.distance(pts)
                info["open_distance_to_boundary_mm"] = [float(d.min()), float(d.max())]
            return UNDECIDED, info
        way = cut_choice(A, B, ia, ib, axis, rnd, sides, need)
        A, ka, na = halve(A, fa, ia, way < 2, way % 2)
        B, kb, nb = halve(B, fb, ib, way >= 2, way % 2)
        info["work"] += 2 * (na + nb)
        ia = np.concatenate([ka[:, 0], ka[:, 1], ka[:, 0]])  # one of the two was halved
        ib = np.concatenate([kb[:, 0], kb[:, 0], kb[:, 1]])
        ok = (ia >= 0) & (ib >= 0)
        ia, ib = ia[ok], ib[ok]
    return UNDECIDED, info


class HullSeparation:
    """Bezier patches of the result's faces, built on demand and cached."""

    def __init__(self, result: ShapeHandle) -> None:
        self.result = result
        self._faces: dict[int, tuple[FacePatches, _Cells] | None] = {}
        self._edges: dict[tuple[int, float], np.ndarray] = {}

    def _face(self, k: int):
        if k not in self._faces:
            try:
                fp = face_patches(self.result, k)
                keep, free = domain_state(fp.rect, fp.perr, fp)
                cells = _Cells.of(fp.ctrl[keep], fp.rect[keep], fp.perr[keep], free[keep])
                self._faces[k] = (fp, cells)
            except KernelError, ValueError:
                self._faces[k] = None
        return self._faces[k]

    def patches(self, k: int) -> FacePatches | None:
        f = self._face(k)
        return None if f is None else f[0]

    def _edge(self, e: int, sag: float) -> np.ndarray:
        key = (e, sag)
        if key not in self._edges:
            self._edges[key] = edge_polyline(self.result, e, sag)
        return self._edges[key]

    def pair(
        self,
        i: int,
        j: int,
        cm: float,
        *,
        edges=(),
        vertices=(),
        band: float | None = None,
        near: float = 0.0,
        meet: bool = True,
        known=None,
        time_cap_s: float = 5.0,
        work_cap: float = math.inf,
    ) -> tuple[str, dict]:
        """``clear`` or ``undecided`` for faces ``i`` and ``j`` of the result. Adjacent pairs
        pass their shared edge indices and vertex points, the band width and ``near``, the
        distance within which they need only be apart (at least ``NEAR_BANDS`` bands). ``work_cap``:
        deterministic budget of the subdivision; ``time_cap_s``: wall-clock guard; ``meet``: stop
        at a common point (else at the budget, with the whole region left open); ``known``: see
        ``_refine``."""
        fi, fj = self._face(i), self._face(j)
        if fi is None or fj is None:
            return UNDECIDED, {"why": "no Bezier form (conversion failed or weight <= 0)"}
        try:
            boundary = None if band is None else self.boundary(edges, vertices, band, near)
        except ValueError as exc:
            return UNDECIDED, {"why": str(exc)}
        try:
            status, info = _refine(fi[1], fj[1], fi[0], fj[0], cm, boundary,
                                   time.perf_counter() + time_cap_s, work_cap, meet=meet,
                                   known=known)  # fmt: skip
        except (ValueError, FloatingPointError) as exc:
            return UNDECIDED, {"why": f"subdivision failed: {exc}"}
        if band is not None:
            info["band_mm"] = band
        return status, info

    def boundary(self, edges, vertices, band: float, near: float) -> Boundary:
        """What two adjacent faces share, with its band (``ValueError``: nothing, or an edge
        without a Bezier form)."""
        sag = band_sag(band)
        pts = [self._edge(e, sag) for e in edges]
        pts += [np.asarray(v, float).reshape(1, 3) for v in vertices]
        if not pts:
            raise ValueError("adjacent pair without a shared boundary")
        return Boundary(pts, sag, band, near)

    def same_cells(self, other: HullSeparation, i: int, j: int, cm: float, edges, vertices,
                   band: float | None, near: float) -> SameCells | None:  # fmt: skip
        """The cells of faces ``i`` and ``j`` of ``other`` on this shape, the reference
        (``None``: their correspondence is not established)."""
        a, b = (same_net(self.patches(k), other.patches(k)) for k in (i, j))
        if a is None or b is None:
            return None
        try:
            shared = None if band is None else self.boundary(edges, vertices, band, near)
        except ValueError:
            return None
        return SameCells(a, b, cm, shared)


# -- the S4 stage (used by ``selfint_rel``) -----------------------------------------------


def judged_pair_edges(rel) -> dict[tuple[int, int], list[int]]:
    """Shared edges of each adjacent pair of the base, numbered on the judged shape
    (RelativeS4.edge_map: the STEP reader may add degenerate edges, report 35)."""
    pair_edges = rel.cache["adj"][0]
    m = getattr(rel, "edge_map", None)
    return pair_edges if m is None else {ij: [m[e] for e in es] for ij, es in pair_edges.items()}


def hull_stage(result, rel, S, und_pairs, und_adj, p, cancel, res_tol, hs=None,
               lone=False) -> dict:  # fmt: skip
    """Exact hull separation (``hullsep``) of the undecided non-adjacent and adjacent pairs on
    the result; returns the decided pairs and a summary. Within ``HULL_WORK`` work units
    (``HULL_PAIR_WORK`` per pair, the base test of a pair included): deterministic, so the
    verdict does not depend on the machine's load; ``HULL_BACKSTOP_S`` only guards the wall time.
    Every pair is given ``FIRST_WORK`` first; those that need more come after all others.
    ``lone``: a pair that is then the only one left may use all that is left of ``HULL_WORK``; the
    limit per pair is there for the others (report 38: the more accurate a shared edge, the
    closer to it the faces have to be separated).

    Adjacent pairs are tested with the band their shared edges' own tolerances leave undefined
    (``sharedband.tight_band``). A pair that is open with it is not clear: no wider band passes it
    (S4-C). ``out["opened"]``: pairs that are clear, but part from a corner so slowly that they
    are less than ``TOUCH_MM`` apart beside it.

    A pair left open is subdivided again with its open cells compared with the same cells of the
    base (``inherited``): when those that are as close there are all that is open, the
    near-contact is the reference's (excluded and warned, D2). Cells that are apart there keep
    the pair open, whatever else the two faces share with the reference.

    1.5: ``hs`` reuses the result's Bezier patches; per open pair ``out["seeds"]`` (rectangle
    centres in each face's (u, v)) and ``out["bands"]`` (of an adjacent pair: that band, and the
    distance from the boundary below which only a proved crossing is a witness) feed the witness
    search."""
    t0 = time.perf_counter()
    stage = _Stage(result, rel, S, p, res_tol, hs)
    out = stage.out
    jobs = [("non_adjacent", *ij) for ij in und_pairs] + [("adjacent", *ij) for ij in und_adj]
    for most in (FIRST_WORK, HULL_PAIR_WORK):
        again, last = [], lone and most > FIRST_WORK
        for kind, i, j in jobs:
            cancel()
            left = HULL_BACKSTOP_S - (time.perf_counter() - t0)
            if out["work"] >= HULL_WORK or left <= 0:
                out["budget_skipped"] += 1
                out["backstop_reached"] = out.get("backstop_reached", False) or left <= 0
            elif not stage.decide(kind, i, j, HULL_WORK if last else most,
                                  max(left, 1.0) if last else min(HULL_PAIR_S, max(left, 1.0))
                                  ):  # fmt: skip
                again.append((kind, i, j))
        jobs = again
        lone = lone and len(jobs) == 1
    out["seconds"] = time.perf_counter() - t0
    return out


class _Stage:
    """The pairs of one ``hull_stage`` and what is known about them (``out``)."""

    def __init__(self, result, rel, S, p, res_tol, hs) -> None:
        self.result, self.base, self.S, self.p, self.res_tol = result, rel.base, S, p, res_tol
        self.pair_edges, self.pair_vertices = rel.cache["adj"]
        self.res_edges = judged_pair_edges(rel)  # the same edges, numbered on the result
        self.hs = hs if hs is not None else HullSeparation(result)
        self.hb = rel.cache.setdefault("hull_base", HullSeparation(rel.base))
        self.loose = getattr(rel, "loose", frozenset())
        self.out = {"non_adjacent_cleared": [], "adjacent_cleared": [], "open": [],
                    "budget_skipped": 0, "apart_below_margin": [], "band_max_mm": 0.0,
                    "opened": [], "reference_contacts": [], "work": 0, "work_budget": HULL_WORK,
                    "seeds": {}, "bands": {}}  # fmt: skip

    def _pair(self, i: int, j: int, cm: float, most: int, seconds: float, **kw):
        cap = max(min(most, HULL_WORK - self.out["work"]), 0)
        status, info = self.hs.pair(i, j, cm, work_cap=cap, time_cap_s=seconds, **kw)
        self.out["work"] += int(info.get("work", 0))
        return status, info

    def decide(self, kind: str, i: int, j: int, most: int, seconds: float) -> bool:
        """Examine a pair within ``most`` work units; ``False``: too few for it."""
        out, cm, n = self.out, self.p.clear_margin, (i, j)
        band, wide, binfo, rho = None, None, {}, 0.0
        if kind == "adjacent":
            S, edges = self.S, self.res_edges.get(n, [])
            rho = (self.p.rho_h * max(S[i].h_cov, S[j].h_cov)) if S is not None else 1.0
            wide, binfo = hull_band(self.result, self.res_tol, edges, i, j, cm, rho)
            band = tight_band(binfo)
        # the result's own shared vertices: the base adjacency holds reference positions,
        # which the morph moved
        v_res = shared_vertex_points(self.result, i, j) if self.pair_vertices.get(n) else []
        own = {"edges": self.res_edges.get(n, []), "vertices": v_res, "band": band, "near": rho}
        status, info = self._pair(i, j, cm, most, seconds, **own)
        new, same = False, None  # new: a contact of material points apart on the reference
        if status != CLEAR and not {i, j} & self.loose:
            same = self.hb.same_cells(self.hs, i, j, cm, self.pair_edges.get(n, []),
                                      self.pair_vertices.get(n, []), band, rho)  # fmt: skip
        if same is not None:
            was = same.gap(info["meeting"]["uv"]) if "meeting" in info else None
            new = was is not None and was >= cm
            if not new:
                status, info = self._pair(i, j, cm, most, seconds, known=same, **own)
                new = "meeting" in info  # not one that is as close on the reference
                was = same.gap(info["meeting"]["uv"]) if new else None
            if new:
                info["meeting"]["reference_gap_mm"] = was
        elif status != CLEAR:
            info["reference"] = "correspondence with the reference not established"
        if status == CLEAR:
            out["band_max_mm"] = max(out["band_max_mm"], band or 0.0)
            if info.get("opens"):
                out["opened"].append(n)
            if same is None or not same.count:
                out[f"{kind}_cleared"].append(n)
            else:
                out["reference_contacts"].append(self._contact(kind, i, j, same))
            return True
        if info.get("why") == "work cap" and most < HULL_PAIR_WORK:
            return False
        out["bands"][n] = None if band is None else (band, max(band, wide))
        if kind == "non_adjacent" and not (new and info["meeting"]["distance_mm"] < TOUCH_MM):
            # S4-A: two questions, do they meet and are they apart enough. Apart by less
            # than the margin is no pass, but no contact either
            if self._pair(i, j, TOUCH_MM, HULL_PAIR_WORK, seconds)[0] == CLEAR:
                info["why"] = (f"apart by more than {TOUCH_MM:g} mm but by less than the "
                               f"clear margin of {cm:g} mm")  # fmt: skip
                out["apart_below_margin"].append(n)
        if "seeds" in info:
            out["seeds"][n] = info.pop("seeds")
        if len(out["open"]) < 40:
            out["open"].append({"faces": [i + 1, j + 1], "kind": kind, **binfo,
                                **{k: v for k, v in info.items() if k != "pairs_tested"}
                                })  # fmt: skip
        return True

    def _contact(self, kind: str, i: int, j: int, same: SameCells) -> dict:
        ids = self.base.index.faces
        return {"pair": [ids[i], ids[j]], "faces": [i + 1, j + 1], "adjacent": kind == "adjacent",
                "d_ref_mm": self.p.clear_margin, "cells": same.count,
                "box_mm": [x.round(4).tolist() for x in same.box],
                "how": f"hull: {same.count} pairs of cells up to {REF_CELL_MM:g} mm are within the "
                "clear margin on the reference as well, the rest is clear"}  # fmt: skip


__all__ = [
    "BAND_MIN_MM",
    "BAND_SAG_ROOM",
    "CLEAR",
    "UNDECIDED",
    "HullSeparation",
    "hull_stage",
    "judged_pair_edges",
]
