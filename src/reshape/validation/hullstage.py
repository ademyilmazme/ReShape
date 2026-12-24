"""S4: the exact pair stage: which pairs of faces are examined (``box_pairs``), in what order and
with how much work (``hull_stage``), on top of ``hullsep``."""

from __future__ import annotations

import math
import time
from contextlib import suppress

import numpy as np

from ..kernel.checks import POINT_MM, corners
from .hullsep import CLEAR, UNDECIDED, HullSeparation
from .inherited import AS_CLOSE, REF_CELL_MM, ROOM, SameCells
from .needle import Needles
from .sharedband import TIGHT_MM, TOUCH_MM, Boundary, hull_band, tight_band, touching

# R7: the stage and each pair are held to work budgets (patch-pair separation tests plus one per
# child patch made), so that the verdict does not depend on what else the computer does; the caps of
# 1.1/1.2 (60 s per check, 4 s per pair) let it decide (SimJEB 479: three pairs at their time cap).
# The wall clock is a guard. Until report 39 it could come first: hard pairs go at 40 000 to
# 130 000 units a second, and a pair had 60 s for its 6 000 000. All pairs of one part need
# 1 050 000 at most (107 results of Mode 1, 32 of Mode 3).
HULL_WORK = 30_000_000  # work units of the S4 stage: all undecided pairs of one check
HULL_PAIR_WORK = 6_000_000  # ... and per pair
FIRST_WORK = 100_000  # ... per pair at first: a few hard ones do not use up what the others need
TOGETHER_PAIRS = 8  # so many and more are subdivided at once (``together``)
HULL_BACKSTOP_S = 900.0  # wall-clock guard of the stage (reported as such, not a budget)
HULL_PAIR_S = 300.0  # wall-clock guard per pair


def box_pairs(boxes: np.ndarray, faces, gap: float) -> list[tuple[int, int]]:
    """Pairs ``i < j`` with ``i`` or ``j`` in ``faces`` whose boxes are closer than ``gap``
    (boxes that contain the faces: a pair left out is at least ``gap`` apart)."""
    lo, hi = boxes[:, 0], boxes[:, 1]
    out = set()
    for i in faces:
        sep = np.linalg.norm(np.maximum(np.maximum(lo - hi[i], lo[i] - hi), 0.0), axis=1)
        out |= {(min(i, j), max(i, j)) for j in np.flatnonzero(sep < gap).tolist() if j != i}
    return sorted(out)


def judged_pair_edges(rel) -> dict[tuple[int, int], list[int]]:
    """Shared edges of each adjacent pair of the base, numbered on the judged shape
    (RelativeS4.edge_map: the STEP reader may add degenerate edges, report 35)."""
    pair_edges = rel.cache["adj"][0]
    m = getattr(rel, "edge_map", None)
    return pair_edges if m is None else {ij: [m[e] for e in es] for ij, es in pair_edges.items()}


def hull_stage(result, rel, near: float, pairs, beside, p, cancel, res_tol, hs=None,
               lone=False) -> dict:  # fmt: skip
    """Exact hull separation (``hullsep``) of ``pairs`` of faces that share nothing and of those
    that share an edge or a vertex (``beside``: up to ``near`` from it they need only be apart).
    What is shown, what is left ``open`` and why. Within ``HULL_WORK`` work units
    (``HULL_PAIR_WORK`` per pair, the base test of a pair included), so that the verdict does not
    depend on the machine's load. Should a guard of the wall time end the stage or a pair before
    (``HULL_BACKSTOP_S``, ``HULL_PAIR_S``), what is left is open, never clear, and the reason says
    so.
    All pairs are subdivided at once (``together``) before the rest is examined one by one.
    There every pair is given ``FIRST_WORK`` first; those that need more come after all others.
    ``lone``: a pair that is then the only one left may use all that is left of ``HULL_WORK``; the
    limit per pair is there for the others (report 38: the more accurate a shared edge, the
    closer to it the faces have to be separated).

    Adjacent pairs are tested with the band their shared edges' own tolerances leave undefined
    (``sharedband.tight_band``). A pair that is open with it is not clear: no wider band passes it
    (S4-C). ``out["opened"]``: pairs that are clear, but part from a corner so slowly that they
    are less than ``TOUCH_MM`` apart beside it. ``out["needles"]``: those that are clear but for
    the tip of a third face between them, thinner than its sides are known (``needle``).

    A pair left open is subdivided again with its open cells compared with the same cells of the
    base (``inherited``): when those that are as close there are all that is open, the
    near-contact is the reference's (excluded and warned, D2; ``at``: the parameters of some of
    these cells, for ``passed``), once the faces are shown not to touch here but where they touch
    there. Cells that are apart there keep the pair open, whatever else the two faces share with
    the reference. ``out["as_close"]``: the open pairs that are as close there somewhere, and the
    parameters of such places.

    1.5: ``hs`` reuses the result's Bezier patches; per open pair ``out["seeds"]`` (rectangle
    centres in each face's (u, v)) and ``out["bands"]`` (of an adjacent pair: its ``Boundary``,
    the distance from it below which only a proved crossing is a witness, and the ``Boundary`` of
    the two faces on the base) feed the witness search."""
    begun = time.perf_counter()
    stage = _Stage(result, rel, near, p, res_tol, hs)
    out, jobs = stage.out, []
    for kind, some in (("non_adjacent", pairs), ("adjacent", beside)):
        apart = stage.together(kind, some, cancel) if len(some) >= TOGETHER_PAIRS else set()
        jobs += [(kind, *ij) for ij in some if ij not in apart]
    t0 = time.perf_counter()
    for most in (FIRST_WORK, HULL_PAIR_WORK):
        again, last = [], lone and most > FIRST_WORK
        for kind, i, j in jobs:
            cancel()
            left = HULL_BACKSTOP_S - (time.perf_counter() - t0)
            if out["work"] >= HULL_WORK or left <= 0:
                out["budget_skipped"] += 1
                out["backstop_reached"] |= left <= 0
                why = f"the stage's {HULL_BACKSTOP_S:g} s were over" if left <= 0 else (
                    "the stage's work budget was spent")  # fmt: skip
                out["open"].append({"faces": [i + 1, j + 1], "kind": kind, "why": why})
            elif not stage.decide(kind, i, j, HULL_WORK if last else most,
                                  max(left, 1.0) if last else min(HULL_PAIR_S, max(left, 1.0))
                                  ):  # fmt: skip
                again.append((kind, i, j))
        jobs = again
        lone = lone and len(jobs) == 1
    out["seconds"] = time.perf_counter() - begun
    return out


class _Stage:
    """The pairs of one ``hull_stage`` and what is known about them (``out``)."""

    def __init__(self, result, rel, near: float, p, res_tol, hs) -> None:
        self.result, self.base, self.near, self.p, self.res_tol = result, rel.base, near, p, res_tol
        self.pair_edges, self.pair_vertices = rel.cache["adj"]
        self.res_edges = judged_pair_edges(rel)  # the same edges, numbered on the result
        self.edge_map = getattr(rel, "edge_map", None)
        self.hs = hs if hs is not None else HullSeparation(result)
        self.hb = rel.cache.setdefault(
            "hull_base", HullSeparation(rel.base, getattr(rel, "refits", None)))  # fmt: skip
        self.loose, self.needles = getattr(rel, "loose", frozenset()), Needles(result, res_tol)
        # of a corner: the largest of its vertices, and how far these may lie apart
        of = corners(result).of
        tol = np.array([res_tol.get(v, 0.0) for v in result.index.vertices], float)
        self.corner_tol = tol.copy()
        np.maximum.at(self.corner_tol, of, tol + POINT_MM * (of != np.arange(len(of))))
        self.out = {"non_adjacent_cleared": [], "adjacent_cleared": [], "open": [],
                    "budget_skipped": 0, "backstop_reached": False, "band_max_mm": 0.0,
                    "apart_below_margin": [],
                    "opened": [], "reference_contacts": [], "as_close": {},
                    "work": 0, "work_budget": HULL_WORK,
                    "together": 0, "together_work": 0, "needles": [], "seeds": {},
                    "bands": {}}  # fmt: skip

    def _own(self, i: int, j: int) -> tuple[dict, float, dict]:
        """What adjacent faces share, as ``HullSeparation.pair`` wants it; and ``hull_band``."""
        ids, edges = self.result.index, self.res_edges.get((i, j), [])
        # the result's own shared vertices: the base adjacency holds reference positions,
        # which the morph moved
        ends = self.hs.corners(i, j) if self.pair_vertices.get((i, j)) else {}
        tols = [self.res_tol.get(ids.edges[e], 0.0) for e in edges]
        tols += [float(self.corner_tol[v]) for v in ends]
        wedges = [float(self.hs.wedge(e, i, j).min()) for e in edges]
        info = {"eps_mm": 2.0 * max(tols[: len(edges)] or tols, default=0.0)}
        if edges:
            info["wedge_deg"] = min((math.degrees(w) for w in wedges if w == w), default=None)
        else:
            info["vertex_only"] = True
        # of the edges; of the vertices when nothing else is shared
        each = zip(tols, wedges or [math.nan] * len(tols), strict=False)
        band = float(max((tight_band(*x) for x in each), default=TIGHT_MM))
        own = {"edges": edges, "tols": tols, "vertices": list(ends.values()), "band": band,
               "near": self.near}  # fmt: skip
        return own, hull_band(info, self.p.clear_margin, self.near), info

    def together(self, kind: str, pairs, cancel) -> set:
        """Those of ``pairs`` that are clear when all are subdivided at once."""
        out = self.out
        own = {ij: self._own(*ij)[0] for ij in pairs} if kind == "adjacent" else None
        pairs, got = self.hs.told_apart(pairs, self.p.clear_margin, cancel, own)
        apart = [ij for ij, clear in zip(pairs, got.clear, strict=True) if clear]
        out["opened"] += [ij for ij, n in zip(pairs, got.opens * got.clear, strict=True) if n]
        if own is not None:
            out["band_max_mm"] = max([out["band_max_mm"], *(own[ij]["band"] for ij in apart)])
        out[f"{kind}_cleared"] += apart
        out["together"] += len(apart)
        out["together_work"] += int(got.work.sum())
        return set(apart)

    def _pair(self, i: int, j: int, cm: float, most: int, seconds: float, **kw):
        cap = max(min(most, HULL_WORK - self.out["work"]), 0)
        status, info = self.hs.pair(i, j, cm, work_cap=cap, time_cap_s=seconds, **kw)
        self.out["work"] += int(info.get("work", 0))
        return status, info

    def decide(self, kind: str, i: int, j: int, most: int, seconds: float) -> bool:
        """Examine a pair within ``most`` work units; ``False``: too few for it."""
        out, cm, n = self.out, self.p.clear_margin, (i, j)
        own, wide, binfo = ({"band": None, "near": 0.0}, None, {})
        if kind == "adjacent":
            own, wide, binfo = self._own(i, j)
        band, same, apart, close = own["band"], None, None, np.zeros((0, 4))
        status, info = self._pair(i, j, cm, most, seconds, **own)
        if status != CLEAR and kind == "adjacent":
            tips = self.needles.between(i, j, self.hs.corners(i, j), self.near)
            if tips:
                own["needles"], band = tips, max(band, *(x.band for x in tips))
                status, info = self._pair(i, j, cm, most, seconds, **own)
        if status != CLEAR:
            status, info, same = self._compared(i, j, info, own, most, seconds)
        if status != CLEAR:
            if info.get("why") == "work cap" and most < HULL_PAIR_WORK:
                return False
            at = info.get("meeting", {})
            gap = at.get("reference_gap_mm")
            hardly = gap is not None and gap < ROOM * cm  # farther apart there
            if hardly:
                close = np.reshape(at["uv"], (1, 4))
            if (hardly or kind == "non_adjacent") and (
                    not at.get("distance_mm", math.inf) < TOUCH_MM):  # fmt: skip
                # S4-A: two questions, do they meet and are they apart enough. Apart by less
                # than the margin is no pass, but no contact either
                apart, _, excused = self._untouched(i, j, own, seconds)
                if hardly and apart:
                    again = self._compared(i, j, info, own, most, seconds, ROOM)
                    if again[0] == CLEAR:
                        status, info, same = again
                    elif again[1].get("why") == "work cap" and most < HULL_PAIR_WORK:
                        return False
                if status != CLEAR and kind == "non_adjacent" and apart and not excused:
                    info["why"] = (f"apart by more than {TOUCH_MM:g} mm but by less than the "
                                   f"clear margin of {cm:g} mm")  # fmt: skip
                    out["apart_below_margin"].append(n)
        if status == CLEAR and same is not None and same.count and apart is None:
            apart, met, _ = self._untouched(i, j, own, seconds)
            if not apart:
                met.setdefault("meeting", {}).setdefault("uv", same.at[:1])
                close = np.vstack([np.reshape(met["meeting"]["uv"], (1, 4)), same.at])
                status, info = UNDECIDED, {**met, "why": AS_CLOSE, "reason": met.get("why")}
        if status == CLEAR:
            out["band_max_mm"] = max(out["band_max_mm"], band or 0.0)
            if info.get("opens"):
                out["opened"].append(n)
            if own.get("needles"):
                at = [x.report() for x in own["needles"]]
                out["needles"].append({"faces": [i + 1, j + 1], "at": at})
            if same is None or not same.count:
                out[f"{kind}_cleared"].append(n)
            else:
                out["reference_contacts"].append(self._contact(kind, i, j, same))
            return True
        out["bands"][n] = None
        if len(close):
            out["as_close"][n] = close
        if band is not None:
            with suppress(ValueError):  # then there are no seeds either
                out["bands"][n] = (self.hs.shared(i, j, cm, **own),
                                   max(band, wide, touching(binfo)), self._before(n, band)
                                   )  # fmt: skip
        if "seeds" in info:
            out["seeds"][n] = info.pop("seeds")
        out["open"].append({"faces": [i + 1, j + 1], "kind": kind, **binfo,
                            **{k: v for k, v in info.items() if k != "pairs_tested"}
                            })  # fmt: skip
        return True

    def _compared(self, i: int, j: int, info: dict, own: dict, most: int, seconds: float,
                  room: float = 1.0) -> tuple[str, dict, SameCells | None]:  # fmt: skip
        """A pair that was left open (``info``) once more, now without the cells that are as close
        on the reference (``room``: ``SameCells``). Not when two points were found that are
        farther apart there: ``info["meeting"]["reference_gap_mm"]`` says how far."""
        cm, same = self.p.clear_margin, self._same(i, j, own, self.p.clear_margin, room)
        if same is None:
            info["reference"] = "correspondence with the reference not established"
            return UNDECIDED, info, None
        status, gap = UNDECIDED, None
        if "meeting" in info:
            gap = same.gap(info["meeting"]["uv"])
        if gap is None or gap < room * cm:
            status, info = self._pair(i, j, cm, most, seconds, known=same, **own)
            gap = same.gap(info["meeting"]["uv"]) if "meeting" in info else None
        if "meeting" in info:
            info["meeting"]["reference_gap_mm"] = gap
        return status, info, same

    def _same(self, i: int, j: int, own: dict, cm: float, room: float,
              met: bool = False) -> SameCells | None:  # fmt: skip
        """The pair on the reference (``SameCells``); ``None``: which cells are the same ones is not
        established."""
        if {i, j} & self.loose:
            return None
        n = (i, j)
        return self.hb.same_cells(self.hs, i, j, cm, self.pair_edges.get(n, []),
                                  self.pair_vertices.get(n, []), own["band"], own["near"],
                                  self.edge_map, room, met)  # fmt: skip

    def _before(self, n: tuple[int, int], band: float) -> Boundary | None:
        """What the pair ``n`` shares on the reference."""
        with suppress(ValueError):
            return self.hb.boundary(self.pair_edges.get(n, []), self.pair_vertices.get(n, []),
                                    band, self.near)  # fmt: skip
        return None

    def _untouched(self, i: int, j: int, own: dict, seconds: float) -> tuple[bool, dict, bool]:
        """Whether two faces are shown to be ``TOUCH_MM`` apart, but where the reference's are found
        to touch; what the search says; and whether there are such places."""
        known = self._same(i, j, own, TOUCH_MM, ROOM, met=True)
        status, info = self._pair(i, j, TOUCH_MM, HULL_PAIR_WORK, seconds, known=known, **own)
        return status == CLEAR, info, known is not None and known.count > 0

    def _contact(self, kind: str, i: int, j: int, same: SameCells) -> dict:
        ids = self.base.index.faces
        return {"pair": [ids[i], ids[j]], "faces": [i + 1, j + 1], "adjacent": kind == "adjacent",
                "d_ref_mm": same.room * self.p.clear_margin, "cells": same.count, "at": same.at,
                "box_mm": [x.round(4).tolist() for x in same.box],
                "how": f"hull: {same.count} pairs of cells up to {REF_CELL_MM:g} mm are within "
                + ("the clear margin" if same.room == 1.0 else
                   f"{same.room:g} times the clear margin")
                + " on the reference as well, the rest is clear"
                + f"; here they are more than {TOUCH_MM:g} mm apart, but where they touch there"
                }  # fmt: skip


__all__ = ["box_pairs", "hull_stage", "judged_pair_edges"]
