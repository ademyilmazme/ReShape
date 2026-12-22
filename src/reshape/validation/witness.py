"""Witness search on the face pairs the exact stages of S4 leave open (1.5).

``hullsep`` cannot separate a pair whose faces truly come closer than ``clear_margin`` (or
cross) away from their shared boundary, and stops at its work cap. This module looks for the
evidence on the result itself, from the open patch pairs' (u, v) centres: alternating exact
projections (``SIGeometry.foot``: the kernel's point-to-face distance, respecting the trimmed
face) from a point of face i to face j and back converge to a closest pair of points of the two
trimmed faces near the seed (to an intersection point where they cross).

A pair of points ``x`` on face i and ``y`` on face j is **verified** when both feet are
*inside* their faces (not on an edge), each lies farther from its face's own edges than their
tolerance plus the polyline sag, and, for adjacent faces, both lie beyond the band of the shared
boundary (``hull_stage``'s: what the edges' tolerances leave undefined, plus its sag). Then:

- ``|x - y| <= touch``: a **witness** (the frozen rule's: two far points of the shape coincide):
  the verdict is ``intersecting``;
- ``touch < |x - y| < clear_margin``: a **certified near-contact**: the pair cannot be
  ``clear`` (it stays ``inconclusive``, with the points as evidence; the fallback is not asked).

A witness is a computed one: its two points are within ``touch`` of each other. Where the two
surfaces cross there, that is proved as well (``meeting.proved_crossing``), and the record says
which it is (``evidence``); a tangential contact stays numerical. Close beside a shared boundary
(within ``sharedband.hull_band``) two faces are near each other by construction: there only a
proved crossing is a witness, and a numerical one is a near-contact.

Nothing here clears a pair. Work: at most ``MAX_FEET`` distance queries per check.
"""

from __future__ import annotations

import numpy as np

from ..core.errors import KernelError
from ..kernel.bezier import shared_vertex_points
from ..kernel.curvehull import edge_polyline
from .meeting import crossing_at

MAX_SEEDS = 6  # seeds per pair
ITERS = 25  # alternating projections per seed
MAX_FEET = 3000  # distance queries per check
SAG_MM = 1e-4  # polyline sag of the edges used for the boundary distances


def polyline_distance(polys: list[np.ndarray], x: np.ndarray) -> float:
    """Distance from ``x`` to the union of the polylines (their segments, not only their
    vertices: a sag-bounded polyline of a gently curved edge has vertices tenths of a
    millimetre apart, so a point on the edge can be far from every vertex)."""
    best = float("inf")
    for p in polys:
        p = np.asarray(p, float).reshape(-1, 3)
        if len(p) == 1:
            best = min(best, float(np.linalg.norm(p[0] - x)))
            continue
        a, ab = p[:-1], np.diff(p, axis=0)
        ll = np.einsum("ij,ij->i", ab, ab)
        t = np.clip(np.einsum("ij,ij->i", x - a, ab) / np.where(ll > 0.0, ll, 1.0), 0.0, 1.0)
        best = min(best, float(np.linalg.norm(a + t[:, None] * ab - x, axis=1).min()))
    return best


class _Edges:
    """Edge polylines of the result (cached) and per-face edge lists."""

    def __init__(self, handle, tol: dict) -> None:
        self.h, self.tol = handle, tol
        self._poly: dict[int, np.ndarray | None] = {}
        self.face_edges: dict[int, list[int]] = {}
        for e, fs in enumerate(handle.index.edge_faces):
            for f in set(fs):
                self.face_edges.setdefault(f, []).append(e)

    def poly(self, e: int) -> np.ndarray | None:
        if e not in self._poly:
            try:
                self._poly[e] = edge_polyline(self.h, e, SAG_MM)
            except ValueError:  # no Bezier form: nothing is known to be clear of it
                self._poly[e] = None
        return self._poly[e]

    def beside(self, k: int, x: np.ndarray) -> int | None:
        """The first edge of face ``k`` within whose tolerance (+ sag) ``x`` lies (``None``: it is
        clear of all of them)."""
        ids = self.h.index.edges
        for e in self.face_edges.get(k, []):
            if self.h.index.flags[(e, k)].degenerate:
                continue
            poly = self.poly(e)
            if poly is None or (polyline_distance([poly], x)
                                <= self.tol.get(ids[e], 0.0) + SAG_MM):  # fmt: skip
                return e
        return None


def reference_gap(geo, ref_geo, i: int, x, j: int, y) -> float | None:
    """Distance on the reference between the material points that a contact of the result joins:
    ``x`` on face ``i`` and ``y`` on face ``j``, taken at the same parameters (the morph keeps
    every face's parametrisation). ``None`` when a point is not interior or cannot be
    evaluated. A contact is inherited only when these points touched already (S4-A): the same
    two faces may touch in one place of the reference and be driven through each other in
    another."""
    if ref_geo is None:
        return None
    try:
        a, b = geo.foot_uv(i, x), geo.foot_uv(j, y)
        if a is None or b is None:
            return None
        return float(np.linalg.norm(ref_geo.value(i, *a) - ref_geo.value(j, *b)))
    except KernelError:
        return None


def _proof(patches, geo, i: int, x, j: int, y) -> dict | None:
    """``meeting.crossing_at`` at a witness (``patches``: face index -> ``FacePatches``)."""
    if patches is None:
        return None
    try:
        a, b, fa, fb = geo.foot_uv(i, x), geo.foot_uv(j, y), patches(i), patches(j)
        return None if None in (a, b, fa, fb) else crossing_at(fa, a, fb, b)
    except (KernelError, ValueError):
        return None


def pair_witnesses(result, geo, pairs, seeds: dict, bands: dict, adj, p, res_tol, cancel,
                   ref_geo=None, patches=None, loose=frozenset()) -> dict:  # fmt: skip
    """Search open pairs ``(i, j)`` from their ``seeds``; returns ``{"witnesses", "near",
    "searched", "feet", "inherited"}`` (``near``: certified near-contacts by pair;
    ``inherited``: contacts whose material points touch on the reference as well; ``at_edges``: a
    common point within the tolerance of one of the faces' own edges, where the model leaves it
    open whether the point belongs to the face: neither a witness nor clear). ``loose``: faces
    whose points are not known on the reference: a contact of theirs is neither a witness nor
    inherited, it leaves the pair open."""
    out: dict = {"witnesses": [], "near": {}, "searched": 0, "feet": 0, "skipped": 0,
                 "inherited": [], "at_edges": {}}  # fmt: skip
    if geo is None:
        return out
    edges = _Edges(result, res_tol)
    pair_edges = adj[0]
    for i, j in pairs:
        cancel()
        sd = seeds.get((i, j))
        if sd is None or not len(sd) or out["feet"] >= MAX_FEET:
            out["skipped"] += 1
            continue
        out["searched"] += 1
        band, wide = bands.get((i, j)) or (None, None)
        bound = None
        if band is not None:
            pts = [q for q in map(edges.poly, pair_edges.get((i, j), [])) if q is not None]
            pts += [np.asarray(v, float).reshape(1, 3) for v in shared_vertex_points(result, i, j)]
            bound = pts or None
        res = _search(geo, edges, i, j, sd[:MAX_SEEDS], bound, band, p, out)
        if res is None:
            continue
        dist, x, y, rb = res
        rec = {"pair": [i + 1, j + 1], "distance_mm": dist, "points": [x.tolist(), y.tolist()],
               "boundary_distance_mm": rb, "band_mm": band}  # fmt: skip
        if dist <= p.touch and {i, j} & loose:
            out["near"][(i, j)] = {**rec, "how": "the faces meet; whether they do so on the "
                                   "reference is not known (correspondence not established)"}
            continue
        proof = _proof(patches, geo, i, x, j, y) if dist <= p.touch else None
        if dist <= p.touch and (proof or rb is None or rb > wide):
            how = (
                "faces meet inside both faces, beyond the band of their shared boundary "
                "(alternating exact projections, both feet interior)"
            )
            was = reference_gap(geo, ref_geo, i, x, j, y)
            kind = "inherited" if was is not None and was < p.clear_margin else "witnesses"
            out[kind].append({**rec, "how": how, "witness": (0.5 * (x + y)).tolist(),
                              "margin": dist, "reference_gap_mm": was,
                              "evidence": "proved crossing (Krawczyk)" if proof else "numerical",
                              **({"crossing": proof} if proof else {})})  # fmt: skip
        else:
            out["near"][(i, j)] = rec
    return out


def _search(geo, edges, i, j, seeds, bound, band, p, out):
    """Best verified pair of points over the seeds (``None``: none verified below the clear
    margin)."""
    best = None
    for s in np.asarray(seeds, float):
        if out["feet"] >= MAX_FEET:
            break
        try:
            x = geo.evaluate(i, s[None, :2])[0][0]
        except KernelError:
            continue
        y = fx = fy = None
        for _ in range(ITERS):
            fy = geo.foot(j, x)
            out["feet"] += 1
            if fy is None:
                break
            y = fy[1]
            fx = geo.foot(i, y)
            out["feet"] += 1
            if fx is None:
                break
            step = float(np.linalg.norm(fx[1] - x))
            x = fx[1]
            if step <= 1e-12 or fy[0] <= 1e-12:
                break
        if fy is None or fx is None or y is None:
            continue
        fy = geo.foot(j, x)  # the final pair: x on face i (a foot), y its foot on face j
        out["feet"] += 1
        if fy is None:
            continue
        y = fy[1]
        dist = float(np.linalg.norm(x - y))
        if not dist < p.clear_margin or not (fx[2] and fy[2]):
            continue
        rb = None
        if bound is not None:
            rb = min(polyline_distance(bound, x), polyline_distance(bound, y))
            if not rb > band + SAG_MM:
                continue
        at = [(k, e) for k, e in ((i, edges.beside(i, x)), (j, edges.beside(j, y)))
              if e is not None]  # fmt: skip
        if at:
            if dist <= p.touch and (i, j) not in out["at_edges"]:
                k, e = at[0]
                out["at_edges"][(i, j)] = {
                    "pair": [i + 1, j + 1], "distance_mm": dist, "witness": x.tolist(),
                    "face": k + 1, "edge": e + 1,
                    "edge_tolerance_mm": float(edges.tol.get(edges.h.index.edges[e], 0.0)),
                    "boundary_distance_mm": rb}  # fmt: skip
            continue
        if best is None or dist < best[0]:
            best = (dist, x, y, rb)
            if dist <= p.touch:
                break
    return best


__all__ = ["pair_witnesses", "reference_gap"]
