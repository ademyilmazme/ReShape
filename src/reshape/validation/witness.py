"""Witness search on the face pairs the exact stages of S4 leave open (1.5).

``hullsep`` cannot separate a pair whose faces truly come closer than ``clear_margin`` (or
cross) away from their shared boundary, and stops at its work cap. This module looks for the
evidence on the result itself, from the open patch pairs' (u, v) centres: alternating exact
projections (``SIGeometry.foot``: the kernel's point-to-face distance, respecting the trimmed
face, and none farther than the foot next to the seed) from a point of face i to face j and back
converge to a closest pair of points of the two trimmed faces near the seed (to an intersection
point where they cross). They creep where the faces cross at a small angle: by 0.2 % of the way at 2
degrees. So a crossing is looked for from the seeds by Newton's method too, and proved
(``meeting.crossing_near``).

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
(within ``sharedband.hull_band``, or as far as a thin wedge is thinner than ``touch``:
``sharedband.touching``) two faces are near each other by construction: there only a proved
crossing is a witness, and a numerical one is a near-contact.

**The reference's own.** A contact is no witness when the two material points are within the clear
margin of each other on the reference, or when the faces cross there beside them (``inherited``).
Its pair stays open, and the reason says so. Within the margin the reference is not clear at that
place either: whether the faces have been pushed through each other since by more than the margin is
asked in ``passed``. And two faces that cross do so at other material points after they have slid
along each other (ABC 420: by 0.002 mm): a proved crossing is looked for on the reference within
``SLIDE_MM`` (farther away where they cross at a small angle).

**One face.** Where the test of a face stopped at two of its parts (``facesep``), a crossing of the
face with itself is looked for and proved in the same way (``face_crossing``).

Nothing here clears a pair. Work: at most ``MAX_FEET`` distance queries per check.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.errors import KernelError
from ..kernel.bezier import FacePatches
from ..kernel.curvehull import EdgeLine, edge_polyline
from .meeting import crossing_at, crossing_near, value
from .trimdomain import domain_state

MAX_SEEDS = 6  # seeds per pair
ITERS = 25  # alternating projections per seed
MAX_FEET = 3000  # distance queries per check
SAG_MM = 1e-4  # polyline sag of the edges used for the boundary distances
SLIDE_MM = 0.1  # twice what a surface may be off: a crossing may have moved so far on the faces
FAR_MM = 1.0  # ... at most, where they cross at a small angle; and so far from a seed
NEAR = ("certified near-contact: points inside both faces, beyond the band of their shared "
        "boundary, closer than the clear margin (not clear; no crossing found)")  # fmt: skip
CLOSE_THERE = "; on the reference the two places are within the clear margin of each other as well"
CROSS_THERE = "; on the reference they cross as well, beside these places"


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


class Edges:
    """Edge polylines of the result (cached) and per-face edge lists."""

    def __init__(self, handle, tol: dict) -> None:
        self.h, self.tol = handle, tol
        self._poly: dict[int, EdgeLine | None] = {}
        self.face_edges: dict[int, list[int]] = {}
        for e, fs in enumerate(handle.index.edge_faces):
            for f in set(fs):
                self.face_edges.setdefault(f, []).append(e)

    def poly(self, e: int) -> EdgeLine | None:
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
            line = self.poly(e)
            if line is None or (polyline_distance([line.points], x)
                                <= self.tol.get(ids[e], 0.0) + line.sag):  # fmt: skip
                return e
        return None


def reference_gap(geo, ref_geo, i: int, x, j: int, y, refits=None,
                  at=(None, None)) -> float | None:  # fmt: skip
    """Distance on the reference between the material points that a contact of the result joins:
    ``x`` on face ``i`` and ``y`` on face ``j``. On a free face they have the same parameters (the
    morph keeps its parametrisation); on one that stays analytic (``refits``) the same local
    coordinates of the primitive, which are not the parameters of the reference's B-spline copy
    (report 39: a contact of the reference with a drill tip was reported as a crossing).
    ``at``: the parameters of the two points, where they are known.
    ``None`` when a point is not interior or cannot be evaluated. A contact is inherited only when
    these points touched already (S4-A): the same two faces may touch in one place of the
    reference and be driven through each other in another."""
    if ref_geo is None:
        return None

    def was(k: int, p, uv) -> np.ndarray | None:
        if refits and k in refits:
            return refits[k].before(np.reshape(p, (1, 3)))[0]
        if uv is None and (foot := geo.foot(k, p)) is not None:
            uv = foot.uv
        return None if uv is None else ref_geo.value(k, *uv)

    try:
        a, b = was(i, x, at[0]), was(j, y, at[1])
    except KernelError:
        return None
    return None if a is None or b is None else float(np.linalg.norm(a - b))


def _reach(angle: float, cm: float) -> float:
    """How far from two material points the reference may have a crossing at ``angle`` degrees that
    is the same one."""
    return min(max(SLIDE_MM, 2.0 * cm / math.sin(math.radians(max(angle, 1e-6)))), FAR_MM)


def _crossed(ref_geo, patches, bound, i: int, x, j: int, y, at, refits, angle: float,
             reach: float) -> dict | None:  # fmt: skip
    """The crossing of the faces ``i`` and ``j`` on the reference within ``reach`` of the material
    points ``x`` and ``y`` (parameters ``at``) at which they cross on the result, at ``angle``
    degrees: in both trimmed faces, and beyond the band of what they share there (``bound``).
    ``patches``: of the reference."""
    if ref_geo is None or patches is None:
        return None
    try:
        faces, there = [patches(k) for k in (i, j)], []
        for k, p, uv in ((i, x, at[0]), (j, y, at[1])):
            if refits and k in refits:
                foot = ref_geo.foot(k, refits[k].before(np.reshape(p, (1, 3)))[0])
                uv = None if foot is None else foot.uv
            there.append(uv)
        if None in faces or None in there:
            return None
        got = crossing_near(faces[0], there[0], faces[1], there[1], reach, angle)
    except (KernelError, ValueError):
        return None
    if got is None or (bound is not None and not bound.outside(got["points"]).min() > bound.sag):
        return None
    for fp, (k, uv) in zip(faces, got["at"], strict=True):
        if not domain_state(np.repeat(uv, 2)[None], fp.perr[k][None], fp)[0][0]:
            return None
    return got


def _cross(faces, at) -> tuple[dict, list[np.ndarray]] | None:
    """A proved crossing of two ``faces`` (``FacePatches``) near the parameters ``at`` (of the one
    and of the other, four numbers), inside the outlines of both, and its own parameters in them."""
    if None in faces:
        return None
    try:
        got = crossing_near(faces[0], at[:2], faces[1], at[2:], FAR_MM)
    except (KernelError, ValueError):
        return None
    own = []
    for fp, (n, uv) in zip(faces, got["at"] if got else (), strict=got is not None):
        spot = np.repeat(uv, 2)[None]
        if not domain_state(spot, fp.perr[n][None], fp)[1][0]:
            return None
        own.append(fp.native(spot)[0, ::2])
    return None if got is None else (got, own)


def face_crossing(edges: Edges, k: int, at, fp: FacePatches | None, base: FacePatches | None,
                  cm: float) -> tuple[bool, dict] | None:  # fmt: skip
    """Proof that face ``k`` crosses itself near its parameters ``at`` (two places, four numbers),
    inside its outline and clear of its edges, and whether that is the reference's own (``base``:
    the face's patches there, with the same parameters; ``None``: there is none)."""
    if (found := _cross((fp, fp), at)) is None:
        return None
    got, there = found
    x, angle, own = got["points"].mean(0), got["normals_deg"], ""
    if edges.beside(k, x) is not None:
        return None
    if base is not None:
        try:
            ends = [value(base, uv) for uv in there]
            if any(p is None for p in ends):
                return None
            if np.linalg.norm(ends[0] - ends[1]) < cm:
                own = CLOSE_THERE
            elif crossing_near(base, there[0], base, there[1], _reach(angle, cm), angle):
                own = CROSS_THERE
        except (KernelError, ValueError):
            return None
    d = float(np.linalg.norm(np.diff(got["points"], axis=0)))
    return bool(own), {
        "face": k + 1, "how": "the face crosses itself: two places of it, far apart in its "
        f"parameters, have a common point inside its outline{own}", "witness": x.tolist(),
        "margin": d, "distance_mm": d, "evidence": "proved crossing (Krawczyk)",
        "crossing": {c: got[c] for c in ("point", "box", "normals_deg")}}  # fmt: skip


def _proof(patches, i: int, j: int, at) -> dict | None:
    """``meeting.crossing_at`` at the parameters ``at`` of a witness (``patches``: face index ->
    ``FacePatches``)."""
    if patches is None:
        return None
    try:
        fa, fb = patches(i), patches(j)
        return None if fa is None or fb is None else crossing_at(fa, at[0], fb, at[1])
    except (KernelError, ValueError):
        return None


def pair_witnesses(result, geo, pairs, seeds: dict, bands: dict, p, res_tol, cancel,
                   ref_geo=None, patches=None, loose=frozenset(), refits=None,
                   ref_patches=None) -> dict:  # fmt: skip
    """Search open pairs ``(i, j)`` from their ``seeds`` and what adjacent ones share (``bands``:
    ``hullstage.hull_stage``); returns ``{"witnesses", "near",
    "searched", "feet", "inherited"}`` (``near``: certified near-contacts by pair;
    ``inherited``: contacts that the reference has as well (module doc); ``at_edges``: a
    common point within the tolerance of one of the faces' own edges, where the model leaves it
    open whether the point belongs to the face: neither a witness nor clear). ``loose``: faces
    whose points are not known on the reference: a contact of theirs is neither a witness nor
    inherited, it leaves the pair open. ``refits``: faces that stay analytic. ``patches``,
    ``ref_patches``: face index -> ``FacePatches``, of the result and of the reference."""
    out: dict = {"witnesses": [], "near": {}, "searched": 0, "feet": 0, "skipped": 0,
                 "inherited": [], "at_edges": {}}  # fmt: skip
    if geo is None:
        return out
    edges = Edges(result, res_tol)
    for i, j in pairs:
        cancel()
        sd = seeds.get((i, j))
        if sd is None or not len(sd) or out["feet"] >= MAX_FEET:
            out["skipped"] += 1
            continue
        out["searched"] += 1
        bound, wide, before = bands.get((i, j)) or (None, None, None)
        res = _search(geo, edges, i, j, sd[:MAX_SEEDS], bound, p, out)
        if (res is None or res[0] > p.touch) and patches is not None:
            res = _shallow(edges, patches, i, j, sd[:MAX_SEEDS], bound) or res
        if res is None:
            continue
        dist, x, y, at, rb = res
        rec = {"pair": [i + 1, j + 1], "distance_mm": dist, "points": [x.tolist(), y.tolist()],
               "boundary_distance_mm": rb,
               "band_mm": None if bound is None else bound.band}  # fmt: skip
        if dist <= p.touch and {i, j} & loose:
            out["near"][(i, j)] = {**rec, "how": "the faces meet; whether they do so on the "
                                   "reference is not known (correspondence not established)"}
            continue
        proof = _proof(patches, i, j, at) if dist <= p.touch else None
        if dist <= p.touch and (proof or rb is None or rb > wide):
            how = (
                "faces meet inside both faces, beyond the band of their shared boundary "
                "(alternating exact projections, both feet interior)"
            )
            was, own = reference_gap(geo, ref_geo, i, x, j, y, refits, at), ""
            if was is not None and was < p.clear_margin:
                own = CLOSE_THERE
            elif proof and _crossed(ref_geo, ref_patches, before, i, x, j, y, at, refits,
                                    angle := proof["normals_deg"], _reach(angle, p.clear_margin)):
                own = CROSS_THERE
            out["inherited" if own else "witnesses"].append({
                              **rec, "how": how + own, "witness": (0.5 * (x + y)).tolist(),
                              "margin": dist, "reference_gap_mm": was,
                              "evidence": "proved crossing (Krawczyk)" if proof else "numerical",
                              **({"crossing": proof} if proof else {})})  # fmt: skip
        else:
            out["near"][(i, j)] = {**rec, "how": NEAR}
    return out


def _shallow(edges: Edges, patches, i: int, j: int, seeds, bound):
    """A proved crossing near one of the ``seeds``, as ``_search`` gives it."""
    faces = [patches(k) for k in (i, j)]
    for s in np.asarray(seeds, float):
        if (found := _cross(faces, s)) is None:
            continue
        both = found[0]["points"]
        if bound is not None and not bound.outside(both).min() > bound.sag:
            continue
        if edges.beside(i, both[0]) is None and edges.beside(j, both[1]) is None:
            rb = None if bound is None else float(bound.distance(both).min())
            return float(np.linalg.norm(both[0] - both[1])), *both, tuple(found[1]), rb
    return None


def _search(geo, edges, i, j, seeds, bound, p, out):
    """Best verified pair of points over the seeds (``None``: none verified below the clear
    margin): their distance, they themselves, their parameters, and how far they are from what the
    faces share."""
    best = None
    for s in np.asarray(seeds, float):
        if out["feet"] >= MAX_FEET:
            break
        try:
            x = geo.evaluate(i, s[None, :2])[0][0]
        except KernelError:
            continue
        a, b = tuple(s[:2]), tuple(s[2:])  # the parameters of the last feet
        fx = fy = None
        for _ in range(ITERS):
            fy = geo.foot(j, x, b)
            out["feet"] += 1
            if fy is None:
                break
            b = fy.uv or b
            fx = geo.foot(i, fy.point, a)
            out["feet"] += 1
            if fx is None:
                break
            step, a, x = float(np.linalg.norm(fx.point - x)), fx.uv or a, fx.point
            if step <= 1e-12 or fy.dist <= 1e-12:
                break
        if fy is None or fx is None:
            continue
        fy = geo.foot(j, x, b)  # the final pair: x on face i (a foot), y its foot on face j
        out["feet"] += 1
        if fy is None or fx.uv is None or fy.uv is None:
            continue
        y, uv = fy.point, (fx.uv, fy.uv)
        dist = float(np.linalg.norm(x - y))
        if not dist < p.clear_margin:
            continue
        rb = None
        if bound is not None:
            both = np.stack([x, y])
            rb = float(bound.distance(both).min())
            if not bound.outside(both).min() > bound.sag:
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
            best = (dist, x, y, uv, rb)
            if dist <= p.touch:
                break
    return best


__all__ = ["Edges", "face_crossing", "pair_witnesses", "reference_gap"]
