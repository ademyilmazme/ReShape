"""Regions that are no faces of the part are sorted out (report 39: what the misfits tell the
segmentation).

The segmentation accepts a surface within the fit tolerance, so a strip of a plane and the end of
the fillet beside it become one cylinder that misses both by 0.012 mm (ABC 2238), and one surface
of revolution becomes 29 tori and cones (ABC 2562). Neither can be assembled: the first has no
common edge with its true neighbours, and where two of the 29 meet is an accident. On a mesh exact
enough to tell (``misfit``) such regions stand out, and ``sort_out`` changes these alone:

1. a triangle that lies on the sound surface next to it, as exactly as that surface's own
   triangles, goes to it (``_give``): the neighbour explains it better by orders of magnitude;
   so does a stray, a triangle that its own surface misses, of whatever kind the two are
   (``_strays``, report 44: nine triangles of a blade's skin at the mouth of a film hole made its
   rim a hook, 0.03 mm off the hole);
2. what is left falls into **pieces**, connected without a sharp edge. A piece that one analytic
   type holds at the accuracy of the sound surfaces is a face of the part (the strip above is a
   plane again);
3. a piece of several unsound regions is fitted as one freeform surface, or as a closed tube, and
   replaces them all, with the regions of a few vertices beside it: two facets of a tube are
   exactly a plane (``Misfit.told``);
4. everything else keeps the surface it had, which still holds its triangles within the tolerance.

No triangle loses a surface by it. Sound regions only grow, but for their strays, and a mesh whose
noise is not well below the tolerance is left alone.

On every mesh a wall that was taken for a curved face together with the strips beside it is a wall
again (``bands``). On a large one a strip without a width goes to the surface beside it, and so do
single triangles that are left over (``narrow``).

On every mesh a freeform region gets a new surface when its border jumps from one end of an open
one to the other (``torn``): a strip round a tube, but for two triangles, has an open surface; the
two lie on it as well, and with them the region is a tube that no face on that surface can bound
(Fusion 133389).

On every mesh a region is one piece, connected across its edges (``one_piece``): triangles that meet
the rest of their region in a vertex only are a face of their own on the same surface (or, when
that cannot be built, go to the faces beside them: ``repair.dissolve``). On a blade 0.4 mm thick at
its edge two such pairs of triangles made the wires of the largest region unusable, and three
good surfaces were given up for them.

On every mesh a freeform region that one plane holds within a tenth of the tolerance gets that plane
(``_flat``; report 41, 6.1: no surface moves by more). A flat side of a blade's shank, 98 mm^2, and
the first row of the rounding beside it had become one extruded surface of 41 by 4 poles, 0.001 mm
off the plane.

On a fine mesh of exact points the freeform surfaces of the final regions are then fitted once more
where they leave their facets (``closer``)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import fits as F
from .bands import ends_given
from .closer import closer
from .exactsplit import LARGE_MESH
from .gaps import WALL
from .meshctx import MeshCtx
from .meshgraph import members
from .misfit import OUTLIER, PARAMETERS, SOUND_MM, Misfit, misfit
from .narrow import without_crumbs, without_width

BSPLINE = "bspline"
NOISE_SHARE = 0.5  # of the tolerance: the accuracy of sound surfaces has to be below it
NEAR_MM = 1e-4  # a vertex this close to a sound surface is on it, however exact its own ones
ALIKE = 1.1  # surfaces whose facets are off by at most this many times the least are as close
JOINS = 12  # pieces fitted as one freeform surface, the largest first
ENOUGH = 2000  # vertices of a region tell how far they are off its surface as a rule
FLAT = 0.1  # of the tolerance: how far a plane may be from the vertices of a freeform region
ONE_WAY = 0.98  # the mean normal of triangles that all face about the same way is this long
LEAP = 2.5  # the image of a border edge's parameters is at most this many times as long as the edge


class _Mesh:
    def __init__(self, table: Any, sharp: np.ndarray, cap: float | None) -> None:
        self.V, self.T, self.cap = table.vertices, table.triangles, cap
        self.ctx = MeshCtx(table, cap)
        self.pairs = table.tri  # triangle pairs that share an edge
        self.open = ~sharp
        self.smooth = table.tri[self.open]  # ... without a crease

    def on(self, fit: tuple[str, dict], tris: np.ndarray, near: float) -> np.ndarray:
        """Per triangle: its largest vertex distance from the surface where it lies on it as an
        inscribed facet, else ``inf``."""
        d = np.abs(F.residuals(*fit, self.V[self.T[tris]].reshape(-1, 3))).reshape(-1, 3)
        d = d.max(axis=1)
        ok = d <= near
        if ok.any():
            ok[ok] = F.facet_ok(*fit, self.V, self.T[tris[ok]], max(near, SOUND_MM), exact=True,
                                cap=self.cap)  # fmt: skip
        return np.where(ok, d, np.inf)

    def pieces(self, mask: np.ndarray, across: np.ndarray) -> list[np.ndarray]:
        """The parts of the triangles ``mask`` that are connected by the pairs ``across``, the
        largest first."""
        tris = np.flatnonzero(mask)
        at = np.full(len(self.T), -1)
        at[tris] = np.arange(len(tris))
        e = at[across[mask[across].all(axis=1)]]
        g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(tris), len(tris)))
        lab = connected_components(g, directed=False)[1]
        out = [tris[lab == k] for k in range(int(lab.max(initial=-1)) + 1)]
        return sorted(out, key=lambda p: (-len(p), int(p[0])))

    def exact(self, tris: np.ndarray, near: float) -> tuple[str, dict] | None:
        """The analytic surface the triangles lie on as inscribed facets: of several (a strip
        between two circles is on a sphere, a cylinder and a cone) the one its facets are closest
        to, the simplest of those that are about as close."""
        _, P, FN, TC, VN = self.ctx.region_data(tris)
        found = []
        for kind in F.TYPE_ORDER:
            if len(P) <= PARAMETERS[kind] or kind == "torus":  # (a torus: three circles hold one)
                continue
            f = F.fit_type(kind, P, FN, TC, VN)
            if (f is not None and f.max_resid <= near
                    and np.isfinite(self.on((kind, f.params), tris, near)).all()):  # fmt: skip
                far = float(F.facet_distance(kind, f.params, self.V, self.T[tris]).max())
                found.append((far, kind, f.params))
        if not found:
            return None
        least = min(f[0] for f in found)
        return next((k, g) for far, k, g in found if far <= max(ALIKE * least, near))


def _give(mesh: _Mesh, labels: np.ndarray, fits: dict, m: Misfit) -> tuple[np.ndarray, int]:
    """``labels`` after step 1, and the number of triangles that changed."""
    labels = labels.copy()
    e = np.concatenate([mesh.smooth, mesh.smooth[:, ::-1]])
    known: dict[int, dict[int, float]] = {}  # per surface: the triangles judged already
    n = 0
    while True:
        good = np.isin(labels, [r for r in fits if m.sound(r)])
        front = e[~good[e[:, 0]] & good[e[:, 1]]]
        best: dict[int, tuple[float, int]] = {}
        to = labels[front[:, 1]]
        for q in np.unique(to).tolist():
            seen = known.setdefault(q, {})
            tris = np.unique(front[to == q, 0])
            new = np.array([t for t in tris.tolist() if t not in seen], np.int64)
            if len(new):
                d = mesh.on(fits[q], new, max(OUTLIER * m.sigma[q], NEAR_MM))
                seen.update(zip(new.tolist(), d.tolist(), strict=True))
            for t in tris.tolist():
                if np.isfinite(seen[t]):
                    best[t] = min(best.get(t, (np.inf, -1)), (seen[t], q))
        if not best:
            return labels, n
        for t, (_d, q) in best.items():
            labels[t] = q
        n += len(best)


def _strays(mesh: _Mesh, labels: np.ndarray, fits: dict, m: Misfit, tau: float
            ) -> tuple[np.ndarray, int]:  # fmt: skip
    """``labels`` with every stray at the surface next to it, and how many there were: its own
    misses it by ``OUTLIER`` times what its vertices are off as a rule, and by as many times what
    the other one does, which is a freeform one (they only approximate) or sound."""
    labels, V, T = labels.copy(), mesh.V, mesh.T
    e = np.concatenate([mesh.smooth, mesh.smooth[:, ::-1]])
    own, n, usual = np.full(len(T), np.nan), 0, {}
    for r, tris in members(labels).items():
        if r in fits:
            v = np.unique(T[tris])
            d = np.abs(F.residuals(*fits[r], V[v[:: -(-len(v) // ENOUGH)]]))
            usual[r] = max(1.4826 * float(np.median(d)), m.noise)  # (a standard deviation)
    to = {r for r, x in usual.items() if x <= m.accuracy or fits[r][0] == BSPLINE}
    while True:
        front = e[labels[e[:, 0]] != labels[e[:, 1]]]
        new = np.unique(front[:, 0])
        new = new[np.isnan(own[new])]  # (one that has moved keeps its number, and stays)
        for r, at in members(labels[new]).items():
            d = 0.0
            if r in fits:
                d = np.abs(F.residuals(*fits[r], V[T[new[at]]].reshape(-1, 3)))
                d = d.reshape(-1, 3).max(axis=1)
                d[d <= max(OUTLIER * usual[r], SOUND_MM)] = 0.0
            own[new[at]] = d
        front = front[own[front[:, 0]] > 0.0]
        best: dict[int, tuple[float, int]] = {}
        for q, at in members(labels[front[:, 1]]).items():
            if q in to:
                tris = np.unique(front[at, 0])
                d = mesh.on(fits[q], tris, tau / OUTLIER)
                for k in np.flatnonzero(OUTLIER * d <= own[tris]).tolist():
                    t = int(tris[k])
                    best[t] = min(best.get(t, (np.inf, -1)), (float(d[k]), q))
        if not best:
            return labels, n
        for t, (_d, q) in best.items():
            labels[t], own[t] = q, 0.0
        n += len(best)


def torn(V: np.ndarray, T: np.ndarray, g: dict) -> bool:
    """Do the border edges of the triangles ``T`` leave the open freeform surface ``g`` at one end
    to come back at the other? The straight line between the parameters of an edge's ends is then
    as long as the whole way round. (A surface that is closed, or split between two regions, is
    made for a region that goes round it.)"""
    surface = g["surface"]
    if surface.closed or "split" in g:
        return False
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    _, first, n = np.unique(np.sort(e, axis=1), axis=0, return_index=True, return_counts=True)
    a, b = e[first[n == 1]].T
    if not len(a):
        return False
    at, back = np.unique(np.r_[a, b], return_inverse=True)
    uv = surface.closest(V[at])[0][back]
    ua, ub = uv[: len(a)], uv[len(a) :]
    t = np.linspace(0.0, 1.0, 17)[:, None, None]
    way = ((1.0 - t) * ua + t * ub).reshape(-1, 2)
    X = surface.evaluate(way[:, 0], way[:, 1]).reshape(len(t), -1, 3)
    far = np.linalg.norm(np.diff(X, axis=0), axis=2).sum(axis=0)
    return bool((far > LEAP * np.linalg.norm(V[a] - V[b], axis=1)).any())


def one_piece(mesh: _Mesh, labels: np.ndarray, fits: dict
              ) -> tuple[np.ndarray, dict[int, tuple[str, dict]]]:  # fmt: skip
    """``labels`` and ``fits`` with every region connected across edges: the largest piece keeps
    the region, every other one is a region of its own on the same surface."""
    labels, tris_of = labels.copy(), members(labels)
    fits = {r: f for r, f in fits.items() if r in tris_of}
    nxt = max(tris_of) + 1
    a, b = mesh.pairs[labels[mesh.pairs[:, 0]] == labels[mesh.pairs[:, 1]]].T
    g = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(labels), len(labels)))
    piece = connected_components(g, directed=False)[1]
    for r, tris in tris_of.items():
        of = fits.get(r)
        if of is not None and "split" in of[1]:
            continue  # half of a wrapped surface: the other half refers to it
        parts = members(piece[tris]).values() if (piece[tris] != piece[tris[0]]).any() else ()
        for at in sorted(parts, key=lambda p: (-len(p), int(p[0])))[1:]:
            labels[tris[at]] = nxt
            if of is not None:
                fits[nxt] = of
            nxt += 1
    return labels, fits


def _flat(mesh: _Mesh, tris_of: dict[int, np.ndarray], fits: dict[int, tuple[str, dict]],
          tau_mm: float) -> list[int]:  # fmt: skip
    """The freeform regions that one plane holds (the module notes): ``fits`` gets it. The plane is
    that of the area, not of the vertices, most of which are in the rounding beside a flat side."""
    ctx, done = mesh.ctx, []
    for r in sorted(r for r, (kind, g) in fits.items() if kind == BSPLINE and "split" not in g):
        tris = tris_of[r]
        area = ctx.area[tris]
        if np.linalg.norm(area @ ctx.fn[tris]) < ONE_WAY * area.sum():
            continue
        vid, at = np.unique(mesh.T[tris], return_inverse=True)
        plane = F.fit_plane(mesh.V[vid], np.bincount(at.ravel(), np.repeat(area, 3)))
        if plane is not None and plane.max_resid <= FLAT * tau_mm:
            fits[r] = "plane", plane.params
            done.append(r)
    return done


def sort_out(
    V: np.ndarray,
    T: np.ndarray,
    table: Any,
    sharp: np.ndarray,
    labels: np.ndarray,
    fits: dict[int, tuple[str, dict]],
    *,
    tau_mm: float,
    cap_mm: float | None,
    sew_mm: float,
    join: Callable[[np.ndarray, int], tuple[str, dict] | None],
) -> tuple[np.ndarray, dict[int, tuple[str, dict]], dict[str, Any]]:
    """``(labels, fits, info)`` after the steps of the module notes, every region in one
    piece. ``table``: the mesh's ``EdgeTable``, ``sharp`` its creases; ``cap_mm``: the chord error
    of its facets; ``sew_mm``: the sewing tolerance of the assembly; ``join(labels, r)``: a freeform
    surface of region ``r`` of ``labels`` within the tolerance, or ``None``. Regions without a
    surface have no fit."""
    mesh = _Mesh(table, sharp, cap_mm)
    labels, fits, info = _sorted(mesh, np.asarray(labels, np.int64), fits, tau_mm, join)
    labels, fits, info["walls"] = ends_given(mesh, labels, fits, tau_mm)
    many = cap_mm is not None and len(T) > LARGE_MESH
    if many:
        labels, info["strips"] = without_width(table, labels, fits, tau_mm, cap_mm, sew_mm)
    cut_off = int(labels.max()) + 1
    labels, fits = one_piece(mesh, labels, fits)
    if many:
        labels, info["crumbs"] = without_crumbs(table, labels, fits, tau_mm, cap_mm, sew_mm,
                                                cut_off)  # fmt: skip
        fits = {r: fits[r] for r in np.unique(labels).tolist() if r in fits}
    info["closed"] = []  # regions with another surface because they go round
    tris_of = members(labels)
    for r in sorted(r for r, (k, _g) in fits.items() if k == BSPLINE):
        if torn(V, T[tris_of[r]], fits[r][1]):
            got = join(labels, r)
            if got is not None:
                fits[r] = got
                info["closed"].append(r)
    info["flat"] = _flat(mesh, tris_of, fits, tau_mm)
    info["closer"] = []
    if info["exact"]:
        fits, info["closer"] = closer(V, T, labels, fits, tau_mm=tau_mm, cap_mm=cap_mm)
    return labels, fits, info


def _sorted(mesh: _Mesh, labels: np.ndarray, fits: dict[int, tuple[str, dict]], tau_mm: float,
            join: Callable) -> tuple[np.ndarray, dict, dict[str, Any]]:  # fmt: skip
    """The four steps."""
    V, T = mesh.V, mesh.T
    m = misfit(V, T, labels, fits, tau_mm)
    info: dict[str, Any] = {"noise_mm": m.noise, "exact": m.exact, "unsound": 0, "strays": 0,
                            "triangles_given": 0, "exact_faces": 0, "joined": []}  # fmt: skip
    odd = {int(r) for r in np.unique(labels) if not m.sound(int(r))}
    odd = {r for r in odd if r not in fits or fits[r][0] in PARAMETERS}
    info["unsound"] = len(odd)
    if m.accuracy > NOISE_SHARE * tau_mm:
        return labels, fits, info
    if odd:
        labels, info["triangles_given"] = _give(mesh, labels, fits, m)
    labels, info["strays"] = _strays(mesh, labels, fits, m, tau_mm)
    if not odd:
        return labels, fits, info
    out = dict(fits)
    nxt = max(int(labels.max()), *out) + 1
    joins = 0
    # freeform regions take part in the pieces: a stand-in beside them is often a part of them
    # (not a wrapped one that is split between two regions: they refer to each other; and not a
    # large wall, which is fitted once: ``walls``)
    size = np.bincount(labels)
    split = [r for r, (k, g) in fits.items()
             if "split" in g or (k == BSPLINE and r < len(size) and size[r] > WALL)]  # fmt: skip
    sound = [r for r in fits if m.sound(r)]
    loose = ~np.isin(labels, sound + split)
    for tris in mesh.pieces(loose, mesh.smooth):
        got = None
        if odd & set(np.unique(labels[tris]).tolist()):
            got = mesh.exact(tris, max(OUTLIER * m.noise, NEAR_MM))
        if got is not None:
            info["exact_faces"] += 1
            labels[tris], out[nxt], loose[tris] = nxt, got, False
            nxt += 1
    few = np.isin(labels, [r for r in sound if not m.told(r)])
    for whole in mesh.pieces(loose | few, mesh.smooth):
        inside = np.zeros(len(T), bool)
        inside[whole] = True
        # with the few-vertex regions, else the parts without them
        parts = mesh.pieces(inside & loose, mesh.smooth) if few[whole].any() else []
        for tris in [whole, *parts]:
            old = np.unique(labels[tris[loose[tris]]]).tolist()
            if len(old) < 2 or not odd & set(old) or joins >= JOINS:
                continue  # one region, or freeform faces with nothing wrong between them
            joins += 1
            trial = labels.copy()
            trial[tris] = nxt
            got = join(trial, nxt)
            if got is not None:
                info["joined"].append({"regions": len(np.unique(labels[tris])),
                                       "triangles": len(tris)})  # fmt: skip
                labels[tris], out[nxt] = nxt, got
                nxt += 1
                if tris is whole:
                    break
    return labels, out, info


__all__ = ["one_piece", "sort_out", "torn"]
