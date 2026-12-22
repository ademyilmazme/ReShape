"""Regions that are no faces of the part are sorted out (report 39: what the misfits tell the
segmentation).

The segmentation accepts a surface within the fit tolerance, so a strip of a plane and the end of
the fillet beside it become one cylinder that misses both by 0.012 mm (ABC 2238), and one surface
of revolution becomes 29 tori and cones (ABC 2562). Neither can be assembled: the first has no
common edge with its true neighbours, and where two of the 29 meet is an accident. On a mesh exact
enough to tell (``misfit``) such regions stand out, and ``sort_out`` changes these alone:

1. a triangle that lies on the sound surface next to it, as exactly as that surface's own
   triangles, goes to it (``_give``): the neighbour explains it better by orders of magnitude;
2. what is left falls into **pieces**, connected without a sharp edge. A piece that one analytic
   type holds at the accuracy of the sound surfaces is a face of the part (the strip above is a
   plane again);
3. a piece of several unsound regions is fitted as one freeform surface, or as a closed tube, and
   replaces them all, with the regions of a few vertices beside it: two facets of a tube are
   exactly a plane (``Misfit.told``);
4. everything else keeps the surface it had, which still holds its triangles within the tolerance.

No triangle loses a surface by it. Sound regions only grow, and a mesh whose noise is not well
below the tolerance is left alone."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import fits as F
from .meshctx import MeshCtx
from .misfit import OUTLIER, PARAMETERS, SOUND_MM, Misfit, misfit

NOISE_SHARE = 0.5  # of the tolerance: the accuracy of sound surfaces has to be below it
NEAR_MM = 1e-4  # a vertex this close to a sound surface is on it, however exact its own ones
ALIKE = 1.1  # surfaces whose facets are off by at most this many times the least are as close
JOINS = 12  # pieces fitted as one freeform surface, the largest first


class _Mesh:
    def __init__(self, table: Any, sharp: np.ndarray, cap: float | None) -> None:
        self.V, self.T, self.cap = table.vertices, table.triangles, cap
        self.ctx = MeshCtx(table, cap)
        self.pairs = table.tri  # triangle pairs that share an edge
        self.smooth = table.tri[~sharp]  # ... without a crease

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
    join: Callable[[np.ndarray, int], tuple[str, dict] | None],
) -> tuple[np.ndarray, dict[int, tuple[str, dict]], dict[str, Any]]:
    """``(labels, fits, info)`` after the four steps of the module notes. ``table``: the mesh's
    ``EdgeTable``, ``sharp`` its creases; ``cap_mm``: the chord error of its facets; ``join(labels,
    r)``: a freeform surface of region ``r`` of ``labels`` within the tolerance, or ``None``.
    Regions without a surface have no fit."""
    labels = np.asarray(labels, np.int64)
    m = misfit(V, T, labels, fits, tau_mm)
    info: dict[str, Any] = {"noise_mm": m.noise, "unsound": 0, "triangles_given": 0,
                            "exact_faces": 0, "joined": []}  # fmt: skip
    odd = {int(r) for r in np.unique(labels) if not m.sound(int(r))}
    odd = {r for r in odd if r not in fits or fits[r][0] in PARAMETERS}
    info["unsound"] = len(odd)
    if not odd or m.accuracy > NOISE_SHARE * tau_mm:
        return labels, fits, info
    mesh = _Mesh(table, sharp, cap_mm)
    was = labels
    labels, info["triangles_given"] = _give(mesh, labels, fits, m)
    out = dict(fits)
    nxt = int(was.max()) + 1
    joins = 0
    # freeform regions take part in the pieces: a stand-in beside them is often a part of them
    # (not a wrapped one that is split between two regions: they refer to each other)
    split = [r for r, (_k, g) in fits.items() if "split" in g]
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
    for r in np.unique(was[labels != was]).tolist():  # what is left of a region may be in parts
        for part in mesh.pieces(labels == r, mesh.pairs)[1:]:
            labels[part] = nxt
            if r in fits:
                out[nxt] = fits[r]
            nxt += 1
    left = set(np.unique(labels).tolist())
    return labels, {r: f for r, f in out.items() if r in left}, info


__all__ = ["sort_out"]
