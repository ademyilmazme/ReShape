"""Mode 1 Design Intent (R3): regularities between the fitted analytic faces and simple features.

Relations: ``axis_aligned`` (a plane normal or a cylinder/cone/torus axis along a global axis),
``parallel`` (directions of several faces), ``coaxial`` (cylinders on one axis line),
``equal_radius`` (cylinders). Candidates come from angle and distance windows; a candidate is
accepted only when the members, refitted under it, keep their maximum vertex distance within the
fit tolerance and their RMS within a quarter of it of the free fit (the residual part of the E6
rule; its statistical part is not promoted). Features: ``hole`` (concave cylinder), ``fillet``
(cylinder or torus whose boundary is mostly tangent, by length), ``pattern_circular`` (three or
more equal
holes on a circle), the rest ``imported_geometry``. The caller verifies the constrained model by
rebuilding it and comparing it with the As-Is solid (``verified``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from . import fits as F

ANGLE_DEG = 1.0  # direction window of a candidate relation
AXES = np.eye(3)


def _dir(kind: str, g: dict) -> np.ndarray | None:
    if kind == "plane":
        return np.asarray(g["n"], float)
    if kind in ("cylinder", "cone", "torus"):
        return np.asarray(g["a"], float)
    return None


def _with_dir(kind: str, g: dict, d: np.ndarray, P: np.ndarray) -> dict | None:
    """Refit ``kind`` with its direction fixed to ``d`` (sign kept from the free fit)."""
    d = d if np.dot(d, _dir(kind, g)) >= 0 else -d
    if kind == "plane":
        return {"n": d, "d": float(np.mean(P @ d))}
    if kind == "cylinder":
        e1, e2 = F._frame(d)
        x, y = P @ e1, P @ e2
        cx, cy, R = F._circle_kasa(x, y)

        def res(p):
            return np.hypot(x - p[0], y - p[1]) - p[2]

        s = least_squares(res, [cx, cy, R], method="lm", xtol=1e-14, ftol=1e-14)
        cx, cy, R = s.x
        return {"p0": cx * e1 + cy * e2, "a": d, "R": float(abs(R))}
    g2 = dict(g)
    g2["a"] = d  # cone/torus: the axis is turned about its point, other parameters kept
    return g2


def _resid(kind: str, g: dict, P: np.ndarray) -> tuple[float, float]:
    r = np.abs(F.residuals(kind, g, P))
    return float(r.max()), float(np.sqrt(np.mean(r * r)))


def _ok(kind, g_new, g_old, P, tol) -> bool:
    mx, rms = _resid(kind, g_new, P)
    _, rms0 = _resid(kind, g_old, P)
    return mx <= tol and rms <= rms0 + 0.25 * tol


def infer_intent(
    V: np.ndarray,
    T: np.ndarray,
    labels: np.ndarray,
    fits: dict[int, tuple[str, dict]],
    tri_normals: np.ndarray,
    sharp_boundary_share: dict[int, float],
    face_ids: dict[int, str],
    *,
    fit_tol_mm: float,
) -> tuple[dict[int, tuple[str, dict]], list[dict], list[dict]]:
    """Constrained fits, relations (accepted and rejected) and features (dicts for the IR)."""
    pts = {r: V[np.unique(T[labels == r])] for r in fits}
    new = {r: (k, dict(g)) for r, (k, g) in fits.items()}
    relations: list[dict] = []
    cosw = math.cos(math.radians(ANGLE_DEG))
    # -- directions: clusters, axis alignment, parallelism ------------------------------------
    ents = [(r, k, _dir(k, g)) for r, (k, g) in fits.items() if _dir(k, g) is not None]
    area = {r: float(np.sum(labels == r)) for r in fits}
    ents.sort(key=lambda e: -area[e[0]])
    clusters: list[list[tuple[int, str, np.ndarray]]] = []
    for e in ents:
        for c in clusters:
            if abs(np.dot(e[2], c[0][2])) >= cosw:
                c.append(e)
                break
        else:
            clusters.append([e])
    for c in clusters:
        ref = c[0][2]
        m = sum(area[r] * (d if np.dot(d, ref) >= 0 else -d) for r, _k, d in c)
        m = m / np.linalg.norm(m)
        ax = int(np.argmax(np.abs(AXES @ m)))
        cands = []
        if abs(m[ax]) >= cosw:
            cands.append(("axis_aligned", np.sign(m[ax]) * AXES[ax]))
        if len(c) > 1:
            cands.append(("parallel", m))
        for kind, d in cands:
            trial = {r: _with_dir(k, new[r][1], d, pts[r]) for r, k, _d in c}
            ok = all(trial[r] is not None and _ok(k, trial[r], fits[r][1], pts[r], fit_tol_mm)
                     for r, k, _d in c)  # fmt: skip
            relations.append({"kind": kind, "members": [face_ids[r] for r, _k, _d in c],
                              "value": None, "tolerance": ANGLE_DEG, "accepted": ok,
                              "evidence": {"direction": d.tolist()}})  # fmt: skip
            if ok:
                for r, k, _d in c:
                    new[r] = (k, trial[r])
                break
    # -- coaxial and equal radius (cylinders) ---------------------------------------------------
    cyl = [r for r, (k, _g) in new.items() if k == "cylinder"]
    used: set[int] = set()
    for i in cyl:
        if i in used:
            continue
        gi = new[i][1]
        grp = [i]
        for j in cyl:
            if j == i or j in used:
                continue
            gj = new[j][1]
            q = gj["p0"] - gi["p0"]
            off = float(np.linalg.norm(q - np.dot(q, gi["a"]) * gi["a"]))
            if abs(np.dot(gi["a"], gj["a"])) >= cosw and off <= 2 * fit_tol_mm:
                grp.append(j)
        if len(grp) < 2:
            continue
        trial = {r: {**new[r][1], "p0": gi["p0"], "a": gi["a"]} for r in grp}
        ok = all(_ok("cylinder", trial[r], fits[r][1], pts[r], fit_tol_mm) for r in grp)
        relations.append({"kind": "coaxial", "members": [face_ids[r] for r in grp], "value": None,
                          "tolerance": 2 * fit_tol_mm, "accepted": ok, "evidence": {}})  # fmt: skip
        if ok:
            used.update(grp)
            for r in grp:
                new[r] = ("cylinder", trial[r])
    rad = sorted(cyl, key=lambda r: new[r][1]["R"])
    k = 0
    while k < len(rad):
        grp = [rad[k]]
        while k + len(grp) < len(rad) and (
            new[rad[k + len(grp)]][1]["R"] - new[grp[0]][1]["R"] <= 2 * fit_tol_mm
        ):
            grp.append(rad[k + len(grp)])
        k += len(grp)
        if len(grp) < 2:
            continue
        R = float(np.mean([new[r][1]["R"] for r in grp]))
        trial = {r: {**new[r][1], "R": R} for r in grp}
        ok = all(_ok("cylinder", trial[r], fits[r][1], pts[r], fit_tol_mm) for r in grp)
        relations.append({"kind": "equal_radius", "members": [face_ids[r] for r in grp],
                          "value": R, "tolerance": 2 * fit_tol_mm, "accepted": ok,
                          "evidence": {}})  # fmt: skip
        if ok:
            for r in grp:
                new[r] = ("cylinder", trial[r])
    return new, relations, _features(V, T, labels, new, tri_normals, sharp_boundary_share,
                                     face_ids, fit_tol_mm)  # fmt: skip


def _features(V, T, labels, fits, tri_normals, sharp_share, face_ids, tol) -> list[dict]:
    feats: list[dict] = []
    holes: list[tuple[int, dict]] = []
    explained: set[int] = set()
    for r, (k, g) in sorted(fits.items()):
        tris = np.flatnonzero(labels == r)
        if k == "cylinder":
            c = V[T[tris]].mean(axis=1)
            q = c - g["p0"]
            radial = q - np.outer(q @ g["a"], g["a"])
            concave = float(np.mean(np.einsum("ij,ij->i", tri_normals[tris], radial))) < 0
            P = V[np.unique(T[tris])]
            h = P @ g["a"]
            if concave:
                holes.append((r, g))
                feats.append({"kind": "hole", "faces": [r], "params": {
                    "diameter": (2 * g["R"], "mm"), "depth": (float(h.max() - h.min()), "mm")},
                    "axis": {"point": np.asarray(g["p0"]).tolist(),
                             "direction": np.asarray(g["a"]).tolist()}})  # fmt: skip
                explained.add(r)
                continue
        # a fillet's boundary is mostly tangent; its two ends may be sharp (about 30 % of the
        # boundary length on a box edge)
        if k in ("cylinder", "torus") and sharp_share.get(r, 1.0) <= 0.5:
            radius = g["R"] if k == "cylinder" else g["r"]
            feats.append({"kind": "fillet", "faces": [r],
                          "params": {"radius": (float(radius), "mm")}})  # fmt: skip
            explained.add(r)
    if len(holes) >= 3:
        feats += _circular_patterns(holes, tol)
    rest = [r for r in fits if r not in explained]
    if rest:
        feats.append({"kind": "imported_geometry", "faces": rest, "params": {}})
    for f in feats:
        f["face_ids"] = [face_ids[r] for r in f["faces"]]
    return feats


def _circular_patterns(holes, tol) -> list[dict]:
    """Three or more equal, parallel holes whose axes cross a common plane on one circle."""
    out = []
    used: set[int] = set()
    for i, (ri, gi) in enumerate(holes):
        if ri in used:
            continue
        grp = [(r, g) for r, g in holes[i:] if r not in used
               and abs(g["R"] - gi["R"]) <= 2 * tol
               and abs(np.dot(g["a"], gi["a"])) > 0.9998]  # fmt: skip
        if len(grp) < 3:
            continue
        a = np.asarray(gi["a"])
        e1, e2 = F._frame(a)
        pts = np.array([[np.dot(g["p0"], e1), np.dot(g["p0"], e2)] for _r, g in grp])
        flat = pts - pts.mean(axis=0)
        if np.abs(flat @ np.linalg.svd(flat, full_matrices=False)[2][1]).max() <= 2 * tol:
            continue  # a straight row lies on a circle too: one of 4665 km, for holes 30 mm apart
        cx, cy, R = F._circle_kasa(pts[:, 0], pts[:, 1])
        if R <= 0 or np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - R).max() > 2 * tol:
            continue
        used.update(r for r, _g in grp)
        out.append({"kind": "pattern_circular", "faces": [r for r, _g in grp],
                    "params": {"count": (float(len(grp)), "1"), "pattern_radius": (float(R), "mm"),
                               "hole_diameter": (2 * float(gi["R"]), "mm")}})  # fmt: skip
    return out


def sharp_shares(table, cut: np.ndarray, labels: np.ndarray) -> dict[int, float]:
    """Per region: the length share of its boundary (mesh edges between regions) classified
    sharp. By length, not count: a fillet's long tangent sides are meshed with few long edges,
    its short sharp ends with many small ones."""
    a, b = labels[table.tri[:, 0]], labels[table.tri[:, 1]]
    bnd = a != b
    out: dict[int, float] = {}
    for r in np.unique(labels):
        sel = bnd & ((a == r) | (b == r))
        total = float(table.length[sel].sum())
        out[int(r)] = float(table.length[sel & cut].sum()) / total if total > 0 else 1.0
    return out


def to_graph(relations: list[dict], features: list[dict], verified: bool, level: str,
             replay: dict[str, Any]):  # fmt: skip
    """The ``ir.FeatureGraph`` of the inferred intent."""
    from ..ir import Feature, FeatureGraph, Param, Relation

    rels = tuple(Relation(r["kind"], tuple(r["members"]), r["value"], r["tolerance"],
                          r["accepted"], r["evidence"]) for r in relations)  # fmt: skip
    feats = []
    for i, f in enumerate(features):
        params = {k: Param(float(v), u, (float(v), float(v)), "fitted") for k, (v, u) in
                  f["params"].items()}  # fmt: skip
        feats.append(Feature(f"F{i + 1}", f["kind"], params, (), tuple(f["face_ids"]),
                             verified, 1.0))  # fmt: skip
    return FeatureGraph((), tuple(feats), rels, level, replay)


__all__ = ["infer_intent", "sharp_shares", "to_graph"]
