"""S4: independent three-valued self-intersection check (verdict logic).

Promoted from ``research/prototypes/si_study/sicheck.py`` (frozen rule v3, sha256
4f6037d1...f272 in ``benchmarks/manifests/p4_si_study_results.json``; study: 0 false
``intersecting`` and 0 ``clear`` on intersecting shapes over 168 + 74 valid and 23 + 23
intersecting cases). The parameters are the frozen ones. The OpenCascade queries are in
``reshape.kernel.selfint.SIGeometry``. Review changes:

- the prototype's "side change across the adjacent face" witness compared the support type of
  ``BRepExtrema_DistShapeShape`` (vertex/edge/face = 0/1/2) with ``TopAbs_FACE`` (4), so it never
  fired; the validated rates were measured without it, so it is not ported (documented gap);
- a kernel failure while sampling or measuring makes the verdict ``inconclusive`` with the
  reason (the prototype caught only ``RuntimeError``); ``inconclusive`` is never upgraded;
- the reference-normal comparison (``use_reference``) is not ported: it was report-only;
- the margin of a clear adjacent pair is the margin that decided it (cloud lower bound when that
  alone cleared the side, else the exact foot distance). The prototype mixed the negative cloud
  bound into the reported margin of pairs cleared by the exact feet (verdicts unchanged).

Verdict: ``intersecting`` only with a witness verified by exact evaluation; ``clear`` only when
every component states a margin >= ``clear_margin``; anything else after ``refine_levels``
halvings of the sample spacing is ``inconclusive``. Sampling assumption (stated, not proved):
the cover radius of a face is the largest triangle circumradius plus twice the largest measured
sagitta; surfaces are C1 at the scale of the sampling away from the reported normal bound.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

from ..core.errors import KernelError
from ..kernel import ShapeHandle
from ..kernel.selfint import SIGeometry

CLEAR, INTERSECTING, INCONCLUSIVE = "clear", "intersecting", "inconclusive"
SICHECK_SHA256 = "4f6037d1e99322cab5ebb1680622aef02be236b3833cd135be69c1e5bc08f272"


@dataclass(frozen=True, slots=True)
class SIParams:
    """Frozen rule v3 of the S4 study (do not tune without a new study)."""

    h_rel: float = 0.02
    refine_levels: int = 2
    touch: float = 1e-5
    clear_margin: float = 1e-3
    rho_h: float = 3.0
    smooth_deg: float = 50.0
    wedge_min_deg: float = 0.5
    max_pts_face: int = 60000

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


class _FS:
    """Samples of one face (mutable working data of one level)."""

    __slots__ = ("k", "analytic", "pts", "nrm", "uv", "tri", "met", "h_cov", "tree", "poles",
                 "period", "once", "lo", "hi")  # fmt: skip


def _refine(geo: SIGeometry, k: int, uv, tri, pts, h: float, cap: int):
    """Red refinement until every triangle has edges <= h and a centroid sagitta <= 0.15 h."""
    for _ in range(10):
        e = np.linalg.norm(pts[tri] - pts[np.roll(tri, 1, axis=1)], axis=2)
        big = e.max(axis=1) > h
        small = np.flatnonzero(~big)
        if len(small):
            cp = geo.evaluate(k, uv[tri[small]].mean(axis=1))[0]
            sag = np.linalg.norm(cp - pts[tri[small]].mean(axis=1), axis=1)
            big[small[sag > 0.15 * h]] = True
        if not big.any():
            break
        T = tri[big]
        ed = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
        ue, inv = np.unique(ed, axis=0, return_inverse=True)
        if len(pts) + len(ue) > cap:
            break
        mid_uv = 0.5 * (uv[ue[:, 0]] + uv[ue[:, 1]])
        mp = geo.evaluate(k, mid_uv)[0]
        base = len(pts)
        uv, pts = np.vstack([uv, mid_uv]), np.vstack([pts, mp])
        m = inv.ravel().reshape(3, -1).T + base
        a, b, c = T[:, 0], T[:, 1], T[:, 2]
        m01, m12, m20 = m[:, 0], m[:, 1], m[:, 2]
        quads = ((a, m01, m20), (m01, b, m12), (m20, m12, c), (m01, m12, m20))
        new = np.concatenate([np.stack(q, 1) for q in quads])
        tri = np.concatenate([tri[~big], new])
    return uv, tri, pts


def _cover_radius(geo: SIGeometry, k: int, uv, tri, pts) -> float:
    P = pts[tri]
    a = np.linalg.norm(P[:, 1] - P[:, 2], axis=1)
    b = np.linalg.norm(P[:, 0] - P[:, 2], axis=1)
    c = np.linalg.norm(P[:, 0] - P[:, 1], axis=1)
    area2 = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    longest = np.maximum(np.maximum(a, b), c)
    with np.errstate(divide="ignore", invalid="ignore"):
        circ = a * b * c / (2.0 * area2)
    circ = np.where(np.isfinite(circ), circ, longest)
    srt = np.sort(np.stack([a, b, c]), axis=0)
    acute = srt[0] ** 2 + srt[1] ** 2 > srt[2] ** 2
    r = np.where(acute, np.minimum(circ, longest), 0.5 * longest)
    sel = np.argsort(-longest)[:750]
    rest = np.random.default_rng(0).choice(len(tri), size=min(750, len(tri)), replace=False)
    idx = np.unique(np.concatenate([sel, rest]))
    cp = geo.evaluate(k, uv[tri[idx]].mean(axis=1))[0]
    sag = np.linalg.norm(cp - P[idx].mean(axis=1), axis=1)
    return float(r.max() + 2.0 * sag.max())


def _samples(
    geo: SIGeometry, p: SIParams, h_global: float, faces=None, max_points: int | None = None
) -> dict[int, _FS]:
    """Samples of every face (or of ``faces``); ``max_points`` caps the total (memory cap of
    the restricted check, P5.1): beyond it ``SampleCapError`` is raised."""
    out: dict[int, _FS] = {}
    tess = geo.tessellate(h_global / 8.0, 0.35)
    total = 0
    for k in range(len(tess)) if faces is None else sorted(faces):
        uv, tri = tess[k]
        if len(tri) == 0:
            raise KernelError.create("KERNEL.TESSELLATION_FAILED", f"face {k + 1}: no triangles")
        pts = geo.evaluate(k, uv)[0]
        fd = float(np.ptp(pts, axis=0).max()) if len(pts) else h_global
        h = min(h_global, max(0.1 * math.sqrt(3) * fd, 1e-6))
        uv, tri, pts = _refine(geo, k, uv, tri, pts, h, p.max_pts_face)
        fs = _FS()
        fs.k, fs.uv, fs.tri = k, uv, tri
        fs.pts, fs.nrm, fs.met = geo.evaluate(k, uv)
        fs.h_cov = _cover_radius(geo, k, uv, tri, fs.pts)
        fs.lo, fs.hi = fs.pts.min(0), fs.pts.max(0)  # the samples' box, once per face
        fs.tree = cKDTree(fs.pts)
        fs.analytic = geo.analytic_embedded(k)
        fs.poles = geo.poles(k)
        fs.period, fs.once = geo.period(k), geo.once(k)
        out[k] = fs
        total += len(fs.pts)
        if max_points is not None and total > max_points:
            raise SampleCapError(f"more than {max_points} sample points")
    return out


class SampleCapError(Exception):
    """The restricted check reached its sample (memory) cap."""


def _box_gaps(a: _FS, others: list[_FS]) -> tuple[np.ndarray, np.ndarray]:
    """Lower bounds of the distance between face ``a`` and each of ``others`` from the boxes of
    their samples less both cover radii, and whether the boxes are apart (report 33, item 7:
    the boxes are taken once per face, the bounds a row at a time)."""
    lo = np.maximum(a.lo, np.array([b.lo for b in others]))
    hi = np.minimum(a.hi, np.array([b.hi for b in others]))
    cov = np.array([b.h_cov for b in others])
    gap = np.linalg.norm(np.maximum(lo - hi, 0), axis=1) - a.h_cov - cov
    return gap, (lo > hi).any(axis=1)


def _pair_nonadjacent(geo: SIGeometry, a: _FS, b: _FS, p: SIParams) -> dict:
    gap, apart = _box_gaps(a, [b])
    gap_lb = float(gap[0])
    if gap_lb >= p.clear_margin and apart[0]:
        return {"status": CLEAR, "margin": gap_lb, "how": "box"}
    ub = float(a.tree.query(b.pts)[0].min())
    lb = ub - a.h_cov - b.h_cov
    if lb >= p.clear_margin:
        return {"status": CLEAR, "margin": lb, "how": "cloud"}
    ex = geo.face_distance(a.k, b.k)
    if ex is None:
        return {"status": INCONCLUSIVE, "margin": None, "how": "extrema failed"}
    dist = min(ex[0], ub)
    if dist <= p.touch:
        return {"status": INTERSECTING, "margin": dist, "how": "exact distance",
                "witness": ex[1].tolist()}  # fmt: skip
    if dist >= p.clear_margin:
        return {"status": CLEAR, "margin": dist, "how": "exact"}
    return {"status": INCONCLUSIVE, "margin": dist, "how": "gap below clear margin"}


def _wedge_min(a: _FS, b: _FS, edge_pts: np.ndarray) -> float | None:
    q = edge_pts[:: max(1, len(edge_pts) // 80)]
    na, nb = a.nrm[a.tree.query(q)[1]], b.nrm[b.tree.query(q)[1]]
    ok = np.isfinite(na).all(axis=1) & np.isfinite(nb).all(axis=1)
    if not ok.any():
        return None
    ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", na[ok], nb[ok]), -1.0, 1.0)))
    return float((180.0 - ang).min())


def _pair_adjacent(geo: SIGeometry, a: _FS, b: _FS, edge_pts, p: SIParams) -> dict:
    rho = p.rho_h * max(a.h_cov, b.h_cov)
    et = cKDTree(edge_pts)
    status, margin, notes = CLEAR, math.inf, []
    wedge = _wedge_min(a, b, edge_pts)
    q_min = 0.25 * math.sin(math.radians(min(max(wedge if wedge is not None else 90.0, 0.0), 90.0)))
    for s, o in ((a, b), (b, a)):
        r = et.query(s.pts)[0]
        far = r >= rho + s.h_cov
        if not far.any():
            continue
        dcl = o.tree.query(s.pts[far])[0]
        far_idx = np.flatnonzero(far)
        lb = float(dcl.min()) - o.h_cov - s.h_cov
        if lb >= p.clear_margin:
            margin = min(margin, lb)
            continue
        all_d = []
        for oi in np.argsort(dcl)[:60]:
            i = int(far_idx[oi])
            ft = geo.foot(o.k, s.pts[i])
            if ft is None:
                continue
            all_d.append((ft[0], float(r[i])))
            if ft[0] <= p.touch:
                return {
                    "status": INTERSECTING,
                    "margin": ft[0],
                    "how": "point of one face on the other",
                    "witness": s.pts[i].tolist(),
                }
        if all_d:
            ex_min = min(d for d, _ in all_d)
            ratio = min(d / max(rr, 1e-12) for d, rr in all_d)
            margin = min(margin, ex_min)
            if ex_min >= p.clear_margin and ratio >= q_min:
                continue
        else:
            margin = min(margin, lb)
        status = INCONCLUSIVE
        notes.append("far samples closer than the clear margin")
    if wedge is not None and wedge < p.wedge_min_deg:
        status = INCONCLUSIVE if status == CLEAR else status
        notes.append(f"wedge {wedge:.2f} deg")
    if status == CLEAR and not math.isfinite(margin):
        status = INCONCLUSIVE
        notes.append("whole pair within the near-edge band")
    return {"status": status, "margin": margin if math.isfinite(margin) else None,
            "wedge_deg": wedge, "notes": notes}  # fmt: skip


def _face_self(geo: SIGeometry, fs: _FS, p: SIParams, max_pairs: int = 60_000_000) -> dict:
    out: dict[str, Any] = {"face": fs.k + 1, "analytic": fs.analytic}
    if fs.analytic:
        out.update(status=CLEAR, margin=None, how="analytic surface embedded by type")
        return out
    T, nrm = fs.tri, fs.nrm
    bad_normal = ~np.isfinite(nrm).all(axis=1)
    near_pole = np.zeros(len(fs.pts), bool)
    exact_pole = np.zeros(len(fs.pts), bool)
    if len(fs.poles):
        dp = cKDTree(fs.poles).query(fs.pts)[0]
        near_pole, exact_pole = dp < 3.0 * fs.h_cov, dp < 1e-7
    skip = bad_normal | near_pole
    cmin = 1.0
    for ia, ib in ((0, 1), (1, 2), (2, 0)):
        x, y = T[:, ia], T[:, ib]
        ok = ~(skip[x] | skip[y])
        if ok.any():
            cmin = min(cmin, float(np.einsum("ij,ij->i", nrm[x[ok]], nrm[y[ok]]).min()))
    angle = math.degrees(math.acos(max(-1.0, min(1.0, cmin))))
    out["max_normal_step_deg"] = angle
    radius = 2.2 * fs.h_cov + p.clear_margin
    far_list: list[tuple[float, int, int]] = []
    pu, pv = fs.period
    # P5.1 memory guard: count the pairs before materialising them (same verdict as before)
    if (fs.tree.count_neighbors(fs.tree, radius) - len(fs.pts)) // 2 > max_pairs:
        out.update(status=INCONCLUSIVE, margin=None, how="too many sample pairs")
        return out
    pairs = fs.tree.query_pairs(radius, output_type="ndarray")  # i < j, as the prototype
    if len(pairs) > max_pairs:
        out.update(status=INCONCLUSIVE, margin=None, how="too many sample pairs")
        return out
    for lo in range(0, len(pairs), 2_000_000):
        i_, j_ = pairs[lo : lo + 2_000_000, 0], pairs[lo : lo + 2_000_000, 1]
        keep = ~exact_pole[j_] & ~exact_pole[i_]
        i_, j_ = i_[keep], j_[keep]
        if not len(i_):
            continue
        du = np.abs(fs.uv[i_, 0] - fs.uv[j_, 0])
        dv = np.abs(fs.uv[i_, 1] - fs.uv[j_, 1])
        if pu:
            du = np.minimum(du, pu - du)
        if pv:
            dv = np.minimum(dv, pv - dv)
        su = 0.5 * (fs.met[i_, 0] + fs.met[j_, 0])
        sv = 0.5 * (fs.met[i_, 1] + fs.met[j_, 1])
        d3 = np.linalg.norm(fs.pts[i_] - fs.pts[j_], axis=1)
        isfar = np.hypot(du * su, dv * sv) > 2.0 * d3 + 2.0 * fs.h_cov
        if isfar.any():
            sel = np.flatnonzero(isfar)
            far_list += [
                (float(d3[m]), int(i_[m]), int(j_[m])) for m in sel[np.argsort(d3[sel])[:6]]
            ]
    far_list = sorted(far_list)[:6]
    far_d = far_list[0][0] if far_list else math.inf
    margin = (far_d if math.isfinite(far_d) else radius) - 2.0 * fs.h_cov
    out["margin"] = margin
    if far_list and far_d <= 2.0 * fs.h_cov + p.clear_margin:
        for _d, i, j in far_list:
            x, res = geo.newton_pair(fs.k, np.concatenate([fs.uv[i], fs.uv[j]]))
            if res > p.touch:
                continue
            pa = geo.value(fs.k, x[0], x[1])
            dpar = np.abs(x[:2] - x[2:])
            if pu:
                dpar[0] = min(dpar[0], pu - dpar[0])
            if pv:
                dpar[1] = min(dpar[1], pv - dpar[1])
            sc = fs.met[int(fs.tree.query(pa)[1])]
            if math.hypot(dpar[0] * sc[0], dpar[1] * sc[1]) > 3.0 * fs.h_cov + 10 * p.touch:
                out.update(status=INTERSECTING, how="two far-apart parameter points coincide",
                           witness=pa.tolist(), margin=res)  # fmt: skip
                return out
        out.update(status=INCONCLUSIVE, how="far sample pairs closer than twice the cover radius")
        return out
    if not fs.once:  # a place that is there twice is one place of the surface, not two (``turns``)
        out.update(status=INCONCLUSIVE, how="not shown to go round its surface only once")
    elif angle > p.smooth_deg:
        out.update(status=INCONCLUSIVE, how=f"normals change by {angle:.0f} deg between samples")
    elif (bad_normal & ~near_pole).any():
        out.update(status=INCONCLUSIVE, how="singular parametrisation (zero normal) in the face")
    elif margin < p.clear_margin:
        out.update(status=INCONCLUSIVE, how="far-pair margin below the clear margin")
    else:
        out.update(status=CLEAR, how="graph-like patches, far pairs separated")
    return out


def _run_level(
    geo: SIGeometry,
    p: SIParams,
    h_global: float,
    cancel,
    faces=None,
    pairs=None,
    max_points: int | None = None,
    max_pairs: int = 60_000_000,
) -> dict[str, Any]:
    """One sampling level; ``faces`` / ``pairs`` restrict the components checked (P5.1
    restricted check: faces checked for self-contact, 0-based face pairs ``i < j``)."""
    need = None
    if faces is not None or pairs is not None:
        need = set(faces or ()) | {k for ij in (pairs or ()) for k in ij}
    samples = _samples(geo, p, h_global, need, max_points)
    pair_edges, pair_vertices = geo.adjacency()
    comps: list[dict] = []
    for k in sorted(samples) if faces is None else sorted(faces):
        cancel()
        comps.append(_face_self(geo, samples[k], p, max_pairs))
    n = geo.n_faces
    todo = ((i, j) for i in range(n) for j in range(i + 1, n)) if pairs is None else sorted(pairs)
    last, row = -1, {}
    for i, j in todo:
        if i != last:
            cancel()
            last = i
            if pairs is None and i + 1 < n:  # the box test of the whole row at once
                gap, apart = _box_gaps(samples[i], [samples[k] for k in range(i + 1, n)])
                row = {i + 1 + t: (float(gap[t]), bool(apart[t])) for t in range(n - i - 1)}
            else:
                row = {}
        if (i, j) in pair_edges or (i, j) in pair_vertices:
            spacing = 0.25 * min(samples[i].h_cov, samples[j].h_cov)
            pts = [geo.edge_points(e, spacing) for e in pair_edges.get((i, j), [])]
            if not pts:
                pts = [np.asarray(v).reshape(1, 3) for v in pair_vertices[(i, j)]]
            r = _pair_adjacent(geo, samples[i], samples[j], np.vstack(pts), p)
        elif j in row and row[j][0] >= p.clear_margin and row[j][1]:
            r = {"status": CLEAR, "margin": row[j][0], "how": "box"}
        else:
            r = _pair_nonadjacent(geo, samples[i], samples[j], p)
        r["pair"] = (i + 1, j + 1)
        comps.append(r)
    wit = [r for r in comps if r["status"] == INTERSECTING]
    inc = [r for r in comps if r["status"] == INCONCLUSIVE]
    margins = [float(r["margin"]) for r in comps
               if r["status"] == CLEAR and r.get("margin") is not None]  # fmt: skip
    verdict = INTERSECTING if wit else (INCONCLUSIVE if inc else CLEAR)
    keys = ("face", "pair", "how", "notes", "witness", "margin")
    return {
        "verdict": verdict,
        "margin_mm": min(margins) if margins and verdict == CLEAR else None,
        "witnesses": [{k: r.get(k) for k in keys if k in r} for r in wit[:5]],
        "reasons": [{k: r.get(k) for k in keys if k in r} for r in inc[:8]],
        "n_faces": n,
        "n_points": int(sum(len(s.pts) for s in samples.values())),
        "h_global_mm": h_global,
        "max_normal_step_deg": max((r.get("max_normal_step_deg", 0.0) for r in comps), default=0.0),
        "components": [
            (
                ("face", r["face"] - 1)
                if "face" in r
                else ("pair", r["pair"][0] - 1, r["pair"][1] - 1),
                r["status"],
                r.get("margin"),
                r.get("how"),
            )
            for r in comps
        ],  # fmt: skip
    }


def independent_check(
    handle: ShapeHandle,
    params: SIParams | None = None,
    *,
    cancel_check: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Three-valued check of ``handle``: ``clear`` / ``intersecting`` / ``inconclusive``."""
    p = params or SIParams()
    cancel = cancel_check or (lambda: None)
    t0 = time.perf_counter()
    res: dict[str, Any] = {}
    try:
        geo = SIGeometry(handle)
    except KernelError as exc:
        return {"verdict": INCONCLUSIVE, "margin_mm": None, "witnesses": [], "level": 0,
                "reasons": [{"how": f"kernel failure: {exc.issue.message}"}],
                "seconds": time.perf_counter() - t0, "params": p.to_dict()}  # fmt: skip
    for level in range(p.refine_levels + 1):
        h = p.h_rel * geo.diag / (2**level)
        try:
            res = _run_level(geo, p, h, cancel)
        except KernelError as exc:
            res = {"verdict": INCONCLUSIVE, "margin_mm": None, "witnesses": [],
                   "reasons": [{"how": f"kernel failure: {exc.issue.message}"}]}  # fmt: skip
        res["level"] = level
        if res["verdict"] != INCONCLUSIVE:
            break
    res["seconds"] = time.perf_counter() - t0
    res["params"] = p.to_dict()
    res["tessellation_angle_rad"] = getattr(geo, "tessellation_angle_rad", None)
    res["rule"] = f"si_study frozen rule v3 (sicheck.py sha256 {SICHECK_SHA256[:12]}...)"
    return res


class _TimeCap(Exception):
    pass


def component_check(
    handle: ShapeHandle,
    faces,
    pairs,
    params: SIParams | None = None,
    *,
    cancel_check: Callable[[], None] | None = None,
    time_cap_s: float = 60.0,
    max_points: int = 3_000_000,
) -> dict[tuple, tuple]:
    """Frozen rule per component (``("face", k)`` / ``("pair", i, j)``, 0-based): each level
    re-checks only the components still inconclusive. ``{key: (status, margin, how)}``;
    components not reached within the caps stay ``inconclusive`` (P5.1: reference contacts)."""
    p = params or SIParams()
    outer = cancel_check or (lambda: None)
    t0 = time.perf_counter()

    def cancel() -> None:
        outer()
        if time.perf_counter() - t0 > time_cap_s:
            raise _TimeCap

    out: dict[tuple, tuple] = {("face", k): (INCONCLUSIVE, None, "not run") for k in faces}
    out.update({("pair", i, j): (INCONCLUSIVE, None, "not run") for i, j in pairs})
    todo_f, todo_p = sorted(set(faces)), sorted(set(pairs))
    try:
        geo = SIGeometry(handle)
        for level in range(p.refine_levels + 1):
            if not todo_f and not todo_p:
                break
            h = p.h_rel * geo.diag / (2**level)
            res = _run_level(geo, p, h, cancel, todo_f, todo_p, max_points, 8_000_000)
            for key, status, margin, how in res["components"]:
                out[key] = (status, margin, how)
            todo_f = [k for k in todo_f if out[("face", k)][0] == INCONCLUSIVE]
            todo_p = [ij for ij in todo_p if out[("pair", *ij)][0] == INCONCLUSIVE]
    except KernelError, _TimeCap, SampleCapError:
        pass
    return out


def restricted_check(
    handle: ShapeHandle,
    faces,
    pairs,
    params: SIParams | None = None,
    *,
    cancel_check: Callable[[], None] | None = None,
    time_cap_s: float = 120.0,
    max_points: int = 3_000_000,
    max_pairs: int = 8_000_000,
) -> dict[str, Any]:
    """The frozen rule restricted to ``faces`` (self-contact) and ``pairs`` (0-based, ``i < j``)
    of ``handle`` (P5.1 fallback of the relative S4 check). Same levels and verdict logic as
    ``independent_check``; reaching the time cap, the sample cap (``max_points``, about 0.2 kB
    each) or the per-face pair cap makes it ``inconclusive``, never ``clear``."""
    p = params or SIParams()
    outer = cancel_check or (lambda: None)
    t0 = time.perf_counter()

    def cancel() -> None:
        outer()
        if time.perf_counter() - t0 > time_cap_s:
            raise _TimeCap

    faces, pairs = sorted(set(faces)), sorted(set(pairs))
    res: dict[str, Any] = {"verdict": CLEAR, "margin_mm": None, "witnesses": [], "reasons": []}
    if not faces and not pairs:
        return {**res, "level": None, "seconds": 0.0, "n_faces_checked": 0, "n_pairs_checked": 0}
    try:
        geo = SIGeometry(handle)
    except KernelError as exc:
        return {"verdict": INCONCLUSIVE, "margin_mm": None, "witnesses": [], "level": 0,
                "reasons": [{"how": f"kernel failure: {exc.issue.message}"}],
                "seconds": time.perf_counter() - t0}  # fmt: skip
    for level in range(p.refine_levels + 1):
        h = p.h_rel * geo.diag / (2**level)
        try:
            res = _run_level(geo, p, h, cancel, faces, pairs, max_points, max_pairs)
        except KernelError as exc:
            res = {"verdict": INCONCLUSIVE, "margin_mm": None, "witnesses": [],
                   "reasons": [{"how": f"kernel failure: {exc.issue.message}"}]}  # fmt: skip
        except _TimeCap:
            res = {"verdict": INCONCLUSIVE, "margin_mm": None, "witnesses": [],
                   "reasons": [{"how": f"time cap {time_cap_s:.0f} s reached"}]}  # fmt: skip
        except SampleCapError as exc:
            res = {"verdict": INCONCLUSIVE, "margin_mm": None, "witnesses": [],
                   "reasons": [{"how": f"sample cap reached ({exc})"}]}  # fmt: skip
        res["level"] = level
        if res["verdict"] != INCONCLUSIVE or "cap" in str(res["reasons"][:1]):
            break
    res["seconds"] = time.perf_counter() - t0
    res["n_faces_checked"], res["n_pairs_checked"] = len(faces), len(pairs)
    res["caps"] = {"time_s": time_cap_s, "max_points": max_points, "max_pairs_per_face": max_pairs}
    res["rule"] = f"si_study frozen rule v3 (sha256 {SICHECK_SHA256[:12]}...), restricted"
    return res


__all__ = ["CLEAR", "INCONCLUSIVE", "INTERSECTING", "SIParams", "component_check",
           "independent_check", "restricted_check"]  # fmt: skip
