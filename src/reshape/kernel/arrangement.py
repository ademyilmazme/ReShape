"""B-Rep assembly from a surface arrangement (roadmap R4), with the label assembly as fallback.

Input as for ``kernel.build.analytic_solid``: a mesh, a region label per triangle and the
analytic surface fitted to every region (``{region: (kind, params)}``, ``recon.fits``
conventions). The topology comes from the surfaces, not from the region boundaries on the mesh:

1. nearly common axes and nearly tangent contacts with planes are made exact where the fits
   allow (``arrangement_snap``); regions on one surface share it (each region's points within
   ``SAME_SURFACE_TOL`` fit tolerances of the other's surface); blends (``arrangement_blends``)
   are set aside;
2. the primary surfaces, bounded locally (``arrangement_surfaces``), are intersected into
   cells; cells are labelled inside / outside from the mesh's oriented evidence on their faces,
   and the boundary of the inside cells, faces on one surface unified, is the sharp solid
   (``arrangement_cells``); an exact Boolean first, then a fuzzy one, then both with a larger
   patch margin (``_attempts``), until step 4 accepts the solid;
3. the blends are rebuilt as fillets of the sharp edges they replace, group by group in the
   order of the blend graph (``arrangement_blends``): G1 edges exactly tangent;
4. the solid is accepted when it is one valid closed solid within ``DEVIATION_TOL`` fit
   tolerances of the mesh both ways (the mesh-to-solid direction plus the mesh's own chordal
   error, measured against the fits): a lost fillet, a wrong cell or a missing face shows.

Hybrid contract of ``arrangement_solid``: the arrangement is tried when every region has an
analytic fit; if it is rejected, fails in any way (an exception is recorded, not raised) or a
region is freeform / unfitted, the label assembly ``analytic_solid`` is returned instead
(``fallback=True``), so a part the label assembly builds is never lost. It is also built when an
edge of the arrangement's solid is off one of its faces (a fuzzy Boolean merges two intersections
0.07 mm apart into one edge between them), and of two accepted solids the one with the smaller
proven gap is returned (report 39). ``info["method"]``
says which ("arrangement", "labels" or None when neither built a solid) and
``info["arrangement_rejected"]`` why the arrangement was not used. The caller validates the
returned solid as it does the label assembly's.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GProp import GProp_GProps
from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_SHELL, TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer

from ..core.errors import KernelError
from ..mesh.spatial import TriangleIndex
from .arrangement_blends import MeshRegions, add_fillets, blend_support, find_blends, mesh_regions
from .arrangement_cells import Support, arrange, face_support, label_cells, solid_of
from .arrangement_snap import EXACT_SHARE, regularize
from .arrangement_surfaces import BOX_MARGIN, make_surfaces, same_surface
from .build import analytic_solid
from .certify import edge_gap
from .guard import occ_guard
from .sampling import triangle_points
from .shapes import ShapeHandle
from .tangency import Moved
from .tessellate import tessellate

ANALYTIC = ("plane", "cylinder", "cone", "sphere", "torus")
SAME_SURFACE_TOL = 2.0  # regions share a surface: points within this many fit tolerances
MARGIN_DIAG = 0.02  # patch margin: this share of the mesh diagonal plus twice the widest blend
MARGIN_RETRY = 2.5  # the share is this much larger in the attempts after the first two
DEVIATION_TOL = 3.0  # accepted deviation from the mesh, in fit tolerances (plus its chord)
INLIER_TOL = 3.0  # a mesh point lies on its region's surface: within this many tol
FILLET_ACCEPT_TOL = 10.0  # a face lies on a surface: median distance within this many tol
DEVIATION_SAMPLES = 4000
FACE_SAMPLES = 5000  # face samples per mesh area of the labelling (``arrangement_cells``)
FUZZY_TOLS = (0.0, 0.5)  # fuzzy values of the Boolean tried, in fit tolerances
GAP_SHARE = 0.01  # of the fit tolerance: edges farther off a face have the labels assembly tried


def _count(shape, kind) -> int:
    ex, n = TopExp_Explorer(shape, kind), 0
    while ex.More():
        n += 1
        ex.Next()
    return n


def _subsample(P: np.ndarray, n: int) -> np.ndarray:
    if len(P) <= n:
        return P
    return P[np.random.default_rng(0).choice(len(P), n, replace=False)]


def _chord_of(s, tri: np.ndarray) -> float:
    """Largest distance of the triangles' edge midpoints and centroids from surface ``s``."""
    if not len(tri):
        return 0.0
    mid = np.concatenate([0.5 * (tri + np.roll(tri, -1, axis=1)).reshape(-1, 3), tri.mean(axis=1)])
    return float(np.abs(s.distance(mid)).max())


@dataclass(frozen=True, slots=True)
class Plan:
    """What the Boolean needs, computed once for every attempt: mesh regions, surfaces (after
    ``regularize``), blends, the distinct primary surfaces (``reps``; ``key``: region -> its
    representative region), their patches' points and margin, and the evidence."""

    mr: MeshRegions
    surf: dict
    blends: dict
    primary: frozenset
    reps: list
    key: dict
    points: list
    edges: list
    support: list
    margin: float  # the share of the diagonal (MARGIN_DIAG, before a retry's scale)
    blend_margin: float
    lo: np.ndarray
    hi: np.ndarray
    tol: float
    info: dict


def plan(V, T, labels, fits: dict, tol: float) -> Plan:
    """Steps 1 and the evidence of step 2 of the module notes."""
    mr = mesh_regions(V, T, labels)
    pts = {r: mr.points(r) for r in fits}
    contacts = {pair: mr.V[idx] for pair, idx in mr.boundary.items()}
    fits, sinfo = regularize(fits, pts, tol, contacts)
    surf = {r: make_surfaces(k, g, pts[r]) for r, (k, g) in fits.items()}
    order = sorted(fits, key=lambda r: -len(pts[r]))

    def dedupe(regions):
        reps: list[int] = []
        key: dict[int, int] = {}
        for r in order:
            if r not in regions:
                continue
            q = next((q for q in reps if same_surface(surf[r], pts[r], surf[q], pts[q],
                                                      SAME_SURFACE_TOL * tol)), None)  # fmt: skip
            key[r] = r if q is None else q
            if q is None:
                reps.append(r)
        return reps, key

    _, key_all = dedupe(set(fits))
    blends = find_blends(mr, surf, key_all, tol)
    primary = frozenset(r for r in fits if r not in blends)
    reps, key = dedupe(primary)
    info: dict[str, Any] = {**sinfo, "regions": len(fits), "surfaces": len(reps),
                            "blends": len(blends),
                            "blend_levels": len({b.level for b in blends.values()})}  # fmt: skip
    lo, hi = V.min(axis=0), V.max(axis=0)
    diag = float(np.linalg.norm(hi - lo))
    margin = MARGIN_DIAG * diag
    blend_margin = 2.0 * max((b.extent for b in blends.values()), default=0.0)
    index = {k: i for i, k in enumerate(reps)}
    points = [np.concatenate([pts[r] for r in primary if key[r] == k]) for k in reps]
    for k, P in zip(reps, points, strict=True):
        surf[k] = make_surfaces(*fits[k], pts[k], seam_of=P)
    tri_edges = np.stack([mr.T, np.roll(mr.T, -1, axis=1)], axis=2)  # (n, 3, 2)
    edges = [mr.V[tri_edges[np.isin(mr.labels, [r for r in primary if key[r] == k])].reshape(-1, 2)]
             for k in reps]  # fmt: skip
    geom = {r: surf[key[r]] if r in primary else surf[r] for r in fits}
    tris: list[list] = [[] for _ in reps]
    sigma: list[list] = [[] for _ in reps]
    orient = {}
    for r in sorted(primary):
        s, rt = geom[r], mr.tris(r)
        # a triangle off the surface (a neighbour's, labelled with this region) is no evidence
        rt = rt[(np.abs(s.distance(mr.V[mr.T[rt]].reshape(-1, 3))) <= INLIER_TOL * tol)
                .reshape(-1, 3).all(axis=1)]  # fmt: skip
        if not len(rt):
            continue
        c = np.einsum("ij,ij->i", mr.normals[rt], s.normal(s.project(mr.V[mr.T[rt]].mean(axis=1))))
        orient[r] = 1.0 if float((c * mr.areas[rt]).sum()) * s.sign >= 0 else -1.0
        tris[index[key[r]]].append(mr.V[mr.T[rt]])
        sigma[index[key[r]]].append(np.where(c * s.sign >= 0, 1.0, -1.0))
    for r, strips in blend_support(mr, geom, blends, orient).items():
        for tri, sig in strips:
            tris[index[key[r]]].append(tri)
            sigma[index[key[r]]].append(sig)
    support = []
    for i, k in enumerate(reps):
        tri = np.concatenate(tris[i]) if tris[i] else np.zeros((0, 3, 3))
        sig = np.concatenate(sigma[i]) if sigma[i] else np.zeros(0)
        support.append(Support(tri, sig, _chord_of(surf[k], tri) + 2.0 * tol))
    return Plan(mr, surf, blends, primary, reps, key, points, edges, support, margin, blend_margin,
                lo - BOX_MARGIN * diag, hi + BOX_MARGIN * diag, tol, info)  # fmt: skip


def _shortest_edge(shape) -> float:
    ex, out = TopExp_Explorer(shape, TopAbs_EDGE), np.inf
    while ex.More():
        g = GProp_GProps()
        brepgprop.LinearProperties(ex.Current(), g)
        out = min(out, g.Mass())
        ex.Next()
    return float(out)


def build(p: Plan, fuzzy: float, min_edge: float = 0.0, scale: float = 1.0) -> tuple[Any, dict]:
    """Steps 2 and 3 of the module notes with the Boolean's fuzzy value ``fuzzy`` (mm) and the
    patch margin's diagonal share times ``scale``; no solid if the sharp solid has an edge
    shorter than ``min_edge``."""
    t0 = time.perf_counter()
    info: dict[str, Any] = {"fuzzy_mm": fuzzy}
    if not p.reps:
        return None, {**info, "failed": "no primary surface"}
    surfaces = [p.surf[k] for k in p.reps]
    margin = scale * p.margin + p.blend_margin
    cells, cinfo = arrange(surfaces, p.points, p.lo, p.hi, margin, fuzzy, p.edges)
    info.update(cinfo, margin_mm=margin)
    if cells is None:
        return None, info
    t1 = time.perf_counter()
    spacing = float(np.sqrt(p.mr.areas.sum() / FACE_SAMPLES))
    plus, minus, area = face_support(cells, surfaces, p.support, spacing)
    inside, linfo = label_cells(cells, plus, minus, area)
    info.update(linfo, classify_s=time.perf_counter() - t1)
    shape = solid_of(cells, inside, p.tol)
    if shape is None:
        return None, {**info, "failed": "no solid from the inside cells"}
    info["shortest_edge_mm"] = _shortest_edge(shape)
    if info["shortest_edge_mm"] < min_edge:
        return None, {**info, "failed": "an edge shorter than the fit tolerance"}
    t2 = time.perf_counter()
    fkey = {r: (p.key[r] if r in p.primary else ("blend", r)) for r in p.surf}
    ident = {k: p.surf[k] for k in p.reps}
    shape, finfo = add_fillets(shape, p.mr, p.blends, ident, fkey, p.surf,
                               FILLET_ACCEPT_TOL * p.tol)  # fmt: skip
    info.update(finfo, fillet_s=time.perf_counter() - t2, build_s=time.perf_counter() - t0)
    return shape, info


def assemble(V, T, labels, fits: dict, tol: float, fuzzy: float = 0.0) -> tuple[Any, dict]:
    """The arrangement solid (steps 1-3 of the module notes) or ``(None, info)``."""
    p = plan(np.asarray(V, float), np.asarray(T), np.asarray(labels), fits, tol)
    shape, info = build(p, fuzzy)
    return shape, {**p.info, **info}


def _chords(V, T, labels, fits, tol: float) -> tuple[dict[int, float], float]:
    """Per region: the largest distance of its edge midpoints from its fitted surface (the
    mesh's chordal error there; edges with an end off the surface, a neighbour's, left out),
    then the largest of that over the region and its neighbours (a point of the solid near an
    edge may be nearest to the neighbour's triangles). And the largest distance of a region's own
    vertices from its surface."""
    own, worst = {}, 0.0
    for r, (k, g) in fits.items():
        tri = T[labels == r]
        own[r] = 0.0
        if not len(tri):
            continue
        s = make_surfaces(k, g, V[np.unique(tri)])
        d = np.abs(s.distance(V[_subsample(np.unique(tri), 20000)]))
        worst = max(worst, float(d[d <= INLIER_TOL * tol].max(initial=0.0)))
        e = _subsample(np.stack([tri, np.roll(tri, -1, axis=1)], axis=2).reshape(-1, 2), 20000)
        on = (np.abs(s.distance(V[e.ravel()])) <= INLIER_TOL * tol).reshape(-1, 2).all(axis=1)
        if on.any():
            own[r] = float(np.abs(s.distance(0.5 * (V[e[on, 0]] + V[e[on, 1]]))).max())
    mr = mesh_regions(V, T, labels)
    near = {r: max([c] + [own.get(q, 0.0) for q in mr.neighbours(r)]) for r, c in own.items()}
    return near, worst


def check_against_mesh(shape, V, T, labels, fits, tol: float) -> dict[str, Any]:
    """Validity and the two-sided deviation from the mesh (module notes, step 4): every mesh
    vertex within ``DEVIATION_TOL`` times the regions' largest residual (at most as many fit
    tolerances, at least ``EXACT_SHARE`` of one) of the solid, plus the deflection of the
    solid's tessellation; every point of the solid, and every point inside a triangle of the
    mesh, within that plus the chordal error of the mesh where it is."""
    out: dict[str, Any] = {"valid": bool(BRepCheck_Analyzer(shape).IsValid())}
    out["solids"] = _count(shape, TopAbs_SOLID)
    ex, closed = TopExp_Explorer(shape, TopAbs_SHELL), True
    while ex.More():
        closed &= bool(BRep_Tool.IsClosed(ex.Current()))
        ex.Next()
    props = GProp_GProps()
    brepgprop.VolumeProperties(shape, props)
    out.update(closed=closed, volume_mm3=float(props.Mass()))
    if not (out["valid"] and out["solids"] == 1 and closed and out["volume_mm3"] > 0):
        return {**out, "ok": False, "reason": "not one valid closed solid"}
    defl = 0.5 * tol
    fm = tessellate(ShapeHandle.from_shape(shape, "check"), defl, 0.35)
    solid = TriangleIndex(fm.vertices, fm.triangles)
    d_ms = solid.nearest(_subsample(V, DEVIATION_SAMPLES))
    d_sm = TriangleIndex(V, T).nearest(_subsample(fm.vertices, DEVIATION_SAMPLES))
    t = V[T]  # (a face that is missing has its corners on the faces beside it)
    size = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()
    X, of = triangle_points(V, T, max(float(np.sqrt(size / DEVIATION_SAMPLES)), 1e-3))
    X, of = np.concatenate([X, t.mean(axis=1)]), np.r_[of, np.arange(len(T))]
    every = slice(None, None, len(X) // (2 * DEVIATION_SAMPLES) + 1)
    X, of = X[every], of[every]
    chords, worst = _chords(V, T, labels, fits, tol)
    # surfaces their points are exactly on make a solid the mesh is exactly on: three fit
    # tolerances off, it holds a cell too many (Fusion 109857: a rounded plate's corners)
    limit = min(DEVIATION_TOL * tol, max(DEVIATION_TOL * worst, EXACT_SHARE * tol)) + defl
    chord = np.array([chords.get(int(r), 0.0) for r in labels])
    excess = d_sm.distance - chord[d_sm.triangle]
    inside = float((solid.nearest(X).distance - chord[of]).max())
    out.update(mesh_to_solid_mm=max(float(d_ms.distance.max()), inside),
               solid_to_mesh_mm=float(d_sm.distance.max()),
               solid_to_mesh_beyond_chord_mm=float(excess.max()),
               chord_mm=float(max(chords.values(), default=0.0)), limit_mm=limit)  # fmt: skip
    if out["mesh_to_solid_mm"] > limit:
        return {**out, "ok": False, "reason": "mesh off the solid"}
    if out["solid_to_mesh_beyond_chord_mm"] > limit:
        return {**out, "ok": False, "reason": "solid off the mesh"}
    return {**out, "ok": True}


def _attempts(p: Plan, V, T, labels, fits, tol: float, log: list):
    """``build`` until a solid passes ``check_against_mesh``: with the patch margin, then with
    ``MARGIN_RETRY`` times its diagonal share (on a coarse mesh fitted surfaces can meet beyond
    a small margin), each with every fuzzy value of ``FUZZY_TOLS``. Returns (shape, None) or
    (last shape, rejection reason). An exact Boolean that leaves edges shorter than the fit
    tolerance (two intersections closer than the fits can tell apart) is passed over for the
    fuzzy one, which merges them, when there are blends: fillets at such edges are slow (47 s
    on ABC 2556) and fail."""
    shape, reason = None, "no attempt"
    for scale in (1.0, MARGIN_RETRY):
        for i, fz in enumerate(FUZZY_TOLS):
            min_edge = tol if p.blends and i < len(FUZZY_TOLS) - 1 else 0.0
            try:
                with occ_guard("arrangement_solid"):
                    shape, binfo = build(p, fz * tol, min_edge, scale)
                    log.append(binfo)
                    if shape is None:
                        reason = binfo.get("failed", "no solid")
                        continue
                    check = check_against_mesh(shape, V, T, labels, fits, tol)
                    binfo["check"] = check
                    reason = None if check["ok"] else check["reason"]
            except (KernelError, ValueError, RuntimeError) as exc:
                reason = f"{type(exc).__name__}: {exc}"[:300]
                log.append({"failed": reason})
            if reason is None:
                return shape, None
    return shape, reason


def arrangement_solid(
    V: np.ndarray,
    T: np.ndarray,
    labels: np.ndarray,
    fits: dict[int, tuple[str, dict]],
    *,
    tol_mm: float,
    sew_tolerance_mm: float,
    origin: str = "arrangement",
    fallback: bool = True,
    moved: Moved | None = None,
) -> tuple[ShapeHandle | None, dict[str, Any]]:
    """Solid of the regions ``labels`` with surfaces ``fits`` (module notes; the hybrid
    contract). ``tol_mm``: the fit tolerance (largest accepted residual of a region's points);
    ``sew_tolerance_mm``: the label assembly's sewing tolerance; ``moved``: its points of
    earlier attempts."""
    V, T, labels = np.asarray(V, float), np.asarray(T), np.asarray(labels)
    t0 = time.perf_counter()
    info: dict[str, Any] = {"method": None}
    analytic = bool(fits) and all(k in ANALYTIC for k, _ in fits.values())
    if not analytic or not set(np.unique(labels).tolist()) <= set(fits):
        reason = "a region without an analytic fit"
    else:
        reason, shape = "no attempt", None
        try:
            with occ_guard("arrangement_solid"):
                p = plan(V, T, labels, fits, tol_mm)
            info["arrangement"] = dict(p.info)
            attempts = info["arrangement"]["attempts"] = []
            shape, reason = _attempts(p, V, T, labels, fits, tol_mm, attempts)
        except Exception as exc:  # noqa: BLE001 - any failure of the arrangement falls back
            reason = f"{type(exc).__name__}: {exc}"[:300]
        if reason is None:
            handle = ShapeHandle.from_shape(shape, origin)
            info.update(method="arrangement", edge_gap_mm=edge_gap(handle))
            if fallback and info["edge_gap_mm"] > GAP_SHARE * tol_mm:
                # a fuzzy Boolean merged intersections that lie apart; the labels assembly
                # places every edge on its own two surfaces
                other, linfo = analytic_solid(V, T, labels, fits, origin=origin, moved=moved,
                                              sew_tolerance_mm=sew_tolerance_mm)  # fmt: skip
                gap = np.inf if other is None else edge_gap(other)
                info["other_edge_gap_mm"] = None if other is None else gap
                if gap < info["edge_gap_mm"] and check_against_mesh(
                        other.shape, V, T, labels, fits, tol_mm)["ok"]:  # fmt: skip
                    handle = other
                    info.update(labels=linfo, method="labels", edge_gap_mm=gap,
                                arrangement_rejected="edges off their surfaces")  # fmt: skip
            info["seconds"] = time.perf_counter() - t0
            return handle, info
    info["arrangement_rejected"] = reason
    if not fallback:
        info["seconds"] = time.perf_counter() - t0
        return None, info
    handle, linfo = analytic_solid(V, T, labels, fits, sew_tolerance_mm=sew_tolerance_mm,
                                   origin=origin, moved=moved)  # fmt: skip
    info.update(labels=linfo, method="labels" if handle is not None else None,
                seconds=time.perf_counter() - t0)  # fmt: skip
    return handle, info


__all__ = ["Plan", "arrangement_solid", "assemble", "build", "check_against_mesh", "plan"]
