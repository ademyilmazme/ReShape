"""The solid of a patch network (report 34 section 4.4), built and checked as Mode 1 builds and
checks its own: the network's labels and its regions' fits (``retopo.fit``) go through Mode 1's
joint adjustment (``recon.harmonize``) and assembly (``recon.reconstruct.checked_solid``:
``kernel.arrangement.arrangement_solid`` with the label assembly as its fallback, BRepCheck, one
closed solid with its outside out, the distance of its faces from the mesh and the volume gap), at
Mode 1's fit and sewing tolerances. No second assembly exists.

A region whose face cannot be built is changed as Mode 1 changes it (given to its neighbours, a
B-spline of its own or with them), but only when its surface was left automatic and it is not
locked (``Allowed``); any other is faceted. What the build changed is reported in the regions of
the network (``changed_regions``), which itself stays as the user drew it.

**Checks.** A solid is examined as a Mode 1 run examines its own (``recon.checks``: validity,
closure, one solid, self-intersection). A solid that crosses itself is still returned, for the user
to see where; ``checks`` says so, and names the regions of the faces that cross.

**Continuity across the boundary curves.** G0 holds by construction: two neighbouring faces
share the edge the assembly builds on their surfaces' intersection. G1 is asked for per curve
(``Network.continuity``; ``auto``: G1 where most mesh edges along the curve are not classified
sharp, Mode 1's classifier). Next to a B-spline patch it is enforced before the assembly: the
patch is corrected to meet its neighbour on the neighbour's surface and tangent to it along
the curve (``recon.seamhold.held_tangent``), and kept only when Mode 1's acceptance still takes
it (vertices and facets within the tolerance). Between two B-spline patches the one with fewer
triangles adapts to the other. Two analytic patches are tangent as the arrangement's blends
make them (Mode 1); that is only measured. Every curve's gap and normal angle are measured on
the solid (``kernel.projection.edge_continuity`` on the edges between the faces of its two
regions); a refitted curve also reports its angle on the surfaces before and after.

**Deviation preview** (``deviation``): the distance of every mesh vertex to a tessellation of
the solid at a tenth of the tolerance (``kernel.tessellate``; doubled, at most three times,
where OpenCascade's mesher leaves a face out at that deflection) through the mesh's exact nearest
triangle search (``mesh.TriangleIndex``): a vertex's distance to the solid differs from it by at
most the tessellation's own distance from the solid, which ``with_bound`` measures (the exact
B-Rep distance, ``kernel.BRepDistance``, of the tessellation's triangle centroids and edge
midpoints, a deterministic sample of ``BOUND_SAMPLES``: a sampled bound, not a proof; never
below the deflection asked for). Measured on 6- and 10-face solids: the exact distance takes
50-190 us per point (5-19 s for 10^5 vertices, more with more faces), the tessellation route
2 s for 10^5 vertices, within 0.01 mm of the exact distances at 0.10 mm.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from ..core.errors import KernelError
from ..kernel import BRepDistance, ShapeHandle, tessellate
from ..kernel.facegeom import edge_points
from ..kernel.projection import edge_continuity
from ..mesh import TriangleIndex
from ..recon.checks import solid_checks
from ..recon.edges import SHARP
from ..recon.harmonize import harmonize
from ..recon.network import Curve, Network, curves
from ..recon.reconstruct import checked_solid
from ..recon.regions import region_surfaces
from ..recon.repair import Repair
from ..recon.seamhold import held_tangent, normal_angles, surface_frames
from ..surfnet.diagnose import assembly_stages, consistency
from .fit import MeshContext, RegionFit, accepted, mesh_context, tolerances

G1_MIN_DEG = 0.05  # a G1 curve this close to tangent already is left as it is
SAMPLE_SHARE = 0.5  # boundary samples of a G1 refit at most this share of the pole spacing apart
MAP_DEFLECTION_SHARE = 1.0 / 500.0  # tessellation mapping faces to regions, share of diagonal
DEVIATION_SHARE = 0.1  # the deviation preview's tessellation deflection, share of the tolerance
TESSELLATION_RETRIES = 4  # the deflection doubled while the mesher leaves a face out
ANGULAR_RAD = 0.5
BOUND_SAMPLES = 2000
EDGE_SAMPLES = 25


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating | float):
        return float(x) if np.isfinite(x) else None
    return x


def continuities(net: Network, cs: list[Curve], md: MeshContext) -> dict[tuple, str]:
    """Per curve key: ``G0`` or ``G1`` (module notes; ``auto`` resolved by the mesh edges)."""
    table = md.table
    nv = len(net.vertices)
    ekey = table.edges[:, 0] * nv + table.edges[:, 1]
    order = np.argsort(ekey)
    out: dict[tuple, str] = {}
    labels = None
    for c in cs:
        want = net.continuity.get(c.regions, "auto")
        if want != "auto":
            out[c.key] = want
            continue
        labels = md.edge_labels() if labels is None else labels
        pairs = np.sort(np.stack([c.chain[:-1], c.chain[1:]], axis=1), axis=1)
        k = pairs[:, 0] * nv + pairs[:, 1]
        e = order[np.clip(np.searchsorted(ekey, k, sorter=order), 0, len(order) - 1)]
        sharp = float(np.mean(labels[e] == SHARP)) if len(e) else 0.0
        out[c.key] = "G0" if sharp >= 0.5 else "G1"
    return out


class Allowed(Repair):
    """Mode 1's changes of a region whose face cannot be built, without the regions the user has
    decided on (a surface asked for, or locked): they are not changed and get no triangles."""

    def __init__(self, net: Network, md: MeshContext) -> None:
        super().__init__(md.table, md.edge_labels() == SHARP, md.tol, md.facet_cap)
        self.held = {r for r, s in net.specs.items() if s.kind != "auto" or s.locked}

    def dissolve(self, V, T, labels: np.ndarray, fits: dict, r: int) -> np.ndarray | None:
        others = {q: f for q, f in fits.items() if q not in self.held}
        return None if r in self.held else super().dissolve(V, T, labels, others, r)

    def refit(self, labels: np.ndarray, r: int, tube: bool = False) -> tuple[str, dict] | None:
        return None if r in self.held else super().refit(labels, r, tube)

    def merge(self, V, T, labels: np.ndarray, fits: dict, r: int, allowed):
        if r in self.held:
            return None
        return super().merge(V, T, labels, fits, r, set(allowed) - self.held)


def _changes(before: np.ndarray, after: np.ndarray) -> list[dict[str, Any]]:
    """The regions of the network that the build gave to others (``now``)."""
    moved, out = before != after, {}
    pairs = np.unique(np.stack([before[moved], after[moved]], axis=1), axis=0)
    for a, b in pairs.tolist():
        out.setdefault(a, []).append(b)
    return [{"region": a, "now": to} for a, to in out.items()]


def _refittable(value: tuple[str, dict]) -> bool:
    kind, g = value
    return (kind == "bspline" and not g["surface"].closure and "split" not in g
            and "u_range" not in g)  # fmt: skip


def _samples(P: np.ndarray, step: float) -> np.ndarray:
    """Points along the polyline ``P`` at most ``step`` apart, its ends included (at a corner
    the assembly intersects the patch with the neighbour and a third surface: a patch that is
    not tangent there crosses the neighbour beside the contact, and the corner lands there)."""
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    k = np.maximum(1, np.ceil(seg / max(step, 1e-9)).astype(int))
    t = np.concatenate([np.arange(n) / n for n in k])
    i = np.repeat(np.arange(len(seg)), k)
    return np.concatenate([P[i] + t[:, None] * (P[i + 1] - P[i]), P[-1:]])


def enforce_g1(
    net: Network,
    cs: list[Curve],
    cont: dict[tuple, str],
    use: dict,
    md: MeshContext,
    members: dict[int, np.ndarray],
) -> tuple[dict, dict[tuple, dict], dict[int, float]]:
    """The fits with the B-spline patches next to G1 curves corrected (module notes): new
    ``use``, per curve key the G1 record (refitted region, angle before and after on the
    surfaces, or why not), per refitted region the weight of its tangency rows."""
    use = dict(use)
    rec: dict[tuple, dict] = {}
    jobs: dict[int, list[tuple[Curve, int]]] = {}
    for c in cs:
        if cont[c.key] != "G1":
            continue
        a, b = c.regions
        if a not in use or b not in use:
            rec[c.key] = {"note": "a side has no surface"}
            continue
        if use[a][1].get("split", {}).get("twin") == b:  # Mode 1's twins: one surface
            rec[c.key] = {"note": "one surface on both sides (a wrapped region's split line)"}
            continue
        sides = [r for r in (a, b) if _refittable(use[r])]
        if not sides:
            rec[c.key] = {"note": "analytic or closed surfaces on both sides: tangent as the "
                                  "assembly builds them (blends), measured only"}  # fmt: skip
            continue
        side = min(sides, key=lambda r: (len(members[r]), r))
        jobs.setdefault(side, []).append((c, b if side == a else a))
    weights: dict[int, float] = {}
    for r, items in sorted(jobs.items()):
        surf = use[r][1]["surface"]
        spacing = [float(np.linalg.norm(np.diff(surf.poles, axis=k), axis=2).mean())
                   for k in (0, 1)]  # fmt: skip
        step = SAMPLE_SHARE * 0.5 * sum(spacing)
        frames = []
        for c, other in items:
            Q, N = surface_frames(*use[other], _samples(net.vertices[c.chain], step))
            before = float(normal_angles(surf, Q, N).max()) if len(Q) else 0.0
            frames.append((c, Q, N, before))
            rec[c.key] = {"refit_region": r, "before_deg": before}
        if all(f[3] <= G1_MIN_DEG for f in frames):
            for c, *_ in frames:
                rec[c.key].update(after_deg=rec[c.key]["before_deg"], note="already tangent")
            continue
        Q = np.concatenate([f[1] for f in frames])
        N = np.concatenate([f[2] for f in frames])
        tris = members[r]

        def ok(s, t=tris) -> bool:
            return accepted(md, t, "bspline", {"surface": s})[0]

        new, w = held_tangent(surf, Q, N, ok)
        if w is None:
            for c, *_ in frames:
                rec[c.key].update(after_deg=rec[c.key]["before_deg"],
                                  note="not enforced: no tangent correction keeps the patch's "
                                       "vertices and facets within the tolerance")  # fmt: skip
            continue
        weights[r] = w
        use[r] = ("bspline", {**use[r][1], "surface": new})
        for c, Qc, Nc, _b in frames:
            rec[c.key]["after_deg"] = float(normal_angles(new, Qc, Nc).max()) if len(Qc) else 0.0
    return use, rec, weights


def _tessellation(handle: ShapeHandle, deflection: float):
    """``kernel.tessellate`` at ``deflection``, doubled (at most ``TESSELLATION_RETRIES - 1``
    times) while OpenCascade's mesher leaves a face out."""
    for k in range(TESSELLATION_RETRIES):
        try:
            return tessellate(handle, deflection * 2.0**k, ANGULAR_RAD)
        except KernelError:
            if k == TESSELLATION_RETRIES - 1:
                raise
    raise AssertionError("unreachable")


def _face_regions(net: Network, handle: ShapeHandle) -> np.ndarray:
    """Per face of the solid: the region whose triangles hold most of its area (-1: none)."""
    diag = float(np.linalg.norm(np.ptp(net.vertices, axis=0)))
    fm = _tessellation(handle, max(MAP_DEFLECTION_SHARE * diag, 1e-3))
    t = fm.vertices[fm.triangles]
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    lab = net.labels[TriangleIndex(net.vertices, net.triangles).nearest(t.mean(axis=1)).triangle]
    pairs, inv = np.unique(np.stack([fm.face_index, lab], axis=1), axis=0, return_inverse=True)
    w = np.bincount(inv.reshape(-1), weights=area, minlength=len(pairs))
    out = np.full(len(handle.index.faces), -1, np.int64)
    best = np.full(len(out), -1.0)
    for (f, r), a in zip(pairs.tolist(), w.tolist(), strict=True):
        if a > best[f]:
            best[f], out[f] = a, r
    return out


def _to_polyline(P: np.ndarray, X: np.ndarray) -> float:
    """Mean distance of the points ``X`` to the polyline ``P``."""
    a, b = P[:-1], P[1:]
    ab = b - a
    t = np.clip(np.einsum("kij,ij->ki", X[:, None, :] - a[None], ab)
                / np.maximum((ab * ab).sum(1), 1e-300), 0.0, 1.0)  # fmt: skip
    d = np.linalg.norm(X[:, None, :] - (a[None] + t[..., None] * ab[None]), axis=2).min(axis=1)
    return float(d.mean())


def measure_curves(net: Network, handle: ShapeHandle, cs: list[Curve],
                   face_region: np.ndarray) -> dict[tuple, dict]:  # fmt: skip
    """Per curve key: the solid's edges between faces of its two regions (``edges``) and the
    largest of their ``kernel.projection.edge_continuity`` values (``gap_mm``, ``parameter_mm``,
    ``angle_deg``); the curves of one region pair share those edges by proximity to their mesh
    chains. ``face_region``: the region of every face (``_face_regions``)."""
    by_pair: dict[tuple[int, int], list[Curve]] = {}
    for c in cs:
        by_pair.setdefault(c.regions, []).append(c)
    assigned: dict[tuple, list[int]] = {c.key: [] for c in cs}
    for e, faces in enumerate(handle.index.edge_faces):
        if len(faces) != 2:
            continue
        ra, rb = (int(face_region[f]) for f in faces)
        cand = by_pair.get((min(ra, rb), max(ra, rb)), []) if ra != rb else []
        if not cand:
            continue
        if len(cand) > 1:
            X = edge_points(handle, e, 7)[1]
            cand = [min(cand, key=lambda c: _to_polyline(net.vertices[c.chain], X))]
        assigned[cand[0].key].append(e)
    flat = sorted({e for es in assigned.values() for e in es})
    cont = edge_continuity(handle, flat, EDGE_SAMPLES)
    out: dict[tuple, dict] = {}
    for key, es in assigned.items():
        vals = [cont[e] for e in es if e in cont]
        out[key] = {
            "edges": len(es),
            **{
                k: max((v[k] for v in vals), default=None)
                for k in ("gap_mm", "parameter_mm", "angle_deg")
            },
        }
    return out


def _checks(handle: ShapeHandle, face_region: np.ndarray) -> dict[str, Any]:
    """The solid checks of a Mode 1 run (``recon.checks``) as the workspace shows them:
    ``self_intersection`` is ``pass``, ``fail`` or ``inconclusive``, with places where faces cross
    (``crossings``: at most five, and the regions of those faces) or the reasons why it is not
    decided (``undecided``)."""
    checks = {c["id"]: c for c in solid_checks(handle)}
    one, s4 = checks["S3"]["details"], checks["S4"]["details"]
    # (faces are numbered from 1; one that crosses itself is named alone)
    faces = [w.get("pair") or [w["face"], w["face"]] for w in s4["witnesses"]]
    regions = {tuple(sorted(int(face_region[k - 1]) for k in pair)) for pair in faces}
    return {"valid": checks["S1"]["status"] == "pass", **checks["S2"]["details"],
            "solids": one["n_solids"], "closed": one["shells_closed"],
            "outside_out": one["outside_out"], "faces": len(handle.index.faces),
            "self_intersection": checks["S4"]["status"], "crossings": s4["witnesses"],
            "crossing_regions": sorted(regions), "undecided": s4["reasons"]}  # fmt: skip


def build_solid(net: Network, fits: dict[int, RegionFit]) -> tuple[ShapeHandle | None, dict]:
    """The network's solid and what was done and measured (module notes): ``level``
    (``complete``: every region on a fitted surface; ``partial``: some regions faceted;
    ``failed``), the tolerances, the faceted and demoted regions, the build record, the solid
    checks, its distance from the mesh, and per curve its continuity, gap and angle. Regions are
    those of ``net``; what the build made of them is in ``changed_regions``."""
    t0 = time.perf_counter()
    fit_tol, sew_tol = tolerances(net)
    md = mesh_context(net)
    order = np.argsort(net.labels, kind="stable")
    ids, starts = np.unique(net.labels[order], return_index=True)
    bounds = np.r_[starts, len(order)]
    members = {int(r): order[bounds[i] : bounds[i + 1]] for i, r in enumerate(ids)}
    use = {r: fits[r].value for r in members if r in fits and fits[r].ok}
    refused = sorted(r for r in members if r not in use)
    cs = curves(net)
    cont = continuities(net, cs, md)
    use, adjusted = harmonize(net.vertices, net.triangles, net.labels, use, tau_mm=fit_tol)
    use, g1, weights = enforce_g1(net, cs, cont, use, md, members)
    info: dict[str, Any] = {"tolerance_mm": fit_tol, "sew_tolerance_mm": sew_tol,
                            "facet_cap_mm": md.facet_cap, "regions": len(members),
                            "faceted_regions": refused, "joint_adjustment": adjusted,
                            "g1_refits": weights}  # fmt: skip
    lacking = {r: fits[r].reason if r in fits else "no surface was fitted to it" for r in refused}
    handle = None
    if not use:
        info["failed"] = "no region has a surface"
        info["network_consistency"] = consistency(
            assembly_stages({"failed": info["failed"]}, without=lacking))  # fmt: skip
    else:
        repair = Allowed(net, md)
        handle, binfo, kept, free = checked_solid(
            net.vertices, net.triangles, net.labels, use, refused, fit_tol_mm=fit_tol,
            sew_tol_mm=sew_tol, facet_cap_mm=md.facet_cap, origin="retopo",
            repair=repair)  # fmt: skip
        faceted = np.unique(net.labels[np.isin(repair.labels, free)]).tolist()
        off = region_surfaces(net.vertices, net.triangles, repair.labels, kept)
        info.update(faceted_regions=faceted, demoted_regions=binfo.get("demoted_regions"),
                    changed_regions=_changes(net.labels, repair.labels),
                    build=binfo, mesh_distance_mm=binfo.get("mesh_distance_mm"),
                    volume_gap_mm3=binfo.get("volume_gap_mm3"),
                    edge_gap_mm=binfo.get("edge_gap_mm"),
                    network_consistency=consistency(assembly_stages(
                        binfo, off["fit_max_residual_mm"], 2.0 * fit_tol,
                        without=lacking)))  # fmt: skip
        if handle is None:
            info["failed"] = binfo.get("failed", "the solid is not valid")
    meas = {}
    if handle is not None:
        face_region = _face_regions(net, handle)
        meas = measure_curves(net, handle, cs, face_region)
        info["checks"] = _checks(handle, face_region)
    info["curves"] = [{"key": list(c.key), "regions": list(c.regions), "continuity": cont[c.key],
                       **meas.get(c.key, {}), **({"g1": g1[c.key]} if c.key in g1 else {})}
                      for c in cs]  # fmt: skip
    info["level"] = ("failed" if handle is None else
                     "partial" if info["faceted_regions"] else "complete")  # fmt: skip
    info["seconds"] = time.perf_counter() - t0
    return handle, _jsonable(info)


def deviation(net: Network, handle: ShapeHandle, *, with_bound: bool = False):
    """Per mesh vertex: its distance (mm) to the solid (module notes); ``with_bound``: also
    the bound of its error, ``(distances, bound)``: the larger of the tessellation's requested
    deflection and its measured (sampled) distance from the solid."""
    fm = _tessellation(handle, DEVIATION_SHARE * tolerances(net)[0])
    d = TriangleIndex(fm.vertices, fm.triangles).nearest(net.vertices).distance
    if not with_bound:
        return d
    t = fm.vertices[fm.triangles]
    P = np.concatenate([t.mean(axis=1), 0.5 * (t + np.roll(t, -1, axis=1)).reshape(-1, 3)])
    if len(P) > BOUND_SAMPLES:
        P = P[np.random.default_rng(0).choice(len(P), BOUND_SAMPLES, replace=False)]
    measured = float(BRepDistance(handle).distance(P).distance.max())
    return d, max(fm.linear_deflection_mm, measured)


__all__ = ["Allowed", "build_solid", "continuities", "deviation", "enforce_g1", "measure_curves"]
