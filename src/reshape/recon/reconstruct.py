"""Mode 1 As-Is reconstruction (R1 valid B-Rep, R2 analytic recovery) from a closed mesh.

Levels: ``analytic`` / ``analytic_freeform`` (every region on a fitted surface: a complete CAD
reconstruction), ``mixed`` (fitted faces and faceted regions where no surface was fitted: a
partial result, never reported as complete) and ``faceted`` (no fitted face).

Sharp edges (tessellation-aware classifier, E2) and region growing with analytic fits (E3) give
regions with a plane, sphere, cylinder, cone or torus within ``fit_tol_mm``; regions without
an analytic surface are fitted as B-spline surfaces (``recon.freeform``, same acceptance). The
solid is assembled from them (``kernel.arrangement.arrangement_solid``: from the arrangement
of the surfaces when every region is analytic, else or when that is rejected by the label
assembly ``kernel.build.analytic_solid``): level ``analytic`` (analytic
faces only) or ``analytic_freeform`` (some B-spline faces, counted in ``freeform_faces``).
When a region has no fit at all or the assembly fails, the faceted solid with coplanar faces
merged is the result (R1 only), labelled as such. The solid checks of Mode 1 (no reference
CAD): BRepCheck, closure, one solid, and the self-interference rule restricted to a time cap
(three-valued).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from ..core.errors import ReShapeError
from ..core.tolerance import TIERS_MM
from ..kernel import BRepDistance, ShapeHandle, analyzer_report, closure_report, solid_report
from ..kernel.arrangement import arrangement_solid
from ..kernel.build import analytic_solid, faceted_solid
from ..kernel.sampling import area_samples
from ..kernel.stated import stated
from ..kernel.tangency import Moved
from ..validation.planar_si import absolute_s4
from ..validation.selfint import CLEAR, INTERSECTING
from .blame import off_triangles, suspects
from .boundary import network_curves
from .edges import INTERIOR, SHARP
from .harmonize import harmonize
from .intent import infer_intent, sharp_shares, to_graph
from .meshlimit import mesh_limit
from .regions import find_regions
from .repair import Repair
from .segment import BSPLINE, FREEFORM
from .sortout import sort_out


def reconstruct(
    V: np.ndarray,
    T: np.ndarray,
    *,
    fit_tol_mm: float,
    sew_tol_mm: float,
    facet_cap_mm: float | None = None,
    cancel_check: Callable[[], None] | None = None,
    freeform: bool = True,
    select: bool = True,
    target_mm: float | None = None,
) -> tuple[ShapeHandle, dict[str, Any], dict[str, Any] | None]:
    """The reconstructed solid, what was done (level ``analytic``, ``analytic_freeform`` or
    ``faceted``) and, for an analytic solid, its model (mesh, labels, fits, sharp-boundary
    shares) for Design Intent. ``freeform=False``: no B-spline fits (Phase 7 behaviour).

    Two networks of regions may be assembled (report 36, priority 7): the segmentation's, and,
    when that does not become a complete solid, the one of least description length made from
    it (``selection``); the more complete solid is kept. ``select=False``: only the first.

    ``info["mesh_limit"]``: the estimated chord error of the mesh (``meshlimit``), over all of it
    and over the facets the solid follows without a surface their vertices vouch for;
    ``target_mm`` (default: twice the fit tolerance) is what its shares refer to."""
    cancel = cancel_check or (lambda: None)
    t0 = time.perf_counter()

    def network(first=None):  # the second starts from the first one's groups
        reg = find_regions(V, T, fit_tol_mm=fit_tol_mm, facet_cap_mm=facet_cap_mm,
                           cancel_check=cancel, freeform=freeform,
                           select_from=first)  # fmt: skip
        out = _assembled(V, T, reg, fit_tol_mm=fit_tol_mm, sew_tol_mm=sew_tol_mm,
                         facet_cap_mm=facet_cap_mm, freeform=freeform,
                         target_mm=target_mm or 2.0 * fit_tol_mm)  # fmt: skip
        return reg, out

    first, (handle, info, model) = network()
    if select and freeform and _rank(info) < COMPLETE:
        cancel()
        reg, (h2, info2, model2) = network(first)
        ranks = {"segmentation": _rank(info), "selection": _rank(info2)}
        better = (reg.seg.get("global_select") or {}).get("changed") and _rank(info2) > _rank(info)
        if better:
            handle, info, model = h2, info2, model2
        info["alternative_network"] = {
            "ranks": ranks, "used": "selection" if better else "segmentation"}  # fmt: skip
    if handle is None:
        handle = faceted_solid(V, T, origin="mode1")
    info["seconds"] = time.perf_counter() - t0
    return handle, info, model


COMPLETE = 2.0  # rank of a solid whose every face is a fitted surface


def _rank(info: dict[str, Any]) -> float:
    """How complete a reconstruction is: ``COMPLETE`` (every region fitted), else the fitted
    share of the area of a mixed solid (below 1), else 0 (faceted)."""
    if info["level"] in ("analytic", "analytic_freeform"):
        return COMPLETE
    return float(info.get("fitted_area_share", 0.0)) if info["level"] == "mixed" else 0.0


def _assembled(V: np.ndarray, T: np.ndarray, reg, *, fit_tol_mm: float, sew_tol_mm: float,
               facet_cap_mm: float | None, freeform: bool, target_mm: float):  # fmt: skip
    """The solid of one network of regions: ``(solid or None (faceted), info, model)``."""
    table, edge_label, seg, maxres = reg.table, reg.edge_label, reg.seg, reg.max_residual
    cut = edge_label != INTERIOR
    repair = Repair(table, edge_label == SHARP, fit_tol_mm, facet_cap_mm, freeform)
    labels, fits, sorted_out = sort_out(V, T, table, edge_label == SHARP, reg.labels, reg.fits,
                                        tau_mm=fit_tol_mm, cap_mm=facet_cap_mm,
                                        join=repair.surface)  # fmt: skip
    free = [int(r) for r in np.unique(labels) if r not in fits]
    counts: dict[str, int] = {}
    for r in np.unique(labels).tolist():
        k = fits[r][0] if r in fits else FREEFORM
        counts[k] = counts.get(k, 0) + 1
    info: dict[str, Any] = {
        "n_sharp_edges": int(cut.sum()), "segmentation": seg, "region_types": counts,
        "sorted_out": sorted_out,
        "fit_tolerance_mm": fit_tol_mm, "fit_max_residual_mm": maxres,
        "freeform_regions": len(free),
        "freeform_faces": sum(k == BSPLINE for k, _g in fits.values()),
        "freeform_surfaces": [{"region": r, **g["surface"].to_dict()}
                              for r, (k, g) in sorted(fits.items()) if k == BSPLINE],
    }  # fmt: skip

    def chord_error(labels, fits, faces) -> dict[str, Any]:  # ``faces``: the solid's own
        kept = ~np.isin(labels, list(faces))
        limit = mesh_limit(table, edge_label, labels, fits, fit_tol_mm, closed=not kept.any())
        of = {"mesh": None, "kept_facets": kept, "unsupported": kept | ~limit.evident}
        return {name: limit.summary(target_mm, TIERS_MM, facets) for name, facets in of.items()}

    if fits:  # regions without a fit stay faceted: a mixed solid
        fits, info["joint_adjustment"] = harmonize(V, T, labels, fits, tau_mm=fit_tol_mm)
        handle, binfo, fits, free = checked_solid(V, T, labels, fits, free,
                                                  fit_tol_mm=fit_tol_mm, sew_tol_mm=sew_tol_mm,
                                                  facet_cap_mm=facet_cap_mm,
                                                  repair=repair)  # fmt: skip
        labels = labels if repair.labels is None else repair.labels
        info["analytic_build"] = binfo
        info["freeform_regions"] = len(free)
        info["freeform_faces"] = sum(k == BSPLINE for k, _g in fits.values())
        if handle is not None:
            info["mesh_limit"] = chord_error(labels, fits, fits)
        if handle is not None and free:  # partial: not a complete CAD reconstruction
            t = V[T]
            area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
            info.update(level="mixed", fitted_area_share=float(
                area[np.isin(labels, list(fits))].sum() / area.sum()))  # fmt: skip
            return handle, info, None
        if handle is not None:
            info["level"] = "analytic_freeform" if info["freeform_faces"] else "analytic"
            model = {"V": V, "T": T, "labels": labels, "fits": fits,
                     "tri_normals": table.tri_normal,
                     "sharp_share": sharp_shares(table, edge_label == SHARP,
                                                 labels)}  # fmt: skip
            return handle, info, model
    info["level"] = "faceted"
    info["mesh_limit"] = chord_error(reg.labels, reg.fits, {})  # of the whole mesh
    failed = info.get("analytic_build", {}).get("failed", "analytic solid invalid")
    if not fits:
        failed = f"{len(free)} region(s), none with a surface fit"
    elif free:
        failed = f"{len(free)} region(s) without a surface fit; the mixed solid: {failed}"
    info["fallback_reason"] = failed
    return None, info, None


def checked_solid(
    V: np.ndarray,
    T: np.ndarray,
    labels: np.ndarray,
    fits: dict[int, tuple[str, dict]],
    free: list[int],
    *,
    fit_tol_mm: float,
    sew_tol_mm: float,
    facet_cap_mm: float | None = None,
    origin: str = "mode1",
    repair: Repair | None = None,
) -> tuple[ShapeHandle | None, dict[str, Any], dict[int, tuple[str, dict]], list[int]]:
    """Mode 1's solid of fitted regions and its checks (also the Retopology workspace's, report
    34): ``arrangement_solid`` with a region whose face cannot be built demoted to facets and
    retried (at most ``MAX_DEMOTED``), then BRepCheck, S3 (one closed solid, outside out), the
    distance of its faces from the mesh and the volume gap. Regions of ``labels`` in ``free``
    (or without a fit) stay faceted. Returns ``(solid or None, build info, fits kept, free)``;
    a rejected solid's reason is ``info["failed"]``.

    An attempt reports every region whose face cannot be built, and all of them that do not
    touch one another are changed before the next (a neighbour's failure may be the same one).

    Report 36, priority 7 (``repair``, Mode 1): a region whose face cannot be built is first
    given to the neighbours whose surfaces hold it (``repair.dissolve``), else an analytic one
    takes a B-spline of its own within the tolerance (a cone's sector at its apex has no
    regular trimming on the cone, a patch through the same points has one), and only then is
    demoted. Every failure is classified (``failure_class``) in ``info["assembly_feedback"]``
    with the curves of its region that no surface pair can close (``boundary``: proven). The
    Retopology workspace keeps its regions as drawn.

    Report 39, priority 3: a solid that is built but refused (invalid, inside out, away from the
    mesh, of another volume) is taken apart (``blame.suspects``); the regions whose faces carry
    the defect are changed in the same way and the rest is assembled again. The attempts are
    counted against the size of the mesh (``ATTEMPT_WORK``: the same on every machine); the last
    ones demote what fails without trying other surfaces, and a solid still missing then is a
    stop of the computation, not a proof that there is none (``info["stopped"]``)."""
    fits, free = dict(fits), list(free)
    labels = np.asarray(labels).copy()
    demoted: list[int] = []
    most = max(MAX_DEMOTED, int(DEMOTED_SHARE * len(fits)))
    feedback: list[dict[str, Any]] = []
    moved = Moved()
    attempts, last = 0, int(np.clip(ATTEMPT_WORK // max(len(T), 1), *ATTEMPTS))

    def join(r: int, allowed, note: dict[str, Any]) -> bool:
        """Region ``r`` and neighbours of ``allowed`` on one B-spline."""
        nonlocal labels
        got = repair.merge(V, T, labels, fits, r, allowed)
        if got is None:
            return False
        labels, fits[r], gone = got
        for q in gone:
            del fits[q]
        note["action"] = f"one B-spline with {gone}"
        return True

    def change(r: int, why: str, others) -> None:
        """Dissolve region ``r``, else a B-spline with failing neighbours (``others``), of its
        own or with any neighbour but a plane, else demote it."""
        nonlocal labels, free
        kind = fits[r][0]
        note = {"region": r, "kind": kind, "reason": why[:160]}
        feedback.append(note)
        if repair is not None:
            apart = [c.regions for c in network_curves(V, T, labels, fits, delta_mm=fit_tol_mm,
                                                       only=r) if c.status == "incompatible"]
            note.update(failure=failure_class(why, bool(apart)), incompatible_with=[
                a + b - r for a, b in apart])  # fmt: skip
        late = repair is None or attempts > last - LATE
        new = None if late else repair.dissolve(V, T, labels, fits, r)
        if new is not None:
            note["action"] = f"dissolved into {np.unique(new[labels == r]).tolist()}"
            labels = new
            del fits[r]
            return
        if not late and join(r, {q for q in others if q in fits}, note):
            return
        g = None if late or kind == BSPLINE else repair.refit(labels, r)
        if g is not None:
            note["action"] = "B-spline"
            fits[r] = g
            return
        if not late and join(r, {q for q, f in fits.items() if f[0] != "plane"}, note):
            return
        note["action"] = "demoted"
        demoted.append(r)
        del fits[r]
        free = [*free, r]

    # a mixed solid has no facet allowance: its faceted part is the mesh itself, and a fitted face
    # that needs the allowance makes it less accurate than the faceted solid it replaces
    # (measured: ABC parts 0.13-0.38 mm from the true part)
    def bound() -> float:
        return DEVIATION_TOLS * fit_tol_mm + (0.0 if free else (facet_cap_mm or 0.0))

    off: dict[int, tuple] = {}  # per region: its fit, its size and its ``off_triangles``
    while True:  # the regions whose faces cannot be built are changed, then all is retried
        if free and repair is not None:
            # a surface that leaves its own triangles by more than the bound has no face within
            # it: the region is faceted before anything is built with it
            for r in sorted(fits):
                tris, was = T[labels == r], off.get(r)
                if was is None or was[0] is not fits[r] or was[1] != len(tris):
                    off[r] = (fits[r], len(tris), off_triangles(V, tris, fits[r]))
                if (gap := off[r][2]) > bound() and len(fits) > 1:
                    feedback.append({
                        "region": r, "kind": fits[r][0], "failure": "mesh_chord",
                        "reason": f"its surface lies {gap:.3g} mm from its own triangles "
                                  f"(at most {bound():.3g} mm)",
                        "incompatible_with": [], "action": "demoted"})  # fmt: skip
                    demoted.append(r)
                    free.append(r)
                    del fits[r]
                    most += 1  # known before anything was tried
        try:
            handle, ainfo = arrangement_solid(V, T, labels, fits, tol_mm=fit_tol_mm,
                                              sew_tolerance_mm=sew_tol_mm,
                                              origin=origin, moved=moved)  # fmt: skip
            binfo = {**ainfo.get("labels", {}), "method": ainfo.get("method"),
                     "arrangement_rejected": ainfo.get("arrangement_rejected")}  # fmt: skip
        except (ValueError, RuntimeError, IndexError, ReShapeError) as exc:  # faceted
            msg = exc.issue.message if isinstance(exc, ReShapeError) else str(exc)
            handle, binfo = None, {"failed": f"{type(exc).__name__}: {msg}"}
        failing = dict(binfo.get("failed_regions") or {})
        if handle is None and not failing and binfo.get("failed_region") is not None:
            failing = {int(binfo["failed_region"]): binfo.get("failed", "")}
        if handle is not None:  # built: is it the part?
            binfo.update(solid_defect(handle, V, T, bound()))
            if "failed" not in binfo:
                break
            # not every surface is given up for it: the faces that carry the defect answer
            failing = suspects(handle, V, T, labels, sorted(fits), bound()) if repair else {}
            feedback.append({"solid": binfo["failed"], "suspects": sorted(failing)})
            handle = None
        if not failing or len(demoted) >= most or len(fits) < 2:
            break
        attempts += 1
        if attempts >= last:
            binfo["stopped"] = f"work budget: {attempts} attempts on {len(T)} triangles"
            break
        beside = neighbour_regions(T, labels)
        settled: set[int] = set()  # the regions a change of this attempt touched
        for q, why in failing.items():
            if (q in settled or q not in fits
                    or len(demoted) >= most or len(fits) < 2):  # fmt: skip
                continue
            settled |= {q} | beside.get(q, set())
            change(q, str(why), set(failing) - {q})
    if handle is not None:  # edges and vertices state the distances proven of them, no more or less
        handle, binfo["tolerances"] = stated(handle, max_pieces=STATED_PIECES)
    if repair is not None:
        repair.labels = labels
    binfo["demoted_regions"] = demoted
    binfo["assembly_feedback"] = feedback
    return handle, binfo, fits, free


def solid_defect(handle: ShapeHandle, V: np.ndarray, T: np.ndarray, bound: float) -> dict[str, Any]:
    """What was measured of a built solid and, under ``failed``, the first thing that keeps it
    from being the meshed part within ``bound`` (mm)."""
    if not analyzer_report(handle).valid:
        return {"failed": "the analytic solid is not valid (BRepCheck)"}
    # S3: one closed solid, a far point outside it (not inside out or folded through itself,
    # which BRepCheck does not see)
    so = solid_report(handle)
    if not (so.n_solids == 1 and all(so.shells_closed) and so.far_point_outside):
        return {"failed": "the analytic solid is not one closed solid with its outside out"}
    try:
        dev = mesh_distance(handle, V, T, DEVIATION_SHARE * bound)
    except ReShapeError as exc:  # a face without a tessellation is no usable face
        return {"failed": f"the solid cannot be tessellated: {exc.issue.message}",
                "mesh_distance_mm": float("inf")}  # fmt: skip
    if dev > bound:  # a face extends past what its region's points hold
        return {"failed": f"the analytic solid is {dev:.3g} mm from the mesh (at most "
                          f"{bound:.3g} mm)", "mesh_distance_mm": dev}  # fmt: skip
    # and holds all of it: a face that misses a strip of its region is still within ``AREA_REL``
    # and on the mesh; the volumes differ by more than the mesh's area times the bound
    dv, allow = volume_gap(handle, V, T), mesh_area(V, T) * bound
    out: dict[str, Any] = {"mesh_distance_mm": dev, "volume_gap_mm3": dv}
    if dv > allow:
        out["failed"] = (f"the analytic solid's volume differs from the mesh's by {dv:.4g} mm^3 "
                         f"(at most {allow:.4g})")  # fmt: skip
    return out


def neighbour_regions(T: np.ndarray, labels: np.ndarray) -> dict[int, set[int]]:
    """The regions across the edges of each region."""
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    lab = np.tile(labels, 3)
    order = np.lexsort(e.T)
    e, lab = e[order], lab[order]
    same = (e[1:] == e[:-1]).all(axis=1) & (lab[1:] != lab[:-1])
    out: dict[int, set[int]] = {}
    for a, b in np.unique(np.column_stack([lab[1:][same], lab[:-1][same]]), axis=0).tolist():
        out.setdefault(a, set()).add(b)
        out.setdefault(b, set()).add(a)
    return out


def failure_class(msg: str, proven: bool = False) -> str:
    """``incompatible``: proven, two of the network's surfaces have no common curve where the
    region needs its edge (``boundary.no_common_point``); ``numerical``: OpenCascade raised
    while building, no evidence about the surfaces; ``unresolved``: what was built is not the
    region (a wire, a face's area), and nothing shows that no such face exists."""
    if proven:
        return "incompatible"
    numerical = "Error" in msg or "Standard_" in msg or msg.startswith("edges of")
    return "numerical" if numerical else "unresolved"


def chord_cap(sagitta_mm: float) -> float:
    """Mode 1's bound of the chord error of a mesh's facets (``fits.facet_ok``'s ``cap``) from
    its sagitta estimate (``mesh.stl``: ``StlMesh.sagitta_mm``, ``mesh_sagitta``)."""
    return 2.0 * sagitta_mm + 1e-4


# regions a mixed solid may leave faceted because their face failed: this many, or this share of
# the fitted ones on a part with many (ABC 2562: 20 pieces of one freeform face in 87 regions)
MAX_DEMOTED, DEMOTED_SHARE = 8, 0.35
# attempts to assemble one part: this many triangles built in all (300 000 are some minutes), within
# these limits; the last ``LATE`` changes only demote
ATTEMPT_WORK, ATTEMPTS, LATE = 300_000, (5, 14), 2
STATED_PIECES = 60_000  # polynomial pieces of edges examined for their stated tolerances
DEVIATION_TOLS = 4.0  # the analytic solid within this many fit tolerances (+ the facet cap)
DEVIATION_SAMPLES = 20_000
DEVIATION_SHARE = 0.1  # the sample tessellation's deflection, share of the bound


def mesh_area(V: np.ndarray, T: np.ndarray) -> float:
    t = V[T]
    return 0.5 * float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())


def volume_gap(handle: ShapeHandle, V: np.ndarray, T: np.ndarray) -> float:
    """``|volume of the solid - volume of the closed mesh|`` (mm^3)."""
    from ..kernel.queries import volume

    t = V[T]
    mesh = float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum()) / 6.0
    return abs(abs(volume(handle, 1e-6)) - abs(mesh))


def mesh_distance(handle: ShapeHandle, V: np.ndarray, T: np.ndarray,
                  deflection_mm: float) -> float:  # fmt: skip
    """Largest distance from the solid's faces to the mesh, from above: about
    ``DEVIATION_SAMPLES`` points of its faces' tessellation at ``deflection_mm`` (each within
    that of its face; the exact nearest triangle) plus the deflection. Every vertex of a region
    within the tolerance of its surface does not make the face built on it lie on the mesh: a
    B-spline fitted to a region, trimmed by its boundary, can reach where no point held it."""
    from ..kernel.sampling import tessellation_points
    from ..validation.field import signed_distance_to_mesh

    area = mesh_area(V, T)
    P = tessellation_points(handle, max(np.sqrt(area / DEVIATION_SAMPLES), 1e-3), deflection_mm)[0]
    if not len(P):
        return 0.0
    return float(np.abs(signed_distance_to_mesh(P, V, T)).max()) + deflection_mm


def design_intent(
    model: dict[str, Any],
    as_is: ShapeHandle,
    *,
    fit_tol_mm: float,
    target_mm: float,
    sew_tol_mm: float,
    spacing_mm: float,
) -> tuple[ShapeHandle | None, Any, dict[str, Any]]:
    """Constrained model of an analytic reconstruction (``recon.intent``), rebuilt and verified
    against the As-Is solid: ``(solid or None, FeatureGraph, info)``. The solid is returned only
    when it is valid and within ``target_mm`` of the As-Is solid both ways (sampled)."""
    V, T, labels = model["V"], model["T"], model["labels"]
    face_ids = {r: f"region:{r + 1}" for r in model["fits"]}
    new, rels, feats = infer_intent(
        V,
        T,
        labels,
        model["fits"],
        model["tri_normals"],
        model["sharp_share"],
        face_ids,
        fit_tol_mm=fit_tol_mm,
    )
    info: dict[str, Any] = {"relations_accepted": sum(r["accepted"] for r in rels),
                            "relations_rejected": sum(not r["accepted"] for r in rels)}  # fmt: skip
    solid = None
    if info["relations_accepted"]:
        try:
            solid, _ = analytic_solid(V, T, labels, new, sew_tolerance_mm=sew_tol_mm,
                                      origin="mode1_intent")  # fmt: skip
        except ValueError, RuntimeError:
            solid = None
    if solid is None:
        solid_ok, dist = False, None
        reason = "no accepted relation" if not info["relations_accepted"] else "rebuild failed"
    else:
        dist = solid_distance(as_is, solid, spacing_mm)
        solid_ok = analyzer_report(solid).valid and dist <= target_mm
        reason = "" if solid_ok else f"replay deviates {dist:.3g} mm from the As-Is solid"
    replay = {"method": "the constrained faces rebuilt on the mesh topology and compared with "
                        "the As-Is solid (area samples both ways, exact B-Rep distance)",
              "distance_mm": dist, "verified": solid_ok, "reason": reason}  # fmt: skip
    graph = to_graph(rels, feats, solid_ok, "R3" if solid_ok else "R2", replay)
    info.update(replay=replay, n_features=len(feats))
    return (solid if solid_ok else None), graph, info


def solid_distance(a: ShapeHandle, b: ShapeHandle, spacing_mm: float) -> float:
    """Largest distance of area samples of each solid to the other (exact at the samples)."""
    rng = np.random.default_rng(0)

    def sub(P):
        return P[rng.choice(len(P), 20000, replace=False)] if len(P) > 20000 else P

    d1 = BRepDistance(b).distance(sub(area_samples(a, spacing_mm)[0])).distance
    d2 = BRepDistance(a).distance(sub(area_samples(b, spacing_mm)[0])).distance
    return float(max(d1.max(), d2.max()))


def solid_checks(handle: ShapeHandle, *, si_time_cap_s: float = 90.0) -> list[dict[str, Any]]:
    """S1-S4 of a solid without a reference: id, name, status (pass/fail/inconclusive), details.
    S4: exact (reports 35, 37); the frozen sampled rule, within ``si_time_cap_s``, only for what
    that leaves open (``validation.planar_si.absolute_s4``)."""
    out = []
    an = analyzer_report(handle)
    out.append({"id": "S1", "name": "kernel validity (BRepCheck)",
                "status": "pass" if an.valid else "fail",
                "details": {"statuses": {k: list(v)
                                         for k, v in list(an.statuses.items())[:20]}}})  # fmt: skip
    cl = closure_report(handle)
    closed = not cl.free_edges and not cl.non_manifold_edges
    out.append({"id": "S2", "name": "closed shell", "status": "pass" if closed else "fail",
                "details": {"free_edges": len(cl.free_edges),
                            "non_manifold_edges": len(cl.non_manifold_edges)}})  # fmt: skip
    so = solid_report(handle)
    one = so.n_solids == 1 and all(so.shells_closed) and so.far_point_outside
    out.append({"id": "S3", "name": "one solid", "status": "pass" if one else "fail",
                "details": {"n_solids": so.n_solids, "n_shells": so.n_shells}})  # fmt: skip
    si = absolute_s4(handle, time_cap_s=si_time_cap_s)
    st = {CLEAR: "pass", INTERSECTING: "fail"}.get(si["verdict"], "inconclusive")
    out.append({"id": "S4", "status": st, "details": si,
                "name": "no self-interference (absolute: exact stages; what they leave open by "
                        "the frozen sampled rule)"})  # fmt: skip
    return out


__all__ = ["checked_solid", "chord_cap", "design_intent", "reconstruct", "solid_checks",
           "solid_distance"]
