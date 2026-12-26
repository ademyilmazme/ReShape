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
merged is the result (R1 only), labelled as such.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from functools import partial
from itertools import count
from typing import Any

import numpy as np

from ..core.errors import Cancelled, ReShapeError
from ..core.tolerance import TIERS_MM
from ..kernel import BRepDistance, ShapeHandle, analyzer_report
from ..kernel.arrangement import arrangement_solid
from ..kernel.build import faceted_solid
from ..kernel.facets import MOST_FACETS
from ..kernel.sampling import area_samples
from ..kernel.stated import stated
from ..kernel.tangency import Moved
from .accept import (
    DEVIATION_SHARE,
    Finding,
    beyond_chords,
    chord_room,
    edge_spans,
    examine,
    mesh_distance,
    off_the_mesh,
)
from .blame import failure_class, off_triangles, suspects
from .boundary import neighbour_regions, network_curves
from .checks import solid_checks
from .edges import INTERIOR, SHARP
from .follow import excess, follow, strays
from .gaps import WALL
from .harmonize import harmonize
from .intent import infer_intent, sharp_shares, to_graph
from .meshgraph import members
from .meshlimit import evident, mesh_limit
from .misfit import misfit
from .ranking import rank, settled
from .regions import find_regions, region_surfaces
from .repair import Repair
from .segment import BSPLINE
from .skins import skins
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
    when that does not become a complete solid without an edge gap proven above ``target_mm``
    (``ranking.settled``), the one of least description length made from it (``selection``); the
    better one is kept (``rank``). ``select=False``: only the first.

    ``info["mesh_limit"]``: the estimated chord error of the mesh (``meshlimit``), over all of it
    and over the facets the solid follows without a surface their vertices vouch for;
    ``target_mm`` (default: twice the fit tolerance) is what its shares refer to; and the share of
    the area where the chords of the facets do not explain a distance from them above it.

    No solid is assembled of more than ``MOST_FACETS`` flat faces, the facets without a surface:
    that of a turbine blade of 1.9 million triangles, 750 000 of them without one, had no end. The
    solid is then ``None`` and ``info["flat_faces"]`` how many it would take."""
    cancel, target_mm = cancel_check or (lambda: None), target_mm or 2.0 * fit_tol_mm
    t0 = time.perf_counter()

    def network(first=None):  # the second starts from the first one's groups
        reg = find_regions(V, T, fit_tol_mm=fit_tol_mm, facet_cap_mm=facet_cap_mm,
                           cancel_check=cancel, freeform=freeform,
                           select_from=first)  # fmt: skip
        if first is not None and not (reg.seg.get("global_select") or {}).get("changed"):
            return reg, None  # the same regions fail for the same reasons
        out = _assembled(V, T, reg, fit_tol_mm=fit_tol_mm, sew_tol_mm=sew_tol_mm,
                         facet_cap_mm=facet_cap_mm, freeform=freeform,
                         target_mm=target_mm)  # fmt: skip
        return reg, out

    first, (handle, info, model) = network()
    mine = rank(info, target_mm)
    if select and freeform and not settled(mine, len(T)) and "flat_faces" not in info:
        cancel()
        second, note = network(first)[1], {"used": "segmentation"}
        if second is not None:
            other = rank(second[1], target_mm)
            note["ranks"] = {"segmentation": list(mine), "selection": list(other)}
            if other > mine:
                (handle, info, model), note["used"] = second, "selection"
        info["alternative_network"] = note
    if handle is None and len(T) > MOST_FACETS:
        info.setdefault("flat_faces", len(T))
    elif handle is None:
        handle = faceted_solid(V, T, origin="mode1")
    info["seconds"] = time.perf_counter() - t0
    return handle, info, model


def _assembled(V: np.ndarray, T: np.ndarray, reg, *, fit_tol_mm: float, sew_tol_mm: float,
               facet_cap_mm: float | None, freeform: bool, target_mm: float):  # fmt: skip
    """The solid of one network of regions: ``(solid or None (faceted), info, model)``."""
    table, edge_label, seg = reg.table, reg.edge_label, reg.seg
    cut = edge_label != INTERIOR
    repair = Repair(table, edge_label == SHARP, fit_tol_mm, facet_cap_mm, freeform)
    labels, fits, sorted_out = sort_out(V, T, table, edge_label == SHARP, reg.labels, reg.fits,
                                        tau_mm=fit_tol_mm, cap_mm=facet_cap_mm,
                                        sew_mm=sew_tol_mm, join=repair.surface)  # fmt: skip
    free = [int(r) for r in np.unique(labels) if r not in fits]
    info: dict[str, Any] = {
        "n_sharp_edges": int(cut.sum()), "segmentation": seg, "sorted_out": sorted_out,
        "fit_tolerance_mm": fit_tol_mm, "without_surface": free,
        **region_surfaces(V, T, labels, fits),
    }  # fmt: skip

    flat = int(np.isin(labels, free).sum())

    def chord_error(labels, fits, faces) -> dict[str, Any]:  # ``faces``: the solid's own
        kept = ~np.isin(labels, list(faces))
        limit = mesh_limit(table, edge_label, labels, fits, fit_tol_mm, closed=not kept.any())
        of = {"mesh": None, "kept_facets": kept, "unsupported": kept | ~limit.evident}
        return {name: limit.summary(target_mm, TIERS_MM, facets) for name, facets in of.items()
                } | {"strips_as_chamfers": limit.chamfers if faces else 0}  # fmt: skip

    if flat > MOST_FACETS:
        info["flat_faces"] = flat
    elif fits:  # regions without a fit stay faceted: a mixed solid
        fits, info["joint_adjustment"] = harmonize(V, T, labels, fits, tau_mm=fit_tol_mm)
        handle, binfo, fits, free = checked_solid(V, T, labels, fits, free,
                                                  fit_tol_mm=fit_tol_mm, sew_tol_mm=sew_tol_mm,
                                                  facet_cap_mm=facet_cap_mm,
                                                  repair=repair)  # fmt: skip
        labels = labels if repair.labels is None else repair.labels
        info["analytic_build"] = binfo
        if handle is None and "flat_faces" in binfo:  # (regions given up on the way)
            info["flat_faces"] = binfo["flat_faces"]
        if handle is not None:  # (its regions, not those the assembly started from)
            info.update(region_surfaces(V, T, labels, fits))
            info["mesh_limit"] = {**chord_error(labels, fits, fits),
                                  "beyond_chords_share": binfo["beyond_chords_share"]}  # fmt: skip
        if handle is not None and free:  # partial: not a complete CAD reconstruction
            t = V[T]
            area = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
            info.update(level="mixed", fitted_area_share=float(
                area[np.isin(labels, list(fits))].sum() / area.sum()))  # fmt: skip
            return handle, info, None
        if handle is not None:
            info["level"] = "analytic_freeform" if info["freeform_faces"] else "analytic"
            model = {"V": V, "T": T, "labels": labels, "fits": fits,
                     "tri_normals": table.tri_normal, "facet_cap_mm": facet_cap_mm,
                     "edge_gap_mm": binfo["edge_gap_mm"],
                     "sharp_share": sharp_shares(table, edge_label == SHARP,
                                                 labels)}  # fmt: skip
            return handle, info, model
    info["level"] = "faceted"
    info["mesh_limit"] = chord_error(reg.labels, reg.fits, {})  # of the whole mesh
    failed = info.get("analytic_build", {}).get("failed", "analytic solid invalid")
    if not fits:
        failed = f"{len(free)} region(s), none with a surface fit"
    elif "flat_faces" in info:
        failed = f"{len(free)} region(s) without a surface, of {info['flat_faces']} triangles"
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
    most: int | None = None,
) -> tuple[ShapeHandle | None, dict[str, Any], dict[int, tuple[str, dict]], list[int]]:
    """Mode 1's solid of fitted regions and its checks (also the Retopology workspace's, report
    34): ``arrangement_solid`` with a region whose face cannot be built demoted to facets and
    retried (at most ``most`` of them, ``MAX_DEMOTED`` or a share by default; 0: a solid on all its
    surfaces or none), then whether it is the part (``accept.examine``: BRepCheck, S3, the
    distances both ways, the volumes, its edges). Regions of ``labels`` in ``free``
    (or without a fit) stay faceted. Returns ``(solid or None, build info, fits kept, free)``;
    a rejected solid's reason is ``info["failed"]``.

    An attempt reports every region whose face cannot be built, and all of them that do not
    touch one another are changed before the next (a neighbour's failure may be the same one).

    Report 36, priority 7 (``repair``): a region whose face cannot be built is first
    given to the neighbours whose surfaces hold it (``repair.dissolve``), else an analytic one
    takes a B-spline of its own within the tolerance (a cone's sector at its apex has no
    regular trimming on the cone, a patch through the same points has one), and only then is
    demoted. Every failure is classified (``failure_class``) in ``info["assembly_feedback"]``
    with the curves of its region that no surface pair can close (``boundary``: proven). The
    Retopology workspace allows these changes only of regions the user left to it
    (``retopo.build.Allowed``).

    Report 39, priority 3: a solid that is built but refused (invalid, inside out, away from the
    mesh, of another volume) is taken apart (``blame.suspects``); the regions whose faces carry
    the defect are changed in the same way and the rest is assembled again. The attempts are
    counted against the size of the mesh (``ATTEMPT_WORK``: the same on every machine); the last
    ones demote what fails without trying other surfaces, and a solid still missing then is a
    stop of the computation, not a proof that there is none (``info["stopped"]``). In a large
    network an attempt makes only what has changed, so one that fails for a ``FEW`` triangles is
    not counted (the assembly of a turbine blade ended with one triangle missing).

    A solid with nothing against it is built once more with its freeform faces corrected to follow
    their edges (``follow``), and the one with the smaller gap is taken (``info["followed"]``). One
    with an edge proven farther from one of its faces than the target (twice ``fit_tol_mm``) is
    the part with a gap. Its regions are changed in the same way; a complete solid gives one of
    them up for it only when no other change is left. Any solid without such a gap comes before
    it, faceted regions or not; between two with a gap the complete one is taken, then that with
    fewer faceted regions, then that with the smaller gap. It stays in ``info["edge_gap_mm"]``:
    the edge states it as its tolerance, and the solid is refused by S6 (``pipeline.mode1``)."""
    fits, free = dict(fits), list(free)
    labels = np.asarray(labels).copy()
    demoted: list[int] = []
    most = max(MAX_DEMOTED, int(DEMOTED_SHARE * len(fits))) if most is None else most
    feedback: list[dict[str, Any]] = []
    moved, exact = Moved(), misfit(V, T, labels, fits, fit_tol_mm).exact
    if exact:  # its vertices are points of the part's own corners and edges
        moved.sagitta_mm = 0.5 * (facet_cap_mm or 0.0)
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

    def noted(r: int, why: str) -> dict[str, Any]:
        """What the report says of region ``r``, to blame for a failure of this attempt."""
        around = network_curves(V, T, labels, fits, delta_mm=fit_tol_mm, only=r)
        apart = [sum(c.regions) - r for c in around if c.status == "incompatible"]
        feedback.append({"region": r, "kind": fits[r][0], "reason": why[:160], "attempt": now,
                         "failure": failure_class(why, bool(apart)), "incompatible_with": apart,
                         "action": "kept"})  # fmt: skip
        return feedback[-1]

    def large(r: int) -> bool:  # a wall with the surface its group was given
        return r in fits and fits[r][0] == BSPLINE and np.count_nonzero(labels == r) > WALL

    def change(r: int, why: str, others, demote: bool, tried: bool) -> bool:
        """Dissolve region ``r``, else a B-spline with failing neighbours (``others``), of its
        own or with any neighbour but a plane (unless that was ``tried``), else (``demote``)
        demote it. Was it changed?"""
        nonlocal labels, free
        kind, note = fits[r][0], noted(r, why)
        # (a wall is on no neighbour's surface, and a new one of its own takes minutes)
        late = tried or repair is None or attempts > last - LATE or large(r)
        new = None if late else repair.dissolve(V, T, labels, fits, r)
        if new is not None:
            note["action"] = f"dissolved into {np.unique(new[labels == r]).tolist()}"
            labels = new
            del fits[r]
            return True
        if not late and join(r, {q for q in others if q in fits}, note):
            return True
        g = None if late or kind == BSPLINE else repair.refit(labels, r)
        if g is not None:
            note["action"] = "B-spline"
            fits[r] = g
            return True
        if not late and join(r, {q for q, f in fits.items() if f[0] != "plane"}, note):
            return True
        if not demote:
            return False
        note["action"] = "demoted"
        demoted.append(r)
        del fits[r]
        free = [*free, r]
        return True

    # a mixed solid has no facet allowance: its faceted part is the mesh itself, and a fitted face
    # that needs the allowance makes it less accurate than the faceted solid it replaces
    # (measured: ABC parts 0.13-0.38 mm from the true part), unless its vertices vouch for it
    def bound() -> float:
        return DEVIATION_TOLS * fit_tol_mm + (0.0 if free else (facet_cap_mm or 0.0))

    # per region: its fit and triangles, ``off_triangles`` of them, ``evident``
    off: dict[int, tuple] = {}

    def limits() -> np.ndarray:
        """Per triangle, how far the solid may be from it. A surface that leaves its own
        triangles by more than ``bound`` has no face within it: its region is faceted before
        anything is built with it. One that its vertices vouch for is the part's, and what the
        facets cut off it comes on top (``accept.chord_room``)."""
        nonlocal free, most
        room, tris_of, near = {}, members(labels, fits), DEVIATION_TOLS * fit_tol_mm
        for r in sorted(fits):
            tris, was = tris_of[r], off.get(r)
            if was is None or was[0] is not fits[r] or not np.array_equal(was[1], tris):
                sure = evident(*fits[r], V[np.unique(T[tris])], fit_tol_mm)  # (its chord counts)
                gap, new = 0.0, tris
                if (len(tris) > WALL and not sure and was is not None and was[0] is fits[r]
                        and was[2] <= near):  # fmt: skip
                    gap, new = was[2], np.setdiff1d(tris, was[1])  # (the others are near)
                if len(new):
                    gap = max(gap, off_triangles(V, T[new], fits[r], None if sure else near))
                off[r] = (fits[r], tris, gap, sure)
            gap, sure = off[r][2:]
            if sure:
                room[r] = gap
            elif free and repair is not None and gap > bound() and len(fits) > 1:
                feedback.append({
                    "region": r, "kind": fits[r][0], "failure": "mesh_chord", "attempt": now,
                    "reason": f"its surface lies {gap:.3g} mm from its own triangles "
                              f"(at most {bound():.3g} mm)",
                    "incompatible_with": [], "action": "demoted"})  # fmt: skip
                demoted.append(r)
                free = [*free, r]
                del fits[r]
                most += 1  # known before anything was tried
        return np.maximum(bound(), near + chord_room(T, labels, room))

    def build(surfaces: dict[int, tuple[str, dict]]):
        try:
            handle, ainfo = arrangement_solid(V, T, labels, surfaces, tol_mm=fit_tol_mm,
                                              sew_tolerance_mm=sew_tol_mm,
                                              origin=origin, moved=moved)  # fmt: skip
        except Cancelled:
            raise
        except (ValueError, RuntimeError, IndexError, ReShapeError) as exc:  # faceted
            msg = exc.issue.message if isinstance(exc, ReShapeError) else str(exc)
            return None, {"failed": f"{type(exc).__name__}: {msg}"}
        return handle, {**ainfo.get("labels", {}), "method": ainfo.get("method"),
                        "arrangement_rejected": ainfo.get("arrangement_rejected")}  # fmt: skip

    def looked(handle: ShapeHandle) -> Finding:
        """Is it the part? (Of a large mesh, but for the skins that no face can have.)"""
        skin = [partial(skins, V, T, labels, fits, fit_tol_mm)] if len(T) > MOST_FACETS else []
        return examine(handle, V, T, limit, 2.0 * fit_tol_mm, *skin)

    def followed(handle: ShapeHandle, binfo: dict[str, Any], seen: Finding):
        """The solid on the same corners and edges with freeform faces that follow these, if it
        is the part as well and its edges are closer to their faces; else the one given. One
        without a gap is not given up for one farther from the mesh (as ``examine`` measured
        both, within the deflection it samples them at). A large network is built twice more only
        for a gap: that takes as long as all its attempts."""
        nonlocal fits
        if (moved.many and not seen.loose
                or not strays(handle, seen.spans[0], V, T, labels, fits, fit_tol_mm)):  # fmt: skip
            return handle, binfo, seen
        gap, over = seen.measured["edge_gap_mm"], excess(seen.spans[0], fit_tol_mm)
        off = off_the_mesh(seen) + DEVIATION_SHARE * float(limit.min())
        tries: list[dict[str, Any]] = []
        for own in (False, True) if exact else (True,):  # the mesh's edges, else the solid's
            moved.by_mesh = not own
            note = {"used": False, "edge_gap_before_mm": gap,
                    "skeleton": "the solid's" if own else "the mesh's"}  # fmt: skip
            tries.append(note)
            frame, uses = handle, seen.spans[0]
            if len(tries) > 1 or not own:  # (else it is the last one that was built)
                frame, ginfo = build(fits)
                if frame is None:
                    note["refused"] = ginfo.get("failed")
                    continue
                uses = edge_spans(frame, T)[0]
            new, note["surfaces"] = follow(
                frame, uses, V, T, labels, fits, tol_mm=fit_tol_mm, chord_mm=facet_cap_mm or 0.0,
                exact=exact)  # fmt: skip
            if all(new[r] is fits[r] for r in new):
                note["refused"] = "no surface can follow its edges"
                continue
            moved.keep()
            got, ginfo = build(new)
            moved.keep(False)
            if got is None:
                note["refused"] = ginfo.get("failed")
                continue
            check = looked(got)
            if check.failed is not None:
                note["refused"] = check.failed
            elif (check.measured["edge_gap_mm"] > gap
                    or excess(check.spans[0], fit_tol_mm) >= over):  # fmt: skip
                note["refused"] = "its edges are no closer to its faces"
            elif gap <= 2.0 * fit_tol_mm and (far := off_the_mesh(check)) > off:
                note["refused"] = f"it is {far:.3g} mm from the mesh, not {off_the_mesh(seen):.3g}"
            else:
                note["used"], fits = True, new
                handle, binfo, seen = got, {**ginfo, **check.measured}, check
                break
        moved.by_mesh = False
        binfo["followed"] = {**tries[-1], "before": tries[:-1]}
        return handle, binfo, seen

    # the part with a gap: how much is faceted, the gap; all of it; the number of its attempt
    best: tuple | None = None
    seen = Finding({})
    for now in count():  # the regions whose faces cannot be built are changed, then all is retried
        limit = limits()
        flat = len(T) - np.count_nonzero(np.isin(labels, list(fits)))
        if flat > MOST_FACETS:
            handle, failing = None, {}
            binfo = {"failed": f"{flat} triangles without a surface", "flat_faces": flat}
            break
        handle, binfo = build(fits)
        failing = dict(binfo.get("failed_regions") or binfo.get("changed_regions") or {})
        if handle is None and not failing and binfo.get("failed_region") is not None:
            failing = {int(binfo["failed_region"]): binfo.get("failed", "")}
        # (two regions fail for one edge between them: the smaller one is changed for it)
        failing = dict(sorted(failing.items(), key=lambda x: int((labels == x[0]).sum())))
        few = handle is None and moved.many and np.isin(labels, [*failing]).sum() <= FEW * len(T)
        if handle is not None:  # built: is it the part?
            seen = looked(handle)
            binfo.update(seen.measured)
            if seen.failed is None:
                handle, binfo, seen = followed(handle, binfo, seen)
                rank = (bool(seen.loose), len(free), binfo["edge_gap_mm"] if seen.loose else 0.0)
                binfo["beyond_chords_share"] = beyond_chords(
                    V, T, seen, limit, limit - DEVIATION_TOLS * fit_tol_mm, 2.0 * fit_tol_mm)
                if best is None or rank < best[0]:
                    best = (rank, (handle, binfo, labels, dict(fits), free, list(demoted), seen),
                            now)  # fmt: skip
                if not seen.loose:
                    break
            # not every surface is given up for it: the faces that carry the defect answer
            failing = suspects(handle, V, T, labels, sorted(fits), limit, seen.missed, seen.loose)
            sound = seen.loose or np.isfinite(seen.measured.get("mesh_distance_mm", np.inf))
            feedback.append({"solid": seen.failed or "an edge leaves its face by more than the "
                             "target", "kind": "fitting" if sound else "realization",
                             "attempt": now, "suspects": sorted(failing)})  # fmt: skip
            if seen.failed is not None:
                binfo["failed"] = seen.failed
            handle = None
        if not failing or len(demoted) >= most or len(fits) < 2:
            break
        attempts += not (binfo.get("no_surface") or few)  # (these take little time)
        if attempts >= last or now + 1 >= ATTEMPTS[1]:
            binfo["stopped"] = f"work budget: {now + 1} attempts on {len(T)} triangles"
            break
        # (a wall last: what failed beside it, or far from it, may be why)
        failing = dict(sorted(failing.items(), key=lambda x: large(x[0])))
        beside, whole = neighbour_regions(T, labels), best is not None and not free
        settled: set[int] = set()  # the regions a change of this attempt touched
        for demote in (False, True) if whole else (True,):  # (a complete solid: last of all)
            for q, why in failing.items() if not settled else ():
                if (q in settled or q not in fits or len(demoted) >= most or len(fits) < 2
                        or (settled and large(q))):  # fmt: skip
                    continue
                if change(q, str(why), set(failing) - {q}, demote, tried=demote and whole):
                    settled |= {q} | beside.get(q, set())
        if not settled:
            failing = {}  # (each has its note)
            break
    if best is None or best[2] == now:  # nothing was tried for these any more
        for r in [q for q in failing if q in fits]:
            noted(r, str(failing[r]))
    if best is not None:
        ended = binfo.get("failed")  # an attempt after the one that is delivered
        handle, binfo, labels, fits, free, demoted, seen = best[1]
        binfo.update(attempt=best[2], ended_with=ended)
        # edges and vertices state the distances proven of them, no more or less
        handle, binfo["tolerances"] = stated(handle, spans=seen.spans)
    if repair is not None:
        repair.labels = labels
    binfo["demoted_regions"] = demoted
    binfo["assembly_feedback"] = feedback
    return handle, binfo, fits, free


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
FEW = 1e-3  # of the triangles: an attempt of a large network that fails for them is not counted
DEVIATION_TOLS = 4.0  # the analytic solid within this many fit tolerances (+ the facet cap)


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
    against the As-Is solid: ``(solid or None, FeatureGraph, info)``.

    It is built as the As-Is solid was (``checked_solid``), from surfaces that were adjusted to one
    another before the relations moved them. A relation may part two of them again that had been
    made to touch. So the solid is returned only when it is valid, within ``target_mm`` of the
    As-Is solid both ways (sampled), and its edges are as close to its faces as those of that one,
    or within ``sew_tol_mm``, the distance that the assembly takes for none. ``info`` then has what
    the report says of a solid (``reconstruction``)."""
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
    solid, solid_ok, dist, gap, reason = None, False, None, None, "no accepted relation"
    room = max(sew_tol_mm, float(model.get("edge_gap_mm", 0.0)))
    if info["relations_accepted"]:
        # (a surface that no relation moved stays the same object: two regions may share it)
        new = {r: f if all(new[r][1][k] is v for k, v in f[1].items()) else new[r]
               for r, f in model["fits"].items()}  # fmt: skip
        try:
            solid, build, kept, _ = checked_solid(
                V, T, labels, new, [], fit_tol_mm=fit_tol_mm, sew_tol_mm=sew_tol_mm, most=0,
                facet_cap_mm=model.get("facet_cap_mm"), origin="mode1_intent")  # fmt: skip
            reason = f"rebuild failed: {build.get('failed', 'no solid')}"[:200]
            if solid is not None:
                gap, dist = build["edge_gap_mm"], solid_distance(as_is, solid, spacing_mm)
                if not analyzer_report(solid).valid:
                    reason = "the rebuilt solid is not valid"
                elif dist > target_mm:
                    reason = f"replay deviates {dist:.3g} mm from the As-Is solid"
                elif gap > room:
                    reason = f"its edges are up to {gap:.3g} mm off its faces (at most {room:.3g})"
                else:
                    solid_ok, reason = True, ""
                    info["reconstruction"] = {"analytic_build": build,
                                              **region_surfaces(V, T, labels, kept)
                                              }  # fmt: skip
        except Cancelled:
            raise
        except (ValueError, RuntimeError, IndexError, ReShapeError) as exc:
            # the As-Is solid stands, whatever the kernel says to the constrained one
            solid_ok, reason = False, f"rebuild failed: {type(exc).__name__}: {exc}"[:200]
    replay = {"method": "the constrained faces rebuilt on the mesh topology and compared with "
                        "the As-Is solid (area samples both ways, exact B-Rep distance)",
              "distance_mm": dist, "edge_gap_mm": gap, "verified": solid_ok,
              "reason": reason}  # fmt: skip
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


__all__ = ["checked_solid", "chord_cap", "design_intent", "mesh_distance", "reconstruct",
           "solid_checks", "solid_distance"]
