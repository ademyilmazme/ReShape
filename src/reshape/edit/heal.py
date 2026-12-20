"""Healing operations of the CAD repair workspace (report 31, section 7), the counterparts of the
usual repair tools of a direct modeller: Simplify (freeform faces as analytic surfaces), Fix
Inexact Edges (edge tolerances from the geometry again), Remove Short Edges and Fill (open loops
closed by new faces). Each returns the edited solid (or ``None``) with an ``EditOutcome`` like
the operations of ``edit.operations``: the change measured both ways, validity, tolerances."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace

import numpy as np

from ..kernel.build import make_surface
from ..kernel.checks import tolerance_report
from ..kernel.edit_graph import face_graph
from ..kernel.edit_heal import (
    canonical_surface,
    drop_short_edges,
    face_departures,
    fill_loops,
    is_freeform,
    recompute_edge_tolerances,
    replace_face_surfaces,
)
from ..kernel.edit_ops import unify_same_domain
from ..kernel.shapes import ShapeHandle
from .operations import EditOutcome, _outcome, _scale, same_faces
from .refit import fit_analytic, region_mesh, region_tessellation
from .select import SHARP_DEG

MAX_SIMPLIFY = 50  # faces simplified one at a time at most (each is a solid rebuild)
GUARD_ROUNDS = 3  # rebuilds of Simplify's batch without the faces that left the tolerance
INEXACT_SHARE = 0.05  # Fix Inexact Edges looks at edges above this share of the tolerance


def _analytic_surfaces(h: ShapeHandle, targets, tol_mm: float) -> tuple[dict, Counter]:
    """Per face of ``targets``: OpenCascade's recognition on its own surface, else Mode 1's
    analytic fit on its tessellation (one tessellation for all); faces with neither are left
    out."""
    out, how = {}, Counter()
    fm = region_tessellation(h, tol_mm)
    for k in targets:
        V, T = region_mesh(h, [k], tol_mm, fm)
        surf, _gap = canonical_surface(h, k, tol_mm, V)
        if surf is not None:
            out[k] = surf
            how["recognised"] += 1
            continue
        fit = fit_analytic(V, T, tol_mm) if len(T) >= 2 else None
        if fit is None:
            continue
        try:  # a fit OpenCascade cannot build (a torus whose tube is wider than its radius)
            out[k] = make_surface(fit.kind, fit.params, fit.points)
        except RuntimeError, ValueError:
            continue
        how["fitted"] += 1
    return out, how


def simplify(h: ShapeHandle, faces=None, tol_mm: float = 0.1
             ) -> tuple[ShapeHandle | None, EditOutcome]:  # fmt: skip
    """Each freeform face of ``faces`` (0-based; default: all) that lies on a plane, cylinder,
    cone, sphere or torus within the tolerance moved onto it, its wires kept: OpenCascade's
    recognition on the face's own surface first (``GeomConvert_SurfToAnaSurf``), else Mode 1's
    analytic fit on its tessellation. All in one rebuild of the solid; if that solid is not
    valid, one face at a time (at most ``MAX_SIMPLIFY``). A face that would move by more than the
    tolerance, or whose edges would need more, keeps its surface (``face_departures``). Then the
    B-spline edges of analytic faces become lines, circles and ellipses where they are within half
    the tolerance of their curves and faces (``kernel.edit_curves``; seam edges stay)."""
    gb = face_graph(h)
    pool = range(gb.n_faces) if faces is None else sorted({int(k) for k in faces})
    targets = [k for k in pool if is_freeform(h, k)]
    op = "simplify"
    if not targets:
        return _outcome(op, h, gb, None, "no freeform face to simplify", [], tol_mm)
    surfaces, how = _analytic_surfaces(h, targets, tol_mm)
    if not surfaces:
        return _outcome(op, h, gb, None, f"no face lies on an analytic surface within "
                                         f"{tol_mm:g} mm", targets, tol_mm)  # fmt: skip
    out, why, kept = replace_face_surfaces(h, surfaces, tol_mm)
    route = "in one rebuild"
    dropped: set[int] = set()
    for _ in range(GUARD_ROUNDS):
        if out is None or len(out.index.faces) != gb.n_faces:
            break
        # a face whose new surface moved it, or whose edges now need more than the tolerance
        # (a parameter curve projected across a periodic surface's seam), keeps its surface;
        # the rest is rebuilt again and checked again
        dep = face_departures(h, out, sorted(surfaces), tol_mm)
        bad = {k for k, (dist, tol) in dep.items() if dist > tol_mm or tol > tol_mm}
        if not bad:
            break
        dropped |= bad
        surfaces = {k: v for k, v in surfaces.items() if k not in bad}
        if not surfaces:
            out, why = None, "no face holds the tolerance on its new surface"
            break
        out, why, kept = replace_face_surfaces(h, surfaces, tol_mm)
    else:
        out, why = None, "faces kept leaving the tolerance on their new surfaces"
    if dropped:
        route += f" ({len(dropped)} faces that left the tolerance kept their surface)"
    if out is None:  # one face spoils the solid: one at a time, by area and centre
        cur, g, route = h, gb, "one at a time"
        sig = {k: np.r_[gb.area[k], gb.centre[k]] for k in surfaces}
        for k0, s in list(sig.items())[:MAX_SIMPLIFY]:
            here = np.flatnonzero(np.abs(np.c_[g.area, g.centre] - s).max(axis=1)
                                  <= _scale(s, g.centre))  # fmt: skip
            if not len(here):
                continue
            k = int(here[0])
            nxt, _why, _k = replace_face_surfaces(cur, {k: surfaces[k0]}, tol_mm)
            if nxt is None or len(nxt.index.faces) != g.n_faces:
                continue
            dist, tol = face_departures(cur, nxt, [k], tol_mm)[k]
            if dist <= tol_mm and tol <= tol_mm:
                cur, g = nxt, face_graph(nxt)
        out = None if cur is h else cur
    if out is None:
        return _outcome(op, h, gb, None, why or "no face could be moved onto its surface",
                        targets, tol_mm)  # fmt: skip
    ga = face_graph(out)
    types = Counter(ga.face_type[k] for k in np.flatnonzero(same_faces(gb, ga) < 0))
    what = (
        f"{sum(types.values())} faces as analytic surfaces ("
        + ", ".join(f"{n} {t}" for t, n in sorted(types.items()))
        + f"), {route}; {len(targets) - sum(types.values())} kept"
    )
    out, edges = _canonical_edges(out, tol_mm)
    if edges.get("converted"):
        what += (f"; {edges['converted']} edges as {edges['line']} lines, {edges['circle']} "
                 f"circles, {edges['ellipse']} ellipses")  # fmt: skip
    return _outcome(op, h, gb, out, "", targets, tol_mm, what, recognised=how["recognised"],
                    fitted=how["fitted"], edges=edges)  # fmt: skip


def _canonical_edges(h: ShapeHandle, tol_mm: float) -> tuple[ShapeHandle, dict]:
    """``h`` with the B-spline edges of its analytic faces as lines, circles and ellipses
    (``kernel.edit_curves``), when that solid is valid, closed and needs no larger tolerance;
    else ``h`` as it is."""
    from ..kernel.checks import analyzer_report, closure_report
    from ..kernel.edit_curves import canonical_edges

    got, info = canonical_edges(h, tol_mm)
    if got is None or not analyzer_report(got).valid or closure_report(got).free_edges:
        return h, {**info, "converted": 0}
    if tolerance_report(got).max_mm > max(tol_mm, tolerance_report(h).max_mm):
        return h, {**info, "converted": 0}
    return got, info


FAIR_SHARE = 0.9  # of the tolerance: the displacement budget of Fair Face (the rest for edges)


def fair(h: ShapeHandle, faces=None, tol_mm: float = 0.1
         ) -> tuple[ShapeHandle | None, EditOutcome]:  # fmt: skip
    """Each B-spline face of ``faces`` (0-based; default: all) smoothed as far as its
    displacement stays within ``FAIR_SHARE`` of the tolerance, its trimming edges held
    (``kernel.edit_fair``: least displacement plus a weighted exact thin-plate energy); the
    solid is then judged as every edit (change both ways, tolerances, validity)."""
    from ..kernel.edit_fair import faired_surfaces

    gb = face_graph(h)
    pool = range(gb.n_faces) if faces is None else sorted({int(k) for k in faces})
    pool = [k for k in pool if gb.face_type[k] == "bspline"]
    op = "fair"
    if not pool:
        return _outcome(op, h, gb, None, "no B-spline face to fair", [], tol_mm)
    surfaces, info = {}, {}
    for k in pool:
        s, i = faired_surfaces(h, k, FAIR_SHARE * tol_mm)
        info[k] = i
        if s is not None:
            surfaces[k] = s
    if not surfaces:
        why = sorted({i.get("reason", "") for i in info.values()} - {""})
        return _outcome(op, h, gb, None, "; ".join(why) or "no face could be faired", pool,
                        tol_mm)  # fmt: skip
    out, why, _kept = replace_face_surfaces(h, surfaces, tol_mm)
    e0 = sum(info[k]["energy_before"] for k in surfaces)
    e1 = sum(info[k]["energy_after"] for k in surfaces)
    what = (f"{len(surfaces)} of {len(pool)} B-spline faces faired; bending energy "
            f"{e0:.4g} -> {e1:.4g} ({100 * (1 - e1 / e0):.0f} % less)" if e0 > 0 else
            f"{len(surfaces)} faces faired")  # fmt: skip
    return _outcome(op, h, gb, out, why, sorted(surfaces), tol_mm, what,
                    faired={int(k): v for k, v in info.items() if k in surfaces})  # fmt: skip


def untrim(h: ShapeHandle, faces, tol_mm: float = 0.1
           ) -> tuple[ShapeHandle | None, EditOutcome]:  # fmt: skip
    """Each four-sided face of ``faces`` (0-based) rebuilt on a B-spline whose natural boundary is
    its outline (``kernel.edit_untrim``: Coons patch of its sides, interior fitted to the old
    surface within ``FAIR_SHARE`` of the tolerance both ways), its edges kept."""
    from ..kernel.edit_untrim import untrimmed_surface

    gb = face_graph(h)
    faces = sorted({int(k) for k in faces})
    op = "untrim"
    if not faces:
        return _outcome(op, h, gb, None, "select the four-sided faces to untrim", [], tol_mm)
    surfaces, info = {}, {}
    for k in faces:
        s, i = untrimmed_surface(h, k, FAIR_SHARE * tol_mm)
        info[k] = i
        if s is not None:
            surfaces[k] = s
    if not surfaces:
        why = sorted({i.get("reason", "") for i in info.values()} - {""})
        return _outcome(op, h, gb, None, "; ".join(why), faces, tol_mm)
    out, why, _kept = replace_face_surfaces(h, surfaces, tol_mm)
    dev = max(info[k]["deviation_mm"] for k in surfaces)
    what = (f"{len(surfaces)} of {len(faces)} faces on boundary-conforming B-splines (largest "
            f"deviation {dev:.3g} mm)")  # fmt: skip
    return _outcome(op, h, gb, out, why, sorted(surfaces), tol_mm, what,
                    untrimmed={int(k): v for k, v in info.items() if k in surfaces})  # fmt: skip


def fix_inexact_edges(h: ShapeHandle, edges=None, tol_mm: float = 0.1
                      ) -> tuple[ShapeHandle | None, EditOutcome]:  # fmt: skip
    """The tolerance of each edge of ``edges`` (0-based; default: every edge above
    ``INEXACT_SHARE`` of the tolerance) set from its geometry again, kept only where it falls
    (``edit_heal.recompute_edge_tolerances``). An edge whose faces are farther apart than the
    tolerance cannot be fixed this way (its tolerance stays at least half the gap): it is named
    with its gap, for Stitch or a refit of its faces."""
    gb = face_graph(h)
    before = tolerance_report(h).edge_max
    out, why, info = recompute_edge_tolerances(h, edges, INEXACT_SHARE * tol_mm)
    gaps = [e for e in info["edges"] if (e["gap_mm"] or 0.0) > tol_mm]
    note = "; ".join(f"edge {e['edge']}: its faces are {e['gap_mm']:.3g} mm apart"
                     for e in sorted(gaps, key=lambda e: -e["gap_mm"])[:5])  # fmt: skip
    if out is None:
        return _outcome("fix_inexact_edges", h, gb, None, why + (f" ({note})" if note else ""),
                        [], tol_mm)  # fmt: skip
    after = tolerance_report(out).edge_max
    what = (
        f"{info['lowered']} edge tolerances lowered; largest edge tolerance "
        f"{before:.3g} -> {after:.3g} mm"
    )
    res, o = _outcome("fix_inexact_edges", h, gb, out, "", [], tol_mm, what,
                      lowered=info["lowered"], gaps=[e for e in gaps[:20]])  # fmt: skip
    if note and res is not None:
        o = replace(o, warnings=(*o.warnings, f"real gaps remain: {note}"))
    return res, o


def remove_short_edges(h: ShapeHandle, tol_mm: float = 0.1, max_len_mm: float | None = None
                       ) -> tuple[ShapeHandle | None, EditOutcome]:  # fmt: skip
    """Edges shorter than ``max_len_mm`` (default: the tolerance) merged into their neighbours
    (``edit_heal.drop_short_edges``)."""
    gb = face_graph(h)
    lim = float(max_len_mm if max_len_mm is not None else tol_mm)
    short = [j for j in range(gb.n_edges) if gb.edge_length[j] < lim]
    if not short:
        return _outcome("remove_short_edges", h, gb, None, f"no edge shorter than {lim:g} mm",
                        [], tol_mm)  # fmt: skip
    out, why, info = drop_short_edges(h, lim)
    touched = sorted({f for j in short for f in gb.edge_faces[j]})
    return _outcome(
        "remove_short_edges",
        h,
        gb,
        out,
        why,
        touched,
        tol_mm,
        f"{info['edges_before'] - info['edges_after']} short edges merged",
        **info,
    )


def smooth_midpoints(gb, faces) -> np.ndarray:
    """Midpoints of the edges between a face of ``faces`` and one that stays, where they meet
    smoothly (normals turning by at most ``SHARP_DEG``): a fill continues the neighbour there."""
    sel = set(faces)
    pts = [gb.edge_mid[j] for j, fs in enumerate(gb.edge_faces)
           if len(fs) == 2 and len(sel & set(fs)) == 1 and not np.isnan(gb.edge_angle[j])
           and gb.edge_angle[j] <= SHARP_DEG]  # fmt: skip
    return np.array(pts).reshape(-1, 3)


def fill(h: ShapeHandle, faces=(), tol_mm: float = 0.1) -> tuple[ShapeHandle | None, EditOutcome]:
    """Faces ``faces`` (0-based) removed and every open loop left (their hole, and any face
    already missing from an open shell) closed by a new face: a plane where the loop is planar,
    else a patch tangent to the faces round it (``edit_heal.fill_loops``); a filled face on a
    neighbour's surface is merged into it (``UnifySameDomain``). The change is intended."""
    gb = face_graph(h)
    faces = sorted({int(k) for k in faces})
    out, why, info = fill_loops(h, faces, tol_mm, smooth_midpoints(gb, faces))
    how = f"{info['loops']} loops filled: {info['planes']} planes, {info['patches']} patches"
    if out is not None:
        ga = face_graph(out)
        new = {int(k) for k in np.flatnonzero(same_faces(gb, ga) < 0)}
        near = new | {f for j, fs in enumerate(ga.edge_faces) if new & set(fs) for f in fs}
        merged, _ = unify_same_domain(out, faces=sorted(near))
        if merged is not None and len(merged.index.faces) < ga.n_faces:
            out, how = merged, how + "; merged into the faces they continue"
    return _outcome("fill", h, gb, out, why, faces, tol_mm, how, removed=True, intended=True,
                    **info)  # fmt: skip


__all__ = ["fill", "fix_inexact_edges", "remove_short_edges", "simplify", "smooth_midpoints"]
