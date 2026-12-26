"""B-Rep construction from a segmented triangle mesh (Mode 1 As-Is, R1/R2).

``faceted_solid`` (``kernel.facets``): every triangle a planar face, coplanar faces merged.

``analytic_solid``: one face per region on its fitted analytic surface. Region boundaries are
followed on the mesh; a corner (where the neighbouring region changes along a boundary loop) is
placed where the surfaces meeting there intersect, every boundary chain between corners becomes
an edge on the intersection of the two surfaces (a line segment between two planes, else a
B-spline through the chain points moved onto both surfaces), faces are built on their surfaces
from these shared edges, fixed by ``ShapeFix`` and sewn into a solid; a cavity closed on all sides
is a shell of its own (``shells``). The caller validates the result; nothing here relaxes a check.

Freeform regions (``bspline``, ``recon.freeform``) take part like analytic ones: their edges
and corners lie where the B-spline surface meets its neighbours. A wrapped freeform region is
two regions on one fitted surface (each on its own segment of it): the edge between them along
the split line is the iso-parameter curve of the surface (exact on both), and its corners are
where that curve meets the other surfaces.

A region without a fit is faceted (a mixed solid): its triangles become planar faces; where it
borders a fitted region, the boundary vertices are moved onto the fitted surface and the edge
there is the polyline through them, shared by the fitted face and the facets (its distance
from the fitted surface is the mesh's chordal error there: ``info["facet_edge_max_mm"]``).
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeSolid,
    BRepBuilderAPI_MakeVertex,
    BRepBuilderAPI_Sewing,
)
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.GC import GC_MakeSegment
from OCC.Core.ShapeFix import ShapeFix_Shape
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from .borders import (
    border_segments,
    held_corners,
    needed,
    region_borders,
    region_triangles,
    sharp_corners,
)
from .buildface import (
    _closed_bspline,
    changed_face,
    invalid_faces,
    lost_faces,
    pick_face,
    region_points,
    rim_axis,
    same_area,
    same_faces,
    settle_gaps,
    turned_faces,
)
from .checks import analyzer_report, closure_report
from .crossing import crossed, crossings, past_apex, whose
from .edgecurve import edge_curve, measured_curve, through
from .facearea import triangle_area
from .facets import Facets, faceted_solid
from .fitsurface import _pnt, bspline_surface, make_surface
from .folds import folded
from .foot import project_point as _project
from .guard import occ_guard
from .lines import line_curve, line_trim, lined_keys
from .pieces import own_pieces
from .rims import (
    from_point,
    from_sharpest,
    iso_point,
    one_border,
    rim_starts,
    seam_vertices,
    touching_ends,
    tube_lines,
)
from .seam import open_seam, seam_direction, surface_axis
from .seamcut import SeamLine, cut_edge
from .shapes import ShapeHandle
from .shells import joined_shell, largest_shells, mesh_shells
from .splitline import clip_at_iso, iso_edge, split_chains
from .tangency import Moved, on_surfaces, ordered_points
from .tessellate import triangulable
from .trims import add_trim, trim_curve
from .wires import closed_wire, on_own_edges


def _faces_of(shape) -> list:
    out, ex = [], TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        out.append(topods.Face(ex.Current()))
        ex.Next()
    return out


def _solid_from_shell_shape(sewn, fitted: list | None = None, gaps_mm: float = 0.0) -> Any:
    """The solid of sewn faces: of all where they are the ``fitted`` ones of a mesh, for an
    imported part without its stray faces (``joined_shell``). ``gaps_mm``: in a large network the
    gaps that edges may state (``buildface.settle_gaps``), before and after the kernel's repair.
    An edge that the kernel cut gets the curve of its part (``pieces``)."""
    if gaps_mm:
        settle_gaps(_faces_of(sewn), gaps_mm)
    shell = joined_shell(sewn, whole=fitted is not None)
    if shell is None:
        return None
    mk = BRepBuilderAPI_MakeSolid(shell)
    if not mk.IsDone():
        return None
    # first without reorienting the wires of faces: each face's side was chosen by its area
    # (``buildface``), and on a closed surface (a sphere band) ShapeFix's reorientation makes a
    # face the complement of its region; when that leaves the solid invalid (a hole wire of a
    # planar face the wrong way round), the full fix. The first valid solid that keeps the
    # area of every one of the ``fitted`` faces, else the first valid one (the caller checks)
    out = None
    for reorient in (False, True):
        fix = ShapeFix_Shape(mk.Solid())
        if not reorient:
            fix.FixFaceTool().SetFixOrientationMode(0)
        fix.Perform()
        solid = fix.Shape()
        valid = BRepCheck_Analyzer(solid).IsValid()
        if gaps_mm and not valid:
            settle_gaps(_faces_of(solid), gaps_mm)
            valid = BRepCheck_Analyzer(solid).IsValid()
        if valid and changed_face(fitted or [], _faces_of(solid)) is None:
            out = (solid, valid)
            break
        if out is None or not out[1]:
            out = (solid, valid)
    own_pieces(out[0])
    return out[0]


def _rim_axis(g: dict, V: np.ndarray, loops) -> np.ndarray | None:
    """Polar axis of a sphere region whose every loop is one closed edge on a circle
    (``buildface.rim_axis``), else ``None``."""
    if not loops or any(len(loop) != 1 for loop in loops):
        return None
    return rim_axis(np.asarray(g["c"], float), [V[loop[0][0][:-1]] for loop in loops])


def _feet(fits: dict, surf: dict, r: int, P: np.ndarray) -> np.ndarray:
    """The points of the surface of region ``r`` closest to ``P``."""
    if fits[r][0] == "bspline":
        fs = fits[r][1]["surface"]
        return fs.evaluate(*fs.closest(P)[0].T)
    return np.array([_project(surf[r], p)[0] for p in P])


def _densified(X: np.ndarray) -> np.ndarray:
    """Segments longer than the median cut (an edge through long and short ones overshoots)."""
    seg = np.linalg.norm(np.diff(X, axis=0), axis=1)
    k = np.maximum(np.ceil(seg / max(float(np.median(seg)), 1e-12)), 1).astype(np.int64)
    out = [X[i] + (X[i + 1] - X[i]) * (np.arange(n) / n)[:, None] for i, n in enumerate(k)]
    return np.concatenate([*out, X[-1:]])


def _as_step(handle: ShapeHandle, origin: str) -> ShapeHandle:
    """The solid as a STEP file holds it (written and read back). A face that ``ShapeFix_Face``
    closed with a seam round a closed B-spline (``recon.tube``) is unreliable in memory: the
    HPT vane's solid gave 8931 mm^3 and mesh vertices 10 mm off it, its STEP file 9664 mm^3
    (the mesh: 9667) and 0.013 mm. The STEP file is what the user gets."""
    import tempfile

    from .io import read_step, write_step

    with tempfile.TemporaryDirectory(prefix="reshape_closed_") as tmp:
        path = Path(tmp) / "solid.step"
        write_step(handle, path)
        back = read_step(path, stage="analytic_solid").handle
    return ShapeHandle.from_shape(back.shape, origin)


ANGLE_RAD = 0.2  # of the triangulation that a face whose edges cross has to have
SEAM_ROUNDS = 5  # of choosing the places of the seams, at most
MANY = 100_000  # vertices of all borders (counted from both sides). The mesh of a larger network is
# far finer than the fits are close: its edges go through the vertices that they need to stay on it,
# within its own chords (``edgecurve.through``), and it holds what the surfaces would tear
# (``borders.held_corners``, ``Moved.plain``). In a coarse one a chord is farther off than a fit


def analytic_solid(
    V: np.ndarray,
    T: np.ndarray,
    labels: np.ndarray,
    fits: dict[int, tuple[str, dict]],
    *,
    sew_tolerance_mm: float,
    origin: str = "analytic",
    moved: Moved | None = None,
) -> tuple[ShapeHandle | None, dict[str, Any]]:
    """``_solid`` with edges that follow their surfaces between the mesh vertices too
    (``edgecurve``). Where two edges leave a corner in nearly one direction and the surfaces miss
    each other there by a micron or two, such exact edges can cross within that micron. The
    edges of a region whose face is not valid, or cannot be built, are therefore made from the
    mesh vertices alone and the solid is built again, once per region. In a large network the mesh's
    own lines are tried last (``Moved.make_plain``)."""
    moved = Moved() if moved is None else moved
    while True:
        handle, info = _solid(V, T, labels, fits, sew_tolerance_mm, origin, moved)
        bad = info.pop("invalid_regions", []) or list(info.get("failed_regions", []))
        if moved.kept_edges or not moved.make_plain(bad):
            return handle, info


def _solid(
    V: np.ndarray,
    T: np.ndarray,
    labels: np.ndarray,
    fits: dict[int, tuple[str, dict]],
    sew_tolerance_mm: float,
    origin: str,
    moved: Moved,
) -> tuple[ShapeHandle | None, dict[str, Any]]:
    """Analytic B-Rep from a segmented mesh (see the module notes); ``(None, info)`` when a
    face or the solid cannot be built. Regions of ``labels`` not in ``fits`` are faceted. Every
    region is tried before giving up: ``info["failed_regions"]`` has each one whose face cannot
    be built (the first is ``failed_region``); ``no_surface``: nothing was built, for want of
    their surfaces. ``moved``: the points of earlier attempts."""
    info: dict[str, Any] = {"n_regions": len(fits)}
    moved.network(fits)
    bad: dict[int, str] = {}
    with occ_guard("analytic_solid"):
        tris_of = region_triangles(labels, fits)
        pts_of = {r: region_points(k, V, T[tris_of[r]]) for r, (k, _g) in fits.items()}
        borders, cut = region_borders(T, labels)
        turns: set[int] = set()
        if moved.sagitta_mm is not None:
            free = {r for r, (k, _g) in fits.items() if k == "bspline"}
            sides = {r for r in free if fits[r][1]["surface"].closure}
            turns = sharp_corners(V, borders, free, sides) - cut
            cut |= turns

        touch: dict[int, tuple[int, float]] = {}

        def segments() -> dict[int, list]:
            out = {r: [border_segments(x, cut) for x in borders.get(r, [])] for r in fits}
            return out | {r: one_border(out[r], v) for r, (v, _u) in touch.items()}

        loops = segments()
        if found := touching_ends(V, loops, fits, moved.feet):
            touch |= found
            loops = segments()
        seams: dict[int, tuple[int, float]] = {}
        for _ in range(SEAM_ROUNDS):  # (a vertex chosen for one wall is a corner of the next too)
            found = seam_vertices(V, loops, fits, moved.feet, moved.seams)
            at = {v for v, _u in found.values()}
            if found.keys() == seams.keys() and at == {v for v, _u in seams.values()}:
                break
            seams, cut, turns = found, cut | at, turns - at
            loops = segments()
        begins = touch | seams
        fits = fits | {r: ("bspline", {**fits[r][1], "begin": u}) for r, (_v, u)
                       in begins.items() if fits[r][0] == "bspline"}  # fmt: skip
        fits = {r: (k, {**g, "axis": _rim_axis(g, V, loops[r])}) if k == "sphere" else (k, g)
                for r, (k, g) in fits.items()}  # fmt: skip
        surf = {}
        for r, (k, g) in fits.items():
            try:  # a failure here is this region's
                surf[r] = make_surface(k, g, pts_of[r])
            except ValueError as exc:
                bad[r] = f"surface of region {r}: {exc}"
        if bad:
            r = min(bad)
            return None, {**info, "failed": bad[r], "failed_region": r, "failed_regions": bad,
                          "no_surface": True}  # fmt: skip
        n_points = sum(len(chain) for ls in loops.values() for loop in ls for chain, _nb in loop)
        if moved.sagitta_mm is not None and n_points > MANY:
            moved.many = True  # (and stays it when some of its regions are given up)
        many, room = moved.many, moved.sagitta_mm if moved.many else 0.0
        if many:
            if not moved.kept_edges:
                moved.passed = folded(V, loops, turns, partial(_feet, fits, surf), sew_tolerance_mm)
            cut -= moved.passed
            loops = segments()
        corner_regions: dict[int, set[int]] = {}
        for r, ls in loops.items():
            for loop in ls:
                for chain, nb in loop:
                    for v in (chain[0], chain[-1]):
                        corner_regions.setdefault(v, set()).update({r, nb})
        iso_chains, iso_corner = split_chains(V, loops, fits)
        vtx: dict[int, Any] = {}
        vpos: dict[int, np.ndarray] = {}
        facets = Facets(V)
        facets.flatten(T[~np.isin(labels, list(fits))])
        for v, regs in corner_regions.items():
            if -1 in regs:
                return None, {**info, "failed": "open mesh boundary"}
            if v in moved.kept_corners:
                p = moved.kept_corners[v]
            elif v in iso_corner:  # on the split line of a wrapped freeform region
                fs, u_s, pair = iso_corner[v]
                others = [surf[r] for r in sorted(regs - set(pair))]
                p = iso_point(fs, u_s, others, V[v])
            else:
                fitted = moved.placing(surf, [r for r in sorted(regs) if r in surf], V[[v]])
                p = moved(surf, fitted, V[v]) if fitted else V[v]
            vpos[v] = p
        if many and not moved.kept_edges:
            moved.held = held_corners(V, loops, vpos, iso_corner) | {
                v for v, regs in corner_regions.items() if v not in iso_corner
                and (v in moved.stay or moved.plain(regs & fits.keys()))}  # fmt: skip
            vpos |= {v: V[v] for v in moved.held}
        for v, p in vpos.items():
            moved.corners[v] = p
            vtx[v] = BRepBuilderAPI_MakeVertex(_pnt(p)).Vertex()
            facets.vertex(v, p, vtx[v])
        # the seam of a periodic face away from its corners: ShapeFix splits a boundary edge
        # where the face crosses the seam, and next to a corner the piece is shorter than the
        # sewing tolerance; sewing then makes it a degenerated edge, which a STEP file cannot
        # hold (the round trip loses it). Same geometry, other parametrisation.
        corners_of: dict[int, list[int]] = {r: [] for r in fits}
        for v, regs in corner_regions.items():
            for r in regs & corners_of.keys():
                corners_of[r].append(v)
        for r, (k, g) in fits.items():
            ax = surface_axis(k, g, pts_of[r])
            if ax is None:
                continue
            xdir = open_seam(ax[0], ax[1], V, T[tris_of[r]])
            pts = [vpos[v] for v in corners_of[r]]
            if r in begins:
                xdir = vpos[begins[r][0]] - ax[0]
            elif xdir is None and pts:
                xdir = seam_direction(ax[0], ax[1], pts)
            if xdir is not None:
                surf[r] = make_surface(k, g, pts_of[r], xdir)
        edges: dict[tuple, Any] = {}
        parts: dict[tuple, list] = {}  # those of the edges that a chosen seam cuts
        lines = {r: SeamLine.through(v, vpos[v], *fits[r]) for r, (v, _u) in seams.items()}
        starts = {} if moved.kept_edges else rim_starts(V, loops, fits, surf, vpos, moved,
                                                        moved.feet)  # fmt: skip
        tubes = {} if moved.kept_edges else tube_lines(V, loops, fits, vpos, starts, seams)

        def made(key: tuple[int, ...], a: int, b: int, c, v0, v1) -> bool:
            """The edge of a chain between regions ``a`` and ``b`` on its curve ``c``, with its
            trimming curves on freeform surfaces (of a line: on all)."""
            # (the parameters are given: a closed curve's two ends are one vertex)
            mk = c and BRepBuilderAPI_MakeEdge(c, v0, v1, c.FirstParameter(), c.LastParameter())
            if not (mk and mk.IsDone()):
                return False
            edges[key], moved.edges[key] = mk.Edge(), c
            trims = {r: line_trim(*fits[r], surf[r], c) if key in moved.lines
                     else moved.trim(r, c, partial(trim_curve, fits[r][1]["surface"], c))
                     for r in {a, b} if key in moved.lines or fits[r][0] == "bspline"}  # fmt: skip
            at = {lines[r].meets(key, c, trims.get(r), sew_tolerance_mm)
                  for r in lines.keys() & {a, b}} - {None}  # fmt: skip
            if at:
                parts[key] = cut_edge(c, sorted(at), v0, v1)
            for e in (edges[key], *parts.get(key, ())):
                for r, trim in trims.items():
                    add_trim(e, surf[r], trim, fits[r][1].get("begin"))
            return True

        def edge(chain: list[int], a: int, b: int) -> list:
            a, b = sorted((a, b))  # (whichever of its two regions asks for it first)
            fwd = tuple(chain)
            rev = tuple(reversed(chain))
            key = min(fwd, rev)
            if key not in edges and key in iso_chains:
                edges[key] = iso_edge(iso_chains[key], vpos[key[0]], vpos[key[-1]],
                                       vtx[key[0]], vtx[key[-1]])  # fmt: skip
            if key not in edges and (c := moved.kept_edges.get(key)):
                v0, v1, start = vtx[key[0]], vtx[key[-1]], c.Value(c.FirstParameter())
                if key[0] == key[-1] and start.Distance(_pnt(vpos[key[0]])) > 1e-7:
                    v0 = v1 = BRepBuilderAPI_MakeVertex(start).Vertex()
                if not made(key, a, b, c, v0, v1):
                    raise ValueError("a kept edge cannot be made")
            by = tuple(v for v in key if v not in moved.passed)
            if by not in moved.points:
                moved.points[by] = through(V[list(by)], room)
            if key in moved.lines - edges.keys() and not {key[0], key[-1]} & iso_corner.keys():
                X = np.r_[[vpos[key[0]]], V[list(by[1:-1])], [vpos[key[-1]]]]
                c = moved.curve((a, b), X, ("line",), partial(line_curve, X))
                if not made(key, a, b, c, vtx[key[0]], vtx[key[-1]]):
                    raise ValueError("no edge along the mesh")
            raws, free = [moved.points[by]], "bspline" in (fits[a][0], fits[b][0])
            own = key in edges or bool({key[0], key[-1]} & moved.held)  # (the mesh has its place)
            place = [] if own else moved.placing(surf, (a, b), raws[0])
            flat = max(room, 1e-4)  # (planes that stand in for other faces: not always straight)
            if (free and (len(place) == 2 or many and moved.plain((a, b)))
                    and not {key[0], key[-1]} & iso_corner.keys()):  # fmt: skip
                raws.insert(0, _densified(raws[0]))  # and the vertices alone if that fails
            while key not in edges:
                pts = np.array([moved(surf, place, p) if place else p for p in raws.pop(0)])
                pts = clip_at_iso(pts, key, iso_corner, fits, a, b, vpos)
                v0, v1 = vtx[key[0]], vtx[key[-1]]
                closed = key[0] == key[-1] and key[0] not in cut  # (else from that corner)
                pts[0], pts[-1] = vpos[key[0]], vpos[key[-1]]  # corners (on all surfaces there)
                if closed and free and len(pts) > 4:  # C0 where it starts: at a corner, not round
                    q = pts[:-1]  # it (periodic, it loops at a thin trailing edge)
                    x = (starts[key] if key in starts else tubes[key].start(
                         q, [surf[r] for r in place]) if key in tubes else None)  # fmt: skip
                    q = from_sharpest(q) if x is None else from_point(q, x)
                    pts = np.r_[q, q[:1]]
                    v0 = v1 = BRepBuilderAPI_MakeVertex(_pnt(q[0])).Vertex()
                pts = ordered_points(pts, closed)
                if len(pts) < 2:
                    raise ValueError("edge without points")
                if (fits[a][0] == fits[b][0] == "plane" and not closed
                        and not (many and len(place) < 2 and needed(pts, flat).sum() > 2)):
                    seg = GC_MakeSegment(_pnt(pts[0]), _pnt(pts[-1])).Value()
                    if not made(key, a, b, seg, v0, v1):
                        raise ValueError("no edge between two planes")
                    continue
                both, measured = (surf[a], surf[b]), len(place) < 2
                q = pts[:-1] if closed and not free and not measured else pts
                firm = tuple(surf[r] for r in (a, b) if fits[r][0] != "bspline")
                follows = None if moved.plain((a, b)) else lambda p: moved(surf, (a, b), p)
                make = partial(edge_curve, q, len(q) < len(pts), both, follows, free=free,
                               firm=firm if free else ())  # fmt: skip
                if follows and measured:
                    make = partial(measured_curve, q, both, follows, firm, moved.sagitta_mm)
                c = moved.curve((a, b), q, (closed, free, len(place)), make)
                if not made(key, a, b, c, v0, v1) and not raws:
                    raise ValueError("edge interpolation failed")
            es = parts.get(key, [edges[key]])
            return es if fwd == key else [e.Reversed() for e in reversed(es)]

        def region_wire(r, loop):
            ring = []
            for chain, nb in loop:
                if nb in fits:
                    ring += [topods.Edge(e) for e in edge(chain, r, nb)]
                    continue
                for v in chain[1:-1]:  # on the fitted surface, then shared with the facets
                    facets.vertex(int(v), moved(surf, (r,), V[v]))
                for v, w in zip(chain[:-1], chain[1:], strict=True):
                    facets.bend(int(v), int(w), lambda p: _project(surf[r], p)[0],
                                sew_tolerance_mm)  # fmt: skip
                ring += [topods.Edge(e) for e in facets.polyline(chain)]
            return closed_wire(ring)

        def make_face(r: int) -> None:
            wires = []
            for loop in loops[r]:
                try:  # a failure here is this region's (its caller may leave it faceted)
                    wires.append(region_wire(r, loop))
                except (ValueError, RuntimeError, IndexError) as exc:
                    bad[r] = f"edges of region {r}: {exc}"
                    break
                if wires[-1] is None:
                    bad[r] = f"wire of region {r}"
                    break
            if r in bad:
                return
            # the wires follow the mesh (material on the left of the outward normal); on a
            # concave region the surface's own normal points inward, so the wires are reversed
            # for the surface (else the face would be the complement of the region) and the
            # face is reversed afterwards. Judged at one triangle; the area decides: a face whose
            # area is not the mesh region's is the complement (a sphere band whose seam crosses
            # it), so the other side is tried, and then the solid is not built
            tri = tris_of[r]
            t = V[T[tri[len(tri) // 2]]]
            _q, n_s = _project(surf[r], t.mean(axis=0))
            inward = bool(n_s @ np.cross(t[1] - t[0], t[2] - t[0]) < 0)
            mesh_area = triangle_area(V, T[tri])
            try:
                face = pick_face(surf[r], wires, inward, mesh_area, inside=t.mean(axis=0),
                                 region=(V, T[tri]))  # fmt: skip
                face = face and on_own_edges(face, wires)
            except (ValueError, RuntimeError, IndexError) as exc:  # OpenCascade raised
                face, bad[r] = None, f"face of region {r}: {type(exc).__name__}: {exc}"
            if face is None:
                bad.setdefault(r, f"face of region {r}: area is not the region's")
            elif past_apex(face):
                bad[r] = f"face of region {r}: its border goes past the apex of its cone"
            elif many and (at := crossed(face, sew_tolerance_mm)) is not None:
                across[r] = at + [e for pair in crossings(face, sew_tolerance_mm) for e in pair]
                if moved.ask(r, chains(r)):
                    bad[r] = f"face of region {r}: its border crosses itself"
            elif many and not moved.kept_edges and what[r] not in moved.built:
                own = [k for k in keys(r) if k in edges]
                pairs = [[k for e in pair for k in whose(e, own, edges)]
                         for pair in crossings(face, sew_tolerance_mm)]  # fmt: skip
                if moved.uncross(r, pairs, iso_corner):
                    bad[r] = f"face of region {r}: two of its edges cross beside their corner"
                elif pairs and not triangulable(face, sew_tolerance_mm, ANGLE_RAD):
                    bad[r] = f"face of region {r}: two of its edges cross, it has no triangles"
            made_faces[r] = face

        def keys(r: int) -> list[tuple[int, ...]]:
            """The vertex chains of region ``r`` beside other fitted ones, as ``edges`` has them."""
            own = [tuple(c) for loop in loops[r] for c, nb in loop if nb in fits]
            return [min(c, c[::-1]) for c in own]

        def chains(r: int) -> list[tuple[int, ...]]:
            """Those of them that may become lines (``kernel.lines``)."""
            return lined_keys(keys(r), edges, across.get(r, []))

        # the faces that no attempt has made yet first: while one of them fails, the others wait
        made_faces: dict[int, Any] = {}
        across: dict[int, list] = {}  # where borders cross themselves
        what = {r: moved.face(r, loops[r], vpos) for r in fits}
        for among in (sorted(r for r in fits if what[r] not in moved.built),
                      sorted(r for r in fits if what[r] in moved.built)):  # fmt: skip
            for r in among:
                make_face(r)
            moved.built |= {what[r] for r in among if r not in bad}
            for q in bad if many else ():
                moved.ask(q, chains(q))
            if bad:
                r = min(bad)
                return None, {**info, "failed": bad[r], "failed_region": r, "failed_regions": bad}
        faces = [made_faces[r] for r in sorted(fits)]
        n_fitted = len(faces)
        for t in T[~np.isin(labels, list(fits))]:
            try:
                faces += facets.faces(*map(int, t))
            except ValueError as exc:  # corners the regions beside it moved to one point
                for r in _touching(T, labels, fits, t):
                    bad.setdefault(r, f"facet beside region {r}: {exc}")
        if bad:
            r = min(bad)
            return None, {**info, "failed": bad[r], "failed_region": r, "failed_regions": bad}
        sew = BRepBuilderAPI_Sewing(sew_tolerance_mm)
        for f in faces:
            sew.Add(f)
        sew.Perform()
        solid = _solid_from_shell_shape(sew.SewedShape(), faces[:n_fitted],
                                        sew_tolerance_mm if many else 0.0)  # fmt: skip
        if solid is None:
            return None, {**info, "failed": "no closed shell after sewing"}
        built = ShapeHandle.from_shape(solid, origin)
        if any(_closed_bspline(BRep_Tool.Surface(f)) for f in faces):
            built = _as_step(built, origin)
        shells, wanted = built.index.counts.get("shells"), mesh_shells(T)
        if len(built.index.faces) != len(faces) or shells != wanted:
            why = (f"sewing kept {len(built.index.faces)} of {len(faces)} faces in {shells} "
                   f"shell(s), the mesh has {wanted}")  # fmt: skip
            now = [f if (s := sew.Modified(f)).IsNull() else topods.Face(s)
                   for f in faces[:n_fitted]]  # fmt: skip
            lost = [sorted(fits)[i] for i in lost_faces(now, largest_shells(built.shape, wanted))]
            for r in lost if many else ():
                moved.ask(r, chains(r))
            return None, {**info, "failed": why, "failed_regions": {
                r: f"{why}: that of region {r} was cut or left out" for r in lost}}  # fmt: skip
        now = [built.index.face(e) for e in built.index.faces]
        i = changed_face(faces[:n_fitted], now)
        if i is not None:  # one face per fitted region, in the order of sorted(fits)
            of = (many and turned_faces(faces[:n_fitted], now)) or [i]
            why = {r: f"face of region {r}: its area changed in the solid"
                   for r in (sorted(fits)[i] for i in of)}  # fmt: skip
            r = min(why)
            return None, {**info, "failed": why[r], "failed_region": r, "changed_regions": why}
        if off := same_area(faces, [built.index.face(e) for e in built.index.faces]):
            why = f"solid area {off[1]:.6g} is not its faces' {off[0]:.6g}"
            return None, {**info, "failed": why}
        if many and (gaps := closure_report(built).free_edges):
            why = f"the shell is open at {len(gaps)} edges"
            at = {f for e in gaps for f in built.index.adjacent_faces(e)}
            of = same_faces(faces, [built.index.face(f) for f in sorted(at)])
            for r in (beside := [sorted(fits)[i] for i in of if i < n_fitted]):
                moved.ask(r, chains(r))
            return None, {**info, "failed": why, "failed_regions": {
                r: f"{why}, one of them of region {r}" for r in beside}}  # fmt: skip
        info.update(n_faces=len(faces), n_edges=len(edges), n_vertices=len(vtx),
                    facet_faces=len(faces) - n_fitted, corner_move_max_mm=max(
                        (float(np.linalg.norm(p - V[v])) for v, p in moved.corners.items()),
                        default=0.0))  # fmt: skip
        if not analyzer_report(built).valid:
            of = invalid_faces(faces[:n_fitted], [built.index.face(e) for e in built.index.faces])
            info["invalid_regions"] = [sorted(fits)[i] for i in of]
            for r in info["invalid_regions"] if many else ():
                moved.ask(r, chains(r))
        return built, info


def _touching(T: np.ndarray, labels: np.ndarray, fits: dict, tri: np.ndarray) -> list[int]:
    """The fitted regions with a corner of triangle ``tri``, the smallest first."""
    near = np.unique(labels[np.isin(T, tri).any(axis=1)]).tolist()
    return sorted((r for r in near if r in fits), key=lambda r: int((labels == r).sum()))


__all__ = ["analytic_solid", "bspline_surface", "faceted_solid", "make_surface", "on_surfaces"]
