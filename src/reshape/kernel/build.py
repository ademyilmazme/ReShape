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
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Sewing,
)
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.GC import GC_MakeSegment
from OCC.Core.Geom import (
    Geom_BSplineSurface,
    Geom_Circle,
    Geom_ConicalSurface,
    Geom_CylindricalSurface,
    Geom_Plane,
    Geom_SphericalSurface,
    Geom_SurfaceOfRevolution,
    Geom_ToroidalSurface,
    Geom_TrimmedCurve,
)
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnCurve
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Ax3, gp_Dir, gp_Pnt
from OCC.Core.ShapeFix import ShapeFix_Shape
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCC.Core.TopAbs import TopAbs_FACE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import topods

from .borders import border_segments, region_borders, sharp_corners
from .buildface import (
    _closed_bspline,
    changed_face,
    invalid_faces,
    lost_faces,
    pick_face,
    region_points,
    rim_axis,
    same_area,
)
from .checks import analyzer_report
from .edgecurve import edge_curve, measured_curve
from .facearea import triangle_area
from .facets import Facets, faceted_solid
from .foot import project_point as _project
from .guard import occ_guard
from .rims import from_point, from_sharpest, iso_point, rim_starts
from .seam import open_seam, seam_direction, surface_axis
from .shapes import ShapeHandle
from .shells import joined_shell, largest_shells, mesh_shells
from .tangency import Moved, on_surfaces, ordered_points
from .trims import add_trim, trim_curve


def _pnt(p) -> gp_Pnt:
    return gp_Pnt(float(p[0]), float(p[1]), float(p[2]))


def _faces_of(shape) -> list:
    out, ex = [], TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        out.append(topods.Face(ex.Current()))
        ex.Next()
    return out


def _solid_from_shell_shape(sewn, fitted: list | None = None) -> Any:
    """The solid of sewn faces: of all where they are the ``fitted`` ones of a mesh, for an
    imported part without its stray faces (``joined_shell``)."""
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
        if valid and changed_face(fitted or [], _faces_of(solid)) is None:
            return solid
        if out is None or not out[1]:
            out = (solid, valid)
    return out[0]


# -- analytic surfaces ---------------------------------------------------------------------------


def bspline_surface(fs, u_range: tuple[float, float] | None = None) -> Geom_BSplineSurface:
    """OCC surface of a fitted freeform surface (``recon.bsurface.FreeformSurface``),
    restricted to ``u_range`` (a segment of it: the same geometry on a smaller domain). A
    periodic one is periodic in u; so is a c0 one, its seam knot of full multiplicity."""
    periodic = getattr(fs, "closure", "") == "periodic"
    pp, uknots = fs.periodic_data() if periodic else (fs.poles, fs.uknots)
    nu, nv = pp.shape[0], pp.shape[1]
    poles = TColgp_Array2OfPnt(1, nu, 1, nv)
    for i in range(nu):
        for j in range(nv):
            poles.SetValue(i + 1, j + 1, _pnt(pp[i, j]))

    def arrays(full):
        k, m = fs.knots_mults(full)
        ka, ma = TColStd_Array1OfReal(1, len(k)), TColStd_Array1OfInteger(1, len(m))
        for i, (x, y) in enumerate(zip(k, m, strict=True)):
            ka.SetValue(i + 1, x)
            ma.SetValue(i + 1, y)
        return ka, ma

    uk, um = arrays(uknots)
    vk, vm = arrays(fs.vknots)
    surf = Geom_BSplineSurface(poles, uk, vk, um, vm, fs.p, fs.q, periodic, False)
    if getattr(fs, "closure", "") == "c0" and u_range is None and surf.IsUClosed():
        surf.SetUPeriodic()
    if u_range is not None and (u_range[0] > 0.0 or u_range[1] < 1.0):
        surf.Segment(float(u_range[0]), float(u_range[1]), 0.0, 1.0)
    return surf


PERIODIC = ("cylinder", "sphere", "torus", "cone")


def _ax3(origin, axis, xdir=None) -> gp_Ax3:
    if xdir is None:
        return gp_Ax3(_pnt(origin), gp_Dir(*axis))
    return gp_Ax3(_pnt(origin), gp_Dir(*axis), gp_Dir(*xdir))


def _spindle_torus(g: dict, xdir: np.ndarray | None) -> Geom_SurfaceOfRevolution:
    """The outer part of a spindle torus (major radius below the minor one: the tube outside
    the axis, minor angles ``|v| <= psi = arccos(-R / r)``) as the surface of revolution of
    that arc of the tube circle (an exact rational B-spline). It is the part the fit describes
    (``recon.fits.dist_torus`` measures to the tube circle on the point's side of the axis).
    The natural bounds of a toroidal surface would add the inner part of the tube, which
    crosses the outer one: a self-intersecting solid (9.7 mm off on the benchmark lemon).
    STEP has no toroidal surface
    with ``R < r``: the writer turns one into a surface of revolution, so a torus face changed
    its type in the round trip; a revolution of the circle itself (periodic) came back from
    STEP as a different face. This one is read back unchanged, and its natural bounds are the
    outer part."""
    c, a = np.asarray(g["c"], float), np.asarray(g["a"], float)
    a = a / np.linalg.norm(a)
    ax = _ax3(c, a, xdir)
    e = np.array(ax.XDirection().Coord())
    R, r = float(g["R"]), float(g["r"])
    psi = float(np.arccos(-R / r))
    circle = Geom_Circle(gp_Ax2(_pnt(c + R * e), gp_Dir(*np.cross(e, a)), gp_Dir(*e)), r)
    arc = geomconvert.CurveToBSplineCurve(Geom_TrimmedCurve(circle, -psi, psi))
    return Geom_SurfaceOfRevolution(arc, gp_Ax1(_pnt(c), gp_Dir(*a)))


def make_surface(kind: str, g: dict, P: np.ndarray, xdir: np.ndarray | None = None):
    """OCC surface of a fitted primitive (``recon.fits`` conventions); ``P`` are region points
    (they place the cone's reference circle); ``xdir`` turns the seam of a periodic surface."""
    if kind == "bspline":
        return bspline_surface(g["surface"], g.get("u_range"))
    if kind == "plane":
        n = np.asarray(g["n"], float)
        return Geom_Plane(_pnt(n * g["d"]), gp_Dir(*n))
    if kind == "cylinder":
        return Geom_CylindricalSurface(_ax3(g["p0"], g["a"], xdir), float(g["R"]))
    if kind == "sphere":
        axis = surface_axis("sphere", g, P)[1]  # the poles away from the region
        return Geom_SphericalSurface(_ax3(g["c"], axis, xdir), float(g["R"]))
    if kind == "torus":
        if abs(float(g["R"])) < float(g["r"]):  # a negative R: the lemon inside the spindle
            return _spindle_torus(g, xdir)
        ax = _ax3(g["c"], g["a"], xdir)
        return Geom_ToroidalSurface(ax, float(g["R"]), float(g["r"]))
    if kind == "cone":
        a, beta = np.asarray(g["a"], float), float(g["beta"])
        # the zero set of r cos b - h sin b is unchanged by b -> b - pi and by (a, b) -> (-a, -b)
        beta = float(np.arctan(np.tan(beta)))
        if beta < 0:
            a, beta = -a, -beta
        h0 = float(np.mean((P - g["apex"]) @ a))
        if h0 < 0:  # the region lies on the other nappe: not a valid single cone face
            raise ValueError("cone region behind the apex")
        loc = np.asarray(g["apex"], float) + h0 * a
        return Geom_ConicalSurface(_ax3(loc, a, xdir), beta, abs(h0 * np.tan(beta)))
    raise ValueError(f"no surface for {kind!r}")


def _rim_axis(g: dict, V: np.ndarray, loops) -> np.ndarray | None:
    """Polar axis of a sphere region whose every loop is one closed edge on a circle
    (``buildface.rim_axis``), else ``None``."""
    if not loops or any(len(loop) != 1 for loop in loops):
        return None
    return rim_axis(np.asarray(g["c"], float), [V[loop[0][0][:-1]] for loop in loops])


def _split_chains(V, loops, fits):
    """Chains on the split line of wrapped freeform regions (two regions on one surface):
    ``{chain key: (FreeformSurface, u)}`` and their end vertices ``{v: (surface, u, pair)}``.
    A chain between the two twins is on the split line when its points lie at the line's
    parameter (the other chain between them is the crease the region was cut open at)."""
    chains: dict[tuple, Any] = {}
    corner: dict[int, Any] = {}
    for r, ls in loops.items():
        k, g = fits[r]
        if k != "bspline" or "split" not in g:
            continue
        sp_ = g["split"]
        for loop in ls:
            for chain, nb in loop:
                if nb != sp_["twin"]:
                    continue
                fs = g["surface"]
                uv, _d = fs.closest(V[chain])
                if np.median(np.abs(uv[:, 0] - sp_["u"])) > ISO_CHAIN_DU:
                    continue  # the crease
                key = min(tuple(chain), tuple(reversed(chain)))
                chains[key] = (fs, sp_["u"])
                for v in (chain[0], chain[-1]):
                    corner[v] = (fs, sp_["u"], (r, nb))
    return chains, corner


ISO_CHAIN_DU = 0.02  # median parameter distance of a split-line chain from the line


def _iso_curve(fs, u: float):
    return bspline_surface(fs).UIso(float(u))


def _iso_edge(chain_fs, p0, p1, v0, v1):
    """Edge on the split line of a wrapped freeform region, from ``p0`` to ``p1``."""
    fs, u = chain_fs
    crv = _iso_curve(fs, u)
    t0, t1 = (GeomAPI_ProjectPointOnCurve(_pnt(p), crv).LowerDistanceParameter() for p in (p0, p1))
    if t0 < t1:
        return BRepBuilderAPI_MakeEdge(crv, v0, v1, t0, t1).Edge()
    return BRepBuilderAPI_MakeEdge(crv, v1, v0, t1, t0).Edge().Reversed()


def _clip_at_iso(pts, key, iso_corner, fits, a, b, vpos):
    """Drop interior chain points beyond (or crowding) a split-line corner of the chain: the
    mesh boundary steps around the split line, its exact corner may lie before a mesh point."""
    if key[0] not in iso_corner and key[-1] not in iso_corner:
        return pts
    keep = np.ones(len(pts), bool)
    step = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    near = 0.3 * float(np.median(step)) if len(step) else 0.0
    along = np.r_[0.0, np.cumsum(step)]
    for end in (0, len(pts) - 1):
        v = key[end]
        if v not in iso_corner:
            continue
        fs, u_s, pair = iso_corner[v]
        r = a if a in pair else b
        side = fits[r][1]["split"]["side"]  # -1: u below the line, +1: above
        u = fs.closest(pts)[0][:, 0]
        window = np.abs(along - along[end]) <= 5.0 * float(np.median(step))
        bad = window & ((u - u_s) * side <= 0)
        bad |= np.linalg.norm(pts - vpos[v], axis=1) < near
        bad[0] = bad[-1] = False
        keep &= ~bad
    return pts[keep]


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
    mesh vertices alone and the solid is built again, once per region."""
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
    be built (the first is ``failed_region``). ``moved``: the points of earlier attempts."""
    info: dict[str, Any] = {"n_regions": len(fits)}
    moved.network(fits)
    bad: dict[int, str] = {}
    with occ_guard("analytic_solid"):
        pts_of = {r: region_points(k, V, T[labels == r]) for r, (k, _g) in fits.items()}
        borders, cut = region_borders(T, labels)
        if moved.sagitta_mm is not None:
            free = {r for r, (k, _g) in fits.items() if k == "bspline"}
            sides = {r for r in free if fits[r][1]["surface"].closure}
            cut |= sharp_corners(V, borders, free, sides)
        loops = {r: [border_segments(x, cut) for x in borders.get(r, [])] for r in fits}
        fits = {r: (k, {**g, "axis": _rim_axis(g, V, loops[r])}) if k == "sphere" else (k, g)
                for r, (k, g) in fits.items()}  # fmt: skip
        surf = {r: make_surface(k, g, pts_of[r]) for r, (k, g) in fits.items()}
        corner_regions: dict[int, set[int]] = {}
        for r, ls in loops.items():
            for loop in ls:
                for chain, nb in loop:
                    for v in (chain[0], chain[-1]):
                        corner_regions.setdefault(v, set()).update({r, nb})
        iso_chains, iso_corner = _split_chains(V, loops, fits)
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
            vpos[v] = moved.corners[v] = p
            vtx[v] = BRepBuilderAPI_MakeVertex(_pnt(p)).Vertex()
            facets.vertex(v, p, vtx[v])
        # the seam of a periodic face away from its corners: ShapeFix splits a boundary edge
        # where the face crosses the seam, and next to a corner the piece is shorter than the
        # sewing tolerance; sewing then makes it a degenerated edge, which a STEP file cannot
        # hold (the round trip loses it). Same geometry, other parametrisation.
        for r, (k, g) in fits.items():
            ax = surface_axis(k, g, pts_of[r])
            if ax is None:
                continue
            xdir = open_seam(ax[0], ax[1], V, T[labels == r])
            pts = [vpos[v] for v, regs in corner_regions.items() if r in regs]
            if xdir is None and pts:
                xdir = seam_direction(ax[0], ax[1], pts)
            if xdir is not None:
                surf[r] = make_surface(k, g, pts_of[r], xdir)
        edges: dict[tuple, Any] = {}
        starts = {} if moved.kept_edges else rim_starts(V, loops, fits, surf, vpos, moved)

        def made(key: tuple[int, ...], a: int, b: int, c, v0, v1) -> bool:
            """The edge of a chain between regions ``a`` and ``b`` on its curve ``c``, with its
            trimming curves on freeform surfaces."""
            # (the parameters are given: a closed curve's two ends are one vertex)
            mk = c and BRepBuilderAPI_MakeEdge(c, v0, v1, c.FirstParameter(), c.LastParameter())
            if not (mk and mk.IsDone()):
                return False
            edges[key], moved.edges[key] = mk.Edge(), c
            for r in {a, b}:
                if fits[r][0] == "bspline":
                    trim = moved.trim(r, c, partial(trim_curve, fits[r][1]["surface"], c))
                    add_trim(edges[key], surf[r], trim)
            return True

        def edge(chain: list[int], a: int, b: int):
            fwd = tuple(chain)
            rev = tuple(reversed(chain))
            key = min(fwd, rev)
            if key not in edges and key in iso_chains:
                edges[key] = _iso_edge(iso_chains[key], vpos[key[0]], vpos[key[-1]],
                                       vtx[key[0]], vtx[key[-1]])  # fmt: skip
            if key not in edges and (c := moved.kept_edges.get(key)):
                v0, v1, start = vtx[key[0]], vtx[key[-1]], c.Value(c.FirstParameter())
                if key[0] == key[-1] and start.Distance(_pnt(vpos[key[0]])) > 1e-7:
                    v0 = v1 = BRepBuilderAPI_MakeVertex(start).Vertex()
                if not made(key, a, b, c, v0, v1):
                    raise ValueError("a kept edge cannot be made")
            raws, free = [V[list(key)]], "bspline" in (fits[a][0], fits[b][0])
            place = moved.placing(surf, (a, b), raws[0]) if key not in edges else []
            if free and len(place) == 2 and not {key[0], key[-1]} & iso_corner.keys():
                raws.insert(0, _densified(raws[0]))  # and the vertices alone if that fails
            while key not in edges:
                pts = np.array([moved(surf, place, p) if place else p for p in raws.pop(0)])
                pts = _clip_at_iso(pts, key, iso_corner, fits, a, b, vpos)
                v0, v1 = vtx[key[0]], vtx[key[-1]]
                closed = key[0] == key[-1] and key[0] not in cut  # (else from that corner)
                pts[0], pts[-1] = vpos[key[0]], vpos[key[-1]]  # corners (on all surfaces there)
                if closed and free and len(pts) > 4:  # C0 where it starts: at a corner, not round
                    q = pts[:-1]  # it (periodic, it loops at a thin trailing edge)
                    q = from_point(q, starts[key]) if key in starts else from_sharpest(q)
                    pts = np.r_[q, q[:1]]
                    v0 = v1 = BRepBuilderAPI_MakeVertex(_pnt(q[0])).Vertex()
                pts = ordered_points(pts, closed)
                if len(pts) < 2:
                    raise ValueError("edge without points")
                if fits[a][0] == fits[b][0] == "plane" and not closed:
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
            e = edges[key]
            return e if fwd == key else e.Reversed()

        faces = []

        def region_wire(r, loop):
            mw = BRepBuilderAPI_MakeWire()
            for chain, nb in loop:
                if nb in fits:
                    mw.Add(topods.Edge(edge(chain, r, nb)))
                    continue
                for v in chain[1:-1]:  # on the fitted surface, then shared with the facets
                    facets.vertex(int(v), moved(surf, (r,), V[v]))
                for v, w in zip(chain[:-1], chain[1:], strict=True):
                    facets.bend(int(v), int(w), lambda p: _project(surf[r], p)[0],
                                sew_tolerance_mm)  # fmt: skip
                for e in facets.polyline(chain):
                    mw.Add(topods.Edge(e))
            return mw

        for r in sorted(fits):
            wires = []
            for loop in loops[r]:
                try:  # a failure here is this region's (its caller may leave it faceted)
                    mw = region_wire(r, loop)
                except (ValueError, RuntimeError, IndexError) as exc:
                    bad[r] = f"edges of region {r}: {exc}"
                    break
                if not mw.IsDone():
                    bad[r] = f"wire of region {r}"
                    break
                wires.append(mw.Wire())
            if r in bad:
                continue
            # the wires follow the mesh (material on the left of the outward normal); on a
            # concave region the surface's own normal points inward, so the wires are reversed
            # for the surface (else the face would be the complement of the region) and the
            # face is reversed afterwards. Judged at one triangle; the area decides: a face whose
            # area is not the mesh region's is the complement (a sphere band whose seam crosses
            # it), so the other side is tried, and then the solid is not built
            tri = np.flatnonzero(labels == r)
            t = V[T[tri[len(tri) // 2]]]
            _q, n_s = _project(surf[r], t.mean(axis=0))
            inward = bool(n_s @ np.cross(t[1] - t[0], t[2] - t[0]) < 0)
            mesh_area = triangle_area(V, T[tri])
            try:
                face = pick_face(surf[r], wires, inward, mesh_area, inside=t.mean(axis=0),
                                 region=(V, T[tri]))  # fmt: skip
            except (ValueError, RuntimeError, IndexError) as exc:  # OpenCascade raised
                face, bad[r] = None, f"face of region {r}: {type(exc).__name__}: {exc}"
            if face is None:
                bad.setdefault(r, f"face of region {r}: area is not the region's")
            faces.append(face)
        if bad:
            r = min(bad)
            return None, {**info, "failed": bad[r], "failed_region": r, "failed_regions": bad}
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
        solid = _solid_from_shell_shape(sew.SewedShape(), faces[:n_fitted])
        if solid is None:
            return None, {**info, "failed": "no closed shell after sewing"}
        built = ShapeHandle.from_shape(solid, origin)
        if any(_closed_bspline(BRep_Tool.Surface(f)) for f in faces):
            built = _as_step(built, origin)
        shells, wanted = built.index.counts.get("shells"), mesh_shells(T)
        if len(built.index.faces) != len(faces) or shells != wanted:
            why = (f"sewing kept {len(built.index.faces)} of {len(faces)} faces in {shells} "
                   f"shell(s), the mesh has {wanted}")  # fmt: skip
            lost = lost_faces(faces[:n_fitted], largest_shells(built.shape, wanted))
            return None, {**info, "failed": why, "failed_regions": {
                sorted(fits)[i]: f"{why}: that of region {sorted(fits)[i]} was cut or left out"
                for i in lost}}  # fmt: skip
        i = changed_face(faces[:n_fitted], [built.index.face(e) for e in built.index.faces])
        if i is not None:  # one face per fitted region, in the order of sorted(fits)
            r = sorted(fits)[i]
            return None, {**info, "failed": f"face of region {r}: its area changed in the solid",
                          "failed_region": r}  # fmt: skip
        if off := same_area(faces, [built.index.face(e) for e in built.index.faces]):
            why = f"solid area {off[1]:.6g} is not its faces' {off[0]:.6g}"
            return None, {**info, "failed": why}
        info.update(n_faces=len(faces), n_edges=len(edges), n_vertices=len(vtx),
                    facet_faces=len(faces) - n_fitted, corner_move_max_mm=max(
                        (float(np.linalg.norm(p - V[v])) for v, p in moved.corners.items()),
                        default=0.0))  # fmt: skip
        if not analyzer_report(built).valid:
            of = invalid_faces(faces[:n_fitted], [built.index.face(e) for e in built.index.faces])
            info["invalid_regions"] = [sorted(fits)[i] for i in of]
        return built, info


def _touching(T: np.ndarray, labels: np.ndarray, fits: dict, tri: np.ndarray) -> list[int]:
    """The fitted regions with a corner of triangle ``tri``, the smallest first."""
    near = np.unique(labels[np.isin(T, tri).any(axis=1)]).tolist()
    return sorted((r for r in near if r in fits), key=lambda r: int((labels == r).sum()))


__all__ = ["analytic_solid", "faceted_solid", "make_surface", "on_surfaces"]
