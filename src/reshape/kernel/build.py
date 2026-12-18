"""B-Rep construction from a segmented triangle mesh (Mode 1 As-Is, R1/R2).

``faceted_solid`` (``kernel.facets``): every triangle a planar face, coplanar faces merged.

``analytic_solid``: one face per region on its fitted analytic surface. Region boundaries are
followed on the mesh; a corner (where the neighbouring region changes along a boundary loop) is
placed where the surfaces meeting there intersect, every boundary chain between corners becomes
an edge on the intersection of the two surfaces (a line segment between two planes, else a
B-spline through the chain points moved onto both surfaces), faces are built on their surfaces
from these shared edges, fixed by ``ShapeFix`` and sewn into a solid. The caller validates the
result; nothing here relaxes a check.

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

from pathlib import Path
from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Builder, BRep_Tool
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
from OCC.Core.GeomAPI import (
    GeomAPI_Interpolate,
    GeomAPI_ProjectPointOnCurve,
    GeomAPI_ProjectPointOnSurf,
)
from OCC.Core.GeomConvert import geomconvert
from OCC.Core.GeomLProp import GeomLProp_SLProps
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Ax3, gp_Dir, gp_Pnt
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Surface
from OCC.Core.ShapeFix import ShapeFix_Shape
from OCC.Core.TColgp import TColgp_Array2OfPnt, TColgp_HArray1OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_SHELL
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Shell, topods

from .buildface import AREA_REL, _closed_bspline, face_area, pick_face, triangle_area
from .facets import Facets, faceted_solid
from .guard import occ_guard
from .seam import open_seam, seam_direction, surface_axis
from .shapes import ShapeHandle
from .tangency import TANGENT_GAP_MM, is_tangent, ordered_points, refine_tangent


def _pnt(p) -> gp_Pnt:
    return gp_Pnt(float(p[0]), float(p[1]), float(p[2]))


def _solid_from_shell_shape(sewn) -> Any:
    ex = TopExp_Explorer(sewn, TopAbs_SHELL)
    if ex.More():
        shell = topods.Shell(ex.Current())
    else:  # sewing one closed face (a whole sphere) returns the face: wrap it in a shell
        shell, bld = TopoDS_Shell(), BRep_Builder()
        bld.MakeShell(shell)
        fx = TopExp_Explorer(sewn, TopAbs_FACE)
        if not fx.More():
            return None
        while fx.More():
            bld.Add(shell, fx.Current())
            fx.Next()
    mk = BRepBuilderAPI_MakeSolid(shell)
    if not mk.IsDone():
        return None
    # first without reorienting the wires of faces: each face's side was chosen by its area
    # (``buildface``), and on a closed surface (a sphere band) ShapeFix's reorientation makes a
    # face the complement of its region; when that leaves the solid invalid (a hole wire of a
    # planar face the wrong way round), the full fix (the caller checks the areas)
    out = None
    for reorient in (False, True):
        fix = ShapeFix_Shape(mk.Solid())
        if not reorient:
            fix.FixFaceTool().SetFixOrientationMode(0)
        fix.Perform()
        out = fix.Shape()
        if BRepCheck_Analyzer(out).IsValid():
            break
    return out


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
        return Geom_SphericalSurface(_ax3(g["c"], (0.0, 0.0, 1.0), xdir), float(g["R"]))
    if kind == "torus":
        if 0.0 < float(g["R"]) < float(g["r"]):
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


def _project(surf, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest point on ``surf`` and the unit normal there. Where no orthogonal projection
    exists (the nearest point is on the boundary of a bounded surface, e.g. a B-spline's
    domain edge), ``ShapeAnalysis_Surface`` gives the nearest point including the boundary."""
    pr = GeomAPI_ProjectPointOnSurf(_pnt(p), surf)
    if pr.NbPoints() > 0:
        u, v = pr.LowerDistanceParameters()
        q = pr.NearestPoint()
    else:
        uv = ShapeAnalysis_Surface(surf).ValueOfUV(_pnt(p), 1e-9)
        u, v = uv.X(), uv.Y()
        q = surf.Value(u, v)
    props = GeomLProp_SLProps(surf, u, v, 1, 1e-9)
    if not props.IsNormalDefined() and pr.NbPoints() == 0:
        raise ValueError("projection failed")
    n = props.Normal() if props.IsNormalDefined() else gp_Dir(0, 0, 1)
    return np.array(q.Coord()), np.array(n.Coord())


def on_surfaces(surfs, p0: np.ndarray, iterations: int = 30) -> np.ndarray:
    """Point near ``p0`` on all ``surfs`` (2: on their intersection curve; 3+: the corner),
    by Gauss-Newton on the signed distances with minimal-norm steps."""
    p = np.asarray(p0, float).copy()
    if len(surfs) == 2 and is_tangent(*(_project(sf, p)[1] for sf in surfs)):
        # a G1 edge: the point where the surfaces are parallel (``tangency``), if it is on both
        q = refine_tangent(surfs, p, _project)
        if q is not p and max(float(np.linalg.norm(q - _project(sf, q)[0])) for sf in surfs) <= (
            TANGENT_GAP_MM
        ):
            return q
    for _ in range(iterations):
        rows, r = [], []
        for s in surfs:
            q, n = _project(s, p)
            rows.append(n)
            r.append(float(n @ (q - p)))
        N, r = np.asarray(rows), np.asarray(r)
        step = np.linalg.lstsq(N, r, rcond=None)[0]
        p += step
        if np.linalg.norm(step) < 1e-12:
            break
    return p


def _loops(T: np.ndarray, labels: np.ndarray, region: int) -> list[list[tuple[int, int, int]]]:
    """Boundary loops of a region as (vertex, next vertex, neighbour label) half-edges, in the
    triangles' orientation (material on the left for an outward-oriented mesh)."""
    opp: dict[tuple[int, int], int] = {}
    for t, (a, b, c) in enumerate(T):
        for x, y in ((a, b), (b, c), (c, a)):
            opp[(int(x), int(y))] = t
    nxt: dict[int, tuple[int, int]] = {}
    for t in np.flatnonzero(labels == region):
        a, b, c = (int(x) for x in T[t])
        for x, y in ((a, b), (b, c), (c, a)):
            o = opp.get((y, x))
            if o is None or labels[o] != region:
                nxt[x] = (y, -1 if o is None else int(labels[o]))
    loops, seen = [], set()
    for start in sorted(nxt):
        if start in seen:
            continue
        loop, v = [], start
        while v not in seen and v in nxt:
            seen.add(v)
            w, nb = nxt[v]
            loop.append((v, w, nb))
            v = w
        loops.append(loop)
    return loops


def _start_key(v: int) -> int:
    """Order of the possible start vertices of a closed boundary edge: a fixed scramble of the
    vertex index. The smallest index itself would put the starts of the two circles of a band
    face (a cylinder between two closed edges) on one line: a tessellation numbers the original
    seam's vertices first. ``ShapeFix_Face`` closes such a face with a seam through one start
    vertex, which then split the other circle a fraction of a micrometre from its start: sewing
    made that piece a degenerated edge, and a STEP file has none (the edge was lost in the
    round trip)."""
    return (int(v) * 2654435761) % 4294967296


def _segments(loop: list[tuple[int, int, int]]) -> list[tuple[list[int], int]]:
    """Split a loop where the neighbour changes: (vertex chain, neighbour) segments. A loop with
    one neighbour is one closed segment starting at the vertex of smallest ``_start_key`` (the
    same vertex from both faces of the edge)."""
    nbs = [h[2] for h in loop]
    cut = [i for i in range(len(loop)) if nbs[i] != nbs[i - 1]]
    if not cut:
        k = int(np.argmin([_start_key(h[0]) for h in loop]))
        rot = loop[k:] + loop[:k]
        return [([h[0] for h in rot] + [rot[0][0]], nbs[0])]
    segs = []
    for j, i0 in enumerate(cut):
        i1 = cut[(j + 1) % len(cut)]
        idx = list(range(i0, i1 if i1 > i0 else i1 + len(loop)))
        chain = [loop[i % len(loop)][0] for i in idx] + [loop[i1 % len(loop)][0]]
        segs.append((chain, nbs[i0]))
    return segs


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
            for chain, nb in _segments(loop):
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


def _iso_corner(fs, u: float, others, p0: np.ndarray) -> np.ndarray:
    """Point of the iso-parameter line ``u`` of ``fs`` on the surfaces ``others`` (one: the
    line meets it; none: the nearest line point), from ``p0``."""
    v = float(fs.closest(p0[None])[0][0, 1])
    if not others:
        return fs.evaluate(u, v)[0]

    def f(t):
        x = fs.evaluate(u, t)[0]
        q, n = _project(others[0], x)
        return float(n @ (x - q)), x

    a, b = v, min(v + 1e-4, 1.0) if v < 1.0 else v - 1e-4
    fa, _x = f(a)
    fb, x = f(b)
    for _ in range(60):  # secant iterations on the signed distance along the line
        if abs(fb) < 1e-12 or fb == fa:
            break
        c = min(max(b - fb * (b - a) / (fb - fa), 0.0), 1.0)
        a, fa = b, fb
        b = c
        fb, x = f(b)
    p = x
    if len(others) > 1:  # more than three faces meet: the corner closest to all of them
        p = on_surfaces(others, p)
    return p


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
) -> tuple[ShapeHandle | None, dict[str, Any]]:
    """Analytic B-Rep from a segmented mesh (see the module notes); ``(None, info)`` when a
    face or the solid cannot be built. Regions of ``labels`` not in ``fits`` are faceted."""
    info: dict[str, Any] = {"n_regions": len(fits)}
    with occ_guard("analytic_solid"):
        surf = {r: make_surface(k, g, V[np.unique(T[labels == r])]) for r, (k, g) in fits.items()}
        loops = {r: _loops(T, labels, r) for r in fits}
        corner_regions: dict[int, set[int]] = {}
        for r, ls in loops.items():
            for loop in ls:
                for chain, nb in _segments(loop):
                    for v in (chain[0], chain[-1]):
                        corner_regions.setdefault(v, set()).update({r, nb})
        iso_chains, iso_corner = _split_chains(V, loops, fits)
        vtx: dict[int, Any] = {}
        vpos: dict[int, np.ndarray] = {}
        facets = Facets(V)
        for v, regs in corner_regions.items():
            if -1 in regs:
                return None, {**info, "failed": "open mesh boundary"}
            if v in iso_corner:  # on the split line of a wrapped freeform region
                fs, u_s, pair = iso_corner[v]
                others = [surf[r] for r in sorted(regs - set(pair))]
                p = _iso_corner(fs, u_s, others, V[v])
            else:
                fitted = [surf[r] for r in sorted(regs) if r in surf]
                p = on_surfaces(fitted, V[v]) if fitted else V[v]
            vpos[v] = p
            vtx[v] = BRepBuilderAPI_MakeVertex(_pnt(p)).Vertex()
            facets.vertex(v, p, vtx[v])
        # the seam of a periodic face away from its corners: ShapeFix splits a boundary edge
        # where the face crosses the seam, and next to a corner the piece is shorter than the
        # sewing tolerance; sewing then makes it a degenerated edge, which a STEP file cannot
        # hold (the round trip loses it). Same geometry, other parametrisation.
        for r, (k, g) in fits.items():
            ax = surface_axis(k, g)
            if ax is None:
                continue
            xdir = open_seam(ax[0], ax[1], V, T[labels == r])
            pts = [vpos[v] for v, regs in corner_regions.items() if r in regs]
            if xdir is None and pts:
                xdir = seam_direction(ax[0], ax[1], pts)
            if xdir is not None:
                surf[r] = make_surface(k, g, V[np.unique(T[labels == r])], xdir)
        edges: dict[tuple, Any] = {}

        def edge(chain: list[int], a: int, b: int):
            fwd = tuple(chain)
            rev = tuple(reversed(chain))
            key = min(fwd, rev)
            if key not in edges and key in iso_chains:
                edges[key] = _iso_edge(iso_chains[key], vpos[key[0]], vpos[key[-1]],
                                       vtx[key[0]], vtx[key[-1]])  # fmt: skip
            raws, free = [V[list(key)]], "bspline" in (fits[a][0], fits[b][0])
            if free and not {key[0], key[-1]} & iso_corner.keys():
                raws.insert(0, _densified(raws[0]))  # and the vertices alone if that fails
            while key not in edges:
                pts = np.array([on_surfaces([surf[a], surf[b]], p) for p in raws.pop(0)])
                pts = _clip_at_iso(pts, key, iso_corner, fits, a, b, vpos)
                v0, v1 = vtx[key[0]], vtx[key[-1]]
                closed = key[0] == key[-1]
                pts[0], pts[-1] = vpos[key[0]], vpos[key[-1]]  # corners (on all surfaces there)
                pts = ordered_points(pts, closed)
                if len(pts) < 2:
                    raise ValueError("edge without points")
                if fits[a][0] == fits[b][0] == "plane" and not closed:
                    seg = GC_MakeSegment(_pnt(pts[0]), _pnt(pts[-1])).Value()
                    edges[key] = BRepBuilderAPI_MakeEdge(seg, v0, v1).Edge()
                    continue
                q = pts[:-1] if closed else pts
                if closed and free and len(q) > 3:  # from its sharpest turn, C0 there (periodic,
                    t = np.roll(q, -1, axis=0) - q  # it loops at a thin trailing edge)
                    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-300)
                    q = np.roll(q, -int(np.argmin((t * np.roll(t, 1, axis=0)).sum(axis=1))), axis=0)
                    q, v0 = np.r_[q, q[:1]], BRepBuilderAPI_MakeVertex(_pnt(q[0])).Vertex()
                    v1 = v0
                arr = TColgp_HArray1OfPnt(1, len(q))
                for i, p in enumerate(q):
                    arr.SetValue(i + 1, _pnt(p))
                itp = GeomAPI_Interpolate(arr, closed and not free, 1e-9)
                try:  # (the parameters given below: a closed curve's two ends are one vertex)
                    itp.Perform()
                    c = itp.Curve() if itp.IsDone() else None
                except RuntimeError:
                    c = None
                mk = c and BRepBuilderAPI_MakeEdge(c, v0, v1, c.FirstParameter(), c.LastParameter())
                if mk and mk.IsDone():
                    edges[key] = mk.Edge()
                elif not raws:
                    raise ValueError("edge interpolation failed")
            e = edges[key]
            return e if fwd == key else e.Reversed()

        faces = []

        def region_wire(r, loop):
            mw = BRepBuilderAPI_MakeWire()
            for chain, nb in _segments(loop):
                if nb in fits:
                    mw.Add(topods.Edge(edge(chain, r, nb)))
                    continue
                for v in chain[1:-1]:  # on the fitted surface, then shared with the facets
                    facets.vertex(int(v), on_surfaces([surf[r]], V[v]))
                for e in facets.polyline(chain):
                    mw.Add(topods.Edge(e))
            return mw

        for r in sorted(fits):
            wires = []
            for loop in loops[r]:
                try:  # a failure here is this region's (its caller may leave it faceted)
                    mw = region_wire(r, loop)
                except (ValueError, RuntimeError) as exc:
                    return None, {**info, "failed": f"edges of region {r}: {exc}",
                                  "failed_region": r}  # fmt: skip
                if not mw.IsDone():
                    return None, {**info, "failed": f"wire of region {r}", "failed_region": r}
                wires.append(mw.Wire())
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
            face = pick_face(surf[r], wires, inward, mesh_area, inside=t.mean(axis=0))
            if face is None:
                return None, {**info, "failed": f"face of region {r}: area is not the region's",
                              "failed_region": r}  # fmt: skip
            faces.append(face)
        n_fitted = len(faces)
        for a, b, c in T[~np.isin(labels, list(fits))]:
            f = facets.face(int(a), int(b), int(c))
            if f is not None:  # a degenerate triangle has no face
                faces.append(f)
        sew = BRepBuilderAPI_Sewing(sew_tolerance_mm)
        for f in faces:
            sew.Add(f)
        sew.Perform()
        solid = _solid_from_shell_shape(sew.SewedShape())
        if solid is None:
            return None, {**info, "failed": "no closed shell after sewing"}
        built = ShapeHandle.from_shape(solid, origin)
        if any(_closed_bspline(BRep_Tool.Surface(f)) for f in faces):
            built = _as_step(built, origin)
        if len(built.index.faces) != len(faces) or built.index.counts.get("shells") != 1:
            return None, {**info, "failed": f"sewing kept {len(built.index.faces)} of "
                                            f"{len(faces)} faces in one shell"}  # fmt: skip
        want = sum(face_area(f) for f in faces)
        got = sum(face_area(built.index.face(e)) for e in built.index.faces)
        if abs(got - want) > AREA_REL * want:
            return None, {**info, "failed": f"solid area {got:.6g} is not its faces' {want:.6g}"}
        info.update(n_faces=len(faces), n_edges=len(edges), n_vertices=len(vtx),
                    facet_faces=len(faces) - n_fitted)  # fmt: skip
        return built, info


__all__ = ["analytic_solid", "faceted_solid", "make_surface", "on_surfaces"]
