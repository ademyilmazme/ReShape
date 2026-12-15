"""B-Rep construction from a segmented triangle mesh (Mode 1 As-Is, R1/R2).

``faceted_solid``: every triangle becomes a planar face on shared vertices and edges, the shell
becomes a solid, and coplanar faces are merged (``ShapeUpgrade_UnifySameDomain``). Valid for a
closed, consistently oriented 2-manifold mesh; exact where the part is planar, faceted elsewhere.

``analytic_solid``: one face per region on its fitted analytic surface. Region boundaries are
followed on the mesh; a corner (where the neighbouring region changes along a boundary loop) is
placed where the surfaces meeting there intersect, every boundary chain between corners becomes
an edge on the intersection of the two surfaces (a line segment between two planes, else a
B-spline through the chain points moved onto both surfaces), faces are built on their surfaces
from these shared edges, fixed by ``ShapeFix`` and sewn into a solid. The caller validates the
result; nothing here relaxes a check.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from OCC.Core.BRep import BRep_Builder
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeSolid,
    BRepBuilderAPI_MakeVertex,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Sewing,
)
from OCC.Core.GC import GC_MakeSegment
from OCC.Core.Geom import (
    Geom_ConicalSurface,
    Geom_CylindricalSurface,
    Geom_Plane,
    Geom_SphericalSurface,
    Geom_ToroidalSurface,
)
from OCC.Core.GeomAPI import GeomAPI_Interpolate, GeomAPI_ProjectPointOnSurf
from OCC.Core.GeomLProp import GeomLProp_SLProps
from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pnt
from OCC.Core.ShapeFix import ShapeFix_Face, ShapeFix_Shape
from OCC.Core.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCC.Core.TColgp import TColgp_HArray1OfPnt
from OCC.Core.TopAbs import TopAbs_FACE, TopAbs_SHELL
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopoDS import TopoDS_Shell, topods

from .guard import occ_guard
from .shapes import ShapeHandle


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
    fix = ShapeFix_Shape(mk.Solid())
    fix.Perform()
    return fix.Shape()


def faceted_solid(V: np.ndarray, T: np.ndarray, origin: str = "faceted") -> ShapeHandle:
    """A solid of planar triangle faces on shared vertices/edges, coplanar faces merged."""
    with occ_guard("faceted_solid"):
        verts = [BRepBuilderAPI_MakeVertex(_pnt(p)).Vertex() for p in V]
        edges: dict[tuple[int, int], Any] = {}

        def edge(a: int, b: int):
            k = (min(a, b), max(a, b))
            if k not in edges:
                edges[k] = BRepBuilderAPI_MakeEdge(verts[k[0]], verts[k[1]]).Edge()
            e = edges[k]
            return e if a < b else e.Reversed()

        shell = TopoDS_Shell()
        bld = BRep_Builder()
        bld.MakeShell(shell)
        for a, b, c in T:
            p = V[[a, b, c]]
            if np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) < 1e-12 or len({a, b, c}) < 3:
                continue  # degenerate triangle: no face
            mw = BRepBuilderAPI_MakeWire()
            for x, y in ((a, b), (b, c), (c, a)):
                mw.Add(topods.Edge(edge(int(x), int(y))))
            if not mw.IsDone():
                continue
            mf = BRepBuilderAPI_MakeFace(mw.Wire(), True)
            if mf.IsDone():
                bld.Add(shell, mf.Face())
        mk = BRepBuilderAPI_MakeSolid(shell)
        solid = mk.Solid()
        uni = ShapeUpgrade_UnifySameDomain(solid, True, True, False)
        uni.Build()
        fix = ShapeFix_Shape(uni.Shape())
        fix.Perform()
        return ShapeHandle.from_shape(fix.Shape(), origin)


# -- analytic surfaces ---------------------------------------------------------------------------


def make_surface(kind: str, g: dict, P: np.ndarray):
    """OCC surface of a fitted primitive (``recon.fits`` conventions); ``P`` are region points
    (they place the cone's reference circle)."""
    if kind == "plane":
        n = np.asarray(g["n"], float)
        return Geom_Plane(_pnt(n * g["d"]), gp_Dir(*n))
    if kind == "cylinder":
        return Geom_CylindricalSurface(gp_Ax3(_pnt(g["p0"]), gp_Dir(*g["a"])), float(g["R"]))
    if kind == "sphere":
        return Geom_SphericalSurface(gp_Ax3(_pnt(g["c"]), gp_Dir(0, 0, 1)), float(g["R"]))
    if kind == "torus":
        ax = gp_Ax3(_pnt(g["c"]), gp_Dir(*g["a"]))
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
        return Geom_ConicalSurface(gp_Ax3(_pnt(loc), gp_Dir(*a)), beta, abs(h0 * np.tan(beta)))
    raise ValueError(f"no surface for {kind!r}")


def _project(surf, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest point on ``surf`` and the unit normal there."""
    pr = GeomAPI_ProjectPointOnSurf(_pnt(p), surf)
    if pr.NbPoints() == 0:
        raise ValueError("projection failed")
    u, v = pr.LowerDistanceParameters()
    q = pr.NearestPoint()
    props = GeomLProp_SLProps(surf, u, v, 1, 1e-9)
    n = props.Normal() if props.IsNormalDefined() else gp_Dir(0, 0, 1)
    return np.array(q.Coord()), np.array(n.Coord())


def on_surfaces(surfs, p0: np.ndarray, iterations: int = 30) -> np.ndarray:
    """Point near ``p0`` on all ``surfs`` (2: on their intersection curve; 3+: the corner),
    by Gauss-Newton on the signed distances with minimal-norm steps."""
    p = np.asarray(p0, float).copy()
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


def _segments(loop: list[tuple[int, int, int]]) -> list[tuple[list[int], int]]:
    """Split a loop where the neighbour changes: (vertex chain, neighbour) segments. A loop with
    one neighbour is one closed segment starting at its smallest vertex."""
    nbs = [h[2] for h in loop]
    cut = [i for i in range(len(loop)) if nbs[i] != nbs[i - 1]]
    if not cut:
        k = int(np.argmin([h[0] for h in loop]))
        rot = loop[k:] + loop[:k]
        return [([h[0] for h in rot] + [rot[0][0]], nbs[0])]
    segs = []
    for j, i0 in enumerate(cut):
        i1 = cut[(j + 1) % len(cut)]
        idx = list(range(i0, i1 if i1 > i0 else i1 + len(loop)))
        chain = [loop[i % len(loop)][0] for i in idx] + [loop[i1 % len(loop)][0]]
        segs.append((chain, nbs[i0]))
    return segs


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
    face or the solid cannot be built."""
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
        vtx: dict[int, Any] = {}
        vpos: dict[int, np.ndarray] = {}
        for v, regs in corner_regions.items():
            if -1 in regs:
                return None, {**info, "failed": "open mesh boundary"}
            p = on_surfaces([surf[r] for r in sorted(regs)], V[v])
            vpos[v] = p
            vtx[v] = BRepBuilderAPI_MakeVertex(_pnt(p)).Vertex()
        edges: dict[tuple, Any] = {}

        def edge(chain: list[int], a: int, b: int):
            fwd = tuple(chain)
            rev = tuple(reversed(chain))
            key = min(fwd, rev)
            if key not in edges:
                pts = np.array([on_surfaces([surf[a], surf[b]], V[i]) for i in key])
                v0, v1 = vtx[key[0]], vtx[key[-1]]
                closed = key[0] == key[-1]
                if not closed:  # the ends are the corners (on all surfaces meeting there)
                    pts[0] = vpos[key[0]]
                    pts[-1] = vpos[key[-1]]
                else:
                    pts[0] = pts[-1] = vpos[key[0]]
                if fits[a][0] == fits[b][0] == "plane" and not closed:
                    seg = GC_MakeSegment(_pnt(pts[0]), _pnt(pts[-1])).Value()
                    edges[key] = BRepBuilderAPI_MakeEdge(seg, v0, v1).Edge()
                else:
                    q = pts[:-1] if closed else pts
                    arr = TColgp_HArray1OfPnt(1, len(q))
                    for i, p in enumerate(q):
                        arr.SetValue(i + 1, _pnt(p))
                    itp = GeomAPI_Interpolate(arr, closed, 1e-9)
                    itp.Perform()
                    if not itp.IsDone():
                        raise ValueError("edge interpolation failed")
                    edges[key] = BRepBuilderAPI_MakeEdge(itp.Curve(), v0, v1).Edge()
            e = edges[key]
            return e if fwd == key else e.Reversed()

        faces = []
        for r in sorted(fits):
            wires = []
            for loop in loops[r]:
                mw = BRepBuilderAPI_MakeWire()
                for chain, nb in _segments(loop):
                    mw.Add(topods.Edge(edge(chain, r, nb)))
                if not mw.IsDone():
                    return None, {**info, "failed": f"wire of region {r}"}
                wires.append(mw.Wire())
            # the wires follow the mesh (material on the left of the outward normal); on a
            # concave region the surface's own normal points inward, so the wires are reversed
            # for the surface (else the face would be the complement of the region) and the
            # face is reversed afterwards
            tri = np.flatnonzero(labels == r)
            t = V[T[tri[len(tri) // 2]]]
            n_mesh = np.cross(t[1] - t[0], t[2] - t[0])
            _q, n_s = _project(surf[r], t.mean(axis=0))
            inward = bool(n_s @ n_mesh < 0)
            if inward:
                wires = [topods.Wire(w.Reversed()) for w in wires]
            if not wires:  # a closed region (a whole sphere or torus): the natural bounds
                mf = BRepBuilderAPI_MakeFace(surf[r], 1e-7)
            else:
                mf = BRepBuilderAPI_MakeFace(surf[r], wires[0], True)
                for w in wires[1:]:
                    mf.Add(w)
            if not mf.IsDone():
                return None, {**info, "failed": f"face of region {r}"}
            fix = ShapeFix_Face(mf.Face())
            fix.Perform()
            face = topods.Face(fix.Face())
            if inward:
                face.Reverse()
            faces.append(face)
        sew = BRepBuilderAPI_Sewing(sew_tolerance_mm)
        for f in faces:
            sew.Add(f)
        sew.Perform()
        solid = _solid_from_shell_shape(sew.SewedShape())
        if solid is None:
            return None, {**info, "failed": "no closed shell after sewing"}
        built = ShapeHandle.from_shape(solid, origin)
        if len(built.index.faces) != len(faces) or built.index.counts.get("shells") != 1:
            return None, {**info, "failed": f"sewing kept {len(built.index.faces)} of "
                                            f"{len(faces)} faces in one shell"}  # fmt: skip
        info.update(n_faces=len(faces), n_edges=len(edges), n_vertices=len(vtx))
        return built, info


__all__ = ["analytic_solid", "faceted_solid", "make_surface", "on_surfaces"]
