"""Phase 2a experiment: B-Rep assembly from a surface arrangement.

Given regions of a mesh and an analytic surface fitted to each region:

1. blends: a cylinder / torus / sphere region tangent (fitted normals within ``TANGENT_DEG``)
   to at least two neighbours along its boundary, spanning less than ``BLEND_SPAN_DEG``
   around its axis, is a blend of radius = its (minor) radius;
2. primary surfaces (all other regions; equal surfaces merged) are extended over the mesh's
   enlarged box and intersected (``BOPAlgo_MakerVolume``): a cell complex whose faces lie on
   the fitted surfaces and whose edges are their exact intersections;
3. a cell is kept when its deepest probe point is inside the mesh (signed distance); the
   boundary of the kept cells is the solid; faces on one surface are unified;
4. blends are rebuilt as fillets of the edges between their two tangent neighbours.

The topology (faces, edges, vertices) therefore comes from the surfaces, not from the mesh's
region boundaries. Compared with ``kernel.build.analytic_solid`` on the same fits.
"""

from __future__ import annotations

import math
import time

import numpy as np

TANGENT_DEG = 4.0
BLEND_SPAN_DEG = 170.0
BOX_MARGIN = 0.15  # share of the diagonal the arrangement extends beyond the mesh box
SAME_SURFACE_TOL = 2.0  # equal surfaces: parameters within this many fit tolerances


# ------------------------------------------------------------------ fitting ------------------
def fit_regions(V, T, labels, tol: float, cap: float | None):
    """Analytic fit per label (the 1.3 acceptance: vertex distance and facet test)."""
    from reshape.recon import fits as F
    from reshape.recon.meshgraph import build_edge_table
    from reshape.recon.segment import _Ctx

    table = build_edge_table(V, T)
    ctx = _Ctx(table, cap)
    fits, unfit = {}, []
    for r in np.unique(labels):
        tris = np.flatnonzero(labels == r)
        _, P, FN, TC, VN = ctx.region_data(tris)
        W = ctx.weights(tris)
        f, ok = F.choose(
            F.TYPE_ORDER,
            lambda k, P=P, FN=FN, TC=TC, VN=VN, W=W: F.fit_type(k, P, FN, TC, VN, W),
            lambda g, tris=tris: (
                g.max_resid <= tol and ctx.facet_ok(g.kind, g.params, tris, tol).all()
            ),
            tol,
        )
        if ok and f is not None:
            fits[int(r)] = (f.kind, f.params)
        else:
            unfit.append(int(r))
    return fits, unfit, table


def _normals(kind: str, g: dict, P: np.ndarray) -> np.ndarray:
    """Unit normals (sign free) of a fitted analytic surface at points ``P`` near it."""
    if kind == "plane":
        return np.tile(np.asarray(g["n"], float), (len(P), 1))
    if kind == "sphere":
        d = P - np.asarray(g["c"], float)
    elif kind in ("cylinder", "cone"):
        a = np.asarray(g["a"], float)
        o = np.asarray(g["p0"] if kind == "cylinder" else g["apex"], float)
        r = P - o
        radial = r - np.outer(r @ a, a)
        if kind == "cylinder":
            d = radial
        else:
            ru = radial / np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-300)
            b = float(g["beta"])
            d = ru * math.cos(b) - np.outer(np.sign(r @ a) * math.sin(b), a)
    elif kind == "torus":
        a, c = np.asarray(g["a"], float), np.asarray(g["c"], float)
        r = P - c
        radial = r - np.outer(r @ a, a)
        ru = radial / np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-300)
        d = r - float(g["R"]) * ru
    else:
        raise ValueError(kind)
    return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-300)


def blends(V, T, labels, fits, table) -> dict[int, dict]:
    """Blend regions: {region: {"radius", "neighbours": tangent neighbour regions}}."""
    e_t = table.tri
    la, lb = labels[e_t[:, 0]], labels[e_t[:, 1]]
    out = {}
    for r, (kind, g) in fits.items():
        if kind not in ("cylinder", "torus", "sphere"):
            continue
        tangent = set()
        for s in set(lb[la == r].tolist()) | set(la[lb == r].tolist()):
            if s == r or s not in fits:
                continue
            sel = ((la == r) & (lb == s)) | ((la == s) & (lb == r))
            P = V[np.unique(table.edges[sel])]
            n1, n2 = _normals(kind, g, P), _normals(*fits[s], P)
            ang = np.degrees(np.arccos(np.clip(np.abs((n1 * n2).sum(1)), 0, 1)))
            if np.median(ang) <= TANGENT_DEG:
                tangent.add(int(s))
        if len(tangent) < 2:
            continue
        if kind == "cylinder":
            a, o = np.asarray(g["a"], float), np.asarray(g["p0"], float)
            P = V[np.unique(T[labels == r])] - o
            radial = P - np.outer(P @ a, a)
            e1 = radial[0] / np.linalg.norm(radial[0])
            e2 = np.cross(a, e1)
            ang = np.sort(np.arctan2(radial @ e2, radial @ e1))
            gaps = np.diff(np.concatenate([ang, ang[:1] + 2 * math.pi]))
            span = math.degrees(2 * math.pi - gaps.max())
            if span >= BLEND_SPAN_DEG:
                continue
            radius = float(g["R"])
        elif kind == "torus":
            radius = float(g["r"])
        else:
            radius = float(g["R"])
        out[r] = {"radius": radius, "neighbours": sorted(tangent)}
    # a blend's fillet edge lies between two primary surfaces; a blend whose tangent
    # neighbours are other blends (a corner / vertex blend) is made by filleting those
    for bi in out.values():
        bi["neighbours"] = [s for s in bi["neighbours"] if s not in out]
        bi["corner"] = len(bi["neighbours"]) < 2
    return out


# ------------------------------------------------------------------ arrangement --------------
def _same(k1, g1, k2, g2, tol: float) -> bool:
    if k1 != k2:
        return False
    if k1 == "plane":
        n1, n2 = np.asarray(g1["n"]), np.asarray(g2["n"])
        s = 1.0 if n1 @ n2 > 0 else -1.0
        return bool(np.degrees(np.arccos(min(1.0, abs(n1 @ n2)))) < 0.05
                    and abs(g1["d"] - s * g2["d"]) < tol)  # fmt: skip
    if k1 == "cylinder":
        a1, a2 = np.asarray(g1["a"]), np.asarray(g2["a"])
        d = np.asarray(g2["p0"]) - np.asarray(g1["p0"])
        off = np.linalg.norm(d - (d @ a1) * a1)
        return bool(abs(abs(a1 @ a2) - 1) < 1e-6 and off < tol and abs(g1["R"] - g2["R"]) < tol)
    return False


def _bounded_face(kind: str, g: dict, P: np.ndarray, box: np.ndarray):
    """A face on the fitted surface covering ``box`` (8 corners)."""
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace

    from reshape.kernel.build import make_surface

    s = make_surface(kind, g, P)
    tol = 1e-7
    if kind == "plane":
        pl = s.Pln()
        o = np.array(pl.Location().Coord())
        x, y = np.array(pl.XAxis().Direction().Coord()), np.array(pl.YAxis().Direction().Coord())
        u, v = (box - o) @ x, (box - o) @ y
        return BRepBuilderAPI_MakeFace(s, u.min(), u.max(), v.min(), v.max(), tol).Face()
    if kind == "cylinder":
        ax = s.Axis()
        o, a = np.array(ax.Location().Coord()), np.array(ax.Direction().Coord())
        h = (box - o) @ a
        return BRepBuilderAPI_MakeFace(s, 0.0, 2 * math.pi, h.min(), h.max(), tol).Face()
    if kind == "cone":
        ax = s.Axis()
        o, a = np.array(ax.Location().Coord()), np.array(ax.Direction().Coord())
        cb = math.cos(s.SemiAngle())
        v_apex = -s.RefRadius() / math.sin(s.SemiAngle())
        v = ((box - o) @ a) / cb
        vr = float(np.mean(((P - o) @ a) / cb))
        lo, hi = (max(v.min(), v_apex + 1e-6), v.max()) if vr > v_apex else (
            v.min(), min(v.max(), v_apex - 1e-6))  # fmt: skip
        return BRepBuilderAPI_MakeFace(s, 0.0, 2 * math.pi, lo, hi, tol).Face()
    if kind == "sphere":
        return BRepBuilderAPI_MakeFace(s, tol).Face()
    if kind == "torus":
        return BRepBuilderAPI_MakeFace(s, 0.0, 2 * math.pi, 0.0, 2 * math.pi, tol).Face()
    raise ValueError(kind)


def _faces_of(shape):
    from OCC.Core.TopAbs import TopAbs_FACE
    from OCC.Core.TopExp import TopExp_Explorer

    ex = TopExp_Explorer(shape, TopAbs_FACE)
    while ex.More():
        yield ex.Current()
        ex.Next()


def _solids_of(shape):
    from OCC.Core.TopAbs import TopAbs_SOLID
    from OCC.Core.TopExp import TopExp_Explorer

    ex = TopExp_Explorer(shape, TopAbs_SOLID)
    while ex.More():
        yield ex.Current()
        ex.Next()


def _face_probe(face, cell, delta: float):
    """Points just inside ``cell`` behind ``face`` (a 3x3 grid of its parameter box)."""
    from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
    from OCC.Core.BRepClass import BRepClass_FaceClassifier
    from OCC.Core.BRepLProp import BRepLProp_SLProps
    from OCC.Core.BRepTools import breptools
    from OCC.Core.gp import gp_Pnt2d
    from OCC.Core.TopAbs import TopAbs_IN, TopAbs_REVERSED

    u0, u1, v0, v1 = breptools.UVBounds(face)
    ad = BRepAdaptor_Surface(face)
    out = []
    for fu in (0.5, 0.25, 0.75):
        for fv in (0.5, 0.25, 0.75):
            u, v = u0 + fu * (u1 - u0), v0 + fv * (v1 - v0)
            if BRepClass_FaceClassifier(face, gp_Pnt2d(u, v), 1e-7).State() != TopAbs_IN:
                continue
            pr = BRepLProp_SLProps(ad, u, v, 1, 1e-9)
            if not pr.IsNormalDefined():
                continue
            n = np.array(pr.Normal().Coord())
            if face.Orientation() == TopAbs_REVERSED:
                n = -n
            p = np.array(pr.Value().Coord())
            out.append(p - delta * n)
            if len(out) >= 2:
                return out
    return out


def _probes(cell) -> np.ndarray:
    from OCC.Core.Bnd import Bnd_Box
    from OCC.Core.BRepBndLib import brepbndlib
    from OCC.Core.BRepClass3d import BRepClass3d_SolidClassifier
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.gp import gp_Pnt
    from OCC.Core.GProp import GProp_GProps
    from OCC.Core.TopAbs import TopAbs_IN

    b = Bnd_Box()
    brepbndlib.Add(cell, b)
    x0, y0, z0, x1, y1, z1 = b.Get()
    size = math.dist((x0, y0, z0), (x1, y1, z1))
    props = GProp_GProps()
    brepgprop.VolumeProperties(cell, props)
    cand = [np.array(props.CentreOfMass().Coord())]
    for f in _faces_of(cell):
        for frac in (0.05, 0.01):
            cand += _face_probe(f, cell, frac * size)
    clf = BRepClass3d_SolidClassifier(cell)
    keep = []
    for p in cand:
        clf.Perform(gp_Pnt(*p), 1e-7)
        if clf.State() == TopAbs_IN:
            keep.append(p)
    return np.array(keep).reshape(-1, 3)


def arrangement_solid(V, T, labels, fits, blend_info, tol: float, mesh_sd):
    """The primary solid from the cells of the arrangement inside the mesh (see module notes).

    ``mesh_sd(points)``: signed distance to the mesh, positive inside. Returns (shape, info)."""
    from OCC.Core.BOPAlgo import BOPAlgo_MakerVolume
    from OCC.Core.BRep import BRep_Builder
    from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
    from OCC.Core.ShapeFix import ShapeFix_Solid
    from OCC.Core.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
    from OCC.Core.TopAbs import TopAbs_FACE
    from OCC.Core.TopExp import topexp
    from OCC.Core.TopoDS import TopoDS_Shell, topods
    from OCC.Core.TopTools import TopTools_IndexedMapOfShape, TopTools_ListOfShape

    info: dict = {}
    lo, hi = V.min(axis=0), V.max(axis=0)
    m = BOX_MARGIN * float(np.linalg.norm(hi - lo))
    lo, hi = lo - m, hi + m
    box = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                    for z in (lo[2], hi[2])])  # fmt: skip
    primary = [r for r in fits if r not in blend_info]
    reps: list[int] = []  # one region per distinct surface
    for r in primary:
        if not any(_same(*fits[r], *fits[q], SAME_SURFACE_TOL * tol) for q in reps):
            reps.append(r)
    info.update(primary=len(primary), surfaces=len(reps), blends=len(blend_info))
    args = TopTools_ListOfShape()
    for r in reps:
        args.Append(_bounded_face(*fits[r], V[np.unique(T[labels == r])], box))
    t0 = time.perf_counter()
    mv = BOPAlgo_MakerVolume()
    mv.SetArguments(args)
    mv.SetRunParallel(True)
    mv.SetFuzzyValue(0.5 * tol)
    mv.Perform()
    info["maker_volume_s"] = time.perf_counter() - t0
    if mv.HasErrors():
        return None, {**info, "failed": "MakerVolume error"}
    cells = list(_solids_of(mv.Shape()))
    info["cells"] = len(cells)
    t0 = time.perf_counter()
    kept = []
    for c in cells:
        P = _probes(c)
        if len(P) == 0:
            continue
        sd = mesh_sd(P)
        if sd[np.argmax(np.abs(sd))] > 0:
            kept.append(c)
    info.update(kept_cells=len(kept), classify_s=time.perf_counter() - t0)
    if not kept:
        return None, {**info, "failed": "no cell inside the mesh"}
    fmap = TopTools_IndexedMapOfShape()
    for c in kept:
        topexp.MapShapes(c, TopAbs_FACE, fmap)
    count = np.zeros(fmap.Size() + 1, int)
    oriented = {}
    for c in kept:
        for f in _faces_of(c):
            i = fmap.FindIndex(f)
            count[i] += 1
            oriented[i] = f
    shell = TopoDS_Shell()
    bld = BRep_Builder()
    bld.MakeShell(shell)
    for i, f in oriented.items():
        if count[i] == 1:
            bld.Add(shell, f)
    ms = BRepBuilderAPI_MakeSolid(topods.Shell(shell))
    if not ms.IsDone():
        return None, {**info, "failed": "MakeSolid"}
    fix = ShapeFix_Solid(ms.Solid())
    fix.Perform()
    us = ShapeUpgrade_UnifySameDomain(fix.Solid(), True, True, True)
    us.SetLinearTolerance(tol)
    us.Build()
    return us.Shape(), info


def _face_region(shape, fits, regions):
    """Per face of ``shape`` (TopExp order): the region of ``regions`` whose fit is nearest."""
    from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
    from OCC.Core.BRepTools import breptools

    from reshape.recon import fits as F

    out = []
    for f in _faces_of(shape):
        u0, u1, v0, v1 = breptools.UVBounds(f)
        ad = BRepAdaptor_Surface(f)
        P = np.array([ad.Value(u0 + a * (u1 - u0), v0 + b * (v1 - v0)).Coord()
                      for a in (0.3, 0.5, 0.7) for b in (0.3, 0.5, 0.7)])  # fmt: skip
        best = min(regions, key=lambda r: float(np.median(np.abs(F.residuals(*fits[r], P)))))
        out.append((f, best))
    return out


def _edge_points(edge, n: int) -> np.ndarray:
    from OCC.Core.BRepAdaptor import BRepAdaptor_Curve

    c = BRepAdaptor_Curve(edge)
    t = np.linspace(c.FirstParameter(), c.LastParameter(), n)
    return np.array([c.Value(float(x)).Coord() for x in t])


def _fillet_plan(shape, V, T, labels, fits, b, bi, primary):
    """Edges of ``shape`` between blend ``b``'s two tangent neighbours, near its region."""
    from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCC.Core.TopExp import topexp
    from OCC.Core.TopoDS import topods
    from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape
    from scipy.spatial import cKDTree

    freg = _face_region(shape, fits, primary)
    emap = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, emap)

    def region_of(face):
        return next((r for f, r in freg if f.IsSame(face)), None)

    tree = cKDTree(V[np.unique(T[labels == b])])
    nb = set(bi["neighbours"])
    out = []
    for i in range(1, emap.Size() + 1):
        faces = list(emap.FindFromIndex(i))
        if len(faces) != 2 or len({region_of(faces[0]), region_of(faces[1])} & nb) != 2:
            continue
        e = topods.Edge(emap.FindKey(i))
        if np.median(tree.query(_edge_points(e, 5))[0]) <= 2.0 * bi["radius"]:
            out.append(e)
    return out


def add_fillets(shape, V, T, labels, fits, blend_info):
    """Fillet the edges between each (edge) blend's two tangent primary neighbours: all in one
    operation (vertex blends where filleted edges meet), else blend by blend."""
    from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet

    primary = [r for r in fits if r not in blend_info]
    edge_blends = {b: bi for b, bi in blend_info.items() if not bi["corner"]}

    def build(cur, items):
        mk = BRepFilletAPI_MakeFillet(cur)
        try:
            for rad, e in items:
                mk.Add(rad, e)
            mk.Build()
            return mk.Shape() if mk.IsDone() else None
        except RuntimeError:
            return None

    plans = {b: _fillet_plan(shape, V, T, labels, fits, b, bi, primary)
             for b, bi in edge_blends.items()}  # fmt: skip
    failed = [{"region": b, "reason": "no edge"} for b, es in plans.items() if not es]
    items = [(edge_blends[b]["radius"], e) for b, es in plans.items() for e in es]
    if items:
        out = build(shape, items)
        if out is not None:
            return out, {"filleted_edges": len(items), "fillet_failed": failed, "mode": "all"}
    done, cur = 0, shape
    for b, bi in sorted(edge_blends.items(), key=lambda kv: -kv[1]["radius"]):
        if not plans[b]:
            continue
        es = _fillet_plan(cur, V, T, labels, fits, b, bi, primary)
        out = build(cur, [(bi["radius"], e) for e in es]) if es else None
        if out is None:
            failed.append({"region": b, "reason": "fillet failed", "edges": len(es)})
        else:
            cur, done = out, done + len(es)
    return cur, {"filleted_edges": done, "fillet_failed": failed, "mode": "each"}
