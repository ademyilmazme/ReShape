"""Faces of the analytic assembly (``build.analytic_solid``) and the check that a face is the
region it was built for: its area within ``AREA_REL`` of the mesh region's (the chord error of a
mesh is far smaller; the complement of the region, which the same wires also bound on a closed
surface, is far larger)."""

from __future__ import annotations

import numpy as np
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRep import BRep_Builder, BRep_Tool
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GProp import GProp_GProps
from OCC.Core.ShapeAnalysis import ShapeAnalysis_Edge
from OCC.Core.ShapeFix import ShapeFix_Face
from OCC.Core.TopAbs import TopAbs_EDGE
from OCC.Core.TopExp import TopExp_Explorer, topexp
from OCC.Core.TopoDS import topods

from . import splines
from .checks import face_status
from .facearea import ADAPTIVE, face_area, integral, triangle_area
from .foot import project_point

AREA_REL = 0.1


def region_face(surface, wires: list, inward: bool, turn: bool = True):
    """The face of ``surface`` bounded by ``wires`` (none: natural bounds) on the side the wires
    follow, or with the wires reversed and the face reversed (``inward``); ``None`` when it
    cannot be made. ``turn``: the kernel may reverse the first wire so that no far point lies in
    the face; a torus has none, and there it takes either side."""
    ws = [topods.Wire(w.Reversed()) for w in wires] if inward else list(wires)
    if ws:
        mf = BRepBuilderAPI_MakeFace(surface, ws[0], turn)
    else:
        mf = BRepBuilderAPI_MakeFace(surface, 1e-7)
    for w in ws[1:]:
        mf.Add(w)
    if not mf.IsDone():
        return None
    fix = ShapeFix_Face(mf.Face())
    fix.Perform()
    face = topods.Face(fix.Face())
    if _closed_bspline(surface):
        _same_range(face)
    return topods.Face(face.Reversed()) if inward else face


def _closed_bspline(surface) -> bool:
    """A B-spline surface closed in u (a tube: ``recon.tube``), also under the rectangular
    trim that a face made on it may carry."""
    from OCC.Core.Geom import Geom_BSplineSurface

    surface = splines.untrimmed(surface)
    if surface.DynamicType().Name() != "Geom_BSplineSurface":
        return False
    b = Geom_BSplineSurface.DownCast(surface)
    return b.IsUPeriodic() or b.IsUClosed()


def _same_range(face) -> None:
    """The seam ``ShapeFix_Face`` adds to a face bounded by two loops round a closed surface
    has its 3D and parameter ranges unequal (BRepCheck ``InvalidSameRangeFlag``): set them. Its
    other edges have their trimming curves, and the parts of those it cut state their gaps
    (``state_gaps``). Curves made anew for edges 0.05 mm off the wall of a cooled blade ran to
    u = -19597 on two of 572 edges, and its area to 1e29 mm^2."""
    from OCC.Core.BRepLib import breplib

    ex = TopExp_Explorer(face, TopAbs_EDGE)
    while ex.More():
        edge = topods.Edge(ex.Current())
        ex.Next()
        if not (BRep_Tool.SameRange(edge) and BRep_Tool.SameParameter(edge)):
            breplib.SameRange(edge)
            BRep_Builder().SameParameter(edge, False)
            breplib.SameParameter(edge, 1e-7)
    state_gaps(face, SEAM_GAP_MM)


def encloses(face) -> bool:
    """The face lies inside its wires: its area, integrated over the parameter domain on the
    left of its wires with the surface's own orientation, is positive (one of the two integrals can
    be 0 where it should not: ``facearea``)."""
    return sum(a for a in (integral(face), integral(face, ADAPTIVE)) if np.isfinite(a)) > 0.0


def region_side(face, mesh_area: float) -> int:
    """1 for a face that is its mesh region, -1 for one that is outside its wires, 0 for one whose
    area is not within ``AREA_REL`` of the region's by either integral (the complement, which the
    same wires bound on a closed surface, is far larger). The integral that has the region's area
    tells the side."""
    for eps in (None, ADAPTIVE):
        area = integral(face, eps)
        if abs(abs(area) - mesh_area) <= AREA_REL * mesh_area:
            return 1 if area > 0.0 else -1
    return 0


def is_region_face(face, mesh_area: float) -> bool:
    """The face has the area of its mesh region (``region_side``)."""
    return region_side(face, mesh_area) != 0


def same_area(before: list, after: list) -> tuple[float, float] | None:
    """``None`` when the faces ``after`` have the area of those ``before`` in all, else the two."""
    for area in (lambda f: abs(integral(f)), face_area):  # (the first is wrong now and then)
        want, got = sum(map(area, before)), sum(map(area, after))
        if abs(got - want) <= AREA_REL * want:
            return None
    return want, got


SEAM_GAP_MM = 0.01  # that the parts of an edge cut by a seam may state, or twice what they do
ORIENTATION_FAULTS = frozenset({"BadOrientationOfSubshape", "BadOrientation",
                                "UnorientableShape"})  # fmt: skip


def _wire_uv(surface, wire, n: int = 24) -> np.ndarray:
    """(u, v) of points sampled along the edges of a wire, projected on ``surface``."""
    from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
    from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf

    out = []
    exp = TopExp_Explorer(wire, TopAbs_EDGE)
    while exp.More():
        c = BRepAdaptor_Curve(topods.Edge(exp.Current()))
        for t in np.linspace(c.FirstParameter(), c.LastParameter(), n):
            pr = GeomAPI_ProjectPointOnSurf(c.Value(float(t)), surface)
            if pr.NbPoints():
                out.append(pr.LowerDistanceParameters())
        exp.Next()
    return np.asarray(out, float).reshape(-1, 2)


BAND_ISO_RAD = 1e-3  # a closed loop within this of one v (radians) is an iso-v circle


def rim_axis(center: np.ndarray, rims: list[np.ndarray]) -> np.ndarray | None:
    """The axis of a sphere region whose rims are parallel circles (a zone or a cap): the common
    normal of their planes. ``None`` for any other rim."""
    axis = None
    for P in rims:
        if len(P) < 4:
            return None
        q = P - P.mean(axis=0)
        w, vt = np.linalg.svd(q)[1:]
        r = float(np.linalg.norm(P[0] - center))
        if w[2] > BAND_ISO_RAD * r * np.sqrt(len(P)) or w[1] < 0.1 * w[0]:
            return None
        if axis is None:
            axis = vt[2]
        elif np.linalg.norm(np.cross(axis, vt[2])) > BAND_ISO_RAD:
            return None
    return axis


def band_face(surface, wires: list, inside, inward: bool):
    """A face of revolution between closed iso-v loops, made from its parameter range: ``u``
    all round, ``v`` between the two loops (a cylinder, cone or sphere band; a torus: the one of
    its two bands that holds ``inside``, a point of the region) or from the one loop to the
    pole or apex on the side of ``inside`` (a sphere's cap, a drill's tip). ShapeFix's repair of
    the seams of a face bounded by such loops takes either side of them, or orients it for its
    complement; the range says which. Its edges are the surface's iso-circles, joined to the
    neighbours' by sewing. ``None`` when the wires are not such loops."""
    from OCC.Core.Geom import Geom_ConicalSurface, Geom_CylindricalSurface
    from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCC.Core.gp import gp_Pnt

    kind = surface.DynamicType().Name()
    if kind not in ("Geom_ToroidalSurface", "Geom_SphericalSurface", "Geom_ConicalSurface",
                    "Geom_CylindricalSurface") or len(wires) not in (1, 2):  # fmt: skip
        return None
    angular = kind in ("Geom_ToroidalSurface", "Geom_SphericalSurface")
    vs = []
    for w in wires:
        uv = _wire_uv(surface, w)
        if len(uv) < 8:
            return None
        v = np.angle(np.exp(1j * uv[:, 1])) if angular else uv[:, 1]
        off = np.abs(np.angle(np.exp(1j * (v - v[0]))) if angular else v - v[0]).max()
        scale = 1.0  # along a cylinder or cone v is a length: relative to the loop's radius
        if kind == "Geom_CylindricalSurface":
            scale = Geom_CylindricalSurface.DownCast(surface).Radius()
        elif kind == "Geom_ConicalSurface":
            c = Geom_ConicalSurface.DownCast(surface)
            scale = abs(c.RefRadius() + v[0] * np.sin(c.SemiAngle()))
        if off > BAND_ISO_RAD * scale or np.ptp(np.unwrap(uv[:, 0])) < np.pi:
            return None
        vs.append(float(v[0]))
    pr = GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, inside)), surface)
    if not pr.NbPoints():
        return None
    v_in = float(pr.LowerDistanceParameters()[1])
    v_in = float(np.angle(np.exp(1j * v_in))) if angular else v_in
    if len(vs) == 1:  # to the pole or the apex
        if kind == "Geom_SphericalSurface":
            vs.append(0.5 * np.pi if v_in > vs[0] else -0.5 * np.pi)
        elif kind == "Geom_ConicalSurface":
            c = Geom_ConicalSurface.DownCast(surface)
            vs.append(-c.RefRadius() / np.sin(c.SemiAngle()))
        else:
            return None
    lo, hi = sorted(vs)
    if not lo < v_in < hi:
        if kind != "Geom_ToroidalSurface":
            return None
        lo, hi = hi, lo + 2.0 * np.pi  # the band through v = +-pi
    mf = BRepBuilderAPI_MakeFace(surface, 0.0, 2.0 * np.pi, lo, hi, 1e-7)
    if not mf.IsDone():
        return None
    face = mf.Face()
    return topods.Face(face.Reversed()) if inward else face


def pick_face(surface, wires: list, inward: bool, mesh_area: float, inside=None,
              region=None):  # fmt: skip
    """The face of a region: of the two sides of its wires (``inward`` first), one whose area
    is the region's, preferring one BRepCheck finds correctly oriented. With the seam outside
    a sphere band both sides integrate to the band's area, and only one has its wires the
    right way round (the other ShapeFix later 'repairs' into the complement). A planar face whose
    first wire is a hole has neither (the kernel turns that wire round), and is made again from
    the wire round the others. Is there still none, the first side is taken, for the solid's fix.
    ``None`` when no side has the region's area.

    ``region`` ``(V, triangles)``: when no side has the area of the triangles, the side that
    holds the region is taken (``holds_region``: a few facets on a small ball or a round rim
    fall short of their face by far more than ``AREA_REL``)."""
    first = first_side = None
    # the inner wires as given, then reversed: on a B-spline surface ShapeFix may keep a hole
    # running the way of the outer wire, and the face then counts the hole twice over
    sets = [wires]
    if len(wires) > 1:  # (a closed face has no wires at all)
        sets.append([wires[0], *(topods.Wire(w.Reversed()) for w in wires[1:])])
    if len(wires) == 2:  # the band ``ShapeFix`` leaves of a torus goes from the first wire on
        sets.append(wires[::-1])
    variants = [(side, ws, True) for ws in sets for side in (inward, not inward)]
    if wires and surface.DynamicType().Name() == "Geom_ToroidalSurface":
        # two rims bound two bands of a torus. The kernel turned the first rim round, whichever way
        # it ran, and made the other band each time (SimJEB 205: 2025 mm^2 for a fillet of 457)
        variants += [(side, ws, False) for side, ws, _ in variants]
    if len(wires) > 1 and surface.DynamicType().Name() == "Geom_Plane":
        k = _outermost(wires)
        variants += [(inward, [wires[k], *wires[:k], *wires[k + 1 :]], True)] if k else []
    # of the two directions of the wires, one bounds the region and the other everything else:
    # a face on the wrong side integrates to minus the region's area, with no BRepCheck fault,
    # until the solid's fix makes it the complement it is (ABC 920: 4.2 mm^2 of a sphere became
    # 217). The faces on the right side are taken first
    made = []
    for side, ws, turn in variants:
        f = region_face(surface, ws, side, turn)
        if f is None:
            continue
        at = region_side(f, mesh_area)
        if at == 0:
            made.append(f)
            continue
        if at > 0 and _well_oriented(f):
            return f
        if first is None or at > first_side:
            first, first_side = f, at
    lifted = room = None
    if inside is not None:  # no side is right as ShapeFix leaves it: from the parameter range
        f = band_face(surface, wires, inside, inward)
        if f is not None and _well_oriented(f):
            if is_region_face(f, mesh_area):
                return f
            if region is not None:
                lifted, room = lifted_area(surface, *region), rim_area(*region)
                if lifted is not None and holds_region(f, surface, *region, lifted, room):
                    return f
    if first is None and region is not None:
        if room is None:
            lifted, room = lifted_area(surface, *region), rim_area(*region)
        known: dict[tuple, float] = {}  # (seconds on a folded spline; the same for both sides)
        for f in made if lifted is not None else ():
            quick = tuple(abs(integral(f, eps)) for eps in (None, ADAPTIVE))
            if quick not in known:
                known[quick] = face_area(f)
            if holds_region(f, surface, *region, lifted, room, known[quick]):
                return f
    return first


def _outermost(wires: list) -> int:
    """Which of the wires of a planar face goes round the others: that of the largest extent."""
    extent = []
    for w in wires:
        box = Bnd_Box()
        brepbndlib.Add(w, box)
        extent.append(box.SquareExtent())
    return int(np.argmax(extent))


def _well_oriented(face) -> bool:
    try:
        return not ORIENTATION_FAULTS.intersection(face_status(face))
    except Exception:  # noqa: BLE001 - BRepCheck could not analyse it: not preferred
        return False


N_GAP = (23, 257)  # points of an edge: those of the kernel's check, and what may lie between them


def state_gaps(face, most_mm: float) -> None:
    """Let every edge of the face state how far its curve in space and its trimming curve are apart
    (its tolerance), up to ``most_mm`` or twice what it states now.

    The kernel measures that at 23 points of an edge. Where the seam of a face or sewing cuts the
    edge, the parts keep what was measured on the whole; the kernel's check then finds more at 23
    points of a part, and calls the face unorientable. So it refused twelve film holes of a turbine
    blade for 0.00003 mm."""
    look, build, ex = ShapeAnalysis_Edge(), BRep_Builder(), TopExp_Explorer(face, TopAbs_EDGE)
    while ex.More():
        edge = topods.Edge(ex.Current())
        ex.Next()
        if BRep_Tool.Degenerated(edge):
            continue
        said = BRep_Tool.Tolerance(edge)
        gap = max(float(look.CheckSameParameter(edge, face, n)[1]) for n in N_GAP)
        if said < gap <= max(most_mm, 2.0 * said):
            build.UpdateEdge(edge, gap)
            for v in (topexp.FirstVertex(edge), topexp.LastVertex(edge)):
                build.UpdateVertex(v, gap)


def settle_gaps(faces: list, most_mm: float) -> None:
    """``state_gaps`` for those of the faces that the kernel's check does not accept."""
    for f in faces:
        if face_status(f):
            state_gaps(f, most_mm)


def _kind(face) -> int:
    from OCC.Core.BRepAdaptor import BRepAdaptor_Surface

    return int(BRepAdaptor_Surface(face).GetType())


def changed_face(before: list, after: list) -> int | None:
    """Index in ``before`` of a face whose area the solid's fix changed (``AREA_REL`` of its
    own area: a small face turned into its complement is lost in the solid's total area); the
    faces are matched by surface type and then by sorted area. ``None`` when every face kept
    its area or the faces of a type cannot be matched (their counts differ)."""
    from OCC.Core.GeomAbs import GeomAbs_Plane

    plane = int(GeomAbs_Plane)  # a plane has no complement of finite area (and facets are planes)
    by_kind: dict[int, tuple[list, list]] = {}
    for faces, side in ((before, 0), (after, 1)):
        for i, f in enumerate(faces):
            if (k := _kind(f)) != plane:
                by_kind.setdefault(k, ([], []))[side].append((i, f))
    for was, now in by_kind.values():
        if len(was) != len(now):
            continue
        for area in (lambda f: abs(integral(f)), face_area):  # (a face as it was: the same
            want = sorted((area(f), i) for i, f in was)  # integral, right or wrong)
            got = sorted(area(f) for _i, f in now)
            off = [i for (a, i), b in zip(want, got, strict=True) if abs(b - a) > AREA_REL * a]
            if not off:
                break
        else:
            return off[0]
    return None


def lost_faces(before: list, after: list) -> list[int]:
    """Indices in ``before`` (as they are after sewing: it settles the flags of single edges) of
    the faces that are not in ``after`` as they were: ShapeFix cuts a face whose wires cross into
    several (the leading edge of a coarse airfoil). Those that were not valid, else those whose
    area no face of ``after`` has in their place (``_not_in_place``)."""
    return [i for i, f in enumerate(before) if face_status(f)] or _not_in_place(before, after)[0]


def turned_faces(before: list, after: list) -> list[int]:
    """All the faces that the solid's fix changed (``changed_face`` compares areas in their order
    alone, so it names one, and where a small face became a large one another of a size between
    them): indices in ``before`` of those whose area no face of ``after`` has in their place,
    neither by the kernel's integral nor by ``face_area``."""
    left, others = _not_in_place(before, after)
    now = [(face_area(after[j]), _centroid(after[j])) for j in others]
    out = []
    for i in left:
        want, at = face_area(before[i]), _centroid(before[i])
        if not any(abs(area - want) <= AREA_REL * want and np.linalg.norm(c - at) <= np.sqrt(want)
                   for area, c in now):  # fmt: skip
            out.append(i)
    return out


def _not_in_place(before: list, after: list) -> tuple[list[int], list[int]]:
    """The faces of ``before`` whose area no face of ``after`` has in their place (no farther than
    the face is large), and the faces of ``after`` that are none of ``before``. The pairs nearest in
    place and area first: a part has many faces of one size, and both walls of a ring one place."""
    area, place = _measured(after)
    pairs = []
    for i, (a, c) in enumerate(zip(*_measured(before), strict=True)):
        far = np.linalg.norm(place - c, axis=1)
        no = (np.abs(area - a) > AREA_REL * a) | (far > np.sqrt(a))
        off = far + np.abs(area - a) / max(np.sqrt(a), 1e-300)
        pairs += [(off[j], i, j) for j in np.flatnonzero(~no)]
    kept, used = set(), set()
    for _off, i, j in sorted(pairs):
        if i not in kept and j not in used:
            kept.add(i)
            used.add(j)
    return ([i for i in range(len(before)) if i not in kept],
            [j for j in range(len(after)) if j not in used])  # fmt: skip


def _measured(faces: list) -> tuple[np.ndarray, np.ndarray]:
    """Areas and centroids of the faces."""
    return (np.array([abs(integral(f)) for f in faces]),
            np.array([_centroid(f) for f in faces]).reshape(-1, 3))  # fmt: skip


def _centroid(face) -> np.ndarray:
    props = GProp_GProps()
    brepgprop.SurfaceProperties(face, props)
    return np.array(props.CentreOfMass().Coord())


def invalid_faces(before: list, after: list) -> list[int]:
    """Indices in ``before`` of the faces that are not valid (BRepCheck) in the solid, ``after``."""
    return same_faces(before, [f for f in after if face_status(f)])


def same_faces(before: list, some: list) -> list[int]:
    """Indices in ``before`` of ``some`` faces of the solid made of them. Sewing and the solid's fix
    keep neither the faces' order nor their identity, so each is matched by its centroid."""
    if not some:
        return []
    C = np.array([_centroid(f) for f in before])
    return sorted({int(np.linalg.norm(C - _centroid(f), axis=1).argmin()) for f in some})


LIFT_SEGMENTS = 4  # each triangle edge cut in four: 16 sub-triangles
LIFT_SAMPLE = 80  # triangles whose lifted area gives the region's ratio (the largest and a stride)


def _barycentric(n: int) -> tuple[list[tuple[int, int]], np.ndarray]:
    """The points of a triangle whose edges are cut in ``n``: indices and weights."""
    ij = [(i, j) for i in range(n + 1) for j in range(n + 1 - i)]
    return ij, np.array([((n - i - j) / n, i / n, j / n) for i, j in ij])


def region_points(kind: str, V: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """The points of a region that place its surface's frame (``build.make_surface``): its
    vertices, and for a sphere points inside its triangles as well (a pole may lie inside a
    facet of a coarse ball and yet far from every vertex: ``seam.sphere_axis``)."""
    if kind != "sphere":
        return V[np.unique(tris)]
    return np.einsum("kb,tbd->tkd", _barycentric(LIFT_SEGMENTS)[1], V[tris]).reshape(-1, 3)


def lifted_area(surface, V: np.ndarray, tris: np.ndarray) -> float | None:
    """Area of a mesh region lifted onto its surface: its triangles subdivided, their points
    projected. A few facets on a small ball fall short of its area by more than ``AREA_REL``
    (Fusion 117695: 52 facets on 0.8 of a 0.23 mm ball), and the right face is then refused.
    Of more than ``LIFT_SAMPLE`` triangles, the ratio of a sample. ``None``: a point does not
    project."""
    whole = triangle_area(V, tris)
    if len(tris) > LIFT_SAMPLE:
        t = V[tris]
        size = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
        order = np.argsort(-size, kind="stable")
        half = LIFT_SAMPLE // 2
        rest = order[half:]
        tris = tris[np.r_[order[:half], rest[:: max(1, len(rest) // half)][:half]]]
    n, (ij, bary) = LIFT_SEGMENTS, _barycentric(LIFT_SEGMENTS)
    at = {p: k for k, p in enumerate(ij)}
    sub = [(at[i, j], at[i + 1, j], at[i, j + 1]) for i in range(n) for j in range(n - i)]
    sub += [(at[i + 1, j], at[i + 1, j + 1], at[i, j + 1])
            for i in range(n) for j in range(n - i - 1)]  # fmt: skip
    P = np.einsum("kb,tbd->tkd", bary, V[tris]).reshape(-1, 3)
    try:
        P = np.array([project_point(surface, p)[0] for p in P])
    except ValueError:
        return None
    all_sub = np.asarray(sub)[None] + len(ij) * np.arange(len(tris))[:, None, None]
    return whole * triangle_area(P, all_sub.reshape(-1, 3)) / max(triangle_area(V, tris), 1e-300)


RIM_TURN = np.radians(75.0)  # a rim vertex turning more than this (a hexagon: 60) is a corner
RIM_ROOM = 2.0  # room for the rim's area on a steep surface (a sphere's cap, a cone's sector)
RIM_CAP = 0.35  # and never more than this share of the region (a hexagon in its circle: 0.21)
HOLD_SAMPLES = 200
HOLD_SHARE = 0.98  # share of the region's inner points on the face


def rim_area(V: np.ndarray, tris: np.ndarray) -> float:
    """Area between a region's rim polygons and the smooth curves they sample: an arc of chord
    ``L`` turning by ``phi`` leaves ``L^2 phi / 12`` outside its chord (the circular segment
    ``R^2 (phi - sin phi) / 2`` with ``L = R phi``). ``phi`` is the smaller of the polygon's
    turning angles at the edge's two ends, and an edge that ends at a corner (``RIM_TURN``)
    counts nothing: an arc turns by about as much at every vertex, a straight edge does not."""
    he = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    inner = set(map(tuple, he[:, ::-1].tolist()))
    rim = [(a, b) for a, b in he.tolist() if (a, b) not in inner]
    after = dict(rim)
    turn: dict[int, float] = {}
    for a, b in rim:
        c = after.get(b)
        if c is not None:
            d, e = V[b] - V[a], V[c] - V[b]
            phi = float(np.arctan2(np.linalg.norm(np.cross(d, e)), d @ e))
            turn[b] = phi if phi <= RIM_TURN else 0.0
    return sum(float((V[b] - V[a]) @ (V[b] - V[a])) * min(turn.get(a, 0.0), turn.get(b, 0.0))
               for a, b in rim) / 12.0  # fmt: skip


def holds_region(face, surface, V: np.ndarray, tris: np.ndarray, lifted: float,
                 room: float, area: float | None = None) -> bool:  # fmt: skip
    """The face is the region it was built for: points inside the region's triangles, projected
    on the surface, lie on the trimmed face (its complement holds none of them), and its area
    (``area``, if it is known) is at least the lifted region's and larger by no more than the rim
    explains."""
    from OCC.Core.BRepTopAdaptor import BRepTopAdaptor_FClass2d
    from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCC.Core.gp import gp_Pnt, gp_Pnt2d
    from OCC.Core.TopAbs import TopAbs_IN, TopAbs_ON

    area = face_area(face) if area is None else area
    room = min(RIM_ROOM * room, RIM_CAP * lifted)
    if not (1.0 - AREA_REL) * lifted <= area <= (1.0 + AREA_REL) * lifted + room:
        return False
    w = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]], float)
    P = np.einsum("kb,tbd->tkd", w / w.sum(axis=1, keepdims=True), V[tris]).reshape(-1, 3)
    P = P[:: max(1, len(P) // HOLD_SAMPLES)]
    n = 0
    # in the parameter plane, periods included: the classifier of a 3D point projects it on the
    # bounded face and takes a sphere's antipode when the near point is off the face
    inside = BRepTopAdaptor_FClass2d(face, 1e-9)
    for p in P:
        pr = GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, p)), surface)
        if pr.NbPoints():
            state = inside.Perform(gp_Pnt2d(*pr.LowerDistanceParameters()), True)
            n += state in (TopAbs_IN, TopAbs_ON)
    return n >= HOLD_SHARE * len(P)


__all__ = [
    "AREA_REL",
    "band_face",
    "changed_face",
    "encloses",
    "face_area",
    "holds_region",
    "is_region_face",
    "lifted_area",
    "lost_faces",
    "pick_face",
    "region_face",
    "region_side",
    "region_points",
    "rim_area",
    "same_area",
    "same_faces",
    "settle_gaps",
    "state_gaps",
    "turned_faces",
    "rim_axis",
    "triangle_area",
]
