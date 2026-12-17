"""Faces of the analytic assembly (``build.analytic_solid``) and the check that a face is the
region it was built for: its area within ``AREA_REL`` of the mesh region's (the chord error of a
mesh is far smaller; the complement of the region, which the same wires also bound on a closed
surface, is far larger)."""

from __future__ import annotations

import numpy as np
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.GProp import GProp_GProps
from OCC.Core.ShapeFix import ShapeFix_Face
from OCC.Core.TopoDS import topods

from .checks import face_status

AREA_REL = 0.1


def region_face(surface, wires: list, inward: bool):
    """The face of ``surface`` bounded by ``wires`` (none: natural bounds) on the side the wires
    follow, or with the wires reversed and the face reversed (``inward``); ``None`` when it
    cannot be made."""
    ws = [topods.Wire(w.Reversed()) for w in wires] if inward else list(wires)
    if ws:
        mf = BRepBuilderAPI_MakeFace(surface, ws[0], True)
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
    from OCC.Core.Geom import Geom_BSplineSurface, Geom_RectangularTrimmedSurface

    if surface.DynamicType().Name() == "Geom_RectangularTrimmedSurface":
        surface = Geom_RectangularTrimmedSurface.DownCast(surface).BasisSurface()
    if surface.DynamicType().Name() != "Geom_BSplineSurface":
        return False
    b = Geom_BSplineSurface.DownCast(surface)
    return b.IsUPeriodic() or b.IsUClosed()


def _same_range(face) -> None:
    """The seam ``ShapeFix_Face`` adds to a face bounded by two loops round a closed surface
    has its 3D and parameter ranges unequal (BRepCheck ``InvalidSameRangeFlag``): set them."""
    from OCC.Core.BRepLib import breplib
    from OCC.Core.TopAbs import TopAbs_EDGE
    from OCC.Core.TopExp import TopExp_Explorer

    ex = TopExp_Explorer(face, TopAbs_EDGE)
    while ex.More():
        breplib.SameRange(topods.Edge(ex.Current()))
        ex.Next()
    breplib.SameParameter(face, 1e-7, True)


def face_area(face) -> float:
    """Area of a face (mm^2, unsigned: a reversed face integrates to a negative mass); ``inf``
    when it cannot be integrated."""
    props = GProp_GProps()
    try:
        brepgprop.SurfaceProperties(face, props)
    except Exception:  # noqa: BLE001 - an unusable face has no area
        return float("inf")
    return abs(float(props.Mass()))


def is_region_face(face, mesh_area: float) -> bool:
    """The face is its mesh region: its area within ``AREA_REL`` of the region's (the
    complement, which the same wires bound on a closed surface, is far larger)."""
    return abs(face_area(face) - mesh_area) <= AREA_REL * mesh_area


ORIENTATION_FAULTS = frozenset({"BadOrientationOfSubshape", "BadOrientation",
                                "UnorientableShape"})  # fmt: skip


def _wire_uv(surface, wire, n: int = 24) -> np.ndarray:
    """(u, v) of points sampled along the edges of a wire, projected on ``surface``."""
    from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
    from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCC.Core.TopAbs import TopAbs_EDGE
    from OCC.Core.TopExp import TopExp_Explorer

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


def band_face(surface, wires: list, inside, inward: bool):
    """A torus band between two closed iso-v loops, made from its parameter range: ``u`` all
    round, ``v`` the interval between the two loops that holds ``inside`` (a point of the
    region). Two circles split a torus (periodic in u and v) into two bands, and ShapeFix's
    repair of the seams of a face bounded by them takes either; the range says which. Its edges
    are the surface's iso-circles, joined to the neighbours' by sewing. ``None`` when the wires
    are not two such loops."""
    from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
    from OCC.Core.gp import gp_Pnt

    if surface.DynamicType().Name() != "Geom_ToroidalSurface" or len(wires) != 2:
        return None
    vs = []
    for w in wires:
        uv = _wire_uv(surface, w)
        if len(uv) < 8:
            return None
        v = np.angle(np.exp(1j * uv[:, 1]))
        u = np.unwrap(uv[:, 0])
        if np.abs(np.angle(np.exp(1j * (v - v[0])))).max() > BAND_ISO_RAD or np.ptp(u) < np.pi:
            return None
        vs.append(float(v[0]))
    pr = GeomAPI_ProjectPointOnSurf(gp_Pnt(*map(float, inside)), surface)
    if not pr.NbPoints():
        return None
    v_in = float(np.angle(np.exp(1j * pr.LowerDistanceParameters()[1])))
    lo, hi = sorted(vs)
    if not lo < v_in < hi:  # the band through v = +-pi
        lo, hi = hi, lo + 2.0 * np.pi
    mf = BRepBuilderAPI_MakeFace(surface, 0.0, 2.0 * np.pi, lo, hi, 1e-7)
    if not mf.IsDone():
        return None
    face = mf.Face()
    return topods.Face(face.Reversed()) if inward else face


def pick_face(surface, wires: list, inward: bool, mesh_area: float, inside=None):
    """The face of a region: of the two sides of its wires (``inward`` first), one whose area
    is the region's, preferring one BRepCheck finds correctly oriented. With the seam outside
    a sphere band both sides integrate to the band's area, and only one has its wires the
    right way round (the other ShapeFix later 'repairs' into the complement); a planar face
    with holes may have neither until the solid is fixed, and then the first is taken.
    ``None`` when no side has the region's area."""
    first = None
    # the inner wires as given, then reversed: on a B-spline surface ShapeFix may keep a hole
    # running the way of the outer wire, and the face then counts the hole twice over
    sets = [wires]
    if len(wires) > 1:  # (a closed face has no wires at all)
        sets.append([wires[0], *(topods.Wire(w.Reversed()) for w in wires[1:])])
    variants = [(side, ws) for ws in sets for side in (inward, not inward)]
    for side, ws in variants:
        f = region_face(surface, ws, side)
        if f is None or not is_region_face(f, mesh_area):
            continue
        try:
            clean = not ORIENTATION_FAULTS.intersection(face_status(f))
        except Exception:  # noqa: BLE001 - BRepCheck could not analyse it: not preferred
            clean = False
        if clean:
            return f
        first = first or f
    if first is None and inside is not None:
        f = band_face(surface, wires, inside, inward)
        if f is not None and is_region_face(f, mesh_area):
            return f
    return first


def triangle_area(V: np.ndarray, tris: np.ndarray) -> float:
    t = V[tris]
    return 0.5 * float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())


__all__ = [
    "AREA_REL",
    "band_face",
    "face_area",
    "is_region_face",
    "pick_face",
    "region_face",
    "triangle_area",
]
