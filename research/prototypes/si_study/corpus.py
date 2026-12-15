"""Labelled corpus generators.

Every case has a label fixed by construction and, for the geometric generators, a numeric label
evidence that does not use the checkers under study (sampled heights, radii, curve crossings).
``oracle.mesh_intersections`` (triangle-triangle) is used afterwards to verify the labels.

Seeds: corpus A (seeds 0..) is used to develop the rule; corpus B (seeds >= 100) is generated
after the rule is frozen and run once.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from OCC.Core.BRep import BRep_Tool
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Cut
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_NurbsConvert,
    BRepBuilderAPI_Transform,
)
from OCC.Core.BRepOffsetAPI import BRepOffsetAPI_MakePipe
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakeRevol,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCC.Core.GC import GC_MakeArcOfCircle
from OCC.Core.Geom import Geom_BSplineSurface, Geom_Circle
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal

from .common import faces_of


@dataclass
class Case:
    id: str
    group: str
    label: str  # "valid" | "intersecting"
    shape: object
    kind: str = "solid"  # "solid" | "face"
    meta: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- helpers
def to_nurbs(shape):
    return BRepBuilderAPI_NurbsConvert(shape, True).Shape()


def _bs(face) -> Geom_BSplineSurface:
    return Geom_BSplineSurface.DownCast(BRep_Tool.Surface(face))


def refine_face(face, nu: int = 0, nv: int = 0, degree: int | None = None) -> None:
    """In place: raise degree, insert ``nu``/``nv`` uniform knots. Geometry is unchanged."""
    bs = _bs(face)
    if degree is not None:
        bs.IncreaseDegree(max(degree, bs.UDegree()), max(degree, bs.VDegree()))
    u0, u1, v0, v1 = bs.Bounds()
    for k in range(1, nu + 1):
        bs.InsertUKnot(u0 + (u1 - u0) * k / (nu + 1), 1, 1e-9, False)
    for k in range(1, nv + 1):
        bs.InsertVKnot(v0 + (v1 - v0) * k / (nv + 1), 1, 1e-9, False)


def refine_all(shape, nu: int) -> None:
    for f in faces_of(shape):
        try:
            if _bs(f) is not None:
                refine_face(f, nu=nu, nv=0)
        except Exception:  # noqa: BLE001
            pass


def displace_poles(face, fn) -> None:
    """In place: ``pole += fn(original pole position)`` for all interior poles. The poles of the
    boundary iso-curves (edges and seams) stay, so every edge of the face keeps its position."""
    bs = _bs(face)
    nu, nv = bs.NbUPoles(), bs.NbVPoles()
    new = {}
    for i in range(1, nu + 1):
        for j in range(1, nv + 1):
            if i in (1, nu) or j in (1, nv):  # boundary iso-curves (edges, seams) stay
                continue
            q = bs.Pole(i, j)
            d = fn(np.array([q.X(), q.Y(), q.Z()]))
            new[(i, j)] = gp_Pnt(q.X() + d[0], q.Y() + d[1], q.Z() + d[2])
    for (i, j), pnt in new.items():
        bs.SetPole(i, j, pnt)


def sample_surface(face, n: int = 61) -> np.ndarray:
    bs = BRep_Tool.Surface(face)
    u0, u1, v0, v1 = bs.Bounds()
    pts = [bs.Value(u, v) for u in np.linspace(u0, u1, n) for v in np.linspace(v0, v1, n)]
    return np.array([(p.X(), p.Y(), p.Z()) for p in pts])


def _centre(face) -> np.ndarray:
    s = sample_surface(face, 5)
    return s.mean(axis=0)


def _trsf(seed: int, scale: float | None = None):
    rng = np.random.default_rng(seed)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    t = gp_Trsf()
    t.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(*axis)), float(rng.uniform(0.3, 3.0)))
    tr = gp_Trsf()
    tr.SetTranslation(gp_Vec(*rng.uniform(-50, 50, 3)))
    sc = gp_Trsf()
    sc.SetScaleFactor(scale if scale else 1.0)
    return tr.Multiplied(t).Multiplied(sc)


def moved(shape, seed: int, scale: float | None = None):
    return BRepBuilderAPI_Transform(shape, _trsf(seed, scale), True).Shape()


# ------------------------------------------------------------------ valid: analytic forms
def _primitives(seed: int) -> list[tuple[str, object]]:
    rng = np.random.default_rng(seed)
    r = float(rng.uniform(3, 12))
    h = float(rng.uniform(10, 40))
    out = [
        (
            "box",
            BRepPrimAPI_MakeBox(
                float(rng.uniform(8, 40)), float(rng.uniform(8, 40)), h / 2
            ).Shape(),
        ),
        ("cylinder", BRepPrimAPI_MakeCylinder(r, h).Shape()),
        ("sphere", BRepPrimAPI_MakeSphere(r).Shape()),
        ("cone", BRepPrimAPI_MakeCone(r, 0.0, h).Shape()),
        ("cone_trunc", BRepPrimAPI_MakeCone(r, r * float(rng.uniform(0.3, 0.7)), h).Shape()),
        ("torus", BRepPrimAPI_MakeTorus(r * 2.5, r * float(rng.uniform(0.4, 0.8))).Shape()),
    ]
    # revolved stepped profile with chamfer (axis Z): shaft-like
    pts = [
        (0, 0),
        (r, 0),
        (r, h * 0.3),
        (r * 1.4, h * 0.3 + r * 0.4),
        (r * 1.4, h * 0.7),
        (r * 0.8, h * 0.7),
        (r * 0.8, h),
        (0, h),
    ]
    out.append(("revolved_stepped", _revolve(pts, 2 * np.pi)))
    ring = [(r, 0), (r * 2, 0), (r * 2, h * 0.5), (r * 1.5, h * 0.5), (r * 1.5, h), (r, h)]
    out.append(("revolved_ring", _revolve(ring, 2 * np.pi)))
    return out


def _revolve(pts_xz, angle: float):
    poly = BRepBuilderAPI_MakePolygon()
    for x, z in pts_xz:
        poly.Add(gp_Pnt(float(x), 0.0, float(z)))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire()).Face()
    return BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), angle).Shape()


def analytic_cases(seed: int) -> list[Case]:
    out = []
    for name, shp in _primitives(seed):
        base = f"prim_{name}_{seed}"
        forms = {"exact": shp, "nurbs": to_nurbs(shp)}
        dense = to_nurbs(shp)
        refine_all(dense, 24)
        forms["nurbs_dense"] = dense
        forms["exact_moved"] = moved(shp, seed + 1)
        forms["exact_scaled"] = moved(shp, seed + 2, scale=0.37 + 0.2 * (seed % 5))
        forms["nurbs_moved"] = moved(forms["nurbs"], seed + 3)
        for form, s in forms.items():
            out.append(
                Case(
                    f"{base}_{form}",
                    "analytic_" + form.split("_")[0],
                    "valid",
                    s,
                    meta={
                        "rule": "exact analytic primitive or an exact conversion / rigid or "
                        "similarity copy of one (valid by construction)",
                        "form": form,
                    },
                )
            )
    return out


# -------------------------------------------------------- valid and intersecting: plates
def _bump(c: np.ndarray, sigma: float):
    def g(p):
        return np.exp(-np.sum((p - c) ** 2) / (2 * sigma**2))

    return g


def plate_case(seed: int, ratio: float) -> Case:
    """Thin plate; the top face gets a bump of depth ``ratio * thickness`` towards the bottom
    face (control-point displacement of interior poles; all edges unchanged)."""
    rng = np.random.default_rng(seed)
    lx, ly, t = float(rng.uniform(30, 60)), float(rng.uniform(25, 50)), float(rng.uniform(1.5, 3.0))
    shp = to_nurbs(BRepPrimAPI_MakeBox(lx, ly, t).Shape())
    top = next(f for f in faces_of(shp) if abs(_centre(f)[2] - t) < 1e-6 and _bs(f) is not None)
    refine_face(top, 14, 14, degree=3)
    c = np.array([rng.uniform(0.3, 0.7) * lx, rng.uniform(0.3, 0.7) * ly, t])
    g = _bump(c, 0.12 * lx)
    displace_poles(top, lambda p: np.array([0.0, 0.0, -ratio * t * g(p)]))
    zmin = float(sample_surface(top, 81)[:, 2].min())
    return _plate_label(f"plate_{seed}_{ratio}", shp, zmin, t)


def _plate_label(cid, shp, zmin, t) -> Case:
    margin = 0.2 * t
    if zmin >= margin:
        label = "valid"
    elif zmin <= -margin:
        label = "intersecting"
    else:
        label = "ambiguous"
    return Case(
        cid,
        "plate_bump",
        label,
        shp,
        meta={
            "rule": "top face is a graph over the bottom plane z=0; label from the "
            "sampled minimum height of the top face (margin 0.2 t)",
            "zmin": zmin,
            "thickness": t,
        },
    )


def tube_bulge_case(seed: int, ratio: float) -> Case:
    """Thick-walled tube; the outer cylinder face is pushed inwards by ``ratio * wall``."""
    rng = np.random.default_rng(seed)
    ro, w, length = float(rng.uniform(6, 15)), 0.0, float(rng.uniform(20, 50))
    w = float(rng.uniform(0.15, 0.3)) * ro
    ri = ro - w
    outer = BRepPrimAPI_MakeCylinder(ro, length).Shape()
    inner = BRepPrimAPI_MakeCylinder(ri, length).Shape()
    tube = BRepAlgoAPI_Cut(outer, inner).Shape()
    shp = to_nurbs(tube)
    face = None
    for f in faces_of(shp):
        s = sample_surface(f, 5)
        r = np.hypot(s[:, 0], s[:, 1])
        if abs(r.mean() - ro) < 1e-6 and r.std() < 1e-6 and (s[:, 2].max() - s[:, 2].min()) > 1:
            face = f
    refine_face(face, 16, 10, degree=3)
    c = np.array([-ro, 0.0, length / 2])
    g = _bump(c, 0.3 * ro)

    def fn(p):
        rr = np.hypot(p[0], p[1])
        return -ratio * w * g(p) * np.array([p[0] / rr, p[1] / rr, 0.0])

    displace_poles(face, fn)
    s = sample_surface(face, 81)
    rmin = float(np.hypot(s[:, 0], s[:, 1]).min())
    if rmin >= ri + 0.25 * w:
        label = "valid"
    elif rmin <= ri - 0.25 * w:
        label = "intersecting"
    else:
        label = "ambiguous"
    return Case(
        f"tube_bulge_{seed}_{ratio}",
        "tube_bulge",
        label,
        shp,
        meta={
            "rule": "outer face radius vs inner radius from the sampled minimum radius "
            "of the outer face (margin 0.25 wall)",
            "rmin": rmin,
            "ri": ri,
            "wall": w,
        },
    )


def edge_cross_case(seed: int, outward: float, dip: float) -> Case:
    """Box; the top face's poles next to the +x edge move by (``outward``, ``dip``) times the
    pole spacing (x outwards, z down). With ``outward > 0`` the top surface leaves the box and
    comes back to the shared edge, crossing the side face x = L away from the shared edge."""
    rng = np.random.default_rng(seed)
    lx, ly, t = float(rng.uniform(20, 40)), float(rng.uniform(20, 40)), float(rng.uniform(4, 8))
    shp = to_nurbs(BRepPrimAPI_MakeBox(lx, ly, t).Shape())
    top = next(f for f in faces_of(shp) if abs(_centre(f)[2] - t) < 1e-6 and _bs(f) is not None)
    n = 12
    refine_face(top, n, n, degree=3)
    sp = lx / (n + 1)
    band = lx - 1.6 * sp

    def fn(p):
        ramp = max(0.0, (p[0] - band) / (lx - band))
        return np.array([outward * sp * ramp * 3.0, 0.0, -dip * sp * ramp * 3.0])

    displace_poles(top, fn)
    s = sample_surface(top, 121)
    crossing = bool(((s[:, 0] > lx + 1e-6) & (s[:, 2] < t - 0.05 * t) & (s[:, 2] > 0)).any())
    dips = float(t - s[:, 2].min())
    overshoot = float(s[:, 0].max() - lx)
    if crossing and overshoot > 0.02 * t:
        label = "intersecting"
    elif overshoot <= 1e-9 and dips < 0.5 * t:
        label = "valid"
    else:
        label = "ambiguous"
    return Case(
        f"edge_cross_{seed}_{outward}_{dip}",
        "edge_cross",
        label,
        shp,
        meta={
            "rule": "top face sample outside x=L with z in (0,t) crosses the side face; "
            "valid if the top face stays at x<=L and dips less than t/2",
            "overshoot": overshoot,
            "dip": dips,
        },
    )


# ------------------------------------------------------------------ revolved profiles
def revolve_case(seed: int, angle_deg: float) -> Case | None:
    """T-shaped profile straddling the axis, revolved by ``angle_deg``.

    A profile that crosses the axis is refused by ``MakeRevol`` unless its vertices sit on the
    axis; this one does. The left arm (x < 0) sweeps the half-planes 180..180+angle, the right
    arm 0..angle, so for angle > 180 the sweeps overlap and the left arm's cylinder cuts through
    the right arm's top and bottom faces (a revolved profile crossing the axis). At 150 deg the
    sweeps are disjoint (valid)."""
    rng = np.random.default_rng(seed)
    a_l = float(rng.uniform(2, 4))
    r2 = float(rng.uniform(8, 14))
    h = float(rng.uniform(6, 12))
    ext = float(rng.uniform(3, 5))
    valid_variant = angle_deg <= 200 or angle_deg >= 359
    if valid_variant:  # valid companion: plain off-axis rectangle (T arms would touch on the axis)
        x0 = float(rng.choice([0.0, a_l]))
        pts = [(x0, 0), (r2, 0), (r2, h), (x0, h)]
    else:
        pts = [
            (-a_l, -ext),
            (0, -ext),
            (0, 0),
            (r2, 0),
            (r2, h),
            (0, h),
            (0, h + ext),
            (-a_l, h + ext),
        ]
    try:
        shp = _revolve(pts, np.deg2rad(angle_deg))
    except RuntimeError:
        return None
    label = "valid" if valid_variant else "intersecting"
    return Case(
        f"revolve_{seed}_{int(angle_deg)}",
        "revolve_axis",
        label,
        shp,
        meta={"rule": "left and right arm sweeps overlap iff angle > 180", "angle": angle_deg},
    )


# ---------------------------------------------------------------------------- bent tubes
def bent_tube_case(seed: int, ratio: float, sweep_deg: float = 270.0) -> Case:
    """Annulus swept along a circular arc of radius ``Rp``; ``ratio = Rp / r_outer``. The wall
    crosses itself when the profile reaches across the arc centre (ratio < 1)."""
    rng = np.random.default_rng(seed)
    ro = float(rng.uniform(3, 6))
    ri = ro * float(rng.uniform(0.5, 0.75))
    rp = ratio * ro
    ax = gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
    arc = GC_MakeArcOfCircle(Geom_Circle(ax, rp).Circ(), 0.0, np.deg2rad(sweep_deg), True).Value()
    spine = BRepBuilderAPI_MakeWire(BRepBuilderAPI_MakeEdge(arc).Edge()).Wire()
    pax = gp_Ax2(gp_Pnt(rp, 0, 0), gp_Dir(0, 1, 0), gp_Dir(1, 0, 0))
    wire_o = BRepBuilderAPI_MakeWire(
        BRepBuilderAPI_MakeEdge(Geom_Circle(pax, ro).Circ()).Edge()
    ).Wire()
    wire_i = BRepBuilderAPI_MakeWire(
        BRepBuilderAPI_MakeEdge(Geom_Circle(pax, ri).Circ()).Edge()
    ).Wire()
    fm = BRepBuilderAPI_MakeFace(wire_o)
    fm.Add(wire_i.Reversed())
    prof = fm.Face()
    shp = BRepOffsetAPI_MakePipe(spine, prof).Shape()
    if ratio >= 1.35:
        label = "valid"
    elif ratio <= 0.7 and ro - ri > 0 and sweep_deg >= 200:
        label = "intersecting"
    else:
        label = "ambiguous"
    return Case(
        f"bent_tube_{seed}_{ratio}_{int(sweep_deg)}",
        "bent_tube",
        label,
        shp,
        meta={"rule": "swept profile crosses the arc centre iff Rp < r_outer", "ratio": ratio},
    )


# ----------------------------------------------------------------- looped / folded faces
def _curve_samples(P: np.ndarray, deg: int = 3, n: int = 400) -> np.ndarray:
    from scipy.interpolate import BSpline

    m = len(P)
    kn = np.concatenate([[0] * deg, np.linspace(0, 1, m - deg + 1), [1] * deg])
    sp = BSpline(kn, P, deg)
    return sp(np.linspace(0, 1, n))


def _seg_cross(C: np.ndarray, skip: int = 6) -> bool:
    a, b = C[:-1], C[1:]
    n = len(a)
    for i in range(n):
        d1 = b[i] - a[i]
        for j in range(i + skip, n):
            d2 = b[j] - a[j]
            den = d1[0] * d2[1] - d1[1] * d2[0]
            if abs(den) < 1e-14:
                continue
            w = a[j] - a[i]
            s = (w[0] * d2[1] - w[1] * d2[0]) / den
            u = (w[0] * d1[1] - w[1] * d1[0]) / den
            if 0 < s < 1 and 0 < u < 1:
                return True
    return False


def _min_far_distance(C: np.ndarray, skip: int = 30) -> float:
    from scipy.spatial.distance import cdist

    d = cdist(C, C)
    idx = np.arange(len(C))
    mask = np.abs(idx[:, None] - idx[None, :]) > skip
    return float(d[mask].min())


def looped_face_case(seed: int) -> Case | None:
    """B-spline face = extruded planar cubic with random control polygon; ``intersecting`` when
    the section crosses itself (loop or fold), ``valid`` when it keeps a clear gap."""
    rng = np.random.default_rng(seed)
    m = 6
    P = np.column_stack(
        [np.sort(rng.uniform(0, 8, m)) if seed % 2 else rng.uniform(0, 8, m), rng.uniform(-3, 3, m)]
    )
    C = _curve_samples(P)
    crossing = _seg_cross(C)
    gap = _min_far_distance(C)
    if crossing:
        label = "intersecting"
    elif gap > 0.4:
        label = "valid"
    else:
        return None
    nu, nv = m, 2
    poles = TColgp_Array2OfPnt(1, nu, 1, nv)
    for i in range(nu):
        for j in range(nv):
            poles.SetValue(i + 1, j + 1, gp_Pnt(float(P[i, 0]), 6.0 * j, float(P[i, 1])))
    ukn = TColStd_Array1OfReal(1, m - 3 + 1)
    vkn = TColStd_Array1OfReal(1, 2)
    um = TColStd_Array1OfInteger(1, m - 3 + 1)
    vm = TColStd_Array1OfInteger(1, 2)
    for k, v in enumerate(np.linspace(0, 1, m - 3 + 1)):
        ukn.SetValue(k + 1, float(v))
        um.SetValue(k + 1, 4 if k in (0, m - 3) else 1)
    vkn.SetValue(1, 0.0)
    vkn.SetValue(2, 1.0)
    vm.SetValue(1, 2)
    vm.SetValue(2, 2)
    surf = Geom_BSplineSurface(poles, ukn, vkn, um, vm, 3, 1)
    face = BRepBuilderAPI_MakeFace(surf, 1e-7).Face()
    return Case(
        f"looped_face_{seed}",
        "looped_face",
        label,
        face,
        kind="face",
        meta={
            "rule": "planar section polyline crossing test / far-point gap",
            "crossing": crossing,
            "min_far_gap": gap,
        },
    )


def generate_geometric(seeds: list[int]) -> list[Case]:
    """All geometric generators for the given seeds, ambiguous cases dropped."""
    out: list[Case] = []
    for s in seeds:
        for ratio in (0.1, 0.3, 0.55, 1.5, 2.2, 3.0):
            out.append(plate_case(s * 10 + 1, ratio))
        for ratio in (0.2, 0.5, 0.7, 1.5, 2.2, 3.0):
            out.append(tube_bulge_case(s * 10 + 2, ratio))
        for outward, dip in ((0.0, 0.6), (0.0, 0.3), (0.5, 1.5), (0.8, 2.0)):
            out.append(edge_cross_case(s * 10 + 3, outward, dip))
        for ang in (150.0, 270.0, 360.0, 300.0):
            rc = revolve_case(s * 10 + 4, ang)
            if rc is not None:
                out.append(rc)
        for ratio in (1.6, 2.5, 4.0, 0.45, 0.6):
            out.append(bent_tube_case(s * 10 + 5, ratio, 270.0))
        for k in range(6):
            c = looped_face_case(s * 100 + k)
            if c is not None:
                out.append(c)
    return [c for c in out if c is not None and c.label != "ambiguous"]
