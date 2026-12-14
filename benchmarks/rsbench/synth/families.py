"""Parametric part families with exact ground truth.

Every builder has the signature ``build(index, rng) -> Built``; ``index``
selects the variant inside the family (cycled where a family has several
kinds) and ``rng`` is a seeded ``numpy.random.Generator``. Parameters are
rounded to 0.001 mm so they are stable in JSON.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakePolygon,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCC.Core.BRepPrimAPI import (
    BRepPrimAPI_MakeBox,
    BRepPrimAPI_MakeCone,
    BRepPrimAPI_MakeCylinder,
    BRepPrimAPI_MakePrism,
    BRepPrimAPI_MakeRevol,
    BRepPrimAPI_MakeSphere,
    BRepPrimAPI_MakeTorus,
)
from OCC.Core.Geom import Geom_BSplineSurface
from OCC.Core.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Vec
from OCC.Core.TColgp import TColgp_Array2OfPnt
from OCC.Core.TColStd import TColStd_Array1OfInteger, TColStd_Array1OfReal
from OCC.Core.TopoDS import TopoDS_Shape

from .. import occ_utils as ou
from . import naca
from .model import FeatureRecord, Model, select_edges

Z = gp_Dir(0, 0, 1)
PI = np.pi


@dataclass
class Built:
    model: Model
    params: dict[str, Any]
    expected_volume: float | None = None  # closed form, None where none exists
    notes: list[str] = field(default_factory=list)


def r3(x: float) -> float:
    return round(float(x), 3)


def uni(rng: np.random.Generator, lo: float, hi: float) -> float:
    return r3(rng.uniform(lo, hi))


# -- helpers ------------------------------------------------------------------
def box(a: float, b: float, c: float, origin=(0.0, 0.0, 0.0)) -> TopoDS_Shape:
    return BRepPrimAPI_MakeBox(gp_Pnt(*origin), a, b, c).Shape()


def cylinder(r: float, h: float, x: float, y: float, z: float) -> TopoDS_Shape:
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), Z), r, h).Shape()


def revolve_polygon(points_rz: list[tuple[float, float]]) -> TopoDS_Shape:
    """Revolve a closed (r, z) polygon (drawn in the XZ plane) about the Z axis."""
    poly = BRepBuilderAPI_MakePolygon()
    for r, z in points_rz:
        poly.Add(gp_Pnt(r, 0.0, z))
    poly.Close()
    face = BRepBuilderAPI_MakeFace(poly.Wire(), True).Face()
    return BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(0, 0, 0), Z), 2 * PI).Shape()


def revolve_volume(points_rz: list[tuple[float, float]]) -> float:
    """Exact volume of the solid of revolution of a simple (r, z) polygon (Pappus)."""
    p = np.asarray(points_rz, dtype=np.float64)
    q = np.roll(p, -1, axis=0)
    cross = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    return float(abs(2 * PI * np.sum((p[:, 0] + q[:, 0]) * cross) / 6.0))


def all_faces(m: Model) -> list:
    fm = ou.face_map(m.shape)
    return [fm.FindKey(i) for i in range(1, fm.Size() + 1)]


def whole_shape_feature(m: Model, kind: str, params: dict[str, Any]) -> list:
    """Register one feature (e.g. a primitive or a revolve) that owns every current face."""
    key = m.add_feature(f"{kind}_0", kind, params)
    m.groups[key] = all_faces(m)
    return m.groups[key]


def radial_extent(face) -> tuple[float, float]:
    """Min and max |x| of a face bounding box (radius extent for faces about the Z axis)."""
    b = Bnd_Box()
    brepbndlib.Add(face, b)
    x0, _, _, x1, _, _ = b.Get()
    return x0, x1


# -- primitives ---------------------------------------------------------------
def build_prim_box(index: int, rng: np.random.Generator) -> Built:
    a, b, c = (uni(rng, 10, 80) for _ in range(3))
    m = Model(box(a, b, c))
    whole_shape_feature(m, "primitive", {"type": "box", "size": [a, b, c]})
    return Built(m, {"a": a, "b": b, "c": c}, a * b * c)


def build_prim_cyl_cone(index: int, rng: np.random.Generator) -> Built:
    kind = ("cylinder", "cone", "cone_shallow")[index % 3]
    h = uni(rng, 30, 80)
    ax = gp_Ax2(gp_Pnt(0, 0, 0), Z)
    if kind == "cylinder":
        r = uni(rng, 5, 30)
        shape = BRepPrimAPI_MakeCylinder(ax, r, h).Shape()
        params = {"kind": kind, "r": r, "h": h}
        vol = PI * r * r * h
    else:
        if kind == "cone":
            r2 = uni(rng, 3, 10)
            r1 = uni(rng, 15, 30)
            params = {"kind": kind, "r1": r1, "r2": r2, "h": h}
        else:
            alpha = uni(rng, 1.0, 5.0)  # half-angle in degrees
            r2 = uni(rng, 8, 20)
            r1 = r3(r2 + h * np.tan(np.radians(alpha)))
            params = {
                "kind": kind,
                "half_angle_deg": float(np.degrees(np.arctan2(r1 - r2, h))),  # of the rounded dims
                "half_angle_requested_deg": alpha,
                "r1": r1,
                "r2": r2,
                "h": h,
            }
        shape = BRepPrimAPI_MakeCone(ax, r1, r2, h).Shape()
        vol = PI * h / 3.0 * (r1 * r1 + r1 * r2 + r2 * r2)
    m = Model(shape)
    whole_shape_feature(m, "primitive", params)
    return Built(m, params, vol)


def lemon_solid(major: float, minor: float) -> tuple[TopoDS_Shape, float]:
    """Spindle ("lemon") torus solid: major < minor.

    ``BRepPrimAPI_MakeTorus`` with the minor-circle angle limited to the part
    outside the axis gives one valid toroidal face. Closed-form volume by Pappus.
    """
    psi0 = float(np.arccos(-major / minor))  # minor-circle angle where the tube meets the axis
    ax = gp_Ax2(gp_Pnt(0, 0, 0), Z)
    shape = BRepPrimAPI_MakeTorus(ax, major, minor, -psi0, psi0, 2 * PI).Shape()
    phi = np.arccos(major / minor)
    a_minor = minor**2 * (phi - np.sin(phi) * np.cos(phi))
    m_minor = major * a_minor - (2.0 / 3.0) * (minor**2 - major**2) ** 1.5
    m_major = PI * minor**2 * major - m_minor
    return shape, float(2 * PI * m_major)


def build_prim_sph_torus(index: int, rng: np.random.Generator) -> Built:
    kind = ("sphere", "torus_apple", "torus_lemon")[index % 3]
    notes: list[str] = []
    if kind == "sphere":
        r = uni(rng, 5, 40)
        shape = BRepPrimAPI_MakeSphere(gp_Pnt(0, 0, 0), r).Shape()
        params = {"kind": kind, "r": r}
        vol = 4.0 / 3.0 * PI * r**3
    elif kind == "torus_apple":
        big = uni(rng, 15, 30)
        small = uni(rng, 3, 10)
        shape = BRepPrimAPI_MakeTorus(gp_Ax2(gp_Pnt(0, 0, 0), Z), big, small).Shape()
        params = {"kind": kind, "major": big, "minor": small}
        vol = 2 * PI**2 * big * small**2
    else:
        big = uni(rng, 5, 10)
        small = r3(big * rng.uniform(1.3, 2.0))
        shape, vol = lemon_solid(big, small)
        params = {"kind": kind, "major": big, "minor": small}
        notes.append(
            "Spindle torus (minor > major): the full BRepPrimAPI_MakeTorus is self-intersecting "
            "with a wrong volume, so the minor-circle angle is limited to the outer arc "
            "(one valid toroidal face, closed-form volume by Pappus). STEP export re-reads the "
            "face as a surface of revolution (circle basis) instead of a torus."
        )
    m = Model(shape)
    whole_shape_feature(m, "primitive", params)
    return Built(m, params, vol, notes)


# -- block with hole / slot / pocket features ----------------------------------
CELL = 32.0
FEATURE_SETS = (
    ("through_hole", "blind_hole"),
    ("counterbore", "countersink"),
    ("slot", "pocket", "through_hole"),
)
ALL_KINDS = ("through_hole", "blind_hole", "counterbore", "countersink", "slot", "pocket")


def build_block_features(index: int, rng: np.random.Generator) -> Built:
    if index < len(FEATURE_SETS):
        kinds = FEATURE_SETS[index]
    else:
        n = int(rng.integers(3, 6))
        kinds = tuple(str(k) for k in rng.choice(ALL_KINDS, size=n, replace=True))
    cols = 3 if len(kinds) > 2 else 2
    rows = (len(kinds) + cols - 1) // cols
    a, b, c = cols * CELL, rows * CELL, uni(rng, 14, 22)
    m = Model(box(a, b, c))
    removed = 0.0
    feats = []
    for k, kind in enumerate(kinds):
        cx, cy = (k % cols + 0.5) * CELL, (k // cols + 0.5) * CELL
        fid = f"{kind}_{k}"
        p: dict[str, Any] = {"center_xy": [cx, cy]}
        if kind == "through_hole":
            r = uni(rng, 3, 8)
            m.add_feature(fid, "hole", {"subtype": "through", **p, "radius": r, "depth": c})
            m.cut(cylinder(r, c + 2, cx, cy, -1), fid)
            removed += PI * r * r * c
        elif kind == "blind_hole":
            r, d = uni(rng, 3, 8), uni(rng, 4, c - 4)
            m.add_feature(fid, "hole", {"subtype": "blind", **p, "radius": r, "depth": d})
            m.cut(cylinder(r, d + 1, cx, cy, c - d), fid)
            removed += PI * r * r * d
        elif kind == "counterbore":
            r = uni(rng, 3, 6)
            rb, db = uni(rng, 7.5, 12), uni(rng, 3, c - 5)
            m.add_feature(
                fid,
                "hole",
                {"subtype": "counterbore", **p, "radius": r, "cb_radius": rb, "cb_depth": db},
            )
            m.cut(cylinder(r, c + 2, cx, cy, -1), fid)
            m.cut(cylinder(rb, db + 1, cx, cy, c - db), fid)
            removed += PI * rb * rb * db + PI * r * r * (c - db)
        elif kind == "countersink":
            r = uni(rng, 3, 6)
            alpha = float(rng.choice([30.0, 41.0, 45.0]))  # half angle, deg
            big = uni(rng, r + 3, r + 6)
            h = (big - r) / np.tan(np.radians(alpha))
            m.add_feature(
                fid,
                "hole",
                {
                    "subtype": "countersink",
                    **p,
                    "radius": r,
                    "cs_radius": big,
                    "half_angle_deg": alpha,
                },
            )
            e = 1.0  # extend the cone above the top face with the same half angle
            cone = BRepPrimAPI_MakeCone(
                gp_Ax2(gp_Pnt(cx, cy, c - h), Z), r, big + e * np.tan(np.radians(alpha)), h + e
            ).Shape()
            m.cut(cone, fid)
            m.cut(cylinder(r, c + 2, cx, cy, -1), fid)
            removed += PI * r * r * c + PI * h / 3 * (big**2 + big * r + r * r) - PI * r * r * h
        elif kind == "slot":
            w, length, d = uni(rng, 5, 9), uni(rng, 16, 26), uni(rng, 3, c - 4)
            m.add_feature(fid, "slot", {**p, "width": w, "length": length, "depth": d, "dir": "x"})
            x0 = cx - (length - w) / 2
            tool = box(length - w, w, d + 1, (x0, cy - w / 2, c - d))
            for xe in (x0, x0 + length - w):
                tool = BRepAlgoAPI_Fuse(tool, cylinder(w / 2, d + 1, xe, cy, c - d)).Shape()
            m.cut(tool, fid)
            removed += ((length - w) * w + PI * w * w / 4) * d
        else:  # pocket
            lx, ly, d = uni(rng, 12, 22), uni(rng, 10, 18), uni(rng, 3, c - 4)
            m.add_feature(fid, "pocket", {**p, "size": [lx, ly], "depth": d})
            m.cut(box(lx, ly, d + 1, (cx - lx / 2, cy - ly / 2, c - d)), fid)
            removed += lx * ly * d
        feats.append({"id": fid, "kind": kind})
    return Built(m, {"block": [a, b, c], "features": feats}, a * b * c - removed)


# -- block with fillets / chamfers ---------------------------------------------
def build_block_fillets(index: int, rng: np.random.Generator) -> Built:
    variant = ("vertical_fillets", "top_loop_fillet", "all_edges_fillet", "top_loop_chamfer")[
        index % 4
    ]
    a, b, c = uni(rng, 30, 60), uni(rng, 25, 50), uni(rng, 20, 40)
    r = uni(rng, 2.0, 7.0)
    m = Model(box(a, b, c))

    def top_loop(p, t, k):
        return abs(p[2] - c) < 1e-9 and abs(t[2]) < 0.1

    if variant == "vertical_fillets":
        edges = select_edges(m.shape, lambda p, t, k: abs(t[2]) > 0.99)
        m.add_feature("fillet_0", "fillet", {"radius": r, "edges": "4 vertical"})
        m.fillet(edges, r, "fillet_0")
        expected = (a * b - (4 - PI) * r * r) * c
    elif variant == "top_loop_fillet":
        m.add_feature("fillet_0", "fillet", {"radius": r, "edges": "top loop (chain of 4)"})
        m.fillet(select_edges(m.shape, top_loop), r, "fillet_0")
        expected = a * b * c - ((1 - PI / 4) * r * r * 2 * (a + b) - 4 * r**3 * (5 / 3 - PI / 2))
    elif variant == "all_edges_fillet":
        r = r3(min(r, a / 4, b / 4, c / 4))
        edges = select_edges(m.shape, lambda p, t, k: True)
        m.add_feature(
            "fillet_0", "fillet", {"radius": r, "edges": "all 12 (spherical vertex blends)"}
        )
        m.fillet(edges, r, "fillet_0")
        x, y, z = a - 2 * r, b - 2 * r, c - 2 * r
        expected = x * y * z + 2 * r * (x * y + y * z + z * x) + PI * r * r * (x + y + z)
        expected += 4.0 / 3.0 * PI * r**3
    else:
        m.add_feature("chamfer_0", "chamfer", {"distance": r, "edges": "top loop (chain of 4)"})
        m.chamfer(select_edges(m.shape, top_loop), r, "chamfer_0")
        expected = a * b * c - (0.5 * r * r * 2 * (a + b) - 4 * r**3 / 3)
    return Built(m, {"variant": variant, "block": [a, b, c], "radius": r}, expected)


# -- stepped shaft ---------------------------------------------------------------
def build_shaft(index: int, rng: np.random.Generator) -> Built:
    with_fillets = index % 2 == 1
    n = int(rng.integers(3, 6))
    radii = [uni(rng, 6, 20) for _ in range(n)]
    for i in range(1, n):  # ensure clear steps
        if abs(radii[i] - radii[i - 1]) < 3.0:
            radii[i] = r3(radii[i - 1] + 4.0)
    lens = [uni(rng, 15, 40) for _ in range(n)]
    ch = r3(min(0.25 * radii[0], 0.25 * radii[-1], 2.0))
    gi = int(np.argmax(lens))  # groove in the longest segment
    gw, gd = r3(0.15 * lens[gi]), r3(0.2 * radii[gi])
    z = np.concatenate([[0.0], np.cumsum(lens)])
    zm = float(z[gi] + z[gi + 1]) / 2
    pts: list[tuple[float, float]] = [(0.0, 0.0), (radii[0] - ch, 0.0), (radii[0], ch)]
    for i in range(n):
        z0, z1, r = float(z[i]), float(z[i + 1]), radii[i]
        if i > 0:
            pts.append((r, z0))
        if i == gi:
            pts += [
                (r, zm - gw / 2),
                (r - gd, zm - gw / 2),
                (r - gd, zm + gw / 2),
                (r, zm + gw / 2),
            ]
        if i == n - 1:
            pts += [(r, z1 - ch), (r - ch, z1), (0.0, z1)]
        else:
            pts.append((r, z1))
    m = Model(revolve_polygon(pts))
    expected = revolve_volume(pts)
    faces = whole_shape_feature(m, "revolve", {"profile_rz": [list(p) for p in pts]})
    cones = [f for f in faces if ou.surface_type(f) == "cone"]
    m.add_feature("chamfer_0", "chamfer", {"distance": ch, "where": "both shaft ends"})
    m.groups["feat:chamfer_0"] = list(cones)
    m.add_group("role:chamfer", cones)
    # groove faces: lateral faces whose axial extent lies inside the groove window
    groove_faces = []
    for f in faces:
        bb = Bnd_Box()
        brepbndlib.Add(f, bb)
        z0_, z1_ = bb.Get()[2], bb.Get()[5]
        if zm - gw / 2 - 1e-6 <= z0_ and z1_ <= zm + gw / 2 + 1e-6:
            groove_faces.append(f)
    m.add_feature("groove_0", "groove", {"segment": gi, "width": gw, "depth": gd})
    m.groups["feat:groove_0"] = groove_faces
    fillets = []
    if with_fillets:
        for i in range(1, n):
            small, big = min(radii[i - 1], radii[i]), max(radii[i - 1], radii[i])
            seg_small = lens[i - 1] if radii[i - 1] < radii[i] else lens[i]
            f = r3(min(0.5 * (big - small), 0.3 * seg_small, 4.0))
            zs = float(z[i])
            edges = select_edges(
                m.shape,
                lambda p, t, k, zs=zs, small=small: (
                    k == "circle"
                    and abs(p[2] - zs) < 1e-6
                    and abs(np.hypot(p[0], p[1]) - small) < 1e-6
                ),
            )
            if len(edges) != 1:
                raise RuntimeError(f"shoulder edge not found ({len(edges)})")
            fid = f"fillet_{i}"
            m.add_feature(fid, "fillet", {"radius": f, "shoulder_z": zs, "small_radius": small})
            m.fillet(edges, f, fid)
            expected += 2 * PI * (small * f * f * (1 - PI / 4) + f**3 * (5 / 6 - PI / 4))
            fillets.append({"radius": f, "small_radius": small})
    params = {
        "radii": radii,
        "lengths": lens,
        "end_chamfer": ch,
        "groove": {"segment": gi, "width": gw, "depth": gd},
        "fillets": fillets,
    }
    return Built(m, params, expected)


# -- flange ----------------------------------------------------------------------
def build_flange(index: int, rng: np.random.Generator) -> Built:
    big_r = uni(rng, 45, 70)
    t = uni(rng, 8, 16)
    hub_r = r3(big_r * rng.uniform(0.35, 0.45))
    hub_h = uni(rng, 12, 30)
    bore = r3(hub_r * rng.uniform(0.45, 0.65))
    cd = uni(rng, 1.0, 2.5)
    n_holes = int(rng.integers(4, 9))
    hole_r = uni(rng, 3, 5)
    bolt_r = r3(0.5 * (hub_r + big_r - cd))
    phase = uni(rng, 0, 360.0 / n_holes)
    pts = [
        (bore, 0.0),
        (big_r - cd, 0.0),
        (big_r, cd),
        (big_r, t),
        (hub_r, t),
        (hub_r, t + hub_h),
        (bore, t + hub_h),
    ]
    m = Model(revolve_polygon(pts))
    faces = whole_shape_feature(m, "revolve", {"profile_rz": [list(p) for p in pts]})
    cones = [f for f in faces if ou.surface_type(f) == "cone"]
    m.add_feature("chamfer_0", "chamfer", {"distance": cd, "where": "outer bottom edge"})
    m.groups["feat:chamfer_0"] = cones
    m.add_group("role:chamfer", cones)
    members = []
    for k in range(n_holes):
        ang = np.radians(phase + k * 360.0 / n_holes)
        x, y = bolt_r * np.cos(ang), bolt_r * np.sin(ang)
        fid = f"hole_{k}"
        m.add_feature(
            fid, "hole", {"subtype": "through", "radius": hole_r, "center_xy": [r3(x), r3(y)]}
        )
        m.cut(cylinder(hole_r, t + 2, x, y, -1), [fid, "bolt_circle"])
        members.append(fid)
    m.features.append(
        FeatureRecord(
            "bolt_circle",
            "pattern",
            {
                "pattern": "circular",
                "count": n_holes,
                "bolt_circle_radius": bolt_r,
                "hole_radius": hole_r,
                "phase_deg": phase,
                "members": members,
            },
            "feat:bolt_circle",
        )
    )
    params = {
        "outer_radius": big_r,
        "thickness": t,
        "hub_radius": hub_r,
        "hub_height": hub_h,
        "bore_radius": bore,
        "chamfer": cd,
        "n_holes": n_holes,
        "hole_radius": hole_r,
        "bolt_circle_radius": bolt_r,
        "phase_deg": phase,
    }
    return Built(m, params, revolve_volume(pts) - n_holes * PI * hole_r**2 * t)


# -- turbine-disk-like revolve ---------------------------------------------------
def build_disk(index: int, rng: np.random.Generator) -> Built:
    rb = uni(rng, 15, 25)
    r_hub = r3(rb + rng.uniform(15, 25))
    r_web = r3(r_hub + rng.uniform(25, 45))
    r_out = r3(r_web + rng.uniform(10, 20))
    h_hub = uni(rng, 12, 20)
    h_web = r3(h_hub * rng.uniform(0.2, 0.35))
    h_rim = r3(h_hub * rng.uniform(0.6, 0.9))
    ramp = uni(rng, 8, 14)
    ch = uni(rng, 1.0, 2.0)
    lower = [
        (rb, -h_hub),
        (r_hub, -h_hub),
        (r_hub + ramp, -h_web),
        (r_web - ramp, -h_web),
        (r_web, -h_rim),
        (r_out - ch, -h_rim),
        (r_out, -h_rim + ch),
    ]
    pts = lower + [(r, -z) for r, z in reversed(lower)]
    m = Model(revolve_polygon(pts))
    faces = whole_shape_feature(m, "revolve", {"profile_rz": [list(p) for p in pts]})
    rim = [f for f in faces if ou.surface_type(f) == "cone" and radial_extent(f)[1] > r_out - 1e-6]
    m.add_feature("chamfer_0", "chamfer", {"distance": ch, "where": "rim outer corners"})
    m.groups["feat:chamfer_0"] = rim
    m.add_group("role:chamfer", rim)
    expected = revolve_volume(pts)
    n_holes = int(rng.integers(6, 13))
    hole_r = uni(rng, 2.0, 3.5)
    rh = r3(0.5 * (r_hub + ramp + r_web - ramp))
    for k in range(n_holes):
        ang = 2 * PI * k / n_holes
        fid = f"hole_{k}"
        m.add_feature(fid, "hole", {"subtype": "through web", "radius": hole_r, "axis": "z"})
        m.cut(cylinder(hole_r, 2 * h_web + 2, rh * np.cos(ang), rh * np.sin(ang), -h_web - 1), fid)
    expected -= n_holes * PI * hole_r**2 * 2 * h_web
    params = {
        "bore_radius": rb,
        "hub_radius": r_hub,
        "web_radius": r_web,
        "outer_radius": r_out,
        "hub_half_width": h_hub,
        "web_half_width": h_web,
        "rim_half_width": h_rim,
        "ramp": ramp,
        "rim_chamfer": ch,
        "n_balance_holes": n_holes,
        "balance_hole_radius": hole_r,
        "balance_circle_radius": rh,
    }
    return Built(m, params, expected)


# -- cover plate -------------------------------------------------------------------
def build_cover_plate(index: int, rng: np.random.Generator) -> Built:
    a, b, t = uni(rng, 100, 140), uni(rng, 70, 100), uni(rng, 10, 16)
    rc = uni(rng, 4, 10)
    m = Model(box(a, b, t))
    edges = select_edges(m.shape, lambda p, tg, k: abs(tg[2]) > 0.99)
    m.add_feature("fillet_corner", "fillet", {"radius": rc, "edges": "4 plate corners"})
    m.fillet(edges, rc, "fillet_corner")
    removed = 0.0
    n_pockets = 2 if index % 2 == 0 else 3
    pw = (a - 2 * 18) / n_pockets
    pockets = []
    for k in range(n_pockets):
        lx, ly = r3(pw - 8), r3(b - 2 * 22)
        d = uni(rng, 3, t - 4)
        rp = uni(rng, 2, 5)
        cx, cy = 18 + (k + 0.5) * pw, b / 2
        fid = f"pocket_{k}"
        m.add_feature(
            fid,
            "pocket",
            {"size": [lx, ly], "depth": d, "corner_radius": rp, "center_xy": [r3(cx), cy]},
        )
        m.cut(box(lx, ly, d + 1, (cx - lx / 2, cy - ly / 2, t - d)), fid)
        x0, x1, y0, y1 = cx - lx / 2, cx + lx / 2, cy - ly / 2, cy + ly / 2

        def is_corner(p, tg, kd, x0=x0, x1=x1, y0=y0, y1=y1, d=d):
            return (
                abs(tg[2]) > 0.99
                and (abs(p[0] - x0) < 1e-6 or abs(p[0] - x1) < 1e-6)
                and (abs(p[1] - y0) < 1e-6 or abs(p[1] - y1) < 1e-6)
                and t - d - 1e-6 <= p[2] <= t + 1e-6
            )

        pe = select_edges(m.shape, is_corner)
        if len(pe) != 4:
            raise RuntimeError(f"pocket corner edges: {len(pe)}")
        m.fillet(pe, rp, fid)
        removed += (lx * ly - (4 - PI) * rp * rp) * d
        pockets.append({"size": [lx, ly], "depth": d, "corner_radius": rp})
    hole_r = uni(rng, 3, 4.5)
    inset = 9.0
    for k, (hx, hy) in enumerate(
        [(inset, inset), (a - inset, inset), (a - inset, b - inset), (inset, b - inset)]
    ):
        fid = f"hole_{k}"
        m.add_feature(fid, "hole", {"subtype": "through", "radius": hole_r, "center_xy": [hx, hy]})
        m.cut(cylinder(hole_r, t + 2, hx, hy, -1), fid)
        removed += PI * hole_r**2 * t
    params = {"plate": [a, b, t], "corner_radius": rc, "pockets": pockets, "hole_radius": hole_r}
    return Built(m, params, (a * b - (4 - PI) * rc * rc) * t - removed)


# -- B-spline surfaces ------------------------------------------------------------
def _clamped_knots(n_poles: int, degree: int) -> np.ndarray:
    inner = n_poles - degree - 1
    return np.concatenate(
        [np.zeros(degree + 1), np.linspace(0, 1, inner + 2)[1:-1], np.ones(degree + 1)]
    )


def _greville(knots: np.ndarray, degree: int, n: int) -> np.ndarray:
    return np.array([knots[i + 1 : i + degree + 1].mean() for i in range(n)])


def _array1(values, cls):
    arr = cls(1, len(values))
    for i, v in enumerate(values, start=1):
        arr.SetValue(i, v)
    return arr


def height_surface(
    w: float, d: float, z0: float, amp: float, rng: np.random.Generator, nu: int = 6, nv: int = 5
) -> tuple[Geom_BSplineSurface, dict[str, Any], float]:
    """Bicubic B-spline height field over [0,w] x [0,d].

    Poles sit at Greville abscissae in x and y, so x = w*u and y = d*v exactly
    (linear precision) and the surface is z(x, y) with z from the pole heights.
    Returns the surface, its parameters and the exact volume under it (down to z=0):
    the integral of B-spline basis function i is (t[i+p+1] - t[i]) / (p+1).
    """
    deg = 3
    ku, kv = _clamped_knots(nu, deg), _clamped_knots(nv, deg)
    gu, gv = _greville(ku, deg, nu), _greville(kv, deg, nv)
    h = np.round(z0 + amp * rng.uniform(-1.0, 1.0, size=(nu, nv)), 3)
    poles = TColgp_Array2OfPnt(1, nu, 1, nv)
    for i in range(nu):
        for j in range(nv):
            poles.SetValue(i + 1, j + 1, gp_Pnt(w * gu[i], d * gv[j], float(h[i, j])))
    uk, um = np.unique(ku, return_counts=True)
    vk, vm = np.unique(kv, return_counts=True)
    surf = Geom_BSplineSurface(
        poles,
        _array1([float(x) for x in uk], TColStd_Array1OfReal),
        _array1([float(x) for x in vk], TColStd_Array1OfReal),
        _array1([int(x) for x in um], TColStd_Array1OfInteger),
        _array1([int(x) for x in vm], TColStd_Array1OfInteger),
        deg,
        deg,
    )
    iu = np.array([(ku[i + deg + 1] - ku[i]) / (deg + 1) for i in range(nu)])
    iv = np.array([(kv[j + deg + 1] - kv[j]) / (deg + 1) for j in range(nv)])
    volume = float(w * d * iu @ h @ iv)
    params = {"w": w, "d": d, "degree": deg, "n_poles": [nu, nv], "heights": h.tolist()}
    return surf, params, volume


def spline_cap_tool(surf: Geom_BSplineSurface, rise: float) -> TopoDS_Shape:
    """Solid above the B-spline face (prism of the face by ``rise`` along +Z)."""
    face = BRepBuilderAPI_MakeFace(surf, 1e-7).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, rise)).Shape()


def build_bspline_solid(index: int, rng: np.random.Generator) -> Built:
    variant = ("untrimmed", "inner_trim", "outer_trim")[index % 3]
    w, d, z0, amp = uni(rng, 50, 80), uni(rng, 40, 60), uni(rng, 15, 20), uni(rng, 2, 5)
    surf, sp, vol = height_surface(w, d, z0, amp, rng)
    zmax = z0 + amp
    m = Model(box(w, d, zmax + 1.0))
    m.add_feature("bspline_top", "freeform_face", {"kind": "bicubic B-spline height field", **sp})
    m.cut(spline_cap_tool(surf, 2 * amp + 3.0), "bspline_top")
    expected: float | None = vol
    notes = [
        "Top face is an exact bicubic B-spline surface defined by its poles; the side walls "
        "are planes. Volume (untrimmed) is the closed-form integral of the surface."
    ]
    params: dict[str, Any] = {"variant": variant, "surface": sp}
    if variant == "inner_trim":
        r = r3(0.18 * min(w, d))
        m.add_feature(
            "trim_hole", "hole", {"subtype": "through", "radius": r, "center_xy": [w / 2, d / 2]}
        )
        m.cut(cylinder(r, zmax + 4, w / 2, d / 2, -1), "trim_hole")
        expected = None
        params["trim_hole_radius"] = r
        notes.append("Top face is trimmed by a circular inner loop; no closed-form volume.")
    elif variant == "outer_trim":
        r = r3(0.3 * min(w, d))
        m.add_feature("trim_notch", "cut", {"kind": "cylindrical corner notch", "radius": r})
        m.cut(cylinder(r, zmax + 4, w, d, -1), "trim_notch")
        expected = None
        params["trim_notch_radius"] = r
        notes.append("Top face outer boundary has a circular arc (corner notch); no closed form.")
    return Built(m, params, expected, notes)


# -- aerofoil blade ------------------------------------------------------------------
def build_aerofoil(index: int, rng: np.random.Generator) -> Built:
    digits = [(2, 4, 12), (4, 4, 12), (0, 0, 10), (6, 3, 15), (2, 3, 9)][index % 5]
    m_, p_, t_ = digits[0] / 100.0, digits[1] / 10.0, digits[2] / 100.0
    chord0 = uni(rng, 40, 80)
    taper = uni(rng, 0.5, 0.9)
    twist = uni(rng, 5, 25)  # total twist, deg
    span = uni(rng, 60, 120)
    n_sec = 4
    sections = []
    upper, lower = naca.section_points(m_, p_, t_)
    thru = BRepOffsetAPI_ThruSections(True, False, 1e-6)
    for s in np.linspace(0.0, 1.0, n_sec):
        chord = chord0 * (1 - s * (1 - taper))
        tw = np.radians(twist * s)
        z = span * s
        e_u = BRepBuilderAPI_MakeEdge(
            naca.interpolate_curve(naca.transform_section(upper, chord, tw, z))
        ).Edge()
        e_l = BRepBuilderAPI_MakeEdge(
            naca.interpolate_curve(naca.transform_section(lower, chord, tw, z))
        ).Edge()
        wire = BRepBuilderAPI_MakeWire()
        wire.Add(e_u)
        wire.Add(e_l)
        thru.AddWire(wire.Wire())
        sections.append({"chord": r3(chord), "twist_deg": r3(twist * s), "z": r3(z)})
    thru.CheckCompatibility(False)
    thru.Build()
    code = f"{digits[0]}{digits[1]}{digits[2]:02d}"
    m = Model(thru.Shape())
    whole_shape_feature(m, "loft", {"naca": code, "sections": sections})
    params = {
        "naca": code,
        "m": m_,
        "p": p_,
        "t": t_,
        "chord_root": chord0,
        "taper": taper,
        "twist_deg": twist,
        "span": span,
        "sections": sections,
    }
    notes = [
        "Section curves are cubic B-spline interpolants through 41 closed-form NACA points "
        "(cosine spacing), so the surface follows the formula to interpolation accuracy, not "
        "exactly. The blade is a ThruSections loft: its faces are B-splines of the section "
        "stack. No closed-form volume."
    ]
    return Built(m, params, None, notes)


# -- bracket -------------------------------------------------------------------------
def build_bracket(index: int, rng: np.random.Generator) -> Built:
    a, b, t = uni(rng, 50, 80), uni(rng, 30, 50), uni(rng, 6, 10)
    tu, height = uni(rng, 6, 10), uni(rng, 40, 60)
    r_in, r_out = uni(rng, 3, 6), uni(rng, 2, 4)
    amp = uni(rng, 1.5, 3.0)
    m = Model(box(a, b, t))
    m.fuse(box(tu, b, height + amp + 1.0))
    surf, sp, _ = height_surface(tu, b, height, amp, rng, nu=5, nv=5)
    m.add_feature("bspline_cap", "freeform_face", {"kind": "bicubic B-spline top", **sp})
    m.cut(spline_cap_tool(surf, 2 * amp + 3.0), "bspline_cap")
    inner = select_edges(
        m.shape,
        lambda p, tg, k: (
            k == "line" and abs(tg[1]) > 0.99 and abs(p[0] - tu) < 1e-6 and abs(p[2] - t) < 1e-6
        ),
    )
    outer = select_edges(
        m.shape,
        lambda p, tg, k: (
            k == "line" and abs(tg[1]) > 0.99 and abs(p[0]) < 1e-6 and abs(p[2]) < 1e-6
        ),
    )
    if len(inner) != 1 or len(outer) != 1:
        raise RuntimeError("bend edges not found")
    m.add_feature("fillet_inner", "fillet", {"radius": r_in, "edge": "inner bend"})
    m.fillet(inner, r_in, "fillet_inner")
    m.add_feature("fillet_outer", "fillet", {"radius": r_out, "edge": "outer bend"})
    m.fillet(outer, r_out, "fillet_outer")
    hole_r = uni(rng, 3, 5)
    hx = tu + 0.65 * (a - tu)
    for k, hy in enumerate((0.3 * b, 0.7 * b)):
        fid = f"hole_{k}"
        m.add_feature(fid, "hole", {"subtype": "through", "radius": hole_r, "axis": "z"})
        m.cut(cylinder(hole_r, t + 2, hx, hy, -1), fid)
    m.add_feature("hole_side", "hole", {"subtype": "through", "radius": hole_r, "axis": "x"})
    side = BRepPrimAPI_MakeCylinder(
        gp_Ax2(gp_Pnt(-1, 0.5 * b, 0.65 * height), gp_Dir(1, 0, 0)), hole_r, tu + 2
    ).Shape()
    m.cut(side, "hole_side")
    params = {
        "base": [a, b, t],
        "upright_thickness": tu,
        "upright_height": height,
        "inner_radius": r_in,
        "outer_radius": r_out,
        "hole_radius": hole_r,
        "cap_surface": sp,
    }
    notes = ["L-bracket with a B-spline top cap, bend fillets and holes; no closed-form volume."]
    return Built(m, params, None, notes)


FAMILIES: dict[str, Callable[[int, np.random.Generator], Built]] = {
    "prim_box": build_prim_box,
    "prim_cyl_cone": build_prim_cyl_cone,
    "prim_sph_torus": build_prim_sph_torus,
    "block_features": build_block_features,
    "block_fillets": build_block_fillets,
    "shaft": build_shaft,
    "flange": build_flange,
    "disk": build_disk,
    "cover_plate": build_cover_plate,
    "bspline_solid": build_bspline_solid,
    "aerofoil": build_aerofoil,
    "bracket": build_bracket,
}
