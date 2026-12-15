"""Part catalogue, tessellation settings and dedicated shallow-angle parts for E2/E3."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from OCC.Core.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeWire,
)
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism
from OCC.Core.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt, gp_Vec
from rsbench import occ_utils as ou
from rsbench.manifest import split_of
from rsbench.synth import FAMILIES, generate_part, part_id_of
from rsbench.synth.groundtruth import build_edges, build_faces
from rsbench.types import PartGT

PER_FAMILY = 8


@dataclass(frozen=True)
class Setting:
    name: str
    linear_mm: float
    angular_rad: float
    relative: bool = False


def _lin(v: float, a: float = 0.5) -> Setting:
    return Setting(f"lin{v:g}_ang{a:g}", v, a)


def _ang(a: float, v: float = 0.05) -> Setting:
    return Setting(f"lin{v:g}_ang{a:g}", v, a)


#: linear deflection sweep (fine to very coarse), angular sweep, relative deflection sweep
SETTINGS: list[Setting] = [
    _lin(0.005),
    _lin(0.02),
    _lin(0.05),
    _lin(0.1),
    _lin(0.3),
    _lin(1.0),
    _ang(0.05),
    _ang(0.1),
    _ang(0.2),
    _ang(0.4),
    _ang(0.8),
    Setting("rel0.0005_ang0.5", 0.0005, 0.5, True),
    Setting("rel0.002_ang0.5", 0.002, 0.5, True),
    Setting("rel0.01_ang0.5", 0.01, 0.5, True),
]
SETTING_BY_NAME = {s.name: s for s in SETTINGS}


def catalogue(per_family: int = PER_FAMILY) -> list[dict]:
    out = []
    for fam in sorted(FAMILIES):
        for i in range(per_family):
            pid = part_id_of(fam, i)
            out.append({"family": fam, "index": i, "part_id": pid, "split": split_of(pid)})
    return out


def build_part(family: str, index: int):
    return generate_part(family, index)


# ------------------------------------------------------------------ shallow-angle parts -------
def _prism(points2d, arcs, depth: float = 20.0):
    """Extrude a planar profile (lines and arcs in the XY plane) along +Z."""
    wire = BRepBuilderAPI_MakeWire()
    for item in arcs:
        wire.Add(item)
    face = BRepBuilderAPI_MakeFace(wire.Wire()).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, depth)).Shape()


def _line(p, q):
    return BRepBuilderAPI_MakeEdge(gp_Pnt(p[0], p[1], 0), gp_Pnt(q[0], q[1], 0)).Edge()


def _arc(center, radius, a0, a1):
    """Counter-clockwise circular arc from angle a0 to a1 (radians) about ``center``."""
    circ = gp_Circ(gp_Ax2(gp_Pnt(center[0], center[1], 0), gp_Dir(0, 0, 1)), radius)
    return BRepBuilderAPI_MakeEdge(circ, a0, a1).Edge()


def kink_plate(phi_deg: float, convex: bool, length: float = 25.0, thick: float = 20.0):
    """Two planar faces meeting at an exact dihedral (exterior) angle ``phi_deg``."""
    phi = np.radians(phi_deg) * (1.0 if convex else -1.0)
    # the profile runs left to right with the free surface on top; positive phi turns it up
    # (concave surface seen from outside), so "convex" uses the opposite turn
    s = -phi
    p0, p1, p2 = (0.0, -thick), (0.0, 0.0), (length, 0.0)
    p3 = (length + length * np.cos(s), length * np.sin(s))
    p4 = (p3[0], -thick)
    pts = [p0, p1, p2, p3, p4]
    edges = [_line(pts[i], pts[(i + 1) % 5]) for i in range(5)]
    return _prism(pts, edges)


def arc_kink(
    phi_deg: float, radius: float, sweep_deg: float, turn_up: bool, same_turn: bool, length=12.0
):
    """Plane, tangent arc (G1), then a planar face meeting the arc at a kink of ``phi_deg``.

    ``turn_up``: arc curves upward (concave surface) or downward (convex); ``same_turn``: the
    kink turns the same way as the arc or the opposite way.
    """
    sw = np.radians(sweep_deg)
    ph = np.radians(phi_deg) * (1.0 if same_turn else -1.0)
    thick = 2.0 * (radius + length)
    sgn = 1.0 if turn_up else -1.0
    # arc starts at (L, 0) with tangent +x; centre above (turn_up) or below
    c = (length, sgn * radius)
    a_start = -sgn * np.pi / 2
    a_end = a_start + sgn * sw
    e0 = (length + radius * np.sin(sw), sgn * radius * (1 - np.cos(sw)))
    direction = sgn * (sw + ph)  # heading of the last line, from +x
    p_end = (e0[0] + length * np.cos(direction), e0[1] + length * np.sin(direction))
    pts_top = [(0.0, 0.0), (length, 0.0)]
    bottom = -thick
    edges = [_line((0.0, bottom), (0.0, 0.0)), _line(*pts_top)]
    if sgn > 0:
        edges.append(_arc(c, radius, a_start, a_end))
    else:
        # arc runs clockwise: build it ccw from a_end to a_start (same curve)
        edges.append(_arc(c, radius, a_end, a_start))
    edges.append(_line(e0, p_end))
    edges.append(_line(p_end, (p_end[0], bottom)))
    edges.append(_line((p_end[0], bottom), (0.0, bottom)))
    return _prism(None, edges)


def make_simple_part(part_id: str, family: str, shape, params: dict) -> SimpleNamespace:
    faces = build_faces(shape, {}, {})
    edges, details = build_edges(shape)
    lo, hi = ou.bounding_box(shape)
    gt = PartGT(
        part_id=part_id,
        family=family,
        params=params,
        faces=faces,
        edges=edges,
        features=[],
        volume_mm3=ou.volume_mm3(shape),
        area_mm2=ou.area_mm2(shape),
        bbox_min=tuple(float(x) for x in lo),
        bbox_max=tuple(float(x) for x in hi),
    )
    return SimpleNamespace(gt=gt, shape=shape, edge_details=details)


def shallow_parts() -> list[dict]:
    """Dedicated shallow-angle parts (exact OCC constructions); analysis-only, never tuned on."""
    angles = [1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 15.0, 20.0, 30.0, 45.0]
    out = []
    for phi in angles:
        for convex in (True, False):
            out.append(
                {
                    "family": "shallow_plane",
                    "part_id": f"shallow_plane_{phi:g}_{'cvx' if convex else 'ccv'}",
                    "kind": "plane",
                    "phi": phi,
                    "convex": convex,
                }
            )
    for phi in angles:
        for up in (True, False):
            for same in (True, False):
                out.append(
                    {
                        "family": "shallow_arc",
                        "part_id": f"shallow_arc_{phi:g}_{'up' if up else 'dn'}_"
                        f"{'same' if same else 'opp'}",
                        "kind": "arc",
                        "phi": phi,
                        "up": up,
                        "same": same,
                    }
                )
    for o in out:
        o["split"] = "analysis"
    return out


def build_shallow(rec: dict) -> SimpleNamespace:
    if rec["kind"] == "plane":
        shape = kink_plate(rec["phi"], rec["convex"])
    else:
        shape = arc_kink(rec["phi"], 5.0, 60.0, rec["up"], rec["same"])
    return make_simple_part(rec["part_id"], rec["family"], shape, {k: v for k, v in rec.items()})
