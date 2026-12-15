"""Exact test geometry (OpenCascade) and exact distance functions for the fitting prototypes.

Ground truth comes from the exact OCC surface definitions; the vertices come from the kernel
tessellation (``rsbench.occ_utils.tessellate``), so they lie on the exact surface.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
for _p in (_REPO / "benchmarks",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace  # noqa: E402
from OCC.Core.Geom import (  # noqa: E402
    Geom_ConicalSurface,
    Geom_CylindricalSurface,
    Geom_SphericalSurface,
    Geom_ToroidalSurface,
)
from OCC.Core.gp import gp_Ax3, gp_Dir, gp_Pnt  # noqa: E402
from rsbench.occ_utils import tessellate  # noqa: E402

AX = gp_Ax3(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))
PARAM_COUNT = {"plane": 3, "sphere": 4, "cylinder": 5, "cone": 6, "torus": 7}


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.standard_normal((3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


# ------------------------------------------------------------------ exact distances ----------
def dist(kind: str, g: dict, x: np.ndarray) -> np.ndarray:
    """Signed exact distance of points ``x`` (n, 3) to the surface described by geometry ``g``."""
    if kind == "plane":
        return x @ g["n"] - g["d"]
    if kind == "sphere":
        return np.linalg.norm(x - g["c"], axis=1) - g["R"]
    if kind == "cylinder":
        q = x - g["p0"]
        h = q @ g["a"]
        return np.linalg.norm(q - h[:, None] * g["a"], axis=1) - g["R"]
    if kind == "cone":
        q = x - g["apex"]
        h = q @ g["a"]
        rho = np.linalg.norm(q - h[:, None] * g["a"], axis=1)
        return rho * math.cos(g["beta"]) - np.abs(h) * math.sin(g["beta"])
    if kind == "torus":
        q = x - g["C"]
        h = q @ g["a"]
        rho = np.linalg.norm(q - h[:, None] * g["a"], axis=1)
        return np.hypot(rho - g["R"], h) - g["r"]
    raise ValueError(kind)


def axis_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between two axis directions (sign ignored), accurate for tiny angles."""
    a, b = unit(a), unit(b)
    return math.degrees(math.atan2(float(np.linalg.norm(np.cross(a, b))), abs(float(a @ b))))


def line_point_distance(p0: np.ndarray, a: np.ndarray, x: np.ndarray) -> float:
    q = x - p0
    return float(np.linalg.norm(q - (q @ a) * a))


# ------------------------------------------------------------------ patch builders ------------
def _grid(u0, u1, v0, v1, n=40):
    return np.meshgrid(np.linspace(u0, u1, n), np.linspace(v0, v1, n), indexing="ij")


def make_patch(kind: str, p: dict, lin: float = 0.005, ang: float = 0.05) -> dict:
    """Canonical-frame patch: returns vertices, triangles, exact geometry and dense GT samples.

    ``p`` keys by kind (angles in degrees):
      cylinder: R, sweep, length
      cone:     R0 (radius at z=0), half_angle, sweep, length   (data at z in [0, length])
      sphere:   R, cap (polar half angle of the cap)
      torus:    R, r, sweep_major, sweep_minor                  (centred on the outer equator)
    """
    if kind == "cylinder":
        R, sw, ln = p["R"], math.radians(p["sweep"]), p["length"]
        face = BRepBuilderAPI_MakeFace(Geom_CylindricalSurface(AX, R), -sw / 2, sw / 2, 0, ln, 1e-9)
        uu, vv = _grid(-sw / 2, sw / 2, 0, ln)
        dense = np.c_[(R * np.cos(uu)).ravel(), (R * np.sin(uu)).ravel(), vv.ravel()]
        geo = {"p0": np.zeros(3), "a": np.array([0, 0, 1.0]), "R": R}
    elif kind == "cone":
        R0, be = p["R0"], math.radians(p["half_angle"])
        sw, ln = math.radians(p["sweep"]), p["length"]
        face = BRepBuilderAPI_MakeFace(
            Geom_ConicalSurface(AX, be, R0), -sw / 2, sw / 2, 0, ln / math.cos(be), 1e-9
        )
        uu, vv = _grid(-sw / 2, sw / 2, 0, ln)
        rad = R0 + vv * math.tan(be)
        dense = np.c_[(rad * np.cos(uu)).ravel(), (rad * np.sin(uu)).ravel(), vv.ravel()]
        geo = {
            "apex": np.array([0, 0, -R0 / math.tan(be)]),
            "a": np.array([0, 0, 1.0]),
            "beta": be,
            "R0": R0,
        }
    elif kind == "sphere":
        R, cap = p["R"], math.radians(p["cap"])
        face = BRepBuilderAPI_MakeFace(
            Geom_SphericalSurface(AX, R), 0, 2 * math.pi, math.pi / 2 - cap, math.pi / 2, 1e-9
        )
        uu, vv = _grid(0, 2 * math.pi, math.pi / 2 - cap, math.pi / 2)
        dense = (
            R
            * np.c_[
                (np.cos(vv) * np.cos(uu)).ravel(),
                (np.cos(vv) * np.sin(uu)).ravel(),
                np.sin(vv).ravel(),
            ]
        )
        geo = {"c": np.zeros(3), "R": R}
    elif kind == "torus":
        R, r = p["R"], p["r"]
        su, sv = math.radians(p["sweep_major"]), math.radians(p["sweep_minor"])
        face = BRepBuilderAPI_MakeFace(
            Geom_ToroidalSurface(AX, R, r), -su / 2, su / 2, -sv / 2, sv / 2, 1e-9
        )
        uu, vv = _grid(-su / 2, su / 2, -sv / 2, sv / 2)
        rad = R + r * np.cos(vv)
        dense = np.c_[
            (rad * np.cos(uu)).ravel(), (rad * np.sin(uu)).ravel(), (r * np.sin(vv)).ravel()
        ]
        geo = {"C": np.zeros(3), "a": np.array([0, 0, 1.0]), "R": R, "r": r}
    else:
        raise ValueError(kind)
    mesh = tessellate(face.Face(), lin, ang)
    return {
        "kind": kind,
        "params": dict(p),
        "vertices": mesh.vertices,
        "triangles": mesh.triangles,
        "geometry": geo,
        "dense": dense,
    }


def transform_patch(patch: dict, rot: np.ndarray, shift: np.ndarray) -> dict:
    """Rigid motion x -> rot @ x + shift of vertices, dense samples and geometry (float64)."""
    out = dict(patch)
    out["vertices"] = patch["vertices"] @ rot.T + shift
    out["dense"] = patch["dense"] @ rot.T + shift
    g = {}
    for k, v in patch["geometry"].items():
        if isinstance(v, np.ndarray):
            g[k] = rot @ v if k == "a" else rot @ v + shift
        else:
            g[k] = v
    out["geometry"] = g
    return out


def vertex_normals(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Area-weighted vertex normals of a mesh (used only for initialisation)."""
    tri = vertices[triangles]
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    acc = np.zeros_like(vertices)
    for k in range(3):
        np.add.at(acc, triangles[:, k], fn)
    nrm = np.linalg.norm(acc, axis=1, keepdims=True)
    return acc / np.where(nrm > 0, nrm, 1.0)


def _surf(kind: str, p: dict, u, v):
    if kind == "cylinder":
        return np.stack([p["R"] * np.cos(u), p["R"] * np.sin(u), v + 0 * u], axis=-1)
    if kind == "cone":
        rad = p["R0"] + v * math.tan(math.radians(p["half_angle"]))
        return np.stack([rad * np.cos(u), rad * np.sin(u), v + 0 * u], axis=-1)
    if kind == "sphere":
        return p["R"] * np.stack(
            [np.cos(v) * np.cos(u), np.cos(v) * np.sin(u), np.sin(v) + 0 * u], -1
        )
    rad = p["R"] + p["r"] * np.cos(v)
    return np.stack([rad * np.cos(u), rad * np.sin(u), p["r"] * np.sin(v) + 0 * u], axis=-1)


def grid_patch(kind: str, p: dict, n: int = 8):
    """Uniform parametric grid of exact surface points (an FE-node-like sampling) and normals.

    Normals come from central differences of the exact parametrisation (used for seeds only).
    """
    if kind in ("cylinder", "cone"):
        sw = math.radians(p["sweep"])
        us = np.linspace(-sw / 2, sw / 2, n)
        vs = np.linspace(0, p["length"], n)
    elif kind == "sphere":
        cap = math.radians(p["cap"])
        us = np.linspace(0, 2 * math.pi, 2 * n + 1)[:-1]
        vs = np.linspace(math.pi / 2 - cap, math.pi / 2, n + 1)[:-1]
    else:
        su, sv = math.radians(p["sweep_major"]), math.radians(p["sweep_minor"])
        us = np.linspace(-su / 2, su / 2, n)
        vs = np.linspace(-sv / 2, sv / 2, n)
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    h = 1e-6
    pts = _surf(kind, p, uu, vv)
    pu = (_surf(kind, p, uu + h, vv) - _surf(kind, p, uu - h, vv)) / (2 * h)
    pv = (_surf(kind, p, uu, vv + h) - _surf(kind, p, uu, vv - h)) / (2 * h)
    nrm = np.cross(pu, pv)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    return pts.reshape(-1, 3), nrm.reshape(-1, 3)
