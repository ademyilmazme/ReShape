"""Fitted surfaces and their bounded patches for ``kernel.arrangement``.

``Surface``: the OCC surface of a fit (``kernel.build.make_surface``) with the closed-form frame of
the same parameterisation (``geometry.primitives``), for vectorised distances, projections,
normals and (u, v). ``bounded_face``: the patch of a surface the arrangement intersects, its
region's parameter range plus a margin that reaches across the blends next to it, within the
mesh box enlarged by ``BOX_MARGIN``. Local patches keep tori, cones and spheres from cutting the
whole box (spurious cells, a cone across its apex, the inner part of a torus) and keep the
Boolean small.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeFace
from OCC.Core.Geom import Geom_ToroidalSurface
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCC.Core.GeomLProp import GeomLProp_SLProps
from OCC.Core.gp import gp_Pnt

from ..geometry.primitives import primitive_project, primitive_uv
from .build import make_surface
from .seam import seam_direction, surface_axis

BOX_MARGIN = 0.15  # share of the mesh diagonal the patches may reach beyond the mesh box
TWO_PI = 2.0 * math.pi


def _vec(d) -> np.ndarray:
    return np.array(d.Coord(), float)


@dataclass(frozen=True, slots=True)
class Surface:
    """A fitted analytic surface: the OCC surface and the closed-form frame of the same
    parameterisation (``geometry.primitives``: ``O``, ``z``, ``x``, ``R``, ``r``, ``alpha``).
    ``exact_uv`` is False where the closed form is not the OCC parameterisation (the spindle
    torus, a surface of revolution): its (u, v) then come from an OCC projection."""

    kind: str
    prm: dict
    geom: Any
    exact_uv: bool
    sign: float  # the OCC normal is ``sign * normal(p)``

    def distance(self, Y: np.ndarray) -> np.ndarray:
        """Signed distance (``geometry.primitives.primitive_distance``, without its frame
        set-up per call)."""
        p = self.prm
        d = np.asarray(Y, float).reshape(-1, 3) - p["O"]
        dz = d @ p["z"]
        if self.kind == "plane":
            return dz
        if self.kind == "sphere":
            return np.linalg.norm(d, axis=1) - p["R"]
        rho = np.sqrt(np.maximum((d * d).sum(axis=1) - dz * dz, 0.0))
        if self.kind == "cylinder":
            return rho - p["R"]
        if self.kind == "cone":
            return (rho - p["R"]) * math.cos(p["alpha"]) - dz * math.sin(p["alpha"])
        return np.hypot(rho - p["R"], dz) - p["r"]

    def project(self, Y: np.ndarray) -> np.ndarray:
        return primitive_project(self.kind, self.prm, np.asarray(Y, float).reshape(-1, 3))

    def normal(self, Y: np.ndarray) -> np.ndarray:
        """Unit gradient of the signed distance at points on or near the surface."""
        Y = np.asarray(Y, float).reshape(-1, 3)
        p = self.prm
        if self.kind == "plane":
            return np.tile(p["z"], (len(Y), 1))
        d = Y - p["O"]
        if self.kind == "sphere":
            out = d
        else:
            radial = d - np.outer(d @ p["z"], p["z"])
            rho = np.linalg.norm(radial, axis=1, keepdims=True)
            radial = np.where(rho > 1e-12, radial / np.maximum(rho, 1e-300), p["x"])
            if self.kind == "cylinder":
                out = radial
            elif self.kind == "cone":
                a = p["alpha"]
                out = math.cos(a) * radial - math.sin(a) * p["z"]
            else:  # torus
                out = Y - (p["O"] + p["R"] * radial)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-300)

    def uv(self, Y: np.ndarray) -> np.ndarray:
        Y = np.asarray(Y, float).reshape(-1, 3)
        if self.exact_uv:
            return primitive_uv(self.kind, self.prm, Y)
        out = np.full((len(Y), 2), np.nan)
        pr = GeomAPI_ProjectPointOnSurf()
        for i, y in enumerate(Y):
            pr.Init(gp_Pnt(*map(float, y)), self.geom)
            if pr.NbPoints() > 0:
                out[i] = pr.LowerDistanceParameters()
        return out


def make_surfaces(kind: str, g: dict, P: np.ndarray, seam_of: np.ndarray | None = None) -> Surface:
    """``Surface`` of a fit in ``recon.fits`` conventions (``kernel.build.make_surface``).
    ``seam_of``: points the seam of a periodic surface keeps away from (the middle of their
    widest angular gap). A patch that goes all the way round has a boundary at its seam, and one
    that runs 0.07 mm beside an edge of the part leaves the Boolean a sliver (ABC 2062)."""
    axis = None if seam_of is None else surface_axis(kind, g, P)
    xdir = None if axis is None else seam_direction(*axis, seam_of)
    geom = make_surface(kind, g, P, xdir)
    if kind == "torus" and not isinstance(geom, Geom_ToroidalSurface):  # spindle torus
        a = np.asarray(g["a"], float) / np.linalg.norm(g["a"])
        x = np.cross(a, [1.0, 0.0, 0.0] if abs(a[0]) < 0.9 else [0.0, 1.0, 0.0])
        prm = {"O": np.asarray(g["c"], float), "z": a, "x": x / np.linalg.norm(x),
               "R": float(g["R"]), "r": float(g["r"])}  # fmt: skip
        exact = False
    else:
        pos = geom.Position()
        prm = {"O": _vec(pos.Location()), "z": _vec(pos.Direction()), "x": _vec(pos.XDirection())}
        exact = bool(pos.Direct())
        if kind in ("cylinder", "sphere"):
            prm["R"] = float(geom.Radius())
        elif kind == "cone":
            prm.update(R=float(geom.RefRadius()), alpha=float(geom.SemiAngle()))
        elif kind == "torus":
            prm.update(R=float(geom.MajorRadius()), r=float(geom.MinorRadius()))
    # the orientation of the OCC normal, compared at one point (an unbounded parameter range
    # is reported as +-2e100: such a direction is sampled at 0)
    u0, u1, v0, v1 = geom.Bounds()
    u = 0.3 if max(abs(u0), abs(u1)) > 1e50 else u0 + 0.3 * (u1 - u0)
    v = 0.0 if max(abs(v0), abs(v1)) > 1e50 else v0 + 0.6 * (v1 - v0)
    props = GeomLProp_SLProps(geom, u, v, 1, 1e-9)
    sign = 1.0
    if props.IsNormalDefined():
        s = Surface(kind, prm, geom, exact, 1.0)
        sign = 1.0 if _vec(props.Normal()) @ s.normal(_vec(props.Value()))[0] >= 0 else -1.0
    return Surface(kind, prm, geom, exact, sign)


def same_surface(s1: Surface, P1: np.ndarray, s2: Surface, P2: np.ndarray, tol: float) -> bool:
    """One surface: same kind and each region's points within ``tol`` of the other surface."""
    if s1.kind != s2.kind:
        return False
    return bool(np.abs(s2.distance(P1)).max() <= tol and np.abs(s1.distance(P2)).max() <= tol)


# ------------------------------------------------------------------ bounded patches ----------
def _angular_range(u: np.ndarray, du: float) -> tuple[float, float]:
    """Parameter range covering the angles ``u`` plus ``du`` on both sides (the arc opposite
    the widest gap between them); the full turn [0, 2 pi] when that covers the circle (a full
    turn starting elsewhere makes ``BOPAlgo_MakerVolume`` lose the face)."""
    us = np.sort(np.mod(u[np.isfinite(u)], TWO_PI))
    if len(us) < 2:
        return 0.0, TWO_PI
    gaps = np.diff(np.append(us, us[0] + TWO_PI))
    k = int(np.argmax(gaps))
    start = float(us[(k + 1) % len(us)])
    end = float(us[k]) + (TWO_PI if k + 1 < len(us) else 0.0)
    if end - start + 2.0 * du >= TWO_PI - 1e-9:
        return 0.0, TWO_PI
    return start - du, end + du


def _step(s: Surface, E: np.ndarray | None) -> tuple[float, float]:
    """Largest angle (u, v) one mesh edge of the region spans on ``s``: a gap between the
    region's vertices up to that size is inside a triangle (a coarse ring of facets)."""
    if E is None or not len(E):
        return 0.0, 0.0
    uv = s.uv(E.reshape(-1, 3)).reshape(-1, 2, 2)
    d = np.abs(np.mod(uv[:, 0] - uv[:, 1] + math.pi, TWO_PI) - math.pi)
    d = d[np.isfinite(d).all(axis=1)]
    return (float(d[:, 0].max()), float(d[:, 1].max())) if len(d) else (0.0, 0.0)


def bounded_face(s: Surface, P: np.ndarray, lo: np.ndarray, hi: np.ndarray, margin: float,
                 E: np.ndarray | None = None):  # fmt: skip
    """Face on ``s`` covering the region points ``P`` plus ``margin`` mm, inside box lo..hi;
    ``E`` (m, 2, 3): the region's mesh edges (the angular margin covers one edge's span)."""
    box = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                    for z in (lo[2], hi[2])])  # fmt: skip
    p, tol = s.prm, 1e-7
    if s.kind == "torus" and not s.exact_uv:  # spindle torus: its natural bounds (outer part)
        return BRepBuilderAPI_MakeFace(s.geom, tol).Face()
    uv = s.uv(P)
    if s.kind == "plane":
        cb = s.uv(box)
        u0 = max(cb[:, 0].min(), uv[:, 0].min() - margin)
        u1 = min(cb[:, 0].max(), uv[:, 0].max() + margin)
        v0 = max(cb[:, 1].min(), uv[:, 1].min() - margin)
        v1 = min(cb[:, 1].max(), uv[:, 1].max() + margin)
        return BRepBuilderAPI_MakeFace(s.geom, u0, u1, v0, v1, tol).Face()
    if s.kind in ("cylinder", "cone"):
        h = (box - p["O"]) @ p["z"]
        if s.kind == "cylinder":
            rad, vb = p["R"], h
        else:
            ca, sa = math.cos(p["alpha"]), math.sin(p["alpha"])
            rad = max(float((p["R"] + uv[:, 1] * sa).min()), 1e-3 * max(p["R"], 1.0))
            vb = h / ca
        u0, u1 = _angular_range(uv[:, 0], margin / rad + _step(s, E)[0])
        v0 = max(float(vb.min()), float(uv[:, 1].min()) - margin)
        v1 = min(float(vb.max()), float(uv[:, 1].max()) + margin)
        if s.kind == "cone":  # never across the apex
            v_apex = -p["R"] / math.sin(p["alpha"])
            v0 = max(v0, v_apex + 1e-6)
        return BRepBuilderAPI_MakeFace(s.geom, u0, u1, v0, v1, tol).Face()
    if s.kind == "sphere":
        su, sv = _step(s, E)
        u0, u1 = _angular_range(uv[:, 0], margin / p["R"] + su)
        v0 = max(-0.5 * math.pi, float(uv[:, 1].min()) - margin / p["R"] - sv)
        v1 = min(0.5 * math.pi, float(uv[:, 1].max()) + margin / p["R"] + sv)
        return BRepBuilderAPI_MakeFace(s.geom, u0, u1, v0, v1, tol).Face()
    if s.kind == "torus":
        inner = p["R"] - p["r"]
        su, sv = _step(s, E)
        du = margin / inner if inner > 1e-9 else TWO_PI
        u0, u1 = _angular_range(uv[:, 0], du + su)
        v0, v1 = _angular_range(uv[:, 1], margin / p["r"] + sv)
        return BRepBuilderAPI_MakeFace(s.geom, u0, u1, v0, v1, tol).Face()
    raise ValueError(f"no bounded face for {s.kind!r}")


__all__ = ["BOX_MARGIN", "Surface", "bounded_face", "make_surfaces", "same_surface"]
