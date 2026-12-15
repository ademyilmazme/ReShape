"""Free analytic refit of plane, cylinder, sphere, cone and torus faces to displaced nodes.

The refit moves and rotates the primitive and changes its radii / half angle freely (02 section
9.5). Material points are carried along by keeping their local coordinates ``(u, v)`` on the
primitive (frame rotated minimally, origin shifted with the mean node displacement). Only the
normal part of the displacement is observable by a refit, so the tangential part of a field on
a cylinder (torsion) is lost by construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.GeomAbs import (
    GeomAbs_Cone,
    GeomAbs_Cylinder,
    GeomAbs_Plane,
    GeomAbs_Sphere,
    GeomAbs_Torus,
)
from OCC.Core.TopoDS import TopoDS_Face
from scipy.optimize import least_squares

KINDS = {
    GeomAbs_Plane: "plane",
    GeomAbs_Cylinder: "cylinder",
    GeomAbs_Cone: "cone",
    GeomAbs_Sphere: "sphere",
    GeomAbs_Torus: "torus",
}


def _vec(d) -> np.ndarray:
    return np.array([d.X(), d.Y(), d.Z()], dtype=np.float64)


def read_primitive(face: TopoDS_Face) -> tuple[str, dict] | None:
    """Kind and OCC-style frame parameters of an analytic face (``None`` if not analytic)."""
    ad = BRepAdaptor_Surface(face, True)
    kind = KINDS.get(ad.GetType())
    if kind is None:
        return None
    g = {"plane": ad.Plane, "cylinder": ad.Cylinder, "cone": ad.Cone, "sphere": ad.Sphere}
    obj = g[kind]() if kind != "torus" else ad.Torus()
    pos = obj.Position()
    prm = {"O": _vec(pos.Location()), "z": _vec(pos.Direction()), "x": _vec(pos.XDirection())}
    if kind == "cylinder":
        prm["R"] = obj.Radius()
    elif kind == "sphere":
        prm["R"] = obj.Radius()
    elif kind == "cone":
        prm["R"] = obj.RefRadius()
        prm["alpha"] = obj.SemiAngle()
    elif kind == "torus":
        prm["R"] = obj.MajorRadius()
        prm["r"] = obj.MinorRadius()
    return kind, prm


def _y(prm) -> np.ndarray:
    return np.cross(prm["z"], prm["x"])


def eval_primitive(kind: str, prm: dict, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    org, z, x = prm["O"], prm["z"], prm["x"]
    y = _y(prm)
    cu, su = np.cos(u)[:, None], np.sin(u)[:, None]
    radial = cu * x + su * y
    if kind == "plane":
        return org + u[:, None] * x + v[:, None] * y
    if kind == "cylinder":
        return org + prm["R"] * radial + v[:, None] * z
    if kind == "cone":
        a = prm["alpha"]
        return org + (prm["R"] + v * np.sin(a))[:, None] * radial + (v * np.cos(a))[:, None] * z
    if kind == "sphere":
        return org + prm["R"] * (np.cos(v)[:, None] * radial + np.sin(v)[:, None] * z)
    if kind == "torus":
        return (
            org
            + (prm["R"] + prm["r"] * np.cos(v))[:, None] * radial
            + (prm["r"] * np.sin(v))[:, None] * z
        )
    raise ValueError(kind)


def invert_primitive(kind: str, prm: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Local coordinates ``(u, v)`` of points ``X`` (closed form, nominal primitive)."""
    d = X - prm["O"]
    x, z = prm["x"], prm["z"]
    y = _y(prm)
    dx, dy, dz = d @ x, d @ y, d @ z
    if kind == "plane":
        return dx, dy
    u = np.arctan2(dy, dx)
    if kind == "cylinder":
        return u, dz
    if kind == "cone":
        return u, dz / np.cos(prm["alpha"])
    if kind == "sphere":
        rho = np.linalg.norm(d, axis=1)
        return u, np.arcsin(np.clip(dz / np.maximum(rho, 1e-300), -1, 1))
    if kind == "torus":
        return u, np.arctan2(dz, np.hypot(dx, dy) - prm["R"])
    raise ValueError(kind)


def residual(kind: str, theta: dict, Y: np.ndarray) -> np.ndarray:
    """Signed distance of points ``Y`` to the primitive described by ``theta`` (free form)."""
    if kind == "plane":
        n = theta["n"] / np.linalg.norm(theta["n"])
        return Y @ n - theta["d"]
    if kind == "sphere":
        return np.linalg.norm(Y - theta["c"], axis=1) - theta["R"]
    a = theta["a"] / np.linalg.norm(theta["a"])
    d = Y - theta["c"]
    z = d @ a
    rho = np.linalg.norm(d - z[:, None] * a, axis=1)
    if kind == "cylinder":
        return rho - theta["R"]
    if kind == "cone":
        al = theta["alpha"]
        return rho * np.cos(al) - z * np.sin(al)
    if kind == "torus":
        return np.hypot(rho - theta["R"], z) - theta["r"]
    raise ValueError(kind)


def _pack(kind: str, prm: dict) -> np.ndarray:
    org, z = prm["O"], prm["z"]
    if kind == "plane":
        return np.r_[z, z @ org]
    if kind == "sphere":
        return np.r_[org, prm["R"]]
    if kind == "cylinder":
        return np.r_[org, z, prm["R"]]
    if kind == "cone":
        al = prm["alpha"]
        apex = org - (prm["R"] / np.tan(al)) * z
        return np.r_[apex, z, al]
    if kind == "torus":
        return np.r_[org, z, prm["R"], prm["r"]]
    raise ValueError(kind)


def _unpack(kind: str, p: np.ndarray) -> dict:
    if kind == "plane":
        return {"n": p[:3], "d": p[3]}
    if kind == "sphere":
        return {"c": p[:3], "R": p[3]}
    if kind == "cylinder":
        return {"c": p[:3], "a": p[3:6], "R": p[6]}
    if kind == "cone":
        return {"c": p[:3], "a": p[3:6], "alpha": p[6]}
    return {"c": p[:3], "a": p[3:6], "R": p[6], "r": p[7]}


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    s = np.linalg.norm(v)
    if s < 1e-14:
        return np.eye(3) if c > 0 else -np.eye(3)  # not used for near-opposite axes
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s**2)


@dataclass
class AnalyticFit:
    kind: str
    nominal: dict
    refit: dict  # OCC-style frame parameters of the refitted primitive
    max_error: float  # max |distance| of the displaced training nodes to the refit
    rms_error: float
    n_nodes: int
    converged: bool
    notes: list[str] = field(default_factory=list)

    def map_points(self, X: np.ndarray) -> np.ndarray:
        """Predicted positions of nominal points ``X``: same local ``(u, v)`` on the refit."""
        u, v = invert_primitive(self.kind, self.nominal, X)
        return eval_primitive(self.kind, self.refit, u, v)


def fit_primitive(kind: str, prm: dict, X: np.ndarray, U: np.ndarray) -> AnalyticFit | None:
    """Free refit to ``Y = X + U`` starting from the nominal primitive."""
    Y = X + U
    n_par = {"plane": 4, "sphere": 4, "cylinder": 7, "cone": 7, "torus": 8}[kind]
    if len(Y) < max(n_par, 3):
        return None
    p0 = _pack(kind, prm)
    c0 = Y.mean(axis=0)
    Yc = Y - c0  # centring only conditions the solve; parameters are mapped back
    p0c = p0.copy()
    if kind == "plane":
        p0c[3] = p0[3] - p0[:3] @ c0  # unit nominal normal
    else:
        p0c[:3] = p0[:3] - c0
    scale = max(float(np.ptp(Y, axis=0).max()), 1e-9)

    def fun(p):
        return residual(kind, _unpack(kind, p), Yc) / scale

    try:
        sol = least_squares(
            fun, p0c, method="trf", x_scale="jac", xtol=1e-14, ftol=1e-14, gtol=1e-14
        )
    except Exception as exc:  # pragma: no cover - degenerate data
        return AnalyticFit(kind, prm, prm, np.inf, np.inf, len(Y), False, [str(exc)])
    p = sol.x.copy()
    if kind == "plane":
        p[3] = p[3] + p[:3] @ c0 / np.linalg.norm(p[:3])
    else:
        p[:3] = p[:3] + c0
    th = _unpack(kind, p)
    r = residual(kind, th, Y)
    ok = bool(np.all(np.isfinite(r))) and sol.status > 0
    new = _new_frame(kind, prm, th, U.mean(axis=0))
    return AnalyticFit(
        kind, prm, new, float(np.abs(r).max()), float(np.sqrt(np.mean(r**2))), len(Y), ok
    )


def _new_frame(kind: str, prm: dict, th: dict, mean_u: np.ndarray) -> dict:
    """OCC-style frame of the refit: minimal rotation of the old frame, origin tracked."""
    org, z, x = prm["O"], prm["z"], prm["x"]
    tracked = org + mean_u
    if kind == "plane":
        zn = th["n"] / np.linalg.norm(th["n"])
        dn = th["d"]
        if zn @ z < 0:
            zn, dn = -zn, -dn
        Rm = _rotation_between(z, zn)
        On = tracked - ((tracked @ zn) - dn) * zn
        return {"O": On, "z": zn, "x": Rm @ x}
    if kind == "sphere":
        return {"O": th["c"], "z": z, "x": x, "R": th["R"]}
    a = th["a"] / np.linalg.norm(th["a"])
    if a @ z < 0:
        a = -a
    Rm = _rotation_between(z, a)
    xn = Rm @ x
    if kind == "torus":
        return {"O": th["c"], "z": a, "x": xn, "R": th["R"], "r": th["r"]}
    # point on the new axis closest to the tracked origin
    On = th["c"] + ((tracked - th["c"]) @ a) * a
    if kind == "cylinder":
        return {"O": On, "z": a, "x": xn, "R": th["R"]}
    al = th["alpha"]
    zc = (On - th["c"]) @ a  # axial distance from the new apex
    return {"O": On, "z": a, "x": xn, "R": zc * np.tan(al), "alpha": al}
