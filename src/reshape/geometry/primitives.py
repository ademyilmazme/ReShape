"""Closed-form analytic surfaces (plane, cylinder, cone, sphere, torus) and the free refit (VS3).

Promoted from ``research/prototypes/morphing/analytic.py`` (free refit) and
``research/prototypes/brep_update/primitives.py`` (distance, projection, (u, v) inversion,
snapping), reviewed. Frames follow the OpenCascade convention: ``O`` origin, ``z`` axis, ``x``
reference direction, ``y = z x x``, ``R`` (reference / major / sphere radius), ``r`` (minor
radius), ``alpha`` (cone half angle). The (u, v) conventions are those of the ``Geom_*``
surfaces, so a point inverted here evaluates identically in the kernel.

Changes with respect to the prototypes:

- the refit reports **identifiability**: the condition number of the Jacobian of the residuals
  with respect to the gauge-free degrees of freedom of the primitive (tilts scaled to the node
  cloud size, so every column is in mm). A refit whose nodes do not determine the parameters
  (collinear nodes on a plane, a narrow band on a cone) is not trusted;
- a **size** (radius, half angle) that came out more than a load would change it has to be shown
  by the nodes: 15 nodes in two rows along a fillet of 27 degrees fitted a radius of 0.30 mm as
  well as the 1.27 mm of the reference (SimJEB 345). Such a face is fitted again with the sizes
  tied to the reference's, and stays so where the free fit is not identifiable or its next step
  from there would change them. (A free fit started from there is no test: on so flat a slope it
  may end where it starts, or not, as the last bits of the sums fall.) So does a face whose free
  fit kept its sizes but is not identifiable: a patch of a torus without nodes enough for both
  of its radii;
- the fit also returns the residual of arbitrary nodes (held-out) and the per-node slip, the
  part of the fixed-(u, v) misfit that is tangential and therefore invisible to a refit;
- ``AnalyticFace`` bundles nominal and refitted frames and evaluates the refit at the nominal
  (u, v) (material points carried along);
- the damped Gauss-Newton snap is kept; its alternating-projection fallback is kept.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

KINDS = ("plane", "cylinder", "cone", "sphere", "torus")
PERIODIC_U = {"plane": False, "cylinder": True, "cone": True, "sphere": True, "torus": True}
PERIODIC_V = {"plane": False, "cylinder": False, "cone": False, "sphere": False, "torus": True}
N_PARAMS = {"plane": 4, "sphere": 4, "cylinder": 7, "cone": 7, "torus": 8}
N_DOF = {"plane": 3, "sphere": 4, "cylinder": 5, "cone": 6, "torus": 7}  # gauge-free
N_SIZES = {"plane": 0, "sphere": 1, "cylinder": 1, "cone": 1, "torus": 2}  # the last of them
SIZE_CHANGE = 0.02  # of a radius or, for a half angle, of the radius it makes: what a load does ...
NODE_NOISE_MM = 1e-3  # ... weighed against misfits of this size at the nodes
COND_MAX = 1e4  # identifiability: largest accepted condition number of the dof Jacobian
TWO_PI = 2.0 * np.pi


def _y(prm: dict) -> np.ndarray:
    (a, b, c), (d, e, f) = prm["z"], prm["x"]
    return np.array([b * f - c * e, c * d - a * f, a * e - b * d])


def normalize_cone(prm: dict) -> dict:
    """Same cone with a non-negative reference radius (``Geom_ConicalSurface`` needs R >= 0)."""
    if prm["R"] >= 0:
        return prm
    h = (abs(prm["R"]) - prm["R"]) / np.tan(prm["alpha"])
    out = dict(prm)
    out["O"] = prm["O"] + h * prm["z"]
    out["R"] = abs(prm["R"])
    return out


def past_apex(kind: str, prm: dict) -> float:
    """How much less v is in the kernel's frame of a cone (``normalize_cone``) than in its own."""
    if kind != "cone":
        return 0.0
    return float((normalize_cone(prm)["O"] - prm["O"]) @ prm["z"] / np.cos(prm["alpha"]))


# -- evaluation, distance, projection, inversion ---------------------------------------------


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


def _local(prm: dict, Y: np.ndarray):
    d = Y - prm["O"]
    return d, d @ prm["x"], d @ _y(prm), d @ prm["z"]


def primitive_distance(kind: str, prm: dict, Y: np.ndarray) -> np.ndarray:
    """Signed distance of points to the primitive (closed form, one sign convention)."""
    d, dx, dy, dz = _local(prm, Y)
    if kind == "plane":
        return dz
    rho = np.hypot(dx, dy)
    if kind == "cylinder":
        return rho - prm["R"]
    if kind == "sphere":
        return np.linalg.norm(d, axis=1) - prm["R"]
    if kind == "cone":
        a = prm["alpha"]
        return (rho - prm["R"]) * np.cos(a) - dz * np.sin(a)
    return np.hypot(rho - prm["R"], dz) - prm["r"]


def primitive_project(kind: str, prm: dict, Y: np.ndarray) -> np.ndarray:
    """Closest points on the primitive."""
    d, dx, dy, dz = _local(prm, Y)
    org, x, y, z = prm["O"], prm["x"], _y(prm), prm["z"]
    rho = np.hypot(dx, dy)
    safe = np.where(rho > 1e-12, rho, 1.0)
    ex = np.where(rho > 1e-12, dx / safe, 1.0)
    ey = np.where(rho > 1e-12, dy / safe, 0.0)
    radial = ex[:, None] * x + ey[:, None] * y
    if kind == "plane":
        return Y - dz[:, None] * z
    if kind == "cylinder":
        return org + dz[:, None] * z + prm["R"] * radial
    if kind == "sphere":
        n = np.linalg.norm(d, axis=1, keepdims=True)
        n = np.where(n > 1e-12, n, 1.0)
        return org + prm["R"] * d / n
    if kind == "cone":
        a = prm["alpha"]
        s = (rho - prm["R"]) * np.sin(a) + dz * np.cos(a)
        return org + (prm["R"] + s * np.sin(a))[:, None] * radial + (s * np.cos(a))[:, None] * z
    c = org + prm["R"] * radial
    w = Y - c
    n = np.linalg.norm(w, axis=1, keepdims=True)
    n = np.where(n > 1e-12, n, 1.0)
    return c + prm["r"] * w / n


def primitive_uv(kind: str, prm: dict, Y: np.ndarray) -> np.ndarray:
    """(u, v) of the closest point (kernel parameterisation); u is NaN on the axis / poles."""
    d, dx, dy, dz = _local(prm, Y)
    rho = np.hypot(dx, dy)
    if kind == "plane":
        return np.c_[dx, dy]
    u = np.arctan2(dy, dx)
    if kind == "cylinder":
        v = dz
    elif kind == "cone":
        v = (rho - prm["R"]) * np.sin(prm["alpha"]) + dz * np.cos(prm["alpha"])
    elif kind == "sphere":
        v = np.arcsin(np.clip(dz / np.maximum(np.linalg.norm(d, axis=1), 1e-300), -1, 1))
    else:
        v = np.arctan2(dz, rho - prm["R"])
    scale = max(abs(prm.get("R", 1.0)), abs(prm.get("r", 0.0)), 1.0)
    return np.c_[np.where(rho > 1e-9 * scale, u, np.nan), v]


def _grad(kind: str, prm: dict, Y: np.ndarray) -> np.ndarray:
    """Gradient of ``primitive_distance`` in closed form (a unit vector off the axis)."""
    if kind == "plane":
        return np.broadcast_to(np.asarray(prm["z"], float), Y.shape).copy()
    d, dx, dy, dz = _local(prm, Y)
    if kind == "sphere":
        n = np.linalg.norm(d, axis=1, keepdims=True)
        return d / np.where(n > 1e-300, n, 1.0)
    rho = np.hypot(dx, dy)
    safe = np.where(rho > 1e-12, rho, 1.0)
    ex, ey = np.where(rho > 1e-12, dx / safe, 1.0), np.where(rho > 1e-12, dy / safe, 0.0)
    radial = ex[:, None] * prm["x"] + ey[:, None] * _y(prm)
    if kind == "cylinder":
        return radial
    if kind == "cone":
        return np.cos(prm["alpha"]) * radial - np.sin(prm["alpha"]) * prm["z"]
    w = (rho - prm["R"])[:, None] * radial + dz[:, None] * prm["z"]
    n = np.linalg.norm(w, axis=1, keepdims=True)
    return w / np.where(n > 1e-300, n, 1.0)


def primitive_normal(kind: str, prm: dict, Y: np.ndarray) -> np.ndarray:
    """Unit normal of the primitive at points on (or near) it: the normalised gradient of the
    distance function (sign: outward of the implicit form; callers align it)."""
    g = _grad(kind, prm, np.asarray(Y, float).reshape(-1, 3))
    return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-300)


def pole_point(kind: str, prm: dict, p: np.ndarray) -> np.ndarray | None:
    """Exact pole / apex of a sphere or cone nearest to ``p``, else ``None``."""
    if kind == "sphere":
        cands = [prm["O"] + prm["R"] * prm["z"], prm["O"] - prm["R"] * prm["z"]]
    elif kind == "cone":
        cands = [prm["O"] - (prm["R"] / np.tan(prm["alpha"])) * prm["z"]]
    else:
        return None
    return min(cands, key=lambda c: float(np.linalg.norm(c - p)))


# -- the free refit -------------------------------------------------------------------------------


def invert_primitive(kind: str, prm: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Local coordinates ``(u, v)`` of points ``X`` (closed form, nominal primitive)."""
    d = X - prm["O"]
    dx, dy, dz = d @ prm["x"], d @ _y(prm), d @ prm["z"]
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
    return u, np.arctan2(dz, np.hypot(dx, dy) - prm["R"])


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
        return rho * np.cos(theta["alpha"]) - z * np.sin(theta["alpha"])
    return np.hypot(rho - theta["R"], z) - theta["r"]


def _pack(kind: str, prm: dict) -> np.ndarray:
    org, z = prm["O"], prm["z"]
    if kind == "plane":
        return np.r_[z, z @ org]
    if kind == "sphere":
        return np.r_[org, prm["R"]]
    if kind == "cylinder":
        return np.r_[org, z, prm["R"]]
    if kind == "cone":
        apex = org - (prm["R"] / np.tan(prm["alpha"])) * z
        return np.r_[apex, z, prm["alpha"]]
    return np.r_[org, z, prm["R"], prm["r"]]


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
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(a @ b)
    s = np.linalg.norm(v)
    if s < 1e-14:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / s**2)


def _perp(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    t = np.eye(3)[int(np.argmin(np.abs(a)))]
    e1 = np.cross(a, t)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(a, e1)


def _perturbed(kind: str, th: dict, dof: np.ndarray, length: float) -> dict:
    """``th`` (unit axis / normal) moved by gauge-free degrees of freedom (all in mm; tilts are
    displacements at distance ``length`` from the axis origin)."""
    s = np.zeros(N_DOF[kind])
    s[: len(dof)] = dof
    if kind == "plane":
        e1, e2 = _perp(th["n"])
        return {"n": th["n"] + (s[0] * e1 + s[1] * e2) / length, "d": th["d"] + s[2]}
    if kind == "sphere":
        return {"c": th["c"] + s[:3], "R": th["R"] + s[3]}
    e1, e2 = _perp(th["a"])
    out = dict(th)
    if kind == "cylinder":
        out["c"] = th["c"] + s[0] * e1 + s[1] * e2
        out["a"] = th["a"] + (s[2] * e1 + s[3] * e2) / length
        out["R"] = th["R"] + s[4]
    elif kind == "cone":
        out["c"] = th["c"] + s[:3]
        out["a"] = th["a"] + (s[3] * e1 + s[4] * e2) / length
        out["alpha"] = th["alpha"] + s[5] / length
    else:
        out["c"] = th["c"] + s[:3]
        out["a"] = th["a"] + (s[3] * e1 + s[4] * e2) / length
        out["R"], out["r"] = th["R"] + s[5], th["r"] + s[6]
    return out


def _by_dofs(kind: str, th: dict, Y: np.ndarray, length: float, k: int) -> np.ndarray:
    """The Jacobian of the nodal residuals with respect to the first ``k`` gauge-free degrees of
    freedom of a primitive (``_perturbed``: its sizes are the last)."""
    th = dict(th)
    if kind == "plane":
        nn = np.linalg.norm(th["n"])
        th["n"], th["d"] = th["n"] / nn, th["d"] / nn
    elif kind != "sphere":
        th["a"] = th["a"] / np.linalg.norm(th["a"])
    h = 1e-6 * length
    J = np.zeros((len(Y), k))
    for j in range(k):
        e = np.zeros(k)
        e[j] = h
        J[:, j] = (
            residual(kind, _perturbed(kind, th, e, length), Y)
            - residual(kind, _perturbed(kind, th, -e, length), Y)
        ) / (2 * h)
    return J


def identifiability(kind: str, th: dict, Y: np.ndarray, length: float, held: bool = False) -> float:
    """Condition number of the Jacobian of the nodal residuals with respect to the gauge-free
    degrees of freedom of the fitted primitive, without its sizes where they are ``held``
    (``inf`` if there are fewer nodes than dofs)."""
    k = N_DOF[kind] - held * N_SIZES[kind]
    if len(Y) < k:
        return float("inf")
    J = _by_dofs(kind, th, Y, length, k)
    if not np.isfinite(J).all():
        return float("inf")
    s = np.linalg.svd(J, compute_uv=False)
    return float(s[0] / s[-1]) if s[-1] > 0 else float("inf")


def _shown(kind: str, th: dict, Y: np.ndarray, length: float, limit: np.ndarray) -> bool:
    """Whether the nodes ``Y`` show the sizes of ``th``, a fit with these tied to the reference's:
    the free fit is identifiable, and its step from here changes none of them by more than
    ``limit``."""
    if identifiability(kind, th, Y, length) > COND_MAX:
        return False
    J = _by_dofs(kind, th, Y, length, N_DOF[kind])
    step = np.linalg.lstsq(J, -residual(kind, th, Y), rcond=None)[0][-N_SIZES[kind] :]
    return bool((np.abs(step) <= limit * (length if kind == "cone" else 1.0)).all())


@dataclass(frozen=True, slots=True, eq=False)
class AnalyticFit:
    kind: str
    nominal: dict
    refit: dict  # OCC-style frame of the refitted primitive (cone possibly with R < 0)
    max_error: float  # max |distance| of the displaced training nodes to the refit
    rms_error: float
    n_nodes: int
    converged: bool
    cond: float  # identifiability (condition number of the dof Jacobian)
    length: float  # extent of the node cloud (mm)
    notes: tuple[str, ...] = ()
    held: bool = False  # sizes tied to the nominal ones: the nodes do not determine them

    def residual(self, Y: np.ndarray) -> np.ndarray:
        """Signed distance of arbitrary displaced points to the refit."""
        return primitive_distance(self.kind, self.refit, np.asarray(Y, float))


@dataclass(frozen=True, slots=True, eq=False)
class AnalyticFace:
    """A face kept analytic: refitted frame, evaluated at the nominal (u, v)."""

    kind: str
    nominal: dict
    refit: dict
    free: dict | None = None  # the refit to its own nodes, when ``refit`` also meets neighbours

    def map_points(self, P0: np.ndarray) -> np.ndarray:
        """Material points: nominal points of the face carried to the refit by keeping their
        local coordinates on the primitive (the (u, v) of a converted rational patch are not
        the analytic ones, so the map goes through the nominal 3D points)."""
        u, v = invert_primitive(self.kind, self.nominal, np.asarray(P0, float))
        return eval_primitive(self.kind, self.refit, u, v)

    def kernel_frame(self) -> dict:
        """Frame handed to the kernel (a cone gets a non-negative reference radius)."""
        return normalize_cone(self.refit) if self.kind == "cone" else self.refit

    def before(self, Y: np.ndarray) -> np.ndarray:
        """Where the material points ``Y`` of the refit were on the nominal primitive."""
        return AnalyticFace(self.kind, self.refit, self.nominal).map_points(Y)

    def distance(self, Y: np.ndarray) -> np.ndarray:
        return primitive_distance(self.kind, self.refit, Y)

    def uv_of(self, Y: np.ndarray) -> np.ndarray:
        """(u, v) of points on the kernel surface (cone: normalised frame)."""
        return primitive_uv(self.kind, self.kernel_frame(), Y)


def _off_axis(prm: dict, Y: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.cross(Y - prm["O"], prm["z"]), axis=1)


def fit_primitive(kind: str, prm: dict, X: np.ndarray, U: np.ndarray) -> AnalyticFit | None:
    """Free refit to ``Y = X + U`` starting from the nominal primitive (centred, scaled solve).
    ``None`` if there are fewer nodes than parameters."""
    Y = X + U
    if len(Y) < max(N_PARAMS[kind], 3):
        return None
    p0 = _pack(kind, prm)
    c0 = Y.mean(axis=0)
    Yc = Y - c0
    p0c = p0.copy()
    if kind == "plane":
        p0c[3] = p0[3] - p0[:3] @ c0
    else:
        p0c[:3] = p0[:3] - c0
    length = max(float(np.ptp(Y, axis=0).max()), 1e-9)

    size = slice(len(p0c) - N_SIZES[kind], None)
    spread = SIZE_CHANGE * np.abs(p0c[size])
    if kind == "cone":
        spread = SIZE_CHANGE * _off_axis(prm, Y).mean(keepdims=True) / length

    def solve(start: np.ndarray, tied: bool):
        def fun(p):
            r = residual(kind, _unpack(kind, p), Yc)
            tie = NODE_NOISE_MM * (p[size] - p0c[size]) / spread
            return (np.r_[r, tie] if tied else r) / length

        return least_squares(fun, start, method="trf", x_scale="jac", xtol=1e-14, ftol=1e-14,
                             gtol=1e-14)  # fmt: skip

    held = False
    try:
        sol = solve(p0c, False)
        if N_SIZES[kind] and (
                (np.abs(sol.x[size] - p0c[size]) > spread).any()
                or identifiability(kind, _unpack(kind, sol.x), Yc, length) > COND_MAX):  # fmt: skip
            near = solve(p0c, True)
            held = not _shown(kind, _unpack(kind, near.x), Yc, length, 0.1 * spread)
            sol = near if held else solve(near.x, False)
    except Exception as exc:  # noqa: BLE001 - degenerate data is reported, not raised
        return AnalyticFit(kind, prm, prm, np.inf, np.inf, len(Y), False, np.inf, length,
                           (f"solver failed: {exc}",))  # fmt: skip
    p = sol.x.copy()
    if kind == "plane":
        p[3] = p[3] + p[:3] @ c0 / np.linalg.norm(p[:3])
    else:
        p[:3] = p[:3] + c0
    th = _unpack(kind, p)
    r = residual(kind, th, Y)
    ok = bool(np.all(np.isfinite(r))) and sol.status > 0
    notes: list[str] = []
    if ok and kind in ("cylinder", "sphere", "torus") and th["R"] <= 0:
        ok, notes = False, ["non-positive radius"]
    if ok and kind == "torus" and th["r"] <= 0:
        ok, notes = False, ["non-positive minor radius"]
    if ok and kind == "cone" and not 1e-3 < abs(th["alpha"]) < np.pi / 2 - 1e-3:
        ok, notes = False, ["degenerate half angle"]
    new = _new_frame(kind, prm, th, U.mean(axis=0)) if ok else prm
    cond = identifiability(kind, th, Y, length, held) if ok else float("inf")
    return AnalyticFit(kind, prm, new, float(np.abs(r).max()), float(np.sqrt(np.mean(r**2))),
                       len(Y), ok, cond, length, tuple(notes), held)  # fmt: skip


def _new_frame(kind: str, prm: dict, th: dict, mean_u: np.ndarray) -> dict:
    """OCC-style frame of the refit: minimal rotation of the old frame, origin tracked."""
    org, z, x = prm["O"], prm["z"], prm["x"]
    tracked = org + mean_u
    if kind == "plane":
        zn = th["n"] / np.linalg.norm(th["n"])
        dn = th["d"]
        if zn @ z < 0:
            zn, dn = -zn, -dn
        On = tracked - ((tracked @ zn) - dn) * zn
        return {"O": On, "z": zn, "x": _rotation_between(z, zn) @ x}
    if kind == "sphere":
        return {"O": th["c"], "z": z, "x": x, "R": th["R"]}
    a = th["a"] / np.linalg.norm(th["a"])
    if a @ z < 0:
        a = -a
    xn = _rotation_between(z, a) @ x
    if kind == "torus":
        return {"O": th["c"], "z": a, "x": xn, "R": th["R"], "r": th["r"]}
    On = th["c"] + ((tracked - th["c"]) @ a) * a
    if kind == "cylinder":
        return {"O": On, "z": a, "x": xn, "R": th["R"]}
    zc = (On - th["c"]) @ a
    return {"O": On, "z": a, "x": xn, "R": zc * np.tan(th["alpha"]), "alpha": th["alpha"]}


__all__ = [
    "COND_MAX",
    "KINDS",
    "N_PARAMS",
    "PERIODIC_U",
    "PERIODIC_V",
    "AnalyticFace",
    "AnalyticFit",
    "eval_primitive",
    "fit_primitive",
    "identifiability",
    "invert_primitive",
    "normalize_cone",
    "pole_point",
    "primitive_distance",
    "primitive_normal",
    "primitive_project",
    "primitive_uv",
    "residual",
]
