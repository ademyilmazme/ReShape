"""Explicit boundary topology of a reconstructed surface network (report 36, priorities 5, 7).

A boundary between two regions exists twice: as the **discrete ownership boundary**, the chain
of mesh vertices where the labels change (the Retopology workspace's ``network.Curve``, reused
here: one shared curve per region pair and pair of topology vertices), and as the **continuous
trimming curve** of the CAD faces, where the two fitted surfaces meet. ``network_curves``
relates them, per curve:

- ``trim_curve``: each chain vertex moved to a common point of both surfaces by Gauss-Newton on
  their signed distances ``(f_A, f_B) = 0`` (least-norm steps: the nearest common point; where
  the surfaces are nearly tangent only the common normal is followed, the contact's position
  along the surface being undetermined). ``shift_mm``: how far the discrete boundary lies from
  it; ``gap_mm``: what is left of the two distances there;
- ``continuity``: ``G1`` when the surfaces' normals agree there within ``G1_DEG``, else ``G0``;
- ``status``: ``compatible`` (a common curve within ``delta`` of both surfaces was found),
  ``incompatible`` (**proven**: none exists near the boundary) or ``unresolved``.

The proof (analytic surfaces: exact signed distances). With ``s = sign(n_A . n_B)`` and
``g = f_A - s f_B``, a point ``x`` within ``rho`` of the chain vertex ``p`` and within ``delta``
of both surfaces has ``|g(x)| <= 2 delta``; and by Taylor's theorem

    |g(x) - g(p)| <= 2 sin(theta / 2) rho + (K_A + K_B) rho^2 / 2,

``theta`` the angle between the normal lines at ``p`` and ``K = k / (1 - k (|f(p)| + rho))`` a
bound of the Hessian of a distance function whose surface has principal curvatures up to ``k``
(``fits.kappa_max``; it needs ``k (|f| + rho) < 1``). So ``|g(p)|`` above ``2 delta`` plus that
right-hand side excludes every common point: whatever OpenCascade is asked to build, these two
surfaces have no edge there. A failed assembly without such a proof is a numerical failure.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from . import fits as F
from .network import Network, curves
from .seamhold import surface_frames

G1_DEG = 2.0
TANGENT_SIN = 0.05  # below this sine of the normals' angle the step follows the normal only
NEWTON_STEPS = 12
ANALYTIC = F.TYPE_ORDER


@dataclass(frozen=True, slots=True)
class NetworkCurve:
    regions: tuple[int, int]
    n_vertices: int
    closed: bool
    length_mm: float
    angle_deg: float  # median angle between the surfaces' normal lines along the curve
    continuity: str  # G0 | G1
    shift_mm: float  # largest distance from the mesh boundary to the common curve
    gap_mm: float  # largest distance of the common curve from either surface
    status: str  # compatible | incompatible | unresolved


def _line_angle(na: np.ndarray, nb: np.ndarray) -> np.ndarray:
    s = np.linalg.norm(np.cross(na, nb), axis=1)
    return np.arctan2(s, np.abs(np.einsum("ij,ij->i", na, nb)))


def trim_curve(a: tuple[str, dict], b: tuple[str, dict], P: np.ndarray):
    """``(X, gap)``: per point of ``P`` a nearby common point of the two surfaces and the
    larger of its distances to them (see the module notes)."""
    X = np.asarray(P, float).reshape(-1, 3).copy()
    for _ in range(NEWTON_STEPS):
        Qa, na = surface_frames(*a, X)
        Qb, nb = surface_frames(*b, X)
        fa = np.einsum("ij,ij->i", X - Qa, na)
        fb = np.einsum("ij,ij->i", X - Qb, nb)
        c = np.einsum("ij,ij->i", na, nb)
        s2 = 1.0 - c * c
        ok = s2 > TANGENT_SIN**2
        # least-norm solution of n_a . d = -f_a, n_b . d = -f_b (d in the span of the normals)
        den = np.where(ok, s2, 1.0)
        la, lb = (-fa + c * fb) / den, (-fb + c * fa) / den
        d = la[:, None] * na + lb[:, None] * nb
        sgn = np.where(c < 0, -1.0, 1.0)
        mean = na + sgn[:, None] * nb  # nearly tangent: to the middle of the gap
        mean /= np.maximum(np.linalg.norm(mean, axis=1, keepdims=True), 1e-300)
        d = np.where(ok[:, None], d, -0.5 * (fa + sgn * fb)[:, None] * mean)
        X += d
        if float(np.abs(d).max(initial=0.0)) < 1e-10:
            break
    Qa, _ = surface_frames(*a, X)
    Qb, _ = surface_frames(*b, X)
    gap = np.maximum(np.linalg.norm(X - Qa, axis=1), np.linalg.norm(X - Qb, axis=1))
    return X, gap


def no_common_point(a: tuple[str, dict], b: tuple[str, dict], P: np.ndarray, rho: float,
                    delta: float) -> np.ndarray:  # fmt: skip
    """Per point of ``P``: proven that no point within ``rho`` of it is within ``delta`` of both
    surfaces (the module notes' inequality; ``False`` for a B-spline: its distance function has
    no curvature bound here)."""
    P = np.asarray(P, float).reshape(-1, 3)
    if a[0] not in ANALYTIC or b[0] not in ANALYTIC:
        return np.zeros(len(P), bool)
    fa, fb = F.residuals(*a, P), F.residuals(*b, P)
    Qa, na = surface_frames(*a, P)
    Qb, nb = surface_frames(*b, P)
    s = np.where(np.einsum("ij,ij->i", na, nb) < 0, -1.0, 1.0)
    ka = F.kappa_max(a[0], a[1], Qa) * (np.abs(fa) + rho)
    kb = F.kappa_max(b[0], b[1], Qb) * (np.abs(fb) + rho)
    regular = (ka < 0.5) & (kb < 0.5)
    hess = np.zeros(len(P))
    for k, f in ((ka, fa), (kb, fb)):
        k0 = k / (np.abs(f) + rho)
        hess += np.where(regular, k0 / np.maximum(1.0 - k, 0.5), 0.0)
    reach = 2.0 * np.sin(0.5 * _line_angle(na, nb)) * rho + 0.5 * hess * rho * rho
    return regular & (np.abs(fa - s * fb) > 2.0 * delta + reach)


def network_curves(V: np.ndarray, T: np.ndarray, labels: np.ndarray, fits: dict,
                   *, delta_mm: float, reach_mm: float | None = None,
                   only: int | None = None) -> list[NetworkCurve]:  # fmt: skip
    """The curves between fitted regions (``fits``: ``{region: (kind, params)}``), of region
    ``only`` when given;
    ``reach_mm``: how far a trimming curve may lie from the mesh boundary (default 1.5 median
    edges of the boundary, the uncertainty of a region boundary: ``evidence``)."""
    out = []
    for c in curves(Network(V, T, np.asarray(labels, np.int64))):
        if (c.regions[0] not in fits or c.regions[1] not in fits
                or (only is not None and only not in c.regions)):  # fmt: skip
            continue
        a, b = fits[c.regions[0]], fits[c.regions[1]]
        P = V[c.chain]
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        rho = 1.5 * float(np.median(seg)) if reach_mm is None else reach_mm
        X, gap = trim_curve(a, b, P)
        shift = np.linalg.norm(X - P, axis=1)
        ang = _line_angle(surface_frames(*a, X)[1], surface_frames(*b, X)[1])
        met = bool(((gap <= delta_mm) & (shift <= max(rho, delta_mm))).all())
        status = ("compatible" if met else "incompatible"
                  if no_common_point(a, b, P, rho, delta_mm).any() else "unresolved")  # fmt: skip
        angle = float(np.degrees(np.median(ang)))
        out.append(NetworkCurve(c.regions, len(c.chain), c.closed, float(seg.sum()), angle,
                                "G1" if angle <= G1_DEG else "G0", float(shift.max()),
                                float(gap.max()), status))  # fmt: skip
    return out


def undetermined(V: np.ndarray, T: np.ndarray, labels: np.ndarray, fits: dict, r: int,
                 tau_mm: float) -> dict[int, float]:  # fmt: skip
    """``{neighbour: length of the boundary}`` of the neighbours whose surface does not say where
    region ``r`` ends: along most of the boundary the two surfaces stay within ``2 tau_mm`` of
    each other for 1.5 edges on both sides of it. Each surface is known to ``tau_mm`` only, so
    the true ones may meet anywhere in that band and the intersection of the fitted ones is an
    accident: it lay up to 15 mm from the boundary between two tori of an ABC part 0.05 mm from
    the mesh (report 39). A fillet on its plane parts from it by ``rho^2 / 2r``: determined
    unless the mesh is much finer than the tolerance."""
    out: dict[int, float] = {}
    for c in curves(Network(V, T, np.asarray(labels, np.int64))):
        if r not in c.regions or not set(c.regions) <= set(fits):
            continue
        q = c.regions[0] + c.regions[1] - r
        P = V[c.chain]
        step = np.diff(P, axis=0)
        seg = np.linalg.norm(step, axis=1)
        along = step / np.maximum(seg, 1e-300)[:, None]
        M = 0.5 * (P[1:] + P[:-1])
        Qa, na = surface_frames(*fits[r], M)
        _, nb = surface_frames(*fits[q], Qa)
        s = np.where(np.einsum("ij,ij->i", na, nb) < 0, -1.0, 1.0)
        across = np.cross(na, along)
        across /= np.maximum(np.linalg.norm(across, axis=1, keepdims=True), 1e-300)
        rho = 1.5 * float(np.median(seg))
        apart = np.zeros(len(M))
        for side in (-rho, rho):
            X = M + side * across
            apart = np.maximum(apart, np.abs(
                F.residuals(*fits[r], X) - s * F.residuals(*fits[q], X)))  # fmt: skip
        if float(seg[apart <= 2.0 * tau_mm].sum()) > 0.5 * float(seg.sum()):
            out[q] = out.get(q, 0.0) + float(seg.sum())
    return out


def summary(curves: list[NetworkCurve]) -> dict[str, Any]:
    """Counts by continuity and status, and the curves that are not compatible."""
    count: dict[str, int] = {}
    for c in curves:
        for k in (c.continuity, c.status):
            count[k] = count.get(k, 0) + 1
    return {"n_curves": len(curves), **count,
            "not_compatible": [asdict(c) for c in curves if c.status != "compatible"][:50]}


__all__ = ["NetworkCurve", "network_curves", "no_common_point", "summary", "trim_curve",
           "undetermined"]  # fmt: skip
